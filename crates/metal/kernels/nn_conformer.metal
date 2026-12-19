// Model-agnostic Conformer & speech encoder/alignment primitives:
// - Additive-bias SwiGLU (`swiglu_bias_f32`, `swiglu_bias_to_f16`)
// - Bias + Macaron-scaled residual add + optional mask zeroing (`bias_add_scale_residual_f32`)
// - Fused pointwise-bias + GLU + masked symmetric depthwise Conv1d + SiLU (`conformer_glu_dwconv1d_silu_f32`)
// - Per-head QK-RMSNorm + optional NeoX `rotate_half` RoPE (`qk_rmsnorm_rope_f32`, `qk_rmsnorm_rope_bf16`)
// - Dense dilated Conv1d on `[B, T, C]` (`conv1d_dilated_dense_f32`)
// - Utterance-wide two-pass FP32 masked GroupNorm on `[B, T, C]` (`masked_group_norm_f32`)
//
// Baseline Metal 3.1 compute + simdgroup_float8x8 (Apple7-Apple11, Mac2).

#include <metal_stdlib>

using namespace metal;

static inline float conf_load_scalar(device const uchar* raw, ulong idx, bool is_f32) {
    if (is_f32) {
        return reinterpret_cast<device const float*>(raw)[idx];
    }
    const ushort bits = reinterpret_cast<device const ushort*>(raw)[idx];
    return as_type<float>(uint(bits) << 16u);
}

static inline float conf_silu(float x) {
    return x / (1.0f + exp(-x));
}

// Abramowitz & Stegun 7.1.26 erf approximation (max abs error <= 1.5e-7).
static inline float conf_erf(float value) {
    const float a1 = 0.254829592f;
    const float a2 = -0.284496736f;
    const float a3 = 1.421413741f;
    const float a4 = -1.453152027f;
    const float a5 = 1.061405429f;
    const float p = 0.3275911f;
    const float sign = (value < 0.0f) ? -1.0f : 1.0f;
    const float x = fabs(value);
    const float t = 1.0f / (1.0f + p * x);
    float poly = ((((a5 * t) + a4) * t) + a3) * t;
    poly = (poly + a2) * t;
    poly = (poly + a1) * t;
    return sign * (1.0f - poly * exp(-x * x));
}

static inline float conf_gelu_exact(float x) {
    return 0.5f * x * (1.0f + conf_erf(x * 0.7071067811865475244f));
}

// ---------------------------------------------------------------------------
// 1. Additive-bias SwiGLU (`swiglu_bias_f32`, `swiglu_bias_to_f16`)
// ---------------------------------------------------------------------------

constant uint SWIGLU_BIAS_FLAG_GATE_BIAS = 1u << 0;
constant uint SWIGLU_BIAS_FLAG_UP_BIAS = 1u << 1;
constant uint SWIGLU_BIAS_FLAG_GATE_BIAS_F32 = 1u << 2;
constant uint SWIGLU_BIAS_FLAG_UP_BIAS_F32 = 1u << 3;

struct SwigluBiasParams {
    uint rows;
    uint cols;
    uint padded_rows;
    uint flags;
};

static inline float conf_swiglu_bias_elem(device const float* gate,
                                          device const float* up,
                                          device const uchar* gate_bias,
                                          device const uchar* up_bias,
                                          ulong row_base,
                                          uint c,
                                          uint flags) {
    float g = gate[row_base + ulong(c)];
    float u = up[row_base + ulong(c)];
    if ((flags & SWIGLU_BIAS_FLAG_GATE_BIAS) != 0u) {
        g += conf_load_scalar(gate_bias, ulong(c), (flags & SWIGLU_BIAS_FLAG_GATE_BIAS_F32) != 0u);
    }
    if ((flags & SWIGLU_BIAS_FLAG_UP_BIAS) != 0u) {
        u += conf_load_scalar(up_bias, ulong(c), (flags & SWIGLU_BIAS_FLAG_UP_BIAS_F32) != 0u);
    }
    return conf_silu(g) * u;
}

// Grid: `(ceil(cols / 256), rows, 1)`, 64 threads/TG. Safe in-place (`out == gate` or `out == up`).
kernel void swiglu_bias_f32(device const float* gate [[buffer(0)]],
                            device const float* up [[buffer(1)]],
                            device const uchar* gate_bias [[buffer(2)]],
                            device const uchar* up_bias [[buffer(3)]],
                            device float* out [[buffer(4)]],
                            constant SwigluBiasParams& p [[buffer(5)]],
                            uint2 group [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
    const uint row = group.y;
    if (row >= p.rows) {
        return;
    }
    const ulong row_base = ulong(row) * ulong(p.cols);
    const uint c_base = group.x * 256u + tid * 4u;
    if (c_base >= p.cols) {
        return;
    }
    if ((p.cols & 3u) == 0u && c_base + 3u < p.cols) {
        float4 g = *reinterpret_cast<device const float4*>(gate + row_base + ulong(c_base));
        float4 u = *reinterpret_cast<device const float4*>(up + row_base + ulong(c_base));
        if ((p.flags & SWIGLU_BIAS_FLAG_GATE_BIAS) != 0u) {
            const bool gb_f32 = (p.flags & SWIGLU_BIAS_FLAG_GATE_BIAS_F32) != 0u;
            g.x += conf_load_scalar(gate_bias, ulong(c_base + 0u), gb_f32);
            g.y += conf_load_scalar(gate_bias, ulong(c_base + 1u), gb_f32);
            g.z += conf_load_scalar(gate_bias, ulong(c_base + 2u), gb_f32);
            g.w += conf_load_scalar(gate_bias, ulong(c_base + 3u), gb_f32);
        }
        if ((p.flags & SWIGLU_BIAS_FLAG_UP_BIAS) != 0u) {
            const bool ub_f32 = (p.flags & SWIGLU_BIAS_FLAG_UP_BIAS_F32) != 0u;
            u.x += conf_load_scalar(up_bias, ulong(c_base + 0u), ub_f32);
            u.y += conf_load_scalar(up_bias, ulong(c_base + 1u), ub_f32);
            u.z += conf_load_scalar(up_bias, ulong(c_base + 2u), ub_f32);
            u.w += conf_load_scalar(up_bias, ulong(c_base + 3u), ub_f32);
        }
        const float4 y = float4(conf_silu(g.x) * u.x,
                                conf_silu(g.y) * u.y,
                                conf_silu(g.z) * u.z,
                                conf_silu(g.w) * u.w);
        *reinterpret_cast<device float4*>(out + row_base + ulong(c_base)) = y;
        return;
    }
    for (uint j = 0u; j < 4u; ++j) {
        const uint c = c_base + j;
        if (c < p.cols) {
            out[row_base + ulong(c)] =
                conf_swiglu_bias_elem(gate, up, gate_bias, up_bias, row_base, c, p.flags);
        }
    }
}

// Grid: `(ceil(cols / 256), padded_rows, 1)`, 64 threads/TG. `out` must be disjoint from inputs.
kernel void swiglu_bias_to_f16(device const float* gate [[buffer(0)]],
                               device const float* up [[buffer(1)]],
                               device const uchar* gate_bias [[buffer(2)]],
                               device const uchar* up_bias [[buffer(3)]],
                               device half* out [[buffer(4)]],
                               constant SwigluBiasParams& p [[buffer(5)]],
                               uint2 group [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
    const uint row = group.y;
    if (row >= p.padded_rows) {
        return;
    }
    const ulong row_base = ulong(row) * ulong(p.cols);
    const uint c_base = group.x * 256u + tid * 4u;
    if (c_base >= p.cols) {
        return;
    }
    if (row >= p.rows) {
        for (uint j = 0u; j < 4u; ++j) {
            const uint c = c_base + j;
            if (c < p.cols) {
                out[row_base + ulong(c)] = half(0.0f);
            }
        }
        return;
    }
    for (uint j = 0u; j < 4u; ++j) {
        const uint c = c_base + j;
        if (c < p.cols) {
            const float v =
                conf_swiglu_bias_elem(gate, up, gate_bias, up_bias, row_base, c, p.flags);
            out[row_base + ulong(c)] = half(clamp(v, -65504.0f, 65504.0f));
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Bias + scaled residual epilogue (`bias_add_scale_residual_f32`)
// ---------------------------------------------------------------------------

constant uint BIAS_RES_FLAG_HAS_BIAS = 1u << 0;
constant uint BIAS_RES_FLAG_BIAS_F32 = 1u << 1;
constant uint BIAS_RES_FLAG_HAS_RESIDUAL = 1u << 2;
constant uint BIAS_RES_FLAG_HAS_VALID_LEN = 1u << 3;

struct BiasResidualParams {
    uint batch_size;
    uint seq_len;
    uint cols;
    uint flags;
    float scale;
    uint pad0;
    uint pad1;
    uint pad2;
};

// Grid: `(ceil(cols / 256), batch_size * seq_len, 1)`, 64 threads/TG.
// Safe in-place (`out == x` or `out == residual`).
kernel void bias_add_scale_residual_f32(device const float* x [[buffer(0)]],
                                        device const uchar* bias [[buffer(1)]],
                                        device const float* residual [[buffer(2)]],
                                        device const uint* valid_lens [[buffer(3)]],
                                        device float* out [[buffer(4)]],
                                        constant BiasResidualParams& p [[buffer(5)]],
                                        uint2 group [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]]) {
    const uint row = group.y;
    const uint total_rows = p.batch_size * p.seq_len;
    if (row >= total_rows) {
        return;
    }
    const uint c_base = group.x * 256u + tid * 4u;
    if (c_base >= p.cols) {
        return;
    }
    const ulong row_base = ulong(row) * ulong(p.cols);
    const uint b = row / p.seq_len;
    const uint t = row % p.seq_len;
    if ((p.flags & BIAS_RES_FLAG_HAS_VALID_LEN) != 0u && t >= min(valid_lens[b], p.seq_len)) {
        for (uint j = 0u; j < 4u; ++j) {
            const uint c = c_base + j;
            if (c < p.cols) {
                out[row_base + ulong(c)] = 0.0f;
            }
        }
        return;
    }

    const bool has_bias = (p.flags & BIAS_RES_FLAG_HAS_BIAS) != 0u;
    const bool bias_f32 = (p.flags & BIAS_RES_FLAG_BIAS_F32) != 0u;
    const bool has_res = (p.flags & BIAS_RES_FLAG_HAS_RESIDUAL) != 0u;

    for (uint j = 0u; j < 4u; ++j) {
        const uint c = c_base + j;
        if (c < p.cols) {
            float v = x[row_base + ulong(c)];
            if (has_bias) {
                v += conf_load_scalar(bias, ulong(c), bias_f32);
            }
            v *= p.scale;
            if (has_res) {
                v += residual[row_base + ulong(c)];
            }
            out[row_base + ulong(c)] = v;
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Fused Conformer Conv (`conformer_glu_dwconv1d_silu_f32`)
// ---------------------------------------------------------------------------

constant uint CONFORMER_CONV_MAX_KERNEL = 33u;
constant uint CONFORMER_CONV_FLAG_HAS_PW_BIAS = 1u << 0;
constant uint CONFORMER_CONV_FLAG_PW_BIAS_F32 = 1u << 1;
constant uint CONFORMER_CONV_FLAG_DW_W_F32 = 1u << 2;
constant uint CONFORMER_CONV_FLAG_DW_B_F32 = 1u << 3;
constant uint CONFORMER_CONV_FLAG_HAS_DW_BIAS = 1u << 4;
constant uint CONFORMER_CONV_FLAG_HAS_VALID = 1u << 5;
constant uint CONFORMER_CONV_FLAG_RAGGED = 1u << 6;

struct ConformerConvParams {
    uint batch_size;
    uint seq_len;
    uint channels;
    uint kernel_size;
    uint flags;
    uint pad0;
    uint pad1;
    uint pad2;
};

// Grid: `(ceil(channels / 32), ceil(max_seg_len / 32), batch_size)`, 256 threads/TG (8 SG x 32).
// Static TG SRAM: `glu_stage[64][32]` = 8,192 B (zero bank conflicts across lane 0..31).
kernel void conformer_glu_dwconv1d_silu_f32(device const float* pw1_out [[buffer(0)]],
                                            device const uchar* pw1_bias [[buffer(1)]],
                                            device const uchar* dw_weight [[buffer(2)]],
                                            device const uchar* dw_bias [[buffer(3)]],
                                            device const uint* valid_lens [[buffer(4)]],
                                            device const uint* cu_seqlens [[buffer(5)]],
                                            device float* out [[buffer(6)]],
                                            constant ConformerConvParams& p [[buffer(7)]],
                                            uint3 group [[threadgroup_position_in_grid]],
                                            uint sg [[simdgroup_index_in_threadgroup]],
                                            uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint TILE_T = 32u;
    constexpr uint TILE_C = 32u;
    constexpr uint MAX_PAD = 16u;
    constexpr uint STAGE_T = TILE_T + 2u * MAX_PAD;

    const uint b = group.z;
    if (b >= p.batch_size || p.kernel_size == 0u || p.kernel_size > CONFORMER_CONV_MAX_KERNEL
        || (p.kernel_size & 1u) == 0u) {
        return;
    }

    const bool ragged = (p.flags & CONFORMER_CONV_FLAG_RAGGED) != 0u;
    const uint seg_start = ragged ? cu_seqlens[b] : (b * p.seq_len);
    const uint seg_end = ragged ? cu_seqlens[b + 1u] : (seg_start + p.seq_len);
    if (seg_end < seg_start || (ragged && seg_end > p.seq_len)) {
        return;
    }
    const uint seg_cap = seg_end - seg_start;
    const uint t_base = group.y * TILE_T;
    if (t_base >= seg_cap) {
        return;
    }
    const uint seg_valid = ((p.flags & CONFORMER_CONV_FLAG_HAS_VALID) != 0u)
        ? min(valid_lens[b], seg_cap)
        : seg_cap;

    const uint c = group.x * TILE_C + lane;
    const uint pad = p.kernel_size >> 1u;
    const uint stage_rows = TILE_T + 2u * pad;
    const ulong pw_stride = ulong(p.channels) * 2ul;

    const bool has_pw_bias = (p.flags & CONFORMER_CONV_FLAG_HAS_PW_BIAS) != 0u;
    const bool pw_bias_f32 = (p.flags & CONFORMER_CONV_FLAG_PW_BIAS_F32) != 0u;
    const bool dw_w_f32 = (p.flags & CONFORMER_CONV_FLAG_DW_W_F32) != 0u;
    const bool dw_b_f32 = (p.flags & CONFORMER_CONV_FLAG_DW_B_F32) != 0u;
    const bool has_dw_bias = (p.flags & CONFORMER_CONV_FLAG_HAS_DW_BIAS) != 0u;

    float b_a = 0.0f;
    float b_g = 0.0f;
    float dw_b = 0.0f;
    if (c < p.channels) {
        if (has_pw_bias) {
            b_a = conf_load_scalar(pw1_bias, ulong(c), pw_bias_f32);
            b_g = conf_load_scalar(pw1_bias, ulong(p.channels + c), pw_bias_f32);
        }
        if (has_dw_bias) {
            dw_b = conf_load_scalar(dw_bias, ulong(c), dw_b_f32);
        }
    }

    threadgroup float glu_stage[STAGE_T][TILE_C]; // 8,192 B

    // Step 1: coalesced masked GLU into threadgroup stage (zeros left/right padding).
    for (uint s = sg; s < stage_rows; s += 8u) {
        const int tau = int(t_base) + int(s) - int(pad);
        float v = 0.0f;
        if (c < p.channels && tau >= 0 && uint(tau) < seg_valid) {
            const ulong row_base = (ulong(seg_start) + ulong(tau)) * pw_stride;
            const float a = pw1_out[row_base + ulong(c)] + b_a;
            const float g = pw1_out[row_base + ulong(p.channels + c)] + b_g;
            v = a / (1.0f + exp(-g));
        }
        glu_stage[s][lane] = v;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 2: depthwise Conv1d + folded BN bias + SiLU + post-conv mask zeroing.
    if (c < p.channels) {
        const ulong w_base = ulong(c) * ulong(p.kernel_size);
        for (uint r = sg; r < TILE_T; r += 8u) {
            const uint t = t_base + r;
            if (t >= seg_cap) {
                continue;
            }
            const ulong out_idx = (ulong(seg_start) + ulong(t)) * ulong(p.channels) + ulong(c);
            if (t >= seg_valid) {
                out[out_idx] = 0.0f;
                continue;
            }
            float acc = dw_b;
            for (uint k = 0u; k < p.kernel_size; ++k) {
                const float wk = conf_load_scalar(dw_weight, w_base + ulong(k), dw_w_f32);
                acc = fma(wk, glu_stage[r + k][lane], acc);
            }
            out[out_idx] = conf_silu(acc);
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Per-head QK-RMSNorm + optional NeoX RoPE (`qk_rmsnorm_rope_{f32,bf16}`)
// ---------------------------------------------------------------------------

constant uint QK_NORM_FLAG_INPUT_BF16 = 1u << 0;
constant uint QK_NORM_FLAG_WEIGHT_F32 = 1u << 1;
constant uint QK_NORM_FLAG_HAS_VALID_LEN = 1u << 2;
constant uint QK_NORM_FLAG_RAGGED = 1u << 3;
constant uint QK_NORM_FLAG_POS_OFFSETS = 1u << 4;

struct QkRmsNormRopeParams {
    uint batch_size;
    uint seq_len;
    uint num_heads;
    uint head_dim;
    uint rotary_dim;
    uint pos_offset;
    float eps;
    float rope_theta;
    uint flags;
    uint pad0;
    uint pad1;
    uint pad2;
};

static inline uint conf_find_segment(device const uint* cu_seqlens, uint batch_size, uint row) {
    uint lo = 0u;
    uint hi = batch_size;
    while (lo + 1u < hi) {
        const uint mid = (lo + hi) >> 1u;
        if (cu_seqlens[mid] <= row) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return lo;
}

template <typename OutT>
static inline void qk_rmsnorm_rope_impl(device const uchar* x,
                                        device const uchar* weight,
                                        device const uint* valid_lens,
                                        device const uint* cu_seqlens,
                                        device const uint* pos_offsets,
                                        device OutT* out,
                                        constant QkRmsNormRopeParams& p,
                                        uint group_x,
                                        uint sg,
                                        uint lane) {
    const uint head_dim = p.head_dim;
    const uint rotary_dim = p.rotary_dim;
    if (p.batch_size == 0u || p.num_heads == 0u || head_dim == 0u || head_dim > 256u
        || rotary_dim > head_dim || (rotary_dim & 1u) != 0u) {
        return;
    }

    const bool ragged = (p.flags & QK_NORM_FLAG_RAGGED) != 0u;
    const uint total_rows = ragged ? p.seq_len : (p.batch_size * p.seq_len);
    const uint item = group_x * 4u + sg;
    const uint total_items = total_rows * p.num_heads;
    if (item >= total_items) {
        return;
    }

    const uint head = item % p.num_heads;
    const uint row = item / p.num_heads;
    uint b = 0u;
    uint t = 0u;
    uint seg_cap = 0u;
    if (ragged) {
        b = conf_find_segment(cu_seqlens, p.batch_size, row);
        const uint seg_start = cu_seqlens[b];
        const uint seg_end = cu_seqlens[b + 1u];
        if (seg_end < seg_start || row < seg_start || row >= seg_end) {
            return;
        }
        t = row - seg_start;
        seg_cap = seg_end - seg_start;
    } else {
        b = row / p.seq_len;
        t = row % p.seq_len;
        seg_cap = p.seq_len;
    }

    const ulong base = (ulong(row) * ulong(p.num_heads) + ulong(head)) * ulong(head_dim);
    const uint valid_len = ((p.flags & QK_NORM_FLAG_HAS_VALID_LEN) != 0u)
        ? min(valid_lens[b], seg_cap)
        : seg_cap;
    if (t >= valid_len) {
        for (uint d = lane; d < head_dim; d += 32u) {
            out[base + ulong(d)] = OutT(0.0f);
        }
        return;
    }

    const bool in_f32 = (p.flags & QK_NORM_FLAG_INPUT_BF16) == 0u;
    const bool w_f32 = (p.flags & QK_NORM_FLAG_WEIGHT_F32) != 0u;

    // Pass 1: FP32 mean-square reduction across the head vector.
    float sq = 0.0f;
    for (uint d = lane; d < head_dim; d += 32u) {
        const float v = conf_load_scalar(x, base + ulong(d), in_f32);
        sq = fma(v, v, sq);
    }
    const float mean_sq = simd_sum(sq) / float(head_dim);
    const float rrms = precise::rsqrt(mean_sq + p.eps);

    // Pass 2: normalize + optional NeoX rotate_half RoPE (safe in-place when dtypes match).
    const uint half_rot = rotary_dim >> 1u;
    if (half_rot > 0u) {
        const uint pos_off = ((p.flags & QK_NORM_FLAG_POS_OFFSETS) != 0u) ? pos_offsets[b] : p.pos_offset;
        const float pos = float(pos_off + t);
        const float inv_rot = 1.0f / float(rotary_dim);
        for (uint i = lane; i < half_rot; i += 32u) {
            const float x0 = conf_load_scalar(x, base + ulong(i), in_f32)
                             * rrms
                             * conf_load_scalar(weight, ulong(i), w_f32);
            const float x1 = conf_load_scalar(x, base + ulong(i + half_rot), in_f32)
                             * rrms
                             * conf_load_scalar(weight, ulong(i + half_rot), w_f32);
            const float exp_val = float(2u * i) * inv_rot;
            const float inv_freq = 1.0f / precise::pow(p.rope_theta, exp_val);
            const float angle = pos * inv_freq;
            const float c = precise::cos(angle);
            const float s = precise::sin(angle);
            out[base + ulong(i)] = OutT(fma(x0, c, -x1 * s));
            out[base + ulong(i + half_rot)] = OutT(fma(x1, c, x0 * s));
        }
    }

    for (uint d = rotary_dim + lane; d < head_dim; d += 32u) {
        const float v = conf_load_scalar(x, base + ulong(d), in_f32)
                        * rrms
                        * conf_load_scalar(weight, ulong(d), w_f32);
        out[base + ulong(d)] = OutT(v);
    }
}

// Grid: `(ceil(total_rows * num_heads / 4), 1, 1)`, 128 threads/TG (4 SG x 32).
kernel void qk_rmsnorm_rope_f32(device const uchar* x [[buffer(0)]],
                                device const uchar* weight [[buffer(1)]],
                                device const uint* valid_lens [[buffer(2)]],
                                device const uint* cu_seqlens [[buffer(3)]],
                                device const uint* pos_offsets [[buffer(4)]],
                                device float* out [[buffer(5)]],
                                constant QkRmsNormRopeParams& p [[buffer(6)]],
                                uint group_x [[threadgroup_position_in_grid]],
                                uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
    qk_rmsnorm_rope_impl<float>(x, weight, valid_lens, cu_seqlens, pos_offsets, out, p, group_x, sg, lane);
}

// Grid: `(ceil(total_rows * num_heads / 4), 1, 1)`, 128 threads/TG (4 SG x 32).
kernel void qk_rmsnorm_rope_bf16(device const uchar* x [[buffer(0)]],
                                 device const uchar* weight [[buffer(1)]],
                                 device const uint* valid_lens [[buffer(2)]],
                                 device const uint* cu_seqlens [[buffer(3)]],
                                 device const uint* pos_offsets [[buffer(4)]],
                                 device bfloat* out [[buffer(5)]],
                                 constant QkRmsNormRopeParams& p [[buffer(6)]],
                                 uint group_x [[threadgroup_position_in_grid]],
                                 uint sg [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    qk_rmsnorm_rope_impl<bfloat>(x, weight, valid_lens, cu_seqlens, pos_offsets, out, p, group_x, sg, lane);
}

// ---------------------------------------------------------------------------
// 5. Dense dilated Conv1d on `[B, T, C]` (`conv1d_dilated_dense_f32`)
// ---------------------------------------------------------------------------

constant uint DILATED_CONV1D_ACT_NONE = 0u;
constant uint DILATED_CONV1D_ACT_SILU = 1u;
constant uint DILATED_CONV1D_ACT_GELU_EXACT = 2u;

constant uint DILATED_CONV1D_FLAG_WEIGHT_F32 = 1u << 0;
constant uint DILATED_CONV1D_FLAG_BIAS_F32 = 1u << 1;
constant uint DILATED_CONV1D_FLAG_HAS_BIAS = 1u << 2;
constant uint DILATED_CONV1D_FLAG_HAS_RESIDUAL = 1u << 3;
constant uint DILATED_CONV1D_FLAG_HAS_VALID_LEN = 1u << 4;

struct DilatedDenseConv1dParams {
    uint batch_size;
    uint seq_len;
    uint in_channels;
    uint out_channels;
    uint kernel_size;
    uint dilation;
    uint padding;
    uint activation;
    uint flags;
    uint pad0;
    uint pad1;
    uint pad2;
};

// Grid: `(ceil(out_channels / 64), ceil(seq_len / 32), batch_size)`, 128 threads/TG (4 SG).
// Weight layout is raw PyTorch Conv1d `[out_channels, in_channels, kernel_size]` (BF16 or F32).
// Static TG SRAM: `x_tap[32][33] + w_tap_t[32][65]` = 12,544 B (12.25 KiB).
kernel void conv1d_dilated_dense_f32(device const float* x [[buffer(0)]],
                                     device const uchar* weight [[buffer(1)]],
                                     device const uchar* bias [[buffer(2)]],
                                     device const float* residual [[buffer(3)]],
                                     device const uint* valid_lens [[buffer(4)]],
                                     device float* out [[buffer(5)]],
                                     constant DilatedDenseConv1dParams& p [[buffer(6)]],
                                     uint3 group [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]],
                                     uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint BM_T = 32u;
    constexpr uint BN_CO = 64u;
    constexpr uint BK_CI = 32u;

    const uint co_base = group.x * BN_CO;
    const uint t_base = group.y * BM_T;
    const uint b = group.z;
    if (b >= p.batch_size || t_base >= p.seq_len || co_base >= p.out_channels
        || p.kernel_size == 0u || p.dilation == 0u) {
        return;
    }

    const uint valid_t = ((p.flags & DILATED_CONV1D_FLAG_HAS_VALID_LEN) != 0u)
        ? min(valid_lens[b], p.seq_len)
        : p.seq_len;
    const ulong out_b_base = ulong(b) * ulong(p.seq_len) * ulong(p.out_channels);

    if (t_base >= valid_t) {
        for (uint idx = tid; idx < BM_T * BN_CO; idx += 128u) {
            const uint r = idx / BN_CO;
            const uint c = idx % BN_CO;
            const uint t = t_base + r;
            const uint co = co_base + c;
            if (t < p.seq_len && co < p.out_channels) {
                out[out_b_base + ulong(t) * ulong(p.out_channels) + ulong(co)] = 0.0f;
            }
        }
        return;
    }

    threadgroup float x_tap[BM_T][BK_CI + 1u];   // 32 x 33 x 4 = 4,224 B
    threadgroup float w_tap_t[BK_CI][BN_CO + 1u]; // 32 x 65 x 4 = 8,320 B

    simdgroup_float8x8 acc[4][2];
    for (uint m8 = 0u; m8 < 4u; ++m8) {
        for (uint n8 = 0u; n8 < 2u; ++n8) {
            acc[m8][n8] = simdgroup_float8x8(0.0f);
        }
    }

    const bool w_f32 = (p.flags & DILATED_CONV1D_FLAG_WEIGHT_F32) != 0u;
    const ulong x_b_base = ulong(b) * ulong(p.seq_len) * ulong(p.in_channels);
    const ulong k_size = ulong(p.kernel_size);
    const ulong in_ch = ulong(p.in_channels);

    for (uint k = 0u; k < p.kernel_size; ++k) {
        const int tap_shift = int(k * p.dilation) - int(p.padding);
        for (uint ci_base = 0u; ci_base < p.in_channels; ci_base += BK_CI) {
            // Load x_tap[r][ci_local]: 32 * 32 = 1024 floats.
            for (uint idx = tid; idx < BM_T * BK_CI; idx += 128u) {
                const uint r = idx / BK_CI;
                const uint c = idx % BK_CI;
                const uint t = t_base + r;
                const int tau = int(t) + tap_shift;
                const uint ci = ci_base + c;
                float v = 0.0f;
                if (t < valid_t && tau >= 0 && uint(tau) < valid_t && ci < p.in_channels) {
                    v = x[x_b_base + ulong(tau) * in_ch + ulong(ci)];
                }
                x_tap[r][c] = v;
            }
            // Load transposed w_tap_t[ci_local][co_local]: 32 * 64 = 2048 floats.
            for (uint idx = tid; idx < BK_CI * BN_CO; idx += 128u) {
                const uint c = idx / BN_CO;
                const uint co_local = idx % BN_CO;
                const uint ci = ci_base + c;
                const uint co = co_base + co_local;
                float v = 0.0f;
                if (co < p.out_channels && ci < p.in_channels) {
                    const ulong w_idx = (ulong(co) * in_ch + ulong(ci)) * k_size + ulong(k);
                    v = conf_load_scalar(weight, w_idx, w_f32);
                }
                w_tap_t[c][co_local] = v;
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint sg_col = sg * 16u;
            for (uint kk = 0u; kk < BK_CI; kk += 8u) {
                simdgroup_float8x8 x_frag[4];
                simdgroup_float8x8 w_frag[2];
                simdgroup_load(x_frag[0], &x_tap[0u][kk], BK_CI + 1u);
                simdgroup_load(x_frag[1], &x_tap[8u][kk], BK_CI + 1u);
                simdgroup_load(x_frag[2], &x_tap[16u][kk], BK_CI + 1u);
                simdgroup_load(x_frag[3], &x_tap[24u][kk], BK_CI + 1u);
                simdgroup_load(w_frag[0], &w_tap_t[kk][sg_col + 0u], BN_CO + 1u);
                simdgroup_load(w_frag[1], &w_tap_t[kk][sg_col + 8u], BN_CO + 1u);
                for (uint m8 = 0u; m8 < 4u; ++m8) {
                    for (uint n8 = 0u; n8 < 2u; ++n8) {
                        simdgroup_multiply_accumulate(acc[m8][n8], x_frag[m8], w_frag[n8], acc[m8][n8]);
                    }
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Reuse `w_tap_t` ([32][65] >= 32 * 64) for native simdgroup_store epilogue.
    const uint sg_col = sg * 16u;
    for (uint m8 = 0u; m8 < 4u; ++m8) {
        for (uint n8 = 0u; n8 < 2u; ++n8) {
            simdgroup_store(acc[m8][n8], &w_tap_t[m8 * 8u][sg_col + n8 * 8u], BN_CO + 1u);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool has_bias = (p.flags & DILATED_CONV1D_FLAG_HAS_BIAS) != 0u;
    const bool b_f32 = (p.flags & DILATED_CONV1D_FLAG_BIAS_F32) != 0u;
    const bool has_res = (p.flags & DILATED_CONV1D_FLAG_HAS_RESIDUAL) != 0u;

    for (uint idx = tid; idx < BM_T * BN_CO; idx += 128u) {
        const uint r = idx / BN_CO;
        const uint c = idx % BN_CO;
        const uint t = t_base + r;
        const uint co = co_base + c;
        if (t >= p.seq_len || co >= p.out_channels) {
            continue;
        }
        const ulong out_idx = out_b_base + ulong(t) * ulong(p.out_channels) + ulong(co);
        if (t >= valid_t) {
            out[out_idx] = 0.0f;
            continue;
        }
        float v = w_tap_t[r][c];
        if (has_bias) {
            v += conf_load_scalar(bias, ulong(co), b_f32);
        }
        if (p.activation == DILATED_CONV1D_ACT_NONE) {
            // Identity.
        } else if (p.activation == DILATED_CONV1D_ACT_SILU) {
            v = conf_silu(v);
        } else if (p.activation == DILATED_CONV1D_ACT_GELU_EXACT) {
            v = conf_gelu_exact(v);
        }
        if (has_res) {
            v += residual[out_idx];
        }
        out[out_idx] = v;
    }
}

// ---------------------------------------------------------------------------
// 6. Utterance-wide two-pass FP32 masked GroupNorm (`masked_group_norm_f32`)
// ---------------------------------------------------------------------------

constant uint MASKED_GN_FLAG_WEIGHT_F32 = 1u << 0;
constant uint MASKED_GN_FLAG_BIAS_F32 = 1u << 1;
constant uint MASKED_GN_FLAG_HAS_AFFINE = 1u << 2;
constant uint MASKED_GN_FLAG_HAS_VALID_LEN = 1u << 3;

struct MaskedGroupNormParams {
    uint batch_size;
    uint seq_len;
    uint channels;
    uint num_groups;
    float eps;
    uint flags;
    uint pad0;
    uint pad1;
};

// Grid: `(num_groups, batch_size, 1)`, 256 threads/TG (8 SG x 32).
// Static TG SRAM: separate `sg_sum_buf[8]` + `sg_sq_buf[8]` = 64 B (zero WAR race).
// Safe in-place (`out == x`).
kernel void masked_group_norm_f32(device const float* x [[buffer(0)]],
                                  device const uchar* weight [[buffer(1)]],
                                  device const uchar* bias [[buffer(2)]],
                                  device const uint* valid_lens [[buffer(3)]],
                                  device float* out [[buffer(4)]],
                                  constant MaskedGroupNormParams& p [[buffer(5)]],
                                  uint2 group [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    const uint g = group.x;
    const uint b = group.y;
    if (g >= p.num_groups || b >= p.batch_size || p.num_groups == 0u || p.channels == 0u
        || (p.channels % p.num_groups) != 0u) {
        return;
    }

    const uint group_channels = p.channels / p.num_groups;
    const uint g_c0 = g * group_channels;
    const uint valid_t = ((p.flags & MASKED_GN_FLAG_HAS_VALID_LEN) != 0u)
        ? min(valid_lens[b], p.seq_len)
        : p.seq_len;
    const ulong b_base = ulong(b) * ulong(p.seq_len) * ulong(p.channels);
    const ulong count = ulong(valid_t) * ulong(group_channels);

    if (count == 0ul) {
        const ulong total = ulong(p.seq_len) * ulong(group_channels);
        for (ulong idx = ulong(tid); idx < total; idx += 256ul) {
            const uint t = uint(idx / ulong(group_channels));
            const uint c_local = uint(idx % ulong(group_channels));
            out[b_base + ulong(t) * ulong(p.channels) + ulong(g_c0 + c_local)] = 0.0f;
        }
        return;
    }

    threadgroup float sg_sum_buf[8];
    threadgroup float sg_sq_buf[8];

    const bool vec4_ok = ((group_channels & 3u) == 0u) && ((p.channels & 3u) == 0u);

    // Pass 1: utterance-wide mean over `(valid_t, group_channels)`.
    float local_sum = 0.0f;
    if (vec4_ok) {
        const uint gc4 = group_channels >> 2u;
        const ulong count4 = ulong(valid_t) * ulong(gc4);
        for (ulong idx4 = ulong(tid); idx4 < count4; idx4 += 256ul) {
            const uint t = uint(idx4 / ulong(gc4));
            const uint c4 = uint(idx4 % ulong(gc4)) << 2u;
            const float4 v =
                *reinterpret_cast<device const float4*>(x + b_base + ulong(t) * ulong(p.channels) + ulong(g_c0 + c4));
            local_sum += (v.x + v.y) + (v.z + v.w);
        }
    } else {
        for (ulong idx = ulong(tid); idx < count; idx += 256ul) {
            const uint t = uint(idx / ulong(group_channels));
            const uint c_local = uint(idx % ulong(group_channels));
            local_sum += x[b_base + ulong(t) * ulong(p.channels) + ulong(g_c0 + c_local)];
        }
    }
    const float sg_sum = simd_sum(local_sum);
    if (lane == 0u) {
        sg_sum_buf[sg] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total_sum = 0.0f;
    for (uint s = 0u; s < 8u; ++s) {
        total_sum += sg_sum_buf[s];
    }
    const float inv_count = 1.0f / float(count);
    const float mean = total_sum * inv_count;

    // Pass 2: population variance (`unbiased = false`) into separate `sg_sq_buf`.
    float local_sq = 0.0f;
    if (vec4_ok) {
        const uint gc4 = group_channels >> 2u;
        const ulong count4 = ulong(valid_t) * ulong(gc4);
        for (ulong idx4 = ulong(tid); idx4 < count4; idx4 += 256ul) {
            const uint t = uint(idx4 / ulong(gc4));
            const uint c4 = uint(idx4 % ulong(gc4)) << 2u;
            const float4 v =
                *reinterpret_cast<device const float4*>(x + b_base + ulong(t) * ulong(p.channels) + ulong(g_c0 + c4));
            const float4 d = v - mean;
            local_sq += fma(d.x, d.x, fma(d.y, d.y, fma(d.z, d.z, d.w * d.w)));
        }
    } else {
        for (ulong idx = ulong(tid); idx < count; idx += 256ul) {
            const uint t = uint(idx / ulong(group_channels));
            const uint c_local = uint(idx % ulong(group_channels));
            const float d = x[b_base + ulong(t) * ulong(p.channels) + ulong(g_c0 + c_local)] - mean;
            local_sq = fma(d, d, local_sq);
        }
    }
    const float sg_sq = simd_sum(local_sq);
    if (lane == 0u) {
        sg_sq_buf[sg] = sg_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total_sq = 0.0f;
    for (uint s = 0u; s < 8u; ++s) {
        total_sq += sg_sq_buf[s];
    }
    const float var = total_sq * inv_count;
    const float inv_std = precise::rsqrt(var + p.eps);

    // Pass 3: affine transform on valid frames and zero padded frames (`t >= valid_t`).
    const bool has_affine = (p.flags & MASKED_GN_FLAG_HAS_AFFINE) != 0u;
    const bool w_f32 = (p.flags & MASKED_GN_FLAG_WEIGHT_F32) != 0u;
    const bool b_f32 = (p.flags & MASKED_GN_FLAG_BIAS_F32) != 0u;

    for (ulong idx = ulong(tid); idx < count; idx += 256ul) {
        const uint t = uint(idx / ulong(group_channels));
        const uint c_local = uint(idx % ulong(group_channels));
        const uint c = g_c0 + c_local;
        const ulong off = b_base + ulong(t) * ulong(p.channels) + ulong(c);
        const float norm = (x[off] - mean) * inv_std;
        if (has_affine) {
            const float w = conf_load_scalar(weight, ulong(c), w_f32);
            const float bias_v = conf_load_scalar(bias, ulong(c), b_f32);
            out[off] = fma(norm, w, bias_v);
        } else {
            out[off] = norm;
        }
    }

    if (valid_t < p.seq_len) {
        const ulong pad_count = ulong(p.seq_len - valid_t) * ulong(group_channels);
        for (ulong idx = ulong(tid); idx < pad_count; idx += 256ul) {
            const uint t = valid_t + uint(idx / ulong(group_channels));
            const uint c_local = uint(idx % ulong(group_channels));
            out[b_base + ulong(t) * ulong(p.channels) + ulong(g_c0 + c_local)] = 0.0f;
        }
    }
}
