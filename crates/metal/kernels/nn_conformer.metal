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
constant uint SWIGLU_BIAS_FLAG_INTERLEAVED_GATE_UP = 1u << 4;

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
                                          ulong gate_row_base,
                                          ulong up_row_base,
                                          uint c,
                                          uint flags) {
    float g = gate[gate_row_base + ulong(c)];
    float u = up[up_row_base + ulong(c)];
    if ((flags & SWIGLU_BIAS_FLAG_GATE_BIAS) != 0u) {
        g += conf_load_scalar(gate_bias, ulong(c), (flags & SWIGLU_BIAS_FLAG_GATE_BIAS_F32) != 0u);
    }
    if ((flags & SWIGLU_BIAS_FLAG_UP_BIAS) != 0u) {
        u += conf_load_scalar(up_bias, ulong(c), (flags & SWIGLU_BIAS_FLAG_UP_BIAS_F32) != 0u);
    }
    return conf_silu(g) * u;
}

// Grid: `(ceil(cols / 256), rows, 1)`, 64 threads/TG. Safe in-place when non-interleaved.
// When `SWIGLU_BIAS_FLAG_INTERLEAVED_GATE_UP` is set, `gate` holds `[rows, 2 * cols]`
// with row `r` laid out as `[gate[0..cols], up[0..cols]]` and `out` must be disjoint.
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
    const bool interleaved = (p.flags & SWIGLU_BIAS_FLAG_INTERLEAVED_GATE_UP) != 0u;
    const ulong out_row_base = ulong(row) * ulong(p.cols);
    const ulong gate_row_base = interleaved ? (out_row_base * 2ul) : out_row_base;
    const ulong up_row_base = interleaved ? (gate_row_base + ulong(p.cols)) : out_row_base;
    device const float* up_src = interleaved ? gate : up;
    const uint c_base = group.x * 256u + tid * 4u;
    if (c_base >= p.cols) {
        return;
    }
    if ((p.cols & 3u) == 0u && c_base + 3u < p.cols) {
        float4 g = *reinterpret_cast<device const float4*>(gate + gate_row_base + ulong(c_base));
        float4 u = *reinterpret_cast<device const float4*>(up_src + up_row_base + ulong(c_base));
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
        *reinterpret_cast<device float4*>(out + out_row_base + ulong(c_base)) = y;
        return;
    }
    for (uint j = 0u; j < 4u; ++j) {
        const uint c = c_base + j;
        if (c < p.cols) {
            out[out_row_base + ulong(c)] = conf_swiglu_bias_elem(
                gate, up_src, gate_bias, up_bias, gate_row_base, up_row_base, c, p.flags);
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
    const ulong out_row_base = ulong(row) * ulong(p.cols);
    const uint c_base = group.x * 256u + tid * 4u;
    if (c_base >= p.cols) {
        return;
    }
    const bool vec4 = ((p.cols & 3u) == 0u) && (c_base + 3u < p.cols);
    if (row >= p.rows) {
        if (vec4) {
            *reinterpret_cast<device half4*>(out + out_row_base + ulong(c_base)) = half4(0.0h);
        } else {
            for (uint j = 0u; j < 4u; ++j) {
                const uint c = c_base + j;
                if (c < p.cols) {
                    out[out_row_base + ulong(c)] = half(0.0f);
                }
            }
        }
        return;
    }
    const bool interleaved = (p.flags & SWIGLU_BIAS_FLAG_INTERLEAVED_GATE_UP) != 0u;
    const ulong gate_row_base = interleaved ? (out_row_base * 2ul) : out_row_base;
    const ulong up_row_base = interleaved ? (gate_row_base + ulong(p.cols)) : out_row_base;
    device const float* up_src = interleaved ? gate : up;
    if (vec4) {
        float4 g = *reinterpret_cast<device const float4*>(gate + gate_row_base + ulong(c_base));
        float4 u = *reinterpret_cast<device const float4*>(up_src + up_row_base + ulong(c_base));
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
        const float4 y = clamp(float4(conf_silu(g.x) * u.x,
                                      conf_silu(g.y) * u.y,
                                      conf_silu(g.z) * u.z,
                                      conf_silu(g.w) * u.w),
                               float4(-65504.0f),
                               float4(65504.0f));
        *reinterpret_cast<device half4*>(out + out_row_base + ulong(c_base)) = half4(y);
        return;
    }
    for (uint j = 0u; j < 4u; ++j) {
        const uint c = c_base + j;
        if (c < p.cols) {
            const float v = conf_swiglu_bias_elem(
                gate, up_src, gate_bias, up_bias, gate_row_base, up_row_base, c, p.flags);
            out[out_row_base + ulong(c)] = half(clamp(v, -65504.0f, 65504.0f));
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
// 6. Utterance-wide two-pass FP32 masked GroupNorm
//    (`masked_group_norm_f32` single-TG + multi-TG `{sum,var,scale}_f32`)
// ---------------------------------------------------------------------------

constant uint MASKED_GN_FLAG_WEIGHT_F32 = 1u << 0;
constant uint MASKED_GN_FLAG_BIAS_F32 = 1u << 1;
constant uint MASKED_GN_FLAG_HAS_AFFINE = 1u << 2;
constant uint MASKED_GN_FLAG_HAS_VALID_LEN = 1u << 3;
constant uint MASKED_GN_T_BLOCK = 32u;

struct MaskedGroupNormParams {
    uint batch_size;
    uint seq_len;
    uint channels;
    uint num_groups;
    float eps;
    uint flags;
    uint t_blocks;
    uint pad1;
};

static inline void masked_gn_thread_layout(uint cols,
                                           uint tid,
                                           thread uint& rows_per_step,
                                           thread uint& threads_per_row,
                                           thread uint& row_lane,
                                           thread uint& col_lane) {
    uint shift_tpr;
    if (cols <= 32u) {
        rows_per_step = 8u;
        threads_per_row = 32u;
        shift_tpr = 5u;
    } else if (cols <= 64u) {
        rows_per_step = 4u;
        threads_per_row = 64u;
        shift_tpr = 6u;
    } else if (cols <= 128u) {
        rows_per_step = 2u;
        threads_per_row = 128u;
        shift_tpr = 7u;
    } else {
        rows_per_step = 1u;
        threads_per_row = 256u;
        shift_tpr = 8u;
    }
    row_lane = tid >> shift_tpr;
    col_lane = tid & (threads_per_row - 1u);
}

static inline float4 conf_load_vec4(device const uchar* buf, ulong elem_off, bool is_f32) {
    if (is_f32) {
        return *reinterpret_cast<device const float4*>(buf + (elem_off << 2ul));
    }
    return float4(*reinterpret_cast<device const bfloat4*>(buf + (elem_off << 1ul)));
}

static inline float masked_gn_reduce_partials(device const float* partials,
                                              ulong base,
                                              uint n_blocks,
                                              uint tid,
                                              uint sg,
                                              uint lane,
                                              threadgroup float* sg_buf) {
    float acc = 0.0f;
    for (uint i = tid; i < n_blocks; i += 256u) {
        acc += partials[base + ulong(i)];
    }
    const float sg_val = simd_sum(acc);
    if (lane == 0u) {
        sg_buf[sg] = sg_val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint s = 0u; s < 8u; ++s) {
        total += sg_buf[s];
    }
    return total;
}

// Grid: `(num_groups, batch_size, 1)`, 256 threads/TG (8 SG x 32).
// Static TG SRAM: separate `sg_sum_buf[8]` + `sg_sq_buf[8]` = 64 B (zero WAR race).
// Division-free 2D row/col loop. Safe in-place (`out == x`).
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
    const bool vec4_ok = ((group_channels & 3u) == 0u) && ((p.channels & 3u) == 0u);
    const uint gc4 = group_channels >> 2u;
    const uint cols = vec4_ok ? gc4 : group_channels;

    uint rows_per_step, threads_per_row, row_lane, col_lane;
    masked_gn_thread_layout(cols, tid, rows_per_step, threads_per_row, row_lane, col_lane);

    if (count == 0ul) {
        if (vec4_ok) {
            for (uint t = row_lane; t < p.seq_len; t += rows_per_step) {
                const ulong row_off = b_base + ulong(t) * ulong(p.channels) + ulong(g_c0);
                for (uint c4 = col_lane; c4 < gc4; c4 += threads_per_row) {
                    *reinterpret_cast<device float4*>(out + row_off + (ulong(c4) << 2ul)) = float4(0.0f);
                }
            }
        } else {
            for (uint t = row_lane; t < p.seq_len; t += rows_per_step) {
                const ulong row_off = b_base + ulong(t) * ulong(p.channels) + ulong(g_c0);
                for (uint c_local = col_lane; c_local < group_channels; c_local += threads_per_row) {
                    out[row_off + ulong(c_local)] = 0.0f;
                }
            }
        }
        return;
    }

    threadgroup float sg_sum_buf[8];
    threadgroup float sg_sq_buf[8];

    // Pass 1: utterance-wide mean over `(valid_t, group_channels)`.
    float local_sum = 0.0f;
    if (vec4_ok) {
        for (uint t = row_lane; t < valid_t; t += rows_per_step) {
            const ulong row_off = b_base + ulong(t) * ulong(p.channels) + ulong(g_c0);
            for (uint c4 = col_lane; c4 < gc4; c4 += threads_per_row) {
                const float4 v = *reinterpret_cast<device const float4*>(x + row_off + (ulong(c4) << 2ul));
                local_sum += (v.x + v.y) + (v.z + v.w);
            }
        }
    } else {
        for (uint t = row_lane; t < valid_t; t += rows_per_step) {
            const ulong row_off = b_base + ulong(t) * ulong(p.channels) + ulong(g_c0);
            for (uint c_local = col_lane; c_local < group_channels; c_local += threads_per_row) {
                local_sum += x[row_off + ulong(c_local)];
            }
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
        for (uint t = row_lane; t < valid_t; t += rows_per_step) {
            const ulong row_off = b_base + ulong(t) * ulong(p.channels) + ulong(g_c0);
            for (uint c4 = col_lane; c4 < gc4; c4 += threads_per_row) {
                const float4 v = *reinterpret_cast<device const float4*>(x + row_off + (ulong(c4) << 2ul));
                const float4 d = v - mean;
                local_sq += fma(d.x, d.x, fma(d.y, d.y, fma(d.z, d.z, d.w * d.w)));
            }
        }
    } else {
        for (uint t = row_lane; t < valid_t; t += rows_per_step) {
            const ulong row_off = b_base + ulong(t) * ulong(p.channels) + ulong(g_c0);
            for (uint c_local = col_lane; c_local < group_channels; c_local += threads_per_row) {
                const float d = x[row_off + ulong(c_local)] - mean;
                local_sq = fma(d, d, local_sq);
            }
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

    if (vec4_ok) {
        for (uint t = row_lane; t < valid_t; t += rows_per_step) {
            const ulong row_off = b_base + ulong(t) * ulong(p.channels) + ulong(g_c0);
            for (uint c4 = col_lane; c4 < gc4; c4 += threads_per_row) {
                const ulong c_off = ulong(c4) << 2ul;
                const float4 v = *reinterpret_cast<device const float4*>(x + row_off + c_off);
                float4 norm = (v - mean) * inv_std;
                if (has_affine) {
                    const float4 w = conf_load_vec4(weight, ulong(g_c0) + c_off, w_f32);
                    const float4 bias_v = conf_load_vec4(bias, ulong(g_c0) + c_off, b_f32);
                    norm = fma(norm, w, bias_v);
                }
                *reinterpret_cast<device float4*>(out + row_off + c_off) = norm;
            }
        }
        for (uint t = valid_t + row_lane; t < p.seq_len; t += rows_per_step) {
            const ulong row_off = b_base + ulong(t) * ulong(p.channels) + ulong(g_c0);
            for (uint c4 = col_lane; c4 < gc4; c4 += threads_per_row) {
                *reinterpret_cast<device float4*>(out + row_off + (ulong(c4) << 2ul)) = float4(0.0f);
            }
        }
    } else {
        for (uint t = row_lane; t < valid_t; t += rows_per_step) {
            const ulong row_off = b_base + ulong(t) * ulong(p.channels) + ulong(g_c0);
            for (uint c_local = col_lane; c_local < group_channels; c_local += threads_per_row) {
                const uint c = g_c0 + c_local;
                const float norm = (x[row_off + ulong(c_local)] - mean) * inv_std;
                if (has_affine) {
                    const float w = conf_load_scalar(weight, ulong(c), w_f32);
                    const float bias_v = conf_load_scalar(bias, ulong(c), b_f32);
                    out[row_off + ulong(c_local)] = fma(norm, w, bias_v);
                } else {
                    out[row_off + ulong(c_local)] = norm;
                }
            }
        }
        for (uint t = valid_t + row_lane; t < p.seq_len; t += rows_per_step) {
            const ulong row_off = b_base + ulong(t) * ulong(p.channels) + ulong(g_c0);
            for (uint c_local = col_lane; c_local < group_channels; c_local += threads_per_row) {
                out[row_off + ulong(c_local)] = 0.0f;
            }
        }
    }
}

// Multi-TG Pass 1: partial sum per `MASKED_GN_T_BLOCK`-frame tile.
// Grid: `(t_blocks, num_groups, batch_size)`, 256 threads/TG.
kernel void masked_group_norm_sum_f32(device const float* x [[buffer(0)]],
                                      device const uint* valid_lens [[buffer(1)]],
                                      device float* scratch [[buffer(2)]],
                                      constant MaskedGroupNormParams& p [[buffer(3)]],
                                      uint3 group [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]],
                                      uint sg [[simdgroup_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]]) {
    const uint tb = group.x;
    const uint g = group.y;
    const uint b = group.z;
    if (tb >= p.t_blocks || g >= p.num_groups || b >= p.batch_size || p.num_groups == 0u
        || p.channels == 0u || (p.channels % p.num_groups) != 0u) {
        return;
    }

    const ulong part_idx = (ulong(b) * ulong(p.num_groups) + ulong(g)) * ulong(p.t_blocks) + ulong(tb);
    const uint valid_t = ((p.flags & MASKED_GN_FLAG_HAS_VALID_LEN) != 0u)
        ? min(valid_lens[b], p.seq_len)
        : p.seq_len;
    const uint t_start = tb * MASKED_GN_T_BLOCK;
    if (t_start >= valid_t) {
        if (tid == 0u) {
            scratch[part_idx] = 0.0f;
        }
        return;
    }

    const uint t_end = min(t_start + MASKED_GN_T_BLOCK, valid_t);
    const uint group_channels = p.channels / p.num_groups;
    const uint g_c0 = g * group_channels;
    const ulong b_base = ulong(b) * ulong(p.seq_len) * ulong(p.channels);
    const bool vec4_ok = ((group_channels & 3u) == 0u) && ((p.channels & 3u) == 0u);
    const uint gc4 = group_channels >> 2u;
    const uint cols = vec4_ok ? gc4 : group_channels;

    uint rows_per_step, threads_per_row, row_lane, col_lane;
    masked_gn_thread_layout(cols, tid, rows_per_step, threads_per_row, row_lane, col_lane);

    float local_sum = 0.0f;
    if (vec4_ok) {
        for (uint t = t_start + row_lane; t < t_end; t += rows_per_step) {
            const ulong row_off = b_base + ulong(t) * ulong(p.channels) + ulong(g_c0);
            for (uint c4 = col_lane; c4 < gc4; c4 += threads_per_row) {
                const float4 v = *reinterpret_cast<device const float4*>(x + row_off + (ulong(c4) << 2ul));
                local_sum += (v.x + v.y) + (v.z + v.w);
            }
        }
    } else {
        for (uint t = t_start + row_lane; t < t_end; t += rows_per_step) {
            const ulong row_off = b_base + ulong(t) * ulong(p.channels) + ulong(g_c0);
            for (uint c_local = col_lane; c_local < group_channels; c_local += threads_per_row) {
                local_sum += x[row_off + ulong(c_local)];
            }
        }
    }

    threadgroup float sg_sum_buf[8];
    const float sg_sum = simd_sum(local_sum);
    if (lane == 0u) {
        sg_sum_buf[sg] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float total = 0.0f;
        for (uint s = 0u; s < 8u; ++s) {
            total += sg_sum_buf[s];
        }
        scratch[part_idx] = total;
    }
}

// Multi-TG Pass 2: reduce partial sums -> `mean` and accumulate partial `(x - mean)^2`.
// Grid: `(t_blocks, num_groups, batch_size)`, 256 threads/TG.
kernel void masked_group_norm_var_f32(device const float* x [[buffer(0)]],
                                      device const uint* valid_lens [[buffer(1)]],
                                      device float* scratch [[buffer(2)]],
                                      constant MaskedGroupNormParams& p [[buffer(3)]],
                                      uint3 group [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]],
                                      uint sg [[simdgroup_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]]) {
    const uint tb = group.x;
    const uint g = group.y;
    const uint b = group.z;
    if (tb >= p.t_blocks || g >= p.num_groups || b >= p.batch_size || p.num_groups == 0u
        || p.channels == 0u || (p.channels % p.num_groups) != 0u) {
        return;
    }

    const ulong total_partials = ulong(p.batch_size) * ulong(p.num_groups) * ulong(p.t_blocks);
    const ulong group_base = (ulong(b) * ulong(p.num_groups) + ulong(g)) * ulong(p.t_blocks);
    const ulong sq_idx = total_partials + group_base + ulong(tb);
    const uint valid_t = ((p.flags & MASKED_GN_FLAG_HAS_VALID_LEN) != 0u)
        ? min(valid_lens[b], p.seq_len)
        : p.seq_len;
    const uint t_start = tb * MASKED_GN_T_BLOCK;
    if (t_start >= valid_t) {
        if (tid == 0u) {
            scratch[sq_idx] = 0.0f;
        }
        return;
    }

    const uint group_channels = p.channels / p.num_groups;
    const ulong count = ulong(valid_t) * ulong(group_channels);
    threadgroup float sg_buf[8];
    const float total_sum =
        masked_gn_reduce_partials(scratch, group_base, p.t_blocks, tid, sg, lane, sg_buf);
    const float mean = total_sum / float(count);

    const uint t_end = min(t_start + MASKED_GN_T_BLOCK, valid_t);
    const uint g_c0 = g * group_channels;
    const ulong b_base = ulong(b) * ulong(p.seq_len) * ulong(p.channels);
    const bool vec4_ok = ((group_channels & 3u) == 0u) && ((p.channels & 3u) == 0u);
    const uint gc4 = group_channels >> 2u;
    const uint cols = vec4_ok ? gc4 : group_channels;

    uint rows_per_step, threads_per_row, row_lane, col_lane;
    masked_gn_thread_layout(cols, tid, rows_per_step, threads_per_row, row_lane, col_lane);

    float local_sq = 0.0f;
    if (vec4_ok) {
        for (uint t = t_start + row_lane; t < t_end; t += rows_per_step) {
            const ulong row_off = b_base + ulong(t) * ulong(p.channels) + ulong(g_c0);
            for (uint c4 = col_lane; c4 < gc4; c4 += threads_per_row) {
                const float4 v = *reinterpret_cast<device const float4*>(x + row_off + (ulong(c4) << 2ul));
                const float4 d = v - mean;
                local_sq += fma(d.x, d.x, fma(d.y, d.y, fma(d.z, d.z, d.w * d.w)));
            }
        }
    } else {
        for (uint t = t_start + row_lane; t < t_end; t += rows_per_step) {
            const ulong row_off = b_base + ulong(t) * ulong(p.channels) + ulong(g_c0);
            for (uint c_local = col_lane; c_local < group_channels; c_local += threads_per_row) {
                const float d = x[row_off + ulong(c_local)] - mean;
                local_sq = fma(d, d, local_sq);
            }
        }
    }

    threadgroup float sg_sq_buf[8];
    const float sg_sq = simd_sum(local_sq);
    if (lane == 0u) {
        sg_sq_buf[sg] = sg_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float total_sq = 0.0f;
        for (uint s = 0u; s < 8u; ++s) {
            total_sq += sg_sq_buf[s];
        }
        scratch[sq_idx] = total_sq;
    }
}

// Multi-TG Pass 3: reduce `(mean, inv_std)` and apply affine normalization + pad zeroing.
// Grid: `(t_blocks, num_groups, batch_size)`, 256 threads/TG. Safe in-place (`out == x`).
kernel void masked_group_norm_scale_f32(device const float* x [[buffer(0)]],
                                        device const uchar* weight [[buffer(1)]],
                                        device const uchar* bias [[buffer(2)]],
                                        device const uint* valid_lens [[buffer(3)]],
                                        device const float* scratch [[buffer(4)]],
                                        device float* out [[buffer(5)]],
                                        constant MaskedGroupNormParams& p [[buffer(6)]],
                                        uint3 group [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]],
                                        uint sg [[simdgroup_index_in_threadgroup]],
                                        uint lane [[thread_index_in_simdgroup]]) {
    const uint tb = group.x;
    const uint g = group.y;
    const uint b = group.z;
    if (tb >= p.t_blocks || g >= p.num_groups || b >= p.batch_size || p.num_groups == 0u
        || p.channels == 0u || (p.channels % p.num_groups) != 0u) {
        return;
    }

    const uint t_start = tb * MASKED_GN_T_BLOCK;
    if (t_start >= p.seq_len) {
        return;
    }
    const uint t_end = min(t_start + MASKED_GN_T_BLOCK, p.seq_len);
    const uint valid_t = ((p.flags & MASKED_GN_FLAG_HAS_VALID_LEN) != 0u)
        ? min(valid_lens[b], p.seq_len)
        : p.seq_len;
    const uint group_channels = p.channels / p.num_groups;
    const uint g_c0 = g * group_channels;
    const ulong b_base = ulong(b) * ulong(p.seq_len) * ulong(p.channels);
    const bool vec4_ok = ((group_channels & 3u) == 0u) && ((p.channels & 3u) == 0u);
    const uint gc4 = group_channels >> 2u;
    const uint cols = vec4_ok ? gc4 : group_channels;

    uint rows_per_step, threads_per_row, row_lane, col_lane;
    masked_gn_thread_layout(cols, tid, rows_per_step, threads_per_row, row_lane, col_lane);

    if (t_start >= valid_t || valid_t == 0u) {
        if (vec4_ok) {
            for (uint t = t_start + row_lane; t < t_end; t += rows_per_step) {
                const ulong row_off = b_base + ulong(t) * ulong(p.channels) + ulong(g_c0);
                for (uint c4 = col_lane; c4 < gc4; c4 += threads_per_row) {
                    *reinterpret_cast<device float4*>(out + row_off + (ulong(c4) << 2ul)) = float4(0.0f);
                }
            }
        } else {
            for (uint t = t_start + row_lane; t < t_end; t += rows_per_step) {
                const ulong row_off = b_base + ulong(t) * ulong(p.channels) + ulong(g_c0);
                for (uint c_local = col_lane; c_local < group_channels; c_local += threads_per_row) {
                    out[row_off + ulong(c_local)] = 0.0f;
                }
            }
        }
        return;
    }

    const ulong total_partials = ulong(p.batch_size) * ulong(p.num_groups) * ulong(p.t_blocks);
    const ulong group_base = (ulong(b) * ulong(p.num_groups) + ulong(g)) * ulong(p.t_blocks);
    const ulong count = ulong(valid_t) * ulong(group_channels);
    const float inv_count = 1.0f / float(count);

    threadgroup float sg_sum_buf[8];
    threadgroup float sg_sq_buf[8];
    const float total_sum =
        masked_gn_reduce_partials(scratch, group_base, p.t_blocks, tid, sg, lane, sg_sum_buf);
    const float total_sq = masked_gn_reduce_partials(
        scratch, total_partials + group_base, p.t_blocks, tid, sg, lane, sg_sq_buf);
    const float mean = total_sum * inv_count;
    const float inv_std = precise::rsqrt(total_sq * inv_count + p.eps);

    const uint valid_end = min(t_end, valid_t);
    const bool has_affine = (p.flags & MASKED_GN_FLAG_HAS_AFFINE) != 0u;
    const bool w_f32 = (p.flags & MASKED_GN_FLAG_WEIGHT_F32) != 0u;
    const bool b_f32 = (p.flags & MASKED_GN_FLAG_BIAS_F32) != 0u;

    if (vec4_ok) {
        for (uint t = t_start + row_lane; t < valid_end; t += rows_per_step) {
            const ulong row_off = b_base + ulong(t) * ulong(p.channels) + ulong(g_c0);
            for (uint c4 = col_lane; c4 < gc4; c4 += threads_per_row) {
                const ulong c_off = ulong(c4) << 2ul;
                const float4 v = *reinterpret_cast<device const float4*>(x + row_off + c_off);
                float4 norm = (v - mean) * inv_std;
                if (has_affine) {
                    const float4 w = conf_load_vec4(weight, ulong(g_c0) + c_off, w_f32);
                    const float4 bias_v = conf_load_vec4(bias, ulong(g_c0) + c_off, b_f32);
                    norm = fma(norm, w, bias_v);
                }
                *reinterpret_cast<device float4*>(out + row_off + c_off) = norm;
            }
        }
        for (uint t = valid_end + row_lane; t < t_end; t += rows_per_step) {
            const ulong row_off = b_base + ulong(t) * ulong(p.channels) + ulong(g_c0);
            for (uint c4 = col_lane; c4 < gc4; c4 += threads_per_row) {
                *reinterpret_cast<device float4*>(out + row_off + (ulong(c4) << 2ul)) = float4(0.0f);
            }
        }
    } else {
        for (uint t = t_start + row_lane; t < valid_end; t += rows_per_step) {
            const ulong row_off = b_base + ulong(t) * ulong(p.channels) + ulong(g_c0);
            for (uint c_local = col_lane; c_local < group_channels; c_local += threads_per_row) {
                const uint c = g_c0 + c_local;
                const float norm = (x[row_off + ulong(c_local)] - mean) * inv_std;
                if (has_affine) {
                    const float w = conf_load_scalar(weight, ulong(c), w_f32);
                    const float bias_v = conf_load_scalar(bias, ulong(c), b_f32);
                    out[row_off + ulong(c_local)] = fma(norm, w, bias_v);
                } else {
                    out[row_off + ulong(c_local)] = norm;
                }
            }
        }
        for (uint t = valid_end + row_lane; t < t_end; t += rows_per_step) {
            const ulong row_off = b_base + ulong(t) * ulong(p.channels) + ulong(g_c0);
            for (uint c_local = col_lane; c_local < group_channels; c_local += threads_per_row) {
                out[row_off + ulong(c_local)] = 0.0f;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 7. Row-wise exact log-softmax with sparse target-column gather
//    (`log_softmax_gather_cols_f32`)
// ---------------------------------------------------------------------------

struct LogSoftmaxGatherParams {
    uint rows;
    uint vocab_size;
    uint num_cols;
    uint pad0;
};

// Grid: `(rows, 1, 1)`, 256 threads/TG (8 SG x 32).
// Computes exact full-vocabulary `log_softmax(logits[r, :])` over `vocab_size`
// classes on GPU and writes only the `num_cols` target columns `col_ids[j]`
// into `out[r, j]`, avoiding full-vocab D2H readback and scalar CPU `exp()`.
kernel void log_softmax_gather_cols_f32(device const float* logits [[buffer(0)]],
                                        device const uint* col_ids [[buffer(1)]],
                                        device float* out [[buffer(2)]],
                                        constant LogSoftmaxGatherParams& p [[buffer(3)]],
                                        uint row_idx [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]],
                                        uint sg [[simdgroup_index_in_threadgroup]],
                                        uint lane [[thread_index_in_simdgroup]]) {
    if (row_idx >= p.rows || p.vocab_size == 0u || p.num_cols == 0u) {
        return;
    }

    device const float* row = logits + ulong(row_idx) * ulong(p.vocab_size);
    threadgroup float sg_max_buf[8];
    threadgroup float sg_sum_buf[8];

    // Pass 1: row maximum.
    float local_max = -INFINITY;
    for (uint c = tid; c < p.vocab_size; c += 256u) {
        local_max = fmax(local_max, row[c]);
    }
    const float sg_max = simd_max(local_max);
    if (lane == 0u) {
        sg_max_buf[sg] = sg_max;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float row_max = -INFINITY;
    for (uint s = 0u; s < 8u; ++s) {
        row_max = fmax(row_max, sg_max_buf[s]);
    }

    // Pass 2: sum(exp(x - row_max)) using precise::exp/log (safe under -ffast-math).
    float local_sum = 0.0f;
    for (uint c = tid; c < p.vocab_size; c += 256u) {
        local_sum += precise::exp(row[c] - row_max);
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
    const float lse = row_max + precise::log(total_sum);

    // Pass 3: gather target columns.
    device float* out_row = out + ulong(row_idx) * ulong(p.num_cols);
    for (uint j = tid; j < p.num_cols; j += 256u) {
        const uint col = col_ids[j];
        out_row[j] = (col < p.vocab_size) ? (row[col] - lse) : -INFINITY;
    }
}

// ---------------------------------------------------------------------------
// 8. Batched decoder fused self-KV cache write (RMSNorm + NeoX RoPE + scatter),
//    1-pass register-resident GQA causal self-attention, batched cross-attention,
//    and strided row gather
// ---------------------------------------------------------------------------

struct SelfKvCacheWriteParams {
    uint batch_size;
    uint q_len;
    uint num_kv_heads;
    uint head_dim;
    uint pos;
    uint max_seq;
    float eps;
    float rope_theta;
};

// Grid: `(num_kv_heads, q_len, batch_size)`, 32 threads/TG (1 SG).
// Fuses per-head RMSNorm + NeoX `rotate_half` RoPE on K and scatters both K and V
// from contiguous `[B, q_len, num_kv_heads, head_dim]` into
// `[B, max_seq, num_kv_heads, head_dim]` at sequence slot `pos + t`.
kernel void self_kv_cache_write_f32(device const float* k_in [[buffer(0)]],
                                    device const float* v_in [[buffer(1)]],
                                    device const float* k_norm_weight [[buffer(2)]],
                                    device float* k_cache [[buffer(3)]],
                                    device float* v_cache [[buffer(4)]],
                                    constant SelfKvCacheWriteParams& p [[buffer(5)]],
                                    uint3 group [[threadgroup_position_in_grid]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    const uint h = group.x;
    const uint t = group.y;
    const uint b = group.z;
    if (h >= p.num_kv_heads || t >= p.q_len || b >= p.batch_size
        || p.head_dim == 0u || (p.head_dim & 1u) != 0u || p.pos + t >= p.max_seq) {
        return;
    }

    const ulong src_row = ulong(b) * ulong(p.q_len) + ulong(t);
    const ulong src_base = (src_row * ulong(p.num_kv_heads) + ulong(h)) * ulong(p.head_dim);
    const ulong dst_row = ulong(b) * ulong(p.max_seq) + ulong(p.pos + t);
    const ulong dst_base = (dst_row * ulong(p.num_kv_heads) + ulong(h)) * ulong(p.head_dim);

    float sq = 0.0f;
    for (uint d = lane; d < p.head_dim; d += 32u) {
        const float kv = k_in[src_base + ulong(d)];
        sq = fma(kv, kv, sq);
    }
    const float rrms = precise::rsqrt(simd_sum(sq) / float(p.head_dim) + p.eps);

    const uint half_d = p.head_dim >> 1u;
    const float pos_f = float(p.pos + t);
    const float inv_rot = 1.0f / float(p.head_dim);
    for (uint i = lane; i < half_d; i += 32u) {
        const float x0 = k_in[src_base + ulong(i)] * rrms * k_norm_weight[i];
        const float x1 = k_in[src_base + ulong(i + half_d)] * rrms * k_norm_weight[i + half_d];
        const float inv_freq = 1.0f / precise::pow(p.rope_theta, float(2u * i) * inv_rot);
        const float angle = pos_f * inv_freq;
        const float c = precise::cos(angle);
        const float s = precise::sin(angle);
        k_cache[dst_base + ulong(i)] = fma(x0, c, -x1 * s);
        k_cache[dst_base + ulong(i + half_d)] = fma(x1, c, x0 * s);
        v_cache[dst_base + ulong(i)] = v_in[src_base + ulong(i)];
        v_cache[dst_base + ulong(i + half_d)] = v_in[src_base + ulong(i + half_d)];
    }
}

struct DecodeCausalAttnParams {
    uint batch_size;
    uint q_len;
    uint num_q_heads;
    uint num_kv_heads;
    uint head_dim;
    uint pos;
    uint max_seq;
    float scale;
};

// Grid: `(num_q_heads, q_len, batch_size)`, 128 threads/TG (4 SG x 32).
// 1-pass online-softmax GQA causal attention. For `head_dim == 128`, keeps Q and
// running accumulator 100% register-resident in `float4` per lane (zero stack spill,
// coalesced 128-bit loads, 4 SGs splitting the KV timeline and merging in 2.1 KiB SRAM).
kernel void decode_causal_attn_online_f32(device const float* q [[buffer(0)]],
                                          device const float* k_cache [[buffer(1)]],
                                          device const float* v_cache [[buffer(2)]],
                                          device float* out [[buffer(3)]],
                                          constant DecodeCausalAttnParams& p [[buffer(4)]],
                                          uint3 group [[threadgroup_position_in_grid]],
                                          uint sg [[simdgroup_index_in_threadgroup]],
                                          uint lane [[thread_index_in_simdgroup]]) {
    const uint qh = group.x;
    const uint qi = group.y;
    const uint b = group.z;
    if (qh >= p.num_q_heads || qi >= p.q_len || b >= p.batch_size
        || p.num_kv_heads == 0u || p.head_dim == 0u) {
        return;
    }

    const uint kv_len = min(p.pos + qi + 1u, p.max_seq);
    const uint heads_per_kv = max(p.num_q_heads / p.num_kv_heads, 1u);
    const uint kvh = qh / heads_per_kv;
    const ulong q_row = ulong(b) * ulong(p.q_len) + ulong(qi);
    const ulong q_base = (q_row * ulong(p.num_q_heads) + ulong(qh)) * ulong(p.head_dim);
    const ulong kv_stride_t = ulong(p.num_kv_heads) * ulong(p.head_dim);
    const ulong kv_b_base = ulong(b) * ulong(p.max_seq) * kv_stride_t + ulong(kvh) * ulong(p.head_dim);

    if (p.head_dim == 128u) {
        const float4 qv = *reinterpret_cast<device const float4*>(q + q_base + (ulong(lane) << 2ul));
        float m_sg = -INFINITY;
        float l_sg = 0.0f;
        float4 acc = float4(0.0f);

        for (uint t = sg; t < kv_len; t += 4u) {
            const ulong kv_off = kv_b_base + ulong(t) * kv_stride_t + (ulong(lane) << 2ul);
            const float4 kv = *reinterpret_cast<device const float4*>(k_cache + kv_off);
            const float score = simd_sum(dot(qv, kv)) * p.scale;
            const float m_new = fmax(m_sg, score);
            const float alpha = (m_sg > -INFINITY) ? precise::exp(m_sg - m_new) : 0.0f;
            const float prob = precise::exp(score - m_new);
            l_sg = fma(l_sg, alpha, prob);
            m_sg = m_new;
            const float4 vv = *reinterpret_cast<device const float4*>(v_cache + kv_off);
            acc = fma(vv, float4(prob), acc * alpha);
        }

        threadgroup float sg_m[4];
        threadgroup float sg_l[4];
        threadgroup float4 sg_acc[4][32];
        if (lane == 0u) {
            sg_m[sg] = m_sg;
            sg_l[sg] = l_sg;
        }
        sg_acc[sg][lane] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            float m_all = fmax(fmax(sg_m[0], sg_m[1]), fmax(sg_m[2], sg_m[3]));
            float l_all = 0.0f;
            float4 out_v = float4(0.0f);
            for (uint s = 0u; s < 4u; ++s) {
                if (sg_l[s] > 0.0f) {
                    const float w = precise::exp(sg_m[s] - m_all);
                    l_all = fma(sg_l[s], w, l_all);
                    out_v = fma(sg_acc[s][lane], float4(w), out_v);
                }
            }
            const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
            *reinterpret_cast<device float4*>(out + q_base + (ulong(lane) << 2ul)) = out_v * inv_l;
        }
        return;
    }

    // Generic fallback for head_dim != 128 (up to 256).
    const uint d_cap = min(p.head_dim, 256u);
    float q_reg[8];
    float acc_reg[8];
    for (uint i = 0u; i < 8u; ++i) {
        const uint d = lane + i * 32u;
        q_reg[i] = (d < d_cap) ? q[q_base + ulong(d)] : 0.0f;
        acc_reg[i] = 0.0f;
    }
    float m_sg = -INFINITY;
    float l_sg = 0.0f;
    for (uint t = sg; t < kv_len; t += 4u) {
        const ulong kv_off = kv_b_base + ulong(t) * kv_stride_t;
        float partial = 0.0f;
        for (uint i = 0u; i < 8u; ++i) {
            const uint d = lane + i * 32u;
            if (d < d_cap) {
                partial = fma(q_reg[i], k_cache[kv_off + ulong(d)], partial);
            }
        }
        const float score = simd_sum(partial) * p.scale;
        const float m_new = fmax(m_sg, score);
        const float alpha = (m_sg > -INFINITY) ? precise::exp(m_sg - m_new) : 0.0f;
        const float prob = precise::exp(score - m_new);
        l_sg = fma(l_sg, alpha, prob);
        m_sg = m_new;
        for (uint i = 0u; i < 8u; ++i) {
            const uint d = lane + i * 32u;
            if (d < d_cap) {
                acc_reg[i] = fma(v_cache[kv_off + ulong(d)], prob, acc_reg[i] * alpha);
            }
        }
    }

    threadgroup float sg_m[4];
    threadgroup float sg_l[4];
    threadgroup float sg_acc_s[4][256];
    if (lane == 0u) {
        sg_m[sg] = m_sg;
        sg_l[sg] = l_sg;
    }
    for (uint i = 0u; i < 8u; ++i) {
        const uint d = lane + i * 32u;
        if (d < d_cap) {
            sg_acc_s[sg][d] = acc_reg[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        const float m_all = fmax(fmax(sg_m[0], sg_m[1]), fmax(sg_m[2], sg_m[3]));
        float l_all = 0.0f;
        float w_arr[4];
        for (uint s = 0u; s < 4u; ++s) {
            w_arr[s] = (sg_l[s] > 0.0f) ? precise::exp(sg_m[s] - m_all) : 0.0f;
            l_all = fma(sg_l[s], w_arr[s], l_all);
        }
        const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
        for (uint i = 0u; i < 8u; ++i) {
            const uint d = lane + i * 32u;
            if (d < d_cap) {
                float v = 0.0f;
                for (uint s = 0u; s < 4u; ++s) {
                    v = fma(sg_acc_s[s][d], w_arr[s], v);
                }
                out[q_base + ulong(d)] = v * inv_l;
            }
        }
    }
}

struct DecodeCrossAttnParams {
    uint batch_size;
    uint q_len;
    uint enc_seq_len;
    uint num_heads;
    uint head_dim;
    float scale;
    uint pad0;
    uint pad1;
};

// Grid: `(num_heads, q_len, batch_size)`, 128 threads/TG (4 SG x 32).
// Batched 1-pass register-resident online-softmax cross-attention with per-batch
// `valid_kv_lens[b]`. Handles unequal encoder lengths in one dispatch.
kernel void decode_cross_attn_batched_f32(device const float* q [[buffer(0)]],
                                          device const float* k_cache [[buffer(1)]],
                                          device const float* v_cache [[buffer(2)]],
                                          device const uint* valid_kv_lens [[buffer(3)]],
                                          device float* out [[buffer(4)]],
                                          constant DecodeCrossAttnParams& p [[buffer(5)]],
                                          uint3 group [[threadgroup_position_in_grid]],
                                          uint sg [[simdgroup_index_in_threadgroup]],
                                          uint lane [[thread_index_in_simdgroup]]) {
    const uint h = group.x;
    const uint qi = group.y;
    const uint b = group.z;
    if (h >= p.num_heads || qi >= p.q_len || b >= p.batch_size || p.head_dim == 0u) {
        return;
    }

    const uint kv_len = min(valid_kv_lens[b], p.enc_seq_len);
    const ulong q_row = ulong(b) * ulong(p.q_len) + ulong(qi);
    const ulong q_base = (q_row * ulong(p.num_heads) + ulong(h)) * ulong(p.head_dim);
    const ulong kv_stride_t = ulong(p.num_heads) * ulong(p.head_dim);
    const ulong kv_b_base = ulong(b) * ulong(p.enc_seq_len) * kv_stride_t + ulong(h) * ulong(p.head_dim);

    if (p.head_dim == 128u) {
        if (kv_len == 0u) {
            if (sg == 0u) {
                *reinterpret_cast<device float4*>(out + q_base + (ulong(lane) << 2ul)) = float4(0.0f);
            }
            return;
        }
        const float4 qv = *reinterpret_cast<device const float4*>(q + q_base + (ulong(lane) << 2ul));
        float m_sg = -INFINITY;
        float l_sg = 0.0f;
        float4 acc = float4(0.0f);

        for (uint t = sg; t < kv_len; t += 4u) {
            const ulong kv_off = kv_b_base + ulong(t) * kv_stride_t + (ulong(lane) << 2ul);
            const float4 kv = *reinterpret_cast<device const float4*>(k_cache + kv_off);
            const float score = simd_sum(dot(qv, kv)) * p.scale;
            const float m_new = fmax(m_sg, score);
            const float alpha = (m_sg > -INFINITY) ? precise::exp(m_sg - m_new) : 0.0f;
            const float prob = precise::exp(score - m_new);
            l_sg = fma(l_sg, alpha, prob);
            m_sg = m_new;
            const float4 vv = *reinterpret_cast<device const float4*>(v_cache + kv_off);
            acc = fma(vv, float4(prob), acc * alpha);
        }

        threadgroup float sg_m[4];
        threadgroup float sg_l[4];
        threadgroup float4 sg_acc[4][32];
        if (lane == 0u) {
            sg_m[sg] = m_sg;
            sg_l[sg] = l_sg;
        }
        sg_acc[sg][lane] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            const float m_all = fmax(fmax(sg_m[0], sg_m[1]), fmax(sg_m[2], sg_m[3]));
            float l_all = 0.0f;
            float4 out_v = float4(0.0f);
            for (uint s = 0u; s < 4u; ++s) {
                if (sg_l[s] > 0.0f) {
                    const float w = precise::exp(sg_m[s] - m_all);
                    l_all = fma(sg_l[s], w, l_all);
                    out_v = fma(sg_acc[s][lane], float4(w), out_v);
                }
            }
            const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
            *reinterpret_cast<device float4*>(out + q_base + (ulong(lane) << 2ul)) = out_v * inv_l;
        }
        return;
    }

    const uint d_cap = min(p.head_dim, 256u);
    if (kv_len == 0u) {
        if (sg == 0u) {
            for (uint d = lane; d < d_cap; d += 32u) {
                out[q_base + ulong(d)] = 0.0f;
            }
        }
        return;
    }
    float q_reg[8];
    float acc_reg[8];
    for (uint i = 0u; i < 8u; ++i) {
        const uint d = lane + i * 32u;
        q_reg[i] = (d < d_cap) ? q[q_base + ulong(d)] : 0.0f;
        acc_reg[i] = 0.0f;
    }
    float m_sg = -INFINITY;
    float l_sg = 0.0f;
    for (uint t = sg; t < kv_len; t += 4u) {
        const ulong kv_off = kv_b_base + ulong(t) * kv_stride_t;
        float partial = 0.0f;
        for (uint i = 0u; i < 8u; ++i) {
            const uint d = lane + i * 32u;
            if (d < d_cap) {
                partial = fma(q_reg[i], k_cache[kv_off + ulong(d)], partial);
            }
        }
        const float score = simd_sum(partial) * p.scale;
        const float m_new = fmax(m_sg, score);
        const float alpha = (m_sg > -INFINITY) ? precise::exp(m_sg - m_new) : 0.0f;
        const float prob = precise::exp(score - m_new);
        l_sg = fma(l_sg, alpha, prob);
        m_sg = m_new;
        for (uint i = 0u; i < 8u; ++i) {
            const uint d = lane + i * 32u;
            if (d < d_cap) {
                acc_reg[i] = fma(v_cache[kv_off + ulong(d)], prob, acc_reg[i] * alpha);
            }
        }
    }

    threadgroup float sg_m[4];
    threadgroup float sg_l[4];
    threadgroup float sg_acc_s[4][256];
    if (lane == 0u) {
        sg_m[sg] = m_sg;
        sg_l[sg] = l_sg;
    }
    for (uint i = 0u; i < 8u; ++i) {
        const uint d = lane + i * 32u;
        if (d < d_cap) {
            sg_acc_s[sg][d] = acc_reg[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        const float m_all = fmax(fmax(sg_m[0], sg_m[1]), fmax(sg_m[2], sg_m[3]));
        float l_all = 0.0f;
        float w_arr[4];
        for (uint s = 0u; s < 4u; ++s) {
            w_arr[s] = (sg_l[s] > 0.0f) ? precise::exp(sg_m[s] - m_all) : 0.0f;
            l_all = fma(sg_l[s], w_arr[s], l_all);
        }
        const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
        for (uint i = 0u; i < 8u; ++i) {
            const uint d = lane + i * 32u;
            if (d < d_cap) {
                float v = 0.0f;
                for (uint s = 0u; s < 4u; ++s) {
                    v = fma(sg_acc_s[s][d], w_arr[s], v);
                }
                out[q_base + ulong(d)] = v * inv_l;
            }
        }
    }
}

struct GatherStridedRowsParams {
    uint batch_size;
    uint stride_rows;
    uint row_offset;
    uint cols;
};

// Grid: `(batch_size, 1, 1)`, 256 threads/TG.
// Extracts row `b * stride_rows + row_offset` for each batch item `b in 0..batch_size`
// into contiguous `[batch_size, cols]`.
kernel void gather_strided_rows_f32(device const float* src [[buffer(0)]],
                                    device float* dst [[buffer(1)]],
                                    constant GatherStridedRowsParams& p [[buffer(2)]],
                                    uint b [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]]) {
    if (b >= p.batch_size || p.row_offset >= p.stride_rows) {
        return;
    }
    const ulong src_off = (ulong(b) * ulong(p.stride_rows) + ulong(p.row_offset)) * ulong(p.cols);
    const ulong dst_off = ulong(b) * ulong(p.cols);
    if ((p.cols & 3u) == 0u) {
        const uint c4 = p.cols >> 2u;
        for (uint i = tid; i < c4; i += 256u) {
            *reinterpret_cast<device float4*>(dst + dst_off + (ulong(i) << 2ul)) =
                *reinterpret_cast<device const float4*>(src + src_off + (ulong(i) << 2ul));
        }
    } else {
        for (uint i = tid; i < p.cols; i += 256u) {
            dst[dst_off + ulong(i)] = src[src_off + ulong(i)];
        }
    }
}

// ---------------------------------------------------------------------------
// 9. Fused Stacked QKV / Cross-KV Split + Per-Head QK-RMSNorm + NeoX RoPE
// ---------------------------------------------------------------------------

constant uint QKV_SPLIT_FLAG_HAS_VALID_LEN = 1u << 0;
constant uint QKV_SPLIT_FLAG_HAS_QKV_BIAS = 1u << 1;
constant uint QKV_SPLIT_FLAG_BIAS_F32 = 1u << 2;

struct QkvSplitQkRmsNormRopeParams {
    uint batch_size;
    uint seq_len;
    uint num_q_heads;
    uint num_kv_heads;
    uint head_dim;
    uint rotary_dim;
    uint pos_offset;
    float eps;
    float rope_theta;
    uint flags;
    uint pad0;
    uint pad1;
};

static inline void conf_head_rmsnorm_rope_f32(device const float* src_head,
                                              device const uchar* bias_ptr,
                                              ulong bias_col_base,
                                              bool has_bias,
                                              bool bias_f32,
                                              device const float* norm_w,
                                              device float* dst_head,
                                              uint head_dim,
                                              uint rotary_dim,
                                              float pos,
                                              float eps,
                                              float rope_theta,
                                              uint lane) {
    float sq = 0.0f;
    for (uint d = lane; d < head_dim; d += 32u) {
        float v = src_head[d];
        if (has_bias) {
            v += conf_load_scalar(bias_ptr, bias_col_base + ulong(d), bias_f32);
        }
        sq = fma(v, v, sq);
    }
    const float rrms = precise::rsqrt(simd_sum(sq) / float(head_dim) + eps);

    const uint half_rot = rotary_dim >> 1u;
    if (half_rot > 0u) {
        const float inv_rot = 1.0f / float(rotary_dim);
        for (uint i = lane; i < half_rot; i += 32u) {
            float v0 = src_head[i];
            float v1 = src_head[i + half_rot];
            if (has_bias) {
                v0 += conf_load_scalar(bias_ptr, bias_col_base + ulong(i), bias_f32);
                v1 += conf_load_scalar(bias_ptr, bias_col_base + ulong(i + half_rot), bias_f32);
            }
            const float x0 = v0 * rrms * norm_w[i];
            const float x1 = v1 * rrms * norm_w[i + half_rot];
            const float angle = pos / precise::pow(rope_theta, float(2u * i) * inv_rot);
            const float c = precise::cos(angle);
            const float s = precise::sin(angle);
            dst_head[i] = fma(x0, c, -x1 * s);
            dst_head[i + half_rot] = fma(x1, c, x0 * s);
        }
    }
    for (uint d = rotary_dim + lane; d < head_dim; d += 32u) {
        float v = src_head[d];
        if (has_bias) {
            v += conf_load_scalar(bias_ptr, bias_col_base + ulong(d), bias_f32);
        }
        dst_head[d] = v * rrms * norm_w[d];
    }
}

// Grid: `(ceil((num_q_heads + 2 * num_kv_heads) / 8), seq_len, batch_size)`, 256 threads/TG.
// Splits stacked `[B * T, (num_q_heads + 2 * num_kv_heads) * head_dim]` into contiguous
// `q_out`, `k_out`, `v_out` while fusing optional additive bias, per-head QK-RMSNorm,
// optional NeoX RoPE, and padded-frame zeroing. Setting `num_q_heads = 0, rotary_dim = 0`
// handles stacked cross-attention `[K, V]` preparation in one dispatch.
kernel void qkv_split_qk_rmsnorm_rope_f32(device const float* qkv [[buffer(0)]],
                                          device const uchar* qkv_bias [[buffer(1)]],
                                          device const float* q_norm_w [[buffer(2)]],
                                          device const float* k_norm_w [[buffer(3)]],
                                          device const uint* valid_lens [[buffer(4)]],
                                          device float* q_out [[buffer(5)]],
                                          device float* k_out [[buffer(6)]],
                                          device float* v_out [[buffer(7)]],
                                          constant QkvSplitQkRmsNormRopeParams& p [[buffer(8)]],
                                          uint3 group [[threadgroup_position_in_grid]],
                                          uint sg [[simdgroup_index_in_threadgroup]],
                                          uint lane [[thread_index_in_simdgroup]]) {
    const uint b = group.z;
    const uint t = group.y;
    const uint h = group.x * 8u + sg;
    const uint total_heads = p.num_q_heads + 2u * p.num_kv_heads;
    if (b >= p.batch_size || t >= p.seq_len || h >= total_heads
        || p.head_dim == 0u || p.head_dim > 256u
        || p.rotary_dim > p.head_dim || (p.rotary_dim & 1u) != 0u) {
        return;
    }

    const ulong row = ulong(b) * ulong(p.seq_len) + ulong(t);
    const ulong q_dim = ulong(p.num_q_heads) * ulong(p.head_dim);
    const ulong kv_dim = ulong(p.num_kv_heads) * ulong(p.head_dim);
    const ulong qkv_dim = q_dim + 2ul * kv_dim;
    const ulong src_row = row * qkv_dim;

    const bool masked = ((p.flags & QKV_SPLIT_FLAG_HAS_VALID_LEN) != 0u)
        && (t >= min(valid_lens[b], p.seq_len));
    const bool has_bias = (p.flags & QKV_SPLIT_FLAG_HAS_QKV_BIAS) != 0u;
    const bool bias_f32 = (p.flags & QKV_SPLIT_FLAG_BIAS_F32) != 0u;

    if (h < p.num_q_heads) {
        const ulong q_col = ulong(h) * ulong(p.head_dim);
        device float* dst = q_out + row * q_dim + q_col;
        if (masked) {
            for (uint d = lane; d < p.head_dim; d += 32u) {
                dst[d] = 0.0f;
            }
            return;
        }
        conf_head_rmsnorm_rope_f32(qkv + src_row + q_col,
                                   qkv_bias,
                                   q_col,
                                   has_bias,
                                   bias_f32,
                                   q_norm_w,
                                   dst,
                                   p.head_dim,
                                   p.rotary_dim,
                                   float(p.pos_offset + t),
                                   p.eps,
                                   p.rope_theta,
                                   lane);
        return;
    }

    if (h < p.num_q_heads + p.num_kv_heads) {
        const uint kh = h - p.num_q_heads;
        const ulong k_col = ulong(kh) * ulong(p.head_dim);
        const ulong bias_col = q_dim + k_col;
        device float* dst = k_out + row * kv_dim + k_col;
        if (masked) {
            for (uint d = lane; d < p.head_dim; d += 32u) {
                dst[d] = 0.0f;
            }
            return;
        }
        conf_head_rmsnorm_rope_f32(qkv + src_row + bias_col,
                                   qkv_bias,
                                   bias_col,
                                   has_bias,
                                   bias_f32,
                                   k_norm_w,
                                   dst,
                                   p.head_dim,
                                   p.rotary_dim,
                                   float(p.pos_offset + t),
                                   p.eps,
                                   p.rope_theta,
                                   lane);
        return;
    }

    const uint vh = h - p.num_q_heads - p.num_kv_heads;
    const ulong v_col = ulong(vh) * ulong(p.head_dim);
    const ulong src_col = q_dim + kv_dim + v_col;
    device float* dst = v_out + row * kv_dim + v_col;
    if (masked) {
        for (uint d = lane; d < p.head_dim; d += 32u) {
            dst[d] = 0.0f;
        }
        return;
    }
    device const float* src = qkv + src_row + src_col;
    if (!has_bias && (p.head_dim & 3u) == 0u) {
        const uint d4 = p.head_dim >> 2u;
        for (uint i = lane; i < d4; i += 32u) {
            *reinterpret_cast<device float4*>(dst + (ulong(i) << 2ul)) =
                *reinterpret_cast<device const float4*>(src + (ulong(i) << 2ul));
        }
    } else {
        for (uint d = lane; d < p.head_dim; d += 32u) {
            float v = src[d];
            if (has_bias) {
                v += conf_load_scalar(qkv_bias, src_col + ulong(d), bias_f32);
            }
            dst[d] = v;
        }
    }
}

struct DecoderSelfQkvPrepParams {
    uint batch_size;
    uint q_len;
    uint num_q_heads;
    uint num_kv_heads;
    uint head_dim;
    uint pos;
    uint max_seq;
    float eps;
    float rope_theta;
    uint pad0;
    uint pad1;
    uint pad2;
};

// Grid: `(ceil((num_q_heads + 2 * num_kv_heads) / 8), q_len, batch_size)`, 256 threads/TG.
// Splits stacked decoder self-attention `[B * q_len, (num_q_heads + 2 * num_kv_heads) * head_dim]`:
// applies per-head QK-RMSNorm + NeoX RoPE to Q (writing `q_out`) and K (scattering into
// `k_cache[b, pos + qi, kh, :]`), and scatters V directly into `v_cache[b, pos + qi, vh, :]`.
kernel void decoder_self_qkv_prep_f32(device const float* qkv [[buffer(0)]],
                                      device const float* q_norm_w [[buffer(1)]],
                                      device const float* k_norm_w [[buffer(2)]],
                                      device float* q_out [[buffer(3)]],
                                      device float* k_cache [[buffer(4)]],
                                      device float* v_cache [[buffer(5)]],
                                      constant DecoderSelfQkvPrepParams& p [[buffer(6)]],
                                      uint3 group [[threadgroup_position_in_grid]],
                                      uint sg [[simdgroup_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]]) {
    const uint b = group.z;
    const uint qi = group.y;
    const uint h = group.x * 8u + sg;
    const uint total_heads = p.num_q_heads + 2u * p.num_kv_heads;
    const uint dst_t = p.pos + qi;
    if (b >= p.batch_size || qi >= p.q_len || h >= total_heads || dst_t >= p.max_seq
        || p.head_dim == 0u || p.head_dim > 256u || (p.head_dim & 1u) != 0u) {
        return;
    }

    const ulong row = ulong(b) * ulong(p.q_len) + ulong(qi);
    const ulong q_dim = ulong(p.num_q_heads) * ulong(p.head_dim);
    const ulong kv_dim = ulong(p.num_kv_heads) * ulong(p.head_dim);
    const ulong qkv_dim = q_dim + 2ul * kv_dim;
    const ulong src_row = row * qkv_dim;

    if (h < p.num_q_heads) {
        const ulong q_col = ulong(h) * ulong(p.head_dim);
        device float* dst = q_out + row * q_dim + q_col;
        conf_head_rmsnorm_rope_f32(qkv + src_row + q_col,
                                   nullptr,
                                   0ul,
                                   false,
                                   true,
                                   q_norm_w,
                                   dst,
                                   p.head_dim,
                                   p.head_dim,
                                   float(dst_t),
                                   p.eps,
                                   p.rope_theta,
                                   lane);
        return;
    }

    const ulong cache_row = (ulong(b) * ulong(p.max_seq) + ulong(dst_t)) * kv_dim;
    if (h < p.num_q_heads + p.num_kv_heads) {
        const uint kh = h - p.num_q_heads;
        const ulong k_col = ulong(kh) * ulong(p.head_dim);
        device float* dst = k_cache + cache_row + k_col;
        conf_head_rmsnorm_rope_f32(qkv + src_row + q_dim + k_col,
                                   nullptr,
                                   0ul,
                                   false,
                                   true,
                                   k_norm_w,
                                   dst,
                                   p.head_dim,
                                   p.head_dim,
                                   float(dst_t),
                                   p.eps,
                                   p.rope_theta,
                                   lane);
        return;
    }

    const uint vh = h - p.num_q_heads - p.num_kv_heads;
    const ulong v_col = ulong(vh) * ulong(p.head_dim);
    device const float* src = qkv + src_row + q_dim + kv_dim + v_col;
    device float* dst = v_cache + cache_row + v_col;
    if ((p.head_dim & 3u) == 0u) {
        const uint d4 = p.head_dim >> 2u;
        for (uint i = lane; i < d4; i += 32u) {
            *reinterpret_cast<device float4*>(dst + (ulong(i) << 2ul)) =
                *reinterpret_cast<device const float4*>(src + (ulong(i) << 2ul));
        }
    } else {
        for (uint d = lane; d < p.head_dim; d += 32u) {
            dst[d] = src[d];
        }
    }
}
