// Model-agnostic depthwise-separable and strided Conv2d subsampling primitives.
//
// Keeps activations in `[B, T, C, F]` layout so:
// - 2D spectrogram inputs `[B, T_0, F_0]` are already `[B, T_0, C=1, F_0]`.
// - Frequency `F` is the contiguous innermost dimension across every stage.
// - Final output `[B, T_3, C_out, F_3]` is memory-identical to
//   `[B * T_3, C_out * F_3]` for direct linear projection without transposes.
//
// Weights remain in standard `[C_out, C_in, K_t, K_f]` layout (BF16 or F32).
// Both padded-input reads and padded-output writes are strictly masked against
// `valid_in_lens[b]` so unequal-length batches never bleed across padding.

#include <metal_stdlib>

using namespace metal;

constant uint CONV2D_FLAG_WEIGHT_F32 = 1u << 0;
constant uint CONV2D_FLAG_BIAS_F32 = 1u << 1;
constant uint CONV2D_FLAG_HAS_BIAS = 1u << 2;
constant uint CONV2D_FLAG_ACT_SILU = 1u << 3;
constant uint CONV2D_FLAG_HAS_VALID_LEN = 1u << 4;

struct Conv2dSubParams {
    uint batch_size;
    uint in_channels;
    uint out_channels;
    uint in_t;
    uint in_f;
    uint out_t;
    uint out_f;
    uint flags;
};

static inline float conv2d_load_scalar(device const uchar* raw, ulong idx, bool is_f32) {
    if (is_f32) {
        return reinterpret_cast<device const float*>(raw)[idx];
    }
    const ushort bits = reinterpret_cast<device const ushort*>(raw)[idx];
    return as_type<float>(uint(bits) << 16u);
}

static inline float conv2d_silu(float x) {
    return x / (1.0f + exp(-x));
}

static inline uint conv2d_k3s2p1_out_len(uint in_len) {
    return (in_len == 0u) ? 0u : ((in_len - 1u) / 2u + 1u);
}

// Standard 2D convolution (`k=3, s=2, p=1`) on `[B, T, C, F]`.
// Grid: `((out_channels * out_f + 255) / 256, out_t, batch_size)`, 256 threads/TG.
kernel void conv2d_sub_k3s2p1_f32(device const float* x [[buffer(0)]],
                                  device const uchar* weight [[buffer(1)]],
                                  device const uchar* bias [[buffer(2)]],
                                  device const uint* valid_in_lens [[buffer(3)]],
                                  device float* out [[buffer(4)]],
                                  constant Conv2dSubParams& p [[buffer(5)]],
                                  uint3 group [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]]) {
    const uint cf = group.x * 256u + tid;
    const uint total_cf = p.out_channels * p.out_f;
    const uint to = group.y;
    const uint b = group.z;
    if (b >= p.batch_size || to >= p.out_t || cf >= total_cf) {
        return;
    }

    const uint valid_in_t = ((p.flags & CONV2D_FLAG_HAS_VALID_LEN) != 0u)
        ? min(valid_in_lens[b], p.in_t)
        : p.in_t;
    const uint valid_out_t = min(conv2d_k3s2p1_out_len(valid_in_t), p.out_t);
    const ulong out_idx = ((ulong(b) * ulong(p.out_t) + ulong(to)) * ulong(p.out_channels)
                           + ulong(cf / p.out_f))
                              * ulong(p.out_f)
                          + ulong(cf % p.out_f);
    if (to >= valid_out_t) {
        out[out_idx] = 0.0f;
        return;
    }

    const uint co = cf / p.out_f;
    const uint fo = cf % p.out_f;
    const bool w_f32 = (p.flags & CONV2D_FLAG_WEIGHT_F32) != 0u;
    const bool b_f32 = (p.flags & CONV2D_FLAG_BIAS_F32) != 0u;
    float acc = ((p.flags & CONV2D_FLAG_HAS_BIAS) != 0u)
        ? conv2d_load_scalar(bias, ulong(co), b_f32)
        : 0.0f;

    const ulong x_b_base = ulong(b) * ulong(p.in_t) * ulong(p.in_channels) * ulong(p.in_f);
    const ulong x_t_stride = ulong(p.in_channels) * ulong(p.in_f);
    const ulong w_co_base = ulong(co) * ulong(p.in_channels) * 9ul;

    for (uint ci = 0u; ci < p.in_channels; ++ci) {
        const ulong x_ci_off = ulong(ci) * ulong(p.in_f);
        const ulong w_ci_base = w_co_base + ulong(ci) * 9ul;
        for (uint kt = 0u; kt < 3u; ++kt) {
            const int ti = int(to) * 2 - 1 + int(kt);
            if (ti < 0 || uint(ti) >= valid_in_t) {
                continue;
            }
            const ulong x_row = x_b_base + ulong(ti) * x_t_stride + x_ci_off;
            const ulong w_row = w_ci_base + ulong(kt) * 3ul;
            for (uint kf = 0u; kf < 3u; ++kf) {
                const int fi = int(fo) * 2 - 1 + int(kf);
                if (fi < 0 || uint(fi) >= p.in_f) {
                    continue;
                }
                const float xv = x[x_row + ulong(fi)];
                const float wv = conv2d_load_scalar(weight, w_row + ulong(kf), w_f32);
                acc = fma(xv, wv, acc);
            }
        }
    }

    if ((p.flags & CONV2D_FLAG_ACT_SILU) != 0u) {
        acc = conv2d_silu(acc);
    }
    out[out_idx] = acc;
}

// Depthwise 2D convolution (`k=3, s=2, p=1, groups=C`) on `[B, T, C, F]`.
// Grid: `((out_channels * out_f + 255) / 256, out_t, batch_size)`, 256 threads/TG.
kernel void conv2d_dw_k3s2p1_f32(device const float* x [[buffer(0)]],
                                 device const uchar* weight [[buffer(1)]],
                                 device const uchar* bias [[buffer(2)]],
                                 device const uint* valid_in_lens [[buffer(3)]],
                                 device float* out [[buffer(4)]],
                                 constant Conv2dSubParams& p [[buffer(5)]],
                                 uint3 group [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]]) {
    const uint cf = group.x * 256u + tid;
    const uint total_cf = p.out_channels * p.out_f;
    const uint to = group.y;
    const uint b = group.z;
    if (b >= p.batch_size || to >= p.out_t || cf >= total_cf || p.in_channels != p.out_channels) {
        return;
    }

    const uint c = cf / p.out_f;
    const uint fo = cf % p.out_f;
    const uint valid_in_t = ((p.flags & CONV2D_FLAG_HAS_VALID_LEN) != 0u)
        ? min(valid_in_lens[b], p.in_t)
        : p.in_t;
    const uint valid_out_t = min(conv2d_k3s2p1_out_len(valid_in_t), p.out_t);
    const ulong out_idx =
        ((ulong(b) * ulong(p.out_t) + ulong(to)) * ulong(p.out_channels) + ulong(c)) * ulong(p.out_f)
        + ulong(fo);
    if (to >= valid_out_t) {
        out[out_idx] = 0.0f;
        return;
    }

    const bool w_f32 = (p.flags & CONV2D_FLAG_WEIGHT_F32) != 0u;
    const bool b_f32 = (p.flags & CONV2D_FLAG_BIAS_F32) != 0u;
    float acc = ((p.flags & CONV2D_FLAG_HAS_BIAS) != 0u)
        ? conv2d_load_scalar(bias, ulong(c), b_f32)
        : 0.0f;

    const ulong x_b_base = ulong(b) * ulong(p.in_t) * ulong(p.in_channels) * ulong(p.in_f);
    const ulong x_t_stride = ulong(p.in_channels) * ulong(p.in_f);
    const ulong x_c_off = ulong(c) * ulong(p.in_f);
    const ulong w_c_base = ulong(c) * 9ul;

    for (uint kt = 0u; kt < 3u; ++kt) {
        const int ti = int(to) * 2 - 1 + int(kt);
        if (ti < 0 || uint(ti) >= valid_in_t) {
            continue;
        }
        const ulong x_row = x_b_base + ulong(ti) * x_t_stride + x_c_off;
        const ulong w_row = w_c_base + ulong(kt) * 3ul;
        for (uint kf = 0u; kf < 3u; ++kf) {
            const int fi = int(fo) * 2 - 1 + int(kf);
            if (fi < 0 || uint(fi) >= p.in_f) {
                continue;
            }
            const float xv = x[x_row + ulong(fi)];
            const float wv = conv2d_load_scalar(weight, w_row + ulong(kf), w_f32);
            acc = fma(xv, wv, acc);
        }
    }

    if ((p.flags & CONV2D_FLAG_ACT_SILU) != 0u) {
        acc = conv2d_silu(acc);
    }
    out[out_idx] = acc;
}

// Matrix-accelerated 1x1 pointwise Conv2d on `[B, T, C_in, F] -> [B, T, C_out, F]`.
// Tile: `BM_CO = 64`, `BN_F = 32`, `BK_CI = 32`, 4 simdgroups (128 threads),
// static TG SRAM = `w_tile[64][33] + x_tile[32][33]` = 12,672 B (12.38 KiB).
// Note: here `valid_in_lens[b]` is the current stage's valid time length (stride = 1).
// Grid: `(ceil(out_channels/64) * ceil(out_f/32), out_t, batch_size)`, 128 threads/TG.
kernel void conv2d_pw_k1s1_f32(device const float* x [[buffer(0)]],
                               device const uchar* weight [[buffer(1)]],
                               device const uchar* bias [[buffer(2)]],
                               device const uint* valid_in_lens [[buffer(3)]],
                               device float* out [[buffer(4)]],
                               constant Conv2dSubParams& p [[buffer(5)]],
                               uint3 group [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint BM_CO = 64u;
    constexpr uint BN_F = 32u;
    constexpr uint BK_CI = 32u;

    const uint to = group.y;
    const uint b = group.z;
    if (b >= p.batch_size || to >= p.out_t || p.in_t != p.out_t || p.in_f != p.out_f) {
        return;
    }

    const uint f_tiles = (p.out_f + BN_F - 1u) / BN_F;
    const uint co_tile_idx = group.x / f_tiles;
    const uint f_tile_idx = group.x % f_tiles;
    const uint co_base = co_tile_idx * BM_CO;
    const uint f_base = f_tile_idx * BN_F;
    if (co_base >= p.out_channels || f_base >= p.out_f) {
        return;
    }

    const uint valid_t = ((p.flags & CONV2D_FLAG_HAS_VALID_LEN) != 0u)
        ? min(valid_in_lens[b], p.out_t)
        : p.out_t;
    const ulong out_bt_base = (ulong(b) * ulong(p.out_t) + ulong(to)) * ulong(p.out_channels) * ulong(p.out_f);

    if (to >= valid_t) {
        for (uint idx = tid; idx < BM_CO * BN_F; idx += 128u) {
            const uint r = idx / BN_F;
            const uint c = idx % BN_F;
            const uint co = co_base + r;
            const uint f = f_base + c;
            if (co < p.out_channels && f < p.out_f) {
                out[out_bt_base + ulong(co) * ulong(p.out_f) + ulong(f)] = 0.0f;
            }
        }
        return;
    }

    threadgroup float w_tile[BM_CO][BK_CI + 1u]; // 64 x 33 x 4 = 8,448 B
    threadgroup float x_tile[BK_CI][BN_F + 1u];  // 32 x 33 x 4 = 4,224 B

    simdgroup_float8x8 acc[2][4];
    for (uint m8 = 0u; m8 < 2u; ++m8) {
        for (uint n8 = 0u; n8 < 4u; ++n8) {
            acc[m8][n8] = simdgroup_float8x8(0.0f);
        }
    }

    const bool w_f32 = (p.flags & CONV2D_FLAG_WEIGHT_F32) != 0u;
    const ulong x_bt_base = (ulong(b) * ulong(p.in_t) + ulong(to)) * ulong(p.in_channels) * ulong(p.in_f);

    for (uint ci_base = 0u; ci_base < p.in_channels; ci_base += BK_CI) {
        // Load weight tile [co_local][ci_local]: 64 * 32 = 2048 floats, 16 per thread.
        for (uint idx = tid; idx < BM_CO * BK_CI; idx += 128u) {
            const uint r = idx / BK_CI;
            const uint c = idx % BK_CI;
            const uint co = co_base + r;
            const uint ci = ci_base + c;
            float v = 0.0f;
            if (co < p.out_channels && ci < p.in_channels) {
                v = conv2d_load_scalar(weight, ulong(co) * ulong(p.in_channels) + ulong(ci), w_f32);
            }
            w_tile[r][c] = v;
        }
        // Load input tile [ci_local][f_local]: 32 * 32 = 1024 floats, 8 per thread.
        for (uint idx = tid; idx < BK_CI * BN_F; idx += 128u) {
            const uint r = idx / BN_F;
            const uint c = idx % BN_F;
            const uint ci = ci_base + r;
            const uint f = f_base + c;
            float v = 0.0f;
            if (ci < p.in_channels && f < p.in_f) {
                v = x[x_bt_base + ulong(ci) * ulong(p.in_f) + ulong(f)];
            }
            x_tile[r][c] = v;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint sg_row = sg * 16u;
        for (uint kk = 0u; kk < BK_CI; kk += 8u) {
            simdgroup_float8x8 w_frag[2];
            simdgroup_float8x8 x_frag[4];
            simdgroup_load(w_frag[0], &w_tile[sg_row + 0u][kk], BK_CI + 1u);
            simdgroup_load(w_frag[1], &w_tile[sg_row + 8u][kk], BK_CI + 1u);
            simdgroup_load(x_frag[0], &x_tile[kk][0u], BN_F + 1u);
            simdgroup_load(x_frag[1], &x_tile[kk][8u], BN_F + 1u);
            simdgroup_load(x_frag[2], &x_tile[kk][16u], BN_F + 1u);
            simdgroup_load(x_frag[3], &x_tile[kk][24u], BN_F + 1u);
            for (uint m8 = 0u; m8 < 2u; ++m8) {
                for (uint n8 = 0u; n8 < 4u; ++n8) {
                    simdgroup_multiply_accumulate(acc[m8][n8], w_frag[m8], x_frag[n8], acc[m8][n8]);
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Reuse `w_tile` ([64][33] >= 64 * 32) to stage output tiles via native simdgroup_store.
    const uint sg_row = sg * 16u;
    for (uint m8 = 0u; m8 < 2u; ++m8) {
        for (uint n8 = 0u; n8 < 4u; ++n8) {
            simdgroup_store(acc[m8][n8], &w_tile[sg_row + m8 * 8u][n8 * 8u], BK_CI + 1u);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool has_bias = (p.flags & CONV2D_FLAG_HAS_BIAS) != 0u;
    const bool b_f32 = (p.flags & CONV2D_FLAG_BIAS_F32) != 0u;
    const bool act_silu = (p.flags & CONV2D_FLAG_ACT_SILU) != 0u;

    for (uint idx = tid; idx < BM_CO * BN_F; idx += 128u) {
        const uint r = idx / BN_F;
        const uint c = idx % BN_F;
        const uint co = co_base + r;
        const uint f = f_base + c;
        if (co < p.out_channels && f < p.out_f) {
            float v = w_tile[r][c];
            if (has_bias) {
                v += conv2d_load_scalar(bias, ulong(co), b_f32);
            }
            if (act_silu) {
                v = conv2d_silu(v);
            }
            out[out_bt_base + ulong(co) * ulong(p.out_f) + ulong(f)] = v;
        }
    }
}
