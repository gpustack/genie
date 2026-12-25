// Model-agnostic 4-stream Hyper-Connections (iHC) and N-gram Lookup Gating
// (Engram) GPU kernels (`genie.metallib`, Apple7-Apple11).
//
// Kernels:
// 1. `ihc_expand_4stream_f32`: broadcasts `[T, H]` into `[T, 4, H]` FP32.
// 2. `ihc_pre_reduce_f32` & `ihc_pre_reduce_blk4_f32`: unweighted RMSNorm over
//    flat `4 * H`, linear `hc_fn [8, 4 * H]`, sigmoid `pre[4]` / `post[4]` mixes,
//    and FP32 4-stream reduce (`blk4` shares `hc_fn` reads across 4 tokens while
//    preserving exact bit-identical summation order with `T = 1`).
// 3. `ihc_post_scatter_f32`: FP32 `x[t, h, d] += branch_out[t, d] * post[t, h]`.
// 4. `ihc_head_reduce_f32`: final `hc_head` unweighted RMSNorm + `hc_head_fn [4, 4 * H]`
//    sigmoid mixes + FP32 4-stream collapse -> `[T, H]`.
// 5. `ngram_per_head_norm_f32` & `ngram_per_head_norm_bf16_to_f32`: barrier-free
//    simdgroup per-head `RMSNorm(head_dim, ENGRAM_EPS)` * `lookup_per_head_norms`
//    * `valid` (`0`/`1`) from FP32 or BF16 raw lookup rows.
// 6. `ngram_gate_apply_4stream_f32`: per-stream RMSNorm dot product, sqrt-sign
//    sigmoid gate `sigmoid(sign(dot) * sqrt(max(|dot|, 1e-6)))`, and
//    `(val_norm * unified_pre_gamma) * (gate + unified_per_hc_scales[j]) * any_valid`
//    injection across all 4 FP32 residual streams.

#include <metal_stdlib>

using namespace metal;

#define IHC_INLINE inline __attribute__((always_inline))

constant uint IHC_STREAMS = 4u;

struct IhcParams {
    uint tokens;
    uint hidden_size;
    float rms_eps;
    float hc_eps;
    float hc_magnitude;
    uint num_splits;
    uint pad1;
    uint pad2;
};

struct IhcPostParams {
    uint tokens;
    uint hidden_size;
    uint branch_stride;
    uint pad0;
};

struct NgramNormParams {
    uint tokens;
    uint num_heads;
    uint head_dim;
    float eps;
};

struct NgramGateParams {
    uint tokens;
    uint hidden_size;
    uint valid_heads;
    uint has_bias;
    float eps;
    uint pad0;
    uint pad1;
    uint pad2;
};

IHC_INLINE float ihc_bf16_to_f32(ushort bits) {
    return as_type<float>(uint(bits) << 16u);
}

IHC_INLINE float ihc_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

IHC_INLINE float ihc_tg_sum_256(float v, threadgroup float* sh, uint tid) {
    v = simd_sum(v);
    if ((tid & 31u) == 0u) {
        sh[tid >> 5u] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    #pragma unroll
    for (uint s = 0u; s < 8u; ++s) {
        total += sh[s];
    }
    return total;
}

// ============================================================================
// 1. `ihc_expand_4stream_f32`
// ============================================================================

kernel void ihc_expand_4stream_f32(
    device const float* src [[buffer(0)]],
    device float* dst_4stream [[buffer(1)]],
    constant uint2& dims [[buffer(2)]], // (tokens, hidden_size)
    uint idx [[thread_position_in_grid]]
) {
    const uint total = dims.x * dims.y;
    if (idx >= total) {
        return;
    }
    const uint t = idx / dims.y;
    const uint d = idx % dims.y;
    const float v = src[idx];
    device float* base = dst_4stream + ulong(t) * ulong(IHC_STREAMS * dims.y) + ulong(d);
    base[0] = v;
    base[dims.y] = v;
    base[2u * dims.y] = v;
    base[3u * dims.y] = v;
}

// ============================================================================
// 2. `ihc_pre_reduce_f32` & `ihc_pre_reduce_blk4_f32`
// ============================================================================

kernel void ihc_pre_reduce_f32(
    device const float* x [[buffer(0)]],
    device const float* hc_fn [[buffer(1)]],
    device const float* hc_scale [[buffer(2)]],
    device const float* hc_base [[buffer(3)]],
    device float* cur_out [[buffer(4)]],
    device float* post_out [[buffer(5)]],
    constant IhcParams& p [[buffer(6)]],
    uint tok [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (tok >= p.tokens) {
        return;
    }
    threadgroup float sh[9][8];
    threadgroup float s_pre[4];

    const uint K = IHC_STREAMS * p.hidden_size;
    device const float* xt = x + ulong(tok) * ulong(K);

    float ss = 0.0f;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint k = tid; k < K; k += 256u) {
        const float v = xt[k];
        ss = fma(v, v, ss);
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            acc[j] = fma(v, hc_fn[ulong(j) * ulong(K) + ulong(k)], acc[j]);
        }
    }

    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const float sg_ss = simd_sum(ss);
    if (lane == 0u) {
        sh[8][sg] = sg_ss;
    }
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        const float sg_a = simd_sum(acc[j]);
        if (lane == 0u) {
            sh[j][sg] = sg_a;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float tot_ss = 0.0f;
        #pragma unroll
        for (uint w = 0u; w < 8u; ++w) {
            tot_ss += sh[8][w];
        }
        const float inv = rsqrt(tot_ss / float(K) + p.rms_eps);
        const float sc0 = hc_scale[0];
        const float sc1 = hc_scale[1];
        #pragma unroll
        for (uint h = 0u; h < IHC_STREAMS; ++h) {
            float m_pre = 0.0f;
            float m_post = 0.0f;
            #pragma unroll
            for (uint w = 0u; w < 8u; ++w) {
                m_pre += sh[h][w];
                m_post += sh[IHC_STREAMS + h][w];
            }
            s_pre[h] = ihc_sigmoid(m_pre * inv * sc0 + hc_base[h]) + p.hc_eps;
            post_out[ulong(tok) * ulong(IHC_STREAMS) + ulong(h)] =
                p.hc_magnitude * ihc_sigmoid(m_post * inv * sc1 + hc_base[IHC_STREAMS + h]) + p.hc_eps;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float p0 = s_pre[0];
    const float p1 = s_pre[1];
    const float p2 = s_pre[2];
    const float p3 = s_pre[3];
    const uint H = p.hidden_size;
    device float* dst = cur_out + ulong(tok) * ulong(H);
    for (uint d = tid; d < H; d += 256u) {
        dst[d] = fma(xt[3u * H + d], p3, fma(xt[2u * H + d], p2, fma(xt[H + d], p1, xt[d] * p0)));
    }
}

// 4-token-per-threadgroup variant sharing `hc_fn [8, 4 * H]` loads across 4 tokens
// while preserving exact bit-identical `k += 256` summation order with `ihc_pre_reduce_f32`.
kernel void ihc_pre_reduce_blk4_f32(
    device const float* x [[buffer(0)]],
    device const float* hc_fn [[buffer(1)]],
    device const float* hc_scale [[buffer(2)]],
    device const float* hc_base [[buffer(3)]],
    device float* cur_out [[buffer(4)]],
    device float* post_out [[buffer(5)]],
    constant IhcParams& p [[buffer(6)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint t0 = tg * 4u;
    if (t0 >= p.tokens) {
        return;
    }
    const uint nt = min(4u, p.tokens - t0);
    threadgroup float sh[4][9][8];
    threadgroup float s_pre[4][4];

    const uint K = IHC_STREAMS * p.hidden_size;
    float ss[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc[4][8];
    #pragma unroll
    for (uint m = 0u; m < 4u; ++m) {
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            acc[m][j] = 0.0f;
        }
    }

    for (uint k = tid; k < K; k += 256u) {
        float vx[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (uint m = 0u; m < 4u; ++m) {
            if (m < nt) {
                const float v = x[ulong(t0 + m) * ulong(K) + ulong(k)];
                vx[m] = v;
                ss[m] = fma(v, v, ss[m]);
            }
        }
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            const float wf = hc_fn[ulong(j) * ulong(K) + ulong(k)];
            #pragma unroll
            for (uint m = 0u; m < 4u; ++m) {
                if (m < nt) {
                    acc[m][j] = fma(vx[m], wf, acc[m][j]);
                }
            }
        }
    }

    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    for (uint m = 0u; m < nt; ++m) {
        const float sg_ss = simd_sum(ss[m]);
        if (lane == 0u) {
            sh[m][8][sg] = sg_ss;
        }
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            const float sg_a = simd_sum(acc[m][j]);
            if (lane == 0u) {
                sh[m][j][sg] = sg_a;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < nt) {
        const uint m = tid;
        const uint tok = t0 + m;
        float tot_ss = 0.0f;
        #pragma unroll
        for (uint w = 0u; w < 8u; ++w) {
            tot_ss += sh[m][8][w];
        }
        const float inv = rsqrt(tot_ss / float(K) + p.rms_eps);
        const float sc0 = hc_scale[0];
        const float sc1 = hc_scale[1];
        #pragma unroll
        for (uint h = 0u; h < IHC_STREAMS; ++h) {
            float m_pre = 0.0f;
            float m_post = 0.0f;
            #pragma unroll
            for (uint w = 0u; w < 8u; ++w) {
                m_pre += sh[m][h][w];
                m_post += sh[m][IHC_STREAMS + h][w];
            }
            s_pre[m][h] = ihc_sigmoid(m_pre * inv * sc0 + hc_base[h]) + p.hc_eps;
            post_out[ulong(tok) * ulong(IHC_STREAMS) + ulong(h)] =
                p.hc_magnitude * ihc_sigmoid(m_post * inv * sc1 + hc_base[IHC_STREAMS + h]) + p.hc_eps;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint H = p.hidden_size;
    for (uint m = 0u; m < nt; ++m) {
        const uint tok = t0 + m;
        device const float* xt = x + ulong(tok) * ulong(K);
        device float* dst = cur_out + ulong(tok) * ulong(H);
        const float p0 = s_pre[m][0];
        const float p1 = s_pre[m][1];
        const float p2 = s_pre[m][2];
        const float p3 = s_pre[m][3];
        for (uint d = tid; d < H; d += 256u) {
            dst[d] = fma(xt[3u * H + d], p3, fma(xt[2u * H + d], p2, fma(xt[H + d], p1, xt[d] * p0)));
        }
    }
}

// Split-K Stage 1 for small-M (`tokens <= 16`, `H >= 512`, `H % 4 == 0`):
// launches `S` K-slices x `ceil(T / 4)` token-blocks (`128` threads/TG) using
// coalesced `float4` loads, staging `9` partial sums `(dot[0..8], ss)` per slice
// directly into the unwritten `cur_out[t * H + s * 9 .. +9]` region.
kernel void ihc_pre_reduce_splitk_part_f32(
    device const float* x [[buffer(0)]],
    device const float* hc_fn [[buffer(1)]],
    device float* cur_out [[buffer(2)]],
    constant IhcParams& p [[buffer(3)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint s = tgp.x;
    const uint num_splits = p.num_splits;
    const uint t0 = tgp.y * 4u;
    if (s >= num_splits || t0 >= p.tokens) {
        return;
    }
    const uint nt = min(4u, p.tokens - t0);
    const uint H = p.hidden_size;
    const uint K4 = H; // K = 4 * H, so K / 4 == H float4 elements
    const uint slice_f4 = (K4 + num_splits - 1u) / num_splits;
    const uint k4_start = s * slice_f4;
    const uint k4_end = min(K4, k4_start + slice_f4);

    device const float4* x4 = reinterpret_cast<device const float4*>(x);
    device const float4* w4 = reinterpret_cast<device const float4*>(hc_fn);

    float ss[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc[4][8];
    #pragma unroll
    for (uint m = 0u; m < 4u; ++m) {
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            acc[m][j] = 0.0f;
        }
    }

    for (uint k4 = k4_start + tid; k4 < k4_end; k4 += 128u) {
        float4 vx[4];
        #pragma unroll
        for (uint m = 0u; m < 4u; ++m) {
            if (m < nt) {
                const float4 v = x4[ulong(t0 + m) * ulong(K4) + ulong(k4)];
                vx[m] = v;
                ss[m] += dot(v, v);
            }
        }
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            const float4 wf = w4[ulong(j) * ulong(K4) + ulong(k4)];
            #pragma unroll
            for (uint m = 0u; m < 4u; ++m) {
                if (m < nt) {
                    acc[m][j] += dot(vx[m], wf);
                }
            }
        }
    }

    threadgroup float sh[4][9][4];
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    for (uint m = 0u; m < nt; ++m) {
        const float sg_ss = simd_sum(ss[m]);
        if (lane == 0u) {
            sh[m][8][sg] = sg_ss;
        }
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            const float sg_a = simd_sum(acc[m][j]);
            if (lane == 0u) {
                sh[m][j][sg] = sg_a;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < nt * 9u) {
        const uint m = tid / 9u;
        const uint idx = tid % 9u;
        const float sum = (sh[m][idx][0] + sh[m][idx][1]) + (sh[m][idx][2] + sh[m][idx][3]);
        cur_out[ulong(t0 + m) * ulong(H) + ulong(s) * 9ul + ulong(idx)] = sum;
    }
}

// Split-K Stage 2: reduces `num_splits` partial sums from `cur_out[tok * H ..]`,
// writes `post_out[tok, 0..4]`, barriers before overwriting `cur_out`, and
// performs vectorized `float4` 4-stream reduction into `cur_out[tok, 0..H]`.
kernel void ihc_pre_reduce_splitk_reduce_f32(
    device const float* x [[buffer(0)]],
    device const float* hc_scale [[buffer(1)]],
    device const float* hc_base [[buffer(2)]],
    device float* cur_out [[buffer(3)]],
    device float* post_out [[buffer(4)]],
    constant IhcParams& p [[buffer(5)]],
    uint tok [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (tok >= p.tokens) {
        return;
    }
    const uint H = p.hidden_size;
    const uint K = IHC_STREAMS * H;
    const uint num_splits = p.num_splits;
    device float* dst = cur_out + ulong(tok) * ulong(H);

    threadgroup float s_pre[4];
    if (tid == 0u) {
        float tot[9] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (uint s = 0u; s < num_splits; ++s) {
            const uint base = s * 9u;
            #pragma unroll
            for (uint i = 0u; i < 9u; ++i) {
                tot[i] += dst[base + i];
            }
        }
        const float inv = rsqrt(tot[8] / float(K) + p.rms_eps);
        const float sc0 = hc_scale[0];
        const float sc1 = hc_scale[1];
        #pragma unroll
        for (uint h = 0u; h < IHC_STREAMS; ++h) {
            s_pre[h] = ihc_sigmoid(tot[h] * inv * sc0 + hc_base[h]) + p.hc_eps;
            post_out[ulong(tok) * ulong(IHC_STREAMS) + ulong(h)] =
                p.hc_magnitude * ihc_sigmoid(tot[IHC_STREAMS + h] * inv * sc1 + hc_base[IHC_STREAMS + h]) + p.hc_eps;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float4 p0 = float4(s_pre[0]);
    const float4 p1 = float4(s_pre[1]);
    const float4 p2 = float4(s_pre[2]);
    const float4 p3 = float4(s_pre[3]);
    const uint H4 = H >> 2u;
    device const float4* xt4 = reinterpret_cast<device const float4*>(x + ulong(tok) * ulong(K));
    device float4* dst4 = reinterpret_cast<device float4*>(dst);
    for (uint d4 = tid; d4 < H4; d4 += 256u) {
        dst4[d4] = fma(
            xt4[3u * H4 + d4], p3,
            fma(xt4[2u * H4 + d4], p2,
                fma(xt4[H4 + d4], p1, xt4[d4] * p0))
        );
    }
}

// ============================================================================
// 3. `ihc_post_scatter_f32`
// ============================================================================

kernel void ihc_post_scatter_f32(
    device float* x [[buffer(0)]],
    device const float* branch_out [[buffer(1)]],
    device const float* post [[buffer(2)]],
    constant IhcPostParams& p [[buffer(3)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint tok = tgp.y;
    if (tok >= p.tokens) {
        return;
    }
    const uint H = p.hidden_size;
    device float* xt = x + ulong(tok) * ulong(IHC_STREAMS * H);
    device const float* br = branch_out + ulong(tok) * ulong(p.branch_stride);
    device const float* pst = post + ulong(tok) * ulong(IHC_STREAMS);
    const float p0 = pst[0];
    const float p1 = pst[1];
    const float p2 = pst[2];
    const float p3 = pst[3];

    if (((H & 3u) == 0u) && ((p.branch_stride & 3u) == 0u)) {
        const uint H4 = H >> 2u;
        const uint d4 = tgp.x * 256u + tid;
        if (d4 < H4) {
            device float4* xt4 = reinterpret_cast<device float4*>(xt);
            device const float4* br4 = reinterpret_cast<device const float4*>(br);
            const float4 sv = br4[d4];
            xt4[d4] = fma(sv, float4(p0), xt4[d4]);
            xt4[H4 + d4] = fma(sv, float4(p1), xt4[H4 + d4]);
            xt4[2u * H4 + d4] = fma(sv, float4(p2), xt4[2u * H4 + d4]);
            xt4[3u * H4 + d4] = fma(sv, float4(p3), xt4[3u * H4 + d4]);
        }
        return;
    }

    const uint d0 = tgp.x * 1024u + tid;
    for (uint off = 0u; off < 4u; ++off) {
        const uint d = d0 + off * 256u;
        if (d < H) {
            const float sv = br[d];
            xt[d] = fma(sv, p0, xt[d]);
            xt[H + d] = fma(sv, p1, xt[H + d]);
            xt[2u * H + d] = fma(sv, p2, xt[2u * H + d]);
            xt[3u * H + d] = fma(sv, p3, xt[3u * H + d]);
        }
    }
}

// ============================================================================
// 4. `ihc_head_reduce_f32` (`hc_head` 4-stream collapse)
// ============================================================================

kernel void ihc_head_reduce_f32(
    device const float* x [[buffer(0)]],
    device const float* hc_head_fn [[buffer(1)]],
    device const float* hc_head_scale [[buffer(2)]],
    device const float* hc_head_base [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant IhcParams& p [[buffer(5)]],
    uint tok [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (tok >= p.tokens) {
        return;
    }
    threadgroup float sh[5][8];
    threadgroup float s_pre[4];

    const uint K = IHC_STREAMS * p.hidden_size;
    device const float* xt = x + ulong(tok) * ulong(K);

    float ss = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = tid; k < K; k += 256u) {
        const float v = xt[k];
        ss = fma(v, v, ss);
        #pragma unroll
        for (uint h = 0u; h < IHC_STREAMS; ++h) {
            acc[h] = fma(v, hc_head_fn[ulong(h) * ulong(K) + ulong(k)], acc[h]);
        }
    }

    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const float sg_ss = simd_sum(ss);
    if (lane == 0u) {
        sh[4][sg] = sg_ss;
    }
    #pragma unroll
    for (uint h = 0u; h < IHC_STREAMS; ++h) {
        const float sg_a = simd_sum(acc[h]);
        if (lane == 0u) {
            sh[h][sg] = sg_a;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float tot_ss = 0.0f;
        #pragma unroll
        for (uint w = 0u; w < 8u; ++w) {
            tot_ss += sh[4][w];
        }
        const float inv = rsqrt(tot_ss / float(K) + p.rms_eps);
        const float sc0 = hc_head_scale[0];
        #pragma unroll
        for (uint h = 0u; h < IHC_STREAMS; ++h) {
            float m_h = 0.0f;
            #pragma unroll
            for (uint w = 0u; w < 8u; ++w) {
                m_h += sh[h][w];
            }
            s_pre[h] = ihc_sigmoid(m_h * inv * sc0 + hc_head_base[h]) + p.hc_eps;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float p0 = s_pre[0];
    const float p1 = s_pre[1];
    const float p2 = s_pre[2];
    const float p3 = s_pre[3];
    const uint H = p.hidden_size;
    device float* dst = out + ulong(tok) * ulong(H);
    for (uint d = tid; d < H; d += 256u) {
        dst[d] = fma(xt[3u * H + d], p3, fma(xt[2u * H + d], p2, fma(xt[H + d], p1, xt[d] * p0)));
    }
}

// ============================================================================
// 5. `ngram_per_head_norm_f32` & `ngram_per_head_norm_bf16_to_f32`
// ============================================================================

// 1 simdgroup (`32` lanes) per `(token, head)` row (`8` rows per `256`-thread TG).
kernel void ngram_per_head_norm_f32(
    device const float* rows [[buffer(0)]],
    device const float* lookup_per_head_norms [[buffer(1)]],
    device const uchar* valid [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant NgramNormParams& p [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint row_idx = tg * 8u + sg;
    const uint total_rows = p.tokens * p.num_heads;
    if (row_idx >= total_rows) {
        return;
    }
    const uint ch = row_idx % p.num_heads;
    const ulong base = ulong(row_idx) * ulong(p.head_dim);
    const ulong w_base = ulong(ch) * ulong(p.head_dim);

    float ss = 0.0f;
    for (uint i = lane; i < p.head_dim; i += 32u) {
        const float v = rows[base + ulong(i)];
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    const float inv = rsqrt(ss / float(p.head_dim) + p.eps);
    const float vm = (valid[row_idx] != 0u) ? 1.0f : 0.0f;
    const float scale = inv * vm;

    for (uint i = lane; i < p.head_dim; i += 32u) {
        out[base + ulong(i)] = rows[base + ulong(i)] * scale * lookup_per_head_norms[w_base + ulong(i)];
    }
}

kernel void ngram_per_head_norm_bf16_to_f32(
    device const ushort* rows_bf16 [[buffer(0)]],
    device const float* lookup_per_head_norms [[buffer(1)]],
    device const uchar* valid [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant NgramNormParams& p [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint row_idx = tg * 8u + sg;
    const uint total_rows = p.tokens * p.num_heads;
    if (row_idx >= total_rows) {
        return;
    }
    const uint ch = row_idx % p.num_heads;
    const ulong base = ulong(row_idx) * ulong(p.head_dim);
    const ulong w_base = ulong(ch) * ulong(p.head_dim);

    float ss = 0.0f;
    for (uint i = lane; i < p.head_dim; i += 32u) {
        const float v = ihc_bf16_to_f32(rows_bf16[base + ulong(i)]);
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    const float inv = rsqrt(ss / float(p.head_dim) + p.eps);
    const float vm = (valid[row_idx] != 0u) ? 1.0f : 0.0f;
    const float scale = inv * vm;

    for (uint i = lane; i < p.head_dim; i += 32u) {
        const float v = ihc_bf16_to_f32(rows_bf16[base + ulong(i)]);
        out[base + ulong(i)] = v * scale * lookup_per_head_norms[w_base + ulong(i)];
    }
}

// ============================================================================
// 6. `ngram_gate_apply_4stream_f32`
// ============================================================================

// Grid: `(4, tokens)`, `256` threads per `(stream j, token t)`.
kernel void ngram_gate_apply_4stream_f32(
    device float* x [[buffer(0)]],
    device const float* k0 [[buffer(1)]],
    device const float* k1 [[buffer(2)]],
    device const float* k2 [[buffer(3)]],
    device const float* k3 [[buffer(4)]],
    device const float* val [[buffer(5)]],
    device const float* kv_biases [[buffer(6)]],
    device const float* norm_key [[buffer(7)]],
    device const float* norm_query [[buffer(8)]],
    device const float* unified_pre_gamma [[buffer(9)]],
    device const float* unified_per_hc_scales [[buffer(10)]],
    device const uchar* valid [[buffer(11)]],
    constant NgramGateParams& p [[buffer(12)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint j = tgp.x;
    const uint t = tgp.y;
    if (j >= IHC_STREAMS || t >= p.tokens) {
        return;
    }

    uint any_valid = 0u;
    const ulong v_base = ulong(t) * ulong(p.valid_heads);
    for (uint c = 0u; c < p.valid_heads; ++c) {
        any_valid |= uint(valid[v_base + ulong(c)] != 0u);
    }
    if (any_valid == 0u) {
        return;
    }

    threadgroup float sh[8];
    const uint H = p.hidden_size;
    device float* xs = x + (ulong(t) * ulong(IHC_STREAMS) + ulong(j)) * ulong(H);
    device const float* key_base = (j == 0u) ? k0 : ((j == 1u) ? k1 : ((j == 2u) ? k2 : k3));
    device const float* key = key_base + ulong(t) * ulong(H);
    device const float* vr = val + ulong(t) * ulong(H);
    device const float* kb = (p.has_bias != 0u) ? (kv_biases + ulong(j) * ulong(H)) : nullptr;
    device const float* vb = (p.has_bias != 0u) ? (kv_biases + 4ul * ulong(H)) : nullptr;
    device const float* nk = norm_key + ulong(j) * ulong(H);
    device const float* nq = norm_query + ulong(j) * ulong(H);
    device const float* hcs = unified_per_hc_scales + ulong(j) * ulong(H);

    float sx = 0.0f;
    float sk = 0.0f;
    float sv = 0.0f;
    for (uint d = tid; d < H; d += 256u) {
        const float xd = xs[d];
        const float kd = key[d] + (p.has_bias != 0u ? kb[d] : 0.0f);
        const float vd = vr[d] + (p.has_bias != 0u ? vb[d] : 0.0f);
        sx = fma(xd, xd, sx);
        sk = fma(kd, kd, sk);
        sv = fma(vd, vd, sv);
    }
    sx = ihc_tg_sum_256(sx, sh, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sk = ihc_tg_sum_256(sk, sh, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sv = ihc_tg_sum_256(sv, sh, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float xi = rsqrt(sx / float(H) + p.eps);
    const float ki = rsqrt(sk / float(H) + p.eps);
    const float vi = rsqrt(sv / float(H) + p.eps);

    float dot_acc = 0.0f;
    for (uint d = tid; d < H; d += 256u) {
        const float xd = xs[d];
        const float kd = key[d] + (p.has_bias != 0u ? kb[d] : 0.0f);
        dot_acc = fma((xd * xi) * (kd * ki), nk[d] * nq[d], dot_acc);
    }
    const float dot_val = ihc_tg_sum_256(dot_acc, sh, tid) * rsqrt(float(H));
    const float mag = sqrt(max(fabs(dot_val), 1.0e-6f));
    const float signed_mag = (dot_val < 0.0f) ? -mag : mag;
    const float gate = ihc_sigmoid(signed_mag);

    for (uint d = tid; d < H; d += 256u) {
        const float vd = vr[d] + (p.has_bias != 0u ? vb[d] : 0.0f);
        xs[d] = fma(vd * vi * unified_pre_gamma[d], gate + hcs[d], xs[d]);
    }
}

// ============================================================================
// 7. Lagged-`pre_prev` 4-Stream Sinkhorn-20 mHC Kernels
// ============================================================================

constant uint MHC_MIX_DIM = 24u;
constant uint MHC_COMB_DIM = 16u;
constant uint IQ4_NL_BLOCK_VALUES = 32u;
constant uint IQ4_NL_BLOCK_BYTES = 18u;

static constant char KVALUES_IQ4_NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

struct MhcSinkhornParams {
    uint tokens;
    uint sinkhorn_iters;
    float hc_eps;
    float hc_magnitude;
};

struct MhcCollapseParams {
    uint tokens;
    uint hidden_size;
    uint stream0_only;
    uint pad0;
};

struct MhcPostCombineParams {
    uint tokens;
    uint hidden_size;
    uint branch_stride;
    uint pad0;
};

struct Iq4NlUnpackParams {
    uint total_blocks;
    uint pad0;
    uint pad1;
    uint pad2;
};

struct EngramDirectGateParams {
    uint tokens;
    uint hidden_size;
    uint key_token_stride;
    uint value_token_stride;
    uint value_col_offset;
    uint has_keep;
    float rms_eps;
    float gate_floor;
};

// Grid: `(ceil(tokens / 4), 1)`, `128` threads (`4` simdgroups, 1 SG per token).
kernel void mhc_sinkhorn_mixes_f32(
    device const float* mixes [[buffer(0)]],
    device const float* hc_scale [[buffer(1)]],
    device const float* hc_base [[buffer(2)]],
    device float* pre_out [[buffer(3)]],
    device float* post_out [[buffer(4)]],
    device float* comb_out [[buffer(5)]],
    constant MhcSinkhornParams& p [[buffer(6)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint tok = tg * 4u + sg;
    if (tok >= p.tokens) {
        return;
    }

    device const float* m = mixes + ulong(tok) * ulong(MHC_MIX_DIM);
    const float sc0 = hc_scale[0];
    const float sc1 = hc_scale[1];
    const float sc2 = hc_scale[2];

    if (lane < IHC_STREAMS) {
        pre_out[ulong(tok) * ulong(IHC_STREAMS) + ulong(lane)] =
            ihc_sigmoid(m[lane] * sc0 + hc_base[lane]) + p.hc_eps;
        post_out[ulong(tok) * ulong(IHC_STREAMS) + ulong(lane)] =
            p.hc_magnitude * ihc_sigmoid(m[IHC_STREAMS + lane] * sc1 + hc_base[IHC_STREAMS + lane]);
    }

    float v = 0.0f;
    if (lane < MHC_COMB_DIM) {
        v = m[2u * IHC_STREAMS + lane] * sc2 + hc_base[2u * IHC_STREAMS + lane];
    }

    // Iteration 0: row-wise softmax across destination streams (idst = lane & 3) + hc_eps,
    // followed by column normalization across source streams (isrc = lane >> 2).
    float vmax = max(v, simd_shuffle_xor(v, ushort(1)));
    vmax = max(vmax, simd_shuffle_xor(vmax, ushort(2)));
    v = exp(v - vmax);

    float sum = v + simd_shuffle_xor(v, ushort(1));
    sum += simd_shuffle_xor(sum, ushort(2));
    v = v / sum + p.hc_eps;

    sum = v + simd_shuffle_xor(v, ushort(4));
    sum += simd_shuffle_xor(sum, ushort(8));
    v /= (sum + p.hc_eps);

    // Remaining (sinkhorn_iters - 1) alternating row & column normalizations.
    for (uint iter = 1u; iter < p.sinkhorn_iters; ++iter) {
        sum = v + simd_shuffle_xor(v, ushort(1));
        sum += simd_shuffle_xor(sum, ushort(2));
        v /= (sum + p.hc_eps);

        sum = v + simd_shuffle_xor(v, ushort(4));
        sum += simd_shuffle_xor(sum, ushort(8));
        v /= (sum + p.hc_eps);
    }

    if (lane < MHC_COMB_DIM) {
        comb_out[ulong(tok) * ulong(MHC_COMB_DIM) + ulong(lane)] = v;
    }
}

// Grid: `(ceil(hidden_size / 1024), tokens)`, `256` threads.
kernel void mhc_pre_collapse_f32(
    device const float* x [[buffer(0)]],
    device const float* pre_weights [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant MhcCollapseParams& p [[buffer(3)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint tok = tgp.y;
    if (tok >= p.tokens) {
        return;
    }
    const uint H = p.hidden_size;
    device const float* xt = x + ulong(tok) * ulong(IHC_STREAMS * H);
    device float* dst = out + ulong(tok) * ulong(H);

    const bool s0_only = (p.stream0_only != 0u);
    const float w0 = s0_only ? 1.0f : pre_weights[ulong(tok) * ulong(IHC_STREAMS) + 0ul];
    const float w1 = s0_only ? 0.0f : pre_weights[ulong(tok) * ulong(IHC_STREAMS) + 1ul];
    const float w2 = s0_only ? 0.0f : pre_weights[ulong(tok) * ulong(IHC_STREAMS) + 2ul];
    const float w3 = s0_only ? 0.0f : pre_weights[ulong(tok) * ulong(IHC_STREAMS) + 3ul];

    if ((H & 3u) == 0u) {
        const uint H4 = H >> 2u;
        const uint d4 = tgp.x * 256u + tid;
        if (d4 < H4) {
            device const float4* xt4 = reinterpret_cast<device const float4*>(xt);
            device float4* dst4 = reinterpret_cast<device float4*>(dst);
            if (s0_only) {
                dst4[d4] = xt4[d4];
            } else {
                dst4[d4] = fma(
                    xt4[3u * H4 + d4], float4(w3),
                    fma(xt4[2u * H4 + d4], float4(w2),
                        fma(xt4[H4 + d4], float4(w1), xt4[d4] * float4(w0)))
                );
            }
        }
        return;
    }

    const uint d0 = tgp.x * 1024u + tid;
    for (uint off = 0u; off < 4u; ++off) {
        const uint d = d0 + off * 256u;
        if (d < H) {
            dst[d] = s0_only
                ? xt[d]
                : fma(xt[3u * H + d], w3, fma(xt[2u * H + d], w2, fma(xt[H + d], w1, xt[d] * w0)));
        }
    }
}

// Grid: `(ceil(hidden_size / 1024), tokens)`, `256` threads.
kernel void mhc_stream_mean_f32(
    device const float* x [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant MhcCollapseParams& p [[buffer(2)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint tok = tgp.y;
    if (tok >= p.tokens) {
        return;
    }
    const uint H = p.hidden_size;
    device const float* xt = x + ulong(tok) * ulong(IHC_STREAMS * H);
    device float* dst = out + ulong(tok) * ulong(H);

    if ((H & 3u) == 0u) {
        const uint H4 = H >> 2u;
        const uint d4 = tgp.x * 256u + tid;
        if (d4 < H4) {
            device const float4* xt4 = reinterpret_cast<device const float4*>(xt);
            device float4* dst4 = reinterpret_cast<device float4*>(dst);
            dst4[d4] = ((xt4[d4] + xt4[H4 + d4]) + (xt4[2u * H4 + d4] + xt4[3u * H4 + d4])) * 0.25f;
        }
        return;
    }

    const uint d0 = tgp.x * 1024u + tid;
    for (uint off = 0u; off < 4u; ++off) {
        const uint d = d0 + off * 256u;
        if (d < H) {
            dst[d] = ((xt[d] + xt[H + d]) + (xt[2u * H + d] + xt[3u * H + d])) * 0.25f;
        }
    }
}

// Grid: `(ceil(hidden_size / 1024), tokens)`, `256` threads.
// Safe for both in-place (`x_out == x_in`) and out-of-place (`x_out != x_in`).
// `comb` layout: `[tokens, isrc=4, idst=4]` (`comb[tok * 16 + isrc * 4 + idst]`).
kernel void mhc_post_combine_f32(
    device const float* x_in [[buffer(0)]],
    device const float* branch_out [[buffer(1)]],
    device const float* post [[buffer(2)]],
    device const float* comb [[buffer(3)]],
    device float* x_out [[buffer(4)]],
    constant MhcPostCombineParams& p [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint tok = tgp.y;
    if (tok >= p.tokens) {
        return;
    }
    const uint H = p.hidden_size;
    device const float* xi = x_in + ulong(tok) * ulong(IHC_STREAMS * H);
    device float* xo = x_out + ulong(tok) * ulong(IHC_STREAMS * H);
    device const float* br = branch_out + ulong(tok) * ulong(p.branch_stride);
    device const float* pst = post + ulong(tok) * ulong(IHC_STREAMS);
    device const float* cm = comb + ulong(tok) * ulong(MHC_COMB_DIM);

    const float p0 = pst[0];
    const float p1 = pst[1];
    const float p2 = pst[2];
    const float p3 = pst[3];

    // Load 4x4 comb matrix `[isrc][idst]` into registers.
    const float c00 = cm[0],  c01 = cm[1],  c02 = cm[2],  c03 = cm[3];
    const float c10 = cm[4],  c11 = cm[5],  c12 = cm[6],  c13 = cm[7];
    const float c20 = cm[8],  c21 = cm[9],  c22 = cm[10], c23 = cm[11];
    const float c30 = cm[12], c31 = cm[13], c32 = cm[14], c33 = cm[15];

    if (((H & 3u) == 0u) && ((p.branch_stride & 3u) == 0u)) {
        const uint H4 = H >> 2u;
        const uint d4 = tgp.x * 256u + tid;
        if (d4 < H4) {
            device const float4* xi4 = reinterpret_cast<device const float4*>(xi);
            device float4* xo4 = reinterpret_cast<device float4*>(xo);
            device const float4* br4 = reinterpret_cast<device const float4*>(br);

            const float4 r0 = xi4[d4];
            const float4 r1 = xi4[H4 + d4];
            const float4 r2 = xi4[2u * H4 + d4];
            const float4 r3 = xi4[3u * H4 + d4];
            const float4 bv = br4[d4];

            const float4 y0 = fma(r3, float4(c30), fma(r2, float4(c20), fma(r1, float4(c10), fma(r0, float4(c00), bv * float4(p0)))));
            const float4 y1 = fma(r3, float4(c31), fma(r2, float4(c21), fma(r1, float4(c11), fma(r0, float4(c01), bv * float4(p1)))));
            const float4 y2 = fma(r3, float4(c32), fma(r2, float4(c22), fma(r1, float4(c12), fma(r0, float4(c02), bv * float4(p2)))));
            const float4 y3 = fma(r3, float4(c33), fma(r2, float4(c23), fma(r1, float4(c13), fma(r0, float4(c03), bv * float4(p3)))));

            xo4[d4] = y0;
            xo4[H4 + d4] = y1;
            xo4[2u * H4 + d4] = y2;
            xo4[3u * H4 + d4] = y3;
        }
        return;
    }

    const uint d0 = tgp.x * 1024u + tid;
    for (uint off = 0u; off < 4u; ++off) {
        const uint d = d0 + off * 256u;
        if (d < H) {
            const float r0 = xi[d];
            const float r1 = xi[H + d];
            const float r2 = xi[2u * H + d];
            const float r3 = xi[3u * H + d];
            const float bv = br[d];

            const float y0 = fma(r3, c30, fma(r2, c20, fma(r1, c10, fma(r0, c00, bv * p0))));
            const float y1 = fma(r3, c31, fma(r2, c21, fma(r1, c11, fma(r0, c01, bv * p1))));
            const float y2 = fma(r3, c32, fma(r2, c22, fma(r1, c12, fma(r0, c02, bv * p2))));
            const float y3 = fma(r3, c33, fma(r2, c23, fma(r1, c13, fma(r0, c03, bv * p3))));

            xo[d] = y0;
            xo[H + d] = y1;
            xo[2u * H + d] = y2;
            xo[3u * H + d] = y3;
        }
    }
}

// ============================================================================
// 8. 24-Head `IQ4_NL` Row Unpack & Direct Engram Gate (No Lookup Norm / Conv1d)
// ============================================================================

template <typename OutT>
IHC_INLINE void iq4_nl_unpack_rows_impl(
    device const uchar* raw,
    device OutT* out,
    constant Iq4NlUnpackParams& p,
    uint idx
) {
    const uint total_pairs = p.total_blocks * 16u;
    if (idx >= total_pairs) {
        return;
    }
    const uint blk_idx = idx >> 4u;
    const uint j = idx & 15u;
    device const uchar* blk = raw + ulong(blk_idx) * ulong(IQ4_NL_BLOCK_BYTES);
    const ushort d_bits = ushort(blk[0]) | (ushort(blk[1]) << 8u);
    const float d = float(as_type<half>(d_bits));
    const uchar q = blk[2u + j];
    const ulong dst_base = ulong(blk_idx) * ulong(IQ4_NL_BLOCK_VALUES);
    out[dst_base + ulong(j)] = OutT(d * float(KVALUES_IQ4_NL[q & 0x0Fu]));
    out[dst_base + ulong(j + 16u)] = OutT(d * float(KVALUES_IQ4_NL[q >> 4u]));
}

kernel void iq4_nl_unpack_rows_f32(
    device const uchar* raw [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant Iq4NlUnpackParams& p [[buffer(2)]],
    uint idx [[thread_position_in_grid]]
) {
    iq4_nl_unpack_rows_impl<float>(raw, out, p, idx);
}

kernel void iq4_nl_unpack_rows_f16(
    device const uchar* raw [[buffer(0)]],
    device half* out [[buffer(1)]],
    constant Iq4NlUnpackParams& p [[buffer(2)]],
    uint idx [[thread_position_in_grid]]
) {
    iq4_nl_unpack_rows_impl<half>(raw, out, p, idx);
}

// Direct 4-stream Engram gate (no per-head lookup norm, no Conv1d):
// `x_norm = rms_norm(x, rms_eps)`, `k_norm = rms_norm(key, rms_eps)`,
// `dot = sum_d (x_norm * engram_gate * k_norm) / sqrt(H)`,
// `gate = sigmoid(sqrt(max(|dot|, gate_floor)) * ((dot < 0) ? -1 : +1)) * keep[t]`,
// `x[t, s, d] += value[t, d] * gate`.
// Grid: `(4, tokens)`, `256` threads.
kernel void engram_direct_gate_apply_f32(
    device float* x [[buffer(0)]],
    device const float* key [[buffer(1)]],
    device const float* value [[buffer(2)]],
    device const float* engram_gate [[buffer(3)]],
    device const float* keep [[buffer(4)]],
    constant EngramDirectGateParams& p [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint s = tgp.x;
    const uint t = tgp.y;
    if (s >= IHC_STREAMS || t >= p.tokens) {
        return;
    }

    const float keep_val = (p.has_keep != 0u) ? keep[t] : 1.0f;
    if (keep_val == 0.0f) {
        return;
    }

    threadgroup float sh[8];
    const uint H = p.hidden_size;
    device float* xs = x + (ulong(t) * ulong(IHC_STREAMS) + ulong(s)) * ulong(H);
    device const float* ks = key + ulong(t) * ulong(p.key_token_stride) + ulong(s) * ulong(H);
    device const float* vs = value + ulong(t) * ulong(p.value_token_stride) + ulong(p.value_col_offset);
    device const float* eg = engram_gate + ulong(s) * ulong(H);

    float sx = 0.0f;
    float sk = 0.0f;
    for (uint d = tid; d < H; d += 256u) {
        const float xv = xs[d];
        const float kv = ks[d];
        sx = fma(xv, xv, sx);
        sk = fma(kv, kv, sk);
    }
    sx = ihc_tg_sum_256(sx, sh, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sk = ihc_tg_sum_256(sk, sh, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float xi = rsqrt(sx / float(H) + p.rms_eps);
    const float ki = rsqrt(sk / float(H) + p.rms_eps);

    float dot_acc = 0.0f;
    for (uint d = tid; d < H; d += 256u) {
        dot_acc = fma((xs[d] * xi) * eg[d], ks[d] * ki, dot_acc);
    }
    const float dot_val = ihc_tg_sum_256(dot_acc, sh, tid) * rsqrt(float(H));
    const float mag = sqrt(max(fabs(dot_val), p.gate_floor));
    const float sgn = (dot_val < 0.0f) ? -1.0f : 1.0f;
    const float gate = ihc_sigmoid(mag * sgn) * keep_val;

    for (uint d = tid; d < H; d += 256u) {
        xs[d] = fma(vs[d], gate, xs[d]);
    }
}
