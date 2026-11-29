// Model-agnostic Compressed IndexPool / Dynamic Sparse Attention (DSA) kernels
// (`genie.metallib`, Apple7-Apple11).
//
// Kernels:
// 1. `dsa_idx_store_f16`: packs `iv [T, 128]` and `ig [T, 128]` into `ivg [slots, 256]` FP16.
// 2. `dsa_idx_pool_{,tree_,mrope_}f16`: 4-token group softmax over `ig + intra_group_ape`,
//    weighted `iv` sum, `key_norm` RMSNorm(128), and trailing interleaved RoPE/3D MRoPE
//    on dims `64..127` at `4 * g` (with non-destructive `tmp_pooled` scratch for Tree-8).
// 3. `dsa_idx_q_{rope,rope_tree,mrope}_f16`: trailing interleaved RoPE/3D MRoPE on
//    `iq [T, 16, 128]` dims `64..127` -> FP16.
// 4. `dsa_idx_score_{,tree_}f32`: `simdgroup_half8x8` (`128` threads, `12 KiB` TG SRAM)
//    ReLU dot * `hw / sqrt(128 * 16)` scorer over pooled 4-token groups.
// 5. `dsa_idx_select_{,tree_}i32`: 4-pass 8-bit radix top-k (`top_pools = 511`) + causal
//    tail selector emitting strictly sorted ascending key slot IDs (`<= 2048`).
// 6. `dsa_idx_compact_kv_ivg_f16`: permutation-safe TG-staged compaction of accepted
//    Tree-8 paths across both MLA `kv_cache` and DSA `ivg`.

#include <metal_stdlib>
#include <metal_simdgroup_matrix>

using namespace metal;

#define DSA_INLINE inline __attribute__((always_inline))

constant uint DSA_IDX_DIM = 128u;
constant uint DSA_IVG_ROW = 256u;
constant uint DSA_ROTARY_OFFSET = 64u;
constant uint DSA_ROTARY_DIM = 64u;
constant uint DSA_POOL_RATIO = 4u;

struct DsaTreeParams {
    uint num_nodes;
    uint pad0;
    uint pad1;
    uint pad2;
    uchar depth[8];
    uchar ancestors[64];
};

struct DsaStoreParams {
    uint tokens;
    uint p0;
    uint ring_capacity;
    uint iv_stride;
    uint ig_stride;
    uint pad0;
    uint pad1;
    uint pad2;
};

struct DsaPoolParams {
    uint group_start;
    uint group_count;
    uint p0;
    uint ring_capacity;
    uint pos_base_token;
    float theta;
    float eps;
    uint pad0;
};

struct DsaQRopeParams {
    uint tokens;
    uint num_heads;
    uint p0;
    uint pos_row_offset;
    float theta;
    uint pad0;
    uint pad1;
    uint pad2;
};

struct DsaScoreParams {
    uint tokens;
    uint num_heads;
    uint p0;
    uint total_groups;
    uint score_stride;
    float head_scale;
    uint pad0;
    uint pad1;
};

struct DsaSelectParams {
    uint tokens;
    uint p0;
    uint top_pools;
    uint max_keys;
    uint score_stride;
    uint pad0;
    uint pad1;
    uint pad2;
};

struct DsaCompactKvIvgParams {
    uint p0;
    uint kv_ring_capacity;
    uint ivg_ring_capacity;
    uint kv_row_dim;
    uint accepted_len;
    uint pad0;
    uint pad1;
    uint pad2;
    uint accepted_nodes[8];
};

DSA_INLINE float dsa_tg_sum_128(float v, threadgroup float* sh, uint tid) {
    v = simd_sum(v);
    if ((tid & 31u) == 0u) {
        sh[tid >> 5u] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return sh[0] + sh[1] + sh[2] + sh[3];
}

DSA_INLINE void dsa_rope_pair64(
    float x0,
    float x1,
    int pos,
    uint pair_idx,
    float theta,
    thread float& o0,
    thread float& o1
) {
    const float inv_freq = 1.0f / pow(theta, float(2u * pair_idx) / float(DSA_ROTARY_DIM));
    const float angle = float(pos) * inv_freq;
    const float s = precise::sin(angle);
    const float c = precise::cos(angle);
    o0 = x0 * c - x1 * s;
    o1 = x0 * s + x1 * c;
}

// Order-preserving float -> uint32 key (`-0.0f` normalized to `+0.0f` in integer
// bits so `-ffast-math` cannot fold away signed-zero canonicalization).
DSA_INLINE uint dsa_f2key(float f) {
    uint b = as_type<uint>(f);
    b = ((b & 0x7FFFFFFFu) == 0u) ? 0u : b;
    return b ^ ((b >> 31u) != 0u ? 0xFFFFFFFFu : 0x80000000u);
}

// ============================================================================
// 1. `dsa_idx_store_f16`
// ============================================================================

kernel void dsa_idx_store_f16(
    device const float* iv [[buffer(0)]],
    device const float* ig [[buffer(1)]],
    device half* ivg [[buffer(2)]],
    constant DsaStoreParams& p [[buffer(3)]],
    uint t [[threadgroup_position_in_grid]],
    uint d [[thread_index_in_threadgroup]]
) {
    if (t >= p.tokens || d >= DSA_IDX_DIM) {
        return;
    }
    const uint phys = p.p0 + t;
    const uint slot = p.ring_capacity > 0u ? (phys % p.ring_capacity) : phys;
    device half* dst = ivg + ulong(slot) * ulong(DSA_IVG_ROW);
    dst[d] = half(iv[ulong(t) * ulong(p.iv_stride) + ulong(d)]);
    dst[DSA_IDX_DIM + d] = half(ig[ulong(t) * ulong(p.ig_stride) + ulong(d)]);
}

// ============================================================================
// 2. `dsa_idx_pool_{,tree_,mrope_}f16`
// ============================================================================

kernel void dsa_idx_pool_f16(
    device const half* ivg [[buffer(0)]],
    device const float* intra_group_ape [[buffer(1)]],
    device const float* key_norm [[buffer(2)]],
    device half* pooled [[buffer(3)]],
    constant DsaPoolParams& p [[buffer(4)]],
    uint bx [[threadgroup_position_in_grid]],
    uint d [[thread_index_in_threadgroup]]
) {
    if (bx >= p.group_count || d >= DSA_IDX_DIM) {
        return;
    }
    threadgroup float sh[4];
    threadgroup float sv[128];

    const uint g = p.group_start + bx;
    float logits[4];
    float mx = -INFINITY;
    #pragma unroll
    for (uint j = 0u; j < DSA_POOL_RATIO; ++j) {
        const uint phys = 4u * g + j;
        const uint slot = p.ring_capacity > 0u ? (phys % p.ring_capacity) : phys;
        const float l = float(ivg[ulong(slot) * ulong(DSA_IVG_ROW) + ulong(DSA_IDX_DIM + d)])
            + intra_group_ape[j * DSA_IDX_DIM + d];
        logits[j] = l;
        mx = max(mx, l);
    }
    float sum = 0.0f;
    #pragma unroll
    for (uint j = 0u; j < DSA_POOL_RATIO; ++j) {
        logits[j] = exp(logits[j] - mx);
        sum += logits[j];
    }
    float acc = 0.0f;
    #pragma unroll
    for (uint j = 0u; j < DSA_POOL_RATIO; ++j) {
        const uint phys = 4u * g + j;
        const uint slot = p.ring_capacity > 0u ? (phys % p.ring_capacity) : phys;
        acc = fma(logits[j] / sum, float(ivg[ulong(slot) * ulong(DSA_IVG_ROW) + ulong(d)]), acc);
    }

    const float ss = dsa_tg_sum_128(acc * acc, sh, d);
    const float inv = rsqrt(ss / float(DSA_IDX_DIM) + p.eps);
    float v = acc * inv * key_norm[d];
    sv[d] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (d >= DSA_ROTARY_OFFSET) {
        const uint i = (d - DSA_ROTARY_OFFSET) >> 1u;
        float o0 = 0.0f;
        float o1 = 0.0f;
        dsa_rope_pair64(
            sv[DSA_ROTARY_OFFSET + 2u * i],
            sv[DSA_ROTARY_OFFSET + 2u * i + 1u],
            int(4u * g),
            i,
            p.theta,
            o0,
            o1
        );
        v = ((d & 1u) != 0u) ? o1 : o0;
    }
    pooled[ulong(g) * ulong(DSA_IDX_DIM) + ulong(d)] = half(v);
}

kernel void dsa_idx_pool_mrope_f16(
    device const half* ivg [[buffer(0)]],
    device const float* intra_group_ape [[buffer(1)]],
    device const float* key_norm [[buffer(2)]],
    device const int* positions [[buffer(3)]],
    device const uchar* selector [[buffer(4)]],
    device half* pooled [[buffer(5)]],
    constant DsaPoolParams& p [[buffer(6)]],
    uint bx [[threadgroup_position_in_grid]],
    uint d [[thread_index_in_threadgroup]]
) {
    if (bx >= p.group_count || d >= DSA_IDX_DIM) {
        return;
    }
    threadgroup float sh[4];
    threadgroup float sv[128];

    const uint g = p.group_start + bx;
    float logits[4];
    float mx = -INFINITY;
    #pragma unroll
    for (uint j = 0u; j < DSA_POOL_RATIO; ++j) {
        const uint phys = 4u * g + j;
        const uint slot = p.ring_capacity > 0u ? (phys % p.ring_capacity) : phys;
        const float l = float(ivg[ulong(slot) * ulong(DSA_IVG_ROW) + ulong(DSA_IDX_DIM + d)])
            + intra_group_ape[j * DSA_IDX_DIM + d];
        logits[j] = l;
        mx = max(mx, l);
    }
    float sum = 0.0f;
    #pragma unroll
    for (uint j = 0u; j < DSA_POOL_RATIO; ++j) {
        logits[j] = exp(logits[j] - mx);
        sum += logits[j];
    }
    float acc = 0.0f;
    #pragma unroll
    for (uint j = 0u; j < DSA_POOL_RATIO; ++j) {
        const uint phys = 4u * g + j;
        const uint slot = p.ring_capacity > 0u ? (phys % p.ring_capacity) : phys;
        acc = fma(logits[j] / sum, float(ivg[ulong(slot) * ulong(DSA_IVG_ROW) + ulong(d)]), acc);
    }

    const float ss = dsa_tg_sum_128(acc * acc, sh, d);
    const float inv = rsqrt(ss / float(DSA_IDX_DIM) + p.eps);
    float v = acc * inv * key_norm[d];
    sv[d] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (d >= DSA_ROTARY_OFFSET) {
        const uint i = (d - DSA_ROTARY_OFFSET) >> 1u;
        const uint axis = uint(selector[i]);
        const uint tok_row = 4u * g - p.pos_base_token;
        const int pos = positions[ulong(tok_row) * 3ul + ulong(axis)];
        float o0 = 0.0f;
        float o1 = 0.0f;
        dsa_rope_pair64(
            sv[DSA_ROTARY_OFFSET + 2u * i],
            sv[DSA_ROTARY_OFFSET + 2u * i + 1u],
            pos,
            i,
            p.theta,
            o0,
            o1
        );
        v = ((d & 1u) != 0u) ? o1 : o0;
    }
    pooled[ulong(g) * ulong(DSA_IDX_DIM) + ulong(d)] = half(v);
}

// Grid: `(tokens, 2)`, `128` threads. Stages up to 2 completed speculative groups
// `g in [p0 / 4, (p0 + depth[t]) / 4)` per tree node into `tmp_pooled [tokens * 2, 128]`.
kernel void dsa_idx_pool_tree_f16(
    device const half* ivg [[buffer(0)]],
    device const float* intra_group_ape [[buffer(1)]],
    device const float* key_norm [[buffer(2)]],
    device half* tmp_pooled [[buffer(3)]],
    constant DsaPoolParams& p [[buffer(4)]],
    constant DsaTreeParams& tr [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint d [[thread_index_in_threadgroup]]
) {
    const uint t = tgp.x;
    const uint k = tgp.y;
    if (t >= tr.num_nodes || k >= 2u || d >= DSA_IDX_DIM) {
        return;
    }
    const uint g0 = p.p0 >> 2u;
    const uint grp_t = (p.p0 + uint(tr.depth[t & 7u])) >> 2u;
    const uint g = g0 + k;
    if (g >= grp_t) {
        return;
    }

    threadgroup float sh[4];
    threadgroup float sv[128];

    uint slots[4];
    #pragma unroll
    for (uint j = 0u; j < DSA_POOL_RATIO; ++j) {
        const uint lp = 4u * g + j;
        const uint phys = (lp < p.p0)
            ? lp
            : (p.p0 + uint(tr.ancestors[(t & 7u) * 8u + ((lp - p.p0) & 7u)]));
        slots[j] = p.ring_capacity > 0u ? (phys % p.ring_capacity) : phys;
    }

    float logits[4];
    float mx = -INFINITY;
    #pragma unroll
    for (uint j = 0u; j < DSA_POOL_RATIO; ++j) {
        const float l = float(ivg[ulong(slots[j]) * ulong(DSA_IVG_ROW) + ulong(DSA_IDX_DIM + d)])
            + intra_group_ape[j * DSA_IDX_DIM + d];
        logits[j] = l;
        mx = max(mx, l);
    }
    float sum = 0.0f;
    #pragma unroll
    for (uint j = 0u; j < DSA_POOL_RATIO; ++j) {
        logits[j] = exp(logits[j] - mx);
        sum += logits[j];
    }
    float acc = 0.0f;
    #pragma unroll
    for (uint j = 0u; j < DSA_POOL_RATIO; ++j) {
        acc = fma(logits[j] / sum, float(ivg[ulong(slots[j]) * ulong(DSA_IVG_ROW) + ulong(d)]), acc);
    }

    const float ss = dsa_tg_sum_128(acc * acc, sh, d);
    const float inv = rsqrt(ss / float(DSA_IDX_DIM) + p.eps);
    float v = acc * inv * key_norm[d];
    sv[d] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (d >= DSA_ROTARY_OFFSET) {
        const uint i = (d - DSA_ROTARY_OFFSET) >> 1u;
        float o0 = 0.0f;
        float o1 = 0.0f;
        dsa_rope_pair64(
            sv[DSA_ROTARY_OFFSET + 2u * i],
            sv[DSA_ROTARY_OFFSET + 2u * i + 1u],
            int(4u * g),
            i,
            p.theta,
            o0,
            o1
        );
        v = ((d & 1u) != 0u) ? o1 : o0;
    }
    tmp_pooled[ulong(t * 2u + k) * ulong(DSA_IDX_DIM) + ulong(d)] = half(v);
}

// ============================================================================
// 3. `dsa_idx_q_{rope,rope_tree,mrope}_f16`
// ============================================================================

kernel void dsa_idx_q_rope_f16(
    device const float* iq [[buffer(0)]],
    device half* out [[buffer(1)]],
    constant DsaQRopeParams& p [[buffer(2)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint d [[thread_index_in_threadgroup]]
) {
    const uint t = tgp.x;
    const uint h = tgp.y;
    if (t >= p.tokens || h >= p.num_heads || d >= DSA_IDX_DIM) {
        return;
    }
    const ulong base = (ulong(t) * ulong(p.num_heads) + ulong(h)) * ulong(DSA_IDX_DIM);
    float v = iq[base + ulong(d)];
    if (d >= DSA_ROTARY_OFFSET) {
        const uint i = (d - DSA_ROTARY_OFFSET) >> 1u;
        float o0 = 0.0f;
        float o1 = 0.0f;
        dsa_rope_pair64(
            iq[base + ulong(DSA_ROTARY_OFFSET + 2u * i)],
            iq[base + ulong(DSA_ROTARY_OFFSET + 2u * i + 1u)],
            int(p.p0 + t),
            i,
            p.theta,
            o0,
            o1
        );
        v = ((d & 1u) != 0u) ? o1 : o0;
    }
    out[base + ulong(d)] = half(v);
}

kernel void dsa_idx_q_rope_tree_f16(
    device const float* iq [[buffer(0)]],
    device half* out [[buffer(1)]],
    constant DsaQRopeParams& p [[buffer(2)]],
    constant DsaTreeParams& tr [[buffer(3)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint d [[thread_index_in_threadgroup]]
) {
    const uint t = tgp.x;
    const uint h = tgp.y;
    if (t >= p.tokens || h >= p.num_heads || d >= DSA_IDX_DIM) {
        return;
    }
    const ulong base = (ulong(t) * ulong(p.num_heads) + ulong(h)) * ulong(DSA_IDX_DIM);
    float v = iq[base + ulong(d)];
    if (d >= DSA_ROTARY_OFFSET) {
        const uint i = (d - DSA_ROTARY_OFFSET) >> 1u;
        const int pos = int(p.p0) + int(tr.depth[t & 7u]);
        float o0 = 0.0f;
        float o1 = 0.0f;
        dsa_rope_pair64(
            iq[base + ulong(DSA_ROTARY_OFFSET + 2u * i)],
            iq[base + ulong(DSA_ROTARY_OFFSET + 2u * i + 1u)],
            pos,
            i,
            p.theta,
            o0,
            o1
        );
        v = ((d & 1u) != 0u) ? o1 : o0;
    }
    out[base + ulong(d)] = half(v);
}

kernel void dsa_idx_q_mrope_f16(
    device const float* iq [[buffer(0)]],
    device const int* positions [[buffer(1)]],
    device const uchar* selector [[buffer(2)]],
    device half* out [[buffer(3)]],
    constant DsaQRopeParams& p [[buffer(4)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint d [[thread_index_in_threadgroup]]
) {
    const uint t = tgp.x;
    const uint h = tgp.y;
    if (t >= p.tokens || h >= p.num_heads || d >= DSA_IDX_DIM) {
        return;
    }
    const ulong base = (ulong(t) * ulong(p.num_heads) + ulong(h)) * ulong(DSA_IDX_DIM);
    float v = iq[base + ulong(d)];
    if (d >= DSA_ROTARY_OFFSET) {
        const uint i = (d - DSA_ROTARY_OFFSET) >> 1u;
        const uint axis = uint(selector[i]);
        const int pos = positions[ulong(p.pos_row_offset + t) * 3ul + ulong(axis)];
        float o0 = 0.0f;
        float o1 = 0.0f;
        dsa_rope_pair64(
            iq[base + ulong(DSA_ROTARY_OFFSET + 2u * i)],
            iq[base + ulong(DSA_ROTARY_OFFSET + 2u * i + 1u)],
            pos,
            i,
            p.theta,
            o0,
            o1
        );
        v = ((d & 1u) != 0u) ? o1 : o0;
    }
    out[base + ulong(d)] = half(v);
}

// ============================================================================
// 4. `dsa_idx_score_{,tree_}f32` (`simdgroup_half8x8`, `128` threads)
// ============================================================================

template <bool TREE>
DSA_INLINE void dsa_idx_score_impl(
    device const half* iq,
    device const float* hw,
    device const half* pooled,
    device const half* tmp_pooled,
    device float* score,
    constant DsaScoreParams& p,
    constant DsaTreeParams& tr,
    uint2 tgp,
    uint tid,
    uint sg,
    uint lane,
    threadgroup half* sQ,
    threadgroup half* sK,
    threadgroup float* shw
) {
    const uint t = tgp.y;
    const uint g0 = tgp.x * 64u;
    if (t >= p.tokens) {
        return;
    }
    const uint g_base = p.p0 >> 2u;
    const uint pos = p.p0 + (TREE ? uint(tr.depth[t & 7u]) : t);
    const uint grp = pos >> 2u;

    if (g0 >= grp) {
        if (tid < 64u && g0 + tid < p.total_groups) {
            score[ulong(t) * ulong(p.score_stride) + ulong(g0 + tid)] = -INFINITY;
        }
        return;
    }

    if (p.num_heads == 16u) {
        for (uint pass = 0u; pass < 2u; ++pass) {
            const uint idx = pass * 128u + tid;
            *reinterpret_cast<threadgroup uint4*>(sQ + idx * 8u) =
                *reinterpret_cast<device const uint4*>(iq + ulong(t) * 2048ul + ulong(idx * 8u));
        }
        if (tid < 16u) {
            shw[tid] = hw[ulong(t) * 16ul + ulong(tid)] * p.head_scale;
        }

        simdgroup_float8x8 s[2][2];
        for (uint i = 0u; i < 2u; ++i) {
            for (uint j = 0u; j < 2u; ++j) {
                s[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }
        }

        for (uint hk = 0u; hk < 2u; ++hk) {
            for (uint pass = 0u; pass < 4u; ++pass) {
                const uint idx = pass * 128u + tid;
                const uint gr = idx >> 3u;
                const uint gc = (idx & 7u) << 3u;
                const uint g = g0 + gr;
                uint4 kv = uint4(0u);
                if (g < grp && g < p.total_groups) {
                    device const half* pr = (!TREE || g < g_base)
                        ? (pooled + ulong(g) * ulong(DSA_IDX_DIM))
                        : (tmp_pooled + ulong(t * 2u + (g - g_base)) * ulong(DSA_IDX_DIM));
                    kv = *reinterpret_cast<device const uint4*>(pr + hk * 64u + gc);
                }
                *reinterpret_cast<threadgroup uint4*>(sK + gr * 64u + gc) = kv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint kk = 0u; kk < 8u; ++kk) {
                simdgroup_half8x8 qf0, qf1, kf0, kf1;
                simdgroup_load(qf0, sQ + hk * 64u + kk * 8u, 128);
                simdgroup_load(qf1, sQ + 8u * 128u + hk * 64u + kk * 8u, 128);
                simdgroup_load(kf0, sK + (sg * 16u) * 64u + kk * 8u, 64, ulong2(0, 0), true);
                simdgroup_load(kf1, sK + (sg * 16u + 8u) * 64u + kk * 8u, 64, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s[0][0], qf0, kf0, s[0][0]);
                simdgroup_multiply_accumulate(s[0][1], qf0, kf1, s[0][1]);
                simdgroup_multiply_accumulate(s[1][0], qf1, kf0, s[1][0]);
                simdgroup_multiply_accumulate(s[1][1], qf1, kf1, s[1][1]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const uint qid = lane >> 2u;
        const uint fm = (qid & 4u) + ((lane >> 1u) & 3u);
        const uint fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
        const float w0 = shw[fm];
        const float w1 = shw[8u + fm];
        for (uint j = 0u; j < 2u; ++j) {
            for (uint e = 0u; e < 2u; ++e) {
                float val = max(s[0][j].thread_elements()[e], 0.0f) * w0
                          + max(s[1][j].thread_elements()[e], 0.0f) * w1;
                val += simd_shuffle_xor(val, ushort(2));
                val += simd_shuffle_xor(val, ushort(4));
                val += simd_shuffle_xor(val, ushort(16));
                if (fm == 0u) {
                    const uint g = g0 + sg * 16u + j * 8u + fn + e;
                    if (g < p.total_groups) {
                        score[ulong(t) * ulong(p.score_stride) + ulong(g)] =
                            (g < grp) ? val : -INFINITY;
                    }
                }
            }
        }
    } else {
        // Shape-generic fallback for arbitrary `num_heads`
        if (tid < 64u) {
            const uint g = g0 + tid;
            if (g < p.total_groups) {
                if (g >= grp) {
                    score[ulong(t) * ulong(p.score_stride) + ulong(g)] = -INFINITY;
                } else {
                    device const half* pr = (!TREE || g < g_base)
                        ? (pooled + ulong(g) * ulong(DSA_IDX_DIM))
                        : (tmp_pooled + ulong(t * 2u + (g - g_base)) * ulong(DSA_IDX_DIM));
                    float res = 0.0f;
                    for (uint h = 0u; h < p.num_heads; ++h) {
                        device const half* qr = iq + (ulong(t) * ulong(p.num_heads) + ulong(h)) * ulong(DSA_IDX_DIM);
                        float dsum = 0.0f;
                        for (uint k = 0u; k < DSA_IDX_DIM; ++k) {
                            dsum = fma(float(qr[k]), float(pr[k]), dsum);
                        }
                        res += max(dsum, 0.0f) * (hw[ulong(t) * ulong(p.num_heads) + ulong(h)] * p.head_scale);
                    }
                    score[ulong(t) * ulong(p.score_stride) + ulong(g)] = res;
                }
            }
        }
    }
}

kernel void dsa_idx_score_f32(
    device const half* iq [[buffer(0)]],
    device const float* hw [[buffer(1)]],
    device const half* pooled [[buffer(2)]],
    device float* score [[buffer(3)]],
    constant DsaScoreParams& p [[buffer(4)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup half sQ[16 * 128];
    threadgroup half sK[64 * 64];
    threadgroup float shw[16];
    constant DsaTreeParams* dummy_tr = reinterpret_cast<constant DsaTreeParams*>(&p);
    dsa_idx_score_impl<false>(iq, hw, pooled, nullptr, score, p, *dummy_tr, tgp, tid, sg, lane, sQ, sK, shw);
}

kernel void dsa_idx_score_tree_f32(
    device const half* iq [[buffer(0)]],
    device const float* hw [[buffer(1)]],
    device const half* pooled [[buffer(2)]],
    device const half* tmp_pooled [[buffer(3)]],
    device float* score [[buffer(4)]],
    constant DsaScoreParams& p [[buffer(5)]],
    constant DsaTreeParams& tr [[buffer(6)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup half sQ[16 * 128];
    threadgroup half sK[64 * 64];
    threadgroup float shw[16];
    dsa_idx_score_impl<true>(iq, hw, pooled, tmp_pooled, score, p, tr, tgp, tid, sg, lane, sQ, sK, shw);
}

// ============================================================================
// 5. `dsa_idx_select_{,tree_}i32` (4-pass 8-bit Radix Top-K + Sorted Emission)
// ============================================================================

template <bool TREE>
DSA_INLINE void dsa_idx_select_impl(
    device const float* score,
    device int* keys,
    device int* nkeys,
    constant DsaSelectParams& p,
    constant DsaTreeParams& tr,
    uint t,
    uint tid,
    threadgroup atomic_uint* hist,
    threadgroup int* red_a,
    threadgroup int* red_b,
    threadgroup uint* s_byte,
    threadgroup int* s_above
) {
    if (t >= p.tokens) {
        return;
    }
    const int pos = int(p.p0) + (TREE ? int(tr.depth[t & 7u]) : int(t));
    const int grp = pos >> 2;
    const int top_pools = int(p.top_pools);
    device int* kl = keys + ulong(t) * ulong(p.max_keys);

    if (grp <= top_pools) {
        for (int i = int(tid); i <= pos; i += 256) {
            kl[i] = i;
        }
        if (tid == 0u) {
            nkeys[t] = pos + 1;
        }
        return;
    }

    device const float* sc = score + ulong(t) * ulong(p.score_stride);
    uint kc[8];
    const bool cached = (grp <= 2048);
    if (cached) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int g = int(tid) + r * 256;
            kc[r] = (g < grp) ? dsa_f2key(sc[g]) : 0u;
        }
    }

    uint prefix = 0u;
    int rem = top_pools;
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;

    for (uint pass = 0u; pass < 4u; ++pass) {
        const uint shift = (3u - pass) * 8u;
        const uint mask = (pass == 0u) ? 0u : (~0u << (shift + 8u));
        atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (cached) {
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int g = int(tid) + r * 256;
                if (g < grp) {
                    const uint k = kc[r];
                    if (pass == 0u || (k & mask) == prefix) {
                        atomic_fetch_add_explicit(&hist[(k >> shift) & 255u], 1u, memory_order_relaxed);
                    }
                }
            }
        } else {
            for (int g = int(tid); g < grp; g += 256) {
                const uint k = dsa_f2key(sc[g]);
                if (pass == 0u || (k & mask) == prefix) {
                    atomic_fetch_add_explicit(&hist[(k >> shift) & 255u], 1u, memory_order_relaxed);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint c0 = atomic_load_explicit(&hist[255u - tid], memory_order_relaxed);
        const uint sg_inc = simd_prefix_inclusive_sum(c0);
        if (lane == 31u) {
            red_a[sg] = int(sg_inc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint base = 0u;
        for (uint w = 0u; w < sg; ++w) {
            base += uint(red_a[w]);
        }
        const uint cum = base + sg_inc;
        const uint prev = cum - c0;
        if (prev < uint(rem) && cum >= uint(rem)) {
            *s_byte = 255u - tid;
            *s_above = int(prev);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        prefix |= ((*s_byte) << shift);
        rem -= (*s_above);
    }

    const uint thr = prefix;
    const int n_eq_need = rem;

    // Two-stage parallel scan over contiguous `[g0, g1)` slices guarantees strictly
    // increasing emitted slot IDs even when tie scores `k == thr` occur!
    const int per = (grp + 255) / 256;
    const int g0 = int(tid) * per;
    const int g1 = min(grp, g0 + per);

    int cnt_eq = 0;
    for (int g = g0; g < g1; ++g) {
        const uint k = dsa_f2key(sc[g]);
        cnt_eq += (k == thr) ? 1 : 0;
    }
    const int ex_eq = simd_prefix_exclusive_sum(cnt_eq);
    if (lane == 31u) {
        red_a[sg] = ex_eq + cnt_eq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int base_eq = 0;
    for (uint w = 0u; w < sg; ++w) {
        base_eq += red_a[w];
    }
    int eq_rank_0 = base_eq + ex_eq;

    int eq_rank = eq_rank_0;
    int cnt_sel = 0;
    for (int g = g0; g < g1; ++g) {
        const uint k = dsa_f2key(sc[g]);
        if (k > thr) {
            ++cnt_sel;
        } else if (k == thr) {
            if (eq_rank < n_eq_need) {
                ++cnt_sel;
            }
            ++eq_rank;
        }
    }

    const int ex_sel = simd_prefix_exclusive_sum(cnt_sel);
    if (lane == 31u) {
        red_b[sg] = ex_sel + cnt_sel;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int base_sel = 0;
    for (uint w = 0u; w < sg; ++w) {
        base_sel += red_b[w];
    }
    int out_idx = base_sel + ex_sel;
    eq_rank = eq_rank_0;
    for (int g = g0; g < g1; ++g) {
        const uint k = dsa_f2key(sc[g]);
        bool take = false;
        if (k > thr) {
            take = true;
        } else if (k == thr) {
            if (eq_rank < n_eq_need) {
                take = true;
            }
            ++eq_rank;
        }
        if (take) {
            const int b4 = 4 * out_idx;
            kl[b4 + 0] = 4 * g;
            kl[b4 + 1] = 4 * g + 1;
            kl[b4 + 2] = 4 * g + 2;
            kl[b4 + 3] = 4 * g + 3;
            ++out_idx;
        }
    }

    const int nown = pos - 4 * grp + 1;
    for (int i = int(tid); i < nown; i += 256) {
        kl[4 * top_pools + i] = 4 * grp + i;
    }
    if (tid == 0u) {
        nkeys[t] = 4 * top_pools + nown;
    }
}

kernel void dsa_idx_select_i32(
    device const float* score [[buffer(0)]],
    device int* keys [[buffer(1)]],
    device int* nkeys [[buffer(2)]],
    constant DsaSelectParams& p [[buffer(3)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup atomic_uint hist[256];
    threadgroup int red_a[8];
    threadgroup int red_b[8];
    threadgroup uint s_byte;
    threadgroup int s_above;
    constant DsaTreeParams* dummy_tr = reinterpret_cast<constant DsaTreeParams*>(&p);
    dsa_idx_select_impl<false>(score, keys, nkeys, p, *dummy_tr, t, tid, hist, red_a, red_b, &s_byte, &s_above);
}

kernel void dsa_idx_select_tree_i32(
    device const float* score [[buffer(0)]],
    device int* keys [[buffer(1)]],
    device int* nkeys [[buffer(2)]],
    constant DsaSelectParams& p [[buffer(3)]],
    constant DsaTreeParams& tr [[buffer(4)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup atomic_uint hist[256];
    threadgroup int red_a[8];
    threadgroup int red_b[8];
    threadgroup uint s_byte;
    threadgroup int s_above;
    dsa_idx_select_impl<true>(score, keys, nkeys, p, tr, t, tid, hist, red_a, red_b, &s_byte, &s_above);
}

// ============================================================================
// 6. `dsa_idx_compact_kv_ivg_f16` (Permutation-Safe Tree-8 KV + ivg Compaction)
// ============================================================================

kernel void dsa_idx_compact_kv_ivg_f16(
    device half* kv_cache [[buffer(0)]],
    device half* ivg [[buffer(1)]],
    constant DsaCompactKvIvgParams& p [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint nthr [[threads_per_threadgroup]]
) {
    threadgroup half stage_kv[8][576];  // 9.0 KiB
    threadgroup half stage_ivg[8][256]; // 4.0 KiB
    const uint n = min(p.accepted_len, 8u);

    // 1. Compact MLA `kv_cache` in chunks of up to 576 halfs
    for (uint col0 = 0u; col0 < p.kv_row_dim; col0 += 576u) {
        const uint cols = min(576u, p.kv_row_dim - col0);
        for (uint k = 0u; k < n; ++k) {
            const uint src_phys = p.p0 + p.accepted_nodes[k];
            const uint src_slot = p.kv_ring_capacity > 0u ? (src_phys % p.kv_ring_capacity) : src_phys;
            device const half* src = kv_cache + ulong(src_slot) * ulong(p.kv_row_dim) + ulong(col0);
            for (uint c = tid; c < cols; c += nthr) {
                stage_kv[k][c] = src[c];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0u; k < n; ++k) {
            const uint dst_phys = p.p0 + k;
            const uint dst_slot = p.kv_ring_capacity > 0u ? (dst_phys % p.kv_ring_capacity) : dst_phys;
            device half* dst = kv_cache + ulong(dst_slot) * ulong(p.kv_row_dim) + ulong(col0);
            for (uint c = tid; c < cols; c += nthr) {
                dst[c] = stage_kv[k][c];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 2. Compact DSA `ivg [slots, 256]`
    for (uint k = 0u; k < n; ++k) {
        const uint src_phys = p.p0 + p.accepted_nodes[k];
        const uint src_slot = p.ivg_ring_capacity > 0u ? (src_phys % p.ivg_ring_capacity) : src_phys;
        device const half* src = ivg + ulong(src_slot) * ulong(DSA_IVG_ROW);
        for (uint c = tid; c < DSA_IVG_ROW; c += nthr) {
            stage_ivg[k][c] = src[c];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = 0u; k < n; ++k) {
        const uint dst_phys = p.p0 + k;
        const uint dst_slot = p.ivg_ring_capacity > 0u ? (dst_phys % p.ivg_ring_capacity) : dst_phys;
        device half* dst = ivg + ulong(dst_slot) * ulong(DSA_IVG_ROW);
        for (uint c = tid; c < DSA_IVG_ROW; c += nthr) {
            dst[c] = stage_ivg[k][c];
        }
    }
}
