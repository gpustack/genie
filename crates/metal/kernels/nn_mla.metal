// Universal Absorbed Multi-Head Latent Attention (MLA) and trailing
// interleaved-pair `(2i, 2i+1)` RoPE / 3D `(t, h, w)` MRoPE kernels
// (`genie.metallib`, Apple7-Apple11).
//
// Model-agnostic operator primitives:
// 1. `rope_trailing_interleaved_{f32,f16}` & `mrope_trailing_interleaved_{f32,f16}`:
//    rotates consecutive pairs `(offset + 2i, offset + 2i + 1)` on the trailing
//    `rotary_dim` channels (`offset = head_dim - rotary_dim`) with arbitrary
//    `theta` and per-pair 3D `(t, h, w)` axis selector.
// 2. `mla_write_kv_{,tree_,mrope_}f16` & `mla_compact_kv_tree_f16`:
//    writes `[rms_norm(kv_cmpr[0..kv_lora], kv_a_layernorm) | rope(k_pe)]` into
//    single-head compressed FP16 KV cache (`[slots, kv_lora + qk_rope]`) using
//    linear slots (`ring_capacity == 0`) or SWA ring slots (`ring_capacity > 0`).
// 3. `mla_prep_q_{q8,q4,bf16}_{decode,mma}` (+ `mla_rope_q_{tree,mrope}_f16`):
//    absorbs `q_nope` `[T, NH, qk_nope]` against pre-split `[NH, kv_lora, qk_nope]`
//    `embed_q` (`Q8G64` / `Q4G64` / `BF16`) and concatenates trailing interleaved
//    RoPE `q_pe` into `qa [T, NH, kv_lora + qk_rope]`.
// 4. `mla_attend_flash_bm16_{,tree_,splitk_part_,splitk_part_tree_}f16`,
//    `mla_attend_splitk_reduce_f16`, & `mla_attend_generic_f16`:
//    low-register-pressure `BM = 16 x BN = 64` `simdgroup_half8x8` Flash-MLA
//    (`16` FP32 `8x8` accumulators = `32` floats/lane, zero spills, `11.2 KiB`
//    TG SRAM) + Split-K decode across causal, SWA-ring, sparse key-list, and
//    Tree-8 ancestor masks with deferred-sink FP32 online softmax.
// 5. `mla_vup_gate_{q8,q4,bf16}_{decode,mma}`:
//    decompresses `ctx [T, NH, kv_lora]` against pre-split `[NH, v_head_dim, kv_lora]`
//    `unembed_out` (`Q8G64` / `Q4G64` / `BF16`) fused with `* sigmoid(linear_gate)`.

#include <metal_stdlib>
#include <metal_simdgroup_matrix>

using namespace metal;

#define MLA_INLINE inline __attribute__((always_inline))

constant uint MLA_FAST_KV_LORA = 512u;
constant uint MLA_FAST_KV_ROW = 576u;
constant uint MLA_SPLIT_STRIDE = 514u; // {m, l, acc[512]}

struct MlaTreeParams {
    uint num_nodes;
    uint pad0;
    uint pad1;
    uint pad2;
    uchar depth[8];
    uchar ancestors[64]; // ancestors[t * 8 + d]
};

struct TrailingRopeParams {
    uint tokens;
    uint num_heads;
    uint head_dim;
    uint rotary_dim;
    uint pos_offset;
    float theta;
    uint head_stride;
    uint token_stride;
};

struct MlaWriteKvParams {
    uint tokens;
    uint kv_lora;
    uint qk_rope;
    uint p0;
    uint ring_capacity;
    uint input_stride;
    uint pos_row_offset;
    float theta;
    float eps;
    uint pad0;
    uint pad1;
    uint pad2;
};

struct MlaCompactKvParams {
    uint p0;
    uint ring_capacity;
    uint kv_row_dim;
    uint accepted_len;
    uint accepted_nodes[8];
};

struct MlaPrepQParams {
    uint tokens;
    uint num_heads;
    uint kv_lora;
    uint qk_nope;
    uint qk_rope;
    uint p0;
    uint q_nope_head_stride;
    uint q_nope_token_stride;
    uint q_pe_head_stride;
    uint q_pe_token_stride;
    uint pos_row_offset;
    uint skip_rope;
    float theta;
    uint pad0;
    uint pad1;
    uint pad2;
};

struct MlaAttendParams {
    uint tokens;
    uint num_heads;
    uint kv_lora;
    uint qk_rope;
    uint p0;
    uint mode; // 0 = Causal, 1 = SWA-ring, 2 = Sparse key-list
    uint window_size;
    uint ring_capacity;
    uint max_keys;
    uint cache_slots;
    uint num_splits;
    float scale;
};

struct MlaVupGateParams {
    uint tokens;
    uint num_heads;
    uint kv_lora;
    uint v_head_dim;
    uint gate_token_stride;
    uint out_token_stride;
    uint pad0;
    uint pad1;
};

MLA_INLINE float mla_bf16_to_f32(ushort bits) {
    return as_type<float>(uint(bits) << 16u);
}

MLA_INLINE float mla_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

MLA_INLINE float mla_tg_sum(float v, threadgroup float* sh, uint tid, uint nthr) {
    v = simd_sum(v);
    if ((tid & 31u) == 0u) {
        sh[tid >> 5u] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    const uint nsg = nthr >> 5u;
    for (uint s = 0u; s < nsg; ++s) {
        total += sh[s];
    }
    return total;
}

MLA_INLINE void mla_rope_pair(
    float x0,
    float x1,
    int pos,
    uint pair_idx,
    uint rotary_dim,
    float theta,
    thread float& o0,
    thread float& o1
) {
    const float inv_freq = 1.0f / pow(theta, float(2u * pair_idx) / float(rotary_dim));
    const float angle = float(pos) * inv_freq;
    const float s = precise::sin(angle);
    const float c = precise::cos(angle);
    o0 = x0 * c - x1 * s;
    o1 = x0 * s + x1 * c;
}

MLA_INLINE void mla_dequant_q8_8(
    uint2 packed8,
    float scale,
    float bias,
    thread float4& w0,
    thread float4& w1
) {
    const uchar4 q0 = as_type<uchar4>(packed8.x);
    const uchar4 q1 = as_type<uchar4>(packed8.y);
    w0 = fma(float4(q0), float4(scale), float4(bias));
    w1 = fma(float4(q1), float4(scale), float4(bias));
}

MLA_INLINE void mla_dequant_q4_8(
    uint word,
    float scale,
    float bias,
    thread float4& w0,
    thread float4& w1
) {
    const float4 q0 = float4(
        float((word >> 0u) & 0xFu),
        float((word >> 4u) & 0xFu),
        float((word >> 8u) & 0xFu),
        float((word >> 12u) & 0xFu)
    );
    const float4 q1 = float4(
        float((word >> 16u) & 0xFu),
        float((word >> 20u) & 0xFu),
        float((word >> 24u) & 0xFu),
        float((word >> 28u) & 0xFu)
    );
    w0 = fma(q0, float4(scale), float4(bias));
    w1 = fma(q1, float4(scale), float4(bias));
}

MLA_INLINE void mla_dequant_bf16_8(
    uint4 raw8,
    thread float4& w0,
    thread float4& w1
) {
    const ushort4 b0 = as_type<ushort4>(raw8.xy);
    const ushort4 b1 = as_type<ushort4>(raw8.zw);
    w0 = float4(
        mla_bf16_to_f32(b0.x),
        mla_bf16_to_f32(b0.y),
        mla_bf16_to_f32(b0.z),
        mla_bf16_to_f32(b0.w)
    );
    w1 = float4(
        mla_bf16_to_f32(b1.x),
        mla_bf16_to_f32(b1.y),
        mla_bf16_to_f32(b1.z),
        mla_bf16_to_f32(b1.w)
    );
}

// ============================================================================
// 1. Standalone Trailing Interleaved-Pair RoPE & 3D MRoPE
// ============================================================================

template <typename T>
MLA_INLINE void rope_trailing_interleaved_impl(
    device const T* src,
    device T* dst,
    constant TrailingRopeParams& p,
    uint idx
) {
    const uint total = p.tokens * p.num_heads * p.head_dim;
    if (idx >= total) {
        return;
    }
    const uint d = idx % p.head_dim;
    const uint rem = idx / p.head_dim;
    const uint h = rem % p.num_heads;
    const uint t = rem / p.num_heads;
    const ulong base = ulong(t) * ulong(p.token_stride) + ulong(h) * ulong(p.head_stride);
    const uint offset = p.head_dim - p.rotary_dim;

    if (d < offset) {
        dst[base + ulong(d)] = src[base + ulong(d)];
        return;
    }
    const uint rel = d - offset;
    if ((rel & 1u) != 0u) {
        return;
    }
    const uint pair_idx = rel >> 1u;
    const float x0 = float(src[base + ulong(d)]);
    const float x1 = float(src[base + ulong(d + 1u)]);
    float o0 = 0.0f;
    float o1 = 0.0f;
    mla_rope_pair(x0, x1, int(p.pos_offset + t), pair_idx, p.rotary_dim, p.theta, o0, o1);
    dst[base + ulong(d)] = T(o0);
    dst[base + ulong(d + 1u)] = T(o1);
}

template <typename T>
MLA_INLINE void mrope_trailing_interleaved_impl(
    device const T* src,
    device const int* positions,
    device const uchar* selector,
    device T* dst,
    constant TrailingRopeParams& p,
    uint idx
) {
    const uint total = p.tokens * p.num_heads * p.head_dim;
    if (idx >= total) {
        return;
    }
    const uint d = idx % p.head_dim;
    const uint rem = idx / p.head_dim;
    const uint h = rem % p.num_heads;
    const uint t = rem / p.num_heads;
    const ulong base = ulong(t) * ulong(p.token_stride) + ulong(h) * ulong(p.head_stride);
    const uint offset = p.head_dim - p.rotary_dim;

    if (d < offset) {
        dst[base + ulong(d)] = src[base + ulong(d)];
        return;
    }
    const uint rel = d - offset;
    if ((rel & 1u) != 0u) {
        return;
    }
    const uint pair_idx = rel >> 1u;
    const uint axis = uint(selector[pair_idx]);
    const int pos = positions[ulong(p.pos_offset + t) * 3ul + ulong(axis)];
    const float x0 = float(src[base + ulong(d)]);
    const float x1 = float(src[base + ulong(d + 1u)]);
    float o0 = 0.0f;
    float o1 = 0.0f;
    mla_rope_pair(x0, x1, pos, pair_idx, p.rotary_dim, p.theta, o0, o1);
    dst[base + ulong(d)] = T(o0);
    dst[base + ulong(d + 1u)] = T(o1);
}

kernel void rope_trailing_interleaved_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant TrailingRopeParams& p [[buffer(2)]],
    uint idx [[thread_position_in_grid]]
) {
    rope_trailing_interleaved_impl<float>(src, dst, p, idx);
}

kernel void rope_trailing_interleaved_f16(
    device const half* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant TrailingRopeParams& p [[buffer(2)]],
    uint idx [[thread_position_in_grid]]
) {
    rope_trailing_interleaved_impl<half>(src, dst, p, idx);
}

kernel void mrope_trailing_interleaved_f32(
    device const float* src [[buffer(0)]],
    device const int* positions [[buffer(1)]],
    device const uchar* selector [[buffer(2)]],
    device float* dst [[buffer(3)]],
    constant TrailingRopeParams& p [[buffer(4)]],
    uint idx [[thread_position_in_grid]]
) {
    mrope_trailing_interleaved_impl<float>(src, positions, selector, dst, p, idx);
}

kernel void mrope_trailing_interleaved_f16(
    device const half* src [[buffer(0)]],
    device const int* positions [[buffer(1)]],
    device const uchar* selector [[buffer(2)]],
    device half* dst [[buffer(3)]],
    constant TrailingRopeParams& p [[buffer(4)]],
    uint idx [[thread_position_in_grid]]
) {
    mrope_trailing_interleaved_impl<half>(src, positions, selector, dst, p, idx);
}

// ============================================================================
// 2. Single-Head Compressed KV Cache Write & Tree Compaction
// ============================================================================

kernel void mla_write_kv_f16(
    device const float* kv_a [[buffer(0)]],
    device const float* norm_w [[buffer(1)]],
    device half* kv_cache [[buffer(2)]],
    constant MlaWriteKvParams& p [[buffer(3)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint nthr [[threads_per_threadgroup]]
) {
    if (t >= p.tokens) {
        return;
    }
    threadgroup float sh[32];
    device const float* row = kv_a + ulong(t) * ulong(p.input_stride);
    float ss = 0.0f;
    for (uint c = tid; c < p.kv_lora; c += nthr) {
        const float v = row[c];
        ss = fma(v, v, ss);
    }
    ss = mla_tg_sum(ss, sh, tid, nthr);
    const float inv = rsqrt(ss / float(p.kv_lora) + p.eps);

    const uint phys = p.p0 + t;
    const uint slot = p.ring_capacity > 0u ? (phys % p.ring_capacity) : phys;
    const uint kv_row_dim = p.kv_lora + p.qk_rope;
    device half* dst = kv_cache + ulong(slot) * ulong(kv_row_dim);

    for (uint c = tid; c < p.kv_lora; c += nthr) {
        dst[c] = half(row[c] * inv * norm_w[c]);
    }
    const uint rope_pairs = p.qk_rope >> 1u;
    for (uint i = tid; i < rope_pairs; i += nthr) {
        const uint k0 = p.kv_lora + 2u * i;
        float o0 = 0.0f;
        float o1 = 0.0f;
        mla_rope_pair(row[k0], row[k0 + 1u], int(phys), i, p.qk_rope, p.theta, o0, o1);
        dst[k0] = half(o0);
        dst[k0 + 1u] = half(o1);
    }
}

kernel void mla_write_kv_tree_f16(
    device const float* kv_a [[buffer(0)]],
    device const float* norm_w [[buffer(1)]],
    device half* kv_cache [[buffer(2)]],
    constant MlaWriteKvParams& p [[buffer(3)]],
    constant MlaTreeParams& tr [[buffer(4)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint nthr [[threads_per_threadgroup]]
) {
    if (t >= p.tokens) {
        return;
    }
    threadgroup float sh[32];
    device const float* row = kv_a + ulong(t) * ulong(p.input_stride);
    float ss = 0.0f;
    for (uint c = tid; c < p.kv_lora; c += nthr) {
        const float v = row[c];
        ss = fma(v, v, ss);
    }
    ss = mla_tg_sum(ss, sh, tid, nthr);
    const float inv = rsqrt(ss / float(p.kv_lora) + p.eps);

    const uint phys = p.p0 + t;
    const uint slot = p.ring_capacity > 0u ? (phys % p.ring_capacity) : phys;
    const int lpos = int(p.p0) + int(tr.depth[t & 7u]);
    const uint kv_row_dim = p.kv_lora + p.qk_rope;
    device half* dst = kv_cache + ulong(slot) * ulong(kv_row_dim);

    for (uint c = tid; c < p.kv_lora; c += nthr) {
        dst[c] = half(row[c] * inv * norm_w[c]);
    }
    const uint rope_pairs = p.qk_rope >> 1u;
    for (uint i = tid; i < rope_pairs; i += nthr) {
        const uint k0 = p.kv_lora + 2u * i;
        float o0 = 0.0f;
        float o1 = 0.0f;
        mla_rope_pair(row[k0], row[k0 + 1u], lpos, i, p.qk_rope, p.theta, o0, o1);
        dst[k0] = half(o0);
        dst[k0 + 1u] = half(o1);
    }
}

kernel void mla_write_kv_mrope_f16(
    device const float* kv_a [[buffer(0)]],
    device const float* norm_w [[buffer(1)]],
    device const int* positions [[buffer(2)]],
    device const uchar* selector [[buffer(3)]],
    device half* kv_cache [[buffer(4)]],
    constant MlaWriteKvParams& p [[buffer(5)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint nthr [[threads_per_threadgroup]]
) {
    if (t >= p.tokens) {
        return;
    }
    threadgroup float sh[32];
    device const float* row = kv_a + ulong(t) * ulong(p.input_stride);
    float ss = 0.0f;
    for (uint c = tid; c < p.kv_lora; c += nthr) {
        const float v = row[c];
        ss = fma(v, v, ss);
    }
    ss = mla_tg_sum(ss, sh, tid, nthr);
    const float inv = rsqrt(ss / float(p.kv_lora) + p.eps);

    const uint phys = p.p0 + t;
    const uint slot = p.ring_capacity > 0u ? (phys % p.ring_capacity) : phys;
    const uint kv_row_dim = p.kv_lora + p.qk_rope;
    device half* dst = kv_cache + ulong(slot) * ulong(kv_row_dim);

    for (uint c = tid; c < p.kv_lora; c += nthr) {
        dst[c] = half(row[c] * inv * norm_w[c]);
    }
    const uint rope_pairs = p.qk_rope >> 1u;
    const ulong pos_base = ulong(p.pos_row_offset + t) * 3ul;
    for (uint i = tid; i < rope_pairs; i += nthr) {
        const uint axis = uint(selector[i]);
        const int pos = positions[pos_base + ulong(axis)];
        const uint k0 = p.kv_lora + 2u * i;
        float o0 = 0.0f;
        float o1 = 0.0f;
        mla_rope_pair(row[k0], row[k0 + 1u], pos, i, p.qk_rope, p.theta, o0, o1);
        dst[k0] = half(o0);
        dst[k0 + 1u] = half(o1);
    }
}

// Permutation-safe Tree-8 KV compaction for SWA / non-DSA layers:
// stages up to 8 rows in chunks of 1024 halfs (`16 KiB` TG SRAM) before writing
// destination slots `(p0 + k) % ring_capacity`.
kernel void mla_compact_kv_tree_f16(
    device half* kv_cache [[buffer(0)]],
    constant MlaCompactKvParams& p [[buffer(1)]],
    uint tid [[thread_index_in_threadgroup]],
    uint nthr [[threads_per_threadgroup]]
) {
    threadgroup half stage[8][1024];
    const uint n = min(p.accepted_len, 8u);
    for (uint col0 = 0u; col0 < p.kv_row_dim; col0 += 1024u) {
        const uint cols = min(1024u, p.kv_row_dim - col0);
        for (uint k = 0u; k < n; ++k) {
            const uint src_phys = p.p0 + p.accepted_nodes[k];
            const uint src_slot = p.ring_capacity > 0u ? (src_phys % p.ring_capacity) : src_phys;
            device const half* src = kv_cache + ulong(src_slot) * ulong(p.kv_row_dim) + ulong(col0);
            for (uint c = tid; c < cols; c += nthr) {
                stage[k][c] = src[c];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0u; k < n; ++k) {
            const uint dst_phys = p.p0 + k;
            const uint dst_slot = p.ring_capacity > 0u ? (dst_phys % p.ring_capacity) : dst_phys;
            device half* dst = kv_cache + ulong(dst_slot) * ulong(p.kv_row_dim) + ulong(col0);
            for (uint c = tid; c < cols; c += nthr) {
                dst[c] = stage[k][c];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// 3. Absorbed Q Preparation (`mla_prep_q`) + Tree/MRoPE `q_pe` Writers
// ============================================================================

kernel void mla_rope_q_tree_f16(
    device const float* q_pe [[buffer(0)]],
    device half* qa [[buffer(1)]],
    constant MlaPrepQParams& p [[buffer(2)]],
    constant MlaTreeParams& tr [[buffer(3)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint h = tgp.x;
    const uint t = tgp.y;
    if (h >= p.num_heads || t >= p.tokens) {
        return;
    }
    const uint kv_row_dim = p.kv_lora + p.qk_rope;
    const uint rope_pairs = p.qk_rope >> 1u;
    const int lpos = int(p.p0) + int(tr.depth[t & 7u]);
    device const float* qp = q_pe + ulong(t) * ulong(p.q_pe_token_stride) + ulong(h) * ulong(p.q_pe_head_stride);
    device half* dst = qa + (ulong(t) * ulong(p.num_heads) + ulong(h)) * ulong(kv_row_dim) + ulong(p.kv_lora);
    for (uint i = tid; i < rope_pairs; i += 32u) {
        float o0 = 0.0f;
        float o1 = 0.0f;
        mla_rope_pair(qp[2u * i], qp[2u * i + 1u], lpos, i, p.qk_rope, p.theta, o0, o1);
        dst[2u * i] = half(o0);
        dst[2u * i + 1u] = half(o1);
    }
}

kernel void mla_rope_q_mrope_f16(
    device const float* q_pe [[buffer(0)]],
    device const int* positions [[buffer(1)]],
    device const uchar* selector [[buffer(2)]],
    device half* qa [[buffer(3)]],
    constant MlaPrepQParams& p [[buffer(4)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint h = tgp.x;
    const uint t = tgp.y;
    if (h >= p.num_heads || t >= p.tokens) {
        return;
    }
    const uint kv_row_dim = p.kv_lora + p.qk_rope;
    const uint rope_pairs = p.qk_rope >> 1u;
    const ulong pos_base = ulong(p.pos_row_offset + t) * 3ul;
    device const float* qp = q_pe + ulong(t) * ulong(p.q_pe_token_stride) + ulong(h) * ulong(p.q_pe_head_stride);
    device half* dst = qa + (ulong(t) * ulong(p.num_heads) + ulong(h)) * ulong(kv_row_dim) + ulong(p.kv_lora);
    for (uint i = tid; i < rope_pairs; i += 32u) {
        const uint axis = uint(selector[i]);
        const int pos = positions[pos_base + ulong(axis)];
        float o0 = 0.0f;
        float o1 = 0.0f;
        mla_rope_pair(qp[2u * i], qp[2u * i + 1u], pos, i, p.qk_rope, p.theta, o0, o1);
        dst[2u * i] = half(o0);
        dst[2u * i + 1u] = half(o1);
    }
}

// Small-M (`1 <= T <= 8`) M-invariant decode/verify `mla_prep_q`:
// 256 threads = 32 output rows x 8 lanes/row. Each group of 64 inputs is
// staged once into `qs[8][64]` (`2 KiB`) and shared across all 32 output rows.
// Grid: `(ceil(kv_lora / 32), NH)`.
template <int FMT>
MLA_INLINE void mla_prep_q_decode_impl(
    device const float* q_nope,
    device const float* q_pe,
    device const void* weights,
    device const ushort* scales,
    device const ushort* biases,
    device half* qa,
    constant MlaPrepQParams& p,
    uint2 tgp,
    uint tid,
    threadgroup float (*qs)[64]
) {
    const uint h = tgp.y;
    const uint c = tgp.x * 32u + (tid >> 3u);
    const uint sub_lane = tid & 7u;
    const uint nt = min(p.tokens, 8u);
    const uint groups = p.qk_nope >> 6u;
    const uint kv_row_dim = p.kv_lora + p.qk_rope;
    const ulong row_idx = ulong(h) * ulong(p.kv_lora) + ulong(c);

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint g = 0u; g < groups; ++g) {
        const uint k_base = g * 64u;
        for (uint idx = tid; idx < nt * 64u; idx += 256u) {
            const uint m = idx >> 6u;
            const uint col = idx & 63u;
            qs[m][col] = q_nope[ulong(m) * ulong(p.q_nope_token_stride) + ulong(h) * ulong(p.q_nope_head_stride) + ulong(k_base + col)];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (c < p.kv_lora) {
            float4 w0 = float4(0.0f);
            float4 w1 = float4(0.0f);
            if (FMT == 8) {
                const float scale = mla_bf16_to_f32(scales[row_idx * ulong(groups) + ulong(g)]);
                const float bias = mla_bf16_to_f32(biases[row_idx * ulong(groups) + ulong(g)]);
                device const uint2* wptr = static_cast<device const uint2*>(weights)
                    + (row_idx * ulong(groups) + ulong(g)) * 8ul + ulong(sub_lane);
                mla_dequant_q8_8(wptr[0], scale, bias, w0, w1);
            } else if (FMT == 4) {
                const float scale = mla_bf16_to_f32(scales[row_idx * ulong(groups) + ulong(g)]);
                const float bias = mla_bf16_to_f32(biases[row_idx * ulong(groups) + ulong(g)]);
                device const uint* wptr = static_cast<device const uint*>(weights)
                    + (row_idx * ulong(groups) + ulong(g)) * 8ul + ulong(sub_lane);
                mla_dequant_q4_8(wptr[0], scale, bias, w0, w1);
            } else {
                device const uint4* wptr = static_cast<device const uint4*>(weights)
                    + (row_idx * ulong(groups) + ulong(g)) * 8ul + ulong(sub_lane);
                mla_dequant_bf16_8(wptr[0], w0, w1);
            }
            const uint j0 = sub_lane * 8u;
            for (uint m = 0u; m < nt; ++m) {
                const float4 x0 = *reinterpret_cast<threadgroup const float4*>(&qs[m][j0]);
                const float4 x1 = *reinterpret_cast<threadgroup const float4*>(&qs[m][j0 + 4u]);
                acc[m] += dot(w0, x0) + dot(w1, x1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (c < p.kv_lora) {
        for (uint m = 0u; m < nt; ++m) {
            float s = acc[m];
            s += simd_shuffle_xor(s, ushort(1));
            s += simd_shuffle_xor(s, ushort(2));
            s += simd_shuffle_xor(s, ushort(4));
            if (sub_lane == 0u) {
                qa[(ulong(m) * ulong(p.num_heads) + ulong(h)) * ulong(kv_row_dim) + ulong(c)] = half(s);
            }
        }
    }

    if (tgp.x == 0u && p.skip_rope == 0u) {
        const uint rope_pairs = p.qk_rope >> 1u;
        const uint total_pairs = nt * rope_pairs;
        for (uint idx = tid; idx < total_pairs; idx += 256u) {
            const uint m = idx / rope_pairs;
            const uint i = idx % rope_pairs;
            device const float* qp = q_pe + ulong(m) * ulong(p.q_pe_token_stride) + ulong(h) * ulong(p.q_pe_head_stride) + ulong(2u * i);
            float o0 = 0.0f;
            float o1 = 0.0f;
            mla_rope_pair(qp[0], qp[1], int(p.p0 + m), i, p.qk_rope, p.theta, o0, o1);
            device half* dst = qa + (ulong(m) * ulong(p.num_heads) + ulong(h)) * ulong(kv_row_dim) + ulong(p.kv_lora + 2u * i);
            dst[0] = half(o0);
            dst[1] = half(o1);
        }
    }
}

kernel void mla_prep_q_q8_decode(
    device const float* q_nope [[buffer(0)]],
    device const float* q_pe [[buffer(1)]],
    device const uint* packed [[buffer(2)]],
    device const ushort* scales [[buffer(3)]],
    device const ushort* biases [[buffer(4)]],
    device half* qa [[buffer(5)]],
    constant MlaPrepQParams& p [[buffer(6)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float qs[8][64];
    mla_prep_q_decode_impl<8>(q_nope, q_pe, packed, scales, biases, qa, p, tgp, tid, qs);
}

kernel void mla_prep_q_q4_decode(
    device const float* q_nope [[buffer(0)]],
    device const float* q_pe [[buffer(1)]],
    device const uint* packed [[buffer(2)]],
    device const ushort* scales [[buffer(3)]],
    device const ushort* biases [[buffer(4)]],
    device half* qa [[buffer(5)]],
    constant MlaPrepQParams& p [[buffer(6)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float qs[8][64];
    mla_prep_q_decode_impl<4>(q_nope, q_pe, packed, scales, biases, qa, p, tgp, tid, qs);
}

kernel void mla_prep_q_bf16_decode(
    device const float* q_nope [[buffer(0)]],
    device const float* q_pe [[buffer(1)]],
    device const ushort* weights [[buffer(2)]],
    device half* qa [[buffer(3)]],
    constant MlaPrepQParams& p [[buffer(4)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float qs[8][64];
    mla_prep_q_decode_impl<16>(q_nope, q_pe, weights, nullptr, nullptr, qa, p, tgp, tid, qs);
}

// Prefill (`T > 8`) per-head `simdgroup_half8x8` `mla_prep_q`:
// Tile: `BM = 32` tokens x `BN = 64` `kv_lora` cols x `BK = 64` (`128` threads = `4` SGs).
// Grid: `(ceil(kv_lora / 64), ceil(T / 32), NH)`.
template <int FMT>
MLA_INLINE void mla_prep_q_mma_impl(
    device const float* q_nope,
    device const float* q_pe,
    device const void* weights,
    device const ushort* scales,
    device const ushort* biases,
    device half* qa,
    constant MlaPrepQParams& p,
    uint3 tgp,
    uint tid,
    uint sg,
    uint lane,
    threadgroup half* sA,
    threadgroup half* sB
) {
    const uint n0 = tgp.x * 64u;
    const uint t0 = tgp.y * 32u;
    const uint h = tgp.z;
    const uint groups = p.qk_nope >> 6u;
    const uint kv_row_dim = p.kv_lora + p.qk_rope;

    simdgroup_float8x8 acc[4][2];
    for (uint i = 0u; i < 4u; ++i) {
        for (uint j = 0u; j < 2u; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    for (uint g = 0u; g < groups; ++g) {
        const uint k0 = g * 64u;
        // Stage A: 32 x 64 float -> half (128 threads x 4 float4)
        for (uint pass = 0u; pass < 4u; ++pass) {
            const uint idx = pass * 128u + tid;
            const uint r = idx >> 4u;
            const uint c4 = (idx & 15u) << 2u;
            const uint t = t0 + r;
            float4 v = float4(0.0f);
            if (t < p.tokens) {
                device const float* src = q_nope + ulong(t) * ulong(p.q_nope_token_stride) + ulong(h) * ulong(p.q_nope_head_stride) + ulong(k0 + c4);
                v = float4(src[0], src[1], src[2], src[3]);
            }
            *reinterpret_cast<threadgroup half4*>(sA + r * 64u + c4) = half4(v);
        }
        // Dequantize & stage B: 64 x 64 half (128 threads x 4 x 8 weights = 512 x 8 = 4096)
        for (uint pass = 0u; pass < 4u; ++pass) {
            const uint idx = pass * 128u + tid;
            const uint r = idx >> 3u;
            const uint sub = idx & 7u;
            const uint c_out = n0 + r;
            half4 h0 = half4(0.0h);
            half4 h1 = half4(0.0h);
            if (c_out < p.kv_lora) {
                const ulong row_idx = ulong(h) * ulong(p.kv_lora) + ulong(c_out);
                float4 w0 = float4(0.0f);
                float4 w1 = float4(0.0f);
                if (FMT == 8) {
                    const float scale = mla_bf16_to_f32(scales[row_idx * ulong(groups) + ulong(g)]);
                    const float bias = mla_bf16_to_f32(biases[row_idx * ulong(groups) + ulong(g)]);
                    device const uint2* wptr = static_cast<device const uint2*>(weights)
                        + (row_idx * ulong(groups) + ulong(g)) * 8ul + ulong(sub);
                    mla_dequant_q8_8(wptr[0], scale, bias, w0, w1);
                } else if (FMT == 4) {
                    const float scale = mla_bf16_to_f32(scales[row_idx * ulong(groups) + ulong(g)]);
                    const float bias = mla_bf16_to_f32(biases[row_idx * ulong(groups) + ulong(g)]);
                    device const uint* wptr = static_cast<device const uint*>(weights)
                        + (row_idx * ulong(groups) + ulong(g)) * 8ul + ulong(sub);
                    mla_dequant_q4_8(wptr[0], scale, bias, w0, w1);
                } else {
                    device const uint4* wptr = static_cast<device const uint4*>(weights)
                        + (row_idx * ulong(groups) + ulong(g)) * 8ul + ulong(sub);
                    mla_dequant_bf16_8(wptr[0], w0, w1);
                }
                h0 = half4(w0);
                h1 = half4(w1);
            }
            const uint c8 = sub * 8u;
            *reinterpret_cast<threadgroup half4*>(sB + r * 64u + c8) = h0;
            *reinterpret_cast<threadgroup half4*>(sB + r * 64u + c8 + 4u) = h1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < 8u; ++kk) {
            simdgroup_half8x8 af[4];
            simdgroup_half8x8 bf[2];
            for (uint i = 0u; i < 4u; ++i) {
                simdgroup_load(af[i], sA + (i * 8u) * 64u + kk * 8u, 64);
            }
            for (uint j = 0u; j < 2u; ++j) {
                simdgroup_load(bf[j], sB + (sg * 16u + j * 8u) * 64u + kk * 8u, 64, ulong2(0, 0), true);
            }
            for (uint i = 0u; i < 4u; ++i) {
                for (uint j = 0u; j < 2u; ++j) {
                    simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint qid = lane >> 2u;
    const uint fm = (qid & 4u) + ((lane >> 1u) & 3u);
    const uint fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    for (uint i = 0u; i < 4u; ++i) {
        const uint t = t0 + i * 8u + fm;
        if (t < p.tokens) {
            device half* row_dst = qa + (ulong(t) * ulong(p.num_heads) + ulong(h)) * ulong(kv_row_dim);
            for (uint j = 0u; j < 2u; ++j) {
                const uint col = n0 + sg * 16u + j * 8u + fn;
                if (col + 1u < p.kv_lora) {
                    *reinterpret_cast<device half2*>(row_dst + col) =
                        half2(half(acc[i][j].thread_elements()[0]), half(acc[i][j].thread_elements()[1]));
                } else if (col < p.kv_lora) {
                    row_dst[col] = half(acc[i][j].thread_elements()[0]);
                }
            }
        }
    }

    if (tgp.x == 0u && p.skip_rope == 0u) {
        const uint rope_pairs = p.qk_rope >> 1u;
        const uint total_pairs = 32u * rope_pairs;
        for (uint idx = tid; idx < total_pairs; idx += 128u) {
            const uint tt = idx / rope_pairs;
            const uint i = idx % rope_pairs;
            const uint t = t0 + tt;
            if (t >= p.tokens) {
                continue;
            }
            device const float* qp = q_pe + ulong(t) * ulong(p.q_pe_token_stride) + ulong(h) * ulong(p.q_pe_head_stride) + ulong(2u * i);
            float o0 = 0.0f;
            float o1 = 0.0f;
            mla_rope_pair(qp[0], qp[1], int(p.p0 + t), i, p.qk_rope, p.theta, o0, o1);
            device half* dst = qa + (ulong(t) * ulong(p.num_heads) + ulong(h)) * ulong(kv_row_dim) + ulong(p.kv_lora + 2u * i);
            dst[0] = half(o0);
            dst[1] = half(o1);
        }
    }
}

kernel void mla_prep_q_q8_mma(
    device const float* q_nope [[buffer(0)]],
    device const float* q_pe [[buffer(1)]],
    device const uint* packed [[buffer(2)]],
    device const ushort* scales [[buffer(3)]],
    device const ushort* biases [[buffer(4)]],
    device half* qa [[buffer(5)]],
    constant MlaPrepQParams& p [[buffer(6)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup half sA[32 * 64];
    threadgroup half sB[64 * 64];
    mla_prep_q_mma_impl<8>(q_nope, q_pe, packed, scales, biases, qa, p, tgp, tid, sg, lane, sA, sB);
}

kernel void mla_prep_q_q4_mma(
    device const float* q_nope [[buffer(0)]],
    device const float* q_pe [[buffer(1)]],
    device const uint* packed [[buffer(2)]],
    device const ushort* scales [[buffer(3)]],
    device const ushort* biases [[buffer(4)]],
    device half* qa [[buffer(5)]],
    constant MlaPrepQParams& p [[buffer(6)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup half sA[32 * 64];
    threadgroup half sB[64 * 64];
    mla_prep_q_mma_impl<4>(q_nope, q_pe, packed, scales, biases, qa, p, tgp, tid, sg, lane, sA, sB);
}

kernel void mla_prep_q_bf16_mma(
    device const float* q_nope [[buffer(0)]],
    device const float* q_pe [[buffer(1)]],
    device const ushort* weights [[buffer(2)]],
    device half* qa [[buffer(3)]],
    constant MlaPrepQParams& p [[buffer(4)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup half sA[32 * 64];
    threadgroup half sB[64 * 64];
    mla_prep_q_mma_impl<16>(q_nope, q_pe, weights, nullptr, nullptr, qa, p, tgp, tid, sg, lane, sA, sB);
}

// ============================================================================
// 4. Low-Register-Pressure `BM = 16 x BN = 64` `simdgroup_half8x8` Flash-MLA
//    + Split-K Decode/Verify + Deferred-Sink FP32 Online Softmax
// ============================================================================

MLA_INLINE void mla_visible_bounds(
    constant MlaAttendParams& a,
    int pos,
    device const int* nkeys,
    uint t,
    thread int& nk,
    thread int& lo
) {
    lo = 0;
    if (a.mode == 0u) {
        nk = pos + 1;
    } else if (a.mode == 1u) {
        lo = max(0, pos - int(a.window_size) + 1);
        nk = pos - lo + 1;
    } else {
        nk = nkeys[t];
    }
}

template <bool TREE>
MLA_INLINE int mla_resolve_slot(
    constant MlaAttendParams& a,
    constant MlaTreeParams& tr,
    device const int* klist,
    uint t,
    int lo,
    int j
) {
    int lp = 0;
    if (a.mode == 0u) {
        lp = j;
    } else if (a.mode == 1u) {
        lp = lo + j;
    } else {
        lp = klist[j];
    }
    int phys = lp;
    if (TREE && lp >= int(a.p0)) {
        const uint d = uint(lp - int(a.p0)) & 7u;
        phys = int(a.p0) + int(tr.ancestors[(t & 7u) * 8u + d]);
    }
    return a.ring_capacity > 0u ? (phys % int(a.ring_capacity)) : phys;
}

template <bool TREE, bool SPLITK>
MLA_INLINE void mla_flash_bm16_impl(
    device const half* qa,
    device const half* kv_cache,
    device const float* sinks,
    device half* ctx_out,
    device float* ws_out,
    constant MlaAttendParams& a,
    device const int* keys,
    device const int* nkeys,
    constant MlaTreeParams& tr,
    uint3 tgp,
    uint tid,
    uint sg,
    uint lane,
    threadgroup half* sKV,
    threadgroup half* sQP,
    threadgroup float (*sm_sg)[8],
    threadgroup float (*sl_sg)[8],
    threadgroup float* sm,
    threadgroup float* sl,
    threadgroup float* sc,
    threadgroup int* sslot
) {
    const uint h0 = tgp.x * 16u;
    const uint sp = SPLITK ? tgp.y : 0u;
    const uint t = SPLITK ? tgp.z : tgp.y;
    const int pos = int(a.p0) + (TREE ? int(tr.depth[t & 7u]) : int(t));

    int nk = 0;
    int lo = 0;
    mla_visible_bounds(a, pos, nkeys, t, nk, lo);

    int j_start = 0;
    int j_end = nk;
    if (SPLITK) {
        const int ntiles = (nk + 63) >> 6;
        const int S = int(a.num_splits);
        const int tps = (ntiles + S - 1) / S;
        j_start = (int(sp) * tps) << 6;
        j_end = min(nk, (int(sp + 1u) * tps) << 6);
        if (j_start >= j_end) {
            for (uint r = 0u; r < 16u; ++r) {
                device float* o = ws_out + (((ulong(t) * ulong(a.num_heads) + ulong(h0 + r)) * ulong(a.num_splits)) + ulong(sp)) * ulong(MLA_SPLIT_STRIDE);
                if (tid == 0u) {
                    o[0] = -INFINITY;
                    o[1] = 0.0f;
                }
                for (uint c = tid; c < MLA_FAST_KV_LORA; c += 256u) {
                    o[2u + c] = 0.0f;
                }
            }
            return;
        }
    }

    if (tid < 16u) {
        sm[tid] = -INFINITY;
        sl[tid] = 0.0f;
    }

    simdgroup_float8x8 acc[2][8];
    for (uint i = 0u; i < 2u; ++i) {
        for (uint j = 0u; j < 8u; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    const uint rb = sg >> 2u; // 0: heads 0..7, 1: heads 8..15
    const uint cb = sg & 3u;  // 0..3: keys 16*cb .. 16*cb+15
    const uint qid = lane >> 2u;
    const uint fm = (qid & 4u) + ((lane >> 1u) & 3u);
    const uint fn = (qid & 2u) * 2u + (lane & 1u) * 2u;

    device const half* qbase = qa + (ulong(t) * ulong(a.num_heads) + ulong(h0)) * ulong(MLA_FAST_KV_ROW);
    device const int* klist = (a.mode == 2u) ? (keys + ulong(t) * ulong(a.max_keys)) : nullptr;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int j0 = j_start; j0 < j_end; j0 += 64) {
        bool contig = false;
        int slot0 = 0;
        if (j0 + 64 <= j_end) {
            if (a.mode == 0u && (!TREE || j0 + 64 <= int(a.p0))) {
                slot0 = a.ring_capacity > 0u ? (j0 % int(a.ring_capacity)) : j0;
                contig = (a.ring_capacity == 0u) || (slot0 + 64 <= int(a.ring_capacity));
            } else if (a.mode == 1u && (!TREE || lo + j0 + 64 <= int(a.p0))) {
                slot0 = (lo + j0) % int(a.ring_capacity);
                contig = (slot0 + 64 <= int(a.ring_capacity));
            }
        }

        simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        if (contig) {
            device const half* q0 = qbase + ulong(rb * 8u) * ulong(MLA_FAST_KV_ROW);
            device const half* k0 = kv_cache + ulong(slot0 + int(cb) * 16) * ulong(MLA_FAST_KV_ROW);
            for (uint kk = 0u; kk < 72u; ++kk) {
                simdgroup_half8x8 qf, kf0, kf1;
                simdgroup_load(qf, q0 + kk * 8u, MLA_FAST_KV_ROW);
                simdgroup_load(kf0, k0 + kk * 8u, MLA_FAST_KV_ROW, ulong2(0, 0), true);
                simdgroup_load(kf1, k0 + 8ul * ulong(MLA_FAST_KV_ROW) + kk * 8u, MLA_FAST_KV_ROW, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s0, qf, kf0, s0);
                simdgroup_multiply_accumulate(s1, qf, kf1, s1);
            }
        } else {
            if (tid < 64u) {
                const int j = j0 + int(tid);
                sslot[tid] = (j < j_end) ? mla_resolve_slot<TREE>(a, tr, klist, t, lo, j) : -1;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint qr = tid >> 3u;
            const uint qc = (tid & 7u) << 3u;
            for (uint ks = 0u; ks < 9u; ++ks) {
                const uint kcol = ks * 64u + qc;
                if (tid < 128u) {
                    *reinterpret_cast<threadgroup uint4*>(sQP + qr * 64u + qc) =
                        *reinterpret_cast<device const uint4*>(qbase + ulong(qr) * ulong(MLA_FAST_KV_ROW) + ulong(kcol));
                }
                for (uint p_idx = 0u; p_idx < 2u; ++p_idx) {
                    const uint kr = p_idx * 32u + qr;
                    const int sl_i = sslot[kr];
                    *reinterpret_cast<threadgroup uint4*>(sKV + kr * 64u + qc) =
                        sl_i >= 0 ? *reinterpret_cast<device const uint4*>(kv_cache + ulong(sl_i) * ulong(MLA_FAST_KV_ROW) + ulong(kcol))
                                  : uint4(0u);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint kk = 0u; kk < 8u; ++kk) {
                    simdgroup_half8x8 qf, kf0, kf1;
                    simdgroup_load(qf, sQP + (rb * 8u) * 64u + kk * 8u, 64);
                    simdgroup_load(kf0, sKV + (cb * 16u) * 64u + kk * 8u, 64, ulong2(0, 0), true);
                    simdgroup_load(kf1, sKV + (cb * 16u + 8u) * 64u + kk * 8u, 64, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(s0, qf, kf0, s0);
                    simdgroup_multiply_accumulate(s1, qf, kf1, s1);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        const int kb0 = j0 + int(cb) * 16 + int(fn);
        const float x00 = (kb0 < j_end) ? s0.thread_elements()[0] * a.scale : -INFINITY;
        const float x01 = (kb0 + 1 < j_end) ? s0.thread_elements()[1] * a.scale : -INFINITY;
        const float x10 = (kb0 + 8 < j_end) ? s1.thread_elements()[0] * a.scale : -INFINITY;
        const float x11 = (kb0 + 9 < j_end) ? s1.thread_elements()[1] * a.scale : -INFINITY;
        float mx = max(max(x00, x01), max(x10, x11));
        mx = max(mx, simd_shuffle_xor(mx, ushort(1)));
        mx = max(mx, simd_shuffle_xor(mx, ushort(8)));
        if (fn == 0u) {
            sm_sg[sg][fm] = mx;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 16u) {
            const uint b = (tid >> 3u) * 4u;
            const uint rl = tid & 7u;
            const float bmax = max(max(sm_sg[b][rl], sm_sg[b + 1u][rl]), max(sm_sg[b + 2u][rl], sm_sg[b + 3u][rl]));
            const float m_old = sm[tid];
            const float mn = max(m_old, bmax);
            sc[tid] = (m_old == -INFINITY) ? 0.0f : exp(m_old - mn);
            sm[tid] = mn;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint row = rb * 8u + fm;
        const float mn = sm[row];
        const float p00 = (kb0 < j_end) ? exp(x00 - mn) : 0.0f;
        const float p01 = (kb0 + 1 < j_end) ? exp(x01 - mn) : 0.0f;
        const float p10 = (kb0 + 8 < j_end) ? exp(x10 - mn) : 0.0f;
        const float p11 = (kb0 + 9 < j_end) ? exp(x11 - mn) : 0.0f;
        const uint kcol = cb * 16u + fn;
        *reinterpret_cast<threadgroup half2*>(sQP + row * 64u + kcol) = half2(half(p00), half(p01));
        *reinterpret_cast<threadgroup half2*>(sQP + row * 64u + kcol + 8u) = half2(half(p10), half(p11));
        float ps = p00 + p01 + p10 + p11;
        ps += simd_shuffle_xor(ps, ushort(1));
        ps += simd_shuffle_xor(ps, ushort(8));
        if (fn == 0u) {
            sl_sg[sg][fm] = ps;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 16u) {
            const uint b = (tid >> 3u) * 4u;
            const uint rl = tid & 7u;
            sl[tid] = sl[tid] * sc[tid] + (sl_sg[b][rl] + sl_sg[b + 1u][rl] + sl_sg[b + 2u][rl] + sl_sg[b + 3u][rl]);
        }

        if (j0 > j_start) {
            for (uint i = 0u; i < 2u; ++i) {
                const float c = sc[i * 8u + fm];
                if (simd_any(c != 1.0f)) {
                    for (uint j = 0u; j < 8u; ++j) {
                        acc[i][j].thread_elements()[0] *= c;
                        acc[i][j].thread_elements()[1] *= c;
                    }
                }
            }
        }

        if (contig) {
            for (uint vk = 0u; vk < 64u; vk += 8u) {
                simdgroup_half8x8 pf0, pf1;
                simdgroup_load(pf0, sQP + vk, 64);
                simdgroup_load(pf1, sQP + 8u * 64u + vk, 64);
                device const half* vbase = kv_cache + ulong(slot0 + int(vk)) * ulong(MLA_FAST_KV_ROW) + ulong(sg * 64u);
                for (uint j = 0u; j < 8u; ++j) {
                    simdgroup_half8x8 vf;
                    simdgroup_load(vf, vbase + j * 8u, MLA_FAST_KV_ROW);
                    simdgroup_multiply_accumulate(acc[0][j], pf0, vf, acc[0][j]);
                    simdgroup_multiply_accumulate(acc[1][j], pf1, vf, acc[1][j]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            for (uint vk = 0u; vk < 64u; vk += 8u) {
                if (j0 + int(vk) >= j_end) {
                    break;
                }
                for (uint p_idx = 0u; p_idx < 2u; ++p_idx) {
                    const uint idx = p_idx * 256u + tid;
                    const uint vr = idx >> 6u;
                    const uint vc = (idx & 63u) << 3u;
                    const int sl_i = sslot[vk + vr];
                    *reinterpret_cast<threadgroup uint4*>(sKV + vr * 512u + vc) =
                        sl_i >= 0 ? *reinterpret_cast<device const uint4*>(kv_cache + ulong(sl_i) * ulong(MLA_FAST_KV_ROW) + ulong(vc))
                                  : uint4(0u);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                simdgroup_half8x8 pf0, pf1;
                simdgroup_load(pf0, sQP + vk, 64);
                simdgroup_load(pf1, sQP + 8u * 64u + vk, 64);
                for (uint j = 0u; j < 8u; ++j) {
                    simdgroup_half8x8 vf;
                    simdgroup_load(vf, sKV + sg * 64u + j * 8u, 512);
                    simdgroup_multiply_accumulate(acc[0][j], pf0, vf, acc[0][j]);
                    simdgroup_multiply_accumulate(acc[1][j], pf1, vf, acc[1][j]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    if (SPLITK) {
        if (tid < 16u) {
            device float* o = ws_out + (((ulong(t) * ulong(a.num_heads) + ulong(h0 + tid)) * ulong(a.num_splits)) + ulong(sp)) * ulong(MLA_SPLIT_STRIDE);
            o[0] = sm[tid];
            o[1] = sl[tid];
        }
        for (uint i = 0u; i < 2u; ++i) {
            const uint row = i * 8u + fm;
            device float* o = ws_out + (((ulong(t) * ulong(a.num_heads) + ulong(h0 + row)) * ulong(a.num_splits)) + ulong(sp)) * ulong(MLA_SPLIT_STRIDE) + 2ul + ulong(sg * 64u + fn);
            for (uint j = 0u; j < 8u; ++j) {
                o[j * 8u] = acc[i][j].thread_elements()[0];
                o[j * 8u + 1u] = acc[i][j].thread_elements()[1];
            }
        }
    } else {
        if (tid < 16u) {
            const float sk = sinks[h0 + tid];
            const float m_k = sm[tid];
            if (m_k == -INFINITY) {
                sc[tid] = 0.0f;
            } else {
                const float m_fin = max(m_k, sk);
                const float so = exp(m_k - m_fin);
                sc[tid] = so / (sl[tid] * so + exp(sk - m_fin));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = 0u; i < 2u; ++i) {
            const uint row = i * 8u + fm;
            const float inv = sc[row];
            device half* o = ctx_out + (ulong(t) * ulong(a.num_heads) + ulong(h0 + row)) * ulong(MLA_FAST_KV_LORA) + ulong(sg * 64u + fn);
            for (uint j = 0u; j < 8u; ++j) {
                *reinterpret_cast<device half2*>(o + j * 8u) =
                    half2(half(acc[i][j].thread_elements()[0] * inv), half(acc[i][j].thread_elements()[1] * inv));
            }
        }
    }
}

kernel void mla_attend_flash_bm16_f16(
    device const half* qa [[buffer(0)]],
    device const half* kv_cache [[buffer(1)]],
    device const float* sinks [[buffer(2)]],
    device half* ctx_out [[buffer(3)]],
    constant MlaAttendParams& a [[buffer(4)]],
    device const int* keys [[buffer(5)]],
    device const int* nkeys [[buffer(6)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup half sKV[64 * 64];
    threadgroup half sQP[16 * 64];
    threadgroup float sm_sg[8][8];
    threadgroup float sl_sg[8][8];
    threadgroup float sm[16];
    threadgroup float sl[16];
    threadgroup float sc[16];
    threadgroup int sslot[64];
    constant MlaTreeParams* dummy_tr = reinterpret_cast<constant MlaTreeParams*>(&a);
    mla_flash_bm16_impl<false, false>(
        qa, kv_cache, sinks, ctx_out, nullptr, a, keys, nkeys, *dummy_tr,
        uint3(tgp.x, tgp.y, 0u), tid, sg, lane,
        sKV, sQP, sm_sg, sl_sg, sm, sl, sc, sslot
    );
}

kernel void mla_attend_flash_bm16_tree_f16(
    device const half* qa [[buffer(0)]],
    device const half* kv_cache [[buffer(1)]],
    device const float* sinks [[buffer(2)]],
    device half* ctx_out [[buffer(3)]],
    constant MlaAttendParams& a [[buffer(4)]],
    device const int* keys [[buffer(5)]],
    device const int* nkeys [[buffer(6)]],
    constant MlaTreeParams& tr [[buffer(7)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup half sKV[64 * 64];
    threadgroup half sQP[16 * 64];
    threadgroup float sm_sg[8][8];
    threadgroup float sl_sg[8][8];
    threadgroup float sm[16];
    threadgroup float sl[16];
    threadgroup float sc[16];
    threadgroup int sslot[64];
    mla_flash_bm16_impl<true, false>(
        qa, kv_cache, sinks, ctx_out, nullptr, a, keys, nkeys, tr,
        uint3(tgp.x, tgp.y, 0u), tid, sg, lane,
        sKV, sQP, sm_sg, sl_sg, sm, sl, sc, sslot
    );
}

kernel void mla_attend_flash_bm16_splitk_part_f16(
    device const half* qa [[buffer(0)]],
    device const half* kv_cache [[buffer(1)]],
    device float* ws_out [[buffer(2)]],
    constant MlaAttendParams& a [[buffer(3)]],
    device const int* keys [[buffer(4)]],
    device const int* nkeys [[buffer(5)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup half sKV[64 * 64];
    threadgroup half sQP[16 * 64];
    threadgroup float sm_sg[8][8];
    threadgroup float sl_sg[8][8];
    threadgroup float sm[16];
    threadgroup float sl[16];
    threadgroup float sc[16];
    threadgroup int sslot[64];
    constant MlaTreeParams* dummy_tr = reinterpret_cast<constant MlaTreeParams*>(&a);
    mla_flash_bm16_impl<false, true>(
        qa, kv_cache, nullptr, nullptr, ws_out, a, keys, nkeys, *dummy_tr,
        tgp, tid, sg, lane,
        sKV, sQP, sm_sg, sl_sg, sm, sl, sc, sslot
    );
}

kernel void mla_attend_flash_bm16_splitk_part_tree_f16(
    device const half* qa [[buffer(0)]],
    device const half* kv_cache [[buffer(1)]],
    device float* ws_out [[buffer(2)]],
    constant MlaAttendParams& a [[buffer(3)]],
    device const int* keys [[buffer(4)]],
    device const int* nkeys [[buffer(5)]],
    constant MlaTreeParams& tr [[buffer(6)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup half sKV[64 * 64];
    threadgroup half sQP[16 * 64];
    threadgroup float sm_sg[8][8];
    threadgroup float sl_sg[8][8];
    threadgroup float sm[16];
    threadgroup float sl[16];
    threadgroup float sc[16];
    threadgroup int sslot[64];
    mla_flash_bm16_impl<true, true>(
        qa, kv_cache, nullptr, nullptr, ws_out, a, keys, nkeys, tr,
        tgp, tid, sg, lane,
        sKV, sQP, sm_sg, sl_sg, sm, sl, sc, sslot
    );
}

// Merges `num_splits` deferred-key partials `{m_s, l_s, acc_s[512]}` with
// learnable `sinks[h]` (`FP32`, zero V contribution) into `ctx_out [T, NH, 512]`.
// Grid: `(NH, T)`, `256` threads.
kernel void mla_attend_splitk_reduce_f16(
    device const float* ws [[buffer(0)]],
    device const float* sinks [[buffer(1)]],
    device half* ctx_out [[buffer(2)]],
    constant MlaAttendParams& a [[buffer(3)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint h = tgp.x;
    const uint t = tgp.y;
    if (h >= a.num_heads || t >= a.tokens) {
        return;
    }
    device const float* base = ws + (ulong(t) * ulong(a.num_heads) + ulong(h)) * ulong(a.num_splits) * ulong(MLA_SPLIT_STRIDE);
    float m_keys = -INFINITY;
    for (uint s = 0u; s < a.num_splits; ++s) {
        m_keys = max(m_keys, base[ulong(s) * ulong(MLA_SPLIT_STRIDE)]);
    }
    device half* dst = ctx_out + (ulong(t) * ulong(a.num_heads) + ulong(h)) * ulong(MLA_FAST_KV_LORA);
    if (m_keys == -INFINITY) {
        *reinterpret_cast<device half2*>(dst + 2u * tid) = half2(0.0h, 0.0h);
        return;
    }
    const float sk = sinks[h];
    const float m_fin = max(m_keys, sk);
    float L = exp(sk - m_fin);
    float o0 = 0.0f;
    float o1 = 0.0f;
    for (uint s = 0u; s < a.num_splits; ++s) {
        device const float* sp_ptr = base + ulong(s) * ulong(MLA_SPLIT_STRIDE);
        const float ms = sp_ptr[0];
        if (ms > -INFINITY) {
            const float f = exp(ms - m_fin);
            L += sp_ptr[1] * f;
            o0 += sp_ptr[2u + 2u * tid] * f;
            o1 += sp_ptr[2u + 2u * tid + 1u] * f;
        }
    }
    const float inv_L = 1.0f / L;
    *reinterpret_cast<device half2*>(dst + 2u * tid) = half2(half(o0 * inv_L), half(o1 * inv_L));
}

// Shape-generic fallback (`NH` not multiple of 16 or `kv_lora != 512 || qk_rope != 64`):
// 8 simdgroups (`256` threads) per `(h, t)` with deferred-sink FP32 online softmax.
kernel void mla_attend_generic_f16(
    device const half* qa [[buffer(0)]],
    device const half* kv_cache [[buffer(1)]],
    device const float* sinks [[buffer(2)]],
    device half* ctx_out [[buffer(3)]],
    constant MlaAttendParams& a [[buffer(4)]],
    device const int* keys [[buffer(5)]],
    device const int* nkeys [[buffer(6)]],
    constant MlaTreeParams& tr [[buffer(7)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint h = tgp.x;
    const uint t = tgp.y;
    if (h >= a.num_heads || t >= a.tokens) {
        return;
    }
    threadgroup float sm[8];
    threadgroup float sl[8];
    threadgroup float sacc[8][512];

    const uint kv_row = a.kv_lora + a.qk_rope;
    const bool tree = tr.num_nodes > 0u;
    const int pos = int(a.p0) + (tree ? int(tr.depth[t & 7u]) : int(t));
    int nk = 0;
    int lo = 0;
    mla_visible_bounds(a, pos, nkeys, t, nk, lo);

    device const half* qrow = qa + (ulong(t) * ulong(a.num_heads) + ulong(h)) * ulong(kv_row);
    device const int* klist = (a.mode == 2u) ? (keys + ulong(t) * ulong(a.max_keys)) : nullptr;

    float m = -INFINITY;
    float l = 0.0f;
    float racc[32];
    const uint nblk = (a.kv_lora + 31u) >> 5u;
    for (uint b = 0u; b < nblk; ++b) {
        racc[b] = 0.0f;
    }

    for (int j = int(sg); j < nk; j += 8) {
        const int slot = tree
            ? mla_resolve_slot<true>(a, tr, klist, t, lo, j)
            : mla_resolve_slot<false>(a, tr, klist, t, lo, j);
        device const half* krow = kv_cache + ulong(slot) * ulong(kv_row);
        float d = 0.0f;
        for (uint c = lane; c < kv_row; c += 32u) {
            d = fma(float(qrow[c]), float(krow[c]), d);
        }
        d = simd_sum(d) * a.scale;
        const float nm = max(m, d);
        const float corr = (m == -INFINITY) ? 0.0f : exp(m - nm);
        const float p = exp(d - nm);
        l = l * corr + p;
        for (uint b = 0u; b < nblk; ++b) {
            const uint c = (b << 5u) + lane;
            if (c < a.kv_lora) {
                racc[b] = racc[b] * corr + p * float(krow[c]);
            }
        }
        m = nm;
    }
    if (lane == 0u) {
        sm[sg] = m;
        sl[sg] = l;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m_keys = -INFINITY;
    for (uint s = 0u; s < 8u; ++s) {
        m_keys = max(m_keys, sm[s]);
    }
    device half* dst = ctx_out + (ulong(t) * ulong(a.num_heads) + ulong(h)) * ulong(a.kv_lora);
    if (m_keys == -INFINITY) {
        for (uint c = tid; c < a.kv_lora; c += 256u) {
            dst[c] = half(0.0h);
        }
        return;
    }
    const float sk = sinks[h];
    const float m_fin = max(m_keys, sk);
    float L = exp(sk - m_fin);
    float wf[8];
    for (uint s = 0u; s < 8u; ++s) {
        wf[s] = (sm[s] > -INFINITY) ? exp(sm[s] - m_fin) : 0.0f;
        L += sl[s] * wf[s];
    }
    const float inv_L = 1.0f / L;

    const uint c_lim0 = min(a.kv_lora, 512u);
    for (uint b = 0u; b < 16u; ++b) {
        const uint c = (b << 5u) + lane;
        if (c < c_lim0) {
            sacc[sg][c] = racc[b];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint c = tid; c < c_lim0; c += 256u) {
        float acc_c = 0.0f;
        for (uint s = 0u; s < 8u; ++s) {
            acc_c = fma(sacc[s][c], wf[s], acc_c);
        }
        dst[c] = half(acc_c * inv_L);
    }

    if (a.kv_lora > 512u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint hi_cols = a.kv_lora - 512u;
        for (uint b = 0u; b < 16u; ++b) {
            const uint c = (b << 5u) + lane;
            if (c < hi_cols) {
                sacc[sg][c] = racc[16u + b];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint c = tid; c < hi_cols; c += 256u) {
            float acc_c = 0.0f;
            for (uint s = 0u; s < 8u; ++s) {
                acc_c = fma(sacc[s][c], wf[s], acc_c);
            }
            dst[512u + c] = half(acc_c * inv_L);
        }
    }
}

// ============================================================================
// 5. Decompressed V-Up + Fused Sigmoid Gate (`mla_vup_gate`) -> FP32
// ============================================================================

// Small-M (`1 <= T <= 8`) M-invariant decode/verify `mla_vup_gate`:
// 256 threads = 8 simdgroups = 8 output rows per TG (`1` simdgroup/row).
// `ctx` staged in 512-element blocks `sc[8][512]` (`8 KiB`).
// Grid: `(ceil(v_head_dim / 8), NH)`.
template <int FMT>
MLA_INLINE void mla_vup_gate_decode_impl(
    device const half* ctx,
    device const void* weights,
    device const ushort* scales,
    device const ushort* biases,
    device const float* gate,
    device float* out,
    constant MlaVupGateParams& p,
    uint2 tgp,
    uint tid,
    uint sg,
    uint lane,
    threadgroup half (*sc)[512]
) {
    const uint h = tgp.y;
    const uint j = tgp.x * 8u + sg;
    const uint nt = min(p.tokens, 8u);
    const uint groups = p.kv_lora >> 6u;
    const ulong row_idx = ulong(h) * ulong(p.v_head_dim) + ulong(j);

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint k_blk = 0u; k_blk < p.kv_lora; k_blk += 512u) {
        const uint blk_cols = min(512u, p.kv_lora - k_blk);
        for (uint idx = tid; idx < nt * blk_cols; idx += 256u) {
            const uint m = idx / blk_cols;
            const uint c = idx % blk_cols;
            sc[m][c] = ctx[(ulong(m) * ulong(p.num_heads) + ulong(h)) * ulong(p.kv_lora) + ulong(k_blk + c)];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint g_local = lane >> 2u;       // 0..7
        const uint sub16 = (lane & 3u) * 16u;  // 0, 16, 32, 48
        const uint g = (k_blk >> 6u) + g_local;
        const uint col_local = g_local * 64u + sub16;

        if (j < p.v_head_dim && col_local < blk_cols && g < groups) {
            float4 w0, w1, w2, w3;
            if (FMT == 8) {
                const float scale = mla_bf16_to_f32(scales[row_idx * ulong(groups) + ulong(g)]);
                const float bias = mla_bf16_to_f32(biases[row_idx * ulong(groups) + ulong(g)]);
                device const uint4* wptr = static_cast<device const uint4*>(weights)
                    + (row_idx * ulong(groups) + ulong(g)) * 4ul + ulong(lane & 3u);
                const uint4 qw = wptr[0];
                mla_dequant_q8_8(qw.xy, scale, bias, w0, w1);
                mla_dequant_q8_8(qw.zw, scale, bias, w2, w3);
            } else if (FMT == 4) {
                const float scale = mla_bf16_to_f32(scales[row_idx * ulong(groups) + ulong(g)]);
                const float bias = mla_bf16_to_f32(biases[row_idx * ulong(groups) + ulong(g)]);
                device const uint2* wptr = static_cast<device const uint2*>(weights)
                    + (row_idx * ulong(groups) + ulong(g)) * 4ul + ulong(lane & 3u);
                const uint2 qw = wptr[0];
                mla_dequant_q4_8(qw.x, scale, bias, w0, w1);
                mla_dequant_q4_8(qw.y, scale, bias, w2, w3);
            } else {
                device const uint4* wptr = static_cast<device const uint4*>(weights)
                    + ((row_idx * ulong(groups) + ulong(g)) * 4ul + ulong(lane & 3u)) * 2ul;
                mla_dequant_bf16_8(wptr[0], w0, w1);
                mla_dequant_bf16_8(wptr[1], w2, w3);
            }
            for (uint m = 0u; m < nt; ++m) {
                threadgroup const half4* xp = reinterpret_cast<threadgroup const half4*>(&sc[m][col_local]);
                acc[m] += dot(w0, float4(xp[0])) + dot(w1, float4(xp[1]))
                        + dot(w2, float4(xp[2])) + dot(w3, float4(xp[3]));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (j < p.v_head_dim) {
        const uint head_col = h * p.v_head_dim + j;
        for (uint m = 0u; m < nt; ++m) {
            const float sum = simd_sum(acc[m]);
            if (lane == 0u) {
                const float g_val = gate[ulong(m) * ulong(p.gate_token_stride) + ulong(head_col)];
                out[ulong(m) * ulong(p.out_token_stride) + ulong(head_col)] = sum * mla_sigmoid(g_val);
            }
        }
    }
}

kernel void mla_vup_gate_q8_decode(
    device const half* ctx [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const ushort* scales [[buffer(2)]],
    device const ushort* biases [[buffer(3)]],
    device const float* gate [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant MlaVupGateParams& p [[buffer(6)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup half sc[8][512];
    mla_vup_gate_decode_impl<8>(ctx, packed, scales, biases, gate, out, p, tgp, tid, sg, lane, sc);
}

kernel void mla_vup_gate_q4_decode(
    device const half* ctx [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const ushort* scales [[buffer(2)]],
    device const ushort* biases [[buffer(3)]],
    device const float* gate [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant MlaVupGateParams& p [[buffer(6)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup half sc[8][512];
    mla_vup_gate_decode_impl<4>(ctx, packed, scales, biases, gate, out, p, tgp, tid, sg, lane, sc);
}

kernel void mla_vup_gate_bf16_decode(
    device const half* ctx [[buffer(0)]],
    device const ushort* weights [[buffer(1)]],
    device const float* gate [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant MlaVupGateParams& p [[buffer(4)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup half sc[8][512];
    mla_vup_gate_decode_impl<16>(ctx, weights, nullptr, nullptr, gate, out, p, tgp, tid, sg, lane, sc);
}

// Prefill (`T > 8`) per-head `simdgroup_half8x8` `mla_vup_gate`:
// Tile: `BM = 32` tokens x `BN = 64` `v_head_dim` cols x `BK = 64` (`128` threads = `4` SGs).
// Grid: `(ceil(v_head_dim / 64), ceil(T / 32), NH)`.
template <int FMT>
MLA_INLINE void mla_vup_gate_mma_impl(
    device const half* ctx,
    device const void* weights,
    device const ushort* scales,
    device const ushort* biases,
    device const float* gate,
    device float* out,
    constant MlaVupGateParams& p,
    uint3 tgp,
    uint tid,
    uint sg,
    uint lane,
    threadgroup half* sA,
    threadgroup half* sB
) {
    const uint n0 = tgp.x * 64u;
    const uint t0 = tgp.y * 32u;
    const uint h = tgp.z;
    const uint groups = p.kv_lora >> 6u;

    simdgroup_float8x8 acc[4][2];
    for (uint i = 0u; i < 4u; ++i) {
        for (uint j = 0u; j < 2u; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    for (uint g = 0u; g < groups; ++g) {
        const uint k0 = g * 64u;
        for (uint pass = 0u; pass < 2u; ++pass) {
            const uint idx = pass * 128u + tid;
            const uint r = idx >> 3u;
            const uint c8 = (idx & 7u) << 3u;
            const uint t = t0 + r;
            const uint4 av = (t < p.tokens)
                ? *reinterpret_cast<device const uint4*>(ctx + (ulong(t) * ulong(p.num_heads) + ulong(h)) * ulong(p.kv_lora) + ulong(k0 + c8))
                : uint4(0u);
            *reinterpret_cast<threadgroup uint4*>(sA + r * 64u + c8) = av;
        }
        for (uint pass = 0u; pass < 4u; ++pass) {
            const uint idx = pass * 128u + tid;
            const uint r = idx >> 3u;
            const uint sub = idx & 7u;
            const uint j_out = n0 + r;
            half4 h0 = half4(0.0h);
            half4 h1 = half4(0.0h);
            if (j_out < p.v_head_dim) {
                const ulong row_idx = ulong(h) * ulong(p.v_head_dim) + ulong(j_out);
                float4 w0 = float4(0.0f);
                float4 w1 = float4(0.0f);
                if (FMT == 8) {
                    const float scale = mla_bf16_to_f32(scales[row_idx * ulong(groups) + ulong(g)]);
                    const float bias = mla_bf16_to_f32(biases[row_idx * ulong(groups) + ulong(g)]);
                    device const uint2* wptr = static_cast<device const uint2*>(weights)
                        + (row_idx * ulong(groups) + ulong(g)) * 8ul + ulong(sub);
                    mla_dequant_q8_8(wptr[0], scale, bias, w0, w1);
                } else if (FMT == 4) {
                    const float scale = mla_bf16_to_f32(scales[row_idx * ulong(groups) + ulong(g)]);
                    const float bias = mla_bf16_to_f32(biases[row_idx * ulong(groups) + ulong(g)]);
                    device const uint* wptr = static_cast<device const uint*>(weights)
                        + (row_idx * ulong(groups) + ulong(g)) * 8ul + ulong(sub);
                    mla_dequant_q4_8(wptr[0], scale, bias, w0, w1);
                } else {
                    device const uint4* wptr = static_cast<device const uint4*>(weights)
                        + (row_idx * ulong(groups) + ulong(g)) * 8ul + ulong(sub);
                    mla_dequant_bf16_8(wptr[0], w0, w1);
                }
                h0 = half4(w0);
                h1 = half4(w1);
            }
            const uint c8 = sub * 8u;
            *reinterpret_cast<threadgroup half4*>(sB + r * 64u + c8) = h0;
            *reinterpret_cast<threadgroup half4*>(sB + r * 64u + c8 + 4u) = h1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < 8u; ++kk) {
            simdgroup_half8x8 af[4];
            simdgroup_half8x8 bf[2];
            for (uint i = 0u; i < 4u; ++i) {
                simdgroup_load(af[i], sA + (i * 8u) * 64u + kk * 8u, 64);
            }
            for (uint j = 0u; j < 2u; ++j) {
                simdgroup_load(bf[j], sB + (sg * 16u + j * 8u) * 64u + kk * 8u, 64, ulong2(0, 0), true);
            }
            for (uint i = 0u; i < 4u; ++i) {
                for (uint j = 0u; j < 2u; ++j) {
                    simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint qid = lane >> 2u;
    const uint fm = (qid & 4u) + ((lane >> 1u) & 3u);
    const uint fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    for (uint i = 0u; i < 4u; ++i) {
        const uint t = t0 + i * 8u + fm;
        if (t < p.tokens) {
            for (uint j = 0u; j < 2u; ++j) {
                const uint col = n0 + sg * 16u + j * 8u + fn;
                if (col + 1u < p.v_head_dim) {
                    const uint hc0 = h * p.v_head_dim + col;
                    const float g0 = gate[ulong(t) * ulong(p.gate_token_stride) + ulong(hc0)];
                    const float g1 = gate[ulong(t) * ulong(p.gate_token_stride) + ulong(hc0 + 1u)];
                    const float v0 = acc[i][j].thread_elements()[0] * mla_sigmoid(g0);
                    const float v1 = acc[i][j].thread_elements()[1] * mla_sigmoid(g1);
                    *reinterpret_cast<device float2*>(out + ulong(t) * ulong(p.out_token_stride) + ulong(hc0)) = float2(v0, v1);
                } else if (col < p.v_head_dim) {
                    const uint hc0 = h * p.v_head_dim + col;
                    const float g0 = gate[ulong(t) * ulong(p.gate_token_stride) + ulong(hc0)];
                    out[ulong(t) * ulong(p.out_token_stride) + ulong(hc0)] =
                        acc[i][j].thread_elements()[0] * mla_sigmoid(g0);
                }
            }
        }
    }
}

kernel void mla_vup_gate_q8_mma(
    device const half* ctx [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const ushort* scales [[buffer(2)]],
    device const ushort* biases [[buffer(3)]],
    device const float* gate [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant MlaVupGateParams& p [[buffer(6)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup half sA[32 * 64];
    threadgroup half sB[64 * 64];
    mla_vup_gate_mma_impl<8>(ctx, packed, scales, biases, gate, out, p, tgp, tid, sg, lane, sA, sB);
}

kernel void mla_vup_gate_q4_mma(
    device const half* ctx [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const ushort* scales [[buffer(2)]],
    device const ushort* biases [[buffer(3)]],
    device const float* gate [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant MlaVupGateParams& p [[buffer(6)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup half sA[32 * 64];
    threadgroup half sB[64 * 64];
    mla_vup_gate_mma_impl<4>(ctx, packed, scales, biases, gate, out, p, tgp, tid, sg, lane, sA, sB);
}

kernel void mla_vup_gate_bf16_mma(
    device const half* ctx [[buffer(0)]],
    device const ushort* weights [[buffer(1)]],
    device const float* gate [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant MlaVupGateParams& p [[buffer(4)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup half sA[32 * 64];
    threadgroup half sB[64 * 64];
    mla_vup_gate_mma_impl<16>(ctx, weights, nullptr, nullptr, gate, out, p, tgp, tid, sg, lane, sA, sB);
}

// ============================================================================
// 6. Trailing Interleaved YaRN RoPE (Forward & Inverse)
// ============================================================================

constant uint HYBRID_KV_MAX_HEAD_DIM = 512u;
constant uint HYBRID_KV_TILE_K_F16 = 8u;
constant uint HYBRID_KV_TILE_K_F32 = 4u;
constant uint KV_COMPRESS_MAX_HEAD_DIM = 1024u;

struct TrailingYarnRopeParams {
    uint tokens;
    uint num_heads;
    uint head_dim;
    uint rotary_dim;
    uint pos_offset;
    uint head_stride;
    uint token_stride;
    uint flags; // bit 0: inverse (-angle), bit 1: use_positions buffer
    float freq_base;
    float freq_scale;
    float ext_factor;
    float attn_factor;
    float beta_fast;
    float beta_slow;
    uint orig_ctx;
    uint pad0;
};

struct KvCompressPool2Params {
    uint tokens;
    uint head_dim;
    uint rotary_dim;
    uint has_carry;
    uint num_pairs;
    uint pos_base;
    uint dst_slot_base;
    uint comp_row_stride;
    uint flags; // bit 0: write_roped_kv
    float eps;
    float freq_base;
    float freq_scale;
    float ext_factor;
    float attn_factor;
    float beta_fast;
    float beta_slow;
    uint orig_ctx;
    uint pad0;
    uint pad1;
    uint pad2;
};

struct KvCompressCarryParams {
    uint src_token;
    uint head_dim;
    uint pad0;
    uint pad1;
};

struct HybridKvAttnParams {
    uint tokens;
    uint num_heads;
    uint head_dim;
    uint p0;
    uint mode; // 0 = SWA only, 1 = SWA + dense compressed, 2 = SWA + sparse compressed
    uint sliding_window;
    uint raw_ring_capacity;
    uint raw_row_stride;
    uint compress_ratio;
    uint comp_capacity;
    uint comp_row_stride;
    uint sel_stride;
    uint flags; // bit 0: use_positions buffer
    float scale;
    uint pad0;
    uint pad1;
};

struct GroupedLinearParams {
    uint tokens;
    uint num_groups;
    uint group_in_dim;
    uint group_out_dim;
};

struct TransposeTgdParams {
    uint tokens;
    uint num_groups;
    uint dim;
    uint pad0;
};

MLA_INLINE float mla_yarn_corr_factor(uint n_dims, uint orig_ctx, float n_rot, float freq_base) {
    return float(n_dims) * precise::log(float(orig_ctx) / (n_rot * 2.0f * M_PI_F)) / (2.0f * precise::log(freq_base));
}

MLA_INLINE float mla_yarn_ramp(float low, float high, uint pair_idx) {
    const float y = (float(pair_idx) - low) / max(0.001f, high - low);
    return 1.0f - clamp(y, 0.0f, 1.0f);
}

MLA_INLINE void mla_yarn_rope_pair(
    float x0,
    float x1,
    int pos,
    uint pair_idx,
    uint rotary_dim,
    float freq_base,
    float freq_scale,
    float ext_factor,
    float attn_factor,
    float beta_fast,
    float beta_slow,
    uint orig_ctx,
    bool inverse,
    thread float& o0,
    thread float& o1
) {
    const float inv_freq = precise::pow(freq_base, -float(2u * pair_idx) / float(rotary_dim));
    const float theta_extrap = float(pos) * inv_freq;
    const float theta_interp = freq_scale * theta_extrap;
    float theta = theta_interp;
    float mscale = attn_factor;
    if (ext_factor != 0.0f) {
        const float low = max(0.0f, floor(mla_yarn_corr_factor(rotary_dim, orig_ctx, beta_fast, freq_base)));
        const float high = min(float(rotary_dim) - 1.0f, ceil(mla_yarn_corr_factor(rotary_dim, orig_ctx, beta_slow, freq_base)));
        const float ramp_mix = mla_yarn_ramp(low, high, pair_idx) * ext_factor;
        theta = theta_interp * (1.0f - ramp_mix) + theta_extrap * ramp_mix;
        mscale *= 1.0f + 0.1f * precise::log(1.0f / freq_scale);
    }
    const float c = precise::cos(theta) * mscale;
    const float s = (inverse ? -precise::sin(theta) : precise::sin(theta)) * mscale;
    o0 = x0 * c - x1 * s;
    o1 = x0 * s + x1 * c;
}

template <typename T>
MLA_INLINE void rope_trailing_yarn_impl(
    device const T* src,
    device const int* positions,
    device T* dst,
    constant TrailingYarnRopeParams& p,
    uint idx
) {
    const uint total = p.tokens * p.num_heads * p.head_dim;
    if (idx >= total) {
        return;
    }
    const uint d = idx % p.head_dim;
    const uint rem = idx / p.head_dim;
    const uint h = rem % p.num_heads;
    const uint t = rem / p.num_heads;
    const ulong base = ulong(t) * ulong(p.token_stride) + ulong(h) * ulong(p.head_stride);
    const uint offset = p.head_dim - p.rotary_dim;

    if (d < offset) {
        dst[base + ulong(d)] = src[base + ulong(d)];
        return;
    }
    const uint rel = d - offset;
    if ((rel & 1u) != 0u) {
        return;
    }
    const uint pair_idx = rel >> 1u;
    const int pos = ((p.flags & 2u) != 0u) ? positions[t] : int(p.pos_offset + t);
    const bool inverse = ((p.flags & 1u) != 0u);
    const float x0 = float(src[base + ulong(d)]);
    const float x1 = float(src[base + ulong(d + 1u)]);
    float o0 = 0.0f;
    float o1 = 0.0f;
    mla_yarn_rope_pair(
        x0, x1, pos, pair_idx, p.rotary_dim,
        p.freq_base, p.freq_scale, p.ext_factor, p.attn_factor,
        p.beta_fast, p.beta_slow, p.orig_ctx, inverse, o0, o1
    );
    dst[base + ulong(d)] = T(o0);
    dst[base + ulong(d + 1u)] = T(o1);
}

kernel void rope_trailing_yarn_f32(
    device const float* src [[buffer(0)]],
    device const int* positions [[buffer(1)]],
    device float* dst [[buffer(2)]],
    constant TrailingYarnRopeParams& p [[buffer(3)]],
    uint idx [[thread_position_in_grid]]
) {
    rope_trailing_yarn_impl<float>(src, positions, dst, p, idx);
}

kernel void rope_trailing_yarn_f16(
    device const half* src [[buffer(0)]],
    device const int* positions [[buffer(1)]],
    device half* dst [[buffer(2)]],
    constant TrailingYarnRopeParams& p [[buffer(3)]],
    uint idx [[thread_position_in_grid]]
) {
    rope_trailing_yarn_impl<half>(src, positions, dst, p, idx);
}

// ============================================================================
// 7. Ratio-2 Gated Softmax KV Compressor (+ Partial Odd-Token Carry-Over)
// ============================================================================

template <typename KVT>
MLA_INLINE void kv_compress_gated_pool2_impl(
    device const float* comp_raw,
    device const float* gate_logits,
    device const float* carry_kv,
    device const float* carry_score,
    device const float* norm_w,
    device float* comp_normed_out,
    device KVT* comp_kv_out,
    constant KvCompressPool2Params& p,
    uint pair_idx,
    uint tid,
    uint nthr,
    threadgroup float* sh,
    threadgroup float* s_buf
) {
    if (pair_idx >= p.num_pairs) {
        return;
    }

    const uint idx0 = 2u * pair_idx;
    const uint idx1 = idx0 + 1u;
    const bool use_carry0 = (p.has_carry != 0u) && (idx0 == 0u);
    const uint raw_idx0 = use_carry0 ? 0u : (idx0 - p.has_carry);
    const uint raw_idx1 = idx1 - p.has_carry;

    device const float* v0_ptr = use_carry0 ? carry_kv : (comp_raw + ulong(raw_idx0) * ulong(p.head_dim));
    device const float* s0_ptr = use_carry0 ? carry_score : (gate_logits + ulong(raw_idx0) * ulong(p.head_dim));
    device const float* v1_ptr = comp_raw + ulong(raw_idx1) * ulong(p.head_dim);
    device const float* s1_ptr = gate_logits + ulong(raw_idx1) * ulong(p.head_dim);

    float ss = 0.0f;
    for (uint d = tid; d < p.head_dim; d += nthr) {
        const float l0 = s0_ptr[d];
        const float l1 = s1_ptr[d];
        const float mx = max(l0, l1);
        const float e0 = exp(l0 - mx);
        const float e1 = exp(l1 - mx);
        const float inv_e = 1.0f / (e0 + e1);
        const float pooled = fma(e0 * inv_e, v0_ptr[d], (e1 * inv_e) * v1_ptr[d]);
        s_buf[d] = pooled;
        ss = fma(pooled, pooled, ss);
    }

    const float total_ss = mla_tg_sum(ss, sh, tid, nthr);
    const float inv_rms = rsqrt(total_ss / float(p.head_dim) + p.eps);

    device float* normed_dst = comp_normed_out + ulong(pair_idx) * ulong(p.head_dim);
    for (uint d = tid; d < p.head_dim; d += nthr) {
        const float v = s_buf[d] * inv_rms * norm_w[d];
        normed_dst[d] = v;
        s_buf[d] = v;
    }

    if ((p.flags & 1u) == 0u) {
        return;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint rope_offset = p.head_dim - p.rotary_dim;
    const int pos = int(p.pos_base + 2u * pair_idx);
    device KVT* kv_dst = comp_kv_out + ulong(p.dst_slot_base + pair_idx) * ulong(p.comp_row_stride);

    for (uint d = tid; d < rope_offset; d += nthr) {
        kv_dst[d] = KVT(s_buf[d]);
    }
    const uint rope_pairs = p.rotary_dim >> 1u;
    for (uint i = tid; i < rope_pairs; i += nthr) {
        const uint k0 = rope_offset + 2u * i;
        float o0 = 0.0f;
        float o1 = 0.0f;
        mla_yarn_rope_pair(
            s_buf[k0], s_buf[k0 + 1u], pos, i, p.rotary_dim,
            p.freq_base, p.freq_scale, p.ext_factor, p.attn_factor,
            p.beta_fast, p.beta_slow, p.orig_ctx, false, o0, o1
        );
        kv_dst[k0] = KVT(o0);
        kv_dst[k0 + 1u] = KVT(o1);
    }
}

kernel void kv_compress_gated_pool2_f32(
    device const float* comp_raw [[buffer(0)]],
    device const float* gate_logits [[buffer(1)]],
    device const float* carry_kv [[buffer(2)]],
    device const float* carry_score [[buffer(3)]],
    device const float* norm_w [[buffer(4)]],
    device float* comp_normed_out [[buffer(5)]],
    device float* comp_kv_out [[buffer(6)]],
    constant KvCompressPool2Params& p [[buffer(7)]],
    uint pair_idx [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint nthr [[threads_per_threadgroup]]
) {
    threadgroup float sh[8];
    threadgroup float s_buf[KV_COMPRESS_MAX_HEAD_DIM];
    kv_compress_gated_pool2_impl<float>(
        comp_raw, gate_logits, carry_kv, carry_score, norm_w,
        comp_normed_out, comp_kv_out, p, pair_idx, tid, nthr, sh, s_buf
    );
}

kernel void kv_compress_gated_pool2_f16(
    device const float* comp_raw [[buffer(0)]],
    device const float* gate_logits [[buffer(1)]],
    device const float* carry_kv [[buffer(2)]],
    device const float* carry_score [[buffer(3)]],
    device const float* norm_w [[buffer(4)]],
    device float* comp_normed_out [[buffer(5)]],
    device half* comp_kv_out [[buffer(6)]],
    constant KvCompressPool2Params& p [[buffer(7)]],
    uint pair_idx [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint nthr [[threads_per_threadgroup]]
) {
    threadgroup float sh[8];
    threadgroup float s_buf[KV_COMPRESS_MAX_HEAD_DIM];
    kv_compress_gated_pool2_impl<half>(
        comp_raw, gate_logits, carry_kv, carry_score, norm_w,
        comp_normed_out, comp_kv_out, p, pair_idx, tid, nthr, sh, s_buf
    );
}

kernel void kv_compress_save_carry_f32(
    device const float* comp_raw [[buffer(0)]],
    device const float* gate_logits [[buffer(1)]],
    device float* carry_kv [[buffer(2)]],
    device float* carry_score [[buffer(3)]],
    constant KvCompressCarryParams& p [[buffer(4)]],
    uint d [[thread_position_in_grid]]
) {
    if (d >= p.head_dim) {
        return;
    }
    const ulong off = ulong(p.src_token) * ulong(p.head_dim) + ulong(d);
    carry_kv[d] = comp_raw[off];
    carry_score[d] = gate_logits[off];
}

// ============================================================================
// 8. Simultaneous SWA + Shared Compressed KV Single-Head (K == V) Attention
// ============================================================================

template <typename KVT, uint TILE_K>
MLA_INLINE void hybrid_kv_attn_vec4_update(
    const thread float4 (&q_reg)[4],
    const thread float4 (&kv_vec)[4],
    uint hd,
    uint lane,
    thread float& m,
    thread float& l,
    thread float4 (&acc)[4]
) {
    float partial = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        const uint c = ((i << 5u) + lane) << 2u;
        if (c < hd) {
            partial = fma(q_reg[i].x, kv_vec[i].x, partial);
            partial = fma(q_reg[i].y, kv_vec[i].y, partial);
            partial = fma(q_reg[i].z, kv_vec[i].z, partial);
            partial = fma(q_reg[i].w, kv_vec[i].w, partial);
        }
    }
    const float score = simd_sum(partial);
    const float new_m = max(m, score);
    const float alpha = (l > 0.0f) ? exp(m - new_m) : 0.0f;
    const float prob = exp(score - new_m);
    l = l * alpha + prob;
    m = new_m;
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        const uint c = ((i << 5u) + lane) << 2u;
        if (c < hd) {
            acc[i] = fma(prob, kv_vec[i], acc[i] * alpha);
        }
    }
}

template <typename KVT, typename KVT4, uint TILE_K>
MLA_INLINE void hybrid_kv_attn_impl(
    device const float* q,
    device const KVT* raw_kv,
    device const KVT* comp_kv,
    device const float* attn_sinks,
    device const int* sel_indices,
    device const int* sel_counts,
    device const int* positions,
    device float* out,
    constant HybridKvAttnParams& p,
    uint2 tgp,
    uint tid,
    uint sg,
    uint lane,
    uint nthr,
    threadgroup KVT (*s_kv)[HYBRID_KV_MAX_HEAD_DIM],
    threadgroup uchar* s_valid,
    threadgroup float* s_m,
    threadgroup float* s_l
) {
    const uint t = tgp.y;
    if (t >= p.tokens) {
        return;
    }
    const bool splitk_decode = ((p.flags & 2u) != 0u);
    const uint heads_per_tg = splitk_decode ? 1u : (nthr >> 5u);
    const uint h = splitk_decode ? tgp.x : (tgp.x * heads_per_tg + sg);
    const bool h_valid = (h < p.num_heads);
    const uint hd = p.head_dim;

    const int pos_i = ((p.flags & 1u) != 0u) ? positions[t] : int(p.p0 + t);
    const uint pos_q = uint(max(pos_i, 0));
    const uint raw_end = (p.mode == 3u) ? p.p0 : (pos_q + 1u);
    const uint raw_start = (raw_end > p.sliding_window) ? (raw_end - p.sliding_window) : 0u;
    const uint n_raw = raw_end - raw_start;

    const float sink = (h_valid && (!splitk_decode || sg == 0u)) ? attn_sinks[h] : -INFINITY;
    float m = isfinite(sink) ? sink : -INFINITY;
    float l = isfinite(sink) ? 1.0f : 0.0f;

    const bool vec4_ok = ((hd & 3u) == 0u)
        && ((p.raw_row_stride & 3u) == 0u)
        && ((p.comp_row_stride & 3u) == 0u);

    if (vec4_ok) {
        const uint hd4 = hd >> 2u;
        float4 q_reg[4];
        float4 acc[4];
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            q_reg[i] = float4(0.0f);
            acc[i] = float4(0.0f);
        }
        if (h_valid) {
            device const float4* q_row4 = reinterpret_cast<device const float4*>(
                q + (ulong(t) * ulong(p.num_heads) + ulong(h)) * ulong(hd)
            );
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                const uint c4 = (i << 5u) + lane;
                if (c4 < hd4) {
                    q_reg[i] = q_row4[c4] * p.scale;
                }
            }
        }

        if (splitk_decode) {
            // In-TG 4-simdgroup Split-K decode path (`64 TGs x 4 SGs = 256 SGs` across
            // 60 Apple8 cores = 4.3 SGs/core): each simdgroup walks every 4th KV token
            // with zero barriers during the KV loop, then merges via `s_kv` (8,192 B =
            // 4 x 128 x float4) in one online-softmax reduction.
            if (!h_valid) {
                return;
            }
            for (uint base = sg; base < n_raw; base += 4u) {
                const uint pos_k = raw_start + base;
                const uint slot = (p.raw_ring_capacity > 0u) ? (pos_k % p.raw_ring_capacity) : pos_k;
                device const KVT4* row4 = reinterpret_cast<device const KVT4*>(
                    raw_kv + ulong(slot) * ulong(p.raw_row_stride)
                );
                float4 kv_vec[4];
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    const uint c4 = (i << 5u) + lane;
                    kv_vec[i] = (c4 < hd4) ? float4(row4[c4]) : float4(0.0f);
                }
                hybrid_kv_attn_vec4_update<KVT, TILE_K>(q_reg, kv_vec, hd, lane, m, l, acc);
            }
            if (p.mode == 1u && p.compress_ratio > 0u) {
                uint n_vis = (pos_q + 1u) / p.compress_ratio;
                if (p.comp_capacity > 0u) {
                    n_vis = min(n_vis, p.comp_capacity);
                }
                for (uint slot = sg; slot < n_vis; slot += 4u) {
                    device const KVT4* row4 = reinterpret_cast<device const KVT4*>(
                        comp_kv + ulong(slot) * ulong(p.comp_row_stride)
                    );
                    float4 kv_vec[4];
                    #pragma unroll
                    for (uint i = 0u; i < 4u; ++i) {
                        const uint c4 = (i << 5u) + lane;
                        kv_vec[i] = (c4 < hd4) ? float4(row4[c4]) : float4(0.0f);
                    }
                    hybrid_kv_attn_vec4_update<KVT, TILE_K>(q_reg, kv_vec, hd, lane, m, l, acc);
                }
            } else if (p.mode == 2u && p.compress_ratio > 0u) {
                uint n_vis = (pos_q + 1u) / p.compress_ratio;
                if (p.comp_capacity > 0u) {
                    n_vis = min(n_vis, p.comp_capacity);
                }
                const uint k_sel = uint(max(sel_counts[t], 0));
                device const int* sel_row = sel_indices + ulong(t) * ulong(p.sel_stride);
                for (uint idx = sg; idx < k_sel; idx += 4u) {
                    const int ci = sel_row[idx];
                    if (ci < 0 || uint(ci) >= n_vis) {
                        continue;
                    }
                    device const KVT4* row4 = reinterpret_cast<device const KVT4*>(
                        comp_kv + ulong(uint(ci)) * ulong(p.comp_row_stride)
                    );
                    float4 kv_vec[4];
                    #pragma unroll
                    for (uint i = 0u; i < 4u; ++i) {
                        const uint c4 = (i << 5u) + lane;
                        kv_vec[i] = (c4 < hd4) ? float4(row4[c4]) : float4(0.0f);
                    }
                    hybrid_kv_attn_vec4_update<KVT, TILE_K>(q_reg, kv_vec, hd, lane, m, l, acc);
                }
            }

            // Merge 4 simdgroups in TG SRAM (`s_kv` is 8,192 B = 4 * 128 * float4).
            if (lane == 0u) {
                s_m[sg] = m;
                s_l[sg] = l;
            }
            threadgroup float4* s_acc4 = reinterpret_cast<threadgroup float4*>(&s_kv[0][0]);
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                const uint c4 = (i << 5u) + lane;
                if (c4 < hd4) {
                    s_acc4[sg * 128u + c4] = acc[i];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sg == 0u) {
                const float m0 = s_m[0], m1 = s_m[1], m2 = s_m[2], m3 = s_m[3];
                const float l0 = s_l[0], l1 = s_l[1], l2 = s_l[2], l3 = s_l[3];
                const float m_max = max(max(m0, m1), max(m2, m3));
                const float w0 = (l0 > 0.0f) ? exp(m0 - m_max) : 0.0f;
                const float w1 = (l1 > 0.0f) ? exp(m1 - m_max) : 0.0f;
                const float w2 = (l2 > 0.0f) ? exp(m2 - m_max) : 0.0f;
                const float w3 = (l3 > 0.0f) ? exp(m3 - m_max) : 0.0f;
                const float l_tot = l0 * w0 + l1 * w1 + l2 * w2 + l3 * w3;
                const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
                device float4* out_row4 = reinterpret_cast<device float4*>(
                    out + (ulong(t) * ulong(p.num_heads) + ulong(h)) * ulong(hd)
                );
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    const uint c4 = (i << 5u) + lane;
                    if (c4 < hd4) {
                        float4 sum = s_acc4[0u * 128u + c4] * w0;
                        sum = fma(s_acc4[1u * 128u + c4], w1, sum);
                        sum = fma(s_acc4[2u * 128u + c4], w2, sum);
                        sum = fma(s_acc4[3u * 128u + c4], w3, sum);
                        out_row4[c4] = sum * inv_l;
                    }
                }
            }
            return;
        } else if (heads_per_tg == 1u) {
            // Single-simdgroup decode path: 64 TGs saturate all 60 Apple8 cores,
            // zero threadgroup barriers, direct L2-cached KVT4 loads.
            if (!h_valid) {
                return;
            }
            for (uint base = 0u; base < n_raw; ++base) {
                const uint pos_k = raw_start + base;
                const uint slot = (p.raw_ring_capacity > 0u) ? (pos_k % p.raw_ring_capacity) : pos_k;
                device const KVT4* row4 = reinterpret_cast<device const KVT4*>(
                    raw_kv + ulong(slot) * ulong(p.raw_row_stride)
                );
                float4 kv_vec[4];
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    const uint c4 = (i << 5u) + lane;
                    kv_vec[i] = (c4 < hd4) ? float4(row4[c4]) : float4(0.0f);
                }
                hybrid_kv_attn_vec4_update<KVT, TILE_K>(q_reg, kv_vec, hd, lane, m, l, acc);
            }
            if (p.mode == 1u && p.compress_ratio > 0u) {
                uint n_vis = (pos_q + 1u) / p.compress_ratio;
                if (p.comp_capacity > 0u) {
                    n_vis = min(n_vis, p.comp_capacity);
                }
                for (uint slot = 0u; slot < n_vis; ++slot) {
                    device const KVT4* row4 = reinterpret_cast<device const KVT4*>(
                        comp_kv + ulong(slot) * ulong(p.comp_row_stride)
                    );
                    float4 kv_vec[4];
                    #pragma unroll
                    for (uint i = 0u; i < 4u; ++i) {
                        const uint c4 = (i << 5u) + lane;
                        kv_vec[i] = (c4 < hd4) ? float4(row4[c4]) : float4(0.0f);
                    }
                    hybrid_kv_attn_vec4_update<KVT, TILE_K>(q_reg, kv_vec, hd, lane, m, l, acc);
                }
            } else if (p.mode == 2u && p.compress_ratio > 0u) {
                uint n_vis = (pos_q + 1u) / p.compress_ratio;
                if (p.comp_capacity > 0u) {
                    n_vis = min(n_vis, p.comp_capacity);
                }
                const uint k_sel = uint(max(sel_counts[t], 0));
                device const int* sel_row = sel_indices + ulong(t) * ulong(p.sel_stride);
                for (uint idx = 0u; idx < k_sel; ++idx) {
                    const int ci = sel_row[idx];
                    if (ci < 0 || uint(ci) >= n_vis) {
                        continue;
                    }
                    device const KVT4* row4 = reinterpret_cast<device const KVT4*>(
                        comp_kv + ulong(uint(ci)) * ulong(p.comp_row_stride)
                    );
                    float4 kv_vec[4];
                    #pragma unroll
                    for (uint i = 0u; i < 4u; ++i) {
                        const uint c4 = (i << 5u) + lane;
                        kv_vec[i] = (c4 < hd4) ? float4(row4[c4]) : float4(0.0f);
                    }
                    hybrid_kv_attn_vec4_update<KVT, TILE_K>(q_reg, kv_vec, hd, lane, m, l, acc);
                }
            } else if (p.mode == 3u) {
                const uint n_blk = p.comp_capacity;
                for (uint slot = 0u; slot < n_blk; ++slot) {
                    device const KVT4* row4 = reinterpret_cast<device const KVT4*>(
                        comp_kv + ulong(slot) * ulong(p.comp_row_stride)
                    );
                    float4 kv_vec[4];
                    #pragma unroll
                    for (uint i = 0u; i < 4u; ++i) {
                        const uint c4 = (i << 5u) + lane;
                        kv_vec[i] = (c4 < hd4) ? float4(row4[c4]) : float4(0.0f);
                    }
                    hybrid_kv_attn_vec4_update<KVT, TILE_K>(q_reg, kv_vec, hd, lane, m, l, acc);
                }
            }
        } else {
            // 4-simdgroup prefill path sharing KVT s_kv[TILE_K][512] across 4 Q heads.
            // 128 threads load 1 KVT4 per thread per KV row (zero inner loop for hd <= 512).
            // Phase 1: Raw SWA ring entries [raw_start, raw_end)
            for (uint base = 0u; base < n_raw; base += TILE_K) {
                const uint tile_len = min(TILE_K, n_raw - base);
                for (uint k = 0u; k < tile_len; ++k) {
                    const uint pos_k = raw_start + base + k;
                    const uint slot = (p.raw_ring_capacity > 0u) ? (pos_k % p.raw_ring_capacity) : pos_k;
                    device const KVT4* row4 = reinterpret_cast<device const KVT4*>(
                        raw_kv + ulong(slot) * ulong(p.raw_row_stride)
                    );
                    threadgroup KVT4* dst4 = reinterpret_cast<threadgroup KVT4*>(&s_kv[k][0]);
                    if (tid < hd4) {
                        dst4[tid] = row4[tid];
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (h_valid) {
                    for (uint k = 0u; k < tile_len; ++k) {
                        threadgroup const KVT4* src4 = reinterpret_cast<threadgroup const KVT4*>(&s_kv[k][0]);
                        float4 kv_vec[4];
                        #pragma unroll
                        for (uint i = 0u; i < 4u; ++i) {
                            const uint c4 = (i << 5u) + lane;
                            kv_vec[i] = (c4 < hd4) ? float4(src4[c4]) : float4(0.0f);
                        }
                        hybrid_kv_attn_vec4_update<KVT, TILE_K>(q_reg, kv_vec, hd, lane, m, l, acc);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            // Phase 2A: Dense visible compressed KV entries [0, (pos_q + 1) / ratio)
            if (p.mode == 1u && p.compress_ratio > 0u) {
                uint n_vis = (pos_q + 1u) / p.compress_ratio;
                if (p.comp_capacity > 0u) {
                    n_vis = min(n_vis, p.comp_capacity);
                }
                for (uint base = 0u; base < n_vis; base += TILE_K) {
                    const uint tile_len = min(TILE_K, n_vis - base);
                    for (uint k = 0u; k < tile_len; ++k) {
                        const uint slot = base + k;
                        device const KVT4* row4 = reinterpret_cast<device const KVT4*>(
                            comp_kv + ulong(slot) * ulong(p.comp_row_stride)
                        );
                        threadgroup KVT4* dst4 = reinterpret_cast<threadgroup KVT4*>(&s_kv[k][0]);
                        if (tid < hd4) {
                            dst4[tid] = row4[tid];
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    if (h_valid) {
                        for (uint k = 0u; k < tile_len; ++k) {
                            threadgroup const KVT4* src4 = reinterpret_cast<threadgroup const KVT4*>(&s_kv[k][0]);
                            float4 kv_vec[4];
                            #pragma unroll
                            for (uint i = 0u; i < 4u; ++i) {
                                const uint c4 = (i << 5u) + lane;
                                kv_vec[i] = (c4 < hd4) ? float4(src4[c4]) : float4(0.0f);
                            }
                            hybrid_kv_attn_vec4_update<KVT, TILE_K>(q_reg, kv_vec, hd, lane, m, l, acc);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            } else if (p.mode == 2u && p.compress_ratio > 0u) {
                // Phase 2B: Sparse selected compressed KV entries sel_indices[t, 0..sel_counts[t]]
                uint n_vis = (pos_q + 1u) / p.compress_ratio;
                if (p.comp_capacity > 0u) {
                    n_vis = min(n_vis, p.comp_capacity);
                }
                const uint k_sel = uint(max(sel_counts[t], 0));
                device const int* sel_row = sel_indices + ulong(t) * ulong(p.sel_stride);

                for (uint base = 0u; base < k_sel; base += TILE_K) {
                    const uint tile_len = min(TILE_K, k_sel - base);
                    for (uint k = 0u; k < tile_len; ++k) {
                        const int ci = sel_row[base + k];
                        const bool ok = (ci >= 0) && (uint(ci) < n_vis);
                        if (tid == 0u) {
                            s_valid[k] = ok ? 1u : 0u;
                        }
                        if (ok && tid < hd4) {
                            device const KVT4* row4 = reinterpret_cast<device const KVT4*>(
                                comp_kv + ulong(uint(ci)) * ulong(p.comp_row_stride)
                            );
                            threadgroup KVT4* dst4 = reinterpret_cast<threadgroup KVT4*>(&s_kv[k][0]);
                            dst4[tid] = row4[tid];
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    if (h_valid) {
                        for (uint k = 0u; k < tile_len; ++k) {
                            if (s_valid[k] == 0u) {
                                continue;
                            }
                            threadgroup const KVT4* src4 = reinterpret_cast<threadgroup const KVT4*>(&s_kv[k][0]);
                            float4 kv_vec[4];
                            #pragma unroll
                            for (uint i = 0u; i < 4u; ++i) {
                                const uint c4 = (i << 5u) + lane;
                                kv_vec[i] = (c4 < hd4) ? float4(src4[c4]) : float4(0.0f);
                            }
                            hybrid_kv_attn_vec4_update<KVT, TILE_K>(q_reg, kv_vec, hd, lane, m, l, acc);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            } else if (p.mode == 3u) {
                // Phase 2C: Non-causal temporary block KV [0, p.comp_capacity) in comp_kv
                const uint n_blk = p.comp_capacity;
                for (uint base = 0u; base < n_blk; base += TILE_K) {
                    const uint tile_len = min(TILE_K, n_blk - base);
                    for (uint k = 0u; k < tile_len; ++k) {
                        const uint slot = base + k;
                        device const KVT4* row4 = reinterpret_cast<device const KVT4*>(
                            comp_kv + ulong(slot) * ulong(p.comp_row_stride)
                        );
                        threadgroup KVT4* dst4 = reinterpret_cast<threadgroup KVT4*>(&s_kv[k][0]);
                        if (tid < hd4) {
                            dst4[tid] = row4[tid];
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    if (h_valid) {
                        for (uint k = 0u; k < tile_len; ++k) {
                            threadgroup const KVT4* src4 = reinterpret_cast<threadgroup const KVT4*>(&s_kv[k][0]);
                            float4 kv_vec[4];
                            #pragma unroll
                            for (uint i = 0u; i < 4u; ++i) {
                                const uint c4 = (i << 5u) + lane;
                                kv_vec[i] = (c4 < hd4) ? float4(src4[c4]) : float4(0.0f);
                            }
                            hybrid_kv_attn_vec4_update<KVT, TILE_K>(q_reg, kv_vec, hd, lane, m, l, acc);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }

        if (h_valid) {
            const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
            device float4* out_row4 = reinterpret_cast<device float4*>(
                out + (ulong(t) * ulong(p.num_heads) + ulong(h)) * ulong(hd)
            );
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                const uint c4 = (i << 5u) + lane;
                if (c4 < hd4) {
                    out_row4[c4] = acc[i] * inv_l;
                }
            }
        }
        return;
    }

    // Scalar fallback for non-multiple-of-4 head_dim / row strides (compile-time unrolled, zero stack spill).
    float q_reg[16];
    float acc[16];
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) {
        q_reg[i] = 0.0f;
        acc[i] = 0.0f;
    }
    if (h_valid) {
        device const float* q_row = q + (ulong(t) * ulong(p.num_heads) + ulong(h)) * ulong(hd);
        #pragma unroll
        for (uint i = 0u; i < 16u; ++i) {
            const uint c = lane + (i << 5u);
            if (c < hd) {
                q_reg[i] = q_row[c] * p.scale;
            }
        }
    }

    for (uint base = 0u; base < n_raw; base += TILE_K) {
        const uint tile_len = min(TILE_K, n_raw - base);
        for (uint k = 0u; k < tile_len; ++k) {
            const uint pos_k = raw_start + base + k;
            const uint slot = (p.raw_ring_capacity > 0u) ? (pos_k % p.raw_ring_capacity) : pos_k;
            device const KVT* row = raw_kv + ulong(slot) * ulong(p.raw_row_stride);
            for (uint d = tid; d < hd; d += nthr) {
                s_kv[k][d] = row[d];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (h_valid) {
            for (uint k = 0u; k < tile_len; ++k) {
                float partial = 0.0f;
                #pragma unroll
                for (uint i = 0u; i < 16u; ++i) {
                    const uint c = lane + (i << 5u);
                    if (c < hd) {
                        partial = fma(q_reg[i], float(s_kv[k][c]), partial);
                    }
                }
                const float score = simd_sum(partial);
                const float new_m = max(m, score);
                const float alpha = (l > 0.0f) ? exp(m - new_m) : 0.0f;
                const float prob = exp(score - new_m);
                l = l * alpha + prob;
                m = new_m;
                #pragma unroll
                for (uint i = 0u; i < 16u; ++i) {
                    const uint c = lane + (i << 5u);
                    if (c < hd) {
                        acc[i] = fma(prob, float(s_kv[k][c]), acc[i] * alpha);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (p.mode == 1u && p.compress_ratio > 0u) {
        uint n_vis = (pos_q + 1u) / p.compress_ratio;
        if (p.comp_capacity > 0u) {
            n_vis = min(n_vis, p.comp_capacity);
        }
        for (uint base = 0u; base < n_vis; base += TILE_K) {
            const uint tile_len = min(TILE_K, n_vis - base);
            for (uint k = 0u; k < tile_len; ++k) {
                const uint slot = base + k;
                device const KVT* row = comp_kv + ulong(slot) * ulong(p.comp_row_stride);
                for (uint d = tid; d < hd; d += nthr) {
                    s_kv[k][d] = row[d];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (h_valid) {
                for (uint k = 0u; k < tile_len; ++k) {
                    float partial = 0.0f;
                    #pragma unroll
                    for (uint i = 0u; i < 16u; ++i) {
                        const uint c = lane + (i << 5u);
                        if (c < hd) {
                            partial = fma(q_reg[i], float(s_kv[k][c]), partial);
                        }
                    }
                    const float score = simd_sum(partial);
                    const float new_m = max(m, score);
                    const float alpha = (l > 0.0f) ? exp(m - new_m) : 0.0f;
                    const float prob = exp(score - new_m);
                    l = l * alpha + prob;
                    m = new_m;
                    #pragma unroll
                    for (uint i = 0u; i < 16u; ++i) {
                        const uint c = lane + (i << 5u);
                        if (c < hd) {
                            acc[i] = fma(prob, float(s_kv[k][c]), acc[i] * alpha);
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else if (p.mode == 2u && p.compress_ratio > 0u) {
        uint n_vis = (pos_q + 1u) / p.compress_ratio;
        if (p.comp_capacity > 0u) {
            n_vis = min(n_vis, p.comp_capacity);
        }
        const uint k_sel = uint(max(sel_counts[t], 0));
        device const int* sel_row = sel_indices + ulong(t) * ulong(p.sel_stride);

        for (uint base = 0u; base < k_sel; base += TILE_K) {
            const uint tile_len = min(TILE_K, k_sel - base);
            for (uint k = 0u; k < tile_len; ++k) {
                const int ci = sel_row[base + k];
                const bool ok = (ci >= 0) && (uint(ci) < n_vis);
                if (tid == 0u) {
                    s_valid[k] = ok ? 1u : 0u;
                }
                if (ok) {
                    device const KVT* row = comp_kv + ulong(uint(ci)) * ulong(p.comp_row_stride);
                    for (uint d = tid; d < hd; d += nthr) {
                        s_kv[k][d] = row[d];
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (h_valid) {
                for (uint k = 0u; k < tile_len; ++k) {
                    if (s_valid[k] == 0u) {
                        continue;
                    }
                    float partial = 0.0f;
                    #pragma unroll
                    for (uint i = 0u; i < 16u; ++i) {
                        const uint c = lane + (i << 5u);
                        if (c < hd) {
                            partial = fma(q_reg[i], float(s_kv[k][c]), partial);
                        }
                    }
                    const float score = simd_sum(partial);
                    const float new_m = max(m, score);
                    const float alpha = (l > 0.0f) ? exp(m - new_m) : 0.0f;
                    const float prob = exp(score - new_m);
                    l = l * alpha + prob;
                    m = new_m;
                    #pragma unroll
                    for (uint i = 0u; i < 16u; ++i) {
                        const uint c = lane + (i << 5u);
                        if (c < hd) {
                            acc[i] = fma(prob, float(s_kv[k][c]), acc[i] * alpha);
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else if (p.mode == 3u) {
        const uint n_blk = p.comp_capacity;
        for (uint base = 0u; base < n_blk; base += TILE_K) {
            const uint tile_len = min(TILE_K, n_blk - base);
            for (uint k = 0u; k < tile_len; ++k) {
                const uint slot = base + k;
                device const KVT* row = comp_kv + ulong(slot) * ulong(p.comp_row_stride);
                for (uint d = tid; d < hd; d += nthr) {
                    s_kv[k][d] = row[d];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (h_valid) {
                for (uint k = 0u; k < tile_len; ++k) {
                    float partial = 0.0f;
                    #pragma unroll
                    for (uint i = 0u; i < 16u; ++i) {
                        const uint c = lane + (i << 5u);
                        if (c < hd) {
                            partial = fma(q_reg[i], float(s_kv[k][c]), partial);
                        }
                    }
                    const float score = simd_sum(partial);
                    const float new_m = max(m, score);
                    const float alpha = (l > 0.0f) ? exp(m - new_m) : 0.0f;
                    const float prob = exp(score - new_m);
                    l = l * alpha + prob;
                    m = new_m;
                    #pragma unroll
                    for (uint i = 0u; i < 16u; ++i) {
                        const uint c = lane + (i << 5u);
                        if (c < hd) {
                            acc[i] = fma(prob, float(s_kv[k][c]), acc[i] * alpha);
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (h_valid) {
        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        device float* out_row = out + (ulong(t) * ulong(p.num_heads) + ulong(h)) * ulong(hd);
        #pragma unroll
        for (uint i = 0u; i < 16u; ++i) {
            const uint c = lane + (i << 5u);
            if (c < hd) {
                out_row[c] = acc[i] * inv_l;
            }
        }
    }
}

kernel void hybrid_kv_attn_f16(
    device const float* q [[buffer(0)]],
    device const half* raw_kv [[buffer(1)]],
    device const half* comp_kv [[buffer(2)]],
    device const float* attn_sinks [[buffer(3)]],
    device const int* sel_indices [[buffer(4)]],
    device const int* sel_counts [[buffer(5)]],
    device const int* positions [[buffer(6)]],
    device float* out [[buffer(7)]],
    constant HybridKvAttnParams& p [[buffer(8)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tgs [[threads_per_threadgroup]]
) {
    threadgroup half s_kv[HYBRID_KV_TILE_K_F16][HYBRID_KV_MAX_HEAD_DIM];
    threadgroup uchar s_valid[HYBRID_KV_TILE_K_F16];
    threadgroup float s_m[4];
    threadgroup float s_l[4];
    hybrid_kv_attn_impl<half, half4, HYBRID_KV_TILE_K_F16>(
        q, raw_kv, comp_kv, attn_sinks, sel_indices, sel_counts, positions, out,
        p, tgp, tid, sg, lane, tgs.x, s_kv, s_valid, s_m, s_l
    );
}

kernel void hybrid_kv_attn_f32(
    device const float* q [[buffer(0)]],
    device const float* raw_kv [[buffer(1)]],
    device const float* comp_kv [[buffer(2)]],
    device const float* attn_sinks [[buffer(3)]],
    device const int* sel_indices [[buffer(4)]],
    device const int* sel_counts [[buffer(5)]],
    device const int* positions [[buffer(6)]],
    device float* out [[buffer(7)]],
    constant HybridKvAttnParams& p [[buffer(8)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tgs [[threads_per_threadgroup]]
) {
    threadgroup float s_kv[HYBRID_KV_TILE_K_F32][HYBRID_KV_MAX_HEAD_DIM];
    threadgroup uchar s_valid[HYBRID_KV_TILE_K_F32];
    threadgroup float s_m[4];
    threadgroup float s_l[4];
    hybrid_kv_attn_impl<float, float4, HYBRID_KV_TILE_K_F32>(
        q, raw_kv, comp_kv, attn_sinks, sel_indices, sel_counts, positions, out,
        p, tgp, tid, sg, lane, tgs.x, s_kv, s_valid, s_m, s_l
    );
}

// ============================================================================
// 9. Batched Grouped Output Linear (FP32 / FP16 / BF16) & [T, G, D] Transpose
// ============================================================================

template <int W_FMT>
MLA_INLINE void grouped_linear_impl(
    device const float* x,
    device const void* w,
    device float* out,
    constant GroupedLinearParams& p,
    uint3 tgp,
    uint sg,
    uint lane
) {
    const uint o = tgp.x * 8u + sg;
    const uint t0 = tgp.y * 4u;
    const uint g = tgp.z;
    if (o >= p.group_out_dim || t0 >= p.tokens || g >= p.num_groups) {
        return;
    }
    const uint nt = min(4u, p.tokens - t0);
    const ulong w_row = (ulong(g) * ulong(p.group_out_dim) + ulong(o)) * ulong(p.group_in_dim);
    const ulong x_stride_t = ulong(p.num_groups) * ulong(p.group_in_dim);
    const ulong x_base_g = ulong(g) * ulong(p.group_in_dim);

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint k = lane; k < p.group_in_dim; k += 32u) {
        float wv = 0.0f;
        if (W_FMT == 32) {
            wv = static_cast<device const float*>(w)[w_row + ulong(k)];
        } else if (W_FMT == 16) {
            wv = float(static_cast<device const half*>(w)[w_row + ulong(k)]);
        } else {
            wv = mla_bf16_to_f32(static_cast<device const ushort*>(w)[w_row + ulong(k)]);
        }
        #pragma unroll
        for (uint m = 0u; m < 4u; ++m) {
            if (m < nt) {
                const float xv = x[ulong(t0 + m) * x_stride_t + x_base_g + ulong(k)];
                acc[m] = fma(xv, wv, acc[m]);
            }
        }
    }

    const ulong out_stride_t = ulong(p.num_groups) * ulong(p.group_out_dim);
    const ulong out_base_g = ulong(g) * ulong(p.group_out_dim);
    for (uint m = 0u; m < nt; ++m) {
        const float sum = simd_sum(acc[m]);
        if (lane == 0u) {
            out[ulong(t0 + m) * out_stride_t + out_base_g + ulong(o)] = sum;
        }
    }
}

kernel void grouped_linear_f32_f32(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant GroupedLinearParams& p [[buffer(3)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    grouped_linear_impl<32>(x, w, out, p, tgp, sg, lane);
}

kernel void grouped_linear_f16_f32(
    device const float* x [[buffer(0)]],
    device const half* w [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant GroupedLinearParams& p [[buffer(3)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    grouped_linear_impl<16>(x, w, out, p, tgp, sg, lane);
}

kernel void grouped_linear_bf16_f32(
    device const float* x [[buffer(0)]],
    device const ushort* w [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant GroupedLinearParams& p [[buffer(3)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    grouped_linear_impl<17>(x, w, out, p, tgp, sg, lane);
}

kernel void transpose_tgd_to_gtd_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant TransposeTgdParams& p [[buffer(2)]],
    uint idx [[thread_position_in_grid]]
) {
    const uint total = p.tokens * p.num_groups * p.dim;
    if (idx >= total) {
        return;
    }
    const uint d = idx % p.dim;
    const uint rem = idx / p.dim;
    const uint g = rem % p.num_groups;
    const uint t = rem / p.num_groups;
    const ulong dst_idx = (ulong(g) * ulong(p.tokens) + ulong(t)) * ulong(p.dim) + ulong(d);
    dst[dst_idx] = src[idx];
}

kernel void transpose_gtd_to_tgd_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant TransposeTgdParams& p [[buffer(2)]],
    uint idx [[thread_position_in_grid]]
) {
    const uint total = p.tokens * p.num_groups * p.dim;
    if (idx >= total) {
        return;
    }
    const uint d = idx % p.dim;
    const uint rem = idx / p.dim;
    const uint t = rem % p.tokens;
    const uint g = rem / p.tokens;
    const ulong dst_idx = (ulong(t) * ulong(p.num_groups) + ulong(g)) * ulong(p.dim) + ulong(d);
    dst[dst_idx] = src[idx];
}
