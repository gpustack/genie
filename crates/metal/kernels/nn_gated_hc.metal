// Model-agnostic Metal 3.1 kernels for grouped RMSNorm, gated multi-stream
// hyper-connections, signed-sqrt broadcast gating, dilated causal depthwise
// Conv1d + SiLU, scalar-gated residual add, and compressed block-sparse GQA
// attention.

#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>

using namespace metal;

constant uint GATED_HC_MAX_SIMDGROUPS = 32u;
constant uint DILATED_CONV_MAX_STATE = 32u;
constant uint BLOCK_SPARSE_SG_COUNT = 8u;
constant uint BLOCK_SPARSE_MAX_PER_LANE = 8u; // supports head_dim up to 256
constant uint GDN_TILED_KV_FLAG = 0x80000000u;
constant uint GDN_KEY_HEADS_MASK = 0x7FFFFFFFu;

struct GroupedRmsNormParams {
    uint tokens;
    uint num_groups;
    uint group_dim;
    float eps;
};

struct StridedUnaryScaleParams {
    uint tokens;
    uint width;
    uint src_stride;
    uint col_offset;
    float inv_scale;
};

struct HcGatedMixParams {
    uint tokens;
    uint num_streams;
    uint hidden_size;
    float inv_num_streams;
    uint branch_bf16_rows;
};

struct GatedBroadcastMulParams {
    uint tokens;
    uint num_streams;
    uint hidden_size;
    float inv_sqrt_dim;
    float gate_eps;
};

struct DilatedConvParams {
    uint tokens;
    uint channels;
    uint kernel_size;
    uint dilation;
    uint state_len;
};

struct ScalarGateAddParams {
    uint tokens;
    uint width;
};

struct BlockPoolMeanParams {
    uint num_blocks;
    uint block_size;
    uint dim;
    uint raw_start_token;
    uint dst_start_block;
};

struct BlockIndexerScoreParams {
    uint tokens;
    uint num_heads;
    uint head_dim;
    uint num_blocks;
    uint block_size;
    uint query_offset;
    float inv_sqrt_dim;
};

struct BlockIndexerTopkParams {
    uint tokens;
    uint num_blocks;
    uint topk_blocks;
    uint block_size;
    uint query_offset;
    uint flags;
    uint pad0;
    uint pad1;
};

struct BlockSparseGqaParams {
    uint tokens;
    uint num_q_heads;
    uint num_kv_heads;
    uint head_dim;
    uint topk_blocks;
    uint block_size;
    uint cache_len;
    float scale;
};

struct BlockSparseGqaSplitParams {
    uint tokens;
    uint num_q_heads;
    uint num_kv_heads;
    uint head_dim;
    uint topk_blocks;
    uint block_size;
    uint cache_len;
    uint kv_row_bytes;
    uint kv_scales_offset;
    uint splits;
    uint blocks_per_split;
    float scale;
};

struct BlockSparseGqaCombineParams {
    uint tokens;
    uint num_q_heads;
    uint head_dim;
    uint splits;
};

constant uint BLOCK_TOPK_FLAG_DENSE_ONLY = 1u;
constant uint BLOCK_KV_FMT_FP32 = 0u;
constant uint BLOCK_KV_FMT_BF16 = 1u;
constant uint BLOCK_KV_FMT_INT8 = 2u;
constant float BLOCK_SPARSE_LOG2E = 1.4426950408889634f;
constant uint BLOCK_SPARSE_MAX_SPLITS = 128u;

// Per-group RMSNorm over `[tokens, num_groups, group_dim]` with distinct
// per-group weights `[num_groups, group_dim]`.
// Grid: `(tokens * num_groups, 1, 1)`, threadgroup: `(threads, 1, 1)`.
kernel void grouped_rmsnorm_f32(
    device const float* x [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant GroupedRmsNormParams& p [[buffer(3)]],
    uint tg_idx [[threadgroup_position_in_grid]],
    uint lane [[thread_position_in_threadgroup]],
    uint threads [[threads_per_threadgroup]]) {
    const uint total_rows = p.tokens * p.num_groups;
    if (tg_idx >= total_rows) {
        return;
    }
    const uint group_idx = tg_idx % p.num_groups;
    const uint width = p.group_dim;
    device const float* src = x + ulong(tg_idx) * ulong(width);
    device const float* w = weight + ulong(group_idx) * ulong(width);
    device float* dst = out + ulong(tg_idx) * ulong(width);

    threadgroup float simd_totals[GATED_HC_MAX_SIMDGROUPS];
    const uint num_sg = threads >> 5u;

    float partial = 0.0f;
    for (uint i = lane; i < width; i += threads) {
        const float v = src[i];
        partial = fma(v, v, partial);
    }
    partial = simd_sum(partial);

    float sum = partial;
    if (num_sg > 1u) {
        if ((lane & 31u) == 0u) {
            simd_totals[lane >> 5u] = partial;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint sg_lane = lane & 31u;
        sum = simd_sum(sg_lane < num_sg ? simd_totals[sg_lane] : 0.0f);
    }

    const float inv_rms = rsqrt(sum / float(width) + p.eps);
    for (uint i = lane; i < width; i += threads) {
        dst[i] = src[i] * inv_rms * w[i];
    }
}

// `out[t, c] = silu(src[t, col_offset + c] * inv_scale)`.
kernel void hc_silu_scale_f32(
    device const float* src [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant StridedUnaryScaleParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    const uint total = p.tokens * p.width;
    if (gid >= total) {
        return;
    }
    const uint t = gid / p.width;
    const uint c = gid % p.width;
    const float v = src[ulong(t) * ulong(p.src_stride) + ulong(p.col_offset + c)] * p.inv_scale;
    out[gid] = v / (1.0f + exp(-v));
}

// `out[t, s] = 2.0 * sigmoid(src[t, col_offset + s] * inv_scale)`.
kernel void hc_inject_gate_f32(
    device const float* src [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant StridedUnaryScaleParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    const uint total = p.tokens * p.width;
    if (gid >= total) {
        return;
    }
    const uint t = gid / p.width;
    const uint c = gid % p.width;
    const float v = src[ulong(t) * ulong(p.src_stride) + ulong(p.col_offset + c)] * p.inv_scale;
    out[gid] = 2.0f / (1.0f + exp(-v));
}

// `out[t, d] = inv_num_streams * sum_s(sigmoid(up_gate[t, s, d]) * normed[t, s, d])`.
kernel void hc_gated_mix_f32(
    device const float* normed [[buffer(0)]],
    device const float* up_gate [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant HcGatedMixParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    const uint total = p.tokens * p.hidden_size;
    if (gid >= total) {
        return;
    }
    const uint t = gid / p.hidden_size;
    const uint d = gid % p.hidden_size;
    const ulong base = ulong(t) * ulong(p.num_streams) * ulong(p.hidden_size) + ulong(d);
    float acc = 0.0f;
    for (uint s = 0u; s < p.num_streams; ++s) {
        const ulong idx = base + ulong(s) * ulong(p.hidden_size);
        const float g = 1.0f / (1.0f + exp(-up_gate[idx]));
        acc = fma(g, normed[idx], acc);
    }
    out[gid] = acc * p.inv_num_streams;
}

// `out[t, s, d] = hyper[t, s, d] + branch[t, d] * inject_w[t, s]`.
// `out` may alias `hyper`.
kernel void hc_inject_scale_add_f32(
    device const float* hyper [[buffer(0)]],
    device const void* branch_raw [[buffer(1)]],
    device const float* inject_w [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant HcGatedMixParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
    const uint total = p.tokens * p.num_streams * p.hidden_size;
    if (gid >= total) {
        return;
    }
    const uint d = gid % p.hidden_size;
    const uint ts = gid / p.hidden_size;
    const uint t = ts / p.num_streams;
    const float w = inject_w[ts];
    float b = 0.0f;
    if (p.branch_bf16_rows > 0u) {
        device const ushort* b16 = static_cast<device const ushort*>(branch_raw);
        for (uint r = 0u; r < p.branch_bf16_rows; ++r) {
            b += as_type<float>(uint(b16[ulong(r) * ulong(p.hidden_size) + ulong(d)]) << 16u);
        }
    } else {
        device const float* branch = static_cast<device const float*>(branch_raw);
        b = branch[ulong(t) * ulong(p.hidden_size) + ulong(d)];
    }
    out[gid] = fma(b, w, hyper[gid]);
}

// Signed-sqrt per-stream dot gate broadcast over value vector:
//   dot = sum_d(keys[t, s, d] * queries[t, s, d]) * inv_sqrt_dim
//   gate = sigmoid(sign(dot) * sqrt(max(|dot|, gate_eps)))
//   out[t, s, d] = gate * values[t, d]
// Grid: `(tokens * num_streams, 1, 1)`, threadgroup: `(threads, 1, 1)`.
kernel void gated_broadcast_mul_f32(
    device const float* keys [[buffer(0)]],
    device const float* queries [[buffer(1)]],
    device const float* values [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant GatedBroadcastMulParams& p [[buffer(4)]],
    uint tg_idx [[threadgroup_position_in_grid]],
    uint lane [[thread_position_in_threadgroup]],
    uint threads [[threads_per_threadgroup]]) {
    const uint total_rows = p.tokens * p.num_streams;
    if (tg_idx >= total_rows) {
        return;
    }
    const uint t = tg_idx / p.num_streams;
    const uint width = p.hidden_size;
    device const float* k_row = keys + ulong(tg_idx) * ulong(width);
    device const float* q_row = queries + ulong(tg_idx) * ulong(width);
    device const float* v_row = values + ulong(t) * ulong(width);
    device float* dst = out + ulong(tg_idx) * ulong(width);

    threadgroup float simd_totals[GATED_HC_MAX_SIMDGROUPS];
    const uint num_sg = threads >> 5u;

    float partial = 0.0f;
    for (uint i = lane; i < width; i += threads) {
        partial = fma(k_row[i], q_row[i], partial);
    }
    partial = simd_sum(partial);

    float dot = partial;
    if (num_sg > 1u) {
        if ((lane & 31u) == 0u) {
            simd_totals[lane >> 5u] = partial;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint sg_lane = lane & 31u;
        dot = simd_sum(sg_lane < num_sg ? simd_totals[sg_lane] : 0.0f);
    }

    const float scaled = dot * p.inv_sqrt_dim;
    const float sgn = (scaled > 0.0f) ? 1.0f : ((scaled < 0.0f) ? -1.0f : 0.0f);
    const float mag = sqrt(max(fabs(scaled), p.gate_eps));
    const float gate = 1.0f / (1.0f + exp(-(sgn * mag)));

    for (uint i = lane; i < width; i += threads) {
        dst[i] = gate * v_row[i];
    }
}

// Depthwise causal dilated Conv1d + SiLU + two-operand residual add:
//   out[t, c] = residual_a[t, c] + residual_b[t, c] + silu(conv1d(x, weight, state)[t, c])
// Updates `state` (`[state_len, channels]`, `state_len = (kernel_size - 1) * dilation`)
// in place to hold the final `state_len` rows of `[old_state, x]`.
// `out` may alias `residual_a`. One thread per channel.
kernel void dilated_conv1d_silu_add_f32(
    device const float* x [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device float* state [[buffer(2)]],
    device const float* residual_a [[buffer(3)]],
    device const float* residual_b [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant DilatedConvParams& p [[buffer(6)]],
    uint c [[thread_position_in_grid]]) {
    if (c >= p.channels || p.state_len > DILATED_CONV_MAX_STATE) {
        return;
    }

    // Load prior rolling history for channel `c` into private registers so
    // `state` can be overwritten safely after processing all tokens.
    float hist[DILATED_CONV_MAX_STATE];
    for (uint s = 0u; s < p.state_len; ++s) {
        hist[s] = state[ulong(s) * ulong(p.channels) + ulong(c)];
    }

    device const float* w = weight + ulong(c) * ulong(p.kernel_size);
    const int state_len_i = int(p.state_len);
    const int k_minus_1 = int(p.kernel_size) - 1;
    const int dil_i = int(p.dilation);

    for (uint t = 0u; t < p.tokens; ++t) {
        float acc = 0.0f;
        const int t_i = int(t);
        for (uint k = 0u; k < p.kernel_size; ++k) {
            const int src_pos = t_i - (k_minus_1 - int(k)) * dil_i;
            float xv = 0.0f;
            if (src_pos < 0) {
                const int h_idx = state_len_i + src_pos;
                if (h_idx >= 0 && h_idx < state_len_i) {
                    xv = hist[h_idx];
                }
            } else {
                xv = x[ulong(src_pos) * ulong(p.channels) + ulong(c)];
            }
            acc = fma(w[k], xv, acc);
        }
        const float conv_silu = acc / (1.0f + exp(-acc));
        const ulong idx = ulong(t) * ulong(p.channels) + ulong(c);
        out[idx] = residual_a[idx] + residual_b[idx] + conv_silu;
    }

    // Write back the trailing `state_len` rows of `[old_state, x]`.
    const int total_len = state_len_i + int(p.tokens);
    for (uint s = 0u; s < p.state_len; ++s) {
        const int pos = total_len - state_len_i + int(s);
        float v = 0.0f;
        if (pos < state_len_i) {
            v = hist[pos];
        } else {
            v = x[ulong(pos - state_len_i) * ulong(p.channels) + ulong(c)];
        }
        state[ulong(s) * ulong(p.channels) + ulong(c)] = v;
    }
}

// Non-mutating tree variant of `dilated_conv1d_silu_add_f32` for speculative tree verify:
// `conv_idx` holds `[tokens, kernel_size]` precomputed gather indices where
//   `idx < 0`           -> `0.0f`
//   `0 <= idx < state_len` -> `state[idx, c]`
//   `idx >= state_len`  -> `x[idx - state_len, c]`
// Does NOT modify `state`; accepted path compaction writes `state` on commit.
kernel void dilated_conv1d_silu_add_tree_f32(
    device const float* x [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device const float* state [[buffer(2)]],
    device const float* residual_a [[buffer(3)]],
    device const float* residual_b [[buffer(4)]],
    device const int* conv_idx [[buffer(5)]],
    device float* out [[buffer(6)]],
    constant DilatedConvParams& p [[buffer(7)]],
    uint c [[thread_position_in_grid]]) {
    if (c >= p.channels || p.state_len > DILATED_CONV_MAX_STATE) {
        return;
    }
    device const float* w = weight + ulong(c) * ulong(p.kernel_size);
    const int state_len_i = int(p.state_len);
    for (uint t = 0u; t < p.tokens; ++t) {
        float acc = 0.0f;
        device const int* row_idx = conv_idx + ulong(t) * ulong(p.kernel_size);
        for (uint k = 0u; k < p.kernel_size; ++k) {
            const int src = row_idx[k];
            float xv = 0.0f;
            if (src >= 0) {
                if (src < state_len_i) {
                    xv = state[ulong(src) * ulong(p.channels) + ulong(c)];
                } else {
                    xv = x[ulong(src - state_len_i) * ulong(p.channels) + ulong(c)];
                }
            }
            acc = fma(w[k], xv, acc);
        }
        const float conv_silu = acc / (1.0f + exp(-acc));
        const ulong idx = ulong(t) * ulong(p.channels) + ulong(c);
        out[idx] = residual_a[idx] + residual_b[idx] + conv_silu;
    }
}

// `dst[t, d] += src[t, d] * sigmoid(gate[t])`.
kernel void scalar_sigmoid_gate_add_f32(
    device float* dst [[buffer(0)]],
    device const float* src [[buffer(1)]],
    device const float* gate [[buffer(2)]],
    constant ScalarGateAddParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    const uint total = p.tokens * p.width;
    if (gid >= total) {
        return;
    }
    const uint t = gid / p.width;
    const float g = 1.0f / (1.0f + exp(-gate[t]));
    dst[gid] = fma(src[gid], g, dst[gid]);
}

// Pool consecutive `block_size` raw indexer keys by FP32 arithmetic mean:
//   dst[(dst_start_block + b), d] =
//       mean_{j=0..block_size-1}(raw[(raw_start_token + b * block_size + j), d])
kernel void block_pool_mean_f32(
    device const float* raw_keys [[buffer(0)]],
    device float* pooled_keys [[buffer(1)]],
    constant BlockPoolMeanParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    const uint total = p.num_blocks * p.dim;
    if (gid >= total) {
        return;
    }
    const uint b = gid / p.dim;
    const uint d = gid % p.dim;
    const ulong base_tok = ulong(p.raw_start_token) + ulong(b) * ulong(p.block_size);
    float acc = 0.0f;
    for (uint j = 0u; j < p.block_size; ++j) {
        acc += raw_keys[(base_tok + ulong(j)) * ulong(p.dim) + ulong(d)];
    }
    pooled_keys[(ulong(p.dst_start_block) + ulong(b)) * ulong(p.dim) + ulong(d)] =
        acc / float(p.block_size);
}

// Compute ReLU-summed block indexer scores in FP32:
//   score[t, b] = sum_{h=0..num_heads-1} max(dot(q[t, h], pooled_k[b]), 0.0) * inv_sqrt_dim
// for `b < (query_offset + t + 1) / block_size`, and `-INFINITY` otherwise.
// Grid: `(ceil(num_blocks / 4), tokens, 1)`, threadgroup: `(32, 1, 1)`
// (one simdgroup scores up to 4 consecutive blocks while reusing Q in registers).
kernel void block_indexer_score_f32(
    device const float* q [[buffer(0)]],
    device const float* pooled_k [[buffer(1)]],
    device float* scores [[buffer(2)]],
    constant BlockIndexerScoreParams& p [[buffer(3)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
    const uint b0 = tg_pos.x * 4u;
    const uint t = tg_pos.y;
    if (b0 >= p.num_blocks || t >= p.tokens) {
        return;
    }
    const uint query_end = p.query_offset + t + 1u;
    const uint complete_blocks = query_end / p.block_size;
    const uint b_end = min(b0 + 4u, p.num_blocks);
    device float* score_row = scores + ulong(t) * ulong(p.num_blocks);

    // Fast path for the canonical `(num_heads == 4, head_dim == 128)` geometry:
    // hold all 4 query heads in 16 FP32 registers (1 `float4` per head per lane)
    // and stream 4 consecutive pooled keys with coalesced 128-bit `float4` loads.
    if (p.num_heads == 4u && p.head_dim == 128u) {
        const ulong q_t_base = ulong(t) * 512ul;
        const float4 q0 = *reinterpret_cast<device const float4*>(q + q_t_base + ulong(simd_lid) * 4ul);
        const float4 q1 = *reinterpret_cast<device const float4*>(q + q_t_base + 128ul + ulong(simd_lid) * 4ul);
        const float4 q2 = *reinterpret_cast<device const float4*>(q + q_t_base + 256ul + ulong(simd_lid) * 4ul);
        const float4 q3 = *reinterpret_cast<device const float4*>(q + q_t_base + 384ul + ulong(simd_lid) * 4ul);
        for (uint b = b0; b < b_end; ++b) {
            if (b >= complete_blocks) {
                if (simd_lid == 0u) {
                    score_row[b] = -INFINITY;
                }
                continue;
            }
            const float4 kv = *reinterpret_cast<device const float4*>(
                pooled_k + ulong(b) * 128ul + ulong(simd_lid) * 4ul);
            const float d0 = simd_sum(dot(q0, kv));
            const float d1 = simd_sum(dot(q1, kv));
            const float d2 = simd_sum(dot(q2, kv));
            const float d3 = simd_sum(dot(q3, kv));
            if (simd_lid == 0u) {
                float total = 0.0f;
                if (d0 > 0.0f) total += d0;
                if (d1 > 0.0f) total += d1;
                if (d2 > 0.0f) total += d2;
                if (d3 > 0.0f) total += d3;
                score_row[b] = total * p.inv_sqrt_dim;
            }
        }
        return;
    }

    const bool vec4_ok = ((p.head_dim & 3u) == 0u);
    const uint vec4_count = p.head_dim >> 2u;
    for (uint b = b0; b < b_end; ++b) {
        if (b >= complete_blocks) {
            if (simd_lid == 0u) {
                score_row[b] = -INFINITY;
            }
            continue;
        }
        device const float* k_row = pooled_k + ulong(b) * ulong(p.head_dim);
        float total_score = 0.0f;
        for (uint h = 0u; h < p.num_heads; ++h) {
            device const float* q_row =
                q + (ulong(t) * ulong(p.num_heads) + ulong(h)) * ulong(p.head_dim);
            float dsum = 0.0f;
            if (vec4_ok) {
                device const float4* q4 = reinterpret_cast<device const float4*>(q_row);
                device const float4* k4 = reinterpret_cast<device const float4*>(k_row);
                for (uint vi = simd_lid; vi < vec4_count; vi += 32u) {
                    dsum += dot(q4[vi], k4[vi]);
                }
            } else {
                for (uint d = simd_lid; d < p.head_dim; d += 32u) {
                    dsum = fma(q_row[d], k_row[d], dsum);
                }
            }
            dsum = simd_sum(dsum);
            if (dsum > 0.0f) {
                total_score += dsum;
            }
        }
        if (simd_lid == 0u) {
            score_row[b] = total_score * p.inv_sqrt_dim;
        }
    }
}

// Order-preserving IEEE-754 float bit pattern -> uint32 key matching Rust
// `f32::total_cmp` (`-NaN < -Inf < -finite < -0.0 < +0.0 < +finite < +Inf < +NaN`).
// Operates strictly on raw `uint` bits loaded from device memory so `-ffast-math`
// cannot alter signed-zero, Inf, or NaN ordering.
inline uint block_topk_bits_to_key(uint b) {
    return b ^ ((b >> 31u) != 0u ? 0xFFFFFFFFu : 0x80000000u);
}

// In-place ascending bitonic sort of `buf[0..n_pad]` (`n_pad` power of 2 >= 32)
// across 256 threads (8 simdgroups). Executes all `size <= 32` and `stride <= 16`
// compare-exchange stages purely in registers via `simd_shuffle_xor`, cutting
// `n_pad = 1024` threadgroup barriers from 55 to 21 and eliminating TG-SRAM
// traffic on 40 of 55 stages.
inline void block_topk_bitonic_sort_u32(
    threadgroup uint* buf,
    uint n_pad,
    uint tid,
    uint sg,
    uint lane) {
    const uint num_blk32 = n_pad >> 5u;
    for (uint blk32 = sg; blk32 < num_blk32; blk32 += 8u) {
        const uint idx = blk32 * 32u + lane;
        uint v = buf[idx];
        #pragma unroll
        for (uint size = 2u; size <= 32u; size <<= 1u) {
            const bool asc = ((idx & size) == 0u);
            for (uint stride = size >> 1u; stride > 0u; stride >>= 1u) {
                const uint o = simd_shuffle_xor(v, ushort(stride));
                const bool is_lo = ((lane & stride) == 0u);
                v = (asc == is_lo) ? min(v, o) : max(v, o);
            }
        }
        buf[idx] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint size = 64u; size <= n_pad; size <<= 1u) {
        for (uint stride = size >> 1u; stride >= 32u; stride >>= 1u) {
            for (uint pair = tid; pair < (n_pad >> 1u); pair += 256u) {
                const uint blk = pair / stride;
                const uint off = pair - blk * stride;
                const uint i0 = blk * (stride << 1u) + off;
                const uint i1 = i0 + stride;
                const bool asc = ((i0 & size) == 0u);
                const uint a = buf[i0];
                const uint b = buf[i1];
                if (asc ? (a > b) : (a < b)) {
                    buf[i0] = b;
                    buf[i1] = a;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint blk32 = sg; blk32 < num_blk32; blk32 += 8u) {
            const uint idx = blk32 * 32u + lane;
            const bool asc = ((idx & size) == 0u);
            uint v = buf[idx];
            #pragma unroll
            for (uint stride = 16u; stride > 0u; stride >>= 1u) {
                const uint o = simd_shuffle_xor(v, ushort(stride));
                const bool is_lo = ((lane & stride) == 0u);
                v = (asc == is_lo) ? min(v, o) : max(v, o);
            }
            buf[idx] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Zero-sync GPU top-K causal block selector using a 4-pass 8-bit descending
// radix select over raw IEEE-754 score bits, with lowest-index tie-breaking
// and strictly ascending emitted block indices.
//
// `scores`: `[tokens, num_blocks]` FP32 (ignored when `BLOCK_TOPK_FLAG_DENSE_ONLY`
//           or `complete <= topk_blocks`)
// `block_indices`: `[tokens, topk_blocks]` `i32` (`-1` sentinel for unused slots)
// `query_ends`: `[tokens]` `i32` (`query_offset + t + 1`)
//
// Grid: `(tokens, 1, 1)`, threadgroup: `(256, 1, 1)` (8 simdgroups).
inline void block_indexer_topk_i32_core(
    device const float* scores,
    device int* block_indices,
    device int* query_ends,
    BlockIndexerTopkParams p,
    uint score_stride,
    uint topk_stride,
    uint t,
    uint tid,
    threadgroup atomic_uint* hist11,
    threadgroup atomic_uint* hist11_alt,
    threadgroup uint* surv,
    threadgroup uint* out_buf,
    threadgroup atomic_uint* hist7,
    threadgroup atomic_uint& surv_count,
    threadgroup atomic_uint& out_count,
    threadgroup int* red_a,
    threadgroup int* red_b,
    threadgroup uint* s_meta) {
    if (t >= p.tokens) {
        return;
    }

    const uint query_end = p.query_offset + t + 1u;
    if (tid == 0u) {
        query_ends[t] = int(query_end);
    }

    const uint complete = query_end / p.block_size;
    device int* dst = block_indices + ulong(t) * ulong(topk_stride);

    // Dense fast path: when all complete blocks fit in `topk_blocks` (or caller
    // proved the entire batch is dense via `BLOCK_TOPK_FLAG_DENSE_ONLY`).
    if ((p.flags & BLOCK_TOPK_FLAG_DENSE_ONLY) != 0u || complete <= p.topk_blocks) {
        for (uint slot = tid; slot < p.topk_blocks; slot += 256u) {
            dst[slot] = (slot < complete) ? int(slot) : -1;
        }
        return;
    }

    const uint avail = min(complete, p.num_blocks);
    if (avail <= p.topk_blocks) {
        for (uint slot = tid; slot < p.topk_blocks; slot += 256u) {
            dst[slot] = (slot < avail) ? int(slot) : -1;
        }
        return;
    }

    device const uint* sc_bits =
        reinterpret_cast<device const uint*>(scores + ulong(t) * ulong(score_stride));

    const uint per = (avail + 255u) / 256u;
    const uint g0 = tid * per;
    const uint g1 = min(avail, g0 + per);
    const uint n_local = (g1 > g0) ? (g1 - g0) : 0u;
    const bool cached = (per <= 16u);
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;

    uint thr = 0u;
    uint n_eq_need = p.topk_blocks;

    if (cached) {
        // Cache up to 4096 blocks in contiguous per-thread registers so `sc_bits`
        // is read from device memory exactly once across all 4 radix passes and
        // the final order-preserving scatter.
        uint k_reg[16];
        for (uint i = 0u; i < n_local; ++i) {
            k_reg[i] = block_topk_bits_to_key(sc_bits[g0 + i]);
        }
        uint alive = (n_local == 16u) ? 0xFFFFu : ((1u << n_local) - 1u);
        uint prefix = 0u;
        uint rem = p.topk_blocks;

        for (uint pass = 0u; pass < 4u; ++pass) {
            const uint shift = (3u - pass) * 8u;
            atomic_store_explicit(&hist11[tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint m = alive;
            while (m != 0u) {
                const uint i = ctz(m);
                m &= (m - 1u);
                atomic_fetch_add_explicit(
                    &hist11[(k_reg[i] >> shift) & 255u], 1u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint c0 = atomic_load_explicit(&hist11[255u - tid], memory_order_relaxed);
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
            if (prev < rem && cum >= rem) {
                s_meta[0] = 255u - tid;
                s_meta[1] = prev;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint chosen_byte = s_meta[0];
            prefix |= (chosen_byte << shift);
            rem -= s_meta[1];
            if (pass < 3u) {
                uint next_alive = 0u;
                uint m2 = alive;
                while (m2 != 0u) {
                    const uint i = ctz(m2);
                    m2 &= (m2 - 1u);
                    if (((k_reg[i] >> shift) & 255u) == chosen_byte) {
                        next_alive |= (1u << i);
                    }
                }
                alive = next_alive;
            }
        }

        thr = prefix;
        n_eq_need = rem;

        uint cnt_eq = 0u;
        uint cnt_gt = 0u;
        for (uint i = 0u; i < n_local; ++i) {
            const uint k = k_reg[i];
            cnt_eq += (k == thr) ? 1u : 0u;
            cnt_gt += (k > thr) ? 1u : 0u;
        }
        const uint ex_eq = simd_prefix_exclusive_sum(cnt_eq);
        if (lane == 31u) {
            red_a[sg] = int(ex_eq + cnt_eq);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint base_eq = 0u;
        for (uint w = 0u; w < sg; ++w) {
            base_eq += uint(red_a[w]);
        }
        const uint eq_rank_0 = base_eq + ex_eq;
        const uint take_eq = (eq_rank_0 < n_eq_need) ? min(cnt_eq, n_eq_need - eq_rank_0) : 0u;
        const uint cnt_sel = cnt_gt + take_eq;

        const uint ex_sel = simd_prefix_exclusive_sum(cnt_sel);
        if (lane == 31u) {
            red_b[sg] = int(ex_sel + cnt_sel);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint base_sel = 0u;
        for (uint w = 0u; w < sg; ++w) {
            base_sel += uint(red_b[w]);
        }
        uint out_idx = base_sel + ex_sel;
        uint eq_rank = eq_rank_0;
        for (uint i = 0u; i < n_local; ++i) {
            const uint k = k_reg[i];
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
                dst[out_idx++] = int(g0 + i);
            }
        }
        return;
    }

    // Large-context path (`avail > 4096`, e.g. 16K..128K at compress_ratio = 4):
    // Pass 0 uses a 2-way replicated 11-bit top-of-float radix histogram (`2x2048`
    // buckets in TG SRAM) with coalesced `packed_uint4` loads to halve TG-SRAM
    // atomic bank contention, Pass 1 collects guaranteed winners + the single
    // surviving bucket in one coalesced `packed_uint4` scan, and the remaining
    // 21 bits + ascending output sort resolve purely in TG SRAM + SIMD registers.
    for (uint i = tid; i < 2048u; i += 256u) {
        atomic_store_explicit(&hist11[i], 0u, memory_order_relaxed);
        atomic_store_explicit(&hist11_alt[i], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint vec_end = avail & ~3u;
    threadgroup atomic_uint* my_hist = ((sg & 1u) == 0u) ? hist11 : hist11_alt;
    for (uint g = tid * 4u; g < vec_end; g += 1024u) {
        const uint4 v = *reinterpret_cast<device const packed_uint4*>(sc_bits + g);
        atomic_fetch_add_explicit(&my_hist[block_topk_bits_to_key(v.x) >> 21u], 1u, memory_order_relaxed);
        atomic_fetch_add_explicit(&my_hist[block_topk_bits_to_key(v.y) >> 21u], 1u, memory_order_relaxed);
        atomic_fetch_add_explicit(&my_hist[block_topk_bits_to_key(v.z) >> 21u], 1u, memory_order_relaxed);
        atomic_fetch_add_explicit(&my_hist[block_topk_bits_to_key(v.w) >> 21u], 1u, memory_order_relaxed);
    }
    for (uint g = vec_end + tid; g < avail; g += 256u) {
        const uint k = block_topk_bits_to_key(sc_bits[g]);
        atomic_fetch_add_explicit(&my_hist[k >> 21u], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint c_arr[8];
    uint t_sum = 0u;
    const uint rev_base = tid * 8u;
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        const uint idx_b = 2047u - (rev_base + j);
        const uint c = atomic_load_explicit(&hist11[idx_b], memory_order_relaxed)
            + atomic_load_explicit(&hist11_alt[idx_b], memory_order_relaxed);
        c_arr[j] = c;
        t_sum += c;
    }
    const uint sg_ex = simd_prefix_exclusive_sum(t_sum);
    if (lane == 31u) {
        red_a[sg] = int(sg_ex + t_sum);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sg_base = 0u;
    for (uint w = 0u; w < sg; ++w) {
        sg_base += uint(red_a[w]);
    }
    const uint t_base = sg_base + sg_ex;
    uint rem = p.topk_blocks;
    if (t_base < rem && t_base + t_sum >= rem) {
        uint acc = t_base;
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            const uint next = acc + c_arr[j];
            if (acc < rem && next >= rem) {
                s_meta[0] = 2047u - (rev_base + j);
                s_meta[1] = acc;
                s_meta[2] = c_arr[j];
                break;
            }
            acc = next;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint chosen_hi = s_meta[0];
    const uint hi_cnt = s_meta[2];
    uint prefix = chosen_hi << 21u;
    rem -= s_meta[1];

    if (hi_cnt <= 2048u && p.topk_blocks <= 1024u) {
        // 2-pass zero-per-tile-barrier fast path:
        // Pass 1 collects guaranteed winners (`hi > chosen_hi`) directly into `out_buf`
        // and the single surviving bucket (`hi == chosen_hi`) into `(surv, hist11)` in
        // one coalesced DRAM scan, then resolves the remaining 21 bits and ascending
        // output order purely in threadgroup SRAM (eliminating the 3rd DRAM scan and
        // ~200 per-tile barriers at 100K context).
        if (tid == 0u) {
            atomic_store_explicit(&surv_count, 0u, memory_order_relaxed);
            atomic_store_explicit(&out_count, 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint g = tid * 4u; g < vec_end; g += 1024u) {
            const uint4 v = *reinterpret_cast<device const packed_uint4*>(sc_bits + g);
            const uint ks[4] = {
                block_topk_bits_to_key(v.x),
                block_topk_bits_to_key(v.y),
                block_topk_bits_to_key(v.z),
                block_topk_bits_to_key(v.w)
            };
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const uint k = ks[j];
                const uint hi = k >> 21u;
                if (hi > chosen_hi) {
                    const uint pos =
                        atomic_fetch_add_explicit(&out_count, 1u, memory_order_relaxed);
                    if (pos < 1024u) {
                        out_buf[pos] = g + j;
                    }
                } else if (hi == chosen_hi) {
                    const uint idx =
                        atomic_fetch_add_explicit(&surv_count, 1u, memory_order_relaxed);
                    if (idx < 2048u) {
                        surv[idx] = k;
                        atomic_store_explicit(&hist11[idx], g + j, memory_order_relaxed);
                    }
                }
            }
        }
        for (uint g = vec_end + tid; g < avail; g += 256u) {
            const uint k = block_topk_bits_to_key(sc_bits[g]);
            const uint hi = k >> 21u;
            if (hi > chosen_hi) {
                const uint pos = atomic_fetch_add_explicit(&out_count, 1u, memory_order_relaxed);
                if (pos < 1024u) {
                    out_buf[pos] = g;
                }
            } else if (hi == chosen_hi) {
                const uint idx = atomic_fetch_add_explicit(&surv_count, 1u, memory_order_relaxed);
                if (idx < 2048u) {
                    surv[idx] = k;
                    atomic_store_explicit(&hist11[idx], g, memory_order_relaxed);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint n_surv = min(atomic_load_explicit(&surv_count, memory_order_relaxed), 2048u);
        for (uint pass = 0u; pass < 3u; ++pass) {
            const uint shift = (2u - pass) * 7u;
            const uint mask = ~0u << (shift + 7u);
            if (tid < 128u) {
                atomic_store_explicit(&hist7[tid], 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint i = tid; i < n_surv; i += 256u) {
                const uint k = surv[i];
                if ((k & mask) == prefix) {
                    atomic_fetch_add_explicit(
                        &hist7[(k >> shift) & 127u], 1u, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint c0 =
                (tid < 128u) ? atomic_load_explicit(&hist7[127u - tid], memory_order_relaxed) : 0u;
            const uint sg_inc = simd_prefix_inclusive_sum(c0);
            if (lane == 31u) {
                red_a[sg] = int(sg_inc);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid < 128u) {
                uint b0 = 0u;
                for (uint w = 0u; w < sg; ++w) {
                    b0 += uint(red_a[w]);
                }
                const uint cum = b0 + sg_inc;
                const uint prev = cum - c0;
                if (prev < rem && cum >= rem) {
                    s_meta[0] = 127u - tid;
                    s_meta[1] = prev;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            prefix |= (s_meta[0] << shift);
            rem -= s_meta[1];
        }

        thr = prefix;
        n_eq_need = rem;

        // Append strictly-greater survivors into `out_buf` and count exact ties (`k == thr`).
        if (tid == 0u) {
            atomic_store_explicit(&surv_count, 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = tid; i < n_surv; i += 256u) {
            const uint k = surv[i];
            const uint g = atomic_load_explicit(&hist11[i], memory_order_relaxed);
            if (k > thr) {
                const uint pos = atomic_fetch_add_explicit(&out_count, 1u, memory_order_relaxed);
                if (pos < 1024u) {
                    out_buf[pos] = g;
                }
                surv[i] = 0xFFFFFFFFu;
            } else if (k == thr) {
                atomic_fetch_add_explicit(&surv_count, 1u, memory_order_relaxed);
                surv[i] = g;
            } else {
                surv[i] = 0xFFFFFFFFu;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint eq_total = atomic_load_explicit(&surv_count, memory_order_relaxed);
        if (eq_total <= n_eq_need) {
            // Fast path (99.9%+ of continuous float scores): all `k == thr` ties fit.
            for (uint i = tid; i < n_surv; i += 256u) {
                const uint g = surv[i];
                if (g != 0xFFFFFFFFu) {
                    const uint pos =
                        atomic_fetch_add_explicit(&out_count, 1u, memory_order_relaxed);
                    if (pos < 1024u) {
                        out_buf[pos] = g;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else if (n_eq_need > 0u) {
            // Exact lowest-index tie-breaking: SIMD-register bitonic sort `surv[0..n_surv_pad]`.
            uint n_surv_pad = 32u;
            while (n_surv_pad < n_surv) {
                n_surv_pad <<= 1u;
            }
            for (uint i = n_surv + tid; i < n_surv_pad; i += 256u) {
                surv[i] = 0xFFFFFFFFu;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            block_topk_bitonic_sort_u32(surv, n_surv_pad, tid, sg, lane);

            const uint base_pos = atomic_load_explicit(&out_count, memory_order_relaxed);
            for (uint i = tid; i < n_eq_need; i += 256u) {
                const uint pos = base_pos + i;
                if (pos < p.topk_blocks) {
                    out_buf[pos] = surv[i];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Sort `out_buf[0..p.topk_blocks]` ascending via SIMD-register bitonic sort and write `dst`.
        uint n_pad = 32u;
        while (n_pad < p.topk_blocks) {
            n_pad <<= 1u;
        }
        for (uint i = p.topk_blocks + tid; i < n_pad; i += 256u) {
            out_buf[i] = 0xFFFFFFFFu;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        block_topk_bitonic_sort_u32(out_buf, n_pad, tid, sg, lane);

        for (uint i = tid; i < p.topk_blocks; i += 256u) {
            dst[i] = int(out_buf[i]);
        }
        return;
    }

    if (hi_cnt <= 2048u) {
        if (tid == 0u) {
            atomic_store_explicit(&surv_count, 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint g = tid; g < avail; g += 256u) {
            const uint k = block_topk_bits_to_key(sc_bits[g]);
            if ((k >> 21u) == chosen_hi) {
                const uint idx = atomic_fetch_add_explicit(&surv_count, 1u, memory_order_relaxed);
                if (idx < 2048u) {
                    surv[idx] = k;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint n_surv = min(atomic_load_explicit(&surv_count, memory_order_relaxed), 2048u);
        for (uint pass = 0u; pass < 3u; ++pass) {
            const uint shift = (2u - pass) * 7u;
            const uint mask = ~0u << (shift + 7u);
            if (tid < 128u) {
                atomic_store_explicit(&hist11[tid], 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint i = tid; i < n_surv; i += 256u) {
                const uint k = surv[i];
                if ((k & mask) == prefix) {
                    atomic_fetch_add_explicit(
                        &hist11[(k >> shift) & 127u], 1u, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint c0 =
                (tid < 128u) ? atomic_load_explicit(&hist11[127u - tid], memory_order_relaxed) : 0u;
            const uint sg_inc = simd_prefix_inclusive_sum(c0);
            if (lane == 31u) {
                red_a[sg] = int(sg_inc);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid < 128u) {
                uint b0 = 0u;
                for (uint w = 0u; w < sg; ++w) {
                    b0 += uint(red_a[w]);
                }
                const uint cum = b0 + sg_inc;
                const uint prev = cum - c0;
                if (prev < rem && cum >= rem) {
                    s_meta[0] = 127u - tid;
                    s_meta[1] = prev;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            prefix |= (s_meta[0] << shift);
            rem -= s_meta[1];
        }
    } else {
        // Rare degenerate bucket (`> 2048` identical top-11-bit scores): 3x7-bit DRAM fallback.
        for (uint pass = 0u; pass < 3u; ++pass) {
            const uint shift = (2u - pass) * 7u;
            const uint mask = ~0u << (shift + 7u);
            if (tid < 128u) {
                atomic_store_explicit(&hist11[tid], 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint g = tid; g < avail; g += 256u) {
                const uint k = block_topk_bits_to_key(sc_bits[g]);
                if ((k & mask) == prefix) {
                    atomic_fetch_add_explicit(
                        &hist11[(k >> shift) & 127u], 1u, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint c0 =
                (tid < 128u) ? atomic_load_explicit(&hist11[127u - tid], memory_order_relaxed) : 0u;
            const uint sg_inc = simd_prefix_inclusive_sum(c0);
            if (lane == 31u) {
                red_a[sg] = int(sg_inc);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid < 128u) {
                uint b0 = 0u;
                for (uint w = 0u; w < sg; ++w) {
                    b0 += uint(red_a[w]);
                }
                const uint cum = b0 + sg_inc;
                const uint prev = cum - c0;
                if (prev < rem && cum >= rem) {
                    s_meta[0] = 127u - tid;
                    s_meta[1] = prev;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            prefix |= (s_meta[0] << shift);
            rem -= s_meta[1];
        }
    }

    thr = prefix;
    n_eq_need = rem;

    // Single 100%-coalesced streaming scatter in ascending 256-block tiles.
    uint total_eq_seen = 0u;
    uint total_out_written = 0u;
    for (uint base = 0u; base < avail; base += 256u) {
        const uint g = base + tid;
        const bool valid = (g < avail);
        const uint k = valid ? block_topk_bits_to_key(sc_bits[g]) : 0u;
        const uint is_gt = (valid && k > thr) ? 1u : 0u;
        const uint is_eq = (valid && k == thr) ? 1u : 0u;

        const uint sg_ex_eq = simd_prefix_exclusive_sum(is_eq);
        if (lane == 31u) {
            red_a[sg] = int(sg_ex_eq + is_eq);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint eq_b = 0u;
        uint tile_eq_total = 0u;
        #pragma unroll
        for (uint w = 0u; w < 8u; ++w) {
            const uint v = uint(red_a[w]);
            if (w < sg) {
                eq_b += v;
            }
            tile_eq_total += v;
        }
        const uint eq_rank = total_eq_seen + eq_b + sg_ex_eq;
        const uint take = (is_gt != 0u || (is_eq != 0u && eq_rank < n_eq_need)) ? 1u : 0u;

        const uint sg_ex_tk = simd_prefix_exclusive_sum(take);
        if (lane == 31u) {
            red_b[sg] = int(sg_ex_tk + take);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint tk_b = 0u;
        uint tile_tk_total = 0u;
        #pragma unroll
        for (uint w = 0u; w < 8u; ++w) {
            const uint v = uint(red_b[w]);
            if (w < sg) {
                tk_b += v;
            }
            tile_tk_total += v;
        }
        const uint out_pos = total_out_written + tk_b + sg_ex_tk;
        if (take != 0u && out_pos < p.topk_blocks) {
            dst[out_pos] = int(g);
        }
        total_eq_seen += tile_eq_total;
        total_out_written += tile_tk_total;
        if (total_out_written >= p.topk_blocks) {
            break;
        }
    }
}

kernel void block_indexer_topk_i32(
    device const float* scores [[buffer(0)]],
    device int* block_indices [[buffer(1)]],
    device int* query_ends [[buffer(2)]],
    constant BlockIndexerTopkParams& p [[buffer(3)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint hist11[2048];
    threadgroup atomic_uint hist11_alt[2048];
    threadgroup uint surv[2048];
    threadgroup uint out_buf[1024];
    threadgroup atomic_uint hist7[128];
    threadgroup atomic_uint surv_count;
    threadgroup atomic_uint out_count;
    threadgroup int red_a[8];
    threadgroup int red_b[8];
    threadgroup uint s_meta[3];
    block_indexer_topk_i32_core(
        scores, block_indices, query_ends, p, p.num_blocks, p.topk_blocks, t, tid,
        hist11, hist11_alt, surv, out_buf, hist7, surv_count, out_count, red_a, red_b, s_meta);
}

struct BlockIndexerTopkLaneDesc {
    uint row_offset;
    uint tokens;
    uint num_blocks;
    uint topk_blocks;
    uint query_offset;
    uint flags;
};

struct BlockIndexerTopkBatched8Params {
    uint num_lanes;
    uint block_size;
    uint score_stride;
    uint topk_stride;
    BlockIndexerTopkLaneDesc lanes[8];
};

// Multi-lane (up to 8 concurrent lanes) GPU top-K causal block selection.
// Grid: `(max_lane_tokens, num_lanes, 1)`, threadgroup: `(256, 1, 1)`.
kernel void block_indexer_topk_batched8(
    device const float* scores [[buffer(0)]],
    device int* block_indices [[buffer(1)]],
    device int* query_ends [[buffer(2)]],
    constant BlockIndexerTopkBatched8Params& bp [[buffer(3)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint hist11[2048];
    threadgroup atomic_uint hist11_alt[2048];
    threadgroup uint surv[2048];
    threadgroup uint out_buf[1024];
    threadgroup atomic_uint hist7[128];
    threadgroup atomic_uint surv_count;
    threadgroup atomic_uint out_count;
    threadgroup int red_a[8];
    threadgroup int red_b[8];
    threadgroup uint s_meta[3];

    const uint lane = tg_pos.y;
    const uint t = tg_pos.x;
    if (lane >= bp.num_lanes || lane >= 8u) {
        return;
    }
    const BlockIndexerTopkLaneDesc ld = bp.lanes[lane];
    if (t >= ld.tokens) {
        return;
    }
    BlockIndexerTopkParams lp;
    lp.tokens = ld.tokens;
    lp.num_blocks = ld.num_blocks;
    lp.topk_blocks = ld.topk_blocks;
    lp.block_size = bp.block_size;
    lp.query_offset = ld.query_offset;
    lp.flags = ld.flags;
    block_indexer_topk_i32_core(
        scores + ulong(ld.row_offset) * ulong(bp.score_stride),
        block_indices + ulong(ld.row_offset) * ulong(bp.topk_stride),
        query_ends + ulong(ld.row_offset),
        lp, bp.score_stride, bp.topk_stride, t, tid,
        hist11, hist11_alt, surv, out_buf, hist7, surv_count, out_count, red_a, red_b, s_meta);
}

// ============================================================================
// Direct FP32 / BF16 / Block-32 Int8 KV load helpers for block-sparse GQA
// ============================================================================

inline float block_bf16_bits_to_f32(ushort bits) {
    return as_type<float>(uint(bits) << 16);
}

template <uint FMT>
inline void block_kv_load_8(
    device const uchar* cache,
    ulong row_byte,
    uint scales_off,
    uint kv_head,
    uint head_dim,
    uint lane,
    thread float4& out0,
    thread float4& out1) {
    const uint d0 = lane * 8u;
    if (FMT == BLOCK_KV_FMT_FP32) {
        device const float4* src = reinterpret_cast<device const float4*>(
            cache + row_byte + ulong(kv_head * head_dim + d0) * 4ul);
        out0 = src[0];
        out1 = src[1];
    } else if (FMT == BLOCK_KV_FMT_BF16) {
        const uint4 raw = *reinterpret_cast<device const uint4*>(
            cache + row_byte + ulong(kv_head * head_dim + d0) * 2ul);
        out0 = float4(as_type<bfloat4>(raw.xy));
        out1 = float4(as_type<bfloat4>(raw.zw));
    } else {
        const uint scale_idx = (kv_head * head_dim + d0) >> 5u;
        const ushort sbits =
            reinterpret_cast<device const ushort*>(cache + row_byte + ulong(scales_off))[scale_idx];
        const float sc = block_bf16_bits_to_f32(sbits);
        const uint2 raw = *reinterpret_cast<device const uint2*>(
            cache + row_byte + ulong(kv_head * head_dim + d0));
        out0 = float4(as_type<char4>(raw.x)) * sc;
        out1 = float4(as_type<char4>(raw.y)) * sc;
    }
}

template <uint FMT>
inline float4 block_kv_load_4(
    device const uchar* cache,
    ulong row_byte,
    uint scales_off,
    uint kv_head,
    uint head_dim,
    uint lane) {
    const uint d0 = lane * 4u;
    if (FMT == BLOCK_KV_FMT_FP32) {
        return *reinterpret_cast<device const float4*>(
            cache + row_byte + ulong(kv_head * head_dim + d0) * 4ul);
    } else if (FMT == BLOCK_KV_FMT_BF16) {
        const bfloat4 raw = *reinterpret_cast<device const bfloat4*>(
            cache + row_byte + ulong(kv_head * head_dim + d0) * 2ul);
        return float4(raw);
    } else {
        const uint scale_idx = (kv_head * head_dim + d0) >> 5u;
        const ushort sbits =
            reinterpret_cast<device const ushort*>(cache + row_byte + ulong(scales_off))[scale_idx];
        const float sc = block_bf16_bits_to_f32(sbits);
        const char4 raw = *reinterpret_cast<device const char4*>(
            cache + row_byte + ulong(kv_head * head_dim + d0));
        return float4(raw) * sc;
    }
}

template <uint FMT>
inline float block_kv_load_1(
    device const uchar* cache,
    ulong row_byte,
    uint scales_off,
    uint kv_head,
    uint head_dim,
    uint d) {
    const uint elem = kv_head * head_dim + d;
    if (FMT == BLOCK_KV_FMT_FP32) {
        return reinterpret_cast<device const float*>(cache + row_byte)[elem];
    } else if (FMT == BLOCK_KV_FMT_BF16) {
        const ushort bits = reinterpret_cast<device const ushort*>(cache + row_byte)[elem];
        return block_bf16_bits_to_f32(bits);
    } else {
        const ushort sbits =
            reinterpret_cast<device const ushort*>(cache + row_byte + ulong(scales_off))[elem >> 5u];
        const float sc = block_bf16_bits_to_f32(sbits);
        const char q = reinterpret_cast<device const char*>(cache + row_byte)[elem];
        return float(q) * sc;
    }
}

// ============================================================================
// High-throughput GQA-shared Split-KV block-sparse attention
// (`block_sparse_gqa_split_{fp32,bf16,int8}` + `block_sparse_gqa_split_combine`)
//
// - Direct KV reads in FP32, BF16, or block-32 Int8 (zero full-sequence decode).
// - Up to 8 Q heads belonging to the same KV head run in lockstep inside one
//   threadgroup (`min(gqa, 8)` simdgroups), broadcasting L1-cached K/V reads
//   with `0 B` TG SRAM and `0` barriers inside the KV loop.
// - Compile-time `HD = 256` (`float4 q0/q1, o0/o1`) and `HD = 128` (`float4 q0, o0`)
//   paths eliminate all AGX stack `alloca` spills; block-4 tiled `exp2` online
//   softmax cuts exp/rescale instructions by 4x.
// - When `splits == 1`, writes final normalized output directly to `out`.
//   When `splits > 1`, writes unnormalized `o` to `partial` and base-2
//   `(max_score, sum_exp)` to `meta` for `block_sparse_gqa_split_combine`.
// ============================================================================

struct BlockSparseGqaTreeParams {
    BlockSparseGqaSplitParams base;
    uint tree_base;
    uint anc_masks[16];
};

template <uint FMT, bool IS_TREE = false>
inline void block_sparse_gqa_split_core(
    device const float* q,
    device const uchar* k_cache,
    device const uchar* v_cache,
    device const int* block_indices,
    device const int* query_ends,
    device float* out_or_partial,
    device float* meta,
    constant BlockSparseGqaSplitParams& p,
    uint tree_base,
    uint anc_mask,
    uint2 tg_pos,
    uint simd_gid,
    uint simd_lid) {
    const uint gqa = p.num_q_heads / p.num_kv_heads;
    const uint q_groups = (gqa + 7u) >> 3u;
    const uint kv_head = tg_pos.x / q_groups;
    const uint qg = tg_pos.x % q_groups;
    const uint local_q = qg * 8u + simd_gid;
    const uint t = tg_pos.y / p.splits;
    const uint split = tg_pos.y % p.splits;

    if (kv_head >= p.num_kv_heads || local_q >= gqa || t >= p.tokens || split >= p.splits) {
        return;
    }

    const uint q_head = kv_head * gqa + local_q;
    const int query_end = query_ends[t];
    const int valid_end = min(query_end, int(p.cache_len));
    const uint blk_start = split * p.blocks_per_split;
    const uint blk_end = min(p.topk_blocks, blk_start + p.blocks_per_split);
    const bool has_tail = (split + 1u == p.splits);

    const ulong q_base = (ulong(t) * ulong(p.num_q_heads) + ulong(q_head)) * ulong(p.head_dim);
    const ulong dst_slot = (ulong(split) * ulong(p.tokens) + ulong(t)) * ulong(p.num_q_heads)
        + ulong(q_head);
    const ulong out_base = (p.splits == 1u)
        ? q_base
        : (dst_slot * ulong(p.head_dim));
    const float scale_log2 = p.scale * BLOCK_SPARSE_LOG2E;
    device const int* tok_blocks = block_indices + ulong(t) * ulong(p.topk_blocks);
    const ulong row_stride = ulong(p.kv_row_bytes);

    // Fast path 1: compile-time `head_dim == 256` (zero `alloca`, 128-bit coalesced loads).
    if (p.head_dim == 256u) {
        device const float4* q4_ptr = reinterpret_cast<device const float4*>(q + q_base + ulong(simd_lid) * 8ul);
        const float4 q0 = q4_ptr[0] * scale_log2;
        const float4 q1 = q4_ptr[1] * scale_log2;
        float4 o0 = float4(0.0f);
        float4 o1 = float4(0.0f);
        float max_score = -INFINITY;
        float sum_exp = 0.0f;

        if (p.block_size == 4u) {
            for (uint slot = blk_start; slot < blk_end; ++slot) {
                const int blk = tok_blocks[slot];
                if (blk < 0) {
                    continue;
                }
                const int base_pos = blk * 4;
                if (base_pos >= 0 && base_pos + 4 <= valid_end) {
                    float4 k0, k1;
                    block_kv_load_8<FMT>(k_cache, ulong(base_pos + 0) * row_stride, p.kv_scales_offset, kv_head, 256u, simd_lid, k0, k1);
                    const float s0 = simd_sum(dot(q0, k0) + dot(q1, k1));
                    block_kv_load_8<FMT>(k_cache, ulong(base_pos + 1) * row_stride, p.kv_scales_offset, kv_head, 256u, simd_lid, k0, k1);
                    const float s1 = simd_sum(dot(q0, k0) + dot(q1, k1));
                    block_kv_load_8<FMT>(k_cache, ulong(base_pos + 2) * row_stride, p.kv_scales_offset, kv_head, 256u, simd_lid, k0, k1);
                    const float s2 = simd_sum(dot(q0, k0) + dot(q1, k1));
                    block_kv_load_8<FMT>(k_cache, ulong(base_pos + 3) * row_stride, p.kv_scales_offset, kv_head, 256u, simd_lid, k0, k1);
                    const float s3 = simd_sum(dot(q0, k0) + dot(q1, k1));

                    const float blk_max = max(max(s0, s1), max(s2, s3));
                    const float new_max = max(max_score, blk_max);
                    const float factor = (max_score == -INFINITY) ? 0.0f : exp2(max_score - new_max);
                    const float w0 = exp2(s0 - new_max);
                    const float w1 = exp2(s1 - new_max);
                    const float w2 = exp2(s2 - new_max);
                    const float w3 = exp2(s3 - new_max);
                    max_score = new_max;
                    sum_exp = sum_exp * factor + (w0 + w1 + w2 + w3);
                    o0 *= factor;
                    o1 *= factor;

                    float4 v0, v1;
                    block_kv_load_8<FMT>(v_cache, ulong(base_pos + 0) * row_stride, p.kv_scales_offset, kv_head, 256u, simd_lid, v0, v1);
                    o0 = fma(w0, v0, o0);
                    o1 = fma(w0, v1, o1);
                    block_kv_load_8<FMT>(v_cache, ulong(base_pos + 1) * row_stride, p.kv_scales_offset, kv_head, 256u, simd_lid, v0, v1);
                    o0 = fma(w1, v0, o0);
                    o1 = fma(w1, v1, o1);
                    block_kv_load_8<FMT>(v_cache, ulong(base_pos + 2) * row_stride, p.kv_scales_offset, kv_head, 256u, simd_lid, v0, v1);
                    o0 = fma(w2, v0, o0);
                    o1 = fma(w2, v1, o1);
                    block_kv_load_8<FMT>(v_cache, ulong(base_pos + 3) * row_stride, p.kv_scales_offset, kv_head, 256u, simd_lid, v0, v1);
                    o0 = fma(w3, v0, o0);
                    o1 = fma(w3, v1, o1);
                } else {
                    for (int off = 0; off < 4; ++off) {
                        const int kp = base_pos + off;
                        if (kp < 0 || kp >= valid_end) continue;
                        float4 k0, k1, v0, v1;
                        block_kv_load_8<FMT>(k_cache, ulong(kp) * row_stride, p.kv_scales_offset, kv_head, 256u, simd_lid, k0, k1);
                        const float s = simd_sum(dot(q0, k0) + dot(q1, k1));
                        const float new_max = max(max_score, s);
                        const float factor = (max_score == -INFINITY) ? 0.0f : exp2(max_score - new_max);
                        const float w = exp2(s - new_max);
                        max_score = new_max;
                        sum_exp = sum_exp * factor + w;
                        block_kv_load_8<FMT>(v_cache, ulong(kp) * row_stride, p.kv_scales_offset, kv_head, 256u, simd_lid, v0, v1);
                        o0 = fma(w, v0, o0 * factor);
                        o1 = fma(w, v1, o1 * factor);
                    }
                }
            }
        } else {
            for (uint slot = blk_start; slot < blk_end; ++slot) {
                const int blk = tok_blocks[slot];
                if (blk < 0) continue;
                const int base_pos = blk * int(p.block_size);
                for (int off = 0; off < int(p.block_size); ++off) {
                    const int kp = base_pos + off;
                    if (kp < 0 || kp >= valid_end) continue;
                    float4 k0, k1, v0, v1;
                    block_kv_load_8<FMT>(k_cache, ulong(kp) * row_stride, p.kv_scales_offset, kv_head, 256u, simd_lid, k0, k1);
                    const float s = simd_sum(dot(q0, k0) + dot(q1, k1));
                    const float new_max = max(max_score, s);
                    const float factor = (max_score == -INFINITY) ? 0.0f : exp2(max_score - new_max);
                    const float w = exp2(s - new_max);
                    max_score = new_max;
                    sum_exp = sum_exp * factor + w;
                    block_kv_load_8<FMT>(v_cache, ulong(kp) * row_stride, p.kv_scales_offset, kv_head, 256u, simd_lid, v0, v1);
                    o0 = fma(w, v0, o0 * factor);
                    o1 = fma(w, v1, o1 * factor);
                }
            }
        }

        if (has_tail) {
            const int bs = int(p.block_size);
            const int tail_start = IS_TREE ? ((int(tree_base) / bs) * bs) : ((query_end / bs) * bs);
            for (int kp = tail_start; kp < valid_end; ++kp) {
                if constexpr (IS_TREE) {
                    if (kp >= int(tree_base)) {
                        const uint rel = uint(kp) - tree_base;
                        if (rel >= 16u || ((anc_mask >> rel) & 1u) == 0u) {
                            continue;
                        }
                    }
                }
                float4 k0, k1, v0, v1;
                block_kv_load_8<FMT>(k_cache, ulong(kp) * row_stride, p.kv_scales_offset, kv_head, 256u, simd_lid, k0, k1);
                const float s = simd_sum(dot(q0, k0) + dot(q1, k1));
                const float new_max = max(max_score, s);
                const float factor = (max_score == -INFINITY) ? 0.0f : exp2(max_score - new_max);
                const float w = exp2(s - new_max);
                max_score = new_max;
                sum_exp = sum_exp * factor + w;
                block_kv_load_8<FMT>(v_cache, ulong(kp) * row_stride, p.kv_scales_offset, kv_head, 256u, simd_lid, v0, v1);
                o0 = fma(w, v0, o0 * factor);
                o1 = fma(w, v1, o1 * factor);
            }
        }

        device float4* dst4 = reinterpret_cast<device float4*>(
            out_or_partial + out_base + ulong(simd_lid) * 8ul);
        if (p.splits == 1u) {
            const float inv = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
            dst4[0] = o0 * inv;
            dst4[1] = o1 * inv;
        } else {
            dst4[0] = o0;
            dst4[1] = o1;
            if (simd_lid == 0u) {
                *reinterpret_cast<device float2*>(meta + dst_slot * 2ul) =
                    float2(max_score, sum_exp);
            }
        }
        return;
    }

    // Fast path 2: compile-time `head_dim == 128` (zero `alloca`, coalesced `float4` loads).
    if (p.head_dim == 128u) {
        const float4 q0 = *reinterpret_cast<device const float4*>(
            q + q_base + ulong(simd_lid) * 4ul) * scale_log2;
        float4 o0 = float4(0.0f);
        float max_score = -INFINITY;
        float sum_exp = 0.0f;

        if (p.block_size == 4u) {
            for (uint slot = blk_start; slot < blk_end; ++slot) {
                const int blk = tok_blocks[slot];
                if (blk < 0) continue;
                const int base_pos = blk * 4;
                if (base_pos >= 0 && base_pos + 4 <= valid_end) {
                    const float s0 = simd_sum(dot(q0, block_kv_load_4<FMT>(k_cache, ulong(base_pos + 0) * row_stride, p.kv_scales_offset, kv_head, 128u, simd_lid)));
                    const float s1 = simd_sum(dot(q0, block_kv_load_4<FMT>(k_cache, ulong(base_pos + 1) * row_stride, p.kv_scales_offset, kv_head, 128u, simd_lid)));
                    const float s2 = simd_sum(dot(q0, block_kv_load_4<FMT>(k_cache, ulong(base_pos + 2) * row_stride, p.kv_scales_offset, kv_head, 128u, simd_lid)));
                    const float s3 = simd_sum(dot(q0, block_kv_load_4<FMT>(k_cache, ulong(base_pos + 3) * row_stride, p.kv_scales_offset, kv_head, 128u, simd_lid)));

                    const float blk_max = max(max(s0, s1), max(s2, s3));
                    const float new_max = max(max_score, blk_max);
                    const float factor = (max_score == -INFINITY) ? 0.0f : exp2(max_score - new_max);
                    const float w0 = exp2(s0 - new_max);
                    const float w1 = exp2(s1 - new_max);
                    const float w2 = exp2(s2 - new_max);
                    const float w3 = exp2(s3 - new_max);
                    max_score = new_max;
                    sum_exp = sum_exp * factor + (w0 + w1 + w2 + w3);
                    o0 *= factor;

                    o0 = fma(w0, block_kv_load_4<FMT>(v_cache, ulong(base_pos + 0) * row_stride, p.kv_scales_offset, kv_head, 128u, simd_lid), o0);
                    o0 = fma(w1, block_kv_load_4<FMT>(v_cache, ulong(base_pos + 1) * row_stride, p.kv_scales_offset, kv_head, 128u, simd_lid), o0);
                    o0 = fma(w2, block_kv_load_4<FMT>(v_cache, ulong(base_pos + 2) * row_stride, p.kv_scales_offset, kv_head, 128u, simd_lid), o0);
                    o0 = fma(w3, block_kv_load_4<FMT>(v_cache, ulong(base_pos + 3) * row_stride, p.kv_scales_offset, kv_head, 128u, simd_lid), o0);
                } else {
                    for (int off = 0; off < 4; ++off) {
                        const int kp = base_pos + off;
                        if (kp < 0 || kp >= valid_end) continue;
                        const float s = simd_sum(dot(q0, block_kv_load_4<FMT>(k_cache, ulong(kp) * row_stride, p.kv_scales_offset, kv_head, 128u, simd_lid)));
                        const float new_max = max(max_score, s);
                        const float factor = (max_score == -INFINITY) ? 0.0f : exp2(max_score - new_max);
                        const float w = exp2(s - new_max);
                        max_score = new_max;
                        sum_exp = sum_exp * factor + w;
                        o0 = fma(w, block_kv_load_4<FMT>(v_cache, ulong(kp) * row_stride, p.kv_scales_offset, kv_head, 128u, simd_lid), o0 * factor);
                    }
                }
            }
        } else {
            for (uint slot = blk_start; slot < blk_end; ++slot) {
                const int blk = tok_blocks[slot];
                if (blk < 0) continue;
                const int base_pos = blk * int(p.block_size);
                for (int off = 0; off < int(p.block_size); ++off) {
                    const int kp = base_pos + off;
                    if (kp < 0 || kp >= valid_end) continue;
                    const float s = simd_sum(dot(q0, block_kv_load_4<FMT>(k_cache, ulong(kp) * row_stride, p.kv_scales_offset, kv_head, 128u, simd_lid)));
                    const float new_max = max(max_score, s);
                    const float factor = (max_score == -INFINITY) ? 0.0f : exp2(max_score - new_max);
                    const float w = exp2(s - new_max);
                    max_score = new_max;
                    sum_exp = sum_exp * factor + w;
                    o0 = fma(w, block_kv_load_4<FMT>(v_cache, ulong(kp) * row_stride, p.kv_scales_offset, kv_head, 128u, simd_lid), o0 * factor);
                }
            }
        }

        if (has_tail) {
            const int bs = int(p.block_size);
            const int tail_start = IS_TREE ? ((int(tree_base) / bs) * bs) : ((query_end / bs) * bs);
            for (int kp = tail_start; kp < valid_end; ++kp) {
                if constexpr (IS_TREE) {
                    if (kp >= int(tree_base)) {
                        const uint rel = uint(kp) - tree_base;
                        if (rel >= 16u || ((anc_mask >> rel) & 1u) == 0u) {
                            continue;
                        }
                    }
                }
                const float s = simd_sum(dot(q0, block_kv_load_4<FMT>(k_cache, ulong(kp) * row_stride, p.kv_scales_offset, kv_head, 128u, simd_lid)));
                const float new_max = max(max_score, s);
                const float factor = (max_score == -INFINITY) ? 0.0f : exp2(max_score - new_max);
                const float w = exp2(s - new_max);
                max_score = new_max;
                sum_exp = sum_exp * factor + w;
                o0 = fma(w, block_kv_load_4<FMT>(v_cache, ulong(kp) * row_stride, p.kv_scales_offset, kv_head, 128u, simd_lid), o0 * factor);
            }
        }

        device float4* dst4 = reinterpret_cast<device float4*>(
            out_or_partial + out_base + ulong(simd_lid) * 4ul);
        if (p.splits == 1u) {
            const float inv = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
            dst4[0] = o0 * inv;
        } else {
            dst4[0] = o0;
            if (simd_lid == 0u) {
                *reinterpret_cast<device float2*>(meta + dst_slot * 2ul) =
                    float2(max_score, sum_exp);
            }
        }
        return;
    }

    // Generic fallback for arbitrary `head_dim` (multiple of 32, <= 256, e.g. 32/64/96/192).
    // Uses named `float4` registers (`q0/q1`, `o0/o1`) so AGX allocates zero private stack.
    const uint per_lane = p.head_dim / 32u;
    if (per_lane == 0u || per_lane > BLOCK_SPARSE_MAX_PER_LANE) {
        return;
    }
    const uint d_base = simd_lid * per_lane;
    float4 q0 = float4(0.0f);
    float4 q1 = float4(0.0f);
    if (per_lane > 0u) q0.x = q[q_base + ulong(d_base + 0u)] * scale_log2;
    if (per_lane > 1u) q0.y = q[q_base + ulong(d_base + 1u)] * scale_log2;
    if (per_lane > 2u) q0.z = q[q_base + ulong(d_base + 2u)] * scale_log2;
    if (per_lane > 3u) q0.w = q[q_base + ulong(d_base + 3u)] * scale_log2;
    if (per_lane > 4u) q1.x = q[q_base + ulong(d_base + 4u)] * scale_log2;
    if (per_lane > 5u) q1.y = q[q_base + ulong(d_base + 5u)] * scale_log2;
    if (per_lane > 6u) q1.z = q[q_base + ulong(d_base + 6u)] * scale_log2;
    if (per_lane > 7u) q1.w = q[q_base + ulong(d_base + 7u)] * scale_log2;

    float4 o0 = float4(0.0f);
    float4 o1 = float4(0.0f);
    float max_score = -INFINITY;
    float sum_exp = 0.0f;

    for (uint slot = blk_start; slot < blk_end; ++slot) {
        const int blk = tok_blocks[slot];
        if (blk < 0) continue;
        const int base_pos = blk * int(p.block_size);
        for (int off = 0; off < int(p.block_size); ++off) {
            const int kp = base_pos + off;
            if (kp < 0 || kp >= valid_end) continue;
            const ulong rb = ulong(kp) * row_stride;
            float s = 0.0f;
            if (per_lane > 0u) s = fma(q0.x, block_kv_load_1<FMT>(k_cache, rb, p.kv_scales_offset, kv_head, p.head_dim, d_base + 0u), s);
            if (per_lane > 1u) s = fma(q0.y, block_kv_load_1<FMT>(k_cache, rb, p.kv_scales_offset, kv_head, p.head_dim, d_base + 1u), s);
            if (per_lane > 2u) s = fma(q0.z, block_kv_load_1<FMT>(k_cache, rb, p.kv_scales_offset, kv_head, p.head_dim, d_base + 2u), s);
            if (per_lane > 3u) s = fma(q0.w, block_kv_load_1<FMT>(k_cache, rb, p.kv_scales_offset, kv_head, p.head_dim, d_base + 3u), s);
            if (per_lane > 4u) s = fma(q1.x, block_kv_load_1<FMT>(k_cache, rb, p.kv_scales_offset, kv_head, p.head_dim, d_base + 4u), s);
            if (per_lane > 5u) s = fma(q1.y, block_kv_load_1<FMT>(k_cache, rb, p.kv_scales_offset, kv_head, p.head_dim, d_base + 5u), s);
            if (per_lane > 6u) s = fma(q1.z, block_kv_load_1<FMT>(k_cache, rb, p.kv_scales_offset, kv_head, p.head_dim, d_base + 6u), s);
            if (per_lane > 7u) s = fma(q1.w, block_kv_load_1<FMT>(k_cache, rb, p.kv_scales_offset, kv_head, p.head_dim, d_base + 7u), s);
            s = simd_sum(s);
            const float new_max = max(max_score, s);
            const float factor = (max_score == -INFINITY) ? 0.0f : exp2(max_score - new_max);
            const float w = exp2(s - new_max);
            max_score = new_max;
            sum_exp = sum_exp * factor + w;
            o0 *= factor;
            o1 *= factor;
            if (per_lane > 0u) o0.x = fma(w, block_kv_load_1<FMT>(v_cache, rb, p.kv_scales_offset, kv_head, p.head_dim, d_base + 0u), o0.x);
            if (per_lane > 1u) o0.y = fma(w, block_kv_load_1<FMT>(v_cache, rb, p.kv_scales_offset, kv_head, p.head_dim, d_base + 1u), o0.y);
            if (per_lane > 2u) o0.z = fma(w, block_kv_load_1<FMT>(v_cache, rb, p.kv_scales_offset, kv_head, p.head_dim, d_base + 2u), o0.z);
            if (per_lane > 3u) o0.w = fma(w, block_kv_load_1<FMT>(v_cache, rb, p.kv_scales_offset, kv_head, p.head_dim, d_base + 3u), o0.w);
            if (per_lane > 4u) o1.x = fma(w, block_kv_load_1<FMT>(v_cache, rb, p.kv_scales_offset, kv_head, p.head_dim, d_base + 4u), o1.x);
            if (per_lane > 5u) o1.y = fma(w, block_kv_load_1<FMT>(v_cache, rb, p.kv_scales_offset, kv_head, p.head_dim, d_base + 5u), o1.y);
            if (per_lane > 6u) o1.z = fma(w, block_kv_load_1<FMT>(v_cache, rb, p.kv_scales_offset, kv_head, p.head_dim, d_base + 6u), o1.z);
            if (per_lane > 7u) o1.w = fma(w, block_kv_load_1<FMT>(v_cache, rb, p.kv_scales_offset, kv_head, p.head_dim, d_base + 7u), o1.w);
        }
    }

    if (has_tail) {
        const int bs = int(p.block_size);
        const int tail_start = IS_TREE ? ((int(tree_base) / bs) * bs) : ((query_end / bs) * bs);
        for (int kp = tail_start; kp < valid_end; ++kp) {
            if constexpr (IS_TREE) {
                if (kp >= int(tree_base)) {
                    const uint rel = uint(kp) - tree_base;
                    if (rel >= 16u || ((anc_mask >> rel) & 1u) == 0u) {
                        continue;
                    }
                }
            }
            const ulong rb = ulong(kp) * row_stride;
            float s = 0.0f;
            if (per_lane > 0u) s = fma(q0.x, block_kv_load_1<FMT>(k_cache, rb, p.kv_scales_offset, kv_head, p.head_dim, d_base + 0u), s);
            if (per_lane > 1u) s = fma(q0.y, block_kv_load_1<FMT>(k_cache, rb, p.kv_scales_offset, kv_head, p.head_dim, d_base + 1u), s);
            if (per_lane > 2u) s = fma(q0.z, block_kv_load_1<FMT>(k_cache, rb, p.kv_scales_offset, kv_head, p.head_dim, d_base + 2u), s);
            if (per_lane > 3u) s = fma(q0.w, block_kv_load_1<FMT>(k_cache, rb, p.kv_scales_offset, kv_head, p.head_dim, d_base + 3u), s);
            if (per_lane > 4u) s = fma(q1.x, block_kv_load_1<FMT>(k_cache, rb, p.kv_scales_offset, kv_head, p.head_dim, d_base + 4u), s);
            if (per_lane > 5u) s = fma(q1.y, block_kv_load_1<FMT>(k_cache, rb, p.kv_scales_offset, kv_head, p.head_dim, d_base + 5u), s);
            if (per_lane > 6u) s = fma(q1.z, block_kv_load_1<FMT>(k_cache, rb, p.kv_scales_offset, kv_head, p.head_dim, d_base + 6u), s);
            if (per_lane > 7u) s = fma(q1.w, block_kv_load_1<FMT>(k_cache, rb, p.kv_scales_offset, kv_head, p.head_dim, d_base + 7u), s);
            s = simd_sum(s);
            const float new_max = max(max_score, s);
            const float factor = (max_score == -INFINITY) ? 0.0f : exp2(max_score - new_max);
            const float w = exp2(s - new_max);
            max_score = new_max;
            sum_exp = sum_exp * factor + w;
            o0 *= factor;
            o1 *= factor;
            if (per_lane > 0u) o0.x = fma(w, block_kv_load_1<FMT>(v_cache, rb, p.kv_scales_offset, kv_head, p.head_dim, d_base + 0u), o0.x);
            if (per_lane > 1u) o0.y = fma(w, block_kv_load_1<FMT>(v_cache, rb, p.kv_scales_offset, kv_head, p.head_dim, d_base + 1u), o0.y);
            if (per_lane > 2u) o0.z = fma(w, block_kv_load_1<FMT>(v_cache, rb, p.kv_scales_offset, kv_head, p.head_dim, d_base + 2u), o0.z);
            if (per_lane > 3u) o0.w = fma(w, block_kv_load_1<FMT>(v_cache, rb, p.kv_scales_offset, kv_head, p.head_dim, d_base + 3u), o0.w);
            if (per_lane > 4u) o1.x = fma(w, block_kv_load_1<FMT>(v_cache, rb, p.kv_scales_offset, kv_head, p.head_dim, d_base + 4u), o1.x);
            if (per_lane > 5u) o1.y = fma(w, block_kv_load_1<FMT>(v_cache, rb, p.kv_scales_offset, kv_head, p.head_dim, d_base + 5u), o1.y);
            if (per_lane > 6u) o1.z = fma(w, block_kv_load_1<FMT>(v_cache, rb, p.kv_scales_offset, kv_head, p.head_dim, d_base + 6u), o1.z);
            if (per_lane > 7u) o1.w = fma(w, block_kv_load_1<FMT>(v_cache, rb, p.kv_scales_offset, kv_head, p.head_dim, d_base + 7u), o1.w);
        }
    }

    const float mult = (p.splits == 1u)
        ? ((sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f)
        : 1.0f;
    if (per_lane > 0u) out_or_partial[out_base + ulong(d_base + 0u)] = o0.x * mult;
    if (per_lane > 1u) out_or_partial[out_base + ulong(d_base + 1u)] = o0.y * mult;
    if (per_lane > 2u) out_or_partial[out_base + ulong(d_base + 2u)] = o0.z * mult;
    if (per_lane > 3u) out_or_partial[out_base + ulong(d_base + 3u)] = o0.w * mult;
    if (per_lane > 4u) out_or_partial[out_base + ulong(d_base + 4u)] = o1.x * mult;
    if (per_lane > 5u) out_or_partial[out_base + ulong(d_base + 5u)] = o1.y * mult;
    if (per_lane > 6u) out_or_partial[out_base + ulong(d_base + 6u)] = o1.z * mult;
    if (per_lane > 7u) out_or_partial[out_base + ulong(d_base + 7u)] = o1.w * mult;
    if (p.splits > 1u && simd_lid == 0u) {
        *reinterpret_cast<device float2*>(meta + dst_slot * 2ul) =
            float2(max_score, sum_exp);
    }
}

kernel void block_sparse_gqa_split_fp32(
    device const float* q [[buffer(0)]],
    device const uchar* k_cache [[buffer(1)]],
    device const uchar* v_cache [[buffer(2)]],
    device const int* block_indices [[buffer(3)]],
    device const int* query_ends [[buffer(4)]],
    device float* out_or_partial [[buffer(5)]],
    device float* meta [[buffer(6)]],
    constant BlockSparseGqaSplitParams& p [[buffer(7)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
    block_sparse_gqa_split_core<BLOCK_KV_FMT_FP32, false>(
        q, k_cache, v_cache, block_indices, query_ends, out_or_partial, meta, p,
        0u, 0u, tg_pos, simd_gid, simd_lid);
}

kernel void block_sparse_gqa_split_bf16(
    device const float* q [[buffer(0)]],
    device const uchar* k_cache [[buffer(1)]],
    device const uchar* v_cache [[buffer(2)]],
    device const int* block_indices [[buffer(3)]],
    device const int* query_ends [[buffer(4)]],
    device float* out_or_partial [[buffer(5)]],
    device float* meta [[buffer(6)]],
    constant BlockSparseGqaSplitParams& p [[buffer(7)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
    block_sparse_gqa_split_core<BLOCK_KV_FMT_BF16, false>(
        q, k_cache, v_cache, block_indices, query_ends, out_or_partial, meta, p,
        0u, 0u, tg_pos, simd_gid, simd_lid);
}

kernel void block_sparse_gqa_split_int8(
    device const float* q [[buffer(0)]],
    device const uchar* k_cache [[buffer(1)]],
    device const uchar* v_cache [[buffer(2)]],
    device const int* block_indices [[buffer(3)]],
    device const int* query_ends [[buffer(4)]],
    device float* out_or_partial [[buffer(5)]],
    device float* meta [[buffer(6)]],
    constant BlockSparseGqaSplitParams& p [[buffer(7)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
    block_sparse_gqa_split_core<BLOCK_KV_FMT_INT8, false>(
        q, k_cache, v_cache, block_indices, query_ends, out_or_partial, meta, p,
        0u, 0u, tg_pos, simd_gid, simd_lid);
}

kernel void block_sparse_gqa_tree_split_fp32(
    device const float* q [[buffer(0)]],
    device const uchar* k_cache [[buffer(1)]],
    device const uchar* v_cache [[buffer(2)]],
    device const int* block_indices [[buffer(3)]],
    device const int* query_ends [[buffer(4)]],
    device float* out_or_partial [[buffer(5)]],
    device float* meta [[buffer(6)]],
    constant BlockSparseGqaTreeParams& tp [[buffer(7)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
    const uint t = tg_pos.y / tp.base.splits;
    const uint mask = (t < 16u) ? tp.anc_masks[t] : 0u;
    block_sparse_gqa_split_core<BLOCK_KV_FMT_FP32, true>(
        q, k_cache, v_cache, block_indices, query_ends, out_or_partial, meta, tp.base,
        tp.tree_base, mask, tg_pos, simd_gid, simd_lid);
}

kernel void block_sparse_gqa_tree_split_bf16(
    device const float* q [[buffer(0)]],
    device const uchar* k_cache [[buffer(1)]],
    device const uchar* v_cache [[buffer(2)]],
    device const int* block_indices [[buffer(3)]],
    device const int* query_ends [[buffer(4)]],
    device float* out_or_partial [[buffer(5)]],
    device float* meta [[buffer(6)]],
    constant BlockSparseGqaTreeParams& tp [[buffer(7)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
    const uint t = tg_pos.y / tp.base.splits;
    const uint mask = (t < 16u) ? tp.anc_masks[t] : 0u;
    block_sparse_gqa_split_core<BLOCK_KV_FMT_BF16, true>(
        q, k_cache, v_cache, block_indices, query_ends, out_or_partial, meta, tp.base,
        tp.tree_base, mask, tg_pos, simd_gid, simd_lid);
}

kernel void block_sparse_gqa_tree_split_int8(
    device const float* q [[buffer(0)]],
    device const uchar* k_cache [[buffer(1)]],
    device const uchar* v_cache [[buffer(2)]],
    device const int* block_indices [[buffer(3)]],
    device const int* query_ends [[buffer(4)]],
    device float* out_or_partial [[buffer(5)]],
    device float* meta [[buffer(6)]],
    constant BlockSparseGqaTreeParams& tp [[buffer(7)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
    const uint t = tg_pos.y / tp.base.splits;
    const uint mask = (t < 16u) ? tp.anc_masks[t] : 0u;
    block_sparse_gqa_split_core<BLOCK_KV_FMT_INT8, true>(
        q, k_cache, v_cache, block_indices, query_ends, out_or_partial, meta, tp.base,
        tp.tree_base, mask, tg_pos, simd_gid, simd_lid);
}

struct BlockSparseGqaTreeBufParams {
    BlockSparseGqaSplitParams base;
    uint tree_base;
    uint anc_mask_offset;
    uint _pad0;
    uint _pad1;
};

kernel void block_sparse_gqa_tree_buf_split_fp32(
    device const float* q [[buffer(0)]],
    device const uchar* k_cache [[buffer(1)]],
    device const uchar* v_cache [[buffer(2)]],
    device const int* block_indices [[buffer(3)]],
    device const int* query_ends [[buffer(4)]],
    device float* out_or_partial [[buffer(5)]],
    device float* meta [[buffer(6)]],
    constant BlockSparseGqaTreeBufParams& tp [[buffer(7)]],
    device const uint* anc_masks_buf [[buffer(8)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
    const uint t = tg_pos.y / tp.base.splits;
    const uint mask = (t < 16u) ? anc_masks_buf[tp.anc_mask_offset + t] : 0u;
    block_sparse_gqa_split_core<BLOCK_KV_FMT_FP32, true>(
        q, k_cache, v_cache, block_indices, query_ends, out_or_partial, meta, tp.base,
        tp.tree_base, mask, tg_pos, simd_gid, simd_lid);
}

kernel void block_sparse_gqa_tree_buf_split_bf16(
    device const float* q [[buffer(0)]],
    device const uchar* k_cache [[buffer(1)]],
    device const uchar* v_cache [[buffer(2)]],
    device const int* block_indices [[buffer(3)]],
    device const int* query_ends [[buffer(4)]],
    device float* out_or_partial [[buffer(5)]],
    device float* meta [[buffer(6)]],
    constant BlockSparseGqaTreeBufParams& tp [[buffer(7)]],
    device const uint* anc_masks_buf [[buffer(8)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
    const uint t = tg_pos.y / tp.base.splits;
    const uint mask = (t < 16u) ? anc_masks_buf[tp.anc_mask_offset + t] : 0u;
    block_sparse_gqa_split_core<BLOCK_KV_FMT_BF16, true>(
        q, k_cache, v_cache, block_indices, query_ends, out_or_partial, meta, tp.base,
        tp.tree_base, mask, tg_pos, simd_gid, simd_lid);
}

kernel void block_sparse_gqa_tree_buf_split_int8(
    device const float* q [[buffer(0)]],
    device const uchar* k_cache [[buffer(1)]],
    device const uchar* v_cache [[buffer(2)]],
    device const int* block_indices [[buffer(3)]],
    device const int* query_ends [[buffer(4)]],
    device float* out_or_partial [[buffer(5)]],
    device float* meta [[buffer(6)]],
    constant BlockSparseGqaTreeBufParams& tp [[buffer(7)]],
    device const uint* anc_masks_buf [[buffer(8)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
    const uint t = tg_pos.y / tp.base.splits;
    const uint mask = (t < 16u) ? anc_masks_buf[tp.anc_mask_offset + t] : 0u;
    block_sparse_gqa_split_core<BLOCK_KV_FMT_INT8, true>(
        q, k_cache, v_cache, block_indices, query_ends, out_or_partial, meta, tp.base,
        tp.tree_base, mask, tg_pos, simd_gid, simd_lid);
}

// Warp-parallel Split-KV online-softmax combine (`splits <= 128`) for
// `block_sparse_gqa_split_*` and `block_sparse_gqa_tensor_*`.
// Grid: `(num_q_heads, tokens, 1)`, threadgroup: `(32, 1, 1)`.
inline void block_sparse_gqa_split_combine_core(
    device const float* partial,
    device const float* meta,
    device float* out,
    BlockSparseGqaCombineParams p,
    uint q_head,
    uint t,
    uint simd_lid,
    threadgroup float* sh_w) {
    if (q_head >= p.num_q_heads || t >= p.tokens || p.splits == 0u || p.splits > BLOCK_SPARSE_MAX_SPLITS) {
        return;
    }

    const ulong row_stride_slots = ulong(p.tokens) * ulong(p.num_q_heads);
    const ulong base_slot = ulong(t) * ulong(p.num_q_heads) + ulong(q_head);

    float4 m_local = float4(-INFINITY);
    float4 s_local = float4(0.0f);
    float local_max = -INFINITY;
    {
        const uint sp0 = simd_lid;
        if (sp0 < p.splits) {
            const float2 ms = *reinterpret_cast<device const float2*>(
                meta + (ulong(sp0) * row_stride_slots + base_slot) * 2ul);
            m_local.x = ms.x;
            s_local.x = ms.y;
            if (ms.y > 0.0f) local_max = max(local_max, ms.x);
        }
        const uint sp1 = simd_lid + 32u;
        if (sp1 < p.splits) {
            const float2 ms = *reinterpret_cast<device const float2*>(
                meta + (ulong(sp1) * row_stride_slots + base_slot) * 2ul);
            m_local.y = ms.x;
            s_local.y = ms.y;
            if (ms.y > 0.0f) local_max = max(local_max, ms.x);
        }
        const uint sp2 = simd_lid + 64u;
        if (sp2 < p.splits) {
            const float2 ms = *reinterpret_cast<device const float2*>(
                meta + (ulong(sp2) * row_stride_slots + base_slot) * 2ul);
            m_local.z = ms.x;
            s_local.z = ms.y;
            if (ms.y > 0.0f) local_max = max(local_max, ms.x);
        }
        const uint sp3 = simd_lid + 96u;
        if (sp3 < p.splits) {
            const float2 ms = *reinterpret_cast<device const float2*>(
                meta + (ulong(sp3) * row_stride_slots + base_slot) * 2ul);
            m_local.w = ms.x;
            s_local.w = ms.y;
            if (ms.y > 0.0f) local_max = max(local_max, ms.x);
        }
    }
    const float global_max = simd_max(local_max);

    float local_sum = 0.0f;
    {
        const uint sp0 = simd_lid;
        if (sp0 < p.splits) {
            const float w = (s_local.x > 0.0f && m_local.x > -INFINITY) ? exp2(m_local.x - global_max) : 0.0f;
            sh_w[sp0] = w;
            local_sum += s_local.x * w;
        }
        const uint sp1 = simd_lid + 32u;
        if (sp1 < p.splits) {
            const float w = (s_local.y > 0.0f && m_local.y > -INFINITY) ? exp2(m_local.y - global_max) : 0.0f;
            sh_w[sp1] = w;
            local_sum += s_local.y * w;
        }
        const uint sp2 = simd_lid + 64u;
        if (sp2 < p.splits) {
            const float w = (s_local.z > 0.0f && m_local.z > -INFINITY) ? exp2(m_local.z - global_max) : 0.0f;
            sh_w[sp2] = w;
            local_sum += s_local.z * w;
        }
        const uint sp3 = simd_lid + 96u;
        if (sp3 < p.splits) {
            const float w = (s_local.w > 0.0f && m_local.w > -INFINITY) ? exp2(m_local.w - global_max) : 0.0f;
            sh_w[sp3] = w;
            local_sum += s_local.w * w;
        }
    }
    const float total_sum = simd_sum(local_sum);
    const float inv_sum = (total_sum > 0.0f) ? (1.0f / total_sum) : 0.0f;
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const ulong out_base = base_slot * ulong(p.head_dim);
    if (p.head_dim == 256u) {
        float4 acc0 = float4(0.0f);
        float4 acc1 = float4(0.0f);
        for (uint sp = 0u; sp < p.splits; ++sp) {
            const float w = sh_w[sp];
            if (w == 0.0f) continue;
            const ulong p_base = (ulong(sp) * row_stride_slots + base_slot) * 256ul
                + ulong(simd_lid) * 8ul;
            device const float4* src4 = reinterpret_cast<device const float4*>(partial + p_base);
            acc0 = fma(w, src4[0], acc0);
            acc1 = fma(w, src4[1], acc1);
        }
        device float4* dst4 = reinterpret_cast<device float4*>(
            out + out_base + ulong(simd_lid) * 8ul);
        dst4[0] = acc0 * inv_sum;
        dst4[1] = acc1 * inv_sum;
        return;
    }

    if (p.head_dim == 128u) {
        float4 acc0 = float4(0.0f);
        for (uint sp = 0u; sp < p.splits; ++sp) {
            const float w = sh_w[sp];
            if (w == 0.0f) continue;
            const ulong p_base = (ulong(sp) * row_stride_slots + base_slot) * 128ul
                + ulong(simd_lid) * 4ul;
            const float4 src4 = *reinterpret_cast<device const float4*>(partial + p_base);
            acc0 = fma(w, src4, acc0);
        }
        *reinterpret_cast<device float4*>(out + out_base + ulong(simd_lid) * 4ul) = acc0 * inv_sum;
        return;
    }

    for (uint d = simd_lid; d < p.head_dim; d += 32u) {
        float acc = 0.0f;
        for (uint sp = 0u; sp < p.splits; ++sp) {
            const float w = sh_w[sp];
            if (w == 0.0f) continue;
            const ulong p_base = (ulong(sp) * row_stride_slots + base_slot) * ulong(p.head_dim);
            acc = fma(w, partial[p_base + ulong(d)], acc);
        }
        out[out_base + ulong(d)] = acc * inv_sum;
    }
}

kernel void block_sparse_gqa_split_combine(
    device const float* partial [[buffer(0)]],
    device const float* meta [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant BlockSparseGqaCombineParams& p [[buffer(3)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
    threadgroup float sh_w[BLOCK_SPARSE_MAX_SPLITS];
    block_sparse_gqa_split_combine_core(partial, meta, out, p, tg_pos.x, tg_pos.y, simd_lid, sh_w);
}

struct BlockSparseGqaCombineLaneDesc {
    uint row_offset;
    uint tokens;
    uint partial_slot_base;
    uint _pad0;
};

struct BlockSparseGqaCombineBatched8Params {
    uint num_lanes;
    uint num_q_heads;
    uint head_dim;
    uint splits;
    BlockSparseGqaCombineLaneDesc lanes[8];
};

// Multi-lane (up to 8 concurrent lanes) Split-KV combine reduction.
// Grid: `(num_q_heads, max_lane_tokens, num_lanes)`, threadgroup: `(32, 1, 1)`.
kernel void block_sparse_gqa_split_combine_batched8(
    device const float* partial [[buffer(0)]],
    device const float* meta [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant BlockSparseGqaCombineBatched8Params& bp [[buffer(3)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
    threadgroup float sh_w[BLOCK_SPARSE_MAX_SPLITS];
    const uint lane = tg_pos.z;
    if (lane >= bp.num_lanes || lane >= 8u) {
        return;
    }
    const BlockSparseGqaCombineLaneDesc ld = bp.lanes[lane];
    if (tg_pos.y >= ld.tokens) {
        return;
    }
    BlockSparseGqaCombineParams lp;
    lp.tokens = ld.tokens;
    lp.num_q_heads = bp.num_q_heads;
    lp.head_dim = bp.head_dim;
    lp.splits = bp.splits;
    block_sparse_gqa_split_combine_core(
        partial + ulong(ld.partial_slot_base) * ulong(bp.head_dim),
        meta + ulong(ld.partial_slot_base) * 2ul,
        out + ulong(ld.row_offset) * ulong(bp.num_q_heads) * ulong(bp.head_dim),
        lp, tg_pos.x, tg_pos.y, simd_lid, sh_w);
}

// Block-sparse causal GQA attention in FP32 over selected fixed-size blocks
// plus the incomplete trailing block `[tail_start .. query_end)`.
//
// `q`: `[tokens, num_q_heads, head_dim]`
// `k_cache`, `v_cache`: `[cache_cap, num_kv_heads, head_dim]`
// `block_indices`: `[tokens, topk_blocks]` (`i32`, `< 0` sentinel for invalid slots)
// `query_ends`: `[tokens]` (`i32`, exclusive upper bound `offset + t + 1`)
// `out`: `[tokens, num_q_heads, head_dim]`
//
// Grid: `(num_q_heads, tokens, 1)`, threadgroup: `(256, 1, 1)` (8 simdgroups).
kernel void block_sparse_gqa_f32(
    device const float* q [[buffer(0)]],
    device const float* k_cache [[buffer(1)]],
    device const float* v_cache [[buffer(2)]],
    device const int* block_indices [[buffer(3)]],
    device const int* query_ends [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant BlockSparseGqaParams& p [[buffer(6)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
    const uint q_head = tg_pos.x;
    const uint t = tg_pos.y;
    if (q_head >= p.num_q_heads || t >= p.tokens) {
        return;
    }
    const uint per_lane = p.head_dim / 32u;
    if (per_lane == 0u || per_lane > BLOCK_SPARSE_MAX_PER_LANE) {
        return;
    }
    const uint gqa_factor = p.num_q_heads / p.num_kv_heads;
    const uint kv_head = q_head / gqa_factor;
    const int query_end = query_ends[t];
    const int cache_len_i = int(p.cache_len);

    const ulong q_base = (ulong(t) * ulong(p.num_q_heads) + ulong(q_head)) * ulong(p.head_dim);
    const ulong kv_stride = ulong(p.num_kv_heads) * ulong(p.head_dim);
    const ulong kv_head_off = ulong(kv_head) * ulong(p.head_dim);
    device const int* tok_blocks = block_indices + ulong(t) * ulong(p.topk_blocks);

    threadgroup float sg_max[BLOCK_SPARSE_SG_COUNT];
    threadgroup float sg_sum[BLOCK_SPARSE_SG_COUNT];
    threadgroup float sg_out[BLOCK_SPARSE_SG_COUNT * 256u];

    // Compile-time `head_dim == 256` fast path (eliminates stack `alloca` spills).
    if (p.head_dim == 256u) {
        device const float4* q4 = reinterpret_cast<device const float4*>(q + q_base + ulong(simd_lid) * 8ul);
        const float4 q0 = q4[0] * (p.scale * BLOCK_SPARSE_LOG2E);
        const float4 q1 = q4[1] * (p.scale * BLOCK_SPARSE_LOG2E);
        float4 o0 = float4(0.0f);
        float4 o1 = float4(0.0f);
        float max_score = -INFINITY;
        float sum_exp = 0.0f;

        const uint selected_len = p.topk_blocks * p.block_size;
        for (uint sel = simd_gid; sel < selected_len; sel += BLOCK_SPARSE_SG_COUNT) {
            const uint slot = sel / p.block_size;
            const uint offset_in_block = sel - slot * p.block_size;
            const int block_idx = tok_blocks[slot];
            if (block_idx < 0) continue;
            const int key_pos = block_idx * int(p.block_size) + int(offset_in_block);
            if (key_pos < 0 || key_pos >= query_end || key_pos >= cache_len_i) continue;
            const ulong kv_base = ulong(key_pos) * kv_stride + kv_head_off + ulong(simd_lid) * 8ul;
            device const float4* k4 = reinterpret_cast<device const float4*>(k_cache + kv_base);
            const float score = simd_sum(dot(q0, k4[0]) + dot(q1, k4[1]));
            const float new_max = max(max_score, score);
            const float factor = (max_score == -INFINITY) ? 0.0f : exp2(max_score - new_max);
            const float exp_s = exp2(score - new_max);
            max_score = new_max;
            sum_exp = sum_exp * factor + exp_s;
            device const float4* v4 = reinterpret_cast<device const float4*>(v_cache + kv_base);
            o0 = fma(exp_s, v4[0], o0 * factor);
            o1 = fma(exp_s, v4[1], o1 * factor);
        }

        const int block_size_i = int(p.block_size);
        const int tail_start = (query_end / block_size_i) * block_size_i;
        const int tail_len = max(0, min(query_end, cache_len_i) - tail_start);
        for (int off = int(simd_gid); off < tail_len; off += int(BLOCK_SPARSE_SG_COUNT)) {
            const int key_pos = tail_start + off;
            const ulong kv_base = ulong(key_pos) * kv_stride + kv_head_off + ulong(simd_lid) * 8ul;
            device const float4* k4 = reinterpret_cast<device const float4*>(k_cache + kv_base);
            const float score = simd_sum(dot(q0, k4[0]) + dot(q1, k4[1]));
            const float new_max = max(max_score, score);
            const float factor = (max_score == -INFINITY) ? 0.0f : exp2(max_score - new_max);
            const float exp_s = exp2(score - new_max);
            max_score = new_max;
            sum_exp = sum_exp * factor + exp_s;
            device const float4* v4 = reinterpret_cast<device const float4*>(v_cache + kv_base);
            o0 = fma(exp_s, v4[0], o0 * factor);
            o1 = fma(exp_s, v4[1], o1 * factor);
        }

        if (simd_lid == 0u) {
            sg_max[simd_gid] = max_score;
            sg_sum[simd_gid] = sum_exp;
        }
        threadgroup float4* sgo = reinterpret_cast<threadgroup float4*>(
            sg_out + simd_gid * 256u + simd_lid * 8u);
        sgo[0] = o0;
        sgo[1] = o1;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_gid == 0u) {
            float global_max = -INFINITY;
            for (uint sg = 0u; sg < BLOCK_SPARSE_SG_COUNT; ++sg) {
                global_max = max(global_max, sg_max[sg]);
            }
            float total_sum = 0.0f;
            float sg_scale[BLOCK_SPARSE_SG_COUNT];
            for (uint sg = 0u; sg < BLOCK_SPARSE_SG_COUNT; ++sg) {
                if (sg_sum[sg] > 0.0f && sg_max[sg] > -INFINITY) {
                    const float f = exp2(sg_max[sg] - global_max);
                    sg_scale[sg] = f;
                    total_sum += sg_sum[sg] * f;
                } else {
                    sg_scale[sg] = 0.0f;
                }
            }
            const float inv_sum = (total_sum > 0.0f) ? (1.0f / total_sum) : 0.0f;
            float4 acc0 = float4(0.0f);
            float4 acc1 = float4(0.0f);
            for (uint sg = 0u; sg < BLOCK_SPARSE_SG_COUNT; ++sg) {
                threadgroup const float4* src = reinterpret_cast<threadgroup const float4*>(
                    sg_out + sg * 256u + simd_lid * 8u);
                acc0 = fma(src[0], sg_scale[sg], acc0);
                acc1 = fma(src[1], sg_scale[sg], acc1);
            }
            device float4* dst = reinterpret_cast<device float4*>(
                out + q_base + ulong(simd_lid) * 8ul);
            dst[0] = acc0 * inv_sum;
            dst[1] = acc1 * inv_sum;
        }
        return;
    }

    float q_reg[BLOCK_SPARSE_MAX_PER_LANE];
    float o_reg[BLOCK_SPARSE_MAX_PER_LANE];
    for (uint j = 0u; j < per_lane; ++j) {
        const uint d = simd_lid * per_lane + j;
        q_reg[j] = q[q_base + ulong(d)] * p.scale;
        o_reg[j] = 0.0f;
    }

    float max_score = -INFINITY;
    float sum_exp = 0.0f;

    const uint selected_len = p.topk_blocks * p.block_size;
    for (uint sel = simd_gid; sel < selected_len; sel += BLOCK_SPARSE_SG_COUNT) {
        const uint slot = sel / p.block_size;
        const uint offset_in_block = sel - slot * p.block_size;
        const int block_idx = tok_blocks[slot];
        if (block_idx < 0) {
            continue;
        }
        const int key_pos = block_idx * int(p.block_size) + int(offset_in_block);
        if (key_pos < 0 || key_pos >= query_end || key_pos >= cache_len_i) {
            continue;
        }
        const ulong kv_base = ulong(key_pos) * kv_stride + kv_head_off;
        float score = 0.0f;
        for (uint j = 0u; j < per_lane; ++j) {
            const uint d = simd_lid * per_lane + j;
            score = fma(q_reg[j], k_cache[kv_base + ulong(d)], score);
        }
        score = simd_sum(score);

        const float new_max = max(max_score, score);
        const float factor = (max_score == -INFINITY) ? 0.0f : exp(max_score - new_max);
        const float exp_s = exp(score - new_max);
        max_score = new_max;
        sum_exp = sum_exp * factor + exp_s;
        for (uint j = 0u; j < per_lane; ++j) {
            const uint d = simd_lid * per_lane + j;
            o_reg[j] = o_reg[j] * factor + exp_s * v_cache[kv_base + ulong(d)];
        }
    }

    // Incomplete trailing block `[tail_start .. query_end)`.
    const int block_size_i = int(p.block_size);
    const int tail_start = (query_end / block_size_i) * block_size_i;
    const int tail_len = max(0, min(query_end, cache_len_i) - tail_start);
    for (int off = int(simd_gid); off < tail_len; off += int(BLOCK_SPARSE_SG_COUNT)) {
        const int key_pos = tail_start + off;
        const ulong kv_base = ulong(key_pos) * kv_stride + kv_head_off;
        float score = 0.0f;
        for (uint j = 0u; j < per_lane; ++j) {
            const uint d = simd_lid * per_lane + j;
            score = fma(q_reg[j], k_cache[kv_base + ulong(d)], score);
        }
        score = simd_sum(score);

        const float new_max = max(max_score, score);
        const float factor = (max_score == -INFINITY) ? 0.0f : exp(max_score - new_max);
        const float exp_s = exp(score - new_max);
        max_score = new_max;
        sum_exp = sum_exp * factor + exp_s;
        for (uint j = 0u; j < per_lane; ++j) {
            const uint d = simd_lid * per_lane + j;
            o_reg[j] = o_reg[j] * factor + exp_s * v_cache[kv_base + ulong(d)];
        }
    }

    // Cross-simdgroup online-softmax merge.
    if (simd_lid == 0u) {
        sg_max[simd_gid] = max_score;
        sg_sum[simd_gid] = sum_exp;
    }
    for (uint j = 0u; j < per_lane; ++j) {
        const uint d = simd_lid * per_lane + j;
        sg_out[simd_gid * p.head_dim + d] = o_reg[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_gid == 0u) {
        float global_max = -INFINITY;
        for (uint sg = 0u; sg < BLOCK_SPARSE_SG_COUNT; ++sg) {
            global_max = max(global_max, sg_max[sg]);
        }
        float total_sum = 0.0f;
        float sg_scale[BLOCK_SPARSE_SG_COUNT];
        for (uint sg = 0u; sg < BLOCK_SPARSE_SG_COUNT; ++sg) {
            if (sg_sum[sg] > 0.0f && sg_max[sg] > -INFINITY) {
                const float f = exp(sg_max[sg] - global_max);
                sg_scale[sg] = f;
                total_sum += sg_sum[sg] * f;
            } else {
                sg_scale[sg] = 0.0f;
            }
        }
        const float inv_sum = (total_sum > 0.0f) ? (1.0f / total_sum) : 0.0f;
        for (uint j = 0u; j < per_lane; ++j) {
            const uint d = simd_lid * per_lane + j;
            float acc = 0.0f;
            for (uint sg = 0u; sg < BLOCK_SPARSE_SG_COUNT; ++sg) {
                acc = fma(sg_out[sg * p.head_dim + d], sg_scale[sg], acc);
            }
            out[q_base + ulong(d)] = acc * inv_sum;
        }
    }
}

// ---------------------------------------------------------------------------
// Fused gated hyper-connection & GDN sigmoid-gate decode/prefill primitives
// ---------------------------------------------------------------------------

struct HcSplitSiluInjectParams {
    uint tokens;
    uint lowrank;
    uint num_streams;
    uint src_stride;
    float inv_scale;
};

struct HcInjectRmsNormParams {
    uint tokens;
    uint num_streams;
    uint hidden_size;
    float eps;
    uint branch_bf16_rows;
};

struct HcUpGatedMixQ4Params {
    uint num_streams;
    uint hidden_size;
    uint lowrank;
    float inv_num_streams;
};

struct GdnDecodePrepParams {
    uint conv_dim;
    uint num_v_heads;
    uint num_k_heads;
    uint k_head_dim;
    float inv_scale;
    float eps;
};

struct GdnDecodePrepBf16Params {
    uint row_idx;
    uint conv_dim;
    uint z_cols;
    uint row_stride;
    uint num_v_heads;
    uint num_k_heads;
    uint k_head_dim;
    float inv_scale;
    float eps;
};

struct GdnNormSigmoidParams {
    uint rows;
    uint heads;
    uint head_dim;
    float eps;
    uint z_col_offset;
    uint z_bf16_stride;
};

struct HcDownInjectQ4Params {
    uint lowrank;
    uint inject_rows;
    uint in_features;
    float inv_scale;
};

struct HcDownInjectQ8Params {
    uint lowrank;
    uint inject_rows;
    uint in_features;
    float inv_scale;
    uint inject_is_bf16;
};

struct HcDownInjectMxuPartParams {
    uint out_features;
    uint in_features;
    uint k_groups_total;
    uint k_splits;
    uint flags;
};

struct HcUpGatedMixMxuParams {
    uint num_streams;
    uint hidden_size;
    uint lowrank;
    uint inject_rows;
    uint k_splits;
    uint k_groups_total;
    uint flags;
    float inv_down_scale;
    float inv_num_streams;
};

struct HcInjectRmsNormF16Params {
    uint tokens;
    uint num_streams;
    uint hidden_size;
    uint storage_rows;
    float eps;
};

struct HcSplitSiluInjectF16Params {
    uint tokens;
    uint lowrank;
    uint num_streams;
    uint src_stride;
    uint storage_rows;
    float inv_scale;
    uint k_splits;
};

struct HcGatedMixF16Params {
    uint tokens;
    uint num_streams;
    uint hidden_size;
    uint storage_rows;
    float inv_num_streams;
    uint up_is_bf16;
};

// Fused split of `[tokens, lowrank + num_streams]` folded HC down+inject output:
// - `down_out[t, c] = silu(src[t, c] * inv_scale)` for `c in 0..lowrank`
// - `inject_out[t, s] = 2.0 * sigmoid(src[t, lowrank + s] * inv_scale)` for `s in 0..num_streams`
kernel void hc_split_silu_inject_gate_f32(
    device const float* src [[buffer(0)]],
    device float* down_out [[buffer(1)]],
    device float* inject_out [[buffer(2)]],
    constant HcSplitSiluInjectParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    const uint row_out = p.lowrank + p.num_streams;
    const uint total = p.tokens * row_out;
    if (gid >= total) {
        return;
    }
    const uint t = gid / row_out;
    const uint c = gid % row_out;
    const float v = src[ulong(t) * ulong(p.src_stride) + ulong(c)] * p.inv_scale;
    if (c < p.lowrank) {
        down_out[ulong(t) * ulong(p.lowrank) + ulong(c)] = v / (1.0f + exp(-v));
    } else {
        const uint s = c - p.lowrank;
        inject_out[ulong(t) * ulong(p.num_streams) + ulong(s)] = 2.0f / (1.0f + exp(-v));
    }
}

// Vectorized `float4` gated stream mixer (`hidden_size % 4 == 0`, 16B-aligned buffers):
// `out[t, d] = inv_num_streams * sum_s(sigmoid(up_gate[t, s, d]) * normed[t, s, d])`.
kernel void hc_gated_mix_vec4_f32(
    device const float4* normed [[buffer(0)]],
    device const float4* up_gate [[buffer(1)]],
    device float4* out [[buffer(2)]],
    constant HcGatedMixParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    const uint quads = p.hidden_size >> 2u;
    const uint total = p.tokens * quads;
    if (gid >= total) {
        return;
    }
    const uint t = gid / quads;
    const uint q = gid % quads;
    const ulong base = ulong(t) * ulong(p.num_streams) * ulong(quads) + ulong(q);
    float4 acc = float4(0.0f);
    for (uint s = 0u; s < p.num_streams; ++s) {
        const ulong idx = base + ulong(s) * ulong(quads);
        const float4 g = 1.0f / (1.0f + exp(-up_gate[idx]));
        acc = fma(g, normed[idx], acc);
    }
    out[gid] = acc * p.inv_num_streams;
}

// Fused `hc_inject_scale_add` + next sublayer `grouped_rmsnorm` in one pass:
// 1. `hyper_out[t, s, d] = hyper_in[t, s, d] + branch[t, d] * inject_w[t, s]` (`hyper_out` may alias `hyper_in`)
// 2. `norm_out[t, s, d] = hyper_out[t, s, d] * rsqrt(mean(hyper_out[t, s]^2) + eps) * norm_weight[s, d]`
// Grid: `(tokens * num_streams, 1, 1)`, threadgroup: `(threads, 1, 1)`.
kernel void hc_inject_scale_add_rmsnorm_f32(
    device const float* hyper_in [[buffer(0)]],
    device const void* branch_raw [[buffer(1)]],
    device const float* inject_w [[buffer(2)]],
    device const float* norm_weight [[buffer(3)]],
    device float* hyper_out [[buffer(4)]],
    device float* norm_out [[buffer(5)]],
    constant HcInjectRmsNormParams& p [[buffer(6)]],
    uint tg_idx [[threadgroup_position_in_grid]],
    uint lane [[thread_position_in_threadgroup]],
    uint threads [[threads_per_threadgroup]]) {
    const uint total_rows = p.tokens * p.num_streams;
    if (tg_idx >= total_rows) {
        return;
    }
    const uint t = tg_idx / p.num_streams;
    const uint s = tg_idx % p.num_streams;
    const uint width = p.hidden_size;
    const float w_s = inject_w[tg_idx];

    device const float* h_src = hyper_in + ulong(tg_idx) * ulong(width);
    device const float* nw = norm_weight + ulong(s) * ulong(width);
    device float* h_dst = hyper_out + ulong(tg_idx) * ulong(width);
    device float* n_dst = norm_out + ulong(tg_idx) * ulong(width);

    threadgroup float simd_totals[GATED_HC_MAX_SIMDGROUPS];
    const uint num_sg = threads >> 5u;

    // Fast register-cached `float4` path (`threads == 256`, `width % 4 == 0`):
    // keep `width <= 2048` on its original 2-register (`u0..u1`) layout so
    // `width = 2048` callers retain identical VGPR pressure, and handle
    // `2048 < width <= 4096` with `u0..u3` without re-reading `hyper_out` from DRAM.
    if (threads == 256u && ((width & 3u) == 0u) && width <= 2048u) {
        const uint quads = width >> 2u;
        device const float4* hs4 = reinterpret_cast<device const float4*>(h_src);
        device const float4* nw4 = reinterpret_cast<device const float4*>(nw);
        device float4* hd4 = reinterpret_cast<device float4*>(h_dst);
        device float4* nd4 = reinterpret_cast<device float4*>(n_dst);

        float partial = 0.0f;
        float4 u0 = float4(0.0f);
        float4 u1 = float4(0.0f);
        const uint q1 = 256u + lane;
        if (p.branch_bf16_rows == 9u) {
            device const ushort4* b16 = static_cast<device const ushort4*>(branch_raw);
            const ulong st = ulong(quads);
            if (lane < quads) {
                const ulong c = ulong(lane);
                const ushort4 r0 = b16[0ul * st + c], r1 = b16[1ul * st + c], r2 = b16[2ul * st + c];
                const ushort4 r3 = b16[3ul * st + c], r4 = b16[4ul * st + c], r5 = b16[5ul * st + c];
                const ushort4 r6 = b16[6ul * st + c], r7 = b16[7ul * st + c], r8 = b16[8ul * st + c];
                const float4 bsum = ((as_type<float4>(uint4(r0) << 16u) + as_type<float4>(uint4(r1) << 16u))
                                   + (as_type<float4>(uint4(r2) << 16u) + as_type<float4>(uint4(r3) << 16u)))
                                  + ((as_type<float4>(uint4(r4) << 16u) + as_type<float4>(uint4(r5) << 16u))
                                   + (as_type<float4>(uint4(r6) << 16u) + as_type<float4>(uint4(r7) << 16u))
                                   + as_type<float4>(uint4(r8) << 16u));
                u0 = fma(bsum, w_s, hs4[lane]);
                hd4[lane] = u0;
                partial = fma(u0.x, u0.x, fma(u0.y, u0.y, fma(u0.z, u0.z, fma(u0.w, u0.w, partial))));
            }
            if (q1 < quads) {
                const ulong c = ulong(q1);
                const ushort4 r0 = b16[0ul * st + c], r1 = b16[1ul * st + c], r2 = b16[2ul * st + c];
                const ushort4 r3 = b16[3ul * st + c], r4 = b16[4ul * st + c], r5 = b16[5ul * st + c];
                const ushort4 r6 = b16[6ul * st + c], r7 = b16[7ul * st + c], r8 = b16[8ul * st + c];
                const float4 bsum = ((as_type<float4>(uint4(r0) << 16u) + as_type<float4>(uint4(r1) << 16u))
                                   + (as_type<float4>(uint4(r2) << 16u) + as_type<float4>(uint4(r3) << 16u)))
                                  + ((as_type<float4>(uint4(r4) << 16u) + as_type<float4>(uint4(r5) << 16u))
                                   + (as_type<float4>(uint4(r6) << 16u) + as_type<float4>(uint4(r7) << 16u))
                                   + as_type<float4>(uint4(r8) << 16u));
                u1 = fma(bsum, w_s, hs4[q1]);
                hd4[q1] = u1;
                partial = fma(u1.x, u1.x, fma(u1.y, u1.y, fma(u1.z, u1.z, fma(u1.w, u1.w, partial))));
            }
        } else if (p.branch_bf16_rows > 0u) {
            device const ushort4* b16 = static_cast<device const ushort4*>(branch_raw);
            if (lane < quads) {
                float4 bsum = float4(0.0f);
                for (uint r = 0u; r < p.branch_bf16_rows; ++r) {
                    bsum += as_type<float4>(uint4(b16[ulong(r) * ulong(quads) + ulong(lane)]) << 16u);
                }
                u0 = fma(bsum, w_s, hs4[lane]);
                hd4[lane] = u0;
                partial = fma(u0.x, u0.x, fma(u0.y, u0.y, fma(u0.z, u0.z, fma(u0.w, u0.w, partial))));
            }
            if (q1 < quads) {
                float4 bsum = float4(0.0f);
                for (uint r = 0u; r < p.branch_bf16_rows; ++r) {
                    bsum += as_type<float4>(uint4(b16[ulong(r) * ulong(quads) + ulong(q1)]) << 16u);
                }
                u1 = fma(bsum, w_s, hs4[q1]);
                hd4[q1] = u1;
                partial = fma(u1.x, u1.x, fma(u1.y, u1.y, fma(u1.z, u1.z, fma(u1.w, u1.w, partial))));
            }
        } else {
            device const float4* bs4 = reinterpret_cast<device const float4*>(
                static_cast<device const float*>(branch_raw) + ulong(t) * ulong(width));
            if (lane < quads) {
                u0 = fma(bs4[lane], w_s, hs4[lane]);
                hd4[lane] = u0;
                partial = fma(u0.x, u0.x, fma(u0.y, u0.y, fma(u0.z, u0.z, fma(u0.w, u0.w, partial))));
            }
            if (q1 < quads) {
                u1 = fma(bs4[q1], w_s, hs4[q1]);
                hd4[q1] = u1;
                partial = fma(u1.x, u1.x, fma(u1.y, u1.y, fma(u1.z, u1.z, fma(u1.w, u1.w, partial))));
            }
        }
        partial = simd_sum(partial);
        if ((lane & 31u) == 0u) {
            simd_totals[lane >> 5u] = partial;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint sg_lane = lane & 31u;
        const float sum = simd_sum(sg_lane < 8u ? simd_totals[sg_lane] : 0.0f);
        const float inv_rms = rsqrt(sum / float(width) + p.eps);
        if (lane < quads) {
            nd4[lane] = (u0 * inv_rms) * nw4[lane];
        }
        if (q1 < quads) {
            nd4[q1] = (u1 * inv_rms) * nw4[q1];
        }
        return;
    } else if (threads == 256u && ((width & 3u) == 0u) && width <= 4096u) {
        const uint quads = width >> 2u;
        device const float4* hs4 = reinterpret_cast<device const float4*>(h_src);
        device const float4* nw4 = reinterpret_cast<device const float4*>(nw);
        device float4* hd4 = reinterpret_cast<device float4*>(h_dst);
        device float4* nd4 = reinterpret_cast<device float4*>(n_dst);

        float partial = 0.0f;
        float4 u0 = float4(0.0f);
        float4 u1 = float4(0.0f);
        float4 u2 = float4(0.0f);
        float4 u3 = float4(0.0f);
        const uint q1 = 256u + lane;
        const uint q2 = 512u + lane;
        const uint q3 = 768u + lane;
        if (p.branch_bf16_rows == 9u) {
            device const ushort4* b16 = static_cast<device const ushort4*>(branch_raw);
            const ulong st = ulong(quads);
            #define HC_INJECT_BF16_9(QIDX, UREG) \
                if ((QIDX) < quads) { \
                    const ulong c = ulong(QIDX); \
                    const ushort4 r0 = b16[0ul * st + c], r1 = b16[1ul * st + c], r2 = b16[2ul * st + c]; \
                    const ushort4 r3 = b16[3ul * st + c], r4 = b16[4ul * st + c], r5 = b16[5ul * st + c]; \
                    const ushort4 r6 = b16[6ul * st + c], r7 = b16[7ul * st + c], r8 = b16[8ul * st + c]; \
                    const float4 bsum = ((as_type<float4>(uint4(r0) << 16u) + as_type<float4>(uint4(r1) << 16u)) \
                                       + (as_type<float4>(uint4(r2) << 16u) + as_type<float4>(uint4(r3) << 16u))) \
                                      + ((as_type<float4>(uint4(r4) << 16u) + as_type<float4>(uint4(r5) << 16u)) \
                                       + (as_type<float4>(uint4(r6) << 16u) + as_type<float4>(uint4(r7) << 16u)) \
                                       + as_type<float4>(uint4(r8) << 16u)); \
                    (UREG) = fma(bsum, w_s, hs4[(QIDX)]); \
                    hd4[(QIDX)] = (UREG); \
                    partial = fma((UREG).x, (UREG).x, fma((UREG).y, (UREG).y, fma((UREG).z, (UREG).z, fma((UREG).w, (UREG).w, partial)))); \
                }
            HC_INJECT_BF16_9(lane, u0)
            HC_INJECT_BF16_9(q1, u1)
            HC_INJECT_BF16_9(q2, u2)
            HC_INJECT_BF16_9(q3, u3)
            #undef HC_INJECT_BF16_9
        } else if (p.branch_bf16_rows > 0u) {
            device const ushort4* b16 = static_cast<device const ushort4*>(branch_raw);
            #define HC_INJECT_BF16_N(QIDX, UREG) \
                if ((QIDX) < quads) { \
                    float4 bsum = float4(0.0f); \
                    for (uint r = 0u; r < p.branch_bf16_rows; ++r) { \
                        bsum += as_type<float4>(uint4(b16[ulong(r) * ulong(quads) + ulong(QIDX)]) << 16u); \
                    } \
                    (UREG) = fma(bsum, w_s, hs4[(QIDX)]); \
                    hd4[(QIDX)] = (UREG); \
                    partial = fma((UREG).x, (UREG).x, fma((UREG).y, (UREG).y, fma((UREG).z, (UREG).z, fma((UREG).w, (UREG).w, partial)))); \
                }
            HC_INJECT_BF16_N(lane, u0)
            HC_INJECT_BF16_N(q1, u1)
            HC_INJECT_BF16_N(q2, u2)
            HC_INJECT_BF16_N(q3, u3)
            #undef HC_INJECT_BF16_N
        } else {
            device const float4* bs4 = reinterpret_cast<device const float4*>(
                static_cast<device const float*>(branch_raw) + ulong(t) * ulong(width));
            #define HC_INJECT_F32(QIDX, UREG) \
                if ((QIDX) < quads) { \
                    (UREG) = fma(bs4[(QIDX)], w_s, hs4[(QIDX)]); \
                    hd4[(QIDX)] = (UREG); \
                    partial = fma((UREG).x, (UREG).x, fma((UREG).y, (UREG).y, fma((UREG).z, (UREG).z, fma((UREG).w, (UREG).w, partial)))); \
                }
            HC_INJECT_F32(lane, u0)
            HC_INJECT_F32(q1, u1)
            HC_INJECT_F32(q2, u2)
            HC_INJECT_F32(q3, u3)
            #undef HC_INJECT_F32
        }
        partial = simd_sum(partial);
        if ((lane & 31u) == 0u) {
            simd_totals[lane >> 5u] = partial;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint sg_lane = lane & 31u;
        const float sum = simd_sum(sg_lane < 8u ? simd_totals[sg_lane] : 0.0f);
        const float inv_rms = rsqrt(sum / float(width) + p.eps);
        if (lane < quads) {
            nd4[lane] = (u0 * inv_rms) * nw4[lane];
        }
        if (q1 < quads) {
            nd4[q1] = (u1 * inv_rms) * nw4[q1];
        }
        if (q2 < quads) {
            nd4[q2] = (u2 * inv_rms) * nw4[q2];
        }
        if (q3 < quads) {
            nd4[q3] = (u3 * inv_rms) * nw4[q3];
        }
        return;
    }

    float partial = 0.0f;
    for (uint i = lane; i < width; i += threads) {
        float b_val = 0.0f;
        if (p.branch_bf16_rows > 0u) {
            device const ushort* b16 = static_cast<device const ushort*>(branch_raw);
            for (uint r = 0u; r < p.branch_bf16_rows; ++r) {
                b_val += as_type<float>(uint(b16[ulong(r) * ulong(width) + ulong(i)]) << 16u);
            }
        } else {
            b_val = (static_cast<device const float*>(branch_raw) + ulong(t) * ulong(width))[i];
        }
        const float u = fma(b_val, w_s, h_src[i]);
        h_dst[i] = u;
        partial = fma(u, u, partial);
    }
    partial = simd_sum(partial);

    float sum = partial;
    if (num_sg > 1u) {
        if ((lane & 31u) == 0u) {
            simd_totals[lane >> 5u] = partial;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint sg_lane = lane & 31u;
        sum = simd_sum(sg_lane < num_sg ? simd_totals[sg_lane] : 0.0f);
    }

    const float inv_rms = rsqrt(sum / float(width) + p.eps);
    for (uint i = lane; i < width; i += threads) {
        n_dst[i] = h_dst[i] * inv_rms * nw[i];
    }
}

inline float gated_hc_q4_dot8(uint bits, float4 lo, float4 hi, float acc) {
    const half2 q04 = as_type<half2>((bits & 0x000f000fu) | 0x64006400u) - half2(1024.0h);
    const half2 q15 = as_type<half2>((bits & 0x00f000f0u) | 0x54005400u) - half2(64.0h);
    const uint hi_bits = bits >> 8u;
    const half2 q26 = as_type<half2>((hi_bits & 0x000f000fu) | 0x64006400u) - half2(1024.0h);
    const half2 q37 = as_type<half2>((hi_bits & 0x00f000f0u) | 0x54005400u) - half2(64.0h);
    acc = fma(lo.x, float(q04.x), acc);
    acc = fma(lo.y, float(q15.x), acc);
    acc = fma(lo.z, float(q26.x), acc);
    acc = fma(lo.w, float(q37.x), acc);
    acc = fma(hi.x, float(q04.y), acc);
    acc = fma(hi.y, float(q15.y), acc);
    acc = fma(hi.z, float(q26.y), acc);
    acc = fma(hi.w, float(q37.y), acc);
    return acc;
}

inline float gated_hc_bf16_to_f32(ushort bits) {
    return as_type<float>(uint(bits) << 16u);
}

inline float gated_hc_q8_dot8(uint2 words, float4 lo, float4 hi) {
    const float4 q0 = float4(as_type<uchar4>(words.x));
    const float4 q1 = float4(as_type<uchar4>(words.y));
    const float4 prod = fma(q1, hi, q0 * lo);
    return (prod.x + prod.y) + (prod.z + prod.w);
}

inline float gated_hc_bf16_dot8(ushort4 w0_bits, ushort4 w1_bits, float4 lo, float4 hi) {
    const float4 w0 = as_type<float4>(uint4(w0_bits) << 16u);
    const float4 w1 = as_type<float4>(uint4(w1_bits) << 16u);
    const float4 prod = fma(w1, hi, w0 * lo);
    return (prod.x + prod.y) + (prod.z + prod.w);
}

// Single-token (`M = 1`) fused Q4G64 `input_mix_up [num_streams * hidden_size, lowrank]`
// + `hc_gated_mix` (`num_streams <= 8`, `lowrank % 64 == 0`, 0 B SRAM, 0 barriers):
// 1 simdgroup evaluates all `num_streams` gate rows `(s * hidden_size + d)` for column `d`
// sharing `down_act [lowrank]` in registers, and writes `mixed[d]` directly.
// Grid: `(ceil_div(hidden_size, 4), 1, 1)`, threadgroup: `(128, 1, 1)`.
kernel void hc_up_gated_mix_q4_g64_r1_f32(
    device const float* down_act [[buffer(0)]],
    device const float* normed [[buffer(1)]],
    device const uint* packed [[buffer(2)]],
    device const ushort* scales [[buffer(3)]],
    device const ushort* biases [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant HcUpGatedMixQ4Params& p [[buffer(6)]],
    uint tg_idx [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
    const uint d = tg_idx * 4u + uint(sg);
    if (d >= p.hidden_size || p.lowrank == 0u || (p.lowrank & 63u) != 0u || p.num_streams == 0u || p.num_streams > 8u) {
        return;
    }

    const ulong packed_stride = ulong(p.lowrank >> 3u);
    const ulong group_stride = ulong(p.lowrank >> 6u);
    const uint chunks8 = p.lowrank >> 3u;

    if (p.num_streams == 4u) {
        const ulong r0 = ulong(d);
        const ulong r1 = ulong(p.hidden_size) + r0;
        const ulong r2 = ulong(2u * p.hidden_size) + r0;
        const ulong r3 = ulong(3u * p.hidden_size) + r0;
        float4 total = float4(0.0f);
        for (uint c8 = uint(lane); c8 < chunks8; c8 += 32u) {
            const ulong w_off = ulong(c8);
            const ulong g_off = ulong(c8 >> 3u);
            device const float* x_ptr = down_act + ulong(c8 * 8u);
            const float4 a0 = *reinterpret_cast<device const float4*>(x_ptr);
            const float4 a1 = *reinterpret_cast<device const float4*>(x_ptr + 4u);
            const float4 sx4 = a0 + a1;
            const float sum_x = (sx4.x + sx4.y) + (sx4.z + sx4.w);

            total.x = fma(gated_hc_q4_dot8(packed[r0 * packed_stride + w_off], a0, a1, 0.0f),
                          gated_hc_bf16_to_f32(scales[r0 * group_stride + g_off]),
                          fma(sum_x, gated_hc_bf16_to_f32(biases[r0 * group_stride + g_off]), total.x));
            total.y = fma(gated_hc_q4_dot8(packed[r1 * packed_stride + w_off], a0, a1, 0.0f),
                          gated_hc_bf16_to_f32(scales[r1 * group_stride + g_off]),
                          fma(sum_x, gated_hc_bf16_to_f32(biases[r1 * group_stride + g_off]), total.y));
            total.z = fma(gated_hc_q4_dot8(packed[r2 * packed_stride + w_off], a0, a1, 0.0f),
                          gated_hc_bf16_to_f32(scales[r2 * group_stride + g_off]),
                          fma(sum_x, gated_hc_bf16_to_f32(biases[r2 * group_stride + g_off]), total.z));
            total.w = fma(gated_hc_q4_dot8(packed[r3 * packed_stride + w_off], a0, a1, 0.0f),
                          gated_hc_bf16_to_f32(scales[r3 * group_stride + g_off]),
                          fma(sum_x, gated_hc_bf16_to_f32(biases[r3 * group_stride + g_off]), total.w));
        }
        const float4 up4 = simd_sum(total);
        if (lane == 0u) {
            const float4 g4 = 1.0f / (1.0f + exp(-up4));
            const float acc = fma(g4.x, normed[r0],
                              fma(g4.y, normed[r1],
                              fma(g4.z, normed[r2], g4.w * normed[r3])));
            out[d] = acc * p.inv_num_streams;
        }
        return;
    }

    float acc_mix = 0.0f;
    for (uint s = 0u; s < p.num_streams; ++s) {
        const ulong row = ulong(s) * ulong(p.hidden_size) + ulong(d);
        float tot = 0.0f;
        for (uint c8 = uint(lane); c8 < chunks8; c8 += 32u) {
            const ulong w_off = ulong(c8);
            const ulong g_off = ulong(c8 >> 3u);
            device const float* x_ptr = down_act + ulong(c8 * 8u);
            const float4 a0 = *reinterpret_cast<device const float4*>(x_ptr);
            const float4 a1 = *reinterpret_cast<device const float4*>(x_ptr + 4u);
            const float4 sx4 = a0 + a1;
            const float sum_x = (sx4.x + sx4.y) + (sx4.z + sx4.w);
            tot = fma(gated_hc_q4_dot8(packed[row * packed_stride + w_off], a0, a1, 0.0f),
                      gated_hc_bf16_to_f32(scales[row * group_stride + g_off]),
                      fma(sum_x, gated_hc_bf16_to_f32(biases[row * group_stride + g_off]), tot));
        }
        const float up_s = simd_sum(tot);
        if (lane == 0u) {
            const float g = 1.0f / (1.0f + exp(-up_s));
            acc_mix = fma(g, normed[row], acc_mix);
        }
    }
    if (lane == 0u) {
        out[d] = acc_mix * p.inv_num_streams;
    }
}

// Single-token (`M = 1`) fused Q8G64 `input_mix_up [num_streams * hidden_size, lowrank]`
// + `hc_gated_mix` (`num_streams <= 8`, `lowrank % 64 == 0`, 0 B SRAM, 0 barriers):
// 1 simdgroup evaluates all `num_streams` gate rows `(s * hidden_size + d)` for column `d`
// sharing `down_act [lowrank]` in registers, and writes `mixed[d]` directly.
// Grid: `(ceil_div(hidden_size, 4), 1, 1)`, threadgroup: `(128, 1, 1)`.
kernel void hc_up_gated_mix_q8_g64_r1_f32(
    device const float* down_act [[buffer(0)]],
    device const float* normed [[buffer(1)]],
    device const uint* packed [[buffer(2)]],
    device const ushort* scales [[buffer(3)]],
    device const ushort* biases [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant HcUpGatedMixQ4Params& p [[buffer(6)]],
    uint tg_idx [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
    const uint d = tg_idx * 4u + uint(sg);
    if (d >= p.hidden_size || p.lowrank == 0u || (p.lowrank & 63u) != 0u || p.num_streams == 0u || p.num_streams > 8u) {
        return;
    }

    const ulong packed_stride = ulong(p.lowrank >> 2u);
    const ulong group_stride = ulong(p.lowrank >> 6u);
    const uint chunks8 = p.lowrank >> 3u;

    if (p.num_streams == 4u) {
        const ulong r0 = ulong(d);
        const ulong r1 = ulong(p.hidden_size) + r0;
        const ulong r2 = ulong(2u * p.hidden_size) + r0;
        const ulong r3 = ulong(3u * p.hidden_size) + r0;
        device const uint2* w0 = reinterpret_cast<device const uint2*>(packed + r0 * packed_stride);
        device const uint2* w1 = reinterpret_cast<device const uint2*>(packed + r1 * packed_stride);
        device const uint2* w2 = reinterpret_cast<device const uint2*>(packed + r2 * packed_stride);
        device const uint2* w3 = reinterpret_cast<device const uint2*>(packed + r3 * packed_stride);
        float4 total = float4(0.0f);
        for (uint c8 = uint(lane); c8 < chunks8; c8 += 32u) {
            const ulong g_off = ulong(c8 >> 3u);
            device const float* x_ptr = down_act + ulong(c8 * 8u);
            const float4 a0 = *reinterpret_cast<device const float4*>(x_ptr);
            const float4 a1 = *reinterpret_cast<device const float4*>(x_ptr + 4u);
            const float4 sx4 = a0 + a1;
            const float sum_x = (sx4.x + sx4.y) + (sx4.z + sx4.w);

            total.x = fma(gated_hc_q8_dot8(w0[c8], a0, a1),
                          gated_hc_bf16_to_f32(scales[r0 * group_stride + g_off]),
                          fma(sum_x, gated_hc_bf16_to_f32(biases[r0 * group_stride + g_off]), total.x));
            total.y = fma(gated_hc_q8_dot8(w1[c8], a0, a1),
                          gated_hc_bf16_to_f32(scales[r1 * group_stride + g_off]),
                          fma(sum_x, gated_hc_bf16_to_f32(biases[r1 * group_stride + g_off]), total.y));
            total.z = fma(gated_hc_q8_dot8(w2[c8], a0, a1),
                          gated_hc_bf16_to_f32(scales[r2 * group_stride + g_off]),
                          fma(sum_x, gated_hc_bf16_to_f32(biases[r2 * group_stride + g_off]), total.z));
            total.w = fma(gated_hc_q8_dot8(w3[c8], a0, a1),
                          gated_hc_bf16_to_f32(scales[r3 * group_stride + g_off]),
                          fma(sum_x, gated_hc_bf16_to_f32(biases[r3 * group_stride + g_off]), total.w));
        }
        const float4 up4 = simd_sum(total);
        if (lane == 0u) {
            const float4 g4 = 1.0f / (1.0f + exp(-up4));
            const float acc = fma(g4.x, normed[r0],
                              fma(g4.y, normed[r1],
                              fma(g4.z, normed[r2], g4.w * normed[r3])));
            out[d] = acc * p.inv_num_streams;
        }
        return;
    }

    float acc_mix = 0.0f;
    for (uint s = 0u; s < p.num_streams; ++s) {
        const ulong row = ulong(s) * ulong(p.hidden_size) + ulong(d);
        device const uint2* w_row = reinterpret_cast<device const uint2*>(packed + row * packed_stride);
        float tot = 0.0f;
        for (uint c8 = uint(lane); c8 < chunks8; c8 += 32u) {
            const ulong g_off = ulong(c8 >> 3u);
            device const float* x_ptr = down_act + ulong(c8 * 8u);
            const float4 a0 = *reinterpret_cast<device const float4*>(x_ptr);
            const float4 a1 = *reinterpret_cast<device const float4*>(x_ptr + 4u);
            const float4 sx4 = a0 + a1;
            const float sum_x = (sx4.x + sx4.y) + (sx4.z + sx4.w);
            tot = fma(gated_hc_q8_dot8(w_row[c8], a0, a1),
                      gated_hc_bf16_to_f32(scales[row * group_stride + g_off]),
                      fma(sum_x, gated_hc_bf16_to_f32(biases[row * group_stride + g_off]), tot));
        }
        const float up_s = simd_sum(tot);
        if (lane == 0u) {
            const float g = 1.0f / (1.0f + exp(-up_s));
            acc_mix = fma(g, normed[row], acc_mix);
        }
    }
    if (lane == 0u) {
        out[d] = acc_mix * p.inv_num_streams;
    }
}

// Single-token (`M = 1`) exact FP32 GDN prep (`k_head_dim == 128`, `conv_dim % 4 == 0`):
// Fuses 4-tap BF16 depthwise `conv1d_silu` + `[3, conv_dim]` `conv_state` update +
// warp-coalesced `normalize_qk` + `gdn_gates` (`a`, `b` -> `g`, `beta`) into 1 launch.
// Grid: `(ceil_div(conv_dim / 4, 128) + ceil_div(num_v_heads, 128), 1, 1)`, TG: `(128, 1, 1)`.
kernel void gdn_decode_prep_f32(
    device const float* qkv [[buffer(0)]],
    device const float* a [[buffer(1)]],
    device const float* b [[buffer(2)]],
    device const ushort* conv_weight [[buffer(3)]],
    device const float* a_log [[buffer(4)]],
    device const float* dt_bias [[buffer(5)]],
    device float* conv_out [[buffer(6)]],
    device float* conv_state [[buffer(7)]],
    device float* g_out [[buffer(8)]],
    device float* beta_out [[buffer(9)]],
    constant GdnDecodePrepParams& p [[buffer(10)]],
    uint tg_idx [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]) {
    const uint c_quads = p.conv_dim >> 2u;
    const uint conv_groups = (c_quads + 127u) >> 7u;

    if (tg_idx < conv_groups) {
        const uint qcol = tg_idx * 128u + tid;
        if (qcol >= c_quads) {
            return;
        }
        device const ushort4* w_ptr = reinterpret_cast<device const ushort4*>(conv_weight + qcol * 16u);
        const ushort4 wc0 = w_ptr[0];
        const ushort4 wc1 = w_ptr[1];
        const ushort4 wc2 = w_ptr[2];
        const ushort4 wc3 = w_ptr[3];
        const float4 w0 = as_type<float4>(uint4(wc0.x, wc1.x, wc2.x, wc3.x) << 16u);
        const float4 w1 = as_type<float4>(uint4(wc0.y, wc1.y, wc2.y, wc3.y) << 16u);
        const float4 w2 = as_type<float4>(uint4(wc0.z, wc1.z, wc2.z, wc3.z) << 16u);
        const float4 w3 = as_type<float4>(uint4(wc0.w, wc1.w, wc2.w, wc3.w) << 16u);

        device float4* st4 = reinterpret_cast<device float4*>(conv_state);
        const float4 s0 = st4[0u * c_quads + qcol];
        const float4 s1 = st4[1u * c_quads + qcol];
        const float4 s2 = st4[2u * c_quads + qcol];
        const float4 x3 = reinterpret_cast<device const float4*>(qkv)[qcol];

        st4[0u * c_quads + qcol] = s1;
        st4[1u * c_quads + qcol] = s2;
        st4[2u * c_quads + qcol] = x3;

        const float4 acc = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x3;
        float4 val = acc / (1.0f + exp(-acc));

        if (p.k_head_dim == 128u) {
            const uint q_quads = p.num_k_heads * 32u;
            const uint qk_quads = q_quads * 2u;
            if (qcol < qk_quads) {
                const float q_factor = p.inv_scale * p.inv_scale;
                const float rms_eps = p.eps * q_factor;
                const float factor = (qcol < q_quads) ? q_factor : p.inv_scale;
                const float sq = fma(val.x, val.x, fma(val.y, val.y, fma(val.z, val.z, val.w * val.w)));
                val *= factor * rsqrt(simd_sum(sq) * (1.0f / 128.0f) + rms_eps);
            }
        }
        reinterpret_cast<device float4*>(conv_out)[qcol] = val;
        return;
    }

    const uint hv = (tg_idx - conv_groups) * 128u + tid;
    if (hv < p.num_v_heads) {
        const float decay = a_log[hv];
        const float sp_in = a[hv] + dt_bias[hv];
        const float sp = (sp_in > 20.0f) ? sp_in : log(1.0f + exp(sp_in));
        g_out[hv] = exp(-exp(decay) * sp);
        beta_out[hv] = 1.0f / (1.0f + exp(-b[hv]));
    }
}

// Fused per-head `RMSNorm(delta_out, norm_weight, eps) * sigmoid(z)` -> FP32 `out` (`head_dim == 128`).
// Supports dense FP32 `z` (`z_bf16_stride == 0`) or strided BF16 `z` (`z_bf16_stride > 0`).
// Grid: `(ceil_div(heads, 4), rows, 1)`, threadgroup: `(128, 1, 1)`.
kernel void gdn_norm_sigmoid_f32(
    device const float* delta_out [[buffer(0)]],
    device const void* z_raw [[buffer(1)]],
    device const float* norm_weight [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant GdnNormSigmoidParams& p [[buffer(4)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
    const uint head = tgpig.x * 4u + uint(sg);
    const uint row = tgpig.y;
    if (row >= p.rows || head >= p.heads || p.head_dim != 128u) {
        return;
    }

    const uint cols = p.heads * 128u;
    const ulong base = ulong(row) * ulong(cols) + ulong(head * 128u);
    const uint off = uint(lane) * 4u;
    const float4 d4 = *reinterpret_cast<device const float4*>(delta_out + base + off);
    float4 z4;
    if (p.z_bf16_stride != 0u) {
        device const ushort* z_u16 = static_cast<device const ushort*>(z_raw)
            + ulong(row) * ulong(p.z_bf16_stride)
            + ulong(p.z_col_offset + head * 128u + off);
        z4 = as_type<float4>(uint4(*reinterpret_cast<device const ushort4*>(z_u16)) << 16u);
    } else {
        device const float* z_f32 = static_cast<device const float*>(z_raw);
        z4 = *reinterpret_cast<device const float4*>(z_f32 + base + off);
    }
    const float4 w4 = *reinterpret_cast<device const float4*>(norm_weight + off);
    const float sq = fma(d4.x, d4.x, fma(d4.y, d4.y, fma(d4.z, d4.z, d4.w * d4.w)));
    const float inv_rms = rsqrt(simd_sum(sq) * (1.0f / 128.0f) + p.eps);
    const float4 sig_z = 1.0f / (1.0f + exp(-z4));
    *reinterpret_cast<device float4*>(out + base + off) = (d4 * inv_rms) * w4 * sig_z;
}

// Fused per-head `RMSNorm(delta_out, norm_weight, eps) * sigmoid(z)` -> contiguous row-major
// raw `half4` `out_half` (`head_dim == 128`), feeding `q6/q8_matmul_sg_tensor_*` directly
// without an intermediate FP32 write + `f32_to_f16` conversion pass.
// Grid: `(ceil_div(heads, 4), rows, 1)`, threadgroup: `(128, 1, 1)`.
kernel void gdn_norm_sigmoid_to_f16(
    device const float* delta_out [[buffer(0)]],
    device const void* z_raw [[buffer(1)]],
    device const float* norm_weight [[buffer(2)]],
    device half* out_half [[buffer(3)]],
    constant GdnNormSigmoidParams& p [[buffer(4)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
    const uint head = tgpig.x * 4u + uint(sg);
    const uint row = tgpig.y;
    if (row >= p.rows || head >= p.heads || p.head_dim != 128u) {
        return;
    }

    const uint cols = p.heads * 128u;
    const ulong base = ulong(row) * ulong(cols) + ulong(head * 128u);
    const uint off = uint(lane) * 4u;
    const float4 d4 = *reinterpret_cast<device const float4*>(delta_out + base + off);
    float4 z4;
    if (p.z_bf16_stride != 0u) {
        device const ushort* z_u16 = static_cast<device const ushort*>(z_raw)
            + ulong(row) * ulong(p.z_bf16_stride)
            + ulong(p.z_col_offset + head * 128u + off);
        z4 = as_type<float4>(uint4(*reinterpret_cast<device const ushort4*>(z_u16)) << 16u);
    } else {
        device const float* z_f32 = static_cast<device const float*>(z_raw);
        z4 = *reinterpret_cast<device const float4*>(z_f32 + base + off);
    }
    const float4 w4 = *reinterpret_cast<device const float4*>(norm_weight + off);
    const float sq = fma(d4.x, d4.x, fma(d4.y, d4.y, fma(d4.z, d4.z, d4.w * d4.w)));
    const float inv_rms = rsqrt(simd_sum(sq) * (1.0f / 128.0f) + p.eps);
    const float4 sig_z = 1.0f / (1.0f + exp(-z4));
    const float4 y4 = (d4 * inv_rms) * w4 * sig_z;
    *reinterpret_cast<device half4*>(out_half + base + off) = half4(y4);
}

// Store 4 consecutive FP32 activations per sub-lane (`sub` in `0..16`, `16 * 4 = 64` group)
// in the exact MXU even/odd nibble-interleaved `half` + `float2(1.0, group_sum)` layout
// expected by `q4_matmul_w4a16_mxu_*` (bit-identical to `mxu_store_f16_g64_sub16`).
inline void gated_hc_store_f16_g64_sub16(
    float4 xv,
    uint row,
    uint cols,
    uint storage_rows,
    uint g,
    ushort sub,
    device half* x_half,
    device float2* scales) {
    const half4 hv = half4(xv);
    const uint ev_bits = as_type<uint>(half2(hv.x, hv.z));
    const uint od_bits = as_type<uint>(half2(hv.y, hv.w));
    const uint peer_ev = simd_shuffle_xor(ev_bits, 1u);
    const uint peer_od = simd_shuffle_xor(od_bits, 1u);
    const bool is_hi = (sub & 1u) != 0u;
    const uint tile = uint(sub >> 2u);
    const uint pair = uint((sub >> 1u) & 1u);
    const uint2 packed4 = is_hi ? uint2(peer_od, od_bits) : uint2(ev_bits, peer_ev);
    const ulong dst = ulong(row) * ulong(cols)
        + ulong(g * 64u + tile * 16u + (is_hi ? 8u : 0u) + pair * 4u);
    *reinterpret_cast<device uint2*>(x_half + dst) = packed4;
    float s = float(hv.x) + float(hv.y) + float(hv.z) + float(hv.w);
    for (ushort delta = 8u; delta > 0u; delta >>= 1u) {
        s += simd_shuffle_xor(s, delta);
    }
    if (sub == 0u) {
        scales[ulong(g) * ulong(storage_rows) + ulong(row)] = float2(1.0f, s);
    }
}

// Single-token (`M = 1`) 4-row register-shared x `SK = 4` Q4G64 GEMV + SiLU + inject gate:
// Grid: `(ceil_div(lowrank + inject_rows, 4), 1, 1)`, threadgroup: `(128, 1, 1)`.
// All 4 simdgroups in each TG cooperate via intra-TG `SK = 4` on the same 4 output rows
// (`r0..r0+3`), sharing each loaded `normed` `float4` pair across all 4 rows in registers
// (`4x` fewer `normed` L1 cache reads, `8 KiB` slice per SG, `64 B` TG SRAM).
kernel void hc_down_inject_q4_g64_r1_f32(
    device const float* normed [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const ushort* scales [[buffer(2)]],
    device const ushort* biases [[buffer(3)]],
    device float* down_out [[buffer(4)]],
    device float* inject_out [[buffer(5)]],
    constant HcDownInjectQ4Params& p [[buffer(6)]],
    uint tg_idx [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
    const uint total_out = p.lowrank + p.inject_rows;
    const uint r0 = tg_idx * 4u;
    if (r0 >= total_out || p.in_features == 0u || (p.in_features & 63u) != 0u) {
        return;
    }

    const ulong packed_stride = ulong(p.in_features >> 3u);
    const ulong group_stride = ulong(p.in_features >> 6u);
    const uint total_groups = p.in_features >> 6u;

    if (total_groups >= 4u) {
        threadgroup float4 sg_tot[4];
        const uint g_per_sg = (total_groups + 3u) >> 2u;
        const uint g_start = min(uint(sg) * g_per_sg, total_groups);
        const uint g_end = min(g_start + g_per_sg, total_groups);
        const uint c8_start = g_start * 8u;
        const uint c8_end = g_end * 8u;

        const uint r1 = min(r0 + 1u, total_out - 1u);
        const uint r2 = min(r0 + 2u, total_out - 1u);
        const uint r3 = min(r0 + 3u, total_out - 1u);
        device const uint* w0 = packed + ulong(r0) * packed_stride;
        device const uint* w1 = packed + ulong(r1) * packed_stride;
        device const uint* w2 = packed + ulong(r2) * packed_stride;
        device const uint* w3 = packed + ulong(r3) * packed_stride;
        device const ushort* s0 = scales + ulong(r0) * group_stride;
        device const ushort* s1 = scales + ulong(r1) * group_stride;
        device const ushort* s2 = scales + ulong(r2) * group_stride;
        device const ushort* s3 = scales + ulong(r3) * group_stride;
        device const ushort* b0 = biases + ulong(r0) * group_stride;
        device const ushort* b1 = biases + ulong(r1) * group_stride;
        device const ushort* b2 = biases + ulong(r2) * group_stride;
        device const ushort* b3 = biases + ulong(r3) * group_stride;

        float4 tot = float4(0.0f);
        for (uint c8 = c8_start + uint(lane); c8 < c8_end; c8 += 32u) {
            const uint g_off = c8 >> 3u;
            device const float* x_ptr = normed + ulong(c8 * 8u);
            const float4 a0 = *reinterpret_cast<device const float4*>(x_ptr);
            const float4 a1 = *reinterpret_cast<device const float4*>(x_ptr + 4u);
            const float4 sx4 = a0 + a1;
            const float sum_x = (sx4.x + sx4.y) + (sx4.z + sx4.w);

            tot.x = fma(gated_hc_q4_dot8(w0[c8], a0, a1, 0.0f),
                        gated_hc_bf16_to_f32(s0[g_off]),
                        fma(sum_x, gated_hc_bf16_to_f32(b0[g_off]), tot.x));
            tot.y = fma(gated_hc_q4_dot8(w1[c8], a0, a1, 0.0f),
                        gated_hc_bf16_to_f32(s1[g_off]),
                        fma(sum_x, gated_hc_bf16_to_f32(b1[g_off]), tot.y));
            tot.z = fma(gated_hc_q4_dot8(w2[c8], a0, a1, 0.0f),
                        gated_hc_bf16_to_f32(s2[g_off]),
                        fma(sum_x, gated_hc_bf16_to_f32(b2[g_off]), tot.z));
            tot.w = fma(gated_hc_q4_dot8(w3[c8], a0, a1, 0.0f),
                        gated_hc_bf16_to_f32(s3[g_off]),
                        fma(sum_x, gated_hc_bf16_to_f32(b3[g_off]), tot.w));
        }
        tot = simd_sum(tot);
        if (lane == 0u) {
            sg_tot[sg] = tot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u && lane < 4u) {
            const uint row = r0 + uint(lane);
            if (row < total_out) {
                const float4 sum4 = (sg_tot[0] + sg_tot[1]) + (sg_tot[2] + sg_tot[3]);
                const float dot = sum4[lane];
                const float v = dot * p.inv_scale;
                if (row < p.lowrank) {
                    down_out[row] = v / (1.0f + exp(-v));
                } else {
                    inject_out[row - p.lowrank] = 2.0f / (1.0f + exp(-v));
                }
            }
        }
        return;
    }

    const uint row = r0 + uint(sg);
    if (row >= total_out) {
        return;
    }
    const uint chunks8 = p.in_features >> 3u;
    device const uint* w_row = packed + ulong(row) * packed_stride;
    device const ushort* s_row = scales + ulong(row) * group_stride;
    device const ushort* b_row = biases + ulong(row) * group_stride;

    float tot = 0.0f;
    for (uint c8 = uint(lane); c8 < chunks8; c8 += 32u) {
        const uint g_off = c8 >> 3u;
        device const float* x_ptr = normed + ulong(c8 * 8u);
        const float4 a0 = *reinterpret_cast<device const float4*>(x_ptr);
        const float4 a1 = *reinterpret_cast<device const float4*>(x_ptr + 4u);
        const float4 sx4 = a0 + a1;
        const float sum_x = (sx4.x + sx4.y) + (sx4.z + sx4.w);
        tot = fma(gated_hc_q4_dot8(w_row[c8], a0, a1, 0.0f),
                  gated_hc_bf16_to_f32(s_row[g_off]),
                  fma(sum_x, gated_hc_bf16_to_f32(b_row[g_off]), tot));
    }
    const float dot = simd_sum(tot);
    if (lane == 0u) {
        const float v = dot * p.inv_scale;
        if (row < p.lowrank) {
            down_out[row] = v / (1.0f + exp(-v));
        } else {
            inject_out[row - p.lowrank] = 2.0f / (1.0f + exp(-v));
        }
    }
}

// Single-token (`M = 1`) 4-row register-shared x `SK = 4` Q8G64 GEMV + SiLU + inject gate:
// Supports `Folded` (`inject_is_bf16 == 0`, Q8G64 rows `[0..lowrank + inject_rows)`),
// `Separate` (`inject_is_bf16 != 0`, Q8G64 down rows `[0..lowrank)` + BF16 inject rows
// `[0..inject_rows)` from `inject_bf16`), and `MixOnly` (`inject_rows == 0`).
// Grid: `(ceil_div(lowrank + inject_rows, 4), 1, 1)`, threadgroup: `(128, 1, 1)`.
kernel void hc_down_inject_q8_g64_r1_f32(
    device const float* normed [[buffer(0)]],
    device const uint* packed [[buffer(1)]],
    device const ushort* scales [[buffer(2)]],
    device const ushort* biases [[buffer(3)]],
    device const ushort* inject_bf16 [[buffer(4)]],
    device float* down_out [[buffer(5)]],
    device float* inject_out [[buffer(6)]],
    constant HcDownInjectQ8Params& p [[buffer(7)]],
    uint tg_idx [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
    const uint total_out = p.lowrank + p.inject_rows;
    const uint r0 = tg_idx * 4u;
    if (r0 >= total_out || p.lowrank == 0u || p.in_features == 0u || (p.in_features & 63u) != 0u) {
        return;
    }

    const ulong packed_stride = ulong(p.in_features >> 2u);
    const ulong group_stride = ulong(p.in_features >> 6u);
    const uint total_groups = p.in_features >> 6u;

    if (total_groups >= 4u) {
        threadgroup float4 sg_tot[4];
        const uint g_per_sg = (total_groups + 3u) >> 2u;
        const uint g_start = min(uint(sg) * g_per_sg, total_groups);
        const uint g_end = min(g_start + g_per_sg, total_groups);
        const uint c8_start = g_start * 8u;
        const uint c8_end = g_end * 8u;

        float4 tot = float4(0.0f);
        if (p.inject_is_bf16 == 0u || p.inject_rows == 0u || r0 + 3u < p.lowrank) {
            const uint q8_rows = (p.inject_is_bf16 != 0u) ? p.lowrank : total_out;
            const uint r1 = min(r0 + 1u, q8_rows - 1u);
            const uint r2 = min(r0 + 2u, q8_rows - 1u);
            const uint r3 = min(r0 + 3u, q8_rows - 1u);
            device const uint2* w0 = reinterpret_cast<device const uint2*>(packed + ulong(r0) * packed_stride);
            device const uint2* w1 = reinterpret_cast<device const uint2*>(packed + ulong(r1) * packed_stride);
            device const uint2* w2 = reinterpret_cast<device const uint2*>(packed + ulong(r2) * packed_stride);
            device const uint2* w3 = reinterpret_cast<device const uint2*>(packed + ulong(r3) * packed_stride);
            device const ushort* s0 = scales + ulong(r0) * group_stride;
            device const ushort* s1 = scales + ulong(r1) * group_stride;
            device const ushort* s2 = scales + ulong(r2) * group_stride;
            device const ushort* s3 = scales + ulong(r3) * group_stride;
            device const ushort* b0 = biases + ulong(r0) * group_stride;
            device const ushort* b1 = biases + ulong(r1) * group_stride;
            device const ushort* b2 = biases + ulong(r2) * group_stride;
            device const ushort* b3 = biases + ulong(r3) * group_stride;

            for (uint c8 = c8_start + uint(lane); c8 < c8_end; c8 += 32u) {
                const uint g_off = c8 >> 3u;
                device const float* x_ptr = normed + ulong(c8 * 8u);
                const float4 a0 = *reinterpret_cast<device const float4*>(x_ptr);
                const float4 a1 = *reinterpret_cast<device const float4*>(x_ptr + 4u);
                const float4 sx4 = a0 + a1;
                const float sum_x = (sx4.x + sx4.y) + (sx4.z + sx4.w);

                tot.x = fma(gated_hc_q8_dot8(w0[c8], a0, a1),
                            gated_hc_bf16_to_f32(s0[g_off]),
                            fma(sum_x, gated_hc_bf16_to_f32(b0[g_off]), tot.x));
                tot.y = fma(gated_hc_q8_dot8(w1[c8], a0, a1),
                            gated_hc_bf16_to_f32(s1[g_off]),
                            fma(sum_x, gated_hc_bf16_to_f32(b1[g_off]), tot.y));
                tot.z = fma(gated_hc_q8_dot8(w2[c8], a0, a1),
                            gated_hc_bf16_to_f32(s2[g_off]),
                            fma(sum_x, gated_hc_bf16_to_f32(b2[g_off]), tot.z));
                tot.w = fma(gated_hc_q8_dot8(w3[c8], a0, a1),
                            gated_hc_bf16_to_f32(s3[g_off]),
                            fma(sum_x, gated_hc_bf16_to_f32(b3[g_off]), tot.w));
            }
        } else if (r0 >= p.lowrank) {
            const uint i0 = r0 - p.lowrank;
            const uint i1 = min(i0 + 1u, p.inject_rows - 1u);
            const uint i2 = min(i0 + 2u, p.inject_rows - 1u);
            const uint i3 = min(i0 + 3u, p.inject_rows - 1u);
            device const ushort4* w0 = reinterpret_cast<device const ushort4*>(
                inject_bf16 + ulong(i0) * ulong(p.in_features));
            device const ushort4* w1 = reinterpret_cast<device const ushort4*>(
                inject_bf16 + ulong(i1) * ulong(p.in_features));
            device const ushort4* w2 = reinterpret_cast<device const ushort4*>(
                inject_bf16 + ulong(i2) * ulong(p.in_features));
            device const ushort4* w3 = reinterpret_cast<device const ushort4*>(
                inject_bf16 + ulong(i3) * ulong(p.in_features));

            for (uint c8 = c8_start + uint(lane); c8 < c8_end; c8 += 32u) {
                device const float* x_ptr = normed + ulong(c8 * 8u);
                const float4 a0 = *reinterpret_cast<device const float4*>(x_ptr);
                const float4 a1 = *reinterpret_cast<device const float4*>(x_ptr + 4u);
                const uint u4_0 = c8 * 2u;
                const uint u4_1 = u4_0 + 1u;
                tot.x += gated_hc_bf16_dot8(w0[u4_0], w0[u4_1], a0, a1);
                tot.y += gated_hc_bf16_dot8(w1[u4_0], w1[u4_1], a0, a1);
                tot.z += gated_hc_bf16_dot8(w2[u4_0], w2[u4_1], a0, a1);
                tot.w += gated_hc_bf16_dot8(w3[u4_0], w3[u4_1], a0, a1);
            }
        } else {
            for (uint c8 = c8_start + uint(lane); c8 < c8_end; c8 += 32u) {
                const uint g_off = c8 >> 3u;
                device const float* x_ptr = normed + ulong(c8 * 8u);
                const float4 a0 = *reinterpret_cast<device const float4*>(x_ptr);
                const float4 a1 = *reinterpret_cast<device const float4*>(x_ptr + 4u);
                const float4 sx4 = a0 + a1;
                const float sum_x = (sx4.x + sx4.y) + (sx4.z + sx4.w);
                const uint u4_0 = c8 * 2u;
                const uint u4_1 = u4_0 + 1u;
                #pragma unroll
                for (uint k = 0u; k < 4u; ++k) {
                    const uint rk = r0 + k;
                    if (rk < p.lowrank) {
                        device const uint2* wk = reinterpret_cast<device const uint2*>(
                            packed + ulong(rk) * packed_stride);
                        const float sc = gated_hc_bf16_to_f32(scales[ulong(rk) * group_stride + g_off]);
                        const float bi = gated_hc_bf16_to_f32(biases[ulong(rk) * group_stride + g_off]);
                        tot[k] = fma(gated_hc_q8_dot8(wk[c8], a0, a1), sc, fma(sum_x, bi, tot[k]));
                    } else if (rk < total_out) {
                        device const ushort4* wk = reinterpret_cast<device const ushort4*>(
                            inject_bf16 + ulong(rk - p.lowrank) * ulong(p.in_features));
                        tot[k] += gated_hc_bf16_dot8(wk[u4_0], wk[u4_1], a0, a1);
                    }
                }
            }
        }
        tot = simd_sum(tot);
        if (lane == 0u) {
            sg_tot[sg] = tot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u && lane < 4u) {
            const uint row = r0 + uint(lane);
            if (row < total_out) {
                const float4 sum4 = (sg_tot[0] + sg_tot[1]) + (sg_tot[2] + sg_tot[3]);
                const float dot = sum4[lane];
                const float v = dot * p.inv_scale;
                if (row < p.lowrank) {
                    down_out[row] = v / (1.0f + exp(-v));
                } else {
                    inject_out[row - p.lowrank] = 2.0f / (1.0f + exp(-v));
                }
            }
        }
        return;
    }

    const uint row = r0 + uint(sg);
    if (row >= total_out) {
        return;
    }
    const uint chunks8 = p.in_features >> 3u;
    float tot = 0.0f;
    if (p.inject_is_bf16 != 0u && row >= p.lowrank) {
        device const ushort4* w_bf16 = reinterpret_cast<device const ushort4*>(
            inject_bf16 + ulong(row - p.lowrank) * ulong(p.in_features));
        for (uint c8 = uint(lane); c8 < chunks8; c8 += 32u) {
            device const float* x_ptr = normed + ulong(c8 * 8u);
            const float4 a0 = *reinterpret_cast<device const float4*>(x_ptr);
            const float4 a1 = *reinterpret_cast<device const float4*>(x_ptr + 4u);
            const uint u4_0 = c8 * 2u;
            tot += gated_hc_bf16_dot8(w_bf16[u4_0], w_bf16[u4_0 + 1u], a0, a1);
        }
    } else {
        device const uint2* w_row = reinterpret_cast<device const uint2*>(
            packed + ulong(row) * packed_stride);
        device const ushort* s_row = scales + ulong(row) * group_stride;
        device const ushort* b_row = biases + ulong(row) * group_stride;
        for (uint c8 = uint(lane); c8 < chunks8; c8 += 32u) {
            const uint g_off = c8 >> 3u;
            device const float* x_ptr = normed + ulong(c8 * 8u);
            const float4 a0 = *reinterpret_cast<device const float4*>(x_ptr);
            const float4 a1 = *reinterpret_cast<device const float4*>(x_ptr + 4u);
            const float4 sx4 = a0 + a1;
            const float sum_x = (sx4.x + sx4.y) + (sx4.z + sx4.w);
            tot = fma(gated_hc_q8_dot8(w_row[c8], a0, a1),
                      gated_hc_bf16_to_f32(s_row[g_off]),
                      fma(sum_x, gated_hc_bf16_to_f32(b_row[g_off]), tot));
        }
    }
    const float dot = simd_sum(tot);
    if (lane == 0u) {
        const float v = dot * p.inv_scale;
        if (row < p.lowrank) {
            down_out[row] = v / (1.0f + exp(-v));
        } else {
            inject_out[row - p.lowrank] = 2.0f / (1.0f + exp(-v));
        }
    }
}

// Fused `hc_inject_scale_add` + `grouped_rmsnorm` + MXU `f16_g64` quantizer (`hidden_size <= 2048`,
// `hidden_size % 64 == 0`, `threads == 256`): writes `hyper_out`, FP32 `norm_out`, AND
// MXU-interleaved `(norm_half, norm_scales)` in a single pass with zero extra barriers.
kernel void hc_inject_scale_add_rmsnorm_f16_g64(
    device const float* hyper_in [[buffer(0)]],
    device const float* branch [[buffer(1)]],
    device const float* inject_w [[buffer(2)]],
    device const float* norm_weight [[buffer(3)]],
    device float* hyper_out [[buffer(4)]],
    device float* norm_out [[buffer(5)]],
    device half* norm_half [[buffer(6)]],
    device float2* norm_scales [[buffer(7)]],
    constant HcInjectRmsNormF16Params& p [[buffer(8)]],
    uint tg_idx [[threadgroup_position_in_grid]],
    uint lane [[thread_position_in_threadgroup]]) {
    const uint total_rows = p.tokens * p.num_streams;
    const uint width = p.hidden_size;
    if (tg_idx >= total_rows || (width & 63u) != 0u || width > 2048u) {
        return;
    }
    const uint t = tg_idx / p.num_streams;
    const uint s = tg_idx % p.num_streams;
    const uint total_cols = p.num_streams * width;
    const uint stream_groups = width >> 6u;
    const float w_s = inject_w[tg_idx];

    device const float4* hs4 = reinterpret_cast<device const float4*>(hyper_in + ulong(tg_idx) * ulong(width));
    device const float4* bs4 = reinterpret_cast<device const float4*>(branch + ulong(t) * ulong(width));
    device const float4* nw4 = reinterpret_cast<device const float4*>(norm_weight + ulong(s) * ulong(width));
    device float4* hd4 = reinterpret_cast<device float4*>(hyper_out + ulong(tg_idx) * ulong(width));
    device float4* nd4 = reinterpret_cast<device float4*>(norm_out + ulong(tg_idx) * ulong(width));

    threadgroup float simd_totals[GATED_HC_MAX_SIMDGROUPS];
    const uint quads = width >> 2u;
    float partial = 0.0f;
    float4 u0 = float4(0.0f);
    float4 u1 = float4(0.0f);
    if (lane < quads) {
        u0 = fma(bs4[lane], w_s, hs4[lane]);
        hd4[lane] = u0;
        partial = fma(u0.x, u0.x, fma(u0.y, u0.y, fma(u0.z, u0.z, u0.w * u0.w)));
    }
    const uint q1 = 256u + lane;
    if (q1 < quads) {
        u1 = fma(bs4[q1], w_s, hs4[q1]);
        hd4[q1] = u1;
        partial = fma(u1.x, u1.x, fma(u1.y, u1.y, fma(u1.z, u1.z, fma(u1.w, u1.w, partial))));
    }
    partial = simd_sum(partial);
    if ((lane & 31u) == 0u) {
        simd_totals[lane >> 5u] = partial;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint sg_lane = lane & 31u;
    const float sum = simd_sum(sg_lane < 8u ? simd_totals[sg_lane] : 0.0f);
    const float inv_rms = rsqrt(sum / float(width) + p.eps);
    const ushort sub = ushort(lane & 15u);
    if (lane < quads) {
        const float4 n0 = (u0 * inv_rms) * nw4[lane];
        nd4[lane] = n0;
        const uint g0 = s * stream_groups + (lane >> 4u);
        gated_hc_store_f16_g64_sub16(n0, t, total_cols, p.storage_rows, g0, sub, norm_half, norm_scales);
    }
    if (q1 < quads) {
        const float4 n1 = (u1 * inv_rms) * nw4[q1];
        nd4[q1] = n1;
        const uint g1 = s * stream_groups + 16u + (lane >> 4u);
        gated_hc_store_f16_g64_sub16(n1, t, total_cols, p.storage_rows, g1, sub, norm_half, norm_scales);
    }
}

// Fused folded HC `[tokens, lowrank + num_streams]` SiLU down-scale -> MXU `(down_half, down_scales)`
// + `2 * sigmoid` `inject_out` (`lowrank % 64 == 0`, `num_streams <= 16`).
// Grid: `(lowrank / 64, tokens, 1)`, threadgroup: `(32, 1, 1)` (`1` warp per `(g, row)`,
// 2 half-warps cooperating across `k_splits` via `simd_shuffle_xor(..., 16)` with zero barriers).
kernel void hc_split_silu_inject_to_f16_g64(
    device const float* src [[buffer(0)]],
    device half* down_half [[buffer(1)]],
    device float2* down_scales [[buffer(2)]],
    device float* inject_out [[buffer(3)]],
    constant HcSplitSiluInjectF16Params& p [[buffer(4)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint g = tgpig.x;
    const uint row = tgpig.y;
    if (g >= (p.lowrank >> 6u) || row >= p.tokens) {
        return;
    }
    const ushort sub = ushort(tid & 15u);
    const uint half_id = tid >> 4u;
    const uint col = g * 64u + uint(sub) * 4u;
    const uint k_splits = max(p.k_splits, 1u);
    const ulong split_stride = ulong(p.tokens) * ulong(p.src_stride);
    device const float* s_row = src + ulong(row) * ulong(p.src_stride);

    float4 sum4 = float4(0.0f);
    for (uint ks = half_id; ks < k_splits; ks += 2u) {
        device const float* sp = s_row + ulong(ks) * split_stride + ulong(col);
        sum4 += float4(sp[0], sp[1], sp[2], sp[3]);
    }
    sum4 += simd_shuffle_xor(sum4, ushort(16));

    const float4 raw4 = sum4 * p.inv_scale;
    const float4 act4 = raw4 / (1.0f + exp(-raw4));
    const half4 hv = half4(act4);
    const uint ev_bits = as_type<uint>(half2(hv.x, hv.z));
    const uint od_bits = as_type<uint>(half2(hv.y, hv.w));
    const uint peer_ev = simd_shuffle_xor(ev_bits, 1u);
    const uint peer_od = simd_shuffle_xor(od_bits, 1u);
    float s = float(hv.x) + float(hv.y) + float(hv.z) + float(hv.w);
    for (ushort delta = 8u; delta > 0u; delta >>= 1u) {
        s += simd_shuffle_xor(s, delta);
    }
    if (half_id == 0u) {
        const bool is_hi = (sub & 1u) != 0u;
        const uint tile = uint(sub >> 2u);
        const uint pair = uint((sub >> 1u) & 1u);
        const uint2 packed4 = is_hi ? uint2(peer_od, od_bits) : uint2(ev_bits, peer_ev);
        const ulong dst = ulong(row) * ulong(p.lowrank)
            + ulong(g * 64u + tile * 16u + (is_hi ? 8u : 0u) + pair * 4u);
        *reinterpret_cast<device uint2*>(down_half + dst) = packed4;
        if (sub == 0u) {
            down_scales[ulong(g) * ulong(p.storage_rows) + ulong(row)] = float2(1.0f, s);
        }
    }

    if (g == 0u && p.num_streams > 0u) {
        float sum_iv = 0.0f;
        if (uint(sub) < p.num_streams) {
            for (uint ks = half_id; ks < k_splits; ks += 2u) {
                sum_iv += s_row[ulong(ks) * split_stride + ulong(p.lowrank + uint(sub))];
            }
        }
        sum_iv += simd_shuffle_xor(sum_iv, ushort(16));
        if (half_id == 0u && uint(sub) < p.num_streams) {
            const float iv = sum_iv * p.inv_scale;
            inject_out[ulong(row) * ulong(p.num_streams) + ulong(sub)] = 2.0f / (1.0f + exp(-iv));
        }
    }
}

// Like `hc_inject_scale_add_rmsnorm_f16_g64`, writing contiguous row-major `half4` into
// `norm_half` (for raw-FP16 TensorOps consumers such as `q8_matmul_sg_tensor_m16_sk8_part`).
kernel void hc_inject_scale_add_rmsnorm_f16(
    device const float* hyper_in [[buffer(0)]],
    device const float* branch [[buffer(1)]],
    device const float* inject_w [[buffer(2)]],
    device const float* norm_weight [[buffer(3)]],
    device float* hyper_out [[buffer(4)]],
    device float* norm_out [[buffer(5)]],
    device half4* norm_half [[buffer(6)]],
    constant HcInjectRmsNormF16Params& p [[buffer(7)]],
    uint tg_idx [[threadgroup_position_in_grid]],
    uint lane [[thread_position_in_threadgroup]]) {
    const uint total_rows = p.tokens * p.num_streams;
    const uint width = p.hidden_size;
    if (tg_idx >= total_rows || (width & 63u) != 0u || width > 2048u) {
        return;
    }
    const uint t = tg_idx / p.num_streams;
    const uint s = tg_idx % p.num_streams;
    const float w_s = inject_w[tg_idx];

    device const float4* hs4 = reinterpret_cast<device const float4*>(hyper_in + ulong(tg_idx) * ulong(width));
    device const float4* bs4 = reinterpret_cast<device const float4*>(branch + ulong(t) * ulong(width));
    device const float4* nw4 = reinterpret_cast<device const float4*>(norm_weight + ulong(s) * ulong(width));
    device float4* hd4 = reinterpret_cast<device float4*>(hyper_out + ulong(tg_idx) * ulong(width));
    device float4* nd4 = reinterpret_cast<device float4*>(norm_out + ulong(tg_idx) * ulong(width));
    const uint quads = width >> 2u;
    device half4* nh4 = norm_half + ulong(tg_idx) * ulong(quads);

    threadgroup float simd_totals[GATED_HC_MAX_SIMDGROUPS];
    float partial = 0.0f;
    float4 u0 = float4(0.0f);
    float4 u1 = float4(0.0f);
    if (lane < quads) {
        u0 = fma(bs4[lane], w_s, hs4[lane]);
        hd4[lane] = u0;
        partial = fma(u0.x, u0.x, fma(u0.y, u0.y, fma(u0.z, u0.z, fma(u0.w, u0.w, partial))));
    }
    const uint q1 = lane + 256u;
    if (q1 < quads) {
        u1 = fma(bs4[q1], w_s, hs4[q1]);
        hd4[q1] = u1;
        partial = fma(u1.x, u1.x, fma(u1.y, u1.y, fma(u1.z, u1.z, fma(u1.w, u1.w, partial))));
    }
    partial = simd_sum(partial);
    if ((lane & 31u) == 0u) {
        simd_totals[lane >> 5u] = partial;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint sg_lane = lane & 31u;
    const float sum = simd_sum(sg_lane < 8u ? simd_totals[sg_lane] : 0.0f);
    const float inv_rms = rsqrt(sum / float(width) + p.eps);
    const bool write_norm_f32 = (p.storage_rows & 0x80000000u) == 0u;
    if (lane < quads) {
        const float4 n0 = (u0 * inv_rms) * nw4[lane];
        if (write_norm_f32) {
            nd4[lane] = n0;
        }
        nh4[lane] = half4(n0);
    }
    if (q1 < quads) {
        const float4 n1 = (u1 * inv_rms) * nw4[q1];
        if (write_norm_f32) {
            nd4[q1] = n1;
        }
        nh4[q1] = half4(n1);
    }
}

// Like `hc_split_silu_inject_to_f16_g64`, reducing `k_splits` (`1..=8`) partial slabs and
// writing contiguous row-major `half4` into `down_half` for `hc_up_gated_mix_q8_g64_m16`.
kernel void hc_split_silu_inject_to_f16(
    device const float* src [[buffer(0)]],
    device half4* down_half [[buffer(1)]],
    device float* inject_out [[buffer(2)]],
    constant HcSplitSiluInjectF16Params& p [[buffer(3)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint g = tgpig.x;
    const uint row = tgpig.y;
    if (g >= (p.lowrank >> 6u) || row >= p.tokens) {
        return;
    }
    const ushort sub = ushort(tid & 15u);
    const uint half_id = tid >> 4u;
    const uint col = g * 64u + uint(sub) * 4u;
    const uint k_splits = max(p.k_splits, 1u);
    const ulong split_stride = ulong(p.tokens) * ulong(p.src_stride);
    device const float* s_row = src + ulong(row) * ulong(p.src_stride);

    float4 sum4 = float4(0.0f);
    for (uint ks = half_id; ks < k_splits; ks += 2u) {
        device const float* sp = s_row + ulong(ks) * split_stride + ulong(col);
        sum4 += float4(sp[0], sp[1], sp[2], sp[3]);
    }
    sum4 += simd_shuffle_xor(sum4, ushort(16));

    if (half_id == 0u) {
        const float4 raw4 = sum4 * p.inv_scale;
        const float4 act4 = raw4 / (1.0f + exp(-raw4));
        const ulong q_dst = ulong(row) * ulong(p.lowrank >> 2u) + ulong(g * 16u + uint(sub));
        down_half[q_dst] = half4(act4);
    }

    if (g == 0u && p.num_streams > 0u) {
        float sum_iv = 0.0f;
        if (uint(sub) < p.num_streams) {
            for (uint ks = half_id; ks < k_splits; ks += 2u) {
                sum_iv += s_row[ulong(ks) * split_stride + ulong(p.lowrank + uint(sub))];
            }
        }
        sum_iv += simd_shuffle_xor(sum_iv, ushort(16));
        if (half_id == 0u && uint(sub) < p.num_streams) {
            const float iv = sum_iv * p.inv_scale;
            inject_out[ulong(row) * ulong(p.num_streams) + ulong(sub)] = 2.0f / (1.0f + exp(-iv));
        }
    }
}

// Fused `hc_gated_mix` -> FP32 `mixed_out` + MXU `(mixed_half, mixed_scales)` (`hidden_size % 64 == 0`).
// Supports either FP32 (`up_is_bf16 == 0`) or BF16 (`up_is_bf16 != 0`) `up_gate` input.
// Grid: `(ceil_div(hidden_size / 64, 8), ceil_div(tokens, 4), 1)`, threadgroup: `(128, 1, 1)`.
kernel void hc_gated_mix_to_f16_g64(
    device const float4* normed [[buffer(0)]],
    device const void* up_gate_raw [[buffer(1)]],
    device float4* mixed_out [[buffer(2)]],
    device half* mixed_half [[buffer(3)]],
    device float2* mixed_scales [[buffer(4)]],
    constant HcGatedMixF16Params& p [[buffer(5)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint g = tgpig.x * 8u + (tid >> 4u);
    const ushort sub = ushort(tid & 15u);
    if (g >= (p.hidden_size >> 6u)) {
        return;
    }
    const uint quads = p.hidden_size >> 2u;
    const uint q = g * 16u + uint(sub);
    const uint r0 = tgpig.y * 4u;
    device const float4* up_f32 = static_cast<device const float4*>(up_gate_raw);
    device const ushort4* up_bf16 = static_cast<device const ushort4*>(up_gate_raw);
    for (uint r = 0u; r < 4u; ++r) {
        const uint row = r0 + r;
        if (row >= p.tokens) {
            break;
        }
        const ulong base = ulong(row) * ulong(p.num_streams) * ulong(quads) + ulong(q);
        float4 acc = float4(0.0f);
        if (p.up_is_bf16 != 0u) {
            for (uint s = 0u; s < p.num_streams; ++s) {
                const ulong idx = base + ulong(s) * ulong(quads);
                const float4 up4 = as_type<float4>(uint4(up_bf16[idx]) << 16u);
                const float4 gate = 1.0f / (1.0f + exp(-up4));
                acc = fma(gate, normed[idx], acc);
            }
        } else {
            for (uint s = 0u; s < p.num_streams; ++s) {
                const ulong idx = base + ulong(s) * ulong(quads);
                const float4 gate = 1.0f / (1.0f + exp(-up_f32[idx]));
                acc = fma(gate, normed[idx], acc);
            }
        }
        const float4 mixed4 = acc * p.inv_num_streams;
        mixed_out[ulong(row) * ulong(quads) + ulong(q)] = mixed4;
        gated_hc_store_f16_g64_sub16(mixed4, row, p.hidden_size, p.storage_rows, g, sub, mixed_half, mixed_scales);
    }
}

inline short2 gated_hc_mxu_coord(ushort lane) {
    const short qid = short(lane >> 2u);
    return short2(((qid & 2) | short(lane & 1u)) * 4, (qid & 4) | short((lane >> 1u) & 3u));
}

// Single-token (`M = 1`) 16-col half-warp single-wave 2D Split-K
// (`grid = (2 * ceil_div(out_features, 32), k_splits, 1)`, `TG = 256`)
// partial Q4G64 GEMV over MXU-repacked `down_and_inject` (`256 B/half-warp` 128B-cache-line
// coalesced `uint4` loads, `8` warps = `16` half-warps/TG, `512 B` SRAM -> single wave on 40 cores).
kernel void hc_down_inject_q4_mxu_part_g64_r1_f32(
    device const float* normed [[buffer(0)]],
    device const uint4* w_packed [[buffer(1)]],
    device const uint* w_meta [[buffer(2)]],
    device float* part_out [[buffer(3)]],
    constant HcDownInjectMxuPartParams& p [[buffer(4)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
    const uint n_block = tgpig.x >> 1u;
    const uint sub_half = tgpig.x & 1u;
    const uint ks = tgpig.y;
    const uint min_col = n_block * 32u + sub_half * 4u;
    if (ks >= p.k_splits || min_col >= p.out_features || p.in_features == 0u || (p.in_features & 63u) != 0u) {
        return;
    }

    const uint k_groups = p.in_features >> 6u;
    const uint k_groups_total = (p.k_groups_total != 0u) ? p.k_groups_total : k_groups;
    const bool zero_point = (p.flags & 2u) != 0u;
    const uint g_per_split = (k_groups + p.k_splits - 1u) / p.k_splits;
    const uint g_start = min(ks * g_per_split, k_groups);
    const uint g_end = min(g_start + g_per_split, k_groups);

    const uint half_id = uint(lane >> 4u);
    const ushort w_lane = ushort(sub_half * 16u + uint(lane & 15u));
    const short2 coord = gated_hc_mxu_coord(w_lane);
    const uint cx = uint(coord.x >> 2);
    const uint cy = uint(coord.y);
    const uint cy_local = cy & 3u;
    const bool is_odd = (cx & 1u) != 0u;

    device const uint4* w_blk = w_packed + ulong(n_block) * ulong(k_groups_total) * 64ul + ulong(w_lane);
    device const uint* m_blk = w_meta + ulong(n_block) * ulong(k_groups_total) * 32ul;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (uint g = g_start + uint(sg) * 2u + half_id; g < g_end; g += 16u) {
        const uint4 w_lo = w_blk[ulong(g) * 64ul];
        const uint4 w_hi = w_blk[ulong(g) * 64ul + 32ul];
        device const float* xp = normed + ulong(g * 64u + (cx >> 1u) * 8u);
        const float4 v00 = *reinterpret_cast<device const float4*>(xp + 0u);
        const float4 v01 = *reinterpret_cast<device const float4*>(xp + 4u);
        const float4 v10 = *reinterpret_cast<device const float4*>(xp + 16u);
        const float4 v11 = *reinterpret_cast<device const float4*>(xp + 20u);
        const float4 v20 = *reinterpret_cast<device const float4*>(xp + 32u);
        const float4 v21 = *reinterpret_cast<device const float4*>(xp + 36u);
        const float4 v30 = *reinterpret_cast<device const float4*>(xp + 48u);
        const float4 v31 = *reinterpret_cast<device const float4*>(xp + 52u);
        const float4 xt0 = is_odd ? float4(v00.y, v00.w, v01.y, v01.w) : float4(v00.x, v00.z, v01.x, v01.z);
        const float4 xt1 = is_odd ? float4(v10.y, v10.w, v11.y, v11.w) : float4(v10.x, v10.z, v11.x, v11.z);
        const float4 xt2 = is_odd ? float4(v20.y, v20.w, v21.y, v21.w) : float4(v20.x, v20.z, v21.x, v21.z);
        const float4 xt3 = is_odd ? float4(v30.y, v30.w, v31.y, v31.w) : float4(v30.x, v30.z, v31.x, v31.z);
        const float4 sx4 = (xt0 + xt1) + (xt2 + xt3);
        const float x_sum = (sx4.x + sx4.y) + (sx4.z + sx4.w);

        device const uint* m_g = m_blk + ulong(g) * 32ul;
        const float d0 = dot(float4(as_type<uchar4>(w_lo.x & 0x0f0f0f0fu)), xt0)
                       + dot(float4(as_type<uchar4>((w_lo.x >> 4u) & 0x0f0f0f0fu)), xt1)
                       + dot(float4(as_type<uchar4>(w_hi.x & 0x0f0f0f0fu)), xt2)
                       + dot(float4(as_type<uchar4>((w_hi.x >> 4u) & 0x0f0f0f0fu)), xt3);
        const float d1 = dot(float4(as_type<uchar4>(w_lo.y & 0x0f0f0f0fu)), xt0)
                       + dot(float4(as_type<uchar4>((w_lo.y >> 4u) & 0x0f0f0f0fu)), xt1)
                       + dot(float4(as_type<uchar4>(w_hi.y & 0x0f0f0f0fu)), xt2)
                       + dot(float4(as_type<uchar4>((w_hi.y >> 4u) & 0x0f0f0f0fu)), xt3);
        const float d2 = dot(float4(as_type<uchar4>(w_lo.z & 0x0f0f0f0fu)), xt0)
                       + dot(float4(as_type<uchar4>((w_lo.z >> 4u) & 0x0f0f0f0fu)), xt1)
                       + dot(float4(as_type<uchar4>(w_hi.z & 0x0f0f0f0fu)), xt2)
                       + dot(float4(as_type<uchar4>((w_hi.z >> 4u) & 0x0f0f0f0fu)), xt3);
        const float d3 = dot(float4(as_type<uchar4>(w_lo.w & 0x0f0f0f0fu)), xt0)
                       + dot(float4(as_type<uchar4>((w_lo.w >> 4u) & 0x0f0f0f0fu)), xt1)
                       + dot(float4(as_type<uchar4>(w_hi.w & 0x0f0f0f0fu)), xt2)
                       + dot(float4(as_type<uchar4>((w_hi.w >> 4u) & 0x0f0f0f0fu)), xt3);
        if (zero_point) {
            const uint sc_lo = m_g[cy];
            const uint sc_hi = m_g[cy + 8u];
            const uchar4 zp4 = as_type<uchar4>(m_g[16u + cy]);
            acc0 = fma(as_type<float>(sc_lo << 16u), d0 - float(128u - uint(zp4.x)) * x_sum, acc0);
            acc1 = fma(as_type<float>(sc_hi << 16u), d1 - float(128u - uint(zp4.y)) * x_sum, acc1);
            acc2 = fma(as_type<float>(sc_lo & 0xffff0000u), d2 - float(128u - uint(zp4.z)) * x_sum, acc2);
            acc3 = fma(as_type<float>(sc_hi & 0xffff0000u), d3 - float(128u - uint(zp4.w)) * x_sum, acc3);
        } else {
            const uint sb0 = m_g[cy];
            const uint sb1 = m_g[cy + 8u];
            const uint sb2 = m_g[cy + 16u];
            const uint sb3 = m_g[cy + 24u];
            acc0 = fma(as_type<float>(sb0 << 16u), d0, fma(as_type<float>(sb0 & 0xffff0000u), x_sum, acc0));
            acc1 = fma(as_type<float>(sb1 << 16u), d1, fma(as_type<float>(sb1 & 0xffff0000u), x_sum, acc1));
            acc2 = fma(as_type<float>(sb2 << 16u), d2, fma(as_type<float>(sb2 & 0xffff0000u), x_sum, acc2));
            acc3 = fma(as_type<float>(sb3 << 16u), d3, fma(as_type<float>(sb3 & 0xffff0000u), x_sum, acc3));
        }
    }

    threadgroup float shared_sum[8 * 16];
    acc0 += simd_shuffle_xor(acc0, ushort(1)); acc0 += simd_shuffle_xor(acc0, ushort(8)); acc0 += simd_shuffle_xor(acc0, ushort(16));
    acc1 += simd_shuffle_xor(acc1, ushort(1)); acc1 += simd_shuffle_xor(acc1, ushort(8)); acc1 += simd_shuffle_xor(acc1, ushort(16));
    acc2 += simd_shuffle_xor(acc2, ushort(1)); acc2 += simd_shuffle_xor(acc2, ushort(8)); acc2 += simd_shuffle_xor(acc2, ushort(16));
    acc3 += simd_shuffle_xor(acc3, ushort(1)); acc3 += simd_shuffle_xor(acc3, ushort(8)); acc3 += simd_shuffle_xor(acc3, ushort(16));
    if ((lane & 25u) == 0u) {
        const uint b = uint(sg) * 16u + cy_local;
        shared_sum[b]       = acc0;
        shared_sum[b + 4u]  = acc1;
        shared_sum[b + 8u]  = acc2;
        shared_sum[b + 12u] = acc3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u && lane < 16u) {
        const uint col = n_block * 32u + (uint(lane) >> 2u) * 8u + sub_half * 4u + (uint(lane) & 3u);
        if (col < p.out_features) {
            const uint part_stride = (p.out_features + 31u) & ~31u;
            part_out[ulong(ks) * ulong(part_stride) + ulong(col)] =
                ((shared_sum[0u * 16u + lane] + shared_sum[1u * 16u + lane])
               + (shared_sum[2u * 16u + lane] + shared_sum[3u * 16u + lane]))
              + ((shared_sum[4u * 16u + lane] + shared_sum[5u * 16u + lane])
               + (shared_sum[6u * 16u + lane] + shared_sum[7u * 16u + lane]));
        }
    }
}

// Single-token (`M = 1`) 16-col half-warp single-wave fused Split-K reduction + SiLU/inject-gate +
// MXU-repacked `input_mix_up` GEMV + `hc_gated_mix` (`hidden_size % 32 == 0`, `lowrank % 64 == 0`,
// `lowrank <= 512`, `num_streams <= 4`, `k_splits <= 8`).
// Grid: `(hidden_size / 16, 1, 1)`, threadgroup: `(256, 1, 1)` (`128` TGs <= `160` max co-resident
// TGs on 40 Apple10 cores = 1 single wave, `1,024` warps, `2.5 KiB` SRAM, 2 barriers, zero `alloca`).
kernel void hc_up_gated_mix_q4_mxu_g64_r1_f32(
    device const float* part_in [[buffer(0)]],
    device const float* normed [[buffer(1)]],
    device const uint4* w_packed [[buffer(2)]],
    device const uint* w_meta [[buffer(3)]],
    device float* mixed_out [[buffer(4)]],
    device float* inject_out [[buffer(5)]],
    constant HcUpGatedMixMxuParams& p [[buffer(6)]],
    uint tg_idx [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
    const uint hidden_blocks = p.hidden_size >> 5u;
    const uint n_block_hidden = tg_idx >> 1u;
    const uint sub_half = tg_idx & 1u;
    if (n_block_hidden >= hidden_blocks || p.num_streams == 0u || p.num_streams > 4u || p.lowrank == 0u
        || (p.lowrank & 63u) != 0u || p.lowrank > 512u || p.k_splits == 0u) {
        return;
    }

    const uint tid = uint(sg) * 32u + uint(lane);
    const uint part_stride = (p.lowrank + p.inject_rows + 31u) & ~31u;
    alignas(16) threadgroup float down_sram[512];
    threadgroup float shared_sum[8 * 16];

    for (uint c = tid; c < p.lowrank; c += 256u) {
        float sum_c = 0.0f;
        for (uint ks = 0u; ks < p.k_splits; ++ks) {
            sum_c += part_in[ulong(ks) * ulong(part_stride) + ulong(c)];
        }
        const float v = sum_c * p.inv_down_scale;
        down_sram[c] = v / (1.0f + exp(-v));
    }
    if (tg_idx == 0u && tid < p.inject_rows) {
        const uint inj_col = p.lowrank + tid;
        float sum_inj = 0.0f;
        for (uint ks = 0u; ks < p.k_splits; ++ks) {
            sum_inj += part_in[ulong(ks) * ulong(part_stride) + ulong(inj_col)];
        }
        const float iv = sum_inj * p.inv_down_scale;
        inject_out[tid] = 2.0f / (1.0f + exp(-iv));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint k_groups = p.lowrank >> 6u;
    const uint k_groups_total = (p.k_groups_total != 0u) ? p.k_groups_total : k_groups;
    const bool zero_point = (p.flags & 2u) != 0u;
    const uint half_id = uint(lane >> 4u);
    const ushort w_lane = ushort(sub_half * 16u + uint(lane & 15u));
    const short2 coord = gated_hc_mxu_coord(w_lane);
    const uint cx = uint(coord.x >> 2);
    const uint cy = uint(coord.y);
    const uint cy_local = cy & 3u;
    const bool is_odd = (cx & 1u) != 0u;

    const uint s = uint(sg) >> 1u;
    const uint k_sub = (uint(sg) & 1u) * 2u + half_id;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    if (s < p.num_streams) {
        const uint n_block = s * hidden_blocks + n_block_hidden;
        device const uint4* w_blk = w_packed + ulong(n_block) * ulong(k_groups_total) * 64ul + ulong(w_lane);
        device const uint* m_blk = w_meta + ulong(n_block) * ulong(k_groups_total) * 32ul;

        for (uint g = k_sub; g < k_groups; g += 4u) {
            const uint4 w_lo = w_blk[ulong(g) * 64ul];
            const uint4 w_hi = w_blk[ulong(g) * 64ul + 32ul];
            threadgroup const float4* ds4 = reinterpret_cast<threadgroup const float4*>(
                down_sram + (g * 64u + (cx >> 1u) * 8u));
            const float4 v00 = ds4[0], v01 = ds4[1];
            const float4 v10 = ds4[4], v11 = ds4[5];
            const float4 v20 = ds4[8], v21 = ds4[9];
            const float4 v30 = ds4[12], v31 = ds4[13];
            const float4 xt0 = is_odd ? float4(v00.y, v00.w, v01.y, v01.w) : float4(v00.x, v00.z, v01.x, v01.z);
            const float4 xt1 = is_odd ? float4(v10.y, v10.w, v11.y, v11.w) : float4(v10.x, v10.z, v11.x, v11.z);
            const float4 xt2 = is_odd ? float4(v20.y, v20.w, v21.y, v21.w) : float4(v20.x, v20.z, v21.x, v21.z);
            const float4 xt3 = is_odd ? float4(v30.y, v30.w, v31.y, v31.w) : float4(v30.x, v30.z, v31.x, v31.z);
            const float4 sx4 = (xt0 + xt1) + (xt2 + xt3);
            const float x_sum = (sx4.x + sx4.y) + (sx4.z + sx4.w);

            device const uint* m_g = m_blk + ulong(g) * 32ul;
            const float d0 = dot(float4(as_type<uchar4>(w_lo.x & 0x0f0f0f0fu)), xt0)
                           + dot(float4(as_type<uchar4>((w_lo.x >> 4u) & 0x0f0f0f0fu)), xt1)
                           + dot(float4(as_type<uchar4>(w_hi.x & 0x0f0f0f0fu)), xt2)
                           + dot(float4(as_type<uchar4>((w_hi.x >> 4u) & 0x0f0f0f0fu)), xt3);
            const float d1 = dot(float4(as_type<uchar4>(w_lo.y & 0x0f0f0f0fu)), xt0)
                           + dot(float4(as_type<uchar4>((w_lo.y >> 4u) & 0x0f0f0f0fu)), xt1)
                           + dot(float4(as_type<uchar4>(w_hi.y & 0x0f0f0f0fu)), xt2)
                           + dot(float4(as_type<uchar4>((w_hi.y >> 4u) & 0x0f0f0f0fu)), xt3);
            const float d2 = dot(float4(as_type<uchar4>(w_lo.z & 0x0f0f0f0fu)), xt0)
                           + dot(float4(as_type<uchar4>((w_lo.z >> 4u) & 0x0f0f0f0fu)), xt1)
                           + dot(float4(as_type<uchar4>(w_hi.z & 0x0f0f0f0fu)), xt2)
                           + dot(float4(as_type<uchar4>((w_hi.z >> 4u) & 0x0f0f0f0fu)), xt3);
            const float d3 = dot(float4(as_type<uchar4>(w_lo.w & 0x0f0f0f0fu)), xt0)
                           + dot(float4(as_type<uchar4>((w_lo.w >> 4u) & 0x0f0f0f0fu)), xt1)
                           + dot(float4(as_type<uchar4>(w_hi.w & 0x0f0f0f0fu)), xt2)
                           + dot(float4(as_type<uchar4>((w_hi.w >> 4u) & 0x0f0f0f0fu)), xt3);
            if (zero_point) {
                const uint sc_lo = m_g[cy];
                const uint sc_hi = m_g[cy + 8u];
                const uchar4 zp4 = as_type<uchar4>(m_g[16u + cy]);
                acc0 = fma(as_type<float>(sc_lo << 16u), d0 - float(128u - uint(zp4.x)) * x_sum, acc0);
                acc1 = fma(as_type<float>(sc_hi << 16u), d1 - float(128u - uint(zp4.y)) * x_sum, acc1);
                acc2 = fma(as_type<float>(sc_lo & 0xffff0000u), d2 - float(128u - uint(zp4.z)) * x_sum, acc2);
                acc3 = fma(as_type<float>(sc_hi & 0xffff0000u), d3 - float(128u - uint(zp4.w)) * x_sum, acc3);
            } else {
                const uint sb0 = m_g[cy];
                const uint sb1 = m_g[cy + 8u];
                const uint sb2 = m_g[cy + 16u];
                const uint sb3 = m_g[cy + 24u];
                acc0 = fma(as_type<float>(sb0 << 16u), d0, fma(as_type<float>(sb0 & 0xffff0000u), x_sum, acc0));
                acc1 = fma(as_type<float>(sb1 << 16u), d1, fma(as_type<float>(sb1 & 0xffff0000u), x_sum, acc1));
                acc2 = fma(as_type<float>(sb2 << 16u), d2, fma(as_type<float>(sb2 & 0xffff0000u), x_sum, acc2));
                acc3 = fma(as_type<float>(sb3 << 16u), d3, fma(as_type<float>(sb3 & 0xffff0000u), x_sum, acc3));
            }
        }
    }

    acc0 += simd_shuffle_xor(acc0, ushort(1)); acc0 += simd_shuffle_xor(acc0, ushort(8)); acc0 += simd_shuffle_xor(acc0, ushort(16));
    acc1 += simd_shuffle_xor(acc1, ushort(1)); acc1 += simd_shuffle_xor(acc1, ushort(8)); acc1 += simd_shuffle_xor(acc1, ushort(16));
    acc2 += simd_shuffle_xor(acc2, ushort(1)); acc2 += simd_shuffle_xor(acc2, ushort(8)); acc2 += simd_shuffle_xor(acc2, ushort(16));
    acc3 += simd_shuffle_xor(acc3, ushort(1)); acc3 += simd_shuffle_xor(acc3, ushort(8)); acc3 += simd_shuffle_xor(acc3, ushort(16));
    if ((lane & 25u) == 0u) {
        const uint b = uint(sg) * 16u + cy_local;
        shared_sum[b]       = acc0;
        shared_sum[b + 4u]  = acc1;
        shared_sum[b + 8u]  = acc2;
        shared_sum[b + 12u] = acc3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u && lane < 16u) {
        const uint col_d = n_block_hidden * 32u + (uint(lane) >> 2u) * 8u + sub_half * 4u + (uint(lane) & 3u);
        float acc_mix = 0.0f;
        for (uint st = 0u; st < p.num_streams; ++st) {
            const uint base = st * 32u + uint(lane);
            const float up_s = shared_sum[base] + shared_sum[base + 16u];
            const float gate = 1.0f / (1.0f + exp(-up_s));
            acc_mix = fma(gate, normed[ulong(st) * ulong(p.hidden_size) + ulong(col_d)], acc_mix);
        }
        mixed_out[col_d] = acc_mix * p.inv_num_streams;
    }
}

// Single-row per-lane GDN decode prep reading directly from a strided BF16 `qzba` buffer
// (`row_idx * row_stride`, layout `[qkv (conv_dim), z (z_cols), b (num_v_heads), a (num_v_heads)]`).
// Grid: `(ceil_div(conv_dim / 4, 128) + ceil_div(num_v_heads, 128), 1, 1)`, TG: `(128, 1, 1)`.
kernel void gdn_decode_prep_bf16_strided_f32(
    device const ushort* qzba_bf16 [[buffer(0)]],
    device const ushort* conv_weight [[buffer(1)]],
    device const float* a_log [[buffer(2)]],
    device const float* dt_bias [[buffer(3)]],
    device float* conv_out [[buffer(4)]],
    device float* conv_state [[buffer(5)]],
    device float* g_out [[buffer(6)]],
    device float* beta_out [[buffer(7)]],
    constant GdnDecodePrepBf16Params& p [[buffer(8)]],
    uint tg_idx [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]) {
    const uint c_quads = p.conv_dim >> 2u;
    const uint conv_groups = (c_quads + 127u) >> 7u;
    device const ushort* src_row = qzba_bf16 + ulong(p.row_idx) * ulong(p.row_stride);

    if (tg_idx < conv_groups) {
        const uint qcol = tg_idx * 128u + tid;
        if (qcol >= c_quads) {
            return;
        }
        device const ushort4* w_ptr = reinterpret_cast<device const ushort4*>(conv_weight + qcol * 16u);
        const ushort4 wc0 = w_ptr[0];
        const ushort4 wc1 = w_ptr[1];
        const ushort4 wc2 = w_ptr[2];
        const ushort4 wc3 = w_ptr[3];
        const float4 w0 = as_type<float4>(uint4(wc0.x, wc1.x, wc2.x, wc3.x) << 16u);
        const float4 w1 = as_type<float4>(uint4(wc0.y, wc1.y, wc2.y, wc3.y) << 16u);
        const float4 w2 = as_type<float4>(uint4(wc0.z, wc1.z, wc2.z, wc3.z) << 16u);
        const float4 w3 = as_type<float4>(uint4(wc0.w, wc1.w, wc2.w, wc3.w) << 16u);

        device float4* st4 = reinterpret_cast<device float4*>(conv_state);
        const float4 s0 = st4[0u * c_quads + qcol];
        const float4 s1 = st4[1u * c_quads + qcol];
        const float4 s2 = st4[2u * c_quads + qcol];
        const ushort4 u3 = reinterpret_cast<device const ushort4*>(src_row)[qcol];
        const float4 x3 = as_type<float4>(uint4(u3) << 16u);

        st4[0u * c_quads + qcol] = s1;
        st4[1u * c_quads + qcol] = s2;
        st4[2u * c_quads + qcol] = x3;

        const float4 acc = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x3;
        float4 val = acc / (1.0f + exp(-acc));

        if (p.k_head_dim == 128u) {
            const uint q_quads = p.num_k_heads * 32u;
            const uint qk_quads = q_quads * 2u;
            if (qcol < qk_quads) {
                const float q_factor = p.inv_scale * p.inv_scale;
                const float rms_eps = p.eps * q_factor;
                const float factor = (qcol < q_quads) ? q_factor : p.inv_scale;
                const float sq = fma(val.x, val.x, fma(val.y, val.y, fma(val.z, val.z, val.w * val.w)));
                val *= factor * rsqrt(simd_sum(sq) * (1.0f / 128.0f) + rms_eps);
            }
        }
        reinterpret_cast<device float4*>(conv_out + ulong(p.row_idx) * ulong(p.conv_dim))[qcol] = val;
        return;
    }

    const uint hv = (tg_idx - conv_groups) * 128u + tid;
    if (hv < p.num_v_heads) {
        const float b_val = gated_hc_bf16_to_f32(src_row[p.conv_dim + p.z_cols + hv]);
        const float a_val = gated_hc_bf16_to_f32(src_row[p.conv_dim + p.z_cols + p.num_v_heads + hv]);
        const float decay = a_log[hv];
        const float sp_in = a_val + dt_bias[hv];
        const float sp = (sp_in > 20.0f) ? sp_in : log(1.0f + exp(sp_in));
        const ulong g_idx = ulong(p.row_idx) * ulong(p.num_v_heads) + ulong(hv);
        g_out[g_idx] = exp(-exp(decay) * sp);
        beta_out[g_idx] = 1.0f / (1.0f + exp(-b_val));
    }
}

struct GdnDecodePrepBf16Batched8Params {
    uint num_lanes;
    uint conv_dim;
    uint z_cols;
    uint row_stride;
    uint num_v_heads;
    uint num_k_heads;
    uint k_head_dim;
    float inv_scale;
    float eps;
    uint row_idx0;
    uint row_idx1;
    uint row_idx2;
    uint row_idx3;
    uint row_idx4;
    uint row_idx5;
    uint row_idx6;
    uint row_idx7;
};

// Multi-lane (up to 8 concurrent decode sessions) GDN decode prep reading directly from
// strided BF16 `qzba` rows and advancing up to 8 independent per-session `conv_state` buffers
// in a single 2D dispatch (`grid = (conv_groups + gate_groups, num_lanes, 1)`, `TG = 128`).
kernel void gdn_decode_prep_bf16_batched8_f32(
    device const ushort* qzba_bf16 [[buffer(0)]],
    device const ushort* conv_weight [[buffer(1)]],
    device const float* a_log [[buffer(2)]],
    device const float* dt_bias [[buffer(3)]],
    device float* conv_state0 [[buffer(4)]],
    device float* conv_state1 [[buffer(5)]],
    device float* conv_state2 [[buffer(6)]],
    device float* conv_state3 [[buffer(7)]],
    device float* conv_state4 [[buffer(8)]],
    device float* conv_state5 [[buffer(9)]],
    device float* conv_state6 [[buffer(10)]],
    device float* conv_state7 [[buffer(11)]],
    device float* conv_out [[buffer(12)]],
    device float* g_out [[buffer(13)]],
    device float* beta_out [[buffer(14)]],
    constant GdnDecodePrepBf16Batched8Params& p [[buffer(15)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint tg_idx = tg_pos.x;
    const uint lane = tg_pos.y;
    if (lane >= p.num_lanes) {
        return;
    }

    uint row_idx = p.row_idx0;
    device float* conv_state = conv_state0;
    switch (lane) {
        case 0u: row_idx = p.row_idx0; conv_state = conv_state0; break;
        case 1u: row_idx = p.row_idx1; conv_state = conv_state1; break;
        case 2u: row_idx = p.row_idx2; conv_state = conv_state2; break;
        case 3u: row_idx = p.row_idx3; conv_state = conv_state3; break;
        case 4u: row_idx = p.row_idx4; conv_state = conv_state4; break;
        case 5u: row_idx = p.row_idx5; conv_state = conv_state5; break;
        case 6u: row_idx = p.row_idx6; conv_state = conv_state6; break;
        default: row_idx = p.row_idx7; conv_state = conv_state7; break;
    }

    const uint c_quads = p.conv_dim >> 2u;
    const uint conv_groups = (c_quads + 127u) >> 7u;
    device const ushort* src_row = qzba_bf16 + ulong(row_idx) * ulong(p.row_stride);

    if (tg_idx < conv_groups) {
        const uint qcol = tg_idx * 128u + tid;
        if (qcol >= c_quads) {
            return;
        }
        device const ushort4* w_ptr = reinterpret_cast<device const ushort4*>(conv_weight + qcol * 16u);
        const ushort4 wc0 = w_ptr[0];
        const ushort4 wc1 = w_ptr[1];
        const ushort4 wc2 = w_ptr[2];
        const ushort4 wc3 = w_ptr[3];
        const float4 w0 = as_type<float4>(uint4(wc0.x, wc1.x, wc2.x, wc3.x) << 16u);
        const float4 w1 = as_type<float4>(uint4(wc0.y, wc1.y, wc2.y, wc3.y) << 16u);
        const float4 w2 = as_type<float4>(uint4(wc0.z, wc1.z, wc2.z, wc3.z) << 16u);
        const float4 w3 = as_type<float4>(uint4(wc0.w, wc1.w, wc2.w, wc3.w) << 16u);

        device float4* st4 = reinterpret_cast<device float4*>(conv_state);
        const float4 s0 = st4[0u * c_quads + qcol];
        const float4 s1 = st4[1u * c_quads + qcol];
        const float4 s2 = st4[2u * c_quads + qcol];
        const ushort4 u3 = reinterpret_cast<device const ushort4*>(src_row)[qcol];
        const float4 x3 = as_type<float4>(uint4(u3) << 16u);

        st4[0u * c_quads + qcol] = s1;
        st4[1u * c_quads + qcol] = s2;
        st4[2u * c_quads + qcol] = x3;

        const float4 acc = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x3;
        float4 val = acc / (1.0f + exp(-acc));

        if (p.k_head_dim == 128u) {
            const uint q_quads = p.num_k_heads * 32u;
            const uint qk_quads = q_quads * 2u;
            if (qcol < qk_quads) {
                const float q_factor = p.inv_scale * p.inv_scale;
                const float rms_eps = p.eps * q_factor;
                const float factor = (qcol < q_quads) ? q_factor : p.inv_scale;
                const float sq = fma(val.x, val.x, fma(val.y, val.y, fma(val.z, val.z, val.w * val.w)));
                val *= factor * rsqrt(simd_sum(sq) * (1.0f / 128.0f) + rms_eps);
            }
        }
        reinterpret_cast<device float4*>(conv_out + ulong(row_idx) * ulong(p.conv_dim))[qcol] = val;
        return;
    }

    const uint hv = (tg_idx - conv_groups) * 128u + tid;
    if (hv < p.num_v_heads) {
        const float b_val = gated_hc_bf16_to_f32(src_row[p.conv_dim + p.z_cols + hv]);
        const float a_val = gated_hc_bf16_to_f32(src_row[p.conv_dim + p.z_cols + p.num_v_heads + hv]);
        const float decay = a_log[hv];
        const float sp_in = a_val + dt_bias[hv];
        const float sp = (sp_in > 20.0f) ? sp_in : log(1.0f + exp(sp_in));
        const ulong g_idx = ulong(row_idx) * ulong(p.num_v_heads) + ulong(hv);
        g_out[g_idx] = exp(-exp(decay) * sp);
        beta_out[g_idx] = 1.0f / (1.0f + exp(-b_val));
    }
}

struct GdnStepBatched8Params {
    uint num_lanes;
    uint value_heads;
    uint value_dim;
    uint key_dim;
    uint key_heads;
    uint key_total;
    uint row_idx0;
    uint row_idx1;
    uint row_idx2;
    uint row_idx3;
    uint row_idx4;
    uint row_idx5;
    uint row_idx6;
    uint row_idx7;
};

// Multi-lane (up to 8 concurrent decode sessions, `tokens = 1` per lane) gated delta recurrence.
// Fast path (`tpg.x == 128 && key_dim == 128 && value_dim % 16 == 0`): 4 simdgroups/TG, 4 value
// rows/simdgroup in named scalar registers (`s0_0..s3_3`, zero `alloca`), `grid = (value_heads,
// value_dim / 16, num_lanes)`. General fallback (`tpg.x == 32`): 1 simdgroup/row,
// `grid = (value_heads * value_dim, 1, num_lanes)`. Matches `gdn_step` bit-for-bit.
kernel void gdn_step_batched8_r1_f32(
    device const float* conv [[buffer(0)]],
    device const float* g [[buffer(1)]],
    device const float* beta [[buffer(2)]],
    device float* out [[buffer(3)]],
    device float* state0 [[buffer(4)]],
    device float* state1 [[buffer(5)]],
    device float* state2 [[buffer(6)]],
    device float* state3 [[buffer(7)]],
    device float* state4 [[buffer(8)]],
    device float* state5 [[buffer(9)]],
    device float* state6 [[buffer(10)]],
    device float* state7 [[buffer(11)]],
    constant GdnStepBatched8Params& p [[buffer(12)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint3 tpg [[threads_per_threadgroup]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint lane = group.z;
    if (lane >= p.num_lanes) {
        return;
    }

    uint row_idx = p.row_idx0;
    device float* state = state0;
    switch (lane) {
        case 0u: row_idx = p.row_idx0; state = state0; break;
        case 1u: row_idx = p.row_idx1; state = state1; break;
        case 2u: row_idx = p.row_idx2; state = state2; break;
        case 3u: row_idx = p.row_idx3; state = state3; break;
        case 4u: row_idx = p.row_idx4; state = state4; break;
        case 5u: row_idx = p.row_idx5; state = state5; break;
        case 6u: row_idx = p.row_idx6; state = state6; break;
        default: row_idx = p.row_idx7; state = state7; break;
    }

    const uint value_heads = p.value_heads;
    const uint value_dim = p.value_dim;
    const uint key_dim = p.key_dim;
    const uint raw_key_heads = p.key_heads;
    const bool tiled_kv = (raw_key_heads & GDN_TILED_KV_FLAG) != 0u;
    const uint key_heads = raw_key_heads & GDN_KEY_HEADS_MASK;
    const uint key_total = p.key_total;
    if (key_heads == 0u || (value_heads % key_heads) != 0u) {
        return;
    }
    const uint value_total = value_heads * value_dim;
    const uint conv_stride = 2u * key_total + value_total;

    device const float* base = conv + ulong(row_idx) * ulong(conv_stride);
    device const float* g_row = g + ulong(row_idx) * ulong(value_heads);
    device const float* beta_row = beta + ulong(row_idx) * ulong(value_heads);
    device float* out_row = out + ulong(row_idx) * ulong(value_total);

    if (tpg.x == 128u && key_dim == 128u && (value_dim % 16u) == 0u) {
        const uint sg = tid >> 5u;
        const uint l = tid & 31u;
        const uint head = group.x;
        const uint value_head = group.y * 16u + sg * 4u;
        if (head >= value_heads || value_head >= value_dim) {
            return;
        }

        const uint key_repeat = value_heads / key_heads;
        const uint key_head = tiled_kv ? (head % key_heads) : (head / key_repeat);
        device float* srow0 = state + ulong(head * value_dim + value_head + 0u) * 128ul;
        device float* srow1 = state + ulong(head * value_dim + value_head + 1u) * 128ul;
        device float* srow2 = state + ulong(head * value_dim + value_head + 2u) * 128ul;
        device float* srow3 = state + ulong(head * value_dim + value_head + 3u) * 128ul;

        float s0_0 = srow0[l + 0u], s0_1 = srow0[l + 32u], s0_2 = srow0[l + 64u], s0_3 = srow0[l + 96u];
        float s1_0 = srow1[l + 0u], s1_1 = srow1[l + 32u], s1_2 = srow1[l + 64u], s1_3 = srow1[l + 96u];
        float s2_0 = srow2[l + 0u], s2_1 = srow2[l + 32u], s2_2 = srow2[l + 64u], s2_3 = srow2[l + 96u];
        float s3_0 = srow3[l + 0u], s3_1 = srow3[l + 32u], s3_2 = srow3[l + 64u], s3_3 = srow3[l + 96u];

        device const float* q = base + key_head * 128u;
        device const float* k = base + key_total + key_head * 128u;
        const float q0 = q[l + 0u], q1 = q[l + 32u], q2 = q[l + 64u], q3 = q[l + 96u];
        const float k0 = k[l + 0u], k1 = k[l + 32u], k2 = k[l + 64u], k3 = k[l + 96u];
        const float decay = g_row[head];
        const float write = beta_row[head];

        float p0 = 0.0f;
        s0_0 *= decay; p0 = fma(k0, s0_0, p0);
        s0_1 *= decay; p0 = fma(k1, s0_1, p0);
        s0_2 *= decay; p0 = fma(k2, s0_2, p0);
        s0_3 *= decay; p0 = fma(k3, s0_3, p0);
        float p1 = 0.0f;
        s1_0 *= decay; p1 = fma(k0, s1_0, p1);
        s1_1 *= decay; p1 = fma(k1, s1_1, p1);
        s1_2 *= decay; p1 = fma(k2, s1_2, p1);
        s1_3 *= decay; p1 = fma(k3, s1_3, p1);
        float p2 = 0.0f;
        s2_0 *= decay; p2 = fma(k0, s2_0, p2);
        s2_1 *= decay; p2 = fma(k1, s2_1, p2);
        s2_2 *= decay; p2 = fma(k2, s2_2, p2);
        s2_3 *= decay; p2 = fma(k3, s2_3, p2);
        float p3 = 0.0f;
        s3_0 *= decay; p3 = fma(k0, s3_0, p3);
        s3_1 *= decay; p3 = fma(k1, s3_1, p3);
        s3_2 *= decay; p3 = fma(k2, s3_2, p3);
        s3_3 *= decay; p3 = fma(k3, s3_3, p3);
        const float memory0 = simd_sum(p0);
        const float memory1 = simd_sum(p1);
        const float memory2 = simd_sum(p2);
        const float memory3 = simd_sum(p3);

        const float4 v4 = *reinterpret_cast<device const float4*>(
            base + 2u * key_total + head * value_dim + value_head);
        const float c0 = (v4.x - memory0) * write;
        const float c1 = (v4.y - memory1) * write;
        const float c2 = (v4.z - memory2) * write;
        const float c3 = (v4.w - memory3) * write;

        float a0 = 0.0f;
        s0_0 = fma(k0, c0, s0_0); a0 = fma(s0_0, q0, a0);
        s0_1 = fma(k1, c0, s0_1); a0 = fma(s0_1, q1, a0);
        s0_2 = fma(k2, c0, s0_2); a0 = fma(s0_2, q2, a0);
        s0_3 = fma(k3, c0, s0_3); a0 = fma(s0_3, q3, a0);
        float a1 = 0.0f;
        s1_0 = fma(k0, c1, s1_0); a1 = fma(s1_0, q0, a1);
        s1_1 = fma(k1, c1, s1_1); a1 = fma(s1_1, q1, a1);
        s1_2 = fma(k2, c1, s1_2); a1 = fma(s1_2, q2, a1);
        s1_3 = fma(k3, c1, s1_3); a1 = fma(s1_3, q3, a1);
        float a2 = 0.0f;
        s2_0 = fma(k0, c2, s2_0); a2 = fma(s2_0, q0, a2);
        s2_1 = fma(k1, c2, s2_1); a2 = fma(s2_1, q1, a2);
        s2_2 = fma(k2, c2, s2_2); a2 = fma(s2_2, q2, a2);
        s2_3 = fma(k3, c2, s2_3); a2 = fma(s2_3, q3, a2);
        float a3 = 0.0f;
        s3_0 = fma(k0, c3, s3_0); a3 = fma(s3_0, q0, a3);
        s3_1 = fma(k1, c3, s3_1); a3 = fma(s3_1, q1, a3);
        s3_2 = fma(k2, c3, s3_2); a3 = fma(s3_2, q2, a3);
        s3_3 = fma(k3, c3, s3_3); a3 = fma(s3_3, q3, a3);

        *reinterpret_cast<device float4*>(out_row + head * value_dim + value_head) =
            float4(simd_sum(a0), simd_sum(a1), simd_sum(a2), simd_sum(a3));

        srow0[l + 0u] = s0_0; srow0[l + 32u] = s0_1; srow0[l + 64u] = s0_2; srow0[l + 96u] = s0_3;
        srow1[l + 0u] = s1_0; srow1[l + 32u] = s1_1; srow1[l + 64u] = s1_2; srow1[l + 96u] = s1_3;
        srow2[l + 0u] = s2_0; srow2[l + 32u] = s2_1; srow2[l + 64u] = s2_2; srow2[l + 96u] = s2_3;
        srow3[l + 0u] = s3_0; srow3[l + 32u] = s3_1; srow3[l + 64u] = s3_2; srow3[l + 96u] = s3_3;
        return;
    }

    const uint index = group.x;
    const uint lane_index = tid;
    const uint value_head = index % value_dim;
    const uint head = index / value_dim;
    if (head >= value_heads) {
        return;
    }

    const uint key_repeat = value_heads / key_heads;
    const uint key_head = tiled_kv ? (head % key_heads) : (head / key_repeat);
    device float* srow = state + ulong(head * value_dim + value_head) * ulong(key_dim);
    device const float* q = base + key_head * key_dim;
    device const float* k = base + key_total + key_head * key_dim;
    const float decay = g_row[head];
    const float write = beta_row[head];

    float partial = 0.0f;
    for (uint d = lane_index; d < key_dim; d += 32u) {
        const float value = srow[d] * decay;
        srow[d] = value;
        partial = fma(k[d], value, partial);
    }
    const float memory = simd_sum(partial);
    const float correction = (base[2u * key_total + head * value_dim + value_head] - memory) * write;
    float accumulated = 0.0f;
    for (uint d = lane_index; d < key_dim; d += 32u) {
        const float value = fma(k[d], correction, srow[d]);
        srow[d] = value;
        accumulated = fma(value, q[d], accumulated);
    }
    const float y = simd_sum(accumulated);
    if (lane_index == 0u) {
        out_row[head * value_dim + value_head] = y;
    }
}

inline ushort gated_hc_f32_to_bf16_rne(float value) {
    const uint bits = as_type<uint>(value);
    if ((bits & 0x7F800000u) == 0x7F800000u) {
        return ushort((bits >> 16u) | uint((bits & 0x007FFFFFu) != 0u));
    }
    const uint rounding = 0x7FFFu + ((bits >> 16u) & 1u);
    return ushort((bits + rounding) >> 16u);
}

struct QsaDecodePrepBf16Batched4Params {
    uint num_lanes;
    uint num_q_heads;
    uint num_kv_heads;
    uint head_dim;
    uint rotary_dim;
    uint idx_head_dim;
    float theta_base;
    uint row_idx0, row_idx1, row_idx2, row_idx3;
    uint old_len0, old_len1, old_len2, old_len3;
    int pos0_x, pos0_y, pos0_z;
    int pos1_x, pos1_y, pos1_z;
    int pos2_x, pos2_y, pos2_z;
    int pos3_x, pos3_y, pos3_z;
    uint idx_bf16;
};

// Multi-lane (up to 4 concurrent decode sessions per dispatch, `rows == 1` per lane) fused QSA decode prep:
// 1. Interleaved 3D MRoPE on `q_normed[row_idx]` -> `q_rot[row_idx]`.
// 2. Interleaved 3D MRoPE on `k_normed[row_idx]` + IEEE RNE BF16 store -> `k_cache[lane][old_len]`.
// 3. Coalesced `float4` IEEE RNE BF16 store `v_raw[row_idx]` -> `v_cache[lane][old_len]`.
// 4. Coalesced `float4` copy `idx_k_raw[row_idx]` -> `idx_raw_keys[lane][old_len]`.
kernel void qsa_decode_prep_bf16_batched4_f32(
    device const float* q_normed [[buffer(0)]],
    device const float* k_normed [[buffer(1)]],
    device const float* v_raw [[buffer(2)]],
    device const float* idx_k_raw [[buffer(3)]],
    device const uchar* selector [[buffer(4)]],
    device float* q_rot [[buffer(5)]],
    device ushort* k_cache0 [[buffer(6)]],
    device ushort* k_cache1 [[buffer(7)]],
    device ushort* k_cache2 [[buffer(8)]],
    device ushort* k_cache3 [[buffer(9)]],
    device ushort* v_cache0 [[buffer(10)]],
    device ushort* v_cache1 [[buffer(11)]],
    device ushort* v_cache2 [[buffer(12)]],
    device ushort* v_cache3 [[buffer(13)]],
    device float* idx_raw0 [[buffer(14)]],
    device float* idx_raw1 [[buffer(15)]],
    device float* idx_raw2 [[buffer(16)]],
    device float* idx_raw3 [[buffer(17)]],
    constant QsaDecodePrepBf16Batched4Params& p [[buffer(18)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint lane = tg_pos.y;
    if (lane >= p.num_lanes) {
        return;
    }

    uint row_idx = p.row_idx0;
    uint old_len = p.old_len0;
    int px = p.pos0_x, py = p.pos0_y, pz = p.pos0_z;
    device ushort* k_cache = k_cache0;
    device ushort* v_cache = v_cache0;
    device float* idx_dst = idx_raw0;
    switch (lane) {
        case 0u: row_idx = p.row_idx0; old_len = p.old_len0; px = p.pos0_x; py = p.pos0_y; pz = p.pos0_z; k_cache = k_cache0; v_cache = v_cache0; idx_dst = idx_raw0; break;
        case 1u: row_idx = p.row_idx1; old_len = p.old_len1; px = p.pos1_x; py = p.pos1_y; pz = p.pos1_z; k_cache = k_cache1; v_cache = v_cache1; idx_dst = idx_raw1; break;
        case 2u: row_idx = p.row_idx2; old_len = p.old_len2; px = p.pos2_x; py = p.pos2_y; pz = p.pos2_z; k_cache = k_cache2; v_cache = v_cache2; idx_dst = idx_raw2; break;
        default: row_idx = p.row_idx3; old_len = p.old_len3; px = p.pos3_x; py = p.pos3_y; pz = p.pos3_z; k_cache = k_cache3; v_cache = v_cache3; idx_dst = idx_raw3; break;
    }

    const uint hd = p.head_dim;
    const uint rot_dim = p.rotary_dim;
    const uint rot_half = rot_dim >> 1u;
    const uint per_head = rot_half + (hd - rot_dim);
    const uint q_work = p.num_q_heads * per_head;
    const uint k_work = p.num_kv_heads * per_head;
    const uint kv_dim = p.num_kv_heads * hd;
    const uint v_work = kv_dim >> 2u;
    const uint idx_work = p.idx_head_dim >> 2u;

    const uint item = tg_pos.x * 128u + tid;
    if (item < q_work) {
        const uint h = item / per_head;
        const uint u = item % per_head;
        const ulong row_base = ulong(row_idx) * ulong(p.num_q_heads * hd) + ulong(h * hd);
        if (u < rot_half) {
            const uint axis = uint(selector[u]);
            const int coord_i = (axis == 0u) ? px : ((axis == 1u) ? py : pz);
            const float freq = float(coord_i) * pow(p.theta_base, -2.0f * float(u) / float(rot_dim));
            const float c = cos(freq);
            const float s = sin(freq);
            const float x0 = q_normed[row_base + u];
            const float x1 = q_normed[row_base + u + rot_half];
            q_rot[row_base + u] = x0 * c - x1 * s;
            q_rot[row_base + u + rot_half] = x0 * s + x1 * c;
        } else {
            const uint col = rot_dim + (u - rot_half);
            q_rot[row_base + col] = q_normed[row_base + col];
        }
        return;
    }

    const uint item_k = item - q_work;
    if (item_k < k_work) {
        const uint h = item_k / per_head;
        const uint u = item_k % per_head;
        const ulong src_base = ulong(row_idx) * ulong(kv_dim) + ulong(h * hd);
        const ulong dst_base = ulong(old_len) * ulong(kv_dim) + ulong(h * hd);
        if (u < rot_half) {
            const uint axis = uint(selector[u]);
            const int coord_i = (axis == 0u) ? px : ((axis == 1u) ? py : pz);
            const float freq = float(coord_i) * pow(p.theta_base, -2.0f * float(u) / float(rot_dim));
            const float c = cos(freq);
            const float s = sin(freq);
            const float x0 = k_normed[src_base + u];
            const float x1 = k_normed[src_base + u + rot_half];
            k_cache[dst_base + u] = gated_hc_f32_to_bf16_rne(x0 * c - x1 * s);
            k_cache[dst_base + u + rot_half] = gated_hc_f32_to_bf16_rne(x0 * s + x1 * c);
        } else {
            const uint col = rot_dim + (u - rot_half);
            k_cache[dst_base + col] = gated_hc_f32_to_bf16_rne(k_normed[src_base + col]);
        }
        return;
    }

    const uint item_v = item_k - k_work;
    if (item_v < v_work) {
        const ulong src_off = ulong(row_idx) * ulong(kv_dim) + ulong(item_v * 4u);
        const ulong dst_off = ulong(old_len) * ulong(kv_dim) + ulong(item_v * 4u);
        const float4 v4 = *reinterpret_cast<device const float4*>(v_raw + src_off);
        *reinterpret_cast<device ushort4*>(v_cache + dst_off) = ushort4(
            gated_hc_f32_to_bf16_rne(v4.x),
            gated_hc_f32_to_bf16_rne(v4.y),
            gated_hc_f32_to_bf16_rne(v4.z),
            gated_hc_f32_to_bf16_rne(v4.w));
        return;
    }

    const uint item_idx = item_v - v_work;
    if (item_idx < idx_work) {
        const ulong src_off = ulong(row_idx) * ulong(p.idx_head_dim) + ulong(item_idx * 4u);
        const ulong dst_off = ulong(old_len) * ulong(p.idx_head_dim) + ulong(item_idx * 4u);
        if (p.idx_bf16 != 0u) {
            const float4 k4 = *reinterpret_cast<device const float4*>(idx_k_raw + src_off);
            *reinterpret_cast<device ushort4*>(reinterpret_cast<device ushort*>(idx_dst) + dst_off) = ushort4(
                gated_hc_f32_to_bf16_rne(k4.x),
                gated_hc_f32_to_bf16_rne(k4.y),
                gated_hc_f32_to_bf16_rne(k4.z),
                gated_hc_f32_to_bf16_rne(k4.w));
        } else {
            *reinterpret_cast<device float4*>(idx_dst + dst_off) =
                *reinterpret_cast<device const float4*>(idx_k_raw + src_off);
        }
    }
}

// Fused exact-FP32-input `[num_experts + 1, in_features]` BF16 router + shared-expert scalar gate
// projection (`simdgroup_matrix<float, 8, 8>` with 4-way intra-TG Split-K, zero cross-simdgroup
// barriers inside the K-loop) plus optional saturated `FP32 -> FP16` (`[-65504, 65504]`) row-major
// `x_half` conversion on tail threadgroups in `group.x >= col_tiles`.
// `dims = (rows, num_experts, in_features, flags)` (`flags & 1u`: write `x_half_out`).
kernel void bf16_router_shared_gate_f16x_f32(
    device const float* x [[buffer(0)]],
    device const ushort* w_bf16 [[buffer(1)]],
    device float* router_out [[buffer(2)]],
    device float* shared_gate_out [[buffer(3)]],
    device half* x_half_out [[buffer(4)]],
    constant uint4& dims [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgi [[simdgroup_index_in_threadgroup]],
    uint slid [[thread_index_in_simdgroup]]) {
    const uint rows = dims.x;
    const uint num_experts = dims.y;
    const uint in_features = dims.z;
    const bool write_x_half = (dims.w & 1u) != 0u;
    const uint total_out = num_experts + 1u;
    const uint col_tiles = (total_out + 7u) >> 3u;
    const uint row_base = group.y * 8u;
    if (row_base >= rows) {
        return;
    }

    if (group.x >= col_tiles) {
        if (!write_x_half) {
            return;
        }
        const uint xh_tg = group.x - col_tiles;
        const uint elem_off = (xh_tg * 128u + tid) * 4u;
        const uint tile_elems = 8u * in_features;
        if (elem_off >= tile_elems) {
            return;
        }
        const uint r = row_base + (elem_off / in_features);
        const uint c = elem_off % in_features;
        if (r >= rows) {
            return;
        }
        const ulong off = ulong(r) * ulong(in_features) + ulong(c);
        if (c + 3u < in_features) {
            const float4 v = *reinterpret_cast<device const packed_float4*>(x + off);
            *reinterpret_cast<device packed_half4*>(x_half_out + off) =
                half4(clamp(v, float4(-65504.0f), float4(65504.0f)));
        } else {
            for (uint i = 0u; i < 4u && (c + i) < in_features; ++i) {
                x_half_out[off + i] = half(clamp(x[off + i], -65504.0f, 65504.0f));
            }
        }
        return;
    }

    constexpr uint BKP = 36u;
    alignas(16) threadgroup float sg_act[4][8u * BKP];
    alignas(16) threadgroup float sg_w[4][8u * BKP];

    const uint col_base = group.x * 8u;
    if (rows <= 8u && (in_features & 7u) == 0u) {
        const uint c0 = col_base + sgi * 2u;
        const uint c1 = c0 + 1u;
        const bool v0 = c0 < total_out;
        const bool v1 = c1 < total_out;
        if (!v0) {
            return;
        }
        device const ushort* w0_ptr = w_bf16 + ulong(c0) * ulong(in_features);
        device const ushort* w1_ptr = w_bf16 + ulong(v1 ? c1 : c0) * ulong(in_features);

        float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
        float a0_4 = 0.0f, a0_5 = 0.0f, a0_6 = 0.0f, a0_7 = 0.0f;
        float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;
        float a1_4 = 0.0f, a1_5 = 0.0f, a1_6 = 0.0f, a1_7 = 0.0f;

        for (uint k = slid * 8u; k < in_features; k += 256u) {
            const ushort4 u0a = *reinterpret_cast<device const packed_ushort4*>(w0_ptr + k);
            const ushort4 u0b = *reinterpret_cast<device const packed_ushort4*>(w0_ptr + k + 4u);
            const float4 w0a = as_type<float4>(uint4(u0a) << 16u);
            const float4 w0b = as_type<float4>(uint4(u0b) << 16u);
            float4 w1a = float4(0.0f);
            float4 w1b = float4(0.0f);
            if (v1) {
                const ushort4 u1a = *reinterpret_cast<device const packed_ushort4*>(w1_ptr + k);
                const ushort4 u1b = *reinterpret_cast<device const packed_ushort4*>(w1_ptr + k + 4u);
                w1a = as_type<float4>(uint4(u1a) << 16u);
                w1b = as_type<float4>(uint4(u1b) << 16u);
            }

            #define ACC_ROW(R, A0, A1) \
                if (rows > (R)) { \
                    device const float* xr = x + ulong(R) * ulong(in_features) + ulong(k); \
                    const float4 xa = *reinterpret_cast<device const packed_float4*>(xr); \
                    const float4 xb = *reinterpret_cast<device const packed_float4*>(xr + 4u); \
                    A0 = fma(w0a.x, xa.x, fma(w0a.y, xa.y, fma(w0a.z, xa.z, fma(w0a.w, xa.w, A0)))); \
                    A0 = fma(w0b.x, xb.x, fma(w0b.y, xb.y, fma(w0b.z, xb.z, fma(w0b.w, xb.w, A0)))); \
                    if (v1) { \
                        A1 = fma(w1a.x, xa.x, fma(w1a.y, xa.y, fma(w1a.z, xa.z, fma(w1a.w, xa.w, A1)))); \
                        A1 = fma(w1b.x, xb.x, fma(w1b.y, xb.y, fma(w1b.z, xb.z, fma(w1b.w, xb.w, A1)))); \
                    } \
                }
            ACC_ROW(0u, a0_0, a1_0)
            ACC_ROW(1u, a0_1, a1_1)
            ACC_ROW(2u, a0_2, a1_2)
            ACC_ROW(3u, a0_3, a1_3)
            ACC_ROW(4u, a0_4, a1_4)
            ACC_ROW(5u, a0_5, a1_5)
            ACC_ROW(6u, a0_6, a1_6)
            ACC_ROW(7u, a0_7, a1_7)
            #undef ACC_ROW
        }

        const float s0[8] = {
            simd_sum(a0_0), simd_sum(a0_1), simd_sum(a0_2), simd_sum(a0_3),
            simd_sum(a0_4), simd_sum(a0_5), simd_sum(a0_6), simd_sum(a0_7)
        };
        const float s1[8] = {
            simd_sum(a1_0), simd_sum(a1_1), simd_sum(a1_2), simd_sum(a1_3),
            simd_sum(a1_4), simd_sum(a1_5), simd_sum(a1_6), simd_sum(a1_7)
        };
        if (slid < rows) {
            if (c0 < num_experts) {
                router_out[ulong(slid) * ulong(num_experts) + ulong(c0)] = s0[slid];
            } else if (c0 == num_experts) {
                shared_gate_out[slid] = s0[slid];
            }
            if (v1) {
                if (c1 < num_experts) {
                    router_out[ulong(slid) * ulong(num_experts) + ulong(c1)] = s1[slid];
                } else if (c1 == num_experts) {
                    shared_gate_out[slid] = s1[slid];
                }
            }
        }
        return;
    }
    const uint total_k_blocks = (in_features + 31u) >> 5u;
    const uint blocks_per_sg = (total_k_blocks + 3u) >> 2u;
    const uint k_start = min(in_features, sgi * blocks_per_sg * 32u);
    const uint k_end = min(in_features, (sgi + 1u) * blocks_per_sg * 32u);

    const uint r_local = slid >> 2u;         // 0..7
    const uint k_local = (slid & 3u) * 8u;   // 0, 8, 16, 24
    const uint r_glob = row_base + r_local;
    const uint c_glob = col_base + r_local;
    const bool valid_r = r_glob < rows;
    const bool valid_c = c_glob < total_out;

    simdgroup_matrix<float, 8, 8> acc(0.0f);

    for (uint k0 = k_start; k0 < k_end; k0 += 32u) {
        threadgroup float* ad = &sg_act[sgi][r_local * BKP + k_local];
        if (valid_r && (k0 + k_local + 7u) < in_features) {
            const ulong x_off = ulong(r_glob) * ulong(in_features) + ulong(k0 + k_local);
            *reinterpret_cast<threadgroup float4*>(ad) =
                *reinterpret_cast<device const packed_float4*>(x + x_off);
            *reinterpret_cast<threadgroup float4*>(ad + 4u) =
                *reinterpret_cast<device const packed_float4*>(x + x_off + 4ul);
        } else {
            for (uint i = 0u; i < 8u; ++i) {
                const uint ki = k0 + k_local + i;
                ad[i] = (valid_r && ki < in_features)
                    ? x[ulong(r_glob) * ulong(in_features) + ulong(ki)]
                    : 0.0f;
            }
        }

        threadgroup float* wd = &sg_w[sgi][r_local * BKP + k_local];
        if (valid_c && (k0 + k_local + 7u) < in_features) {
            const ulong w_off = ulong(c_glob) * ulong(in_features) + ulong(k0 + k_local);
            const ushort4 wb0 = *reinterpret_cast<device const packed_ushort4*>(w_bf16 + w_off);
            const ushort4 wb1 = *reinterpret_cast<device const packed_ushort4*>(w_bf16 + w_off + 4ul);
            *reinterpret_cast<threadgroup float4*>(wd) = as_type<float4>(uint4(wb0) << 16u);
            *reinterpret_cast<threadgroup float4*>(wd + 4u) = as_type<float4>(uint4(wb1) << 16u);
        } else {
            for (uint i = 0u; i < 8u; ++i) {
                const uint ki = k0 + k_local + i;
                wd[i] = (valid_c && ki < in_features)
                    ? gated_hc_bf16_to_f32(w_bf16[ulong(c_glob) * ulong(in_features) + ulong(ki)])
                    : 0.0f;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint ks = 0u; ks < 4u; ++ks) {
            simdgroup_matrix<float, 8, 8> ma, mb;
            simdgroup_load(ma, &sg_act[sgi][ks * 8u], BKP, ulong2(0, 0), false);
            simdgroup_load(mb, &sg_w[sgi][ks * 8u], BKP, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, ma, mb, acc);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc, &sg_w[sgi][0], 8u, ulong2(0, 0), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 64u) {
        const uint r = tid >> 3u;
        const uint c = tid & 7u;
        const uint out_r = row_base + r;
        const uint out_c = col_base + c;
        if (out_r < rows) {
            const float sum = (sg_w[0][tid] + sg_w[1][tid]) + (sg_w[2][tid] + sg_w[3][tid]);
            if (out_c < num_experts) {
                router_out[ulong(out_r) * ulong(num_experts) + ulong(out_c)] = sum;
            } else if (out_c == num_experts) {
                shared_gate_out[out_r] = sum;
            }
        }
    }
}

// BF16 router + shared-gate GEMV for `1 <= rows <= 32` (`in_features % 8 == 0`).
// - `rows <= 32` (`tg_threads == 256`): `2` output columns per TG x `8`-way intra-TG
//   Split-K (`129` TGs = `1,032` warps at `E = 256`, `512 B` TG SRAM), processing rows in
//   8-row chunks (`row_base = 0, 8, 16, 24`) to keep VGPRs <= 64 (`maxTotalThreadsPerThreadgroup == 1024`).
//   When `in_features <= 2048` (1 K-step/thread), `w0, w1` are loaded once and reused across all
//   row chunks; aligned `uint4` weights and `float4` activations are shared across `(c0, c1)`.
// - `rows <= 16` (`tg_threads == 128` fallback): `4` output columns per TG (`1` per simdgroup)
//   in a single weight pass without TG-SRAM staging.
kernel void bf16_router_shared_gate_f16x_r16_f32(
    device const float* x [[buffer(0)]],
    device const ushort* w_bf16 [[buffer(1)]],
    device float* router_out [[buffer(2)]],
    device float* shared_gate_out [[buffer(3)]],
    device half* x_half_out [[buffer(4)]],
    constant uint4& dims [[buffer(5)]],
    uint group_x [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgi [[simdgroup_index_in_threadgroup]],
    uint slid [[thread_index_in_simdgroup]],
    uint tg_threads [[threads_per_threadgroup]]) {
    threadgroup float partial[8][16];

    const uint rows = dims.x;
    const uint num_experts = dims.y;
    const uint in_features = dims.z;
    const bool write_x_half = (dims.w & 1u) != 0u;
    const uint total_out = num_experts + 1u;

    if (tg_threads == 256u && rows <= 32u && (in_features & 7u) == 0u) {
        const uint col_tiles = (total_out + 1u) >> 1u;

        if (group_x >= col_tiles) {
            if (!write_x_half) {
                return;
            }
            const uint xh_tg = group_x - col_tiles;
            const uint elem_off = (xh_tg * 256u + tid) * 4u;
            const uint total_elems = rows * in_features;
            if (elem_off >= total_elems) {
                return;
            }
            const uint r = elem_off / in_features;
            const uint c = elem_off - r * in_features;
            const ulong off = ulong(r) * ulong(in_features) + ulong(c);
            if (c + 3u < in_features) {
                const float4 v = *reinterpret_cast<device const packed_float4*>(x + off);
                *reinterpret_cast<device packed_half4*>(x_half_out + off) =
                    half4(clamp(v, float4(-65504.0f), float4(65504.0f)));
            } else {
                for (uint i = 0u; i < 4u && (c + i) < in_features; ++i) {
                    x_half_out[off + i] = half(clamp(x[off + i], -65504.0f, 65504.0f));
                }
            }
            return;
        }

        const uint c0 = group_x * 2u;
        const bool has_c1 = (c0 + 1u) < total_out;
        const uint c1 = has_c1 ? (c0 + 1u) : c0;

        device const ushort* w0 = w_bf16 + ulong(c0) * ulong(in_features);
        device const ushort* w1 = w_bf16 + ulong(c1) * ulong(in_features);

        const bool aligned16 =
            ((reinterpret_cast<ulong>(x) | reinterpret_cast<ulong>(w_bf16)) & 15ul) == 0ul
            && (in_features & 7u) == 0u;

        #define ACC_R8_ALIGNED(RB, CR, R, K, A0, A1) \
            if ((CR) > (R)) { \
                device const float* xr = x + ulong((RB) + (R)) * ulong(in_features) + ulong(K); \
                const float4 xa = *reinterpret_cast<device const float4*>(xr); \
                const float4 xb = *reinterpret_cast<device const float4*>(xr + 4u); \
                A0 = fma(w0a.x, xa.x, fma(w0a.y, xa.y, fma(w0a.z, xa.z, fma(w0a.w, xa.w, A0)))); \
                A0 = fma(w0b.x, xb.x, fma(w0b.y, xb.y, fma(w0b.z, xb.z, fma(w0b.w, xb.w, A0)))); \
                A1 = fma(w1a.x, xa.x, fma(w1a.y, xa.y, fma(w1a.z, xa.z, fma(w1a.w, xa.w, A1)))); \
                A1 = fma(w1b.x, xb.x, fma(w1b.y, xb.y, fma(w1b.z, xb.z, fma(w1b.w, xb.w, A1)))); \
            }

        #define ACC_R8_PACKED(RB, CR, R, K, A0, A1) \
            if ((CR) > (R)) { \
                device const float* xr = x + ulong((RB) + (R)) * ulong(in_features) + ulong(K); \
                const float4 xa = *reinterpret_cast<device const packed_float4*>(xr); \
                const float4 xb = *reinterpret_cast<device const packed_float4*>(xr + 4u); \
                A0 = fma(w0a.x, xa.x, fma(w0a.y, xa.y, fma(w0a.z, xa.z, fma(w0a.w, xa.w, A0)))); \
                A0 = fma(w0b.x, xb.x, fma(w0b.y, xb.y, fma(w0b.z, xb.z, fma(w0b.w, xb.w, A0)))); \
                A1 = fma(w1a.x, xa.x, fma(w1a.y, xa.y, fma(w1a.z, xa.z, fma(w1a.w, xa.w, A1)))); \
                A1 = fma(w1b.x, xb.x, fma(w1b.y, xb.y, fma(w1b.z, xb.z, fma(w1b.w, xb.w, A1)))); \
            }

        #define REDUCE_AND_STORE_R8(RB, CR) \
            do { \
                if ((CR) > 0u) { const float s0 = simd_sum(a0_0); const float s1 = simd_sum(a1_0); if (slid == 0u) { partial[sgi][0u] = s0; partial[sgi][8u] = s1; } } \
                if ((CR) > 1u) { const float s0 = simd_sum(a0_1); const float s1 = simd_sum(a1_1); if (slid == 0u) { partial[sgi][1u] = s0; partial[sgi][9u] = s1; } } \
                if ((CR) > 2u) { const float s0 = simd_sum(a0_2); const float s1 = simd_sum(a1_2); if (slid == 0u) { partial[sgi][2u] = s0; partial[sgi][10u] = s1; } } \
                if ((CR) > 3u) { const float s0 = simd_sum(a0_3); const float s1 = simd_sum(a1_3); if (slid == 0u) { partial[sgi][3u] = s0; partial[sgi][11u] = s1; } } \
                if ((CR) > 4u) { const float s0 = simd_sum(a0_4); const float s1 = simd_sum(a1_4); if (slid == 0u) { partial[sgi][4u] = s0; partial[sgi][12u] = s1; } } \
                if ((CR) > 5u) { const float s0 = simd_sum(a0_5); const float s1 = simd_sum(a1_5); if (slid == 0u) { partial[sgi][5u] = s0; partial[sgi][13u] = s1; } } \
                if ((CR) > 6u) { const float s0 = simd_sum(a0_6); const float s1 = simd_sum(a1_6); if (slid == 0u) { partial[sgi][6u] = s0; partial[sgi][14u] = s1; } } \
                if ((CR) > 7u) { const float s0 = simd_sum(a0_7); const float s1 = simd_sum(a1_7); if (slid == 0u) { partial[sgi][7u] = s0; partial[sgi][15u] = s1; } } \
                threadgroup_barrier(mem_flags::mem_threadgroup); \
                if (tid < (CR) * 2u) { \
                    const uint col_sel = (tid >= (CR)) ? 1u : 0u; \
                    const uint r = (col_sel != 0u) ? (tid - (CR)) : tid; \
                    if (col_sel == 0u || has_c1) { \
                        const uint slot = col_sel * 8u + r; \
                        const float sum = ((partial[0][slot] + partial[1][slot]) \
                                         + (partial[2][slot] + partial[3][slot])) \
                                        + ((partial[4][slot] + partial[5][slot]) \
                                         + (partial[6][slot] + partial[7][slot])); \
                        const uint c = (col_sel == 0u) ? c0 : c1; \
                        const uint g_row = (RB) + r; \
                        if (c < num_experts) { \
                            router_out[ulong(g_row) * ulong(num_experts) + ulong(c)] = sum; \
                        } else { \
                            shared_gate_out[g_row] = sum; \
                        } \
                    } \
                } \
                if ((RB) + 8u < rows) { \
                    threadgroup_barrier(mem_flags::mem_threadgroup); \
                } \
            } while (false)

        if (in_features <= 2048u) {
            const uint k = (sgi * 32u + slid) * 8u;
            float4 w0a = float4(0.0f);
            float4 w0b = float4(0.0f);
            float4 w1a = float4(0.0f);
            float4 w1b = float4(0.0f);
            if (k < in_features) {
                if (aligned16) {
                    const uint4 w0_raw = *reinterpret_cast<device const uint4*>(w0 + k);
                    const uint4 w1_raw = *reinterpret_cast<device const uint4*>(w1 + k);
                    w0a = as_type<float4>(uint4(as_type<ushort4>(w0_raw.xy)) << 16u);
                    w0b = as_type<float4>(uint4(as_type<ushort4>(w0_raw.zw)) << 16u);
                    w1a = as_type<float4>(uint4(as_type<ushort4>(w1_raw.xy)) << 16u);
                    w1b = as_type<float4>(uint4(as_type<ushort4>(w1_raw.zw)) << 16u);
                } else {
                    const ushort4 u0a = *reinterpret_cast<device const packed_ushort4*>(w0 + k);
                    const ushort4 u0b = *reinterpret_cast<device const packed_ushort4*>(w0 + k + 4u);
                    const ushort4 u1a = *reinterpret_cast<device const packed_ushort4*>(w1 + k);
                    const ushort4 u1b = *reinterpret_cast<device const packed_ushort4*>(w1 + k + 4u);
                    w0a = as_type<float4>(uint4(u0a) << 16u);
                    w0b = as_type<float4>(uint4(u0b) << 16u);
                    w1a = as_type<float4>(uint4(u1a) << 16u);
                    w1b = as_type<float4>(uint4(u1b) << 16u);
                }
            }

            for (uint row_base = 0u; row_base < rows; row_base += 8u) {
                const uint chunk_rows = min(8u, rows - row_base);
                float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
                float a0_4 = 0.0f, a0_5 = 0.0f, a0_6 = 0.0f, a0_7 = 0.0f;
                float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;
                float a1_4 = 0.0f, a1_5 = 0.0f, a1_6 = 0.0f, a1_7 = 0.0f;
                if (k < in_features) {
                    if (aligned16) {
                        ACC_R8_ALIGNED(row_base, chunk_rows, 0u, k, a0_0, a1_0)
                        ACC_R8_ALIGNED(row_base, chunk_rows, 1u, k, a0_1, a1_1)
                        ACC_R8_ALIGNED(row_base, chunk_rows, 2u, k, a0_2, a1_2)
                        ACC_R8_ALIGNED(row_base, chunk_rows, 3u, k, a0_3, a1_3)
                        ACC_R8_ALIGNED(row_base, chunk_rows, 4u, k, a0_4, a1_4)
                        ACC_R8_ALIGNED(row_base, chunk_rows, 5u, k, a0_5, a1_5)
                        ACC_R8_ALIGNED(row_base, chunk_rows, 6u, k, a0_6, a1_6)
                        ACC_R8_ALIGNED(row_base, chunk_rows, 7u, k, a0_7, a1_7)
                    } else {
                        ACC_R8_PACKED(row_base, chunk_rows, 0u, k, a0_0, a1_0)
                        ACC_R8_PACKED(row_base, chunk_rows, 1u, k, a0_1, a1_1)
                        ACC_R8_PACKED(row_base, chunk_rows, 2u, k, a0_2, a1_2)
                        ACC_R8_PACKED(row_base, chunk_rows, 3u, k, a0_3, a1_3)
                        ACC_R8_PACKED(row_base, chunk_rows, 4u, k, a0_4, a1_4)
                        ACC_R8_PACKED(row_base, chunk_rows, 5u, k, a0_5, a1_5)
                        ACC_R8_PACKED(row_base, chunk_rows, 6u, k, a0_6, a1_6)
                        ACC_R8_PACKED(row_base, chunk_rows, 7u, k, a0_7, a1_7)
                    }
                }
                REDUCE_AND_STORE_R8(row_base, chunk_rows);
            }
        } else {
            for (uint row_base = 0u; row_base < rows; row_base += 8u) {
                const uint chunk_rows = min(8u, rows - row_base);
                float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
                float a0_4 = 0.0f, a0_5 = 0.0f, a0_6 = 0.0f, a0_7 = 0.0f;
                float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;
                float a1_4 = 0.0f, a1_5 = 0.0f, a1_6 = 0.0f, a1_7 = 0.0f;

                if (aligned16) {
                    for (uint k = (sgi * 32u + slid) * 8u; k < in_features; k += 2048u) {
                        const uint4 w0_raw = *reinterpret_cast<device const uint4*>(w0 + k);
                        const uint4 w1_raw = *reinterpret_cast<device const uint4*>(w1 + k);
                        const float4 w0a = as_type<float4>(uint4(as_type<ushort4>(w0_raw.xy)) << 16u);
                        const float4 w0b = as_type<float4>(uint4(as_type<ushort4>(w0_raw.zw)) << 16u);
                        const float4 w1a = as_type<float4>(uint4(as_type<ushort4>(w1_raw.xy)) << 16u);
                        const float4 w1b = as_type<float4>(uint4(as_type<ushort4>(w1_raw.zw)) << 16u);
                        ACC_R8_ALIGNED(row_base, chunk_rows, 0u, k, a0_0, a1_0)
                        ACC_R8_ALIGNED(row_base, chunk_rows, 1u, k, a0_1, a1_1)
                        ACC_R8_ALIGNED(row_base, chunk_rows, 2u, k, a0_2, a1_2)
                        ACC_R8_ALIGNED(row_base, chunk_rows, 3u, k, a0_3, a1_3)
                        ACC_R8_ALIGNED(row_base, chunk_rows, 4u, k, a0_4, a1_4)
                        ACC_R8_ALIGNED(row_base, chunk_rows, 5u, k, a0_5, a1_5)
                        ACC_R8_ALIGNED(row_base, chunk_rows, 6u, k, a0_6, a1_6)
                        ACC_R8_ALIGNED(row_base, chunk_rows, 7u, k, a0_7, a1_7)
                    }
                } else {
                    for (uint k = (sgi * 32u + slid) * 8u; k < in_features; k += 2048u) {
                        const ushort4 u0a = *reinterpret_cast<device const packed_ushort4*>(w0 + k);
                        const ushort4 u0b = *reinterpret_cast<device const packed_ushort4*>(w0 + k + 4u);
                        const ushort4 u1a = *reinterpret_cast<device const packed_ushort4*>(w1 + k);
                        const ushort4 u1b = *reinterpret_cast<device const packed_ushort4*>(w1 + k + 4u);
                        const float4 w0a = as_type<float4>(uint4(u0a) << 16u);
                        const float4 w0b = as_type<float4>(uint4(u0b) << 16u);
                        const float4 w1a = as_type<float4>(uint4(u1a) << 16u);
                        const float4 w1b = as_type<float4>(uint4(u1b) << 16u);
                        ACC_R8_PACKED(row_base, chunk_rows, 0u, k, a0_0, a1_0)
                        ACC_R8_PACKED(row_base, chunk_rows, 1u, k, a0_1, a1_1)
                        ACC_R8_PACKED(row_base, chunk_rows, 2u, k, a0_2, a1_2)
                        ACC_R8_PACKED(row_base, chunk_rows, 3u, k, a0_3, a1_3)
                        ACC_R8_PACKED(row_base, chunk_rows, 4u, k, a0_4, a1_4)
                        ACC_R8_PACKED(row_base, chunk_rows, 5u, k, a0_5, a1_5)
                        ACC_R8_PACKED(row_base, chunk_rows, 6u, k, a0_6, a1_6)
                        ACC_R8_PACKED(row_base, chunk_rows, 7u, k, a0_7, a1_7)
                    }
                }
                REDUCE_AND_STORE_R8(row_base, chunk_rows);
            }
        }

        #undef REDUCE_AND_STORE_R8
        #undef ACC_R8_PACKED
        #undef ACC_R8_ALIGNED
        return;
    }

    const uint col_tiles = (total_out + 3u) >> 2u;

    if (group_x >= col_tiles) {
        if (!write_x_half) {
            return;
        }
        const uint xh_tg = group_x - col_tiles;
        const uint elem_off = (xh_tg * 128u + tid) * 4u;
        const uint total_elems = rows * in_features;
        if (elem_off >= total_elems) {
            return;
        }
        const uint r = elem_off / in_features;
        const uint c = elem_off - r * in_features;
        const ulong off = ulong(r) * ulong(in_features) + ulong(c);
        if (c + 3u < in_features) {
            const float4 v = *reinterpret_cast<device const packed_float4*>(x + off);
            *reinterpret_cast<device packed_half4*>(x_half_out + off) =
                half4(clamp(v, float4(-65504.0f), float4(65504.0f)));
        } else {
            for (uint i = 0u; i < 4u && (c + i) < in_features; ++i) {
                x_half_out[off + i] = half(clamp(x[off + i], -65504.0f, 65504.0f));
            }
        }
        return;
    }

    const uint c = group_x * 4u + sgi;
    if (c >= total_out) {
        return;
    }

    device const ushort* w_ptr = w_bf16 + ulong(c) * ulong(in_features);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    float a8 = 0.0f, a9 = 0.0f, a10 = 0.0f, a11 = 0.0f;
    float a12 = 0.0f, a13 = 0.0f, a14 = 0.0f, a15 = 0.0f;

    for (uint k = slid * 8u; k < in_features; k += 256u) {
        const ushort4 ua = *reinterpret_cast<device const packed_ushort4*>(w_ptr + k);
        const ushort4 ub = *reinterpret_cast<device const packed_ushort4*>(w_ptr + k + 4u);
        const float4 wa = as_type<float4>(uint4(ua) << 16u);
        const float4 wb = as_type<float4>(uint4(ub) << 16u);

        #define ACC_R16(R, ACC) \
            if (rows > (R)) { \
                device const float* xr = x + ulong(R) * ulong(in_features) + ulong(k); \
                const float4 xa = *reinterpret_cast<device const packed_float4*>(xr); \
                const float4 xb = *reinterpret_cast<device const packed_float4*>(xr + 4u); \
                ACC = fma(wa.x, xa.x, fma(wa.y, xa.y, fma(wa.z, xa.z, fma(wa.w, xa.w, ACC)))); \
                ACC = fma(wb.x, xb.x, fma(wb.y, xb.y, fma(wb.z, xb.z, fma(wb.w, xb.w, ACC)))); \
            }
        ACC_R16(0u, a0)
        ACC_R16(1u, a1)
        ACC_R16(2u, a2)
        ACC_R16(3u, a3)
        ACC_R16(4u, a4)
        ACC_R16(5u, a5)
        ACC_R16(6u, a6)
        ACC_R16(7u, a7)
        if (rows > 8u) {
            ACC_R16(8u, a8)
            ACC_R16(9u, a9)
            ACC_R16(10u, a10)
            ACC_R16(11u, a11)
            ACC_R16(12u, a12)
            ACC_R16(13u, a13)
            ACC_R16(14u, a14)
            ACC_R16(15u, a15)
        }
        #undef ACC_R16
    }

    #define STORE_R16(R, ACC) \
        if (rows > (R)) { \
            const float sv = simd_sum(ACC); \
            if (slid == 0u) { \
                if (c < num_experts) { \
                    router_out[ulong(R) * ulong(num_experts) + ulong(c)] = sv; \
                } else { \
                    shared_gate_out[(R)] = sv; \
                } \
            } \
        }
    STORE_R16(0u, a0)
    STORE_R16(1u, a1)
    STORE_R16(2u, a2)
    STORE_R16(3u, a3)
    STORE_R16(4u, a4)
    STORE_R16(5u, a5)
    STORE_R16(6u, a6)
    STORE_R16(7u, a7)
    if (rows > 8u) {
        STORE_R16(8u, a8)
        STORE_R16(9u, a9)
        STORE_R16(10u, a10)
        STORE_R16(11u, a11)
        STORE_R16(12u, a12)
        STORE_R16(13u, a13)
        STORE_R16(14u, a14)
        STORE_R16(15u, a15)
    }
    #undef STORE_R16
}

inline __attribute__((always_inline)) void gated_hc_sg_mma_acc_f32(
    thread float2& c,
    float2 a,
    float2 b) {
    simdgroup_matrix<float, 8, 8> ma, mb, mc, md;
    reinterpret_cast<thread float2&>(ma.thread_elements()) = a;
    reinterpret_cast<thread float2&>(mb.thread_elements()) = b;
    reinterpret_cast<thread float2&>(mc.thread_elements()) = c;
    simdgroup_multiply_accumulate(md, ma, mb, mc);
    c = reinterpret_cast<thread float2&>(md.thread_elements());
}

inline __attribute__((always_inline)) void gated_hc_sg_mma_k64_f32(
    uint4 w0,
    uint4 w1,
    float4 a0_lo,
    float4 a0_hi,
    float4 a1_lo,
    float4 a1_hi,
    thread float2& acc_even,
    thread float2& acc_odd) {
    gated_hc_sg_mma_acc_f32(
        acc_even,
        float2(a0_lo.x, a1_lo.x),
        float2(as_type<float>(w0.x << 16u), as_type<float>(w1.x << 16u)));
    gated_hc_sg_mma_acc_f32(
        acc_odd,
        float2(a0_lo.y, a1_lo.y),
        float2(as_type<float>(w0.x & 0xFFFF0000u), as_type<float>(w1.x & 0xFFFF0000u)));
    gated_hc_sg_mma_acc_f32(
        acc_even,
        float2(a0_lo.z, a1_lo.z),
        float2(as_type<float>(w0.y << 16u), as_type<float>(w1.y << 16u)));
    gated_hc_sg_mma_acc_f32(
        acc_odd,
        float2(a0_lo.w, a1_lo.w),
        float2(as_type<float>(w0.y & 0xFFFF0000u), as_type<float>(w1.y & 0xFFFF0000u)));
    gated_hc_sg_mma_acc_f32(
        acc_even,
        float2(a0_hi.x, a1_hi.x),
        float2(as_type<float>(w0.z << 16u), as_type<float>(w1.z << 16u)));
    gated_hc_sg_mma_acc_f32(
        acc_odd,
        float2(a0_hi.y, a1_hi.y),
        float2(as_type<float>(w0.z & 0xFFFF0000u), as_type<float>(w1.z & 0xFFFF0000u)));
    gated_hc_sg_mma_acc_f32(
        acc_even,
        float2(a0_hi.z, a1_hi.z),
        float2(as_type<float>(w0.w << 16u), as_type<float>(w1.w << 16u)));
    gated_hc_sg_mma_acc_f32(
        acc_odd,
        float2(a0_hi.w, a1_hi.w),
        float2(as_type<float>(w0.w & 0xFFFF0000u), as_type<float>(w1.w & 0xFFFF0000u)));
}

// 8-col/TG register-direct `simdgroup_matrix<float, 8, 8>` (`SK = 8`, `256` threads/TG,
// `33` TGs at `E = 256` -> `< 1` wave on 40 cores) exact-FP32 BF16 router + shared-gate GEMM
// for `rows in 2..=16` (`in_features % 64 == 0`, 16B-aligned `x` and `w_bf16`), plus optional
// saturated `FP32 -> FP16` (`[-65504, 65504]`) row-major `x_half_out` conversion on tail
// threadgroups (`group_x >= col_tiles`).
// ZERO SRAM staging and ZERO inner barriers inside the `K` loop (`kStep = 64`): each lane
// `(fm, fn)` loads `16 B` (`uint4`, 8 BF16s) per weight column (`128 B` coalesced across
// `fm = 0..7`) pipelined 1 step ahead, accumulates exact FP32 even/odd MMA chains in plain
// `float2` registers, and uses `4.0 KiB` SRAM + `1` final `threadgroup_barrier` to reduce
// across the `8` simdgroups in deterministic K order.
kernel void bf16_router_shared_gate_mma_f32(
    device const float* x [[buffer(0)]],
    device const ushort* w_bf16 [[buffer(1)]],
    device float* router_out [[buffer(2)]],
    device float* shared_gate_out [[buffer(3)]],
    device half* x_half_out [[buffer(4)]],
    constant uint4& dims [[buffer(5)]],
    uint group_x [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgi [[simdgroup_index_in_threadgroup]],
    uint slid [[thread_index_in_simdgroup]]) {
    const uint rows = dims.x;
    const uint num_experts = dims.y;
    const uint in_features = dims.z;
    const bool write_x_half = (dims.w & 1u) != 0u;
    const uint total_out = num_experts + 1u;
    const uint col_tiles = (total_out + 7u) >> 3u;

    if (group_x >= col_tiles) {
        if (!write_x_half) {
            return;
        }
        const uint xh_tg = group_x - col_tiles;
        const uint elem_off = (xh_tg * 256u + tid) * 4u;
        const uint total_elems = rows * in_features;
        if (elem_off >= total_elems) {
            return;
        }
        const uint r = elem_off / in_features;
        const uint c = elem_off - r * in_features;
        const ulong off = ulong(r) * ulong(in_features) + ulong(c);
        if (c + 3u < in_features) {
            const float4 v = *reinterpret_cast<device const packed_float4*>(x + off);
            *reinterpret_cast<device packed_half4*>(x_half_out + off) =
                half4(clamp(v, float4(-65504.0f), float4(65504.0f)));
        } else {
            for (uint i = 0u; i < 4u && (c + i) < in_features; ++i) {
                x_half_out[off + i] = half(clamp(x[off + i], -65504.0f, 65504.0f));
            }
        }
        return;
    }

    if (rows == 0u || rows > 16u || in_features == 0u || (in_features & 63u) != 0u || sgi >= 8u) {
        return;
    }

    // `8` simdgroups x `2` 8-row fragments x `32` lanes x `8 B` = `4,096 B` (`4.0 KiB`).
    alignas(16) threadgroup float2 parts[8u * 2u * 32u];

    const uint qid = slid >> 2u;
    const uint fm = (qid & 4u) | ((slid >> 1u) & 3u);         // 0..7
    const uint fn = ((qid & 2u) << 1u) | ((slid & 1u) << 1u); // {0, 2, 4, 6}

    const uint col_base = group_x * 8u;
    const uint c0 = col_base + fn;
    const uint c1 = c0 + 1u;
    const bool valid_c0 = c0 < total_out;
    const bool valid_c1 = c1 < total_out;
    const bool valid_r0 = fm < rows;
    const bool valid_r1 = (8u + fm) < rows;

    device const ushort* w0_ptr = valid_c0 ? (w_bf16 + ulong(c0) * ulong(in_features)) : w_bf16;
    device const ushort* w1_ptr = valid_c1 ? (w_bf16 + ulong(c1) * ulong(in_features)) : w_bf16;
    device const float* x0_ptr = valid_r0 ? (x + ulong(fm) * ulong(in_features)) : x;
    device const float* x1_ptr = valid_r1 ? (x + ulong(8u + fm) * ulong(in_features)) : x;

    const uint steps = in_features >> 6u;
    const uint first = (sgi * steps) >> 3u;
    const uint last = ((sgi + 1u) * steps) >> 3u;

    float2 acc0_even = float2(0.0f);
    float2 acc0_odd = float2(0.0f);
    float2 acc1_even = float2(0.0f);
    float2 acc1_odd = float2(0.0f);

    if (first < last) {
        const ulong w_off0 = ulong(first * 64u + fm * 8u);
        uint4 next_w0 = valid_c0 ? *reinterpret_cast<device const uint4*>(w0_ptr + w_off0) : uint4(0u);
        uint4 next_w1 = valid_c1 ? *reinterpret_cast<device const uint4*>(w1_ptr + w_off0) : uint4(0u);

        for (uint step = first; step < last; ++step) {
            const uint4 cur_w0 = next_w0;
            const uint4 cur_w1 = next_w1;
            if (step + 1u < last) {
                const ulong w_off_n = ulong((step + 1u) * 64u + fm * 8u);
                next_w0 = valid_c0
                    ? *reinterpret_cast<device const uint4*>(w0_ptr + w_off_n)
                    : uint4(0u);
                next_w1 = valid_c1
                    ? *reinterpret_cast<device const uint4*>(w1_ptr + w_off_n)
                    : uint4(0u);
            }

            const ulong k_a = ulong(step * 64u + fn * 8u);
            float4 a0_lo = float4(0.0f);
            float4 a0_hi = float4(0.0f);
            float4 a1_lo = float4(0.0f);
            float4 a1_hi = float4(0.0f);
            if (valid_r0) {
                device const float4* xr = reinterpret_cast<device const float4*>(x0_ptr + k_a);
                a0_lo = xr[0];
                a0_hi = xr[1];
                a1_lo = xr[2];
                a1_hi = xr[3];
            }
            gated_hc_sg_mma_k64_f32(
                cur_w0, cur_w1, a0_lo, a0_hi, a1_lo, a1_hi, acc0_even, acc0_odd);

            if (rows > 8u) {
                float4 b0_lo = float4(0.0f);
                float4 b0_hi = float4(0.0f);
                float4 b1_lo = float4(0.0f);
                float4 b1_hi = float4(0.0f);
                if (valid_r1) {
                    device const float4* xr1 = reinterpret_cast<device const float4*>(x1_ptr + k_a);
                    b0_lo = xr1[0];
                    b0_hi = xr1[1];
                    b1_lo = xr1[2];
                    b1_hi = xr1[3];
                }
                gated_hc_sg_mma_k64_f32(
                    cur_w0, cur_w1, b0_lo, b0_hi, b1_lo, b1_hi, acc1_even, acc1_odd);
            }
        }
    }

    parts[(sgi * 2u + 0u) * 32u + slid] = acc0_even + acc0_odd;
    if (rows > 8u) {
        parts[(sgi * 2u + 1u) * 32u + slid] = acc1_even + acc1_odd;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgi == 0u || (sgi == 1u && rows > 8u)) {
        const uint r = sgi * 8u + fm;
        if (r < rows) {
            float2 total = float2(0.0f);
            #pragma unroll
            for (uint s = 0u; s < 8u; ++s) {
                total += parts[(s * 2u + sgi) * 32u + slid];
            }
            if (valid_c0) {
                if (c0 < num_experts) {
                    router_out[ulong(r) * ulong(num_experts) + ulong(c0)] = total.x;
                } else {
                    shared_gate_out[r] = total.x;
                }
            }
            if (valid_c1) {
                if (c1 < num_experts) {
                    router_out[ulong(r) * ulong(num_experts) + ulong(c1)] = total.y;
                } else {
                    shared_gate_out[r] = total.y;
                }
            }
        }
    }
}

struct QsaMultirowPrepBf16Batched4Params {
    uint num_lanes;
    uint max_lane_rows;
    uint num_q_heads;
    uint num_kv_heads;
    uint head_dim;
    uint rotary_dim;
    uint idx_head_dim;
    float theta_base;
    uint row_off0, row_off1, row_off2, row_off3;
    uint rows0, rows1, rows2, rows3;
    uint old_len0, old_len1, old_len2, old_len3;
    uint idx_bf16;
};

// Multi-lane (up to 4 concurrent sessions per dispatch, `rows >= 1` per lane) fused QSA prep:
// 1. Interleaved 3D MRoPE on `q_normed[row_off + r]` -> `q_rot[row_off + r]`.
// 2. Interleaved 3D MRoPE on `k_normed[row_off + r]` + IEEE RNE BF16 store -> `k_cache[lane][old_len + r]`.
// 3. Coalesced `float4` IEEE RNE BF16 store `v_raw[row_off + r]` -> `v_cache[lane][old_len + r]`.
// 4. Coalesced `float4` copy `idx_k_raw[row_off + r]` -> `idx_raw_keys[lane][old_len + r]`.
kernel void qsa_multirow_prep_bf16_batched4_f32(
    device const float* q_normed [[buffer(0)]],
    device const float* k_normed [[buffer(1)]],
    device const float* v_raw [[buffer(2)]],
    device const float* idx_k_raw [[buffer(3)]],
    device const uchar* selector [[buffer(4)]],
    device float* q_rot [[buffer(5)]],
    device const int* pos_buf0 [[buffer(6)]],
    device const int* pos_buf1 [[buffer(7)]],
    device const int* pos_buf2 [[buffer(8)]],
    device const int* pos_buf3 [[buffer(9)]],
    device ushort* k_cache0 [[buffer(10)]],
    device ushort* k_cache1 [[buffer(11)]],
    device ushort* k_cache2 [[buffer(12)]],
    device ushort* k_cache3 [[buffer(13)]],
    device ushort* v_cache0 [[buffer(14)]],
    device ushort* v_cache1 [[buffer(15)]],
    device ushort* v_cache2 [[buffer(16)]],
    device ushort* v_cache3 [[buffer(17)]],
    device float* idx_raw0 [[buffer(18)]],
    device float* idx_raw1 [[buffer(19)]],
    device float* idx_raw2 [[buffer(20)]],
    device float* idx_raw3 [[buffer(21)]],
    constant QsaMultirowPrepBf16Batched4Params& p [[buffer(22)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    if (p.max_lane_rows == 0u) {
        return;
    }
    const uint lane = tg_pos.y / p.max_lane_rows;
    const uint local_r = tg_pos.y % p.max_lane_rows;
    if (lane >= p.num_lanes) {
        return;
    }

    uint row_off = p.row_off0;
    uint lane_rows = p.rows0;
    uint old_len = p.old_len0;
    device const int* pos_buf = pos_buf0;
    device ushort* k_cache = k_cache0;
    device ushort* v_cache = v_cache0;
    device float* idx_dst = idx_raw0;
    switch (lane) {
        case 0u: row_off = p.row_off0; lane_rows = p.rows0; old_len = p.old_len0; pos_buf = pos_buf0; k_cache = k_cache0; v_cache = v_cache0; idx_dst = idx_raw0; break;
        case 1u: row_off = p.row_off1; lane_rows = p.rows1; old_len = p.old_len1; pos_buf = pos_buf1; k_cache = k_cache1; v_cache = v_cache1; idx_dst = idx_raw1; break;
        case 2u: row_off = p.row_off2; lane_rows = p.rows2; old_len = p.old_len2; pos_buf = pos_buf2; k_cache = k_cache2; v_cache = v_cache2; idx_dst = idx_raw2; break;
        default: row_off = p.row_off3; lane_rows = p.rows3; old_len = p.old_len3; pos_buf = pos_buf3; k_cache = k_cache3; v_cache = v_cache3; idx_dst = idx_raw3; break;
    }
    if (local_r >= lane_rows) {
        return;
    }

    const uint row_idx = row_off + local_r;
    const uint dst_pos = old_len + local_r;
    const ulong pos_off = ulong(dst_pos) * 3ul;
    const int px = pos_buf[pos_off + 0ul];
    const int py = pos_buf[pos_off + 1ul];
    const int pz = pos_buf[pos_off + 2ul];

    const uint hd = p.head_dim;
    const uint rot_dim = p.rotary_dim;
    const uint rot_half = rot_dim >> 1u;
    const uint per_head = rot_half + (hd - rot_dim);
    const uint q_work = p.num_q_heads * per_head;
    const uint k_work = p.num_kv_heads * per_head;
    const uint kv_dim = p.num_kv_heads * hd;
    const uint v_work = kv_dim >> 2u;
    const uint idx_work = p.idx_head_dim >> 2u;

    const uint item = tg_pos.x * 128u + tid;
    if (item < q_work) {
        const uint h = item / per_head;
        const uint u = item % per_head;
        const ulong row_base = ulong(row_idx) * ulong(p.num_q_heads * hd) + ulong(h * hd);
        if (u < rot_half) {
            const uint axis = uint(selector[u]);
            const int coord_i = (axis == 0u) ? px : ((axis == 1u) ? py : pz);
            const float freq = float(coord_i) * pow(p.theta_base, -2.0f * float(u) / float(rot_dim));
            const float c = cos(freq);
            const float s = sin(freq);
            const float x0 = q_normed[row_base + u];
            const float x1 = q_normed[row_base + u + rot_half];
            q_rot[row_base + u] = x0 * c - x1 * s;
            q_rot[row_base + u + rot_half] = x0 * s + x1 * c;
        } else {
            const uint col = rot_dim + (u - rot_half);
            q_rot[row_base + col] = q_normed[row_base + col];
        }
        return;
    }

    const uint item_k = item - q_work;
    if (item_k < k_work) {
        const uint h = item_k / per_head;
        const uint u = item_k % per_head;
        const ulong src_base = ulong(row_idx) * ulong(kv_dim) + ulong(h * hd);
        const ulong dst_base = ulong(dst_pos) * ulong(kv_dim) + ulong(h * hd);
        if (u < rot_half) {
            const uint axis = uint(selector[u]);
            const int coord_i = (axis == 0u) ? px : ((axis == 1u) ? py : pz);
            const float freq = float(coord_i) * pow(p.theta_base, -2.0f * float(u) / float(rot_dim));
            const float c = cos(freq);
            const float s = sin(freq);
            const float x0 = k_normed[src_base + u];
            const float x1 = k_normed[src_base + u + rot_half];
            k_cache[dst_base + u] = gated_hc_f32_to_bf16_rne(x0 * c - x1 * s);
            k_cache[dst_base + u + rot_half] = gated_hc_f32_to_bf16_rne(x0 * s + x1 * c);
        } else {
            const uint col = rot_dim + (u - rot_half);
            k_cache[dst_base + col] = gated_hc_f32_to_bf16_rne(k_normed[src_base + col]);
        }
        return;
    }

    const uint item_v = item_k - k_work;
    if (item_v < v_work) {
        const ulong src_off = ulong(row_idx) * ulong(kv_dim) + ulong(item_v * 4u);
        const ulong dst_off = ulong(dst_pos) * ulong(kv_dim) + ulong(item_v * 4u);
        const float4 v4 = *reinterpret_cast<device const float4*>(v_raw + src_off);
        *reinterpret_cast<device ushort4*>(v_cache + dst_off) = ushort4(
            gated_hc_f32_to_bf16_rne(v4.x),
            gated_hc_f32_to_bf16_rne(v4.y),
            gated_hc_f32_to_bf16_rne(v4.z),
            gated_hc_f32_to_bf16_rne(v4.w));
        return;
    }

    const uint item_idx = item_v - v_work;
    if (item_idx < idx_work) {
        const ulong src_off = ulong(row_idx) * ulong(p.idx_head_dim) + ulong(item_idx * 4u);
        const ulong dst_off = ulong(dst_pos) * ulong(p.idx_head_dim) + ulong(item_idx * 4u);
        if (p.idx_bf16 != 0u) {
            const float4 k4 = *reinterpret_cast<device const float4*>(idx_k_raw + src_off);
            *reinterpret_cast<device ushort4*>(reinterpret_cast<device ushort*>(idx_dst) + dst_off) = ushort4(
                gated_hc_f32_to_bf16_rne(k4.x),
                gated_hc_f32_to_bf16_rne(k4.y),
                gated_hc_f32_to_bf16_rne(k4.z),
                gated_hc_f32_to_bf16_rne(k4.w));
        } else {
            *reinterpret_cast<device float4*>(idx_dst + dst_off) =
                *reinterpret_cast<device const float4*>(idx_k_raw + src_off);
        }
    }
}

struct QsaMultirowPrepInt8Batched4Params {
    uint num_lanes;
    uint max_lane_rows;
    uint num_q_heads;
    uint num_kv_heads;
    uint head_dim;
    uint rotary_dim;
    uint idx_head_dim;
    uint kv_row_bytes;
    uint kv_scales_offset;
    float theta_base;
    uint row_off0, rows0, old_len0;
    uint row_off1, rows1, old_len1;
    uint row_off2, rows2, old_len2;
    uint row_off3, rows3, old_len3;
    uint idx_bf16;
};

inline uint gated_hc_i8_magnitude(float value) {
    return as_type<uint>(value) & 0x7fffffffu;
}

inline ushort gated_hc_i8_scale_bits(uint amax) {
    if (amax >= 0x7F800000u) {
        return 0x7FC0u;
    }
    return gated_hc_f32_to_bf16_rne(as_type<float>(amax) * (1.0f / 127.0f));
}

inline char gated_hc_i8_quant_elem(float value, float scale) {
    return scale > 0.0f
        ? char(clamp(precise::rint(precise::divide(value, scale)), -127.0f, 127.0f))
        : char(0);
}

// Multi-lane (up to 4 concurrent sessions per dispatch, `rows >= 1` per lane) fused QSA Int8 prep:
// 1. Interleaved 3D MRoPE on `q_normed[row_off + r]` -> `q_rot[row_off + r]`.
// 2. Interleaved 3D MRoPE on `k_normed[row_off + r]` + block-32 INT8/BF16-scale quantize
//    (bit-for-bit identical to `state_codec_quantize_f32_to_i8_b32`) -> `k_cache[lane][old_len + r]`.
// 3. Block-32 INT8/BF16-scale quantize `v_raw[row_off + r]` -> `v_cache[lane][old_len + r]`.
// 4. Coalesced `float4` copy `idx_k_raw[row_off + r]` -> `idx_raw_keys[lane][old_len + r]`.
//
// Grid: `(total_tgs, num_lanes * max_lane_rows, 1)`, TG: `(128, 1, 1)` (4 simdgroups).
// Work assignment by `tg_pos.x`:
// - `[0 .. q_tgs)`: Q MRoPE (`128` pairs/TG)
// - `[q_tgs .. q_tgs + kv_b32_tgs)`: K MRoPE + INT8 quantize (1 simdgroup = 1 block of 32 elems,
//   4 blocks/TG; requires `rotary_dim % 64 == 0` and `head_dim % 32 == 0`, e.g. `hd=256, rot=64`)
// - `[q_tgs + kv_b32_tgs .. q_tgs + 2*kv_b32_tgs)`: V INT8 quantize (1 simdgroup = 1 block of 32 elems)
// - `[q_tgs + 2*kv_b32_tgs .. )`: `idx_k_raw` `float4` copy
kernel void qsa_multirow_prep_int8_batched4_f32(
    device const float* q_normed [[buffer(0)]],
    device const float* k_normed [[buffer(1)]],
    device const float* v_raw [[buffer(2)]],
    device const float* idx_k_raw [[buffer(3)]],
    device const uchar* selector [[buffer(4)]],
    device float* q_rot [[buffer(5)]],
    device const int* pos_buf0 [[buffer(6)]],
    device const int* pos_buf1 [[buffer(7)]],
    device const int* pos_buf2 [[buffer(8)]],
    device const int* pos_buf3 [[buffer(9)]],
    device uchar* k_cache0 [[buffer(10)]],
    device uchar* k_cache1 [[buffer(11)]],
    device uchar* k_cache2 [[buffer(12)]],
    device uchar* k_cache3 [[buffer(13)]],
    device uchar* v_cache0 [[buffer(14)]],
    device uchar* v_cache1 [[buffer(15)]],
    device uchar* v_cache2 [[buffer(16)]],
    device uchar* v_cache3 [[buffer(17)]],
    device float* idx_raw0 [[buffer(18)]],
    device float* idx_raw1 [[buffer(19)]],
    device float* idx_raw2 [[buffer(20)]],
    device float* idx_raw3 [[buffer(21)]],
    constant QsaMultirowPrepInt8Batched4Params& p [[buffer(22)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    if (p.max_lane_rows == 0u) {
        return;
    }
    const uint lane = tg_pos.y / p.max_lane_rows;
    const uint local_r = tg_pos.y % p.max_lane_rows;
    if (lane >= p.num_lanes) {
        return;
    }

    uint row_off = p.row_off0;
    uint lane_rows = p.rows0;
    uint old_len = p.old_len0;
    device const int* pos_buf = pos_buf0;
    device uchar* k_cache = k_cache0;
    device uchar* v_cache = v_cache0;
    device float* idx_dst = idx_raw0;
    switch (lane) {
        case 0u: row_off = p.row_off0; lane_rows = p.rows0; old_len = p.old_len0; pos_buf = pos_buf0; k_cache = k_cache0; v_cache = v_cache0; idx_dst = idx_raw0; break;
        case 1u: row_off = p.row_off1; lane_rows = p.rows1; old_len = p.old_len1; pos_buf = pos_buf1; k_cache = k_cache1; v_cache = v_cache1; idx_dst = idx_raw1; break;
        case 2u: row_off = p.row_off2; lane_rows = p.rows2; old_len = p.old_len2; pos_buf = pos_buf2; k_cache = k_cache2; v_cache = v_cache2; idx_dst = idx_raw2; break;
        default: row_off = p.row_off3; lane_rows = p.rows3; old_len = p.old_len3; pos_buf = pos_buf3; k_cache = k_cache3; v_cache = v_cache3; idx_dst = idx_raw3; break;
    }
    if (local_r >= lane_rows) {
        return;
    }

    const uint row_idx = row_off + local_r;
    const uint dst_pos = old_len + local_r;
    const ulong pos_off = ulong(dst_pos) * 3ul;
    const int px = pos_buf[pos_off + 0ul];
    const int py = pos_buf[pos_off + 1ul];
    const int pz = pos_buf[pos_off + 2ul];

    const uint hd = p.head_dim;
    const uint rot_dim = p.rotary_dim;
    const uint rot_half = rot_dim >> 1u;
    const uint per_head = rot_half + (hd - rot_dim);
    const uint q_work = p.num_q_heads * per_head;
    const uint q_tgs = (q_work + 127u) >> 7u;
    const uint kv_dim = p.num_kv_heads * hd;
    const uint kv_blocks = kv_dim >> 5u;
    const uint kv_tgs = (kv_blocks + 3u) >> 2u;

    if (tg_pos.x < q_tgs) {
        const uint item = tg_pos.x * 128u + tid;
        if (item < q_work) {
            const uint h = item / per_head;
            const uint u = item % per_head;
            const ulong row_base = ulong(row_idx) * ulong(p.num_q_heads * hd) + ulong(h * hd);
            if (u < rot_half) {
                const uint axis = uint(selector[u]);
                const int coord_i = (axis == 0u) ? px : ((axis == 1u) ? py : pz);
                const float freq = float(coord_i) * pow(p.theta_base, -2.0f * float(u) / float(rot_dim));
                const float c = cos(freq);
                const float s = sin(freq);
                const float x0 = q_normed[row_base + u];
                const float x1 = q_normed[row_base + u + rot_half];
                q_rot[row_base + u] = x0 * c - x1 * s;
                q_rot[row_base + u + rot_half] = x0 * s + x1 * c;
            } else {
                const uint col = rot_dim + (u - rot_half);
                q_rot[row_base + col] = q_normed[row_base + col];
            }
        }
        return;
    }

    const uint sg = tid >> 5u;
    const uint sl = tid & 31u;

    const uint tg_k = tg_pos.x - q_tgs;
    if (tg_k < kv_tgs) {
        const uint blk = tg_k * 4u + sg;
        if (blk < kv_blocks) {
            const uint col_global = blk * 32u + sl;
            const uint h = col_global / hd;
            const uint d = col_global % hd;
            const ulong src_head = ulong(row_idx) * ulong(kv_dim) + ulong(h * hd);
            float val;
            if (d < rot_dim) {
                const bool is_hi = (d >= rot_half);
                const uint u = is_hi ? (d - rot_half) : d;
                const uint axis = uint(selector[u]);
                const int coord_i = (axis == 0u) ? px : ((axis == 1u) ? py : pz);
                const float freq = float(coord_i) * pow(p.theta_base, -2.0f * float(u) / float(rot_dim));
                const float c = cos(freq);
                const float s = sin(freq);
                const float x0 = k_normed[src_head + u];
                const float x1 = k_normed[src_head + u + rot_half];
                val = is_hi ? (x0 * s + x1 * c) : (x0 * c - x1 * s);
            } else {
                val = k_normed[src_head + d];
            }
            const uint amax = simd_max(gated_hc_i8_magnitude(val));
            const ushort scale_bits = gated_hc_i8_scale_bits(amax);
            const float scale = as_type<float>(uint(scale_bits) << 16);
            device uchar* dst_row = k_cache + ulong(dst_pos) * ulong(p.kv_row_bytes);
            reinterpret_cast<device char*>(dst_row)[col_global] = gated_hc_i8_quant_elem(val, scale);
            if (sl == 0u) {
                reinterpret_cast<device ushort*>(dst_row + p.kv_scales_offset)[blk] = scale_bits;
            }
        }
        return;
    }

    const uint tg_v = tg_k - kv_tgs;
    if (tg_v < kv_tgs) {
        const uint blk = tg_v * 4u + sg;
        if (blk < kv_blocks) {
            const uint col_global = blk * 32u + sl;
            const float val = v_raw[ulong(row_idx) * ulong(kv_dim) + ulong(col_global)];
            const uint amax = simd_max(gated_hc_i8_magnitude(val));
            const ushort scale_bits = gated_hc_i8_scale_bits(amax);
            const float scale = as_type<float>(uint(scale_bits) << 16);
            device uchar* dst_row = v_cache + ulong(dst_pos) * ulong(p.kv_row_bytes);
            reinterpret_cast<device char*>(dst_row)[col_global] = gated_hc_i8_quant_elem(val, scale);
            if (sl == 0u) {
                reinterpret_cast<device ushort*>(dst_row + p.kv_scales_offset)[blk] = scale_bits;
            }
        }
        return;
    }

    const uint tg_idx = tg_v - kv_tgs;
    const uint idx_work = p.idx_head_dim >> 2u;
    const uint item_idx = tg_idx * 128u + tid;
    if (item_idx < idx_work) {
        const ulong src_off = ulong(row_idx) * ulong(p.idx_head_dim) + ulong(item_idx * 4u);
        const ulong dst_off = ulong(dst_pos) * ulong(p.idx_head_dim) + ulong(item_idx * 4u);
        if (p.idx_bf16 != 0u) {
            const float4 k4 = *reinterpret_cast<device const float4*>(idx_k_raw + src_off);
            *reinterpret_cast<device ushort4*>(reinterpret_cast<device ushort*>(idx_dst) + dst_off) = ushort4(
                gated_hc_f32_to_bf16_rne(k4.x),
                gated_hc_f32_to_bf16_rne(k4.y),
                gated_hc_f32_to_bf16_rne(k4.z),
                gated_hc_f32_to_bf16_rne(k4.w));
        } else {
            *reinterpret_cast<device float4*>(idx_dst + dst_off) =
                *reinterpret_cast<device const float4*>(idx_k_raw + src_off);
        }
    }
}

struct QsaCompactTreeKvParams {
    uint old_len;
    uint accepted_count;
    uint kv_row_words;
    uint idx_row_words;
    uint path[16];
};

// In-place compaction of a speculative tree's accepted KV + indexer_raw_keys rows
// (`old_len + path[i] -> old_len + i`, `i = 0..accepted_count`) for strictly
// increasing `path[i] >= i`. Works uniformly across FP32, BF16, and Int8 KV layouts
// (all of which have 4-byte-aligned row strides). One thread per 32-bit word.
kernel void qsa_compact_tree_kv(
    device uint* k_cache [[buffer(0)]],
    device uint* v_cache [[buffer(1)]],
    device uint* idx_raw_keys [[buffer(2)]],
    constant QsaCompactTreeKvParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    const uint count = min(p.accepted_count, 16u);
    if (gid < p.kv_row_words) {
        for (uint i = 0u; i < count; ++i) {
            const uint src_node = p.path[i];
            if (src_node != i) {
                const ulong src = ulong(p.old_len + src_node) * ulong(p.kv_row_words) + ulong(gid);
                const ulong dst = ulong(p.old_len + i) * ulong(p.kv_row_words) + ulong(gid);
                k_cache[dst] = k_cache[src];
                v_cache[dst] = v_cache[src];
            }
        }
    }
    if (gid < p.idx_row_words) {
        for (uint i = 0u; i < count; ++i) {
            const uint src_node = p.path[i];
            if (src_node != i) {
                const ulong src = ulong(p.old_len + src_node) * ulong(p.idx_row_words) + ulong(gid);
                const ulong dst = ulong(p.old_len + i) * ulong(p.idx_row_words) + ulong(gid);
                idx_raw_keys[dst] = idx_raw_keys[src];
            }
        }
    }
}

struct GdnDeferredPrepBatched8Params {
    uint num_lanes;
    uint conv_dim;
    uint z_cols;
    uint v_heads;
    uint k_heads;
    uint cur_slot_mask;
    // Packed per-lane `row_off | (tokens << 16) | (pending_tokens << 24)`.
    uint lane_pack0, lane_pack1, lane_pack2, lane_pack3;
    uint lane_pack4, lane_pack5, lane_pack6, lane_pack7;
    uint cap_rows0, cap_rows1, cap_rows2, cap_rows3;
    uint cap_rows4, cap_rows5, cap_rows6, cap_rows7;
};

// Multi-lane (up to 8 concurrent speculative-verify sessions) fused GDN deferred prep over a
// contiguous per-lane ping-pong slab (`[slot 0, slot 1]`, each `[qkv, conv, g, beta]`):
// commits `pending_tokens` from `cur_slot` into `conv_state`, then runs 4-tap causal `conv1d` +
// SiLU + optional `k_head_dim == 128` L2 QK norm + decay/beta gates for `tokens <= 16` into
// `nxt_slot = 1 - cur_slot`. Matches `gdn_bf16_deferred_prep` (`skip_z = true`) bit-for-bit.
kernel void gdn_deferred_prep_bf16_batched8_f32(
    device const ushort* qzba_bf16 [[buffer(0)]],
    device const ushort* conv_weight [[buffer(1)]],
    device const float* a_log [[buffer(2)]],
    device const float* dt_bias [[buffer(3)]],
    device float* conv_state0 [[buffer(4)]],
    device float* conv_state1 [[buffer(5)]],
    device float* conv_state2 [[buffer(6)]],
    device float* conv_state3 [[buffer(7)]],
    device float* conv_state4 [[buffer(8)]],
    device float* conv_state5 [[buffer(9)]],
    device float* conv_state6 [[buffer(10)]],
    device float* conv_state7 [[buffer(11)]],
    device float* slab0 [[buffer(12)]],
    device float* slab1 [[buffer(13)]],
    device float* slab2 [[buffer(14)]],
    device float* slab3 [[buffer(15)]],
    device float* slab4 [[buffer(16)]],
    device float* slab5 [[buffer(17)]],
    device float* slab6 [[buffer(18)]],
    device float* slab7 [[buffer(19)]],
    constant GdnDeferredPrepBatched8Params& p [[buffer(20)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint lane = tgpig.y;
    if (lane >= p.num_lanes) {
        return;
    }

    uint pack = p.lane_pack0;
    uint cap_rows = p.cap_rows0;
    device float* conv_state = conv_state0;
    device float* slab = slab0;
    switch (lane) {
        case 0u: pack = p.lane_pack0; cap_rows = p.cap_rows0; conv_state = conv_state0; slab = slab0; break;
        case 1u: pack = p.lane_pack1; cap_rows = p.cap_rows1; conv_state = conv_state1; slab = slab1; break;
        case 2u: pack = p.lane_pack2; cap_rows = p.cap_rows2; conv_state = conv_state2; slab = slab2; break;
        case 3u: pack = p.lane_pack3; cap_rows = p.cap_rows3; conv_state = conv_state3; slab = slab3; break;
        case 4u: pack = p.lane_pack4; cap_rows = p.cap_rows4; conv_state = conv_state4; slab = slab4; break;
        case 5u: pack = p.lane_pack5; cap_rows = p.cap_rows5; conv_state = conv_state5; slab = slab5; break;
        case 6u: pack = p.lane_pack6; cap_rows = p.cap_rows6; conv_state = conv_state6; slab = slab6; break;
        default: pack = p.lane_pack7; cap_rows = p.cap_rows7; conv_state = conv_state7; slab = slab7; break;
    }

    const uint row_off = pack & 0xFFFFu;
    const uint tokens = (pack >> 16u) & 0xFFu;
    const uint pending_tokens = (pack >> 24u) & 0xFFu;
    if (tokens > 16u) {
        return;
    }

    const uint conv_dim = p.conv_dim;
    const uint z_cols = p.z_cols;
    const uint v_heads = p.v_heads;
    const uint k_heads = p.k_heads;
    const uint cur_slot = (p.cur_slot_mask >> lane) & 1u;
    const uint nxt_slot = 1u - cur_slot;

    const ulong slot_floats = ulong(cap_rows) * ulong(2u * conv_dim + 2u * v_heads);
    device const float* cur_base = slab + ulong(cur_slot) * slot_floats;
    device float* nxt_base = slab + ulong(nxt_slot) * slot_floats;
    device const float* pending_qkv = cur_base;
    device float* conv_in_out = nxt_base;
    device float* conv_out = nxt_base + ulong(cap_rows) * ulong(conv_dim);
    device float* g_out = nxt_base + ulong(2u * cap_rows) * ulong(conv_dim);
    device float* beta_out = g_out + ulong(cap_rows) * ulong(v_heads);

    const uint c_quads = conv_dim >> 2u;
    const uint conv_groups = (c_quads + 127u) >> 7u;
    const uint row_stride = conv_dim + z_cols + 2u * v_heads;
    device const ushort* qzba_lane = qzba_bf16 + ulong(row_off) * ulong(row_stride);

    if (tgpig.x < conv_groups) {
        const uint qcol = tgpig.x * 128u + tid;
        if (qcol >= c_quads) {
            return;
        }
        device float4* st4 = reinterpret_cast<device float4*>(conv_state);
        float4 s0 = st4[0u * c_quads + qcol];
        float4 s1 = st4[1u * c_quads + qcol];
        float4 s2 = st4[2u * c_quads + qcol];

        if (pending_tokens > 0u) {
            device const float4* pq4 = reinterpret_cast<device const float4*>(pending_qkv);
            for (uint t = 0u; t < pending_tokens; ++t) {
                const float4 x3 = pq4[ulong(t) * ulong(c_quads) + ulong(qcol)];
                s0 = s1;
                s1 = s2;
                s2 = x3;
            }
            st4[0u * c_quads + qcol] = s0;
            st4[1u * c_quads + qcol] = s1;
            st4[2u * c_quads + qcol] = s2;
        }
        if (tokens == 0u) {
            return;
        }

        device const ushort4* w_ptr = reinterpret_cast<device const ushort4*>(conv_weight + qcol * 16u);
        const ushort4 wc0 = w_ptr[0];
        const ushort4 wc1 = w_ptr[1];
        const ushort4 wc2 = w_ptr[2];
        const ushort4 wc3 = w_ptr[3];
        const float4 w0 = as_type<float4>(uint4(wc0.x, wc1.x, wc2.x, wc3.x) << 16u);
        const float4 w1 = as_type<float4>(uint4(wc0.y, wc1.y, wc2.y, wc3.y) << 16u);
        const float4 w2 = as_type<float4>(uint4(wc0.z, wc1.z, wc2.z, wc3.z) << 16u);
        const float4 w3 = as_type<float4>(uint4(wc0.w, wc1.w, wc2.w, wc3.w) << 16u);

        device float4* cin4 = reinterpret_cast<device float4*>(conv_in_out);
        device float4* cout4 = reinterpret_cast<device float4*>(conv_out);
        const uint q_quads = k_heads * 32u;
        const uint qk_quads = q_quads * 2u;
        const bool do_norm = (k_heads > 0u) && (qcol < qk_quads);
        constexpr float INV_SCALE = 0.08838834764831845f; // 1 / sqrt(128)
        constexpr float Q_FACTOR = 1.0f / 128.0f;
        constexpr float RMS_EPS = 1e-6f / 128.0f;
        const float norm_factor = (qcol < q_quads) ? Q_FACTOR : INV_SCALE;

        for (uint r = 0u; r < tokens; ++r) {
            const ushort4 b4 = *reinterpret_cast<device const ushort4*>(
                qzba_lane + ulong(r) * ulong(row_stride) + ulong(qcol * 4u));
            const float4 x3 = as_type<float4>(uint4(b4) << 16u);
            cin4[ulong(r) * ulong(c_quads) + ulong(qcol)] = x3;
            const float4 acc = fma(w3, x3, fma(w2, s2, fma(w1, s1, w0 * s0)));
            s0 = s1;
            s1 = s2;
            s2 = x3;
            float4 val = acc / (1.0f + exp(-acc));
            if (do_norm) {
                const float sq = fma(val.x, val.x, fma(val.y, val.y, fma(val.z, val.z, val.w * val.w)));
                val *= norm_factor * rsqrt(simd_sum(sq) * (1.0f / 128.0f) + RMS_EPS);
            }
            cout4[ulong(r) * ulong(c_quads) + ulong(qcol)] = val;
        }
        return;
    }

    if (tokens == 0u) {
        return;
    }
    const uint hv = (tgpig.x - conv_groups) * 128u + tid;
    if (hv < v_heads) {
        const float neg_exp_a = -exp(a_log[hv]);
        const float dt_b = dt_bias[hv];
        for (uint r = 0u; r < tokens; ++r) {
            device const ushort* s_row = qzba_lane + ulong(r) * ulong(row_stride) + ulong(conv_dim + z_cols);
            const float b_val = gated_hc_bf16_to_f32(s_row[hv]);
            const float a_val = gated_hc_bf16_to_f32(s_row[v_heads + hv]);
            const float x = a_val + dt_b;
            const float sp = (x > 20.0f) ? x : log(1.0f + exp(x));
            const ulong g_idx = ulong(r) * ulong(v_heads) + ulong(hv);
            g_out[g_idx] = exp(neg_exp_a * sp);
            beta_out[g_idx] = 1.0f / (1.0f + exp(-b_val));
        }
    }
}

// Multi-lane (up to 8 concurrent speculative-verify sessions) fused GDN deferred prep reading
// separate contiguous FP32 `qkv`, `a`, `b` buffers (produced by generic `Q6`/`Q8`/`BF16` linear
// projections) and writing directly into each lane's ping-pong `pending_slab` (`nxt_slot`) for
// `gdn_step_deferred_batched8_f32`. Eliminates per-lane `copy_f32`, `conv1d_silu_deferred`,
// `normalize_qk_warp`, and `gdn_gates` dispatches.
kernel void gdn_deferred_prep_f32_batched8_f32(
    device const float* qkv_f32 [[buffer(0)]],
    device const float* a_f32 [[buffer(1)]],
    device const float* b_f32 [[buffer(2)]],
    device const ushort* conv_weight [[buffer(3)]],
    device const float* a_log [[buffer(4)]],
    device const float* dt_bias [[buffer(5)]],
    device float* conv_state0 [[buffer(6)]],
    device float* conv_state1 [[buffer(7)]],
    device float* conv_state2 [[buffer(8)]],
    device float* conv_state3 [[buffer(9)]],
    device float* conv_state4 [[buffer(10)]],
    device float* conv_state5 [[buffer(11)]],
    device float* conv_state6 [[buffer(12)]],
    device float* conv_state7 [[buffer(13)]],
    device float* slab0 [[buffer(14)]],
    device float* slab1 [[buffer(15)]],
    device float* slab2 [[buffer(16)]],
    device float* slab3 [[buffer(17)]],
    device float* slab4 [[buffer(18)]],
    device float* slab5 [[buffer(19)]],
    device float* slab6 [[buffer(20)]],
    device float* slab7 [[buffer(21)]],
    constant GdnDeferredPrepBatched8Params& p [[buffer(22)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint lane = tgpig.y;
    if (lane >= p.num_lanes) {
        return;
    }

    uint pack = p.lane_pack0;
    uint cap_rows = p.cap_rows0;
    device float* conv_state = conv_state0;
    device float* slab = slab0;
    switch (lane) {
        case 0u: pack = p.lane_pack0; cap_rows = p.cap_rows0; conv_state = conv_state0; slab = slab0; break;
        case 1u: pack = p.lane_pack1; cap_rows = p.cap_rows1; conv_state = conv_state1; slab = slab1; break;
        case 2u: pack = p.lane_pack2; cap_rows = p.cap_rows2; conv_state = conv_state2; slab = slab2; break;
        case 3u: pack = p.lane_pack3; cap_rows = p.cap_rows3; conv_state = conv_state3; slab = slab3; break;
        case 4u: pack = p.lane_pack4; cap_rows = p.cap_rows4; conv_state = conv_state4; slab = slab4; break;
        case 5u: pack = p.lane_pack5; cap_rows = p.cap_rows5; conv_state = conv_state5; slab = slab5; break;
        case 6u: pack = p.lane_pack6; cap_rows = p.cap_rows6; conv_state = conv_state6; slab = slab6; break;
        default: pack = p.lane_pack7; cap_rows = p.cap_rows7; conv_state = conv_state7; slab = slab7; break;
    }

    const uint row_off = pack & 0xFFFFu;
    const uint tokens = (pack >> 16u) & 0xFFu;
    const uint pending_tokens = (pack >> 24u) & 0xFFu;
    if (tokens > 16u) {
        return;
    }

    const uint conv_dim = p.conv_dim;
    const uint v_heads = p.v_heads;
    const uint k_heads = p.k_heads;
    const uint cur_slot = (p.cur_slot_mask >> lane) & 1u;
    const uint nxt_slot = 1u - cur_slot;

    const ulong slot_floats = ulong(cap_rows) * ulong(2u * conv_dim + 2u * v_heads);
    device const float* cur_base = slab + ulong(cur_slot) * slot_floats;
    device float* nxt_base = slab + ulong(nxt_slot) * slot_floats;
    device const float* pending_qkv = cur_base;
    device float* conv_in_out = nxt_base;
    device float* conv_out = nxt_base + ulong(cap_rows) * ulong(conv_dim);
    device float* g_out = nxt_base + ulong(2u * cap_rows) * ulong(conv_dim);
    device float* beta_out = g_out + ulong(cap_rows) * ulong(v_heads);

    const uint c_quads = conv_dim >> 2u;
    const uint conv_groups = (c_quads + 127u) >> 7u;

    if (tgpig.x < conv_groups) {
        const uint qcol = tgpig.x * 128u + tid;
        if (qcol >= c_quads) {
            return;
        }
        device float4* st4 = reinterpret_cast<device float4*>(conv_state);
        float4 s0 = st4[0u * c_quads + qcol];
        float4 s1 = st4[1u * c_quads + qcol];
        float4 s2 = st4[2u * c_quads + qcol];

        if (pending_tokens > 0u) {
            device const float4* pq4 = reinterpret_cast<device const float4*>(pending_qkv);
            for (uint t = 0u; t < pending_tokens; ++t) {
                const float4 x3 = pq4[ulong(t) * ulong(c_quads) + ulong(qcol)];
                s0 = s1;
                s1 = s2;
                s2 = x3;
            }
            st4[0u * c_quads + qcol] = s0;
            st4[1u * c_quads + qcol] = s1;
            st4[2u * c_quads + qcol] = s2;
        }
        if (tokens == 0u) {
            return;
        }

        device const ushort4* w_ptr = reinterpret_cast<device const ushort4*>(conv_weight + qcol * 16u);
        const ushort4 wc0 = w_ptr[0];
        const ushort4 wc1 = w_ptr[1];
        const ushort4 wc2 = w_ptr[2];
        const ushort4 wc3 = w_ptr[3];
        const float4 w0 = as_type<float4>(uint4(wc0.x, wc1.x, wc2.x, wc3.x) << 16u);
        const float4 w1 = as_type<float4>(uint4(wc0.y, wc1.y, wc2.y, wc3.y) << 16u);
        const float4 w2 = as_type<float4>(uint4(wc0.z, wc1.z, wc2.z, wc3.z) << 16u);
        const float4 w3 = as_type<float4>(uint4(wc0.w, wc1.w, wc2.w, wc3.w) << 16u);

        device const float4* qkv4 = reinterpret_cast<device const float4*>(qkv_f32);
        device float4* cin4 = reinterpret_cast<device float4*>(conv_in_out);
        device float4* cout4 = reinterpret_cast<device float4*>(conv_out);
        const uint q_quads = k_heads * 32u;
        const uint qk_quads = q_quads * 2u;
        const bool do_norm = (k_heads > 0u) && (qcol < qk_quads);
        constexpr float INV_SCALE = 0.08838834764831845f; // 1 / sqrt(128)
        constexpr float Q_FACTOR = 1.0f / 128.0f;
        constexpr float RMS_EPS = 1e-6f / 128.0f;
        const float norm_factor = (qcol < q_quads) ? Q_FACTOR : INV_SCALE;

        for (uint r = 0u; r < tokens; ++r) {
            const float4 x3 = qkv4[ulong(row_off + r) * ulong(c_quads) + ulong(qcol)];
            cin4[ulong(r) * ulong(c_quads) + ulong(qcol)] = x3;
            const float4 acc = fma(w3, x3, fma(w2, s2, fma(w1, s1, w0 * s0)));
            s0 = s1;
            s1 = s2;
            s2 = x3;
            float4 val = acc / (1.0f + exp(-acc));
            if (do_norm) {
                const float sq = fma(val.x, val.x, fma(val.y, val.y, fma(val.z, val.z, val.w * val.w)));
                val *= norm_factor * rsqrt(simd_sum(sq) * (1.0f / 128.0f) + RMS_EPS);
            }
            cout4[ulong(r) * ulong(c_quads) + ulong(qcol)] = val;
        }
        return;
    }

    if (tokens == 0u) {
        return;
    }
    const uint hv = (tgpig.x - conv_groups) * 128u + tid;
    if (hv < v_heads) {
        const float neg_exp_a = -exp(a_log[hv]);
        const float dt_b = dt_bias[hv];
        for (uint r = 0u; r < tokens; ++r) {
            const ulong src_idx = ulong(row_off + r) * ulong(v_heads) + ulong(hv);
            const float a_val = a_f32[src_idx];
            const float b_val = b_f32[src_idx];
            const float x = a_val + dt_b;
            const float sp = (x > 20.0f) ? x : log(1.0f + exp(x));
            const ulong g_idx = ulong(r) * ulong(v_heads) + ulong(hv);
            g_out[g_idx] = exp(neg_exp_a * sp);
            beta_out[g_idx] = 1.0f / (1.0f + exp(-b_val));
        }
    }
}

struct GdnDeferredPrepTreeParams {
    uint row_offset;
    uint tokens;
    uint pending_tokens;
    uint cap_rows;
    uint cur_slot;
    uint conv_dim;
    uint z_cols;
    uint v_heads;
    uint k_heads;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

static inline float4 gdn_deferred_prep_tree_tap4(
    int idx,
    float4 s0,
    float4 s1,
    float4 s2,
    device const float4* cin4,
    uint qcol,
    uint c_quads) {
    if (idx < 0) {
        return float4(0.0f);
    }
    if (idx == 0) {
        return s0;
    }
    if (idx == 1) {
        return s1;
    }
    if (idx == 2) {
        return s2;
    }
    return cin4[ulong(uint(idx - 3)) * ulong(c_quads) + ulong(qcol)];
}

// Single-lane speculative-tree fused GDN deferred prep over a contiguous
// ping-pong slab (`[slot 0, slot 1]`, each `[qkv, conv, g, beta]`): commits
// `pending_tokens` from `cur_slot` into `conv_state`, then evaluates tree-indexed
// 4-tap `conv1d` + SiLU + optional `k_head_dim == 128` L2 QK norm + decay/beta
// gates directly from strided `qzba_bf16` into `nxt_slot = 1 - cur_slot`.
kernel void gdn_deferred_prep_tree_bf16_f32(
    device const ushort* qzba_bf16 [[buffer(0)]],
    device const ushort* conv_weight [[buffer(1)]],
    device const float* a_log [[buffer(2)]],
    device const float* dt_bias [[buffer(3)]],
    device float* conv_state [[buffer(4)]],
    device float* slab [[buffer(5)]],
    device const int* conv_idx [[buffer(6)]],
    constant GdnDeferredPrepTreeParams& p [[buffer(7)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint tokens = p.tokens;
    if (tokens > 16u) {
        return;
    }

    const uint conv_dim = p.conv_dim;
    const uint z_cols = p.z_cols;
    const uint v_heads = p.v_heads;
    const uint k_heads = p.k_heads;
    const uint cur_slot = p.cur_slot & 1u;
    const uint nxt_slot = 1u - cur_slot;

    const ulong slot_floats = ulong(p.cap_rows) * ulong(2u * conv_dim + 2u * v_heads);
    device const float* pending_qkv = slab + ulong(cur_slot) * slot_floats;
    device float* nxt_base = slab + ulong(nxt_slot) * slot_floats;
    device float* conv_in_out = nxt_base;
    device float* conv_out = nxt_base + ulong(p.cap_rows) * ulong(conv_dim);
    device float* g_out = nxt_base + ulong(2u * p.cap_rows) * ulong(conv_dim);
    device float* beta_out = g_out + ulong(p.cap_rows) * ulong(v_heads);

    const uint c_quads = conv_dim >> 2u;
    const uint conv_groups = (c_quads + 127u) >> 7u;
    const uint row_stride = conv_dim + z_cols + 2u * v_heads;
    device const ushort* qzba_lane = qzba_bf16 + ulong(p.row_offset) * ulong(row_stride);

    if (tgpig < conv_groups) {
        const uint qcol = tgpig * 128u + tid;
        if (qcol >= c_quads) {
            return;
        }
        device float4* st4 = reinterpret_cast<device float4*>(conv_state);
        float4 s0 = st4[0u * c_quads + qcol];
        float4 s1 = st4[1u * c_quads + qcol];
        float4 s2 = st4[2u * c_quads + qcol];

        if (p.pending_tokens > 0u) {
            device const float4* pq4 = reinterpret_cast<device const float4*>(pending_qkv);
            for (uint t = 0u; t < p.pending_tokens; ++t) {
                const float4 x3 = pq4[ulong(t) * ulong(c_quads) + ulong(qcol)];
                s0 = s1;
                s1 = s2;
                s2 = x3;
            }
            st4[0u * c_quads + qcol] = s0;
            st4[1u * c_quads + qcol] = s1;
            st4[2u * c_quads + qcol] = s2;
        }
        if (tokens == 0u) {
            return;
        }

        device const ushort4* w_ptr = reinterpret_cast<device const ushort4*>(conv_weight + qcol * 16u);
        const ushort4 wc0 = w_ptr[0];
        const ushort4 wc1 = w_ptr[1];
        const ushort4 wc2 = w_ptr[2];
        const ushort4 wc3 = w_ptr[3];
        const float4 w0 = as_type<float4>(uint4(wc0.x, wc1.x, wc2.x, wc3.x) << 16u);
        const float4 w1 = as_type<float4>(uint4(wc0.y, wc1.y, wc2.y, wc3.y) << 16u);
        const float4 w2 = as_type<float4>(uint4(wc0.z, wc1.z, wc2.z, wc3.z) << 16u);
        const float4 w3 = as_type<float4>(uint4(wc0.w, wc1.w, wc2.w, wc3.w) << 16u);

        device float4* cin4 = reinterpret_cast<device float4*>(conv_in_out);
        device float4* cout4 = reinterpret_cast<device float4*>(conv_out);
        const uint q_quads = k_heads * 32u;
        const uint qk_quads = q_quads * 2u;
        const bool do_norm = (k_heads > 0u) && (qcol < qk_quads);
        constexpr float INV_SCALE = 0.08838834764831845f; // 1 / sqrt(128)
        constexpr float Q_FACTOR = 1.0f / 128.0f;
        constexpr float RMS_EPS = 1e-6f / 128.0f;
        const float norm_factor = (qcol < q_quads) ? Q_FACTOR : INV_SCALE;

        for (uint r = 0u; r < tokens; ++r) {
            const ushort4 b4 = *reinterpret_cast<device const ushort4*>(
                qzba_lane + ulong(r) * ulong(row_stride) + ulong(qcol * 4u));
            const float4 x3 = as_type<float4>(uint4(b4) << 16u);
            cin4[ulong(r) * ulong(c_quads) + ulong(qcol)] = x3;

            device const int* taps = conv_idx + ulong(r) * 4u;
            const float4 t0 = gdn_deferred_prep_tree_tap4(taps[0], s0, s1, s2, cin4, qcol, c_quads);
            const float4 t1 = gdn_deferred_prep_tree_tap4(taps[1], s0, s1, s2, cin4, qcol, c_quads);
            const float4 t2 = gdn_deferred_prep_tree_tap4(taps[2], s0, s1, s2, cin4, qcol, c_quads);
            const float4 t3 = gdn_deferred_prep_tree_tap4(taps[3], s0, s1, s2, cin4, qcol, c_quads);
            const float4 acc = fma(w3, t3, fma(w2, t2, fma(w1, t1, w0 * t0)));
            float4 val = acc / (1.0f + exp(-acc));
            if (do_norm) {
                const float sq = fma(val.x, val.x, fma(val.y, val.y, fma(val.z, val.z, val.w * val.w)));
                val *= norm_factor * rsqrt(simd_sum(sq) * (1.0f / 128.0f) + RMS_EPS);
            }
            cout4[ulong(r) * ulong(c_quads) + ulong(qcol)] = val;
        }
        return;
    }

    if (tokens == 0u) {
        return;
    }
    const uint hv = (tgpig - conv_groups) * 128u + tid;
    if (hv < v_heads) {
        const float neg_exp_a = -exp(a_log[hv]);
        const float dt_b = dt_bias[hv];
        for (uint r = 0u; r < tokens; ++r) {
            device const ushort* s_row = qzba_lane + ulong(r) * ulong(row_stride) + ulong(conv_dim + z_cols);
            const float b_val = gated_hc_bf16_to_f32(s_row[hv]);
            const float a_val = gated_hc_bf16_to_f32(s_row[v_heads + hv]);
            const float x = a_val + dt_b;
            const float sp = (x > 20.0f) ? x : log(1.0f + exp(x));
            const ulong g_idx = ulong(r) * ulong(v_heads) + ulong(hv);
            g_out[g_idx] = exp(neg_exp_a * sp);
            beta_out[g_idx] = 1.0f / (1.0f + exp(-b_val));
        }
    }
}

struct GdnStepDeferredBatched8Params {
    uint num_lanes;
    uint value_heads;
    uint value_dim;
    uint key_dim;
    uint key_heads;
    uint key_total;
    uint cur_slot_mask;
    uint pad0;
    // Packed per-lane `row_off | (tokens << 16) | (pending_tokens << 24)`.
    uint lane_pack0, lane_pack1, lane_pack2, lane_pack3;
    uint lane_pack4, lane_pack5, lane_pack6, lane_pack7;
    uint cap_rows0, cap_rows1, cap_rows2, cap_rows3;
    uint cap_rows4, cap_rows5, cap_rows6, cap_rows7;
};

// Multi-lane (up to 8 concurrent speculative-verify sessions) deferred gated delta recurrence
// reading committed `pending_tokens` from `cur_slot` and speculative `tokens` from `nxt_slot`
// inside each lane's contiguous ping-pong `slab`. Matches `gdn_step_deferred` bit-for-bit.
kernel void gdn_step_deferred_batched8_f32(
    device float* out [[buffer(0)]],
    device float* state0 [[buffer(1)]],
    device float* state1 [[buffer(2)]],
    device float* state2 [[buffer(3)]],
    device float* state3 [[buffer(4)]],
    device float* state4 [[buffer(5)]],
    device float* state5 [[buffer(6)]],
    device float* state6 [[buffer(7)]],
    device float* state7 [[buffer(8)]],
    device const float* slab0 [[buffer(9)]],
    device const float* slab1 [[buffer(10)]],
    device const float* slab2 [[buffer(11)]],
    device const float* slab3 [[buffer(12)]],
    device const float* slab4 [[buffer(13)]],
    device const float* slab5 [[buffer(14)]],
    device const float* slab6 [[buffer(15)]],
    device const float* slab7 [[buffer(16)]],
    constant GdnStepDeferredBatched8Params& p [[buffer(17)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint3 tpg [[threads_per_threadgroup]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint lane = group.z;
    if (lane >= p.num_lanes) {
        return;
    }

    uint pack = p.lane_pack0;
    uint cap_rows = p.cap_rows0;
    device float* state = state0;
    device const float* slab = slab0;
    switch (lane) {
        case 0u: pack = p.lane_pack0; cap_rows = p.cap_rows0; state = state0; slab = slab0; break;
        case 1u: pack = p.lane_pack1; cap_rows = p.cap_rows1; state = state1; slab = slab1; break;
        case 2u: pack = p.lane_pack2; cap_rows = p.cap_rows2; state = state2; slab = slab2; break;
        case 3u: pack = p.lane_pack3; cap_rows = p.cap_rows3; state = state3; slab = slab3; break;
        case 4u: pack = p.lane_pack4; cap_rows = p.cap_rows4; state = state4; slab = slab4; break;
        case 5u: pack = p.lane_pack5; cap_rows = p.cap_rows5; state = state5; slab = slab5; break;
        case 6u: pack = p.lane_pack6; cap_rows = p.cap_rows6; state = state6; slab = slab6; break;
        default: pack = p.lane_pack7; cap_rows = p.cap_rows7; state = state7; slab = slab7; break;
    }

    const uint row_off = pack & 0xFFFFu;
    const uint tokens = (pack >> 16u) & 0xFFu;
    const uint pending_tokens = (pack >> 24u) & 0xFFu;
    const uint value_heads = p.value_heads;
    const uint value_dim = p.value_dim;
    const uint key_dim = p.key_dim;
    const uint raw_key_heads = p.key_heads;
    const bool tiled_kv = (raw_key_heads & GDN_TILED_KV_FLAG) != 0u;
    const uint key_heads = raw_key_heads & GDN_KEY_HEADS_MASK;
    const uint key_total = p.key_total;
    if (key_heads == 0u || (value_heads % key_heads) != 0u) {
        return;
    }

    const uint value_total = value_heads * value_dim;
    const uint row_stride = 2u * key_total + value_total;
    const uint cur_slot = (p.cur_slot_mask >> lane) & 1u;
    const uint nxt_slot = 1u - cur_slot;
    const ulong slot_floats = ulong(cap_rows) * ulong(2u * row_stride + 2u * value_heads);
    device const float* cur_base = slab + ulong(cur_slot) * slot_floats;
    device const float* nxt_base = slab + ulong(nxt_slot) * slot_floats;

    device const float* pending_conv = cur_base + ulong(cap_rows) * ulong(row_stride);
    device const float* pending_g = cur_base + ulong(2u * cap_rows) * ulong(row_stride);
    device const float* pending_beta = pending_g + ulong(cap_rows) * ulong(value_heads);
    device const float* conv = nxt_base + ulong(cap_rows) * ulong(row_stride);
    device const float* g = nxt_base + ulong(2u * cap_rows) * ulong(row_stride);
    device const float* beta = g + ulong(cap_rows) * ulong(value_heads);
    device float* out_lane = out + ulong(row_off) * ulong(value_total);

    if (tpg.x == 128u && key_dim == 128u && (value_dim % 16u) == 0u) {
        const uint sg = tid >> 5u;
        const uint l = tid & 31u;
        const uint head = group.x;
        const uint value_head = group.y * 16u + sg * 4u;
        if (head >= value_heads || value_head >= value_dim) {
            return;
        }

        const uint key_repeat = value_heads / key_heads;
        const uint key_head = tiled_kv ? (head % key_heads) : (head / key_repeat);
        device float* srow0 = state + ulong(head * value_dim + value_head + 0u) * 128ul;
        device float* srow1 = state + ulong(head * value_dim + value_head + 1u) * 128ul;
        device float* srow2 = state + ulong(head * value_dim + value_head + 2u) * 128ul;
        device float* srow3 = state + ulong(head * value_dim + value_head + 3u) * 128ul;

        float s0_0 = srow0[l + 0u], s0_1 = srow0[l + 32u], s0_2 = srow0[l + 64u], s0_3 = srow0[l + 96u];
        float s1_0 = srow1[l + 0u], s1_1 = srow1[l + 32u], s1_2 = srow1[l + 64u], s1_3 = srow1[l + 96u];
        float s2_0 = srow2[l + 0u], s2_1 = srow2[l + 32u], s2_2 = srow2[l + 64u], s2_3 = srow2[l + 96u];
        float s3_0 = srow3[l + 0u], s3_1 = srow3[l + 32u], s3_2 = srow3[l + 64u], s3_3 = srow3[l + 96u];

        if (pending_tokens > 0u) {
            for (uint t = 0u; t < pending_tokens; ++t) {
                device const float* base = pending_conv + ulong(t) * ulong(row_stride);
                device const float* k = base + key_total + key_head * 128u;
                const float k0 = k[l + 0u], k1 = k[l + 32u], k2 = k[l + 64u], k3 = k[l + 96u];
                const float decay = pending_g[t * value_heads + head];
                const float write = pending_beta[t * value_heads + head];

                float p0 = 0.0f;
                s0_0 *= decay; p0 = fma(k0, s0_0, p0);
                s0_1 *= decay; p0 = fma(k1, s0_1, p0);
                s0_2 *= decay; p0 = fma(k2, s0_2, p0);
                s0_3 *= decay; p0 = fma(k3, s0_3, p0);
                float p1 = 0.0f;
                s1_0 *= decay; p1 = fma(k0, s1_0, p1);
                s1_1 *= decay; p1 = fma(k1, s1_1, p1);
                s1_2 *= decay; p1 = fma(k2, s1_2, p1);
                s1_3 *= decay; p1 = fma(k3, s1_3, p1);
                float p2 = 0.0f;
                s2_0 *= decay; p2 = fma(k0, s2_0, p2);
                s2_1 *= decay; p2 = fma(k1, s2_1, p2);
                s2_2 *= decay; p2 = fma(k2, s2_2, p2);
                s2_3 *= decay; p2 = fma(k3, s2_3, p2);
                float p3 = 0.0f;
                s3_0 *= decay; p3 = fma(k0, s3_0, p3);
                s3_1 *= decay; p3 = fma(k1, s3_1, p3);
                s3_2 *= decay; p3 = fma(k2, s3_2, p3);
                s3_3 *= decay; p3 = fma(k3, s3_3, p3);
                const float memory0 = simd_sum(p0);
                const float memory1 = simd_sum(p1);
                const float memory2 = simd_sum(p2);
                const float memory3 = simd_sum(p3);

                const float4 v4 = *reinterpret_cast<device const float4*>(
                    base + 2u * key_total + head * value_dim + value_head);
                const float c0 = (v4.x - memory0) * write;
                const float c1 = (v4.y - memory1) * write;
                const float c2 = (v4.z - memory2) * write;
                const float c3 = (v4.w - memory3) * write;

                s0_0 = fma(k0, c0, s0_0); s0_1 = fma(k1, c0, s0_1); s0_2 = fma(k2, c0, s0_2); s0_3 = fma(k3, c0, s0_3);
                s1_0 = fma(k0, c1, s1_0); s1_1 = fma(k1, c1, s1_1); s1_2 = fma(k2, c1, s1_2); s1_3 = fma(k3, c1, s1_3);
                s2_0 = fma(k0, c2, s2_0); s2_1 = fma(k1, c2, s2_1); s2_2 = fma(k2, c2, s2_2); s2_3 = fma(k3, c2, s2_3);
                s3_0 = fma(k0, c3, s3_0); s3_1 = fma(k1, c3, s3_1); s3_2 = fma(k2, c3, s3_2); s3_3 = fma(k3, c3, s3_3);
            }

            srow0[l + 0u] = s0_0; srow0[l + 32u] = s0_1; srow0[l + 64u] = s0_2; srow0[l + 96u] = s0_3;
            srow1[l + 0u] = s1_0; srow1[l + 32u] = s1_1; srow1[l + 64u] = s1_2; srow1[l + 96u] = s1_3;
            srow2[l + 0u] = s2_0; srow2[l + 32u] = s2_1; srow2[l + 64u] = s2_2; srow2[l + 96u] = s2_3;
            srow3[l + 0u] = s3_0; srow3[l + 32u] = s3_1; srow3[l + 64u] = s3_2; srow3[l + 96u] = s3_3;
        }

        for (uint t = 0u; t < tokens; ++t) {
            device const float* base = conv + ulong(t) * ulong(row_stride);
            device const float* q = base + key_head * 128u;
            device const float* k = base + key_total + key_head * 128u;
            const float q0 = q[l + 0u], q1 = q[l + 32u], q2 = q[l + 64u], q3 = q[l + 96u];
            const float k0 = k[l + 0u], k1 = k[l + 32u], k2 = k[l + 64u], k3 = k[l + 96u];
            const float decay = g[t * value_heads + head];
            const float write = beta[t * value_heads + head];

            float p0 = 0.0f;
            s0_0 *= decay; p0 = fma(k0, s0_0, p0);
            s0_1 *= decay; p0 = fma(k1, s0_1, p0);
            s0_2 *= decay; p0 = fma(k2, s0_2, p0);
            s0_3 *= decay; p0 = fma(k3, s0_3, p0);
            float p1 = 0.0f;
            s1_0 *= decay; p1 = fma(k0, s1_0, p1);
            s1_1 *= decay; p1 = fma(k1, s1_1, p1);
            s1_2 *= decay; p1 = fma(k2, s1_2, p1);
            s1_3 *= decay; p1 = fma(k3, s1_3, p1);
            float p2 = 0.0f;
            s2_0 *= decay; p2 = fma(k0, s2_0, p2);
            s2_1 *= decay; p2 = fma(k1, s2_1, p2);
            s2_2 *= decay; p2 = fma(k2, s2_2, p2);
            s2_3 *= decay; p2 = fma(k3, s2_3, p2);
            float p3 = 0.0f;
            s3_0 *= decay; p3 = fma(k0, s3_0, p3);
            s3_1 *= decay; p3 = fma(k1, s3_1, p3);
            s3_2 *= decay; p3 = fma(k2, s3_2, p3);
            s3_3 *= decay; p3 = fma(k3, s3_3, p3);
            const float memory0 = simd_sum(p0);
            const float memory1 = simd_sum(p1);
            const float memory2 = simd_sum(p2);
            const float memory3 = simd_sum(p3);

            const float4 v4 = *reinterpret_cast<device const float4*>(
                base + 2u * key_total + head * value_dim + value_head);
            const float c0 = (v4.x - memory0) * write;
            const float c1 = (v4.y - memory1) * write;
            const float c2 = (v4.z - memory2) * write;
            const float c3 = (v4.w - memory3) * write;

            float a0 = 0.0f;
            s0_0 = fma(k0, c0, s0_0); a0 = fma(s0_0, q0, a0);
            s0_1 = fma(k1, c0, s0_1); a0 = fma(s0_1, q1, a0);
            s0_2 = fma(k2, c0, s0_2); a0 = fma(s0_2, q2, a0);
            s0_3 = fma(k3, c0, s0_3); a0 = fma(s0_3, q3, a0);
            float a1 = 0.0f;
            s1_0 = fma(k0, c1, s1_0); a1 = fma(s1_0, q0, a1);
            s1_1 = fma(k1, c1, s1_1); a1 = fma(s1_1, q1, a1);
            s1_2 = fma(k2, c1, s1_2); a1 = fma(s1_2, q2, a1);
            s1_3 = fma(k3, c1, s1_3); a1 = fma(s1_3, q3, a1);
            float a2 = 0.0f;
            s2_0 = fma(k0, c2, s2_0); a2 = fma(s2_0, q0, a2);
            s2_1 = fma(k1, c2, s2_1); a2 = fma(s2_1, q1, a2);
            s2_2 = fma(k2, c2, s2_2); a2 = fma(s2_2, q2, a2);
            s2_3 = fma(k3, c2, s2_3); a2 = fma(s2_3, q3, a2);
            float a3 = 0.0f;
            s3_0 = fma(k0, c3, s3_0); a3 = fma(s3_0, q0, a3);
            s3_1 = fma(k1, c3, s3_1); a3 = fma(s3_1, q1, a3);
            s3_2 = fma(k2, c3, s3_2); a3 = fma(s3_2, q2, a3);
            s3_3 = fma(k3, c3, s3_3); a3 = fma(s3_3, q3, a3);

            *reinterpret_cast<device float4*>(
                out_lane + ulong(t * value_heads + head) * ulong(value_dim) + ulong(value_head)) =
                float4(simd_sum(a0), simd_sum(a1), simd_sum(a2), simd_sum(a3));
        }
        return;
    }

    const uint index = group.x;
    const uint lane_index = tid;
    const uint value_head = index % value_dim;
    const uint head = index / value_dim;
    if (head >= value_heads || key_dim > 256u) {
        return;
    }

    const uint key_repeat = value_heads / key_heads;
    const uint key_head = tiled_kv ? (head % key_heads) : (head / key_repeat);
    device float* srow = state + ulong(head * value_dim + value_head) * ulong(key_dim);
    float s[8];
    uint i = 0u;
    for (uint d = lane_index; d < key_dim; d += 32u, ++i) {
        s[i] = srow[d];
    }

    if (pending_tokens > 0u) {
        for (uint t = 0u; t < pending_tokens; ++t) {
            device const float* base = pending_conv + ulong(t) * ulong(row_stride);
            device const float* k = base + key_total + key_head * key_dim;
            const float decay = pending_g[t * value_heads + head];
            const float write = pending_beta[t * value_heads + head];
            float partial = 0.0f;
            i = 0u;
            for (uint d = lane_index; d < key_dim; d += 32u, ++i) {
                const float value = s[i] * decay;
                s[i] = value;
                partial = fma(k[d], value, partial);
            }
            const float memory = simd_sum(partial);
            const float correction =
                (base[2u * key_total + head * value_dim + value_head] - memory) * write;
            i = 0u;
            for (uint d = lane_index; d < key_dim; d += 32u, ++i) {
                s[i] = fma(k[d], correction, s[i]);
            }
        }
        i = 0u;
        for (uint d = lane_index; d < key_dim; d += 32u, ++i) {
            srow[d] = s[i];
        }
    }

    for (uint t = 0u; t < tokens; ++t) {
        device const float* base = conv + ulong(t) * ulong(row_stride);
        device const float* q = base + key_head * key_dim;
        device const float* k = base + key_total + key_head * key_dim;
        const float decay = g[t * value_heads + head];
        const float write = beta[t * value_heads + head];
        float partial = 0.0f;
        i = 0u;
        for (uint d = lane_index; d < key_dim; d += 32u, ++i) {
            const float value = s[i] * decay;
            s[i] = value;
            partial = fma(k[d], value, partial);
        }
        const float memory = simd_sum(partial);
        const float correction =
            (base[2u * key_total + head * value_dim + value_head] - memory) * write;
        float accumulated = 0.0f;
        i = 0u;
        for (uint d = lane_index; d < key_dim; d += 32u, ++i) {
            const float value = fma(k[d], correction, s[i]);
            s[i] = value;
            accumulated = fma(value, q[d], accumulated);
        }
        const float y = simd_sum(accumulated);
        if (lane_index == 0u) {
            out_lane[ulong(t * value_heads + head) * ulong(value_dim) + ulong(value_head)] = y;
        }
    }
}

struct GdnDeferredPrepTreeBatched8Params {
    uint num_lanes;
    uint conv_dim;
    uint tree_lane_mask;
    uint v_heads;
    uint k_heads;
    uint cur_slot_mask;
    // Packed per-lane `row_off | (tokens << 16) | (pending_tokens << 24)`.
    uint lane_pack0, lane_pack1, lane_pack2, lane_pack3;
    uint lane_pack4, lane_pack5, lane_pack6, lane_pack7;
    uint cap_rows0, cap_rows1, cap_rows2, cap_rows3;
    uint cap_rows4, cap_rows5, cap_rows6, cap_rows7;
};

// Multi-lane (up to 8 concurrent speculative-verify sessions, mixed tree and linear-chain)
// fused GDN deferred prep reading separate contiguous FP32 `qkv`, `a`, `b` buffers and writing
// directly into each lane's ping-pong `pending_slab` (`nxt_slot`) for
// `gdn_step_tree_wy_deferred_batched8`. Eliminates per-lane `copy_f32`,
// `conv1d_silu_tree_deferred`, `normalize_qk_warp`, and `gdn_gates` dispatches.
kernel void gdn_deferred_prep_tree_f32_batched8(
    device const float* qkv_f32 [[buffer(0)]],
    device const float* a_f32 [[buffer(1)]],
    device const float* b_f32 [[buffer(2)]],
    device const ushort* conv_weight [[buffer(3)]],
    device const float* a_log [[buffer(4)]],
    device const float* dt_bias [[buffer(5)]],
    device float* conv_state0 [[buffer(6)]],
    device float* conv_state1 [[buffer(7)]],
    device float* conv_state2 [[buffer(8)]],
    device float* conv_state3 [[buffer(9)]],
    device float* conv_state4 [[buffer(10)]],
    device float* conv_state5 [[buffer(11)]],
    device float* conv_state6 [[buffer(12)]],
    device float* conv_state7 [[buffer(13)]],
    device float* slab0 [[buffer(14)]],
    device float* slab1 [[buffer(15)]],
    device float* slab2 [[buffer(16)]],
    device float* slab3 [[buffer(17)]],
    device float* slab4 [[buffer(18)]],
    device float* slab5 [[buffer(19)]],
    device float* slab6 [[buffer(20)]],
    device float* slab7 [[buffer(21)]],
    device const int* conv_idx0 [[buffer(22)]],
    device const int* conv_idx1 [[buffer(23)]],
    device const int* conv_idx2 [[buffer(24)]],
    device const int* conv_idx3 [[buffer(25)]],
    device const int* conv_idx4 [[buffer(26)]],
    device const int* conv_idx5 [[buffer(27)]],
    device const int* conv_idx6 [[buffer(28)]],
    device const int* conv_idx7 [[buffer(29)]],
    constant GdnDeferredPrepTreeBatched8Params& p [[buffer(30)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint lane = tgpig.y;
    if (lane >= p.num_lanes) {
        return;
    }

    uint pack = p.lane_pack0;
    uint cap_rows = p.cap_rows0;
    device float* conv_state = conv_state0;
    device float* slab = slab0;
    device const int* conv_idx = conv_idx0;
    switch (lane) {
        case 0u: pack = p.lane_pack0; cap_rows = p.cap_rows0; conv_state = conv_state0; slab = slab0; conv_idx = conv_idx0; break;
        case 1u: pack = p.lane_pack1; cap_rows = p.cap_rows1; conv_state = conv_state1; slab = slab1; conv_idx = conv_idx1; break;
        case 2u: pack = p.lane_pack2; cap_rows = p.cap_rows2; conv_state = conv_state2; slab = slab2; conv_idx = conv_idx2; break;
        case 3u: pack = p.lane_pack3; cap_rows = p.cap_rows3; conv_state = conv_state3; slab = slab3; conv_idx = conv_idx3; break;
        case 4u: pack = p.lane_pack4; cap_rows = p.cap_rows4; conv_state = conv_state4; slab = slab4; conv_idx = conv_idx4; break;
        case 5u: pack = p.lane_pack5; cap_rows = p.cap_rows5; conv_state = conv_state5; slab = slab5; conv_idx = conv_idx5; break;
        case 6u: pack = p.lane_pack6; cap_rows = p.cap_rows6; conv_state = conv_state6; slab = slab6; conv_idx = conv_idx6; break;
        default: pack = p.lane_pack7; cap_rows = p.cap_rows7; conv_state = conv_state7; slab = slab7; conv_idx = conv_idx7; break;
    }

    const uint row_off = pack & 0xFFFFu;
    const uint tokens = (pack >> 16u) & 0xFFu;
    const uint pending_tokens = (pack >> 24u) & 0xFFu;
    if (tokens > 16u) {
        return;
    }

    const uint conv_dim = p.conv_dim;
    const uint v_heads = p.v_heads;
    const uint k_heads = p.k_heads;
    const uint cur_slot = (p.cur_slot_mask >> lane) & 1u;
    const uint nxt_slot = 1u - cur_slot;
    const bool is_tree = ((p.tree_lane_mask >> lane) & 1u) != 0u;

    const ulong slot_floats = ulong(cap_rows) * ulong(2u * conv_dim + 2u * v_heads);
    device const float* cur_base = slab + ulong(cur_slot) * slot_floats;
    device float* nxt_base = slab + ulong(nxt_slot) * slot_floats;
    device const float* pending_qkv = cur_base;
    device float* conv_in_out = nxt_base;
    device float* conv_out = nxt_base + ulong(cap_rows) * ulong(conv_dim);
    device float* g_out = nxt_base + ulong(2u * cap_rows) * ulong(conv_dim);
    device float* beta_out = g_out + ulong(cap_rows) * ulong(v_heads);

    const uint c_quads = conv_dim >> 2u;
    const uint conv_groups = (c_quads + 127u) >> 7u;

    if (tgpig.x < conv_groups) {
        const uint qcol = tgpig.x * 128u + tid;
        if (qcol >= c_quads) {
            return;
        }
        device float4* st4 = reinterpret_cast<device float4*>(conv_state);
        float4 s0 = st4[0u * c_quads + qcol];
        float4 s1 = st4[1u * c_quads + qcol];
        float4 s2 = st4[2u * c_quads + qcol];

        if (pending_tokens > 0u) {
            device const float4* pq4 = reinterpret_cast<device const float4*>(pending_qkv);
            for (uint t = 0u; t < pending_tokens; ++t) {
                const float4 x3 = pq4[ulong(t) * ulong(c_quads) + ulong(qcol)];
                s0 = s1;
                s1 = s2;
                s2 = x3;
            }
            st4[0u * c_quads + qcol] = s0;
            st4[1u * c_quads + qcol] = s1;
            st4[2u * c_quads + qcol] = s2;
        }
        if (tokens == 0u) {
            return;
        }

        device const ushort4* w_ptr = reinterpret_cast<device const ushort4*>(conv_weight + qcol * 16u);
        const ushort4 wc0 = w_ptr[0];
        const ushort4 wc1 = w_ptr[1];
        const ushort4 wc2 = w_ptr[2];
        const ushort4 wc3 = w_ptr[3];
        const float4 w0 = as_type<float4>(uint4(wc0.x, wc1.x, wc2.x, wc3.x) << 16u);
        const float4 w1 = as_type<float4>(uint4(wc0.y, wc1.y, wc2.y, wc3.y) << 16u);
        const float4 w2 = as_type<float4>(uint4(wc0.z, wc1.z, wc2.z, wc3.z) << 16u);
        const float4 w3 = as_type<float4>(uint4(wc0.w, wc1.w, wc2.w, wc3.w) << 16u);

        device const float4* qkv4 = reinterpret_cast<device const float4*>(qkv_f32);
        device float4* cin4 = reinterpret_cast<device float4*>(conv_in_out);
        device float4* cout4 = reinterpret_cast<device float4*>(conv_out);
        const uint q_quads = k_heads * 32u;
        const uint qk_quads = q_quads * 2u;
        const bool do_norm = (k_heads > 0u) && (qcol < qk_quads);
        constexpr float INV_SCALE = 0.08838834764831845f; // 1 / sqrt(128)
        constexpr float Q_FACTOR = 1.0f / 128.0f;
        constexpr float RMS_EPS = 1e-6f / 128.0f;
        const float norm_factor = (qcol < q_quads) ? Q_FACTOR : INV_SCALE;

        for (uint r = 0u; r < tokens; ++r) {
            const float4 x3 = qkv4[ulong(row_off + r) * ulong(c_quads) + ulong(qcol)];
            cin4[ulong(r) * ulong(c_quads) + ulong(qcol)] = x3;
            float4 acc;
            if (is_tree) {
                device const int* taps = conv_idx + ulong(r) * 4u;
                const float4 t0 = gdn_deferred_prep_tree_tap4(taps[0], s0, s1, s2, cin4, qcol, c_quads);
                const float4 t1 = gdn_deferred_prep_tree_tap4(taps[1], s0, s1, s2, cin4, qcol, c_quads);
                const float4 t2 = gdn_deferred_prep_tree_tap4(taps[2], s0, s1, s2, cin4, qcol, c_quads);
                const float4 t3 = gdn_deferred_prep_tree_tap4(taps[3], s0, s1, s2, cin4, qcol, c_quads);
                acc = fma(w3, t3, fma(w2, t2, fma(w1, t1, w0 * t0)));
            } else {
                acc = fma(w3, x3, fma(w2, s2, fma(w1, s1, w0 * s0)));
                s0 = s1;
                s1 = s2;
                s2 = x3;
            }
            float4 val = acc / (1.0f + exp(-acc));
            if (do_norm) {
                const float sq = fma(val.x, val.x, fma(val.y, val.y, fma(val.z, val.z, val.w * val.w)));
                val *= norm_factor * rsqrt(simd_sum(sq) * (1.0f / 128.0f) + RMS_EPS);
            }
            cout4[ulong(r) * ulong(c_quads) + ulong(qcol)] = val;
        }
        return;
    }

    if (tokens == 0u) {
        return;
    }
    const uint hv = (tgpig.x - conv_groups) * 128u + tid;
    if (hv < v_heads) {
        const float neg_exp_a = -exp(a_log[hv]);
        const float dt_b = dt_bias[hv];
        for (uint r = 0u; r < tokens; ++r) {
            const ulong src_idx = ulong(row_off + r) * ulong(v_heads) + ulong(hv);
            const float a_val = a_f32[src_idx];
            const float b_val = b_f32[src_idx];
            const float x = a_val + dt_b;
            const float sp = (x > 20.0f) ? x : log(1.0f + exp(x));
            const ulong g_idx = ulong(r) * ulong(v_heads) + ulong(hv);
            g_out[g_idx] = exp(neg_exp_a * sp);
            beta_out[g_idx] = 1.0f / (1.0f + exp(-b_val));
        }
    }
}

struct GdnStepTreeWyDeferredBatched8Params {
    uint num_lanes;
    uint value_heads;
    uint value_dim;
    uint key_dim;
    uint key_heads;
    uint key_total;
    uint cur_slot_mask;
    uint tree_lane_mask;
    // Packed per-lane `row_off | (tokens << 16) | (pending_tokens << 24)`.
    uint lane_pack0, lane_pack1, lane_pack2, lane_pack3;
    uint lane_pack4, lane_pack5, lane_pack6, lane_pack7;
    uint cap_rows0, cap_rows1, cap_rows2, cap_rows3;
    uint cap_rows4, cap_rows5, cap_rows6, cap_rows7;
};

template <bool HalfTree>
static inline __attribute__((always_inline)) void gdn_step_tree_wy_deferred_batched_core(
    device const float* conv,
    device const float* g,
    device const float* beta,
    device const int* parent,
    bool is_tree,
    device const float* state,
    device float* out_lane,
    uint tokens,
    uint value_heads,
    uint value_dim,
    uint key_head,
    uint key_total,
    uint value_total,
    uint row_stride,
    uint head,
    uint dv_tile,
    uint owner_dv,
    uint sg,
    uint l,
    uint tid,
    threadgroup float* k_sub,
    threadgroup float* q_sub,
    threadgroup float* t_mat,
    threadgroup float* m_mat,
    threadgroup int* par_sh,
    threadgroup float* g_val_sh,
    threadgroup float* d_root_s,
    threadgroup float* beta_s) {
    constexpr uint MAX_W = 16u;
    constexpr uint SUB_STRIDE = 36u;
    constexpr uint ActiveLoadThreads = HalfTree ? 64u : 128u;

    if (tid < MAX_W) {
        par_sh[tid] = (tid < tokens) ? (is_tree ? parent[tid] : (int(tid) - 1)) : -1;
        g_val_sh[tid] = (tid < tokens) ? g[tid * value_heads + head] : 1.0f;
        beta_s[tid] = (tid < tokens) ? beta[tid * value_heads + head] : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < MAX_W) {
        float prod = (tid < tokens) ? 1.0f : 0.0f;
        int cur = (tid < tokens) ? int(tid) : -1;
        for (uint step = 0u; step < MAX_W && cur >= 0; ++step) {
            const uint u = uint(cur);
            prod *= g_val_sh[u];
            cur = (u == 0u) ? -1 : par_sh[u];
        }
        d_root_s[tid] = prod;
    }

    simdgroup_matrix<float, 8, 8> kk00(0.0f), kk01(0.0f), kk10(0.0f), kk11(0.0f);
    simdgroup_matrix<float, 8, 8> qk00(0.0f), qk01(0.0f), qk10(0.0f), qk11(0.0f);
    simdgroup_matrix<float, 8, 8> kh0(0.0f), kh1(0.0f), qh0(0.0f), qh1(0.0f);

    for (uint d0 = 0u; d0 < 128u; d0 += 32u) {
        if (tid < ActiveLoadThreads) {
            const uint r = tid >> 3u;
            const uint c = (tid & 7u) << 2u;
            float4 qv = float4(0.0f);
            float4 kv = float4(0.0f);
            if (r < tokens) {
                device const float* rptr = conv + ulong(r) * ulong(row_stride);
                qv = *reinterpret_cast<device const float4*>(rptr + ulong(key_head * 128u + d0 + c));
                kv = *reinterpret_cast<device const float4*>(rptr + ulong(key_total + key_head * 128u + d0 + c));
            }
            *reinterpret_cast<threadgroup float4*>(q_sub + r * SUB_STRIDE + c) = qv;
            *reinterpret_cast<threadgroup float4*>(k_sub + r * SUB_STRIDE + c) = kv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            for (uint tk = 0u; tk < 4u; ++tk) {
                const uint ko = tk * 8u;
                simdgroup_matrix<float, 8, 8> kl0, ql0, kr0;
                simdgroup_load(kl0, k_sub + 0u * SUB_STRIDE + ko, SUB_STRIDE, ulong2(0, 0), false);
                simdgroup_load(ql0, q_sub + 0u * SUB_STRIDE + ko, SUB_STRIDE, ulong2(0, 0), false);
                simdgroup_load(kr0, k_sub + 0u * SUB_STRIDE + ko, SUB_STRIDE, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(kk00, kl0, kr0, kk00);
                simdgroup_multiply_accumulate(qk00, ql0, kr0, qk00);
                if (!HalfTree) {
                    simdgroup_matrix<float, 8, 8> kl1, ql1, kr1;
                    simdgroup_load(kl1, k_sub + 8u * SUB_STRIDE + ko, SUB_STRIDE, ulong2(0, 0), false);
                    simdgroup_load(ql1, q_sub + 8u * SUB_STRIDE + ko, SUB_STRIDE, ulong2(0, 0), false);
                    simdgroup_load(kr1, k_sub + 8u * SUB_STRIDE + ko, SUB_STRIDE, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(kk01, kl0, kr1, kk01);
                    simdgroup_multiply_accumulate(kk10, kl1, kr0, kk10);
                    simdgroup_multiply_accumulate(kk11, kl1, kr1, kk11);
                    simdgroup_multiply_accumulate(qk01, ql0, kr1, qk01);
                    simdgroup_multiply_accumulate(qk10, ql1, kr0, qk10);
                    simdgroup_multiply_accumulate(qk11, ql1, kr1, qk11);
                }
            }
        } else {
            device const float* st_ptr = state + ulong(head * value_dim + owner_dv) * 128ul + ulong(d0);
            for (uint tk = 0u; tk < 4u; ++tk) {
                const uint ko = tk * 8u;
                simdgroup_matrix<float, 8, 8> s_t, kl0, ql0;
                simdgroup_load(s_t, st_ptr + ko, 128u, ulong2(0, 0), true);
                simdgroup_load(kl0, k_sub + 0u * SUB_STRIDE + ko, SUB_STRIDE, ulong2(0, 0), false);
                simdgroup_load(ql0, q_sub + 0u * SUB_STRIDE + ko, SUB_STRIDE, ulong2(0, 0), false);
                simdgroup_multiply_accumulate(kh0, kl0, s_t, kh0);
                simdgroup_multiply_accumulate(qh0, ql0, s_t, qh0);
                if (!HalfTree) {
                    simdgroup_matrix<float, 8, 8> kl1, ql1;
                    simdgroup_load(kl1, k_sub + 8u * SUB_STRIDE + ko, SUB_STRIDE, ulong2(0, 0), false);
                    simdgroup_load(ql1, q_sub + 8u * SUB_STRIDE + ko, SUB_STRIDE, ulong2(0, 0), false);
                    simdgroup_multiply_accumulate(kh1, kl1, s_t, kh1);
                    simdgroup_multiply_accumulate(qh1, ql1, s_t, qh1);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sg == 0u) {
        simdgroup_store(kk00, t_mat + 0u * MAX_W + 0u, MAX_W, ulong2(0, 0), false);
        simdgroup_store(qk00, m_mat + 0u * MAX_W + 0u, MAX_W, ulong2(0, 0), false);
        if (!HalfTree) {
            simdgroup_store(kk01, t_mat + 0u * MAX_W + 8u, MAX_W, ulong2(0, 0), false);
            simdgroup_store(kk10, t_mat + 8u * MAX_W + 0u, MAX_W, ulong2(0, 0), false);
            simdgroup_store(kk11, t_mat + 8u * MAX_W + 8u, MAX_W, ulong2(0, 0), false);
            simdgroup_store(qk01, m_mat + 0u * MAX_W + 8u, MAX_W, ulong2(0, 0), false);
            simdgroup_store(qk10, m_mat + 8u * MAX_W + 0u, MAX_W, ulong2(0, 0), false);
            simdgroup_store(qk11, m_mat + 8u * MAX_W + 8u, MAX_W, ulong2(0, 0), false);
        }
    } else {
        const uint col_off = (sg - 1u) * 8u;
        simdgroup_store(kh0, k_sub + 0u * SUB_STRIDE + col_off, SUB_STRIDE, ulong2(0, 0), false);
        simdgroup_store(qh0, q_sub + 0u * SUB_STRIDE + col_off, SUB_STRIDE, ulong2(0, 0), false);
        if (!HalfTree) {
            simdgroup_store(kh1, k_sub + 8u * SUB_STRIDE + col_off, SUB_STRIDE, ulong2(0, 0), false);
            simdgroup_store(qh1, q_sub + 8u * SUB_STRIDE + col_off, SUB_STRIDE, ulong2(0, 0), false);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < MAX_W * MAX_W; idx += 160u) {
        const uint i = idx >> 4u;
        const uint j = idx & 15u;
        float t_val = (i == j) ? 1.0f : 0.0f;
        float m_val = 0.0f;
        if (i < tokens && j <= i) {
            float prod = 1.0f;
            int cur = int(i);
            for (uint step = 0u; step < MAX_W && cur > int(j); ++step) {
                const uint u = uint(cur);
                prod *= g_val_sh[u];
                cur = (u == 0u) ? -1 : par_sh[u];
            }
            if (cur == int(j)) {
                m_val = prod * m_mat[idx];
                if (j < i) {
                    t_val = beta_s[i] * prod * t_mat[idx];
                }
            }
        }
        t_mat[idx] = t_val;
        m_mat[idx] = m_val;
    }

    if (tid < ActiveLoadThreads) {
        const uint r = tid >> 3u;
        const uint c = (tid & 7u) << 2u;
        float4 r_val = float4(0.0f);
        float4 o_val = float4(0.0f);
        if (r < tokens) {
            const float dr = d_root_s[r];
            const float bt = beta_s[r];
            const float4 v4 = *reinterpret_cast<device const float4*>(
                conv + ulong(r) * ulong(row_stride) + ulong(2u * key_total + head * value_dim + dv_tile + c));
            const float4 kh4 = *reinterpret_cast<threadgroup const float4*>(k_sub + r * SUB_STRIDE + c);
            const float4 qh4 = *reinterpret_cast<threadgroup const float4*>(q_sub + r * SUB_STRIDE + c);
            r_val = bt * fma(float4(-dr), kh4, v4);
            o_val = dr * qh4;
        }
        *reinterpret_cast<threadgroup float4*>(k_sub + r * SUB_STRIDE + c) = r_val;
        *reinterpret_cast<threadgroup float4*>(q_sub + r * SUB_STRIDE + c) = o_val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        for (uint r = 1u; r < tokens; ++r) {
            const float a_row = (l < MAX_W) ? t_mat[r * MAX_W + l] : 0.0f;
            float sum = 0.0f;
            for (uint m = 0u; m < r; ++m) {
                const float a_rm = simd_shuffle(a_row, ushort(m));
                if (l <= m) {
                    sum = fma(a_rm, t_mat[m * MAX_W + l], sum);
                }
            }
            if (l < MAX_W) {
                t_mat[r * MAX_W + l] = (l < r) ? (-sum) : ((l == r) ? 1.0f : 0.0f);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg >= 1u) {
        const uint col_off = (sg - 1u) * 8u;
        simdgroup_matrix<float, 8, 8> t00, r0, m00, o0;
        simdgroup_load(t00, t_mat + 0u * MAX_W + 0u, MAX_W, ulong2(0, 0), false);
        simdgroup_load(r0, k_sub + 0u * SUB_STRIDE + col_off, SUB_STRIDE, ulong2(0, 0), false);

        simdgroup_matrix<float, 8, 8> u0(0.0f);
        simdgroup_multiply_accumulate(u0, t00, r0, u0);

        simdgroup_load(m00, m_mat + 0u * MAX_W + 0u, MAX_W, ulong2(0, 0), false);
        simdgroup_load(o0, q_sub + 0u * SUB_STRIDE + col_off, SUB_STRIDE, ulong2(0, 0), false);
        simdgroup_multiply_accumulate(o0, m00, u0, o0);
        simdgroup_store(o0, q_sub + 0u * SUB_STRIDE + col_off, SUB_STRIDE, ulong2(0, 0), false);

        if (!HalfTree) {
            simdgroup_matrix<float, 8, 8> t10, t11, r1, m10, m11, o1;
            simdgroup_load(t10, t_mat + 8u * MAX_W + 0u, MAX_W, ulong2(0, 0), false);
            simdgroup_load(t11, t_mat + 8u * MAX_W + 8u, MAX_W, ulong2(0, 0), false);
            simdgroup_load(r1, k_sub + 8u * SUB_STRIDE + col_off, SUB_STRIDE, ulong2(0, 0), false);

            simdgroup_matrix<float, 8, 8> u1(0.0f);
            simdgroup_multiply_accumulate(u1, t10, r0, u1);
            simdgroup_multiply_accumulate(u1, t11, r1, u1);

            simdgroup_load(m10, m_mat + 8u * MAX_W + 0u, MAX_W, ulong2(0, 0), false);
            simdgroup_load(m11, m_mat + 8u * MAX_W + 8u, MAX_W, ulong2(0, 0), false);
            simdgroup_load(o1, q_sub + 8u * SUB_STRIDE + col_off, SUB_STRIDE, ulong2(0, 0), false);
            simdgroup_multiply_accumulate(o1, m10, u0, o1);
            simdgroup_multiply_accumulate(o1, m11, u1, o1);
            simdgroup_store(o1, q_sub + 8u * SUB_STRIDE + col_off, SUB_STRIDE, ulong2(0, 0), false);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < ActiveLoadThreads) {
        const uint r = tid >> 3u;
        const uint c = (tid & 7u) << 2u;
        if (r < tokens) {
            *reinterpret_cast<device float4*>(
                out_lane + ulong(r) * ulong(value_total) + ulong(head * value_dim + dv_tile + c)) =
                *reinterpret_cast<threadgroup const float4*>(q_sub + r * SUB_STRIDE + c);
        }
    }
}

// Multi-lane (up to 8 concurrent speculative-verify sessions, mixed tree and linear-chain)
// WY-factored deferred gated delta recurrence in one 3D dispatch `(value_heads, value_dim/32, lanes)`
// with `160` threads (`5` simdgroups, `6.6 KiB` SRAM). Commits `pending_tokens` from `cur_slot`
// into `state`, then evaluates speculative tree/chain `tokens <= 16` from `nxt_slot`.
kernel void gdn_step_tree_wy_deferred_batched8(
    device float* out [[buffer(0)]],
    device float* state0 [[buffer(1)]],
    device float* state1 [[buffer(2)]],
    device float* state2 [[buffer(3)]],
    device float* state3 [[buffer(4)]],
    device float* state4 [[buffer(5)]],
    device float* state5 [[buffer(6)]],
    device float* state6 [[buffer(7)]],
    device float* state7 [[buffer(8)]],
    device const float* slab0 [[buffer(9)]],
    device const float* slab1 [[buffer(10)]],
    device const float* slab2 [[buffer(11)]],
    device const float* slab3 [[buffer(12)]],
    device const float* slab4 [[buffer(13)]],
    device const float* slab5 [[buffer(14)]],
    device const float* slab6 [[buffer(15)]],
    device const float* slab7 [[buffer(16)]],
    device const int* parent0 [[buffer(17)]],
    device const int* parent1 [[buffer(18)]],
    device const int* parent2 [[buffer(19)]],
    device const int* parent3 [[buffer(20)]],
    device const int* parent4 [[buffer(21)]],
    device const int* parent5 [[buffer(22)]],
    device const int* parent6 [[buffer(23)]],
    device const int* parent7 [[buffer(24)]],
    constant GdnStepTreeWyDeferredBatched8Params& p [[buffer(25)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint3 tpg [[threads_per_threadgroup]],
    uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint MAX_W = 16u;
    constexpr uint SUB_STRIDE = 36u;

    const uint lane = group.z;
    if (lane >= p.num_lanes) {
        return;
    }

    uint pack = p.lane_pack0;
    uint cap_rows = p.cap_rows0;
    device float* state = state0;
    device const float* slab = slab0;
    device const int* parent = parent0;
    switch (lane) {
        case 0u: pack = p.lane_pack0; cap_rows = p.cap_rows0; state = state0; slab = slab0; parent = parent0; break;
        case 1u: pack = p.lane_pack1; cap_rows = p.cap_rows1; state = state1; slab = slab1; parent = parent1; break;
        case 2u: pack = p.lane_pack2; cap_rows = p.cap_rows2; state = state2; slab = slab2; parent = parent2; break;
        case 3u: pack = p.lane_pack3; cap_rows = p.cap_rows3; state = state3; slab = slab3; parent = parent3; break;
        case 4u: pack = p.lane_pack4; cap_rows = p.cap_rows4; state = state4; slab = slab4; parent = parent4; break;
        case 5u: pack = p.lane_pack5; cap_rows = p.cap_rows5; state = state5; slab = slab5; parent = parent5; break;
        case 6u: pack = p.lane_pack6; cap_rows = p.cap_rows6; state = state6; slab = slab6; parent = parent6; break;
        default: pack = p.lane_pack7; cap_rows = p.cap_rows7; state = state7; slab = slab7; parent = parent7; break;
    }

    const uint row_off = pack & 0xFFFFu;
    const uint tokens = (pack >> 16u) & 0xFFu;
    const uint pending_tokens = (pack >> 24u) & 0xFFu;
    const uint value_heads = p.value_heads;
    const uint value_dim = p.value_dim;
    const uint key_dim = p.key_dim;
    const uint raw_key_heads = p.key_heads;
    const bool tiled_kv = (raw_key_heads & GDN_TILED_KV_FLAG) != 0u;
    const uint key_heads = raw_key_heads & GDN_KEY_HEADS_MASK;
    const uint key_total = p.key_total;
    const uint head = group.x;
    const uint dv_tile = group.y * 32u;
    if (head >= value_heads || dv_tile + 32u > value_dim || key_heads == 0u
        || (value_heads % key_heads) != 0u || tokens > MAX_W || key_dim != 128u || tpg.x != 160u) {
        return;
    }

    const uint sg = tid >> 5u;
    const uint l = tid & 31u;
    const uint key_repeat = value_heads / key_heads;
    const uint key_head = tiled_kv ? (head % key_heads) : (head / key_repeat);
    const uint value_total = value_heads * value_dim;
    const uint row_stride = 2u * key_total + value_total;
    const uint owner_dv = (sg >= 1u) ? (dv_tile + (sg - 1u) * 8u) : dv_tile;
    const uint cur_slot = (p.cur_slot_mask >> lane) & 1u;
    const uint nxt_slot = 1u - cur_slot;
    const bool is_tree = ((p.tree_lane_mask >> lane) & 1u) != 0u;

    const ulong slot_floats = ulong(cap_rows) * ulong(2u * row_stride + 2u * value_heads);
    device const float* cur_base = slab + ulong(cur_slot) * slot_floats;
    device const float* nxt_base = slab + ulong(nxt_slot) * slot_floats;
    device const float* pending_conv = cur_base + ulong(cap_rows) * ulong(row_stride);
    device const float* pending_g = cur_base + ulong(2u * cap_rows) * ulong(row_stride);
    device const float* pending_beta = pending_g + ulong(cap_rows) * ulong(value_heads);
    device const float* conv = nxt_base + ulong(cap_rows) * ulong(row_stride);
    device const float* g = nxt_base + ulong(2u * cap_rows) * ulong(row_stride);
    device const float* beta = g + ulong(cap_rows) * ulong(value_heads);
    device float* out_lane = out + ulong(row_off) * ulong(value_total);

    alignas(16) threadgroup float k_sub[MAX_W * SUB_STRIDE];
    alignas(16) threadgroup float q_sub[MAX_W * SUB_STRIDE];
    alignas(16) threadgroup float t_mat[MAX_W * MAX_W];
    alignas(16) threadgroup float m_mat[MAX_W * MAX_W];
    threadgroup int par_sh[MAX_W];
    threadgroup float g_val_sh[MAX_W];
    threadgroup float d_root_s[MAX_W];
    threadgroup float beta_s[MAX_W];

    if (pending_tokens > 0u && sg >= 1u) {
        for (uint half_v = 0u; half_v < 2u; ++half_v) {
            const uint v0 = owner_dv + half_v * 4u;
            device float* srow0 = state + ulong(head * value_dim + v0 + 0u) * 128ul;
            device float* srow1 = state + ulong(head * value_dim + v0 + 1u) * 128ul;
            device float* srow2 = state + ulong(head * value_dim + v0 + 2u) * 128ul;
            device float* srow3 = state + ulong(head * value_dim + v0 + 3u) * 128ul;

            float s0_0 = srow0[l + 0u], s0_1 = srow0[l + 32u], s0_2 = srow0[l + 64u], s0_3 = srow0[l + 96u];
            float s1_0 = srow1[l + 0u], s1_1 = srow1[l + 32u], s1_2 = srow1[l + 64u], s1_3 = srow1[l + 96u];
            float s2_0 = srow2[l + 0u], s2_1 = srow2[l + 32u], s2_2 = srow2[l + 64u], s2_3 = srow2[l + 96u];
            float s3_0 = srow3[l + 0u], s3_1 = srow3[l + 32u], s3_2 = srow3[l + 64u], s3_3 = srow3[l + 96u];

            for (uint t = 0u; t < pending_tokens; ++t) {
                device const float* p_row = pending_conv + ulong(t) * ulong(row_stride);
                device const float* pk = p_row + key_total + key_head * 128u;
                const float k0 = pk[l + 0u], k1 = pk[l + 32u], k2 = pk[l + 64u], k3 = pk[l + 96u];
                const float dec = pending_g[t * value_heads + head];
                const float wrt = pending_beta[t * value_heads + head];
                device const float* pv = p_row + 2u * key_total + head * value_dim + v0;

                float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
                s0_0 *= dec; p0 = fma(k0, s0_0, p0);
                s0_1 *= dec; p0 = fma(k1, s0_1, p0);
                s0_2 *= dec; p0 = fma(k2, s0_2, p0);
                s0_3 *= dec; p0 = fma(k3, s0_3, p0);

                s1_0 *= dec; p1 = fma(k0, s1_0, p1);
                s1_1 *= dec; p1 = fma(k1, s1_1, p1);
                s1_2 *= dec; p1 = fma(k2, s1_2, p1);
                s1_3 *= dec; p1 = fma(k3, s1_3, p1);

                s2_0 *= dec; p2 = fma(k0, s2_0, p2);
                s2_1 *= dec; p2 = fma(k1, s2_1, p2);
                s2_2 *= dec; p2 = fma(k2, s2_2, p2);
                s2_3 *= dec; p2 = fma(k3, s2_3, p2);

                s3_0 *= dec; p3 = fma(k0, s3_0, p3);
                s3_1 *= dec; p3 = fma(k1, s3_1, p3);
                s3_2 *= dec; p3 = fma(k2, s3_2, p3);
                s3_3 *= dec; p3 = fma(k3, s3_3, p3);

                const float4 mem4 = simd_sum(float4(p0, p1, p2, p3));
                const float4 vin4 = *reinterpret_cast<device const float4*>(pv);
                const float4 corr4 = (vin4 - mem4) * wrt;

                s0_0 = fma(k0, corr4.x, s0_0); s0_1 = fma(k1, corr4.x, s0_1);
                s0_2 = fma(k2, corr4.x, s0_2); s0_3 = fma(k3, corr4.x, s0_3);
                s1_0 = fma(k0, corr4.y, s1_0); s1_1 = fma(k1, corr4.y, s1_1);
                s1_2 = fma(k2, corr4.y, s1_2); s1_3 = fma(k3, corr4.y, s1_3);
                s2_0 = fma(k0, corr4.z, s2_0); s2_1 = fma(k1, corr4.z, s2_1);
                s2_2 = fma(k2, corr4.z, s2_2); s2_3 = fma(k3, corr4.z, s2_3);
                s3_0 = fma(k0, corr4.w, s3_0); s3_1 = fma(k1, corr4.w, s3_1);
                s3_2 = fma(k2, corr4.w, s3_2); s3_3 = fma(k3, corr4.w, s3_3);
            }

            srow0[l + 0u] = s0_0; srow0[l + 32u] = s0_1; srow0[l + 64u] = s0_2; srow0[l + 96u] = s0_3;
            srow1[l + 0u] = s1_0; srow1[l + 32u] = s1_1; srow1[l + 64u] = s1_2; srow1[l + 96u] = s1_3;
            srow2[l + 0u] = s2_0; srow2[l + 32u] = s2_1; srow2[l + 64u] = s2_2; srow2[l + 96u] = s2_3;
            srow3[l + 0u] = s3_0; srow3[l + 32u] = s3_1; srow3[l + 64u] = s3_2; srow3[l + 96u] = s3_3;
        }
        simdgroup_barrier(mem_flags::mem_device);
    }

    if (tokens == 0u) {
        return;
    }

    if (tokens <= 8u) {
        gdn_step_tree_wy_deferred_batched_core<true>(
            conv, g, beta, parent, is_tree, state, out_lane, tokens, value_heads, value_dim,
            key_head, key_total, value_total, row_stride, head, dv_tile, owner_dv,
            sg, l, tid, k_sub, q_sub, t_mat, m_mat, par_sh, g_val_sh, d_root_s, beta_s);
    } else {
        gdn_step_tree_wy_deferred_batched_core<false>(
            conv, g, beta, parent, is_tree, state, out_lane, tokens, value_heads, value_dim,
            key_head, key_total, value_total, row_stride, head, dv_tile, owner_dv,
            sg, l, tid, k_sub, q_sub, t_mat, m_mat, par_sh, g_val_sh, d_root_s, beta_s);
    }
}

// =============================================================================
// Model-agnostic GPU SplitMix64 N-gram hashing & raw Q4G64 row-cache gather
// =============================================================================

constant uint NGRAM_HASH_MAX_SIZE = 8u;
constant uint NGRAM_HASH_MAX_HEADS = 32u;
constant uint NGRAM_HASH_FLAG_TREE_PARENTS = 1u;
constant uint NGRAM_HASH_FLAG_PACK_TOKENS = 2u;
constant uint ROW_CACHE_SENTINEL_SLOT = 0xFFFFFFFFu;
constant uint ROW_CACHE_FLAG_BF16_SCALE = 1u;

struct NgramHashLaneDesc {
    uint token_offset;
    uint out_row_offset;
    uint token_count;
    uint pad0;
    long prior_tokens[NGRAM_HASH_MAX_SIZE];
};

static_assert(sizeof(NgramHashLaneDesc) == 80,
              "NgramHashLaneDesc must be 80 bytes");

struct NgramHashParams {
    uint lane_count;
    uint ngram_size;
    uint heads_per_ngram;
    uint ngram_heads;
    uint flags;
    uint pad0;
    long eos_token_id;
    long layer_multipliers[NGRAM_HASH_MAX_SIZE];
    long head_vocab_sizes[NGRAM_HASH_MAX_HEADS];
    long head_offsets[NGRAM_HASH_MAX_HEADS];
};

static_assert(sizeof(NgramHashParams) == 608,
              "NgramHashParams must be 608 bytes");

// Compute per-head `(local_row, global_row)` n-gram table indices directly from
// GPU token buffers (`linear` chains or parent-indexed `tree` layouts) with
// per-lane rolling prior context and EOS context reset. Optionally compacts
// per-lane verify tokens into contiguous `[total_rows]` when `FLAG_PACK_TOKENS`
// is set.
//
// Dispatch: `grid = (ceil_div(max_lane_tokens, 32), lane_count, 1)`, `threads = (32, 1, 1)`.
kernel void ngram_hash_splitmix64_u32(
    device const uint* tokens_u32 [[buffer(0)]],
    device const int* parents_i32 [[buffer(1)]],
    constant NgramHashLaneDesc* lane_descs [[buffer(2)]],
    device uint2* out_rows [[buffer(3)]],
    device uint* out_packed_tokens [[buffer(4)]],
    constant NgramHashParams& params [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]) {
    uint tok_idx = gid.x;
    uint lane_idx = gid.y;
    if (lane_idx >= params.lane_count) {
        return;
    }
    constant NgramHashLaneDesc& desc = lane_descs[lane_idx];
    if (tok_idx >= desc.token_count) {
        return;
    }

    uint self_tok = tokens_u32[desc.token_offset + tok_idx];
    if ((params.flags & NGRAM_HASH_FLAG_PACK_TOKENS) != 0u) {
        out_packed_tokens[desc.out_row_offset + tok_idx] = self_tok;
    }

    bool use_tree = (params.flags & NGRAM_HASH_FLAG_TREE_PARENTS) != 0u;
    uint ngram_size = min(params.ngram_size, NGRAM_HASH_MAX_SIZE);
    uint context_len = (ngram_size > 0u) ? (ngram_size - 1u) : 0u;

    long window[NGRAM_HASH_MAX_SIZE];
    for (uint s = 0u; s < ngram_size; ++s) {
        window[s] = params.eos_token_id;
    }
    window[0] = long(self_tok);

    int cur = use_tree ? parents_i32[desc.token_offset + tok_idx] : (int(tok_idx) - 1);
    uint past_steps = 0u;
    for (uint s = 1u; s < ngram_size; ++s) {
        long tok;
        if (cur >= 0) {
            uint u = uint(cur);
            tok = long(tokens_u32[desc.token_offset + u]);
            cur = use_tree ? parents_i32[desc.token_offset + u] : (cur - 1);
        } else {
            past_steps += 1u;
            if (past_steps <= context_len) {
                tok = desc.prior_tokens[context_len - past_steps];
            } else {
                tok = params.eos_token_id;
            }
        }
        if (tok == params.eos_token_id) {
            break;
        }
        window[s] = tok;
    }

    uint out_token_row = desc.out_row_offset + tok_idx;
    for (uint ngram = 2u; ngram <= ngram_size; ++ngram) {
        ulong mixed_u = ulong(window[0]) * ulong(params.layer_multipliers[0]);
        for (uint s = 1u; s < ngram; ++s) {
            mixed_u ^= ulong(window[s]) * ulong(params.layer_multipliers[s]);
        }
        long mixed = long(mixed_u);
        uint head_base = (ngram - 2u) * params.heads_per_ngram;
        for (uint g = 0u; g < params.heads_per_ngram; ++g) {
            uint head_idx = head_base + g;
            if (head_idx >= params.ngram_heads) {
                continue;
            }
            long vocab_size = params.head_vocab_sizes[head_idx];
            long rem = mixed % vocab_size;
            if (rem < 0l) {
                rem += vocab_size;
            }
            uint local_row = uint(rem);
            uint global_row = uint(rem + params.head_offsets[head_idx]);
            out_rows[out_token_row * params.ngram_heads + head_idx] =
                uint2(local_row, global_row);
        }
    }
}

// Gather-dequantize raw Q4G64 rows from a 2-buffer SoA StorageModeShared slab
// (`slab_packed`: 64B/128-dim row, `slab_meta`: 8B interleaved `(scale_u16, bias_u16)`
// per 128-dim row, supporting both BF16 and F16 scales/biases) into exact FP32.
//
// Strict bounds check: `slot_id == 0xFFFFFFFFu || slot_id >= allocated_slots`
// writes `0.0f` safely and returns without touching the slab (zero MMU fault on
// sentinel/OOB or aborted HostStep).
//
// Dispatch: `grid = (num_lookups, 1, 1)`, `threads = (32, 1, 1)`.
// `params = uint4(num_lookups, row_width, allocated_slots, flags)`.
kernel void row_cache_gather_q4g64_f32(
    device const uint* slot_ids [[buffer(0)]],
    device const uint* slab_packed [[buffer(1)]],
    device const ushort2* slab_meta [[buffer(2)]],
    device float* out_f32 [[buffer(3)]],
    constant uint4& params [[buffer(4)]],
    uint row_idx [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    uint num_lookups = params.x;
    uint row_width = params.y;
    uint allocated_slots = params.z;
    uint flags = params.w;
    if (row_idx >= num_lookups) {
        return;
    }

    uint vec4_per_row = row_width >> 2u;
    device float4* dst4 =
        reinterpret_cast<device float4*>(out_f32) + ulong(row_idx) * ulong(vec4_per_row);
    uint slot_id = slot_ids[row_idx];
    if (slot_id == ROW_CACHE_SENTINEL_SLOT || slot_id >= allocated_slots) {
        for (uint c4 = tid; c4 < vec4_per_row; c4 += 32u) {
            dst4[c4] = float4(0.0f);
        }
        return;
    }

    uint words_per_row = row_width >> 3u;
    uint groups_per_row = row_width >> 6u;
    device const uint* row_packed = slab_packed + ulong(slot_id) * ulong(words_per_row);
    device const ushort2* row_meta = slab_meta + ulong(slot_id) * ulong(groups_per_row);
    bool is_bf16 = (flags & ROW_CACHE_FLAG_BF16_SCALE) != 0u;

    for (uint c4 = tid; c4 < vec4_per_row; c4 += 32u) {
        uint group = c4 >> 4u;
        ushort2 sb = row_meta[group];
        float scale = is_bf16
            ? as_type<float>(uint(sb.x) << 16u)
            : float(as_type<half>(sb.x));
        float bias = is_bf16
            ? as_type<float>(uint(sb.y) << 16u)
            : float(as_type<half>(sb.y));

        uint word = row_packed[c4 >> 1u];
        uint shift = (c4 & 1u) << 4u;
        float4 q = float4(
            float((word >> shift) & 0xFu),
            float((word >> (shift + 4u)) & 0xFu),
            float((word >> (shift + 8u)) & 0xFu),
            float((word >> (shift + 12u)) & 0xFu));
        dst4[c4] = fma(q, float4(scale), float4(bias));
    }
}

// Gather-dequantize raw affine G64 (`Q4G64`, `Q5G64`, `Q6G64`, `Q8G64`) rows
// from a 2-buffer SoA StorageModeShared slab (`slab_packed`: `bits * 2` uint32
// words per 64-element group, `slab_meta`: 4B interleaved `(scale_u16, bias_u16)`
// per 64-element group supporting both BF16 and F16 scales/biases) into exact FP32.
//
// Strict bounds check: `slot_id == 0xFFFFFFFFu || slot_id >= allocated_slots`
// (or unsupported `quant_bits`) writes `0.0f` safely and returns without touching
// the slab (zero MMU fault on sentinel/OOB or aborted HostStep).
//
// Dispatch: `grid = (num_lookups, 1, 1)`, `threads = (32, 1, 1)`.
// `params = uint4(num_lookups, row_width, allocated_slots, flags)` where
// `flags & 1` selects `BF16(1)/F16(0)` scale dtype and `(flags >> 8) & 0xFF`
// carries `quant_bits` in `{4, 5, 6, 8}`.
kernel void row_cache_gather_affine_g64_f32(
    device const uint* slot_ids [[buffer(0)]],
    device const uint* slab_packed [[buffer(1)]],
    device const ushort2* slab_meta [[buffer(2)]],
    device float* out_f32 [[buffer(3)]],
    constant uint4& params [[buffer(4)]],
    uint row_idx [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    uint num_lookups = params.x;
    uint row_width = params.y;
    uint allocated_slots = params.z;
    uint flags = params.w;
    if (row_idx >= num_lookups) {
        return;
    }

    uint vec4_per_row = row_width >> 2u;
    device float4* dst4 =
        reinterpret_cast<device float4*>(out_f32) + ulong(row_idx) * ulong(vec4_per_row);
    uint slot_id = slot_ids[row_idx];
    uint quant_bits = (flags >> 8u) & 0xFFu;
    bool valid_bits = (quant_bits == 4u || quant_bits == 5u || quant_bits == 6u || quant_bits == 8u);
    if (slot_id == ROW_CACHE_SENTINEL_SLOT || slot_id >= allocated_slots || !valid_bits) {
        for (uint c4 = tid; c4 < vec4_per_row; c4 += 32u) {
            dst4[c4] = float4(0.0f);
        }
        return;
    }

    uint groups_per_row = row_width >> 6u;
    uint words_per_group = quant_bits << 1u;
    uint words_per_row = groups_per_row * words_per_group;
    device const uint* row_packed = slab_packed + ulong(slot_id) * ulong(words_per_row);
    device const ushort2* row_meta = slab_meta + ulong(slot_id) * ulong(groups_per_row);
    bool is_bf16 = (flags & ROW_CACHE_FLAG_BF16_SCALE) != 0u;

    for (uint c4 = tid; c4 < vec4_per_row; c4 += 32u) {
        uint group = c4 >> 4u;
        uint in_grp = c4 & 15u;
        ushort2 sb = row_meta[group];
        float scale = is_bf16
            ? as_type<float>(uint(sb.x) << 16u)
            : float(as_type<half>(sb.x));
        float bias = is_bf16
            ? as_type<float>(uint(sb.y) << 16u)
            : float(as_type<half>(sb.y));

        device const uint* gp = row_packed + ulong(group) * ulong(words_per_group);
        float4 q;
        if (quant_bits == 4u) {
            uint word = gp[in_grp >> 1u];
            uint shift = (in_grp & 1u) << 4u;
            q = float4(
                float((word >> shift) & 0xFu),
                float((word >> (shift + 4u)) & 0xFu),
                float((word >> (shift + 8u)) & 0xFu),
                float((word >> (shift + 12u)) & 0xFu));
        } else if (quant_bits == 5u) {
            uint bit0 = in_grp * 20u;
            uint w_idx = bit0 >> 5u;
            uint sh = bit0 & 31u;
            ulong bits64 = (ulong(gp[w_idx]) | (ulong(sh > 12u ? gp[w_idx + 1u] : 0u) << 32ul))
                >> ulong(sh);
            uint lo20 = uint(bits64);
            q = float4(
                float(lo20 & 0x1Fu),
                float((lo20 >> 5u) & 0x1Fu),
                float((lo20 >> 10u) & 0x1Fu),
                float((lo20 >> 15u) & 0x1Fu));
        } else if (quant_bits == 6u) {
            uint bit0 = in_grp * 24u;
            uint w_idx = bit0 >> 5u;
            uint sh = bit0 & 31u;
            ulong bits64 = (ulong(gp[w_idx]) | (ulong(sh > 8u ? gp[w_idx + 1u] : 0u) << 32ul))
                >> ulong(sh);
            uint lo24 = uint(bits64);
            q = float4(
                float(lo24 & 0x3Fu),
                float((lo24 >> 6u) & 0x3Fu),
                float((lo24 >> 12u) & 0x3Fu),
                float((lo24 >> 18u) & 0x3Fu));
        } else {
            uchar4 q8 = as_type<uchar4>(row_packed[c4]);
            q = float4(q8);
        }
        dst4[c4] = fma(q, float4(scale), float4(bias));
    }
}

struct TreeVerifyPrepParams {
    uint src_offset;
    uint tokens;
    uint old_seq_len;
    uint ple_kernel_size;
    uint ple_dilation;
    uint ple_state_len;
    uint _pad0;
    uint _pad1;
};

// Prepare per-lane GPU tree-verify metadata (`parents_buf`, 3D MRoPE
// `positions_buf`, 4-tap causal `gdn_conv_idx_buf`, and optional dilated causal
// `ple_conv_idx_buf`) directly from GPU-resident `verify_parent` and
// `verify_depths` buffers produced by `draft_select_tree_gpu` (zero CPU sync).
//
// Dispatch: `grid = (1, 1, 1)`, `threads = (16, 1, 1)`.
kernel void tree_verify_prep_gpu(
    device const int* src_parents [[buffer(0)]],
    device const uint* src_depths [[buffer(1)]],
    device int* dst_parents [[buffer(2)]],
    device int* dst_positions [[buffer(3)]],
    device int* dst_gdn_conv_idx [[buffer(4)]],
    device int* dst_ple_conv_idx [[buffer(5)]],
    constant TreeVerifyPrepParams& p [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup int tg_par[16];
    const uint tokens = min(p.tokens, 16u);
    int par = -1;
    if (tid < tokens) {
        int raw_par = src_parents[p.src_offset + tid];
        par = (tid == 0u || raw_par < 0 || raw_par >= int(tid)) ? -1 : raw_par;
        dst_parents[tid] = par;
    }
    if (tid < 16u) {
        tg_par[tid] = par;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid >= tokens) {
        return;
    }

    const int pos = int(p.old_seq_len + src_depths[p.src_offset + tid]);
    const ulong pos_base = ulong(p.old_seq_len + tid) * 3ul;
    dst_positions[pos_base] = pos;
    dst_positions[pos_base + 1ul] = pos;
    dst_positions[pos_base + 2ul] = pos;

    // 4-tap causal conv indices (`kernel_size = 4, dilation = 1, state_len = 3`).
    for (uint k = 0u; k < 4u; ++k) {
        const uint dist = 3u - k;
        int cur = int(tid);
        int past = 0;
        for (uint step = 0u; step < dist; ++step) {
            if (cur >= 0) {
                cur = tg_par[cur];
                if (cur < 0) {
                    past = 1;
                }
            } else {
                past += 1;
            }
        }
        dst_gdn_conv_idx[tid * 4u + k] = (cur >= 0) ? (3 + cur) : (3 - past);
    }

    // Optional dilated causal conv indices matching `build_ple_tree_conv_indices`.
    const uint ple_k = min(p.ple_kernel_size, 8u);
    if (ple_k > 0u) {
        const int state_len = int(p.ple_state_len);
        for (uint k = 0u; k < ple_k; ++k) {
            const uint dist = (ple_k - 1u - k) * p.ple_dilation;
            int cur = int(tid);
            int past = 0;
            for (uint step = 0u; step < dist; ++step) {
                if (cur >= 0) {
                    cur = tg_par[cur];
                    if (cur < 0) {
                        past = 1;
                    }
                } else {
                    past += 1;
                }
            }
            dst_ple_conv_idx[tid * ple_k + k] = (cur >= 0) ? (state_len + cur) : (state_len - past);
        }
    }
}

// ---------------------------------------------------------------------------
// Single-output BF16 HC norm & companion BF16 inter-op activation kernels
// ---------------------------------------------------------------------------

constant uint HC_BF16_FLAG_VEC4_OK = 1u;
constant uint HC_BF16_FLAG_BRANCH_BF16 = 2u;
constant uint HC_BF16_FLAG_WRITE_F32 = 4u;
constant uint HC_BF16_FLAG_SRC_BF16 = 8u;
constant uint HC_BF16_FLAG_DELTA_BF16 = 16u;
constant uint HC_BF16_FLAG_Z_BF16 = 32u;

inline ushort4 gated_hc_f32x4_to_bf16_rne(float4 v) {
    return ushort4(
        gated_hc_f32_to_bf16_rne(v.x),
        gated_hc_f32_to_bf16_rne(v.y),
        gated_hc_f32_to_bf16_rne(v.z),
        gated_hc_f32_to_bf16_rne(v.w));
}

inline float4 gated_hc_bf16x4_to_f32(ushort4 bits) {
    return as_type<float4>(uint4(bits) << 16u);
}

struct HcInjectRmsNormBf16Params {
    uint tokens;
    uint zero_padded_rows;
    uint num_streams;
    uint hidden_size;
    float eps;
    uint flags;
    uint pad0;
    uint pad1;
};

struct GroupedRmsNormBf16Params {
    uint tokens;
    uint zero_padded_rows;
    uint num_groups;
    uint group_dim;
    float eps;
    uint flags;
    uint pad0;
    uint pad1;
};

struct HcSplitSiluInjectBf16Params {
    uint tokens;
    uint zero_padded_rows;
    uint lowrank;
    uint num_streams;
    uint src_stride;
    float inv_scale;
    uint flags;
    uint pad0;
};

struct HcGatedMixBf16Params {
    uint tokens;
    uint zero_padded_rows;
    uint num_streams;
    uint hidden_size;
    float inv_num_streams;
    uint flags;
    uint pad0;
    uint pad1;
};

struct GdnNormSigmoidBf16Params {
    uint rows;
    uint zero_padded_rows;
    uint heads;
    uint head_dim;
    uint z_stride;
    uint z_col_offset;
    float eps;
    uint flags;
};

struct MulSigmoidBf16Params {
    uint tokens;
    uint zero_padded_rows;
    uint width;
    uint flags;
};

// Single-output fused HC residual injection + grouped RMSNorm -> FP32 `hyper_out` +
// RNE BF16 `norm_bf16` (eliminating redundant FP32 `norm_out` writes).
//
// 1. `hyper_out[t, s, d] = hyper_in[t, s, d] + branch[t, d] * inject_w[t, s]`
//    (`hyper_out` may alias `hyper_in`; `branch` may be FP32 or BF16).
// 2. `norm_bf16[t, s, d] = bf16_rne(hyper_out[t, s, d] * rsqrt(mean(hyper_out[t, s]^2) + eps) * norm_weight[s, d])`
// 3. Tail rows `t in tokens..zero_padded_rows` are zero-filled in `norm_bf16` without
//    touching `hyper_in`, `hyper_out`, `branch`, or `inject_w`.
// Grid: `(zero_padded_rows * num_streams, 1, 1)`, threadgroup: `(threads, 1, 1)`.
kernel void hc_inject_scale_add_rmsnorm_bf16(
    device const float* hyper_in [[buffer(0)]],
    device const void* branch_raw [[buffer(1)]],
    device const float* inject_w [[buffer(2)]],
    device const float* norm_weight [[buffer(3)]],
    device float* hyper_out [[buffer(4)]],
    device ushort* norm_bf16 [[buffer(5)]],
    constant HcInjectRmsNormBf16Params& p [[buffer(6)]],
    uint tg_idx [[threadgroup_position_in_grid]],
    uint lane [[thread_position_in_threadgroup]],
    uint threads [[threads_per_threadgroup]]) {
    const uint total_padded_rows = p.zero_padded_rows * p.num_streams;
    if (tg_idx >= total_padded_rows) {
        return;
    }
    const uint t = tg_idx / p.num_streams;
    const uint s = tg_idx % p.num_streams;
    const uint width = p.hidden_size;
    const bool vec4_ok = ((p.flags & HC_BF16_FLAG_VEC4_OK) != 0u) && ((width & 3u) == 0u);
    device ushort* n_dst = norm_bf16 + ulong(tg_idx) * ulong(width);

    if (t >= p.tokens) {
        if (vec4_ok) {
            const uint quads = width >> 2u;
            device ushort4* nd4 = reinterpret_cast<device ushort4*>(n_dst);
            for (uint q = lane; q < quads; q += threads) {
                nd4[q] = ushort4(0u);
            }
        } else {
            for (uint i = lane; i < width; i += threads) {
                n_dst[i] = 0u;
            }
        }
        return;
    }

    const float w_s = inject_w[tg_idx];
    const bool branch_is_bf16 = (p.flags & HC_BF16_FLAG_BRANCH_BF16) != 0u;
    device const float* h_src = hyper_in + ulong(tg_idx) * ulong(width);
    device const float* nw = norm_weight + ulong(s) * ulong(width);
    device float* h_dst = hyper_out + ulong(tg_idx) * ulong(width);

    threadgroup float simd_totals[GATED_HC_MAX_SIMDGROUPS];
    const uint num_sg = threads >> 5u;

    // Fast register-cached `float4` -> `ushort4` path (`threads == 256`, `width <= 2048`):
    // holds updated FP32 `hyper_out` in registers so `hyper_out` is never re-read from DRAM.
    if (threads == 256u && vec4_ok && width <= 2048u) {
        const uint quads = width >> 2u;
        device const float4* hs4 = reinterpret_cast<device const float4*>(h_src);
        device const float4* nw4 = reinterpret_cast<device const float4*>(nw);
        device float4* hd4 = reinterpret_cast<device float4*>(h_dst);
        device ushort4* nd4 = reinterpret_cast<device ushort4*>(n_dst);

        float partial = 0.0f;
        float4 u0 = float4(0.0f);
        float4 u1 = float4(0.0f);
        const uint q1 = 256u + lane;

        if (branch_is_bf16) {
            device const ushort4* bs4 = reinterpret_cast<device const ushort4*>(
                static_cast<device const ushort*>(branch_raw) + ulong(t) * ulong(width));
            if (lane < quads) {
                u0 = fma(gated_hc_bf16x4_to_f32(bs4[lane]), w_s, hs4[lane]);
                hd4[lane] = u0;
                partial = fma(u0.x, u0.x, fma(u0.y, u0.y, fma(u0.z, u0.z, u0.w * u0.w)));
            }
            if (q1 < quads) {
                u1 = fma(gated_hc_bf16x4_to_f32(bs4[q1]), w_s, hs4[q1]);
                hd4[q1] = u1;
                partial = fma(u1.x, u1.x, fma(u1.y, u1.y, fma(u1.z, u1.z, fma(u1.w, u1.w, partial))));
            }
        } else {
            device const float4* bs4 = reinterpret_cast<device const float4*>(
                static_cast<device const float*>(branch_raw) + ulong(t) * ulong(width));
            if (lane < quads) {
                u0 = fma(bs4[lane], w_s, hs4[lane]);
                hd4[lane] = u0;
                partial = fma(u0.x, u0.x, fma(u0.y, u0.y, fma(u0.z, u0.z, u0.w * u0.w)));
            }
            if (q1 < quads) {
                u1 = fma(bs4[q1], w_s, hs4[q1]);
                hd4[q1] = u1;
                partial = fma(u1.x, u1.x, fma(u1.y, u1.y, fma(u1.z, u1.z, fma(u1.w, u1.w, partial))));
            }
        }

        partial = simd_sum(partial);
        if ((lane & 31u) == 0u) {
            simd_totals[lane >> 5u] = partial;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint sg_lane = lane & 31u;
        const float sum = simd_sum(sg_lane < 8u ? simd_totals[sg_lane] : 0.0f);
        const float inv_rms = rsqrt(sum / float(width) + p.eps);

        if (lane < quads) {
            nd4[lane] = gated_hc_f32x4_to_bf16_rne((u0 * inv_rms) * nw4[lane]);
        }
        if (q1 < quads) {
            nd4[q1] = gated_hc_f32x4_to_bf16_rne((u1 * inv_rms) * nw4[q1]);
        }
        return;
    }

    float partial = 0.0f;
    if (branch_is_bf16) {
        device const ushort* b16 = static_cast<device const ushort*>(branch_raw) + ulong(t) * ulong(width);
        for (uint i = lane; i < width; i += threads) {
            const float u = fma(gated_hc_bf16_to_f32(b16[i]), w_s, h_src[i]);
            h_dst[i] = u;
            partial = fma(u, u, partial);
        }
    } else {
        device const float* b32 = static_cast<device const float*>(branch_raw) + ulong(t) * ulong(width);
        for (uint i = lane; i < width; i += threads) {
            const float u = fma(b32[i], w_s, h_src[i]);
            h_dst[i] = u;
            partial = fma(u, u, partial);
        }
    }
    partial = simd_sum(partial);

    float sum = partial;
    if (num_sg > 1u) {
        if ((lane & 31u) == 0u) {
            simd_totals[lane >> 5u] = partial;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint sg_lane = lane & 31u;
        sum = simd_sum(sg_lane < num_sg ? simd_totals[sg_lane] : 0.0f);
    }

    const float inv_rms = rsqrt(sum / float(width) + p.eps);
    for (uint i = lane; i < width; i += threads) {
        n_dst[i] = gated_hc_f32_to_bf16_rne(h_dst[i] * inv_rms * nw[i]);
    }
}

// Grouped RMSNorm over FP32 `[tokens, num_groups, group_dim]` -> RNE BF16
// `[zero_padded_rows, num_groups, group_dim]` with optional tail zero-padding.
// Grid: `(zero_padded_rows * num_groups, 1, 1)`, threadgroup: `(threads, 1, 1)`.
kernel void grouped_rmsnorm_bf16(
    device const float* x [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device ushort* out_bf16 [[buffer(2)]],
    constant GroupedRmsNormBf16Params& p [[buffer(3)]],
    uint tg_idx [[threadgroup_position_in_grid]],
    uint lane [[thread_position_in_threadgroup]],
    uint threads [[threads_per_threadgroup]]) {
    const uint total_padded_rows = p.zero_padded_rows * p.num_groups;
    if (tg_idx >= total_padded_rows) {
        return;
    }
    const uint t = tg_idx / p.num_groups;
    const uint g = tg_idx % p.num_groups;
    const uint width = p.group_dim;
    const bool vec4_ok = ((p.flags & HC_BF16_FLAG_VEC4_OK) != 0u) && ((width & 3u) == 0u);
    device ushort* dst = out_bf16 + ulong(tg_idx) * ulong(width);

    if (t >= p.tokens) {
        if (vec4_ok) {
            const uint quads = width >> 2u;
            device ushort4* dst4 = reinterpret_cast<device ushort4*>(dst);
            for (uint q = lane; q < quads; q += threads) {
                dst4[q] = ushort4(0u);
            }
        } else {
            for (uint i = lane; i < width; i += threads) {
                dst[i] = 0u;
            }
        }
        return;
    }

    device const float* src = x + ulong(tg_idx) * ulong(width);
    device const float* w = weight + ulong(g) * ulong(width);
    threadgroup float simd_totals[GATED_HC_MAX_SIMDGROUPS];
    const uint num_sg = threads >> 5u;

    if (threads == 256u && vec4_ok && width <= 2048u) {
        const uint quads = width >> 2u;
        device const float4* src4 = reinterpret_cast<device const float4*>(src);
        device const float4* w4 = reinterpret_cast<device const float4*>(w);
        device ushort4* dst4 = reinterpret_cast<device ushort4*>(dst);
        float partial = 0.0f;
        float4 v0 = float4(0.0f);
        float4 v1 = float4(0.0f);
        const uint q1 = 256u + lane;
        if (lane < quads) {
            v0 = src4[lane];
            partial = fma(v0.x, v0.x, fma(v0.y, v0.y, fma(v0.z, v0.z, v0.w * v0.w)));
        }
        if (q1 < quads) {
            v1 = src4[q1];
            partial = fma(v1.x, v1.x, fma(v1.y, v1.y, fma(v1.z, v1.z, fma(v1.w, v1.w, partial))));
        }
        partial = simd_sum(partial);
        if ((lane & 31u) == 0u) {
            simd_totals[lane >> 5u] = partial;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint sg_lane = lane & 31u;
        const float sum = simd_sum(sg_lane < 8u ? simd_totals[sg_lane] : 0.0f);
        const float inv_rms = rsqrt(sum / float(width) + p.eps);
        if (lane < quads) {
            dst4[lane] = gated_hc_f32x4_to_bf16_rne((v0 * inv_rms) * w4[lane]);
        }
        if (q1 < quads) {
            dst4[q1] = gated_hc_f32x4_to_bf16_rne((v1 * inv_rms) * w4[q1]);
        }
        return;
    }

    float partial = 0.0f;
    for (uint i = lane; i < width; i += threads) {
        const float v = src[i];
        partial = fma(v, v, partial);
    }
    partial = simd_sum(partial);

    float sum = partial;
    if (num_sg > 1u) {
        if ((lane & 31u) == 0u) {
            simd_totals[lane >> 5u] = partial;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint sg_lane = lane & 31u;
        sum = simd_sum(sg_lane < num_sg ? simd_totals[sg_lane] : 0.0f);
    }

    const float inv_rms = rsqrt(sum / float(width) + p.eps);
    for (uint i = lane; i < width; i += threads) {
        dst[i] = gated_hc_f32_to_bf16_rne(src[i] * inv_rms * w[i]);
    }
}

// Fused HC `[tokens, src_stride]` (`FP32` or `BF16`) ->
// - `down_bf16[t, c] = bf16_rne(silu(src[t, c] * inv_scale))` for `c < lowrank`
//   (zero-padded for `t in tokens..zero_padded_rows`)
// - `inject_out[t, s] = 2.0 * sigmoid(src[t, lowrank + s] * inv_scale)` for `s < num_streams`
// Grid: `(ceil_div(lowrank + num_streams, 128), zero_padded_rows, 1)`, TG: `(128, 1, 1)`.
kernel void hc_split_silu_inject_to_bf16(
    device const void* src_raw [[buffer(0)]],
    device ushort* down_bf16 [[buffer(1)]],
    device float* inject_out [[buffer(2)]],
    constant HcSplitSiluInjectBf16Params& p [[buffer(3)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint row = tgpig.y;
    const uint col = tgpig.x * 128u + tid;
    const uint total_cols = p.lowrank + p.num_streams;
    if (row >= p.zero_padded_rows || col >= total_cols) {
        return;
    }
    if (row >= p.tokens) {
        if (col < p.lowrank) {
            down_bf16[ulong(row) * ulong(p.lowrank) + ulong(col)] = 0u;
        }
        return;
    }
    const ulong src_idx = ulong(row) * ulong(p.src_stride) + ulong(col);
    float raw_val;
    if ((p.flags & HC_BF16_FLAG_SRC_BF16) != 0u) {
        raw_val = gated_hc_bf16_to_f32(static_cast<device const ushort*>(src_raw)[src_idx]);
    } else {
        raw_val = static_cast<device const float*>(src_raw)[src_idx];
    }
    const float v = raw_val * p.inv_scale;
    if (col < p.lowrank) {
        const float act = v / (1.0f + exp(-v));
        down_bf16[ulong(row) * ulong(p.lowrank) + ulong(col)] = gated_hc_f32_to_bf16_rne(act);
    } else {
        const uint s = col - p.lowrank;
        inject_out[ulong(row) * ulong(p.num_streams) + ulong(s)] = 2.0f / (1.0f + exp(-v));
    }
}

// BF16-native gated stream mixer reading `normed_bf16` (`[tokens, num_streams, hidden_size]`)
// and `up_gate` (`FP32` or `BF16`), writing RNE BF16 `mixed_bf16` (`[zero_padded_rows, hidden_size]`)
// and optionally FP32 `mixed_f32` (`[tokens, hidden_size]`) when `HC_BF16_FLAG_WRITE_F32` is set.
// Grid: `(ceil_div(work_cols, 128), zero_padded_rows, 1)`, TG: `(128, 1, 1)` where
// `work_cols = hidden_size / 4` when `HC_BF16_FLAG_VEC4_OK` is set, else `hidden_size`.
kernel void hc_gated_mix_bf16(
    device const ushort* normed_bf16 [[buffer(0)]],
    device const void* up_gate_raw [[buffer(1)]],
    device ushort* mixed_bf16 [[buffer(2)]],
    device float* mixed_f32 [[buffer(3)]],
    constant HcGatedMixBf16Params& p [[buffer(4)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint row = tgpig.y;
    const uint idx = tgpig.x * 128u + tid;
    if (row >= p.zero_padded_rows) {
        return;
    }
    const bool vec4_ok = ((p.flags & HC_BF16_FLAG_VEC4_OK) != 0u) && ((p.hidden_size & 3u) == 0u);
    const bool up_is_bf16 = (p.flags & HC_BF16_FLAG_SRC_BF16) != 0u;
    const bool write_f32 = (p.flags & HC_BF16_FLAG_WRITE_F32) != 0u;

    if (vec4_ok) {
        const uint quads = p.hidden_size >> 2u;
        if (idx >= quads) {
            return;
        }
        device ushort4* dst_bf16 = reinterpret_cast<device ushort4*>(mixed_bf16);
        const ulong out_idx = ulong(row) * ulong(quads) + ulong(idx);
        if (row >= p.tokens) {
            dst_bf16[out_idx] = ushort4(0u);
            return;
        }
        device const ushort4* norm4 = reinterpret_cast<device const ushort4*>(normed_bf16);
        const ulong base = ulong(row) * ulong(p.num_streams) * ulong(quads) + ulong(idx);
        float4 acc = float4(0.0f);
        if (up_is_bf16) {
            device const ushort4* up4 = static_cast<device const ushort4*>(up_gate_raw);
            for (uint s = 0u; s < p.num_streams; ++s) {
                const ulong si = base + ulong(s) * ulong(quads);
                const float4 u = gated_hc_bf16x4_to_f32(up4[si]);
                const float4 g = 1.0f / (1.0f + exp(-u));
                acc = fma(g, gated_hc_bf16x4_to_f32(norm4[si]), acc);
            }
        } else {
            device const float4* up4 = static_cast<device const float4*>(up_gate_raw);
            for (uint s = 0u; s < p.num_streams; ++s) {
                const ulong si = base + ulong(s) * ulong(quads);
                const float4 g = 1.0f / (1.0f + exp(-up4[si]));
                acc = fma(g, gated_hc_bf16x4_to_f32(norm4[si]), acc);
            }
        }
        const float4 res = acc * p.inv_num_streams;
        dst_bf16[out_idx] = gated_hc_f32x4_to_bf16_rne(res);
        if (write_f32) {
            reinterpret_cast<device float4*>(mixed_f32)[out_idx] = res;
        }
        return;
    }

    if (idx >= p.hidden_size) {
        return;
    }
    const ulong out_idx = ulong(row) * ulong(p.hidden_size) + ulong(idx);
    if (row >= p.tokens) {
        mixed_bf16[out_idx] = 0u;
        return;
    }
    const ulong base = ulong(row) * ulong(p.num_streams) * ulong(p.hidden_size) + ulong(idx);
    float acc = 0.0f;
    if (up_is_bf16) {
        device const ushort* up16 = static_cast<device const ushort*>(up_gate_raw);
        for (uint s = 0u; s < p.num_streams; ++s) {
            const ulong si = base + ulong(s) * ulong(p.hidden_size);
            const float g = 1.0f / (1.0f + exp(-gated_hc_bf16_to_f32(up16[si])));
            acc = fma(g, gated_hc_bf16_to_f32(normed_bf16[si]), acc);
        }
    } else {
        device const float* up32 = static_cast<device const float*>(up_gate_raw);
        for (uint s = 0u; s < p.num_streams; ++s) {
            const ulong si = base + ulong(s) * ulong(p.hidden_size);
            const float g = 1.0f / (1.0f + exp(-up32[si]));
            acc = fma(g, gated_hc_bf16_to_f32(normed_bf16[si]), acc);
        }
    }
    const float res = acc * p.inv_num_streams;
    mixed_bf16[out_idx] = gated_hc_f32_to_bf16_rne(res);
    if (write_f32) {
        mixed_f32[out_idx] = res;
    }
}

// Fused per-head `RMSNorm(delta_out, norm_weight, eps) * sigmoid(z)` -> contiguous row-major
// RNE BF16 `out_bf16` (`head_dim == 128`) with optional tail zero-padding (`zero_padded_rows`).
// Supports FP32 or BF16 `delta_out` and dense FP32 or dense/strided BF16 `z`.
// Grid: `(ceil_div(heads, 4), zero_padded_rows, 1)`, threadgroup: `(128, 1, 1)`.
kernel void gdn_norm_sigmoid_to_bf16(
    device const void* delta_raw [[buffer(0)]],
    device const void* z_raw [[buffer(1)]],
    device const float* norm_weight [[buffer(2)]],
    device ushort* out_bf16 [[buffer(3)]],
    constant GdnNormSigmoidBf16Params& p [[buffer(4)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
    const uint head = tgpig.x * 4u + uint(sg);
    const uint row = tgpig.y;
    if (row >= p.zero_padded_rows || head >= p.heads || p.head_dim != 128u) {
        return;
    }
    const uint cols = p.heads * 128u;
    const ulong base = ulong(row) * ulong(cols) + ulong(head * 128u);
    const uint off = uint(lane) * 4u;
    device ushort4* dst4 = reinterpret_cast<device ushort4*>(out_bf16 + base + off);

    if (row >= p.rows) {
        *dst4 = ushort4(0u);
        return;
    }

    float4 d4;
    if ((p.flags & HC_BF16_FLAG_DELTA_BF16) != 0u) {
        device const ushort* d16 = static_cast<device const ushort*>(delta_raw) + base + off;
        d4 = gated_hc_bf16x4_to_f32(*reinterpret_cast<device const ushort4*>(d16));
    } else {
        device const float* d32 = static_cast<device const float*>(delta_raw) + base + off;
        d4 = *reinterpret_cast<device const float4*>(d32);
    }

    float4 z4;
    if ((p.flags & HC_BF16_FLAG_Z_BF16) != 0u) {
        device const ushort* z16 = static_cast<device const ushort*>(z_raw)
            + ulong(row) * ulong(p.z_stride)
            + ulong(p.z_col_offset + head * 128u + off);
        z4 = gated_hc_bf16x4_to_f32(*reinterpret_cast<device const ushort4*>(z16));
    } else {
        device const float* z32 = static_cast<device const float*>(z_raw)
            + ulong(row) * ulong(p.z_stride)
            + ulong(p.z_col_offset + head * 128u + off);
        z4 = *reinterpret_cast<device const float4*>(z32);
    }

    const float4 w4 = *reinterpret_cast<device const float4*>(norm_weight + off);
    const float sq = fma(d4.x, d4.x, fma(d4.y, d4.y, fma(d4.z, d4.z, d4.w * d4.w)));
    const float inv_rms = rsqrt(simd_sum(sq) * (1.0f / 128.0f) + p.eps);
    const float4 sig_z = 1.0f / (1.0f + exp(-z4));
    const float4 y4 = (d4 * inv_rms) * w4 * sig_z;
    *dst4 = gated_hc_f32x4_to_bf16_rne(y4);
}

// Fused `out_bf16[t, d] = bf16_rne(x[t, d] * sigmoid(gate[t, d]))` with optional
// tail zero-padding (`t in tokens..zero_padded_rows`).
// Grid: `(ceil_div(work_cols, 128), zero_padded_rows, 1)`, TG: `(128, 1, 1)`.
kernel void mul_sigmoid_to_bf16(
    device const float* x [[buffer(0)]],
    device const float* gate [[buffer(1)]],
    device ushort* out_bf16 [[buffer(2)]],
    constant MulSigmoidBf16Params& p [[buffer(3)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint row = tgpig.y;
    const uint idx = tgpig.x * 128u + tid;
    if (row >= p.zero_padded_rows) {
        return;
    }
    const bool vec4_ok = ((p.flags & HC_BF16_FLAG_VEC4_OK) != 0u) && ((p.width & 3u) == 0u);
    if (vec4_ok) {
        const uint quads = p.width >> 2u;
        if (idx >= quads) {
            return;
        }
        const ulong out_idx = ulong(row) * ulong(quads) + ulong(idx);
        device ushort4* dst4 = reinterpret_cast<device ushort4*>(out_bf16);
        if (row >= p.tokens) {
            dst4[out_idx] = ushort4(0u);
            return;
        }
        const float4 xv = reinterpret_cast<device const float4*>(x)[out_idx];
        const float4 gv = reinterpret_cast<device const float4*>(gate)[out_idx];
        const float4 yv = xv / (1.0f + exp(-gv));
        dst4[out_idx] = gated_hc_f32x4_to_bf16_rne(yv);
        return;
    }
    if (idx >= p.width) {
        return;
    }
    const ulong out_idx = ulong(row) * ulong(p.width) + ulong(idx);
    if (row >= p.tokens) {
        out_bf16[out_idx] = 0u;
        return;
    }
    out_bf16[out_idx] = gated_hc_f32_to_bf16_rne(x[out_idx] / (1.0f + exp(-gate[out_idx])));
}

// ============================================================================
// Batched Phase-0 Speculative Tree Compaction Kernels
// (`capture_compact_tree_rows_batched8`, `gdn_compact_tree_pending_batched30`,
//  `qsa_compact_tree_kv_batched10`)
// ============================================================================

struct TreeCompactPathDesc {
    uint accepted_count;
    uint path[16];
};

struct CaptureCompactTreeLaneDesc {
    uint row_offset;
    uint accepted_count;
    uint path[16];
};

struct CaptureCompactTreeBatched8Params {
    uint num_slots;
    uint num_lanes;
    uint hidden_size;
    uint _pad0;
    CaptureCompactTreeLaneDesc lanes[8];
};

// In-place batched compaction of up to 8 capture-slot buffers across up to 8 lanes
// for strictly increasing `path[i] >= i` (`i = 0..accepted_count`). Eliminates
// `num_slots * num_lanes * 2` sequential gather+copy dispatches and intermediate
// scratch copies in a single Phase-0 launch.
// Grid: `(ceil_div(ceil_div(hidden_size, 4), 256), num_slots, num_lanes)`, TG: `(256, 1, 1)`.
kernel void capture_compact_tree_rows_batched8(
    device float* slot0 [[buffer(0)]],
    device float* slot1 [[buffer(1)]],
    device float* slot2 [[buffer(2)]],
    device float* slot3 [[buffer(3)]],
    device float* slot4 [[buffer(4)]],
    device float* slot5 [[buffer(5)]],
    device float* slot6 [[buffer(6)]],
    device float* slot7 [[buffer(7)]],
    constant CaptureCompactTreeBatched8Params& p [[buffer(8)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint slot_idx = tgpig.y;
    const uint lane = tgpig.z;
    if (slot_idx >= p.num_slots || slot_idx >= 8u || lane >= p.num_lanes || lane >= 8u) {
        return;
    }
    const CaptureCompactTreeLaneDesc ld = p.lanes[lane];
    const uint count = min(ld.accepted_count, 16u);
    const uint col = (tgpig.x * 256u + tid) * 4u;
    if (count == 0u || col >= p.hidden_size) {
        return;
    }
    device float* buf = (slot_idx == 0u) ? slot0
        : (slot_idx == 1u) ? slot1
        : (slot_idx == 2u) ? slot2
        : (slot_idx == 3u) ? slot3
        : (slot_idx == 4u) ? slot4
        : (slot_idx == 5u) ? slot5
        : (slot_idx == 6u) ? slot6
        : slot7;
    const uint h = p.hidden_size;
    const bool vec4_ok = ((h & 3u) == 0u) && (col + 3u < h);
    for (uint dst_row = 0u; dst_row < count; ++dst_row) {
        const uint src_node = ld.path[dst_row];
        if (src_node != dst_row) {
            const ulong src_off = ulong(ld.row_offset + src_node) * ulong(h) + ulong(col);
            const ulong dst_off = ulong(ld.row_offset + dst_row) * ulong(h) + ulong(col);
            if (vec4_ok) {
                *reinterpret_cast<device float4*>(buf + dst_off) =
                    *reinterpret_cast<device const float4*>(buf + src_off);
            } else {
                for (uint j = 0u; j < 4u && col + j < h; ++j) {
                    buf[dst_off + j] = buf[src_off + j];
                }
            }
        }
    }
}

struct GdnCompactTreeSlabEntry {
    uint cap_rows;
    uint cur_slot;
    uint path_idx;
    uint _pad0;
};

struct GdnCompactTreePendingBatched30Params {
    uint num_slabs;
    uint conv_dim;
    uint v_heads;
    uint num_paths;
    GdnCompactTreeSlabEntry entries[30];
    TreeCompactPathDesc paths[8];
};

inline void gdn_compact_quad_in_place(
    device float* base,
    uint src_row,
    uint dst_row,
    uint col,
    uint stride) {
    if (col >= stride) {
        return;
    }
    const ulong src_off = ulong(src_row) * ulong(stride) + ulong(col);
    const ulong dst_off = ulong(dst_row) * ulong(stride) + ulong(col);
    if (((stride & 3u) == 0u) && (col + 3u < stride)) {
        *reinterpret_cast<device float4*>(base + dst_off) =
            *reinterpret_cast<device const float4*>(base + src_off);
    } else {
        for (uint j = 0u; j < 4u && col + j < stride; ++j) {
            base[dst_off + j] = base[src_off + j];
        }
    }
}

// Batched in-place compaction of up to 30 GDN deferred pending slabs (`[slot0, slot1]`,
// each `[qkv, conv, g, beta]`) in 1 dispatch across layers and/or lanes.
// Grid: `(ceil_div(ceil_div(max(conv_dim, v_heads), 4), 256), num_slabs, 1)`, TG: `(256, 1, 1)`.
kernel void gdn_compact_tree_pending_batched30(
    device float* s0 [[buffer(0)]],
    device float* s1 [[buffer(1)]],
    device float* s2 [[buffer(2)]],
    device float* s3 [[buffer(3)]],
    device float* s4 [[buffer(4)]],
    device float* s5 [[buffer(5)]],
    device float* s6 [[buffer(6)]],
    device float* s7 [[buffer(7)]],
    device float* s8 [[buffer(8)]],
    device float* s9 [[buffer(9)]],
    device float* s10 [[buffer(10)]],
    device float* s11 [[buffer(11)]],
    device float* s12 [[buffer(12)]],
    device float* s13 [[buffer(13)]],
    device float* s14 [[buffer(14)]],
    device float* s15 [[buffer(15)]],
    device float* s16 [[buffer(16)]],
    device float* s17 [[buffer(17)]],
    device float* s18 [[buffer(18)]],
    device float* s19 [[buffer(19)]],
    device float* s20 [[buffer(20)]],
    device float* s21 [[buffer(21)]],
    device float* s22 [[buffer(22)]],
    device float* s23 [[buffer(23)]],
    device float* s24 [[buffer(24)]],
    device float* s25 [[buffer(25)]],
    device float* s26 [[buffer(26)]],
    device float* s27 [[buffer(27)]],
    device float* s28 [[buffer(28)]],
    device float* s29 [[buffer(29)]],
    constant GdnCompactTreePendingBatched30Params& p [[buffer(30)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint idx = tgpig.y;
    if (idx >= p.num_slabs || idx >= 30u) {
        return;
    }
    const uint col = (tgpig.x * 256u + tid) * 4u;
    const uint max_stride = max(p.conv_dim, p.v_heads);
    if (col >= max_stride) {
        return;
    }
    const GdnCompactTreeSlabEntry ent = p.entries[idx];
    if (ent.path_idx >= p.num_paths || ent.path_idx >= 8u) {
        return;
    }
    const TreeCompactPathDesc pd = p.paths[ent.path_idx];
    const uint count = min(pd.accepted_count, 16u);
    if (count == 0u) {
        return;
    }
    device float* slab = (idx < 15u)
        ? ((idx < 8u)
            ? ((idx < 4u)
                ? ((idx < 2u) ? ((idx == 0u) ? s0 : s1) : ((idx == 2u) ? s2 : s3))
                : ((idx < 6u) ? ((idx == 4u) ? s4 : s5) : ((idx == 6u) ? s6 : s7)))
            : ((idx < 12u)
                ? ((idx < 10u) ? ((idx == 8u) ? s8 : s9) : ((idx == 10u) ? s10 : s11))
                : ((idx < 14u) ? ((idx == 12u) ? s12 : s13) : s14)))
        : ((idx < 23u)
            ? ((idx < 19u)
                ? ((idx < 17u) ? ((idx == 15u) ? s15 : s16) : ((idx == 17u) ? s17 : s18))
                : ((idx < 21u) ? ((idx == 19u) ? s19 : s20) : ((idx == 21u) ? s21 : s22)))
            : ((idx < 27u)
                ? ((idx < 25u) ? ((idx == 23u) ? s23 : s24) : ((idx == 25u) ? s25 : s26))
                : ((idx < 29u) ? ((idx == 27u) ? s27 : s28) : s29)));

    const ulong conv_elems = ulong(ent.cap_rows) * ulong(p.conv_dim);
    const ulong gate_elems = ulong(ent.cap_rows) * ulong(p.v_heads);
    const ulong slot_elems = 2ul * conv_elems + 2ul * gate_elems;
    device float* slot_base = slab + ulong(ent.cur_slot) * slot_elems;
    device float* qkv = slot_base;
    device float* conv = slot_base + conv_elems;
    device float* g_buf = slot_base + 2ul * conv_elems;
    device float* beta_buf = slot_base + 2ul * conv_elems + gate_elems;

    for (uint dst_row = 0u; dst_row < count; ++dst_row) {
        const uint src_row = pd.path[dst_row];
        if (src_row != dst_row) {
            gdn_compact_quad_in_place(qkv, src_row, dst_row, col, p.conv_dim);
            gdn_compact_quad_in_place(conv, src_row, dst_row, col, p.conv_dim);
            gdn_compact_quad_in_place(g_buf, src_row, dst_row, col, p.v_heads);
            gdn_compact_quad_in_place(beta_buf, src_row, dst_row, col, p.v_heads);
        }
    }
}

struct QsaCompactTreeKvEntry {
    uint old_len;
    uint kv_row_words;
    uint idx_row_words;
    uint path_idx;
};

struct QsaCompactTreeKvBatched10Params {
    uint num_entries;
    uint num_paths;
    uint _pad0;
    uint _pad1;
    QsaCompactTreeKvEntry entries[10];
    TreeCompactPathDesc paths[8];
};

// Batched in-place compaction of up to 10 QSA layers' `(k_cache, v_cache, idx_raw_keys)`
// in a single Phase-0 launch for strictly increasing `path[i] >= i`.
// Grid: `(ceil_div(max_row_words, 256), num_entries, 1)`, TG: `(256, 1, 1)`.
kernel void qsa_compact_tree_kv_batched10(
    device uint* k0 [[buffer(0)]],
    device uint* k1 [[buffer(1)]],
    device uint* k2 [[buffer(2)]],
    device uint* k3 [[buffer(3)]],
    device uint* k4 [[buffer(4)]],
    device uint* k5 [[buffer(5)]],
    device uint* k6 [[buffer(6)]],
    device uint* k7 [[buffer(7)]],
    device uint* k8 [[buffer(8)]],
    device uint* k9 [[buffer(9)]],
    device uint* v0 [[buffer(10)]],
    device uint* v1 [[buffer(11)]],
    device uint* v2 [[buffer(12)]],
    device uint* v3 [[buffer(13)]],
    device uint* v4 [[buffer(14)]],
    device uint* v5 [[buffer(15)]],
    device uint* v6 [[buffer(16)]],
    device uint* v7 [[buffer(17)]],
    device uint* v8 [[buffer(18)]],
    device uint* v9 [[buffer(19)]],
    device uint* idx0 [[buffer(20)]],
    device uint* idx1 [[buffer(21)]],
    device uint* idx2 [[buffer(22)]],
    device uint* idx3 [[buffer(23)]],
    device uint* idx4 [[buffer(24)]],
    device uint* idx5 [[buffer(25)]],
    device uint* idx6 [[buffer(26)]],
    device uint* idx7 [[buffer(27)]],
    device uint* idx8 [[buffer(28)]],
    device uint* idx9 [[buffer(29)]],
    constant QsaCompactTreeKvBatched10Params& p [[buffer(30)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint idx = tgpig.y;
    if (idx >= p.num_entries || idx >= 10u) {
        return;
    }
    const QsaCompactTreeKvEntry ent = p.entries[idx];
    if (ent.path_idx >= p.num_paths || ent.path_idx >= 8u) {
        return;
    }
    const TreeCompactPathDesc pd = p.paths[ent.path_idx];
    const uint count = min(pd.accepted_count, 16u);
    const uint gid = tgpig.x * 256u + tid;
    if (count == 0u || (gid >= ent.kv_row_words && gid >= ent.idx_row_words)) {
        return;
    }

    device uint* k_cache = (idx < 5u)
        ? ((idx < 2u) ? ((idx == 0u) ? k0 : k1) : ((idx < 4u) ? ((idx == 2u) ? k2 : k3) : k4))
        : ((idx < 7u) ? ((idx == 5u) ? k5 : k6) : ((idx < 9u) ? ((idx == 7u) ? k7 : k8) : k9));
    device uint* v_cache = (idx < 5u)
        ? ((idx < 2u) ? ((idx == 0u) ? v0 : v1) : ((idx < 4u) ? ((idx == 2u) ? v2 : v3) : v4))
        : ((idx < 7u) ? ((idx == 5u) ? v5 : v6) : ((idx < 9u) ? ((idx == 7u) ? v7 : v8) : v9));
    device uint* idx_raw_keys = (idx < 5u)
        ? ((idx < 2u) ? ((idx == 0u) ? idx0 : idx1) : ((idx < 4u) ? ((idx == 2u) ? idx2 : idx3) : idx4))
        : ((idx < 7u) ? ((idx == 5u) ? idx5 : idx6) : ((idx < 9u) ? ((idx == 7u) ? idx7 : idx8) : idx9));

    if (gid < ent.kv_row_words) {
        for (uint i = 0u; i < count; ++i) {
            const uint src_node = pd.path[i];
            if (src_node != i) {
                const ulong src = ulong(ent.old_len + src_node) * ulong(ent.kv_row_words) + ulong(gid);
                const ulong dst = ulong(ent.old_len + i) * ulong(ent.kv_row_words) + ulong(gid);
                k_cache[dst] = k_cache[src];
                v_cache[dst] = v_cache[src];
            }
        }
    }
    if (gid < ent.idx_row_words) {
        for (uint i = 0u; i < count; ++i) {
            const uint src_node = pd.path[i];
            if (src_node != i) {
                const ulong src = ulong(ent.old_len + src_node) * ulong(ent.idx_row_words) + ulong(gid);
                const ulong dst = ulong(ent.old_len + i) * ulong(ent.idx_row_words) + ulong(gid);
                idx_raw_keys[dst] = idx_raw_keys[src];
            }
        }
    }
}

// =============================================================================
// Single-dispatch TG-SRAM fused GDN speculative decode (`S7b`)
//
// Fuses `gdn_deferred_prep_{tree_,}f32_batched8` + `gdn_step_{tree_wy_,}deferred_batched8`
// + `gdn_norm_sigmoid_to_f16` into one threadgroup-per-(value_head, lane) launch
// (`grid = (value_heads, num_lanes, 1)`, `<= 15 KiB` TG SRAM -> 2 TGs/core):
// - `_sg16` (512 threads = 16 warps, 8 state rows/warp): `num_lanes == 1`
// - `_sg8`  (256 threads = 8 warps, 16 state rows/warp): `num_lanes >= 2`
//
// Double-buffered `conv_state` (`cur_conv_slot` -> `1 - cur_conv_slot`) guarantees
// zero cross-TG data races when `key_repeat = value_heads / key_heads > 1`.
// =============================================================================

struct GdnDecodeDeferredBatched8Params {
    uint num_lanes;
    uint conv_dim;
    uint value_heads;
    uint key_heads;
    uint cur_slot_mask;
    uint cur_conv_slot_mask;
    uint tree_lane_mask;
    float eps;
    // Packed per-lane `row_off | (tokens << 16) | (pending_tokens << 24)`.
    uint lane_pack[8];
    uint cap_rows[8];
    // 8-byte aligned Metal 3 direct device pointers (declared resident via `use_resource`).
    device float* conv_state[8];
    device float* state[8];
    device float* slab[8];
    device const int* conv_idx[8];
    device const int* parent[8];
};

static inline float4 gdn_decode_tree_tap_qkv4(
    int idx,
    float4 s0,
    float4 s1,
    float4 s2,
    device const float4* qkv4,
    uint row_off,
    uint qcol,
    uint c_quads) {
    if (idx < 0) {
        return float4(0.0f);
    }
    if (idx == 0) {
        return s0;
    }
    if (idx == 1) {
        return s1;
    }
    if (idx == 2) {
        return s2;
    }
    return qkv4[ulong(row_off + uint(idx - 3)) * ulong(c_quads) + ulong(qcol)];
}

template <uint NUM_SGS>
static inline __attribute__((always_inline)) void gdn_decode_deferred_f32_batched8_impl(
    device const float* qkv_f32,
    device const float* z_f32,
    device const float* a_f32,
    device const float* b_f32,
    device const ushort* conv_weight,
    device const float* a_log,
    device const float* dt_bias,
    device const float* norm_weight,
    device half* out_half,
    constant GdnDecodeDeferredBatched8Params& p,
    uint2 group,
    uint tid,
    threadgroup float* q_sh,
    threadgroup float* k_sh,
    threadgroup float* vy_sh,
    threadgroup float* g_sh,
    threadgroup float* beta_sh) {
    constexpr uint ROWS_PER_SG = 128u / NUM_SGS;
    constexpr uint MAX_CHUNK = 8u;

    const uint head = group.x;
    const uint lane = group.y;
    if (lane >= p.num_lanes || head >= p.value_heads) {
        return;
    }

    const uint conv_dim = p.conv_dim;
    const uint value_heads = p.value_heads;
    const uint raw_key_heads = p.key_heads;
    const bool tiled_kv = (raw_key_heads & GDN_TILED_KV_FLAG) != 0u;
    const uint key_heads = raw_key_heads & GDN_KEY_HEADS_MASK;
    if (key_heads == 0u || (value_heads % key_heads) != 0u || (conv_dim & 3u) != 0u) {
        return;
    }

    const uint pack = p.lane_pack[lane];
    const uint row_off = pack & 0xFFFFu;
    const uint tokens = (pack >> 16u) & 0xFFu;
    const uint pending_tokens = (pack >> 24u) & 0xFFu;
    const uint cap_rows = p.cap_rows[lane];
    if (tokens > 16u) {
        return;
    }

    device float* conv_state = p.conv_state[lane];
    device float* state = p.state[lane];
    device float* slab = p.slab[lane];

    const uint sg = tid >> 5u;
    const uint l = tid & 31u;
    const uint key_repeat = value_heads / key_heads;
    const uint key_head = tiled_kv ? (head % key_heads) : (head / key_repeat);
    const bool shared_writer = tiled_kv ? (head == key_head) : (head == key_head * key_repeat);
    const uint key_total = key_heads * 128u;
    const uint value_total = value_heads * 128u;
    const uint c_quads = conv_dim >> 2u;

    const uint cur_slot = (p.cur_slot_mask >> lane) & 1u;
    const uint nxt_slot = 1u - cur_slot;
    const uint cur_conv_slot = (p.cur_conv_slot_mask >> lane) & 1u;
    const uint nxt_conv_slot = 1u - cur_conv_slot;

    const ulong conv_slot_floats = 3ul * ulong(conv_dim);
    device const float4* st_cur4 =
        reinterpret_cast<device const float4*>(conv_state + ulong(cur_conv_slot) * conv_slot_floats);
    device float4* st_nxt4 =
        reinterpret_cast<device float4*>(conv_state + ulong(nxt_conv_slot) * conv_slot_floats);

    const ulong slot_floats = ulong(cap_rows) * ulong(2u * conv_dim + 2u * value_heads);
    device const float* cur_base = slab + ulong(cur_slot) * slot_floats;
    device float* nxt_base = slab + ulong(nxt_slot) * slot_floats;
    device const float* pending_qkv = cur_base;
    device const float* pending_conv = cur_base + ulong(cap_rows) * ulong(conv_dim);
    device const float* pending_g = cur_base + ulong(2u * cap_rows) * ulong(conv_dim);
    device const float* pending_beta = pending_g + ulong(cap_rows) * ulong(value_heads);
    device float* nxt_qkv = nxt_base;
    device float* nxt_conv = nxt_base + ulong(cap_rows) * ulong(conv_dim);
    device float* nxt_g = nxt_base + ulong(2u * cap_rows) * ulong(conv_dim);
    device float* nxt_beta = nxt_g + ulong(cap_rows) * ulong(value_heads);

    // Prologue: warps 0, 1, 2 handle q[key_head], k[key_head], v[head] conv1d+SiLU+norm;
    // warp 3 handles g & beta gates.
    float4 c_s0 = float4(0.0f), c_s1 = float4(0.0f), c_s2 = float4(0.0f);
    float4 c_w0 = float4(0.0f), c_w1 = float4(0.0f), c_w2 = float4(0.0f), c_w3 = float4(0.0f);
    uint my_qcol = 0u;
    bool my_write = false;
    bool my_norm = false;
    float my_norm_factor = 1.0f;
    constexpr float INV_SCALE = 0.08838834764831845f; // 1 / sqrt(128)
    constexpr float Q_FACTOR = 1.0f / 128.0f;
    constexpr float RMS_EPS = 1e-6f / 128.0f;

    const uint c0 = min(tokens, MAX_CHUNK);

    if (sg < 3u) {
        if (sg == 0u) {
            my_qcol = key_head * 32u + l;
            my_write = shared_writer;
            my_norm = true;
            my_norm_factor = Q_FACTOR;
        } else if (sg == 1u) {
            my_qcol = (key_total >> 2u) + key_head * 32u + l;
            my_write = shared_writer;
            my_norm = true;
            my_norm_factor = INV_SCALE;
        } else {
            my_qcol = ((2u * key_total) >> 2u) + head * 32u + l;
            my_write = true;
            my_norm = false;
            my_norm_factor = 1.0f;
        }

        // Load carry taps BEFORE any token pass loop.
        c_s0 = st_cur4[0ul * ulong(c_quads) + ulong(my_qcol)];
        c_s1 = st_cur4[1ul * ulong(c_quads) + ulong(my_qcol)];
        c_s2 = st_cur4[2ul * ulong(c_quads) + ulong(my_qcol)];
        if (pending_tokens > 0u) {
            device const float4* pq4 = reinterpret_cast<device const float4*>(pending_qkv);
            for (uint t = 0u; t < pending_tokens; ++t) {
                const float4 x3 = pq4[ulong(t) * ulong(c_quads) + ulong(my_qcol)];
                c_s0 = c_s1;
                c_s1 = c_s2;
                c_s2 = x3;
            }
        }
        if (my_write) {
            st_nxt4[0ul * ulong(c_quads) + ulong(my_qcol)] = c_s0;
            st_nxt4[1ul * ulong(c_quads) + ulong(my_qcol)] = c_s1;
            st_nxt4[2ul * ulong(c_quads) + ulong(my_qcol)] = c_s2;
        }

        if (tokens > 0u) {
            device const ushort4* w_ptr = reinterpret_cast<device const ushort4*>(conv_weight + my_qcol * 16u);
            const ushort4 wc0 = w_ptr[0];
            const ushort4 wc1 = w_ptr[1];
            const ushort4 wc2 = w_ptr[2];
            const ushort4 wc3 = w_ptr[3];
            c_w0 = as_type<float4>(uint4(wc0.x, wc1.x, wc2.x, wc3.x) << 16u);
            c_w1 = as_type<float4>(uint4(wc0.y, wc1.y, wc2.y, wc3.y) << 16u);
            c_w2 = as_type<float4>(uint4(wc0.z, wc1.z, wc2.z, wc3.z) << 16u);
            c_w3 = as_type<float4>(uint4(wc0.w, wc1.w, wc2.w, wc3.w) << 16u);

            device const float4* qkv4 = reinterpret_cast<device const float4*>(qkv_f32);
            device float4* cin4 = reinterpret_cast<device float4*>(nxt_qkv);
            device float4* cout4 = reinterpret_cast<device float4*>(nxt_conv);
            threadgroup float4* sh4 = (sg == 0u)
                ? reinterpret_cast<threadgroup float4*>(q_sh)
                : ((sg == 1u)
                    ? reinterpret_cast<threadgroup float4*>(k_sh)
                    : reinterpret_cast<threadgroup float4*>(vy_sh));

            for (uint r = 0u; r < c0; ++r) {
                const float4 x3 = qkv4[ulong(row_off + r) * ulong(c_quads) + ulong(my_qcol)];
                if (my_write) {
                    cin4[ulong(r) * ulong(c_quads) + ulong(my_qcol)] = x3;
                }
                const float4 acc = fma(c_w3, x3, fma(c_w2, c_s2, fma(c_w1, c_s1, c_w0 * c_s0)));
                c_s0 = c_s1;
                c_s1 = c_s2;
                c_s2 = x3;
                float4 val = acc / (1.0f + exp(-acc));
                if (my_norm) {
                    const float sq = fma(val.x, val.x, fma(val.y, val.y, fma(val.z, val.z, val.w * val.w)));
                    val *= my_norm_factor * rsqrt(simd_sum(sq) * (1.0f / 128.0f) + RMS_EPS);
                }
                if (my_write) {
                    cout4[ulong(r) * ulong(c_quads) + ulong(my_qcol)] = val;
                }
                sh4[r * 32u + l] = val;
            }
        }
    } else if (sg == 3u && l < tokens) {
        const float neg_exp_a = -exp(a_log[head]);
        const float dt_b = dt_bias[head];
        const ulong src_idx = ulong(row_off + l) * ulong(value_heads) + ulong(head);
        const float a_val = a_f32[src_idx];
        const float b_val = b_f32[src_idx];
        const float x = a_val + dt_b;
        const float sp = (x > 20.0f) ? x : log(1.0f + exp(x));
        const float gv = exp(neg_exp_a * sp);
        const float bv = 1.0f / (1.0f + exp(-b_val));
        const ulong dst_idx = ulong(l) * ulong(value_heads) + ulong(head);
        nxt_g[dst_idx] = gv;
        nxt_beta[dst_idx] = bv;
        g_sh[l] = gv;
        beta_sh[l] = bv;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Load owned state rows into registers (`ROWS_PER_SG` rows x 4 floats/lane).
    const uint dv_base = sg * ROWS_PER_SG;
    float s[ROWS_PER_SG][4];
    #pragma unroll
    for (uint ri = 0u; ri < ROWS_PER_SG; ++ri) {
        device const float* srow = state + ulong(head * 128u + dv_base + ri) * 128ul;
        s[ri][0] = srow[l + 0u];
        s[ri][1] = srow[l + 32u];
        s[ri][2] = srow[l + 64u];
        s[ri][3] = srow[l + 96u];
    }

    // Fold committed `pending_tokens` from `cur_slot` and persist updated state once.
    if (pending_tokens > 0u) {
        for (uint t = 0u; t < pending_tokens; ++t) {
            device const float* p_row = pending_conv + ulong(t) * ulong(conv_dim);
            device const float* pk = p_row + key_total + key_head * 128u;
            const float k0 = pk[l + 0u];
            const float k1 = pk[l + 32u];
            const float k2 = pk[l + 64u];
            const float k3 = pk[l + 96u];
            const float decay = pending_g[t * value_heads + head];
            const float write = pending_beta[t * value_heads + head];
            device const float* pv = p_row + 2u * key_total + head * 128u + dv_base;

            #pragma unroll
            for (uint ri = 0u; ri < ROWS_PER_SG; ++ri) {
                s[ri][0] *= decay;
                s[ri][1] *= decay;
                s[ri][2] *= decay;
                s[ri][3] *= decay;
                float proj = fma(k0, s[ri][0], fma(k1, s[ri][1], fma(k2, s[ri][2], k3 * s[ri][3])));
                const float mem = simd_sum(proj);
                const float corr = (pv[ri] - mem) * write;
                s[ri][0] = fma(k0, corr, s[ri][0]);
                s[ri][1] = fma(k1, corr, s[ri][1]);
                s[ri][2] = fma(k2, corr, s[ri][2]);
                s[ri][3] = fma(k3, corr, s[ri][3]);
            }
        }
        #pragma unroll
        for (uint ri = 0u; ri < ROWS_PER_SG; ++ri) {
            device float* srow = state + ulong(head * 128u + dv_base + ri) * 128ul;
            srow[l + 0u] = s[ri][0];
            srow[l + 32u] = s[ri][1];
            srow[l + 64u] = s[ri][2];
            srow[l + 96u] = s[ri][3];
        }
    }

    if (tokens == 0u) {
        return;
    }

    // Recurrence Chunk 0 (`0..c0`): reads `q_sh`, `k_sh`, `vy_sh` from TG SRAM,
    // overwrites `vy_sh[r][dv_base + ri]` with `y` for each owned row.
    for (uint r = 0u; r < c0; ++r) {
        threadgroup const float* qrow = q_sh + r * 128u;
        threadgroup const float* krow = k_sh + r * 128u;
        threadgroup float* vyrow = vy_sh + r * 128u;
        const float q0 = qrow[l + 0u], q1 = qrow[l + 32u], q2 = qrow[l + 64u], q3 = qrow[l + 96u];
        const float k0 = krow[l + 0u], k1 = krow[l + 32u], k2 = krow[l + 64u], k3 = krow[l + 96u];
        const float decay = g_sh[r];
        const float write = beta_sh[r];

        #pragma unroll
        for (uint ri = 0u; ri < ROWS_PER_SG; ++ri) {
            s[ri][0] *= decay;
            s[ri][1] *= decay;
            s[ri][2] *= decay;
            s[ri][3] *= decay;
            const float proj = fma(k0, s[ri][0], fma(k1, s[ri][1], fma(k2, s[ri][2], k3 * s[ri][3])));
            const float mem = simd_sum(proj);
            const float v_val = vyrow[dv_base + ri];
            const float corr = (v_val - mem) * write;
            s[ri][0] = fma(k0, corr, s[ri][0]);
            s[ri][1] = fma(k1, corr, s[ri][1]);
            s[ri][2] = fma(k2, corr, s[ri][2]);
            s[ri][3] = fma(k3, corr, s[ri][3]);
            const float acc = fma(q0, s[ri][0], fma(q1, s[ri][1], fma(q2, s[ri][2], q3 * s[ri][3])));
            const float y_val = simd_sum(acc);
            if (l == 0u) {
                vyrow[dv_base + ri] = y_val;
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Epilogue Chunk 0: 1 warp per row `r < c0` computes `RMSNorm * weight * sigmoid(z)` -> `half4`.
    const uint off = l * 4u;
    const float4 nw4 = *reinterpret_cast<device const float4*>(norm_weight + off);
    if (sg < c0) {
        const float4 d4 = *reinterpret_cast<threadgroup const float4*>(vy_sh + sg * 128u + off);
        const ulong base = ulong(row_off + sg) * ulong(value_total) + ulong(head * 128u);
        const float4 z4 = *reinterpret_cast<device const float4*>(z_f32 + base + off);
        const float sq = fma(d4.x, d4.x, fma(d4.y, d4.y, fma(d4.z, d4.z, d4.w * d4.w)));
        const float inv_rms = rsqrt(simd_sum(sq) * (1.0f / 128.0f) + p.eps);
        const float4 sig_z = 1.0f / (1.0f + exp(-z4));
        *reinterpret_cast<device half4*>(out_half + base + off) = half4((d4 * inv_rms) * nw4 * sig_z);
    }

    if (tokens <= MAX_CHUNK) {
        return;
    }

    // Chunk 1 (`8..tokens`): continue conv1d from in-register `(c_s0, c_s1, c_s2)`.
    const uint c1 = tokens - MAX_CHUNK;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < 3u) {
        device const float4* qkv4 = reinterpret_cast<device const float4*>(qkv_f32);
        device float4* cin4 = reinterpret_cast<device float4*>(nxt_qkv);
        device float4* cout4 = reinterpret_cast<device float4*>(nxt_conv);
        threadgroup float4* sh4 = (sg == 0u)
            ? reinterpret_cast<threadgroup float4*>(q_sh)
            : ((sg == 1u)
                ? reinterpret_cast<threadgroup float4*>(k_sh)
                : reinterpret_cast<threadgroup float4*>(vy_sh));
        for (uint r = 0u; r < c1; ++r) {
            const uint gr = MAX_CHUNK + r;
            const float4 x3 = qkv4[ulong(row_off + gr) * ulong(c_quads) + ulong(my_qcol)];
            if (my_write) {
                cin4[ulong(gr) * ulong(c_quads) + ulong(my_qcol)] = x3;
            }
            const float4 acc = fma(c_w3, x3, fma(c_w2, c_s2, fma(c_w1, c_s1, c_w0 * c_s0)));
            c_s0 = c_s1;
            c_s1 = c_s2;
            c_s2 = x3;
            float4 val = acc / (1.0f + exp(-acc));
            if (my_norm) {
                const float sq = fma(val.x, val.x, fma(val.y, val.y, fma(val.z, val.z, val.w * val.w)));
                val *= my_norm_factor * rsqrt(simd_sum(sq) * (1.0f / 128.0f) + RMS_EPS);
            }
            if (my_write) {
                cout4[ulong(gr) * ulong(c_quads) + ulong(my_qcol)] = val;
            }
            sh4[r * 32u + l] = val;
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint r = 0u; r < c1; ++r) {
        const uint gr = MAX_CHUNK + r;
        threadgroup const float* qrow = q_sh + r * 128u;
        threadgroup const float* krow = k_sh + r * 128u;
        threadgroup float* vyrow = vy_sh + r * 128u;
        const float q0 = qrow[l + 0u], q1 = qrow[l + 32u], q2 = qrow[l + 64u], q3 = qrow[l + 96u];
        const float k0 = krow[l + 0u], k1 = krow[l + 32u], k2 = krow[l + 64u], k3 = krow[l + 96u];
        const float decay = g_sh[gr];
        const float write = beta_sh[gr];

        #pragma unroll
        for (uint ri = 0u; ri < ROWS_PER_SG; ++ri) {
            s[ri][0] *= decay;
            s[ri][1] *= decay;
            s[ri][2] *= decay;
            s[ri][3] *= decay;
            const float proj = fma(k0, s[ri][0], fma(k1, s[ri][1], fma(k2, s[ri][2], k3 * s[ri][3])));
            const float mem = simd_sum(proj);
            const float v_val = vyrow[dv_base + ri];
            const float corr = (v_val - mem) * write;
            s[ri][0] = fma(k0, corr, s[ri][0]);
            s[ri][1] = fma(k1, corr, s[ri][1]);
            s[ri][2] = fma(k2, corr, s[ri][2]);
            s[ri][3] = fma(k3, corr, s[ri][3]);
            const float acc = fma(q0, s[ri][0], fma(q1, s[ri][1], fma(q2, s[ri][2], q3 * s[ri][3])));
            const float y_val = simd_sum(acc);
            if (l == 0u) {
                vyrow[dv_base + ri] = y_val;
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < c1) {
        const uint gr = MAX_CHUNK + sg;
        const float4 d4 = *reinterpret_cast<threadgroup const float4*>(vy_sh + sg * 128u + off);
        const ulong base = ulong(row_off + gr) * ulong(value_total) + ulong(head * 128u);
        const float4 z4 = *reinterpret_cast<device const float4*>(z_f32 + base + off);
        const float sq = fma(d4.x, d4.x, fma(d4.y, d4.y, fma(d4.z, d4.z, d4.w * d4.w)));
        const float inv_rms = rsqrt(simd_sum(sq) * (1.0f / 128.0f) + p.eps);
        const float4 sig_z = 1.0f / (1.0f + exp(-z4));
        *reinterpret_cast<device half4*>(out_half + base + off) = half4((d4 * inv_rms) * nw4 * sig_z);
    }
}

kernel void gdn_decode_deferred_f32_batched8_sg8(
    device const float* qkv_f32 [[buffer(0)]],
    device const float* z_f32 [[buffer(1)]],
    device const float* a_f32 [[buffer(2)]],
    device const float* b_f32 [[buffer(3)]],
    device const ushort* conv_weight [[buffer(4)]],
    device const float* a_log [[buffer(5)]],
    device const float* dt_bias [[buffer(6)]],
    device const float* norm_weight [[buffer(7)]],
    device half* out_half [[buffer(8)]],
    constant GdnDecodeDeferredBatched8Params& p [[buffer(9)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    // 12,416 B (`12.1 KiB <= 16 KiB` -> 2 TGs/core on Apple Silicon).
    alignas(16) threadgroup float q_sh[8u * 128u];
    alignas(16) threadgroup float k_sh[8u * 128u];
    alignas(16) threadgroup float vy_sh[8u * 128u];
    threadgroup float g_sh[16];
    threadgroup float beta_sh[16];
    gdn_decode_deferred_f32_batched8_impl<8u>(
        qkv_f32, z_f32, a_f32, b_f32, conv_weight, a_log, dt_bias, norm_weight, out_half, p, group, tid,
        q_sh, k_sh, vy_sh, g_sh, beta_sh);
}

kernel void gdn_decode_deferred_f32_batched8_sg16(
    device const float* qkv_f32 [[buffer(0)]],
    device const float* z_f32 [[buffer(1)]],
    device const float* a_f32 [[buffer(2)]],
    device const float* b_f32 [[buffer(3)]],
    device const ushort* conv_weight [[buffer(4)]],
    device const float* a_log [[buffer(5)]],
    device const float* dt_bias [[buffer(6)]],
    device const float* norm_weight [[buffer(7)]],
    device half* out_half [[buffer(8)]],
    constant GdnDecodeDeferredBatched8Params& p [[buffer(9)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    // 12,416 B (`12.1 KiB <= 16 KiB` -> 2 TGs/core on Apple Silicon).
    alignas(16) threadgroup float q_sh[8u * 128u];
    alignas(16) threadgroup float k_sh[8u * 128u];
    alignas(16) threadgroup float vy_sh[8u * 128u];
    threadgroup float g_sh[16];
    threadgroup float beta_sh[16];
    gdn_decode_deferred_f32_batched8_impl<16u>(
        qkv_f32, z_f32, a_f32, b_f32, conv_weight, a_log, dt_bias, norm_weight, out_half, p, group, tid,
        q_sh, k_sh, vy_sh, g_sh, beta_sh);
}

template <uint NUM_SGS>
static inline __attribute__((always_inline)) void gdn_decode_tree_wy_deferred_f32_batched8_impl(
    device const float* qkv_f32,
    device const float* z_f32,
    device const float* a_f32,
    device const float* b_f32,
    device const ushort* conv_weight,
    device const float* a_log,
    device const float* dt_bias,
    device const float* norm_weight,
    device half* out_half,
    constant GdnDecodeDeferredBatched8Params& p,
    uint2 group,
    uint tid,
    threadgroup float* smem_main,
    threadgroup float* smem_aux,
    threadgroup float* t_mat,
    threadgroup float* m_mat,
    threadgroup int* par_sh,
    threadgroup float* g_sh,
    threadgroup float* d_root_sh,
    threadgroup float* beta_sh) {
    constexpr uint THREADS = NUM_SGS * 32u;
    constexpr uint ROWS_PER_SG = 128u / NUM_SGS;
    constexpr uint STRIPS_PER_SG = ROWS_PER_SG / 8u; // 2 for sg8, 1 for sg16
    constexpr uint MAX_W = 16u;

    const uint head = group.x;
    const uint lane = group.y;
    if (lane >= p.num_lanes || head >= p.value_heads) {
        return;
    }

    const uint conv_dim = p.conv_dim;
    const uint value_heads = p.value_heads;
    const uint raw_key_heads = p.key_heads;
    const bool tiled_kv = (raw_key_heads & GDN_TILED_KV_FLAG) != 0u;
    const uint key_heads = raw_key_heads & GDN_KEY_HEADS_MASK;
    if (key_heads == 0u || (value_heads % key_heads) != 0u || (conv_dim & 3u) != 0u) {
        return;
    }

    const uint pack = p.lane_pack[lane];
    const uint row_off = pack & 0xFFFFu;
    const uint tokens = (pack >> 16u) & 0xFFu;
    const uint pending_tokens = (pack >> 24u) & 0xFFu;
    const uint cap_rows = p.cap_rows[lane];
    if (tokens > MAX_W) {
        return;
    }

    device float* conv_state = p.conv_state[lane];
    device float* state = p.state[lane];
    device float* slab = p.slab[lane];
    device const int* conv_idx = p.conv_idx[lane];
    device const int* parent = p.parent[lane];

    const uint sg = tid >> 5u;
    const uint l = tid & 31u;
    const uint key_repeat = value_heads / key_heads;
    const uint key_head = tiled_kv ? (head % key_heads) : (head / key_repeat);
    const bool shared_writer = tiled_kv ? (head == key_head) : (head == key_head * key_repeat);
    const uint key_total = key_heads * 128u;
    const uint value_total = value_heads * 128u;
    const uint c_quads = conv_dim >> 2u;

    const uint cur_slot = (p.cur_slot_mask >> lane) & 1u;
    const uint nxt_slot = 1u - cur_slot;
    const uint cur_conv_slot = (p.cur_conv_slot_mask >> lane) & 1u;
    const uint nxt_conv_slot = 1u - cur_conv_slot;
    const bool is_tree = ((p.tree_lane_mask >> lane) & 1u) != 0u;

    const ulong conv_slot_floats = 3ul * ulong(conv_dim);
    device const float4* st_cur4 =
        reinterpret_cast<device const float4*>(conv_state + ulong(cur_conv_slot) * conv_slot_floats);
    device float4* st_nxt4 =
        reinterpret_cast<device float4*>(conv_state + ulong(nxt_conv_slot) * conv_slot_floats);

    const ulong slot_floats = ulong(cap_rows) * ulong(2u * conv_dim + 2u * value_heads);
    device const float* cur_base = slab + ulong(cur_slot) * slot_floats;
    device float* nxt_base = slab + ulong(nxt_slot) * slot_floats;
    device const float* pending_qkv = cur_base;
    device const float* pending_conv = cur_base + ulong(cap_rows) * ulong(conv_dim);
    device const float* pending_g = cur_base + ulong(2u * cap_rows) * ulong(conv_dim);
    device const float* pending_beta = pending_g + ulong(cap_rows) * ulong(value_heads);
    device float* nxt_qkv = nxt_base;
    device float* nxt_conv = nxt_base + ulong(cap_rows) * ulong(conv_dim);
    device float* nxt_g = nxt_base + ulong(2u * cap_rows) * ulong(conv_dim);
    device float* nxt_beta = nxt_g + ulong(cap_rows) * ulong(value_heads);

    // Prologue: warps 0, 1, 2 run conv1d+SiLU+norm for q, k, v; warp 3 computes gates & tree metadata.
    // Keep warp 0's carry taps & weights in registers for `tokens > 8` upper-half q recompute.
    float4 q_c0 = float4(0.0f), q_c1 = float4(0.0f), q_c2 = float4(0.0f);
    float4 q_s0 = float4(0.0f), q_s1 = float4(0.0f), q_s2 = float4(0.0f);
    float4 q_w0 = float4(0.0f), q_w1 = float4(0.0f), q_w2 = float4(0.0f), q_w3 = float4(0.0f);
    const uint q_qcol = key_head * 32u + l;
    constexpr float INV_SCALE = 0.08838834764831845f; // 1 / sqrt(128)
    constexpr float Q_FACTOR = 1.0f / 128.0f;
    constexpr float RMS_EPS = 1e-6f / 128.0f;

    if (sg < 3u) {
        const uint my_qcol = (sg == 0u)
            ? q_qcol
            : ((sg == 1u)
                ? ((key_total >> 2u) + key_head * 32u + l)
                : (((2u * key_total) >> 2u) + head * 32u + l));
        const bool my_write = (sg == 2u) ? true : shared_writer;
        const bool my_norm = (sg < 2u);
        const float my_norm_factor = (sg == 0u) ? Q_FACTOR : INV_SCALE;

        // Load carry taps BEFORE token loop.
        float4 s0 = st_cur4[0ul * ulong(c_quads) + ulong(my_qcol)];
        float4 s1 = st_cur4[1ul * ulong(c_quads) + ulong(my_qcol)];
        float4 s2 = st_cur4[2ul * ulong(c_quads) + ulong(my_qcol)];
        if (pending_tokens > 0u) {
            device const float4* pq4 = reinterpret_cast<device const float4*>(pending_qkv);
            for (uint t = 0u; t < pending_tokens; ++t) {
                const float4 x3 = pq4[ulong(t) * ulong(c_quads) + ulong(my_qcol)];
                s0 = s1;
                s1 = s2;
                s2 = x3;
            }
        }
        if (my_write) {
            st_nxt4[0ul * ulong(c_quads) + ulong(my_qcol)] = s0;
            st_nxt4[1ul * ulong(c_quads) + ulong(my_qcol)] = s1;
            st_nxt4[2ul * ulong(c_quads) + ulong(my_qcol)] = s2;
        }
        const float4 c0_tap = s0;
        const float4 c1_tap = s1;
        const float4 c2_tap = s2;
        if (sg == 0u) {
            q_c0 = c0_tap;
            q_c1 = c1_tap;
            q_c2 = c2_tap;
        }

        if (tokens > 0u) {
            device const ushort4* w_ptr = reinterpret_cast<device const ushort4*>(conv_weight + my_qcol * 16u);
            const ushort4 wc0 = w_ptr[0];
            const ushort4 wc1 = w_ptr[1];
            const ushort4 wc2 = w_ptr[2];
            const ushort4 wc3 = w_ptr[3];
            const float4 w0 = as_type<float4>(uint4(wc0.x, wc1.x, wc2.x, wc3.x) << 16u);
            const float4 w1 = as_type<float4>(uint4(wc0.y, wc1.y, wc2.y, wc3.y) << 16u);
            const float4 w2 = as_type<float4>(uint4(wc0.z, wc1.z, wc2.z, wc3.z) << 16u);
            const float4 w3 = as_type<float4>(uint4(wc0.w, wc1.w, wc2.w, wc3.w) << 16u);
            if (sg == 0u) {
                q_w0 = w0;
                q_w1 = w1;
                q_w2 = w2;
                q_w3 = w3;
            }

            device const float4* qkv4 = reinterpret_cast<device const float4*>(qkv_f32);
            device float4* cin4 = reinterpret_cast<device float4*>(nxt_qkv);
            device float4* cout4 = reinterpret_cast<device float4*>(nxt_conv);
            threadgroup float4* q_aux4 = reinterpret_cast<threadgroup float4*>(smem_aux);
            threadgroup float4* k_main4 = reinterpret_cast<threadgroup float4*>(smem_main);

            for (uint r = 0u; r < tokens; ++r) {
                if (sg == 0u && r == 8u) {
                    q_s0 = s0;
                    q_s1 = s1;
                    q_s2 = s2;
                }
                const float4 x3 = qkv4[ulong(row_off + r) * ulong(c_quads) + ulong(my_qcol)];
                if (my_write) {
                    cin4[ulong(r) * ulong(c_quads) + ulong(my_qcol)] = x3;
                }
                float4 acc;
                if (is_tree) {
                    device const int* taps = conv_idx + ulong(r) * 4ul;
                    const float4 t0 = gdn_decode_tree_tap_qkv4(taps[0], c0_tap, c1_tap, c2_tap, qkv4, row_off, my_qcol, c_quads);
                    const float4 t1 = gdn_decode_tree_tap_qkv4(taps[1], c0_tap, c1_tap, c2_tap, qkv4, row_off, my_qcol, c_quads);
                    const float4 t2 = gdn_decode_tree_tap_qkv4(taps[2], c0_tap, c1_tap, c2_tap, qkv4, row_off, my_qcol, c_quads);
                    const float4 t3 = gdn_decode_tree_tap_qkv4(taps[3], c0_tap, c1_tap, c2_tap, qkv4, row_off, my_qcol, c_quads);
                    acc = fma(w3, t3, fma(w2, t2, fma(w1, t1, w0 * t0)));
                } else {
                    acc = fma(w3, x3, fma(w2, s2, fma(w1, s1, w0 * s0)));
                    s0 = s1;
                    s1 = s2;
                    s2 = x3;
                }
                float4 val = acc / (1.0f + exp(-acc));
                if (my_norm) {
                    const float sq = fma(val.x, val.x, fma(val.y, val.y, fma(val.z, val.z, val.w * val.w)));
                    val *= my_norm_factor * rsqrt(simd_sum(sq) * (1.0f / 128.0f) + RMS_EPS);
                }
                if (my_write) {
                    cout4[ulong(r) * ulong(c_quads) + ulong(my_qcol)] = val;
                }
                if (sg == 0u && r < 8u) {
                    q_aux4[r * 32u + l] = val;
                } else if (sg == 1u) {
                    k_main4[r * 32u + l] = val;
                }
            }
            // Zero unused tail rows in `smem_aux` and `smem_main` so `simdgroup_load` never sees stale data.
            if (sg == 0u) {
                for (uint r = min(tokens, 8u); r < 8u; ++r) {
                    q_aux4[r * 32u + l] = float4(0.0f);
                }
            } else if (sg == 1u) {
                for (uint r = tokens; r < MAX_W; ++r) {
                    k_main4[r * 32u + l] = float4(0.0f);
                }
            }
        }
    } else if (sg == 3u && l < MAX_W) {
        if (l < tokens) {
            const float neg_exp_a = -exp(a_log[head]);
            const float dt_b = dt_bias[head];
            const ulong src_idx = ulong(row_off + l) * ulong(value_heads) + ulong(head);
            const float a_val = a_f32[src_idx];
            const float b_val = b_f32[src_idx];
            const float x = a_val + dt_b;
            const float sp = (x > 20.0f) ? x : log(1.0f + exp(x));
            const float gv = exp(neg_exp_a * sp);
            const float bv = 1.0f / (1.0f + exp(-b_val));
            const ulong dst_idx = ulong(l) * ulong(value_heads) + ulong(head);
            nxt_g[dst_idx] = gv;
            nxt_beta[dst_idx] = bv;
            par_sh[l] = is_tree ? parent[l] : (int(l) - 1);
            g_sh[l] = gv;
            beta_sh[l] = bv;
        } else {
            par_sh[l] = -1;
            g_sh[l] = 1.0f;
            beta_sh[l] = 0.0f;
        }
    }

    // Phase 2: fold committed `pending_tokens` from `cur_slot` into `state` across all `NUM_SGS` warps.
    if (pending_tokens > 0u) {
        const uint dv_base = sg * ROWS_PER_SG;
        for (uint b = 0u; b < ROWS_PER_SG; b += 4u) {
            const uint v0 = dv_base + b;
            device float* srow0 = state + ulong(head * 128u + v0 + 0u) * 128ul;
            device float* srow1 = state + ulong(head * 128u + v0 + 1u) * 128ul;
            device float* srow2 = state + ulong(head * 128u + v0 + 2u) * 128ul;
            device float* srow3 = state + ulong(head * 128u + v0 + 3u) * 128ul;

            float s0_0 = srow0[l + 0u], s0_1 = srow0[l + 32u], s0_2 = srow0[l + 64u], s0_3 = srow0[l + 96u];
            float s1_0 = srow1[l + 0u], s1_1 = srow1[l + 32u], s1_2 = srow1[l + 64u], s1_3 = srow1[l + 96u];
            float s2_0 = srow2[l + 0u], s2_1 = srow2[l + 32u], s2_2 = srow2[l + 64u], s2_3 = srow2[l + 96u];
            float s3_0 = srow3[l + 0u], s3_1 = srow3[l + 32u], s3_2 = srow3[l + 64u], s3_3 = srow3[l + 96u];

            for (uint t = 0u; t < pending_tokens; ++t) {
                device const float* p_row = pending_conv + ulong(t) * ulong(conv_dim);
                device const float* pk = p_row + key_total + key_head * 128u;
                const float k0 = pk[l + 0u], k1 = pk[l + 32u], k2 = pk[l + 64u], k3 = pk[l + 96u];
                const float dec = pending_g[t * value_heads + head];
                const float wrt = pending_beta[t * value_heads + head];
                device const float* pv = p_row + 2u * key_total + head * 128u + v0;

                float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
                s0_0 *= dec; p0 = fma(k0, s0_0, p0);
                s0_1 *= dec; p0 = fma(k1, s0_1, p0);
                s0_2 *= dec; p0 = fma(k2, s0_2, p0);
                s0_3 *= dec; p0 = fma(k3, s0_3, p0);

                s1_0 *= dec; p1 = fma(k0, s1_0, p1);
                s1_1 *= dec; p1 = fma(k1, s1_1, p1);
                s1_2 *= dec; p1 = fma(k2, s1_2, p1);
                s1_3 *= dec; p1 = fma(k3, s1_3, p1);

                s2_0 *= dec; p2 = fma(k0, s2_0, p2);
                s2_1 *= dec; p2 = fma(k1, s2_1, p2);
                s2_2 *= dec; p2 = fma(k2, s2_2, p2);
                s2_3 *= dec; p2 = fma(k3, s2_3, p2);

                s3_0 *= dec; p3 = fma(k0, s3_0, p3);
                s3_1 *= dec; p3 = fma(k1, s3_1, p3);
                s3_2 *= dec; p3 = fma(k2, s3_2, p3);
                s3_3 *= dec; p3 = fma(k3, s3_3, p3);

                const float4 mem4 = simd_sum(float4(p0, p1, p2, p3));
                const float4 vin4 = *reinterpret_cast<device const float4*>(pv);
                const float4 corr4 = (vin4 - mem4) * wrt;

                s0_0 = fma(k0, corr4.x, s0_0); s0_1 = fma(k1, corr4.x, s0_1);
                s0_2 = fma(k2, corr4.x, s0_2); s0_3 = fma(k3, corr4.x, s0_3);
                s1_0 = fma(k0, corr4.y, s1_0); s1_1 = fma(k1, corr4.y, s1_1);
                s1_2 = fma(k2, corr4.y, s1_2); s1_3 = fma(k3, corr4.y, s1_3);
                s2_0 = fma(k0, corr4.z, s2_0); s2_1 = fma(k1, corr4.z, s2_1);
                s2_2 = fma(k2, corr4.z, s2_2); s2_3 = fma(k3, corr4.z, s2_3);
                s3_0 = fma(k0, corr4.w, s3_0); s3_1 = fma(k1, corr4.w, s3_1);
                s3_2 = fma(k2, corr4.w, s3_2); s3_3 = fma(k3, corr4.w, s3_3);
            }

            srow0[l + 0u] = s0_0; srow0[l + 32u] = s0_1; srow0[l + 64u] = s0_2; srow0[l + 96u] = s0_3;
            srow1[l + 0u] = s1_0; srow1[l + 32u] = s1_1; srow1[l + 64u] = s1_2; srow1[l + 96u] = s1_3;
            srow2[l + 0u] = s2_0; srow2[l + 32u] = s2_1; srow2[l + 64u] = s2_2; srow2[l + 96u] = s2_3;
            srow3[l + 0u] = s3_0; srow3[l + 32u] = s3_1; srow3[l + 64u] = s3_2; srow3[l + 96u] = s3_3;
        }
    }

    // Ensure both TG SRAM (`smem_main`, `smem_aux`, `par_sh`, `g_sh`, `beta_sh`) and
    // device writes (`state`, own `nxt_conv` v-slice) are visible across all warps in this TG.
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    if (tokens == 0u) {
        return;
    }

    if (tid < MAX_W) {
        float prod = (tid < tokens) ? 1.0f : 0.0f;
        int cur = (tid < tokens) ? int(tid) : -1;
        for (uint step = 0u; step < MAX_W && cur >= 0; ++step) {
            const uint u = uint(cur);
            prod *= g_sh[u];
            cur = (u == 0u) ? -1 : par_sh[u];
        }
        d_root_sh[tid] = prod;
    }

    const bool full_tree = (tokens > 8u);

    // Phase 3: Single-solve WY Gram matrices (`KK^T`, `QK^T` on warp 0) and
    // full `128`-col `KH = K S^T`, `QH = Q S^T` across all `NUM_SGS` warps!
    simdgroup_matrix<float, 8, 8> kk00(0.0f), kk01(0.0f), kk10(0.0f), kk11(0.0f);
    simdgroup_matrix<float, 8, 8> qk00(0.0f), qk01(0.0f), qk10(0.0f), qk11(0.0f);
    simdgroup_matrix<float, 8, 8> kh0[STRIPS_PER_SG];
    simdgroup_matrix<float, 8, 8> kh1[STRIPS_PER_SG];
    simdgroup_matrix<float, 8, 8> qh0[STRIPS_PER_SG];
    simdgroup_matrix<float, 8, 8> qh1[STRIPS_PER_SG];
    #pragma unroll
    for (uint s_idx = 0u; s_idx < STRIPS_PER_SG; ++s_idx) {
        kh0[s_idx] = simdgroup_matrix<float, 8, 8>(0.0f);
        kh1[s_idx] = simdgroup_matrix<float, 8, 8>(0.0f);
        qh0[s_idx] = simdgroup_matrix<float, 8, 8>(0.0f);
        qh1[s_idx] = simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const uint owner_dv_base = sg * ROWS_PER_SG;
    for (uint ko = 0u; ko < 128u; ko += 8u) {
        simdgroup_matrix<float, 8, 8> kl0, ql0;
        simdgroup_load(kl0, smem_main + 0u * 128u + ko, 128u, ulong2(0, 0), false);
        simdgroup_load(ql0, smem_aux + 0u * 128u + ko, 128u, ulong2(0, 0), false);
        if (sg == 0u) {
            simdgroup_matrix<float, 8, 8> kr0;
            simdgroup_load(kr0, smem_main + 0u * 128u + ko, 128u, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(kk00, kl0, kr0, kk00);
            simdgroup_multiply_accumulate(qk00, ql0, kr0, qk00);
            if (full_tree) {
                simdgroup_matrix<float, 8, 8> kl1, kr1;
                simdgroup_load(kl1, smem_main + 8u * 128u + ko, 128u, ulong2(0, 0), false);
                simdgroup_load(kr1, smem_main + 8u * 128u + ko, 128u, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(kk01, kl0, kr1, kk01);
                simdgroup_multiply_accumulate(kk10, kl1, kr0, kk10);
                simdgroup_multiply_accumulate(kk11, kl1, kr1, kk11);
                simdgroup_multiply_accumulate(qk01, ql0, kr1, qk01);
            }
        }
        simdgroup_matrix<float, 8, 8> kl1;
        if (full_tree) {
            simdgroup_load(kl1, smem_main + 8u * 128u + ko, 128u, ulong2(0, 0), false);
        }
        #pragma unroll
        for (uint s_idx = 0u; s_idx < STRIPS_PER_SG; ++s_idx) {
            device const float* st_ptr =
                state + ulong(head * 128u + owner_dv_base + s_idx * 8u) * 128ul + ulong(ko);
            simdgroup_matrix<float, 8, 8> s_t;
            simdgroup_load(s_t, st_ptr, 128u, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(kh0[s_idx], kl0, s_t, kh0[s_idx]);
            simdgroup_multiply_accumulate(qh0[s_idx], ql0, s_t, qh0[s_idx]);
            if (full_tree) {
                simdgroup_multiply_accumulate(kh1[s_idx], kl1, s_t, kh1[s_idx]);
            }
        }
    }

    // When `tokens > 8`, stage `q[8..tokens][0..128]` into `smem_aux` and compute `qk10, qk11, qh1`.
    if (full_tree) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            device const float4* qkv4 = reinterpret_cast<device const float4*>(qkv_f32);
            threadgroup float4* q_aux4 = reinterpret_cast<threadgroup float4*>(smem_aux);
            float4 s0 = q_s0, s1 = q_s1, s2 = q_s2;
            for (uint r = 8u; r < tokens; ++r) {
                const float4 x3 = qkv4[ulong(row_off + r) * ulong(c_quads) + ulong(q_qcol)];
                float4 acc;
                if (is_tree) {
                    device const int* taps = conv_idx + ulong(r) * 4ul;
                    const float4 t0 = gdn_decode_tree_tap_qkv4(taps[0], q_c0, q_c1, q_c2, qkv4, row_off, q_qcol, c_quads);
                    const float4 t1 = gdn_decode_tree_tap_qkv4(taps[1], q_c0, q_c1, q_c2, qkv4, row_off, q_qcol, c_quads);
                    const float4 t2 = gdn_decode_tree_tap_qkv4(taps[2], q_c0, q_c1, q_c2, qkv4, row_off, q_qcol, c_quads);
                    const float4 t3 = gdn_decode_tree_tap_qkv4(taps[3], q_c0, q_c1, q_c2, qkv4, row_off, q_qcol, c_quads);
                    acc = fma(q_w3, t3, fma(q_w2, t2, fma(q_w1, t1, q_w0 * t0)));
                } else {
                    acc = fma(q_w3, x3, fma(q_w2, s2, fma(q_w1, s1, q_w0 * s0)));
                    s0 = s1;
                    s1 = s2;
                    s2 = x3;
                }
                float4 val = acc / (1.0f + exp(-acc));
                const float sq = fma(val.x, val.x, fma(val.y, val.y, fma(val.z, val.z, val.w * val.w)));
                val *= Q_FACTOR * rsqrt(simd_sum(sq) * (1.0f / 128.0f) + RMS_EPS);
                q_aux4[(r - 8u) * 32u + l] = val;
            }
            for (uint r = tokens - 8u; r < 8u; ++r) {
                q_aux4[r * 32u + l] = float4(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ko = 0u; ko < 128u; ko += 8u) {
            simdgroup_matrix<float, 8, 8> ql1;
            simdgroup_load(ql1, smem_aux + 0u * 128u + ko, 128u, ulong2(0, 0), false);
            if (sg == 0u) {
                simdgroup_matrix<float, 8, 8> kr0, kr1;
                simdgroup_load(kr0, smem_main + 0u * 128u + ko, 128u, ulong2(0, 0), true);
                simdgroup_load(kr1, smem_main + 8u * 128u + ko, 128u, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(qk10, ql1, kr0, qk10);
                simdgroup_multiply_accumulate(qk11, ql1, kr1, qk11);
            }
            #pragma unroll
            for (uint s_idx = 0u; s_idx < STRIPS_PER_SG; ++s_idx) {
                device const float* st_ptr =
                    state + ulong(head * 128u + owner_dv_base + s_idx * 8u) * 128ul + ulong(ko);
                simdgroup_matrix<float, 8, 8> s_t;
                simdgroup_load(s_t, st_ptr, 128u, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(qh1[s_idx], ql1, s_t, qh1[s_idx]);
            }
        }
    }

    // Store Gram matrices (`t_mat`, `m_mat`) and `KH` into `smem_main`.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        simdgroup_store(kk00, t_mat + 0u * MAX_W + 0u, MAX_W, ulong2(0, 0), false);
        simdgroup_store(qk00, m_mat + 0u * MAX_W + 0u, MAX_W, ulong2(0, 0), false);
        if (full_tree) {
            simdgroup_store(kk01, t_mat + 0u * MAX_W + 8u, MAX_W, ulong2(0, 0), false);
            simdgroup_store(kk10, t_mat + 8u * MAX_W + 0u, MAX_W, ulong2(0, 0), false);
            simdgroup_store(kk11, t_mat + 8u * MAX_W + 8u, MAX_W, ulong2(0, 0), false);
            simdgroup_store(qk01, m_mat + 0u * MAX_W + 8u, MAX_W, ulong2(0, 0), false);
            simdgroup_store(qk10, m_mat + 8u * MAX_W + 0u, MAX_W, ulong2(0, 0), false);
            simdgroup_store(qk11, m_mat + 8u * MAX_W + 8u, MAX_W, ulong2(0, 0), false);
        }
    }
    #pragma unroll
    for (uint s_idx = 0u; s_idx < STRIPS_PER_SG; ++s_idx) {
        const uint col_off = owner_dv_base + s_idx * 8u;
        simdgroup_store(kh0[s_idx], smem_main + 0u * 128u + col_off, 128u, ulong2(0, 0), false);
        if (full_tree) {
            simdgroup_store(kh1[s_idx], smem_main + 8u * 128u + col_off, 128u, ulong2(0, 0), false);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Mask `t_mat` and `m_mat` by tree ancestor paths AND transform `smem_main` from `KH` -> `R = beta * (V - d_root * KH)`.
    for (uint idx = tid; idx < MAX_W * MAX_W; idx += THREADS) {
        const uint i = idx >> 4u;
        const uint j = idx & 15u;
        float t_val = (i == j) ? 1.0f : 0.0f;
        float m_val = 0.0f;
        if (i < tokens && j <= i) {
            float prod = 1.0f;
            int cur = int(i);
            for (uint step = 0u; step < MAX_W && cur > int(j); ++step) {
                const uint u = uint(cur);
                prod *= g_sh[u];
                cur = (u == 0u) ? -1 : par_sh[u];
            }
            if (cur == int(j)) {
                m_val = prod * m_mat[idx];
                if (j < i) {
                    t_val = beta_sh[i] * prod * t_mat[idx];
                }
            }
        }
        t_mat[idx] = t_val;
        m_mat[idx] = m_val;
    }

    const uint v_head_off = 2u * key_total + head * 128u;
    for (uint vec_idx = tid; vec_idx < MAX_W * 32u; vec_idx += THREADS) {
        const uint r = vec_idx >> 5u;
        const uint c = (vec_idx & 31u) << 2u;
        float4 r_val = float4(0.0f);
        if (r < tokens) {
            const float dr = d_root_sh[r];
            const float bt = beta_sh[r];
            const float4 v4 = *reinterpret_cast<device const float4*>(
                nxt_conv + ulong(r) * ulong(conv_dim) + ulong(v_head_off + c));
            const float4 kh4 = *reinterpret_cast<threadgroup const float4*>(smem_main + r * 128u + c);
            r_val = bt * fma(float4(-dr), kh4, v4);
        }
        *reinterpret_cast<threadgroup float4*>(smem_main + r * 128u + c) = r_val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Invert lower-triangular unit matrix `T` in-place once per head (warp 0).
    if (sg == 0u) {
        for (uint r = 1u; r < tokens; ++r) {
            const float a_row = (l < MAX_W) ? t_mat[r * MAX_W + l] : 0.0f;
            float sum = 0.0f;
            for (uint m = 0u; m < r; ++m) {
                const float a_rm = simd_shuffle(a_row, ushort(m));
                if (l <= m) {
                    sum = fma(a_rm, t_mat[m * MAX_W + l], sum);
                }
            }
            if (l < MAX_W) {
                t_mat[r * MAX_W + l] = (l < r) ? (-sum) : ((l == r) ? 1.0f : 0.0f);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 4: Compute `U = T^{-1} @ R` and `MU = M @ U` in registers across all warps,
    // then store `QH` into `smem_main`, scale by `d_root`, add `MU`, and write `O` into `smem_main`.
    simdgroup_matrix<float, 8, 8> t00, m00;
    simdgroup_load(t00, t_mat + 0u * MAX_W + 0u, MAX_W, ulong2(0, 0), false);
    simdgroup_load(m00, m_mat + 0u * MAX_W + 0u, MAX_W, ulong2(0, 0), false);
    simdgroup_matrix<float, 8, 8> t10, t11, m10, m11;
    if (full_tree) {
        simdgroup_load(t10, t_mat + 8u * MAX_W + 0u, MAX_W, ulong2(0, 0), false);
        simdgroup_load(t11, t_mat + 8u * MAX_W + 8u, MAX_W, ulong2(0, 0), false);
        simdgroup_load(m10, m_mat + 8u * MAX_W + 0u, MAX_W, ulong2(0, 0), false);
        simdgroup_load(m11, m_mat + 8u * MAX_W + 8u, MAX_W, ulong2(0, 0), false);
    }

    simdgroup_matrix<float, 8, 8> mu0[STRIPS_PER_SG];
    simdgroup_matrix<float, 8, 8> mu1[STRIPS_PER_SG];
    #pragma unroll
    for (uint s_idx = 0u; s_idx < STRIPS_PER_SG; ++s_idx) {
        const uint col_off = owner_dv_base + s_idx * 8u;
        simdgroup_matrix<float, 8, 8> r0;
        simdgroup_load(r0, smem_main + 0u * 128u + col_off, 128u, ulong2(0, 0), false);
        simdgroup_matrix<float, 8, 8> u0(0.0f);
        simdgroup_multiply_accumulate(u0, t00, r0, u0);
        mu0[s_idx] = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_multiply_accumulate(mu0[s_idx], m00, u0, mu0[s_idx]);
        if (full_tree) {
            simdgroup_matrix<float, 8, 8> r1;
            simdgroup_load(r1, smem_main + 8u * 128u + col_off, 128u, ulong2(0, 0), false);
            simdgroup_matrix<float, 8, 8> u1(0.0f);
            simdgroup_multiply_accumulate(u1, t10, r0, u1);
            simdgroup_multiply_accumulate(u1, t11, r1, u1);
            mu1[s_idx] = simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_multiply_accumulate(mu1[s_idx], m10, u0, mu1[s_idx]);
            simdgroup_multiply_accumulate(mu1[s_idx], m11, u1, mu1[s_idx]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Stage `QH` into `smem_main`, scale each row by `d_root_sh[r]`, and accumulate `O = d_root * QH + MU`.
    #pragma unroll
    for (uint s_idx = 0u; s_idx < STRIPS_PER_SG; ++s_idx) {
        const uint col_off = owner_dv_base + s_idx * 8u;
        simdgroup_store(qh0[s_idx], smem_main + 0u * 128u + col_off, 128u, ulong2(0, 0), false);
        if (full_tree) {
            simdgroup_store(qh1[s_idx], smem_main + 8u * 128u + col_off, 128u, ulong2(0, 0), false);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Scale `QH` by `d_root` in `smem_main`, then store `MU` into `smem_aux`? Even simpler:
    // accumulate directly via `simdgroup_load` onto `mu0`/`mu1` (`o = d_root * qh + mu` via `1.0 * qh_scaled + mu`?
    // No — just store `mu` into `smem_aux` (8 rows) or add `d_root * qh + mu` in two 8-row passes!).
    for (uint vec_idx = tid; vec_idx < MAX_W * 32u; vec_idx += THREADS) {
        const uint r = vec_idx >> 5u;
        const uint c = (vec_idx & 31u) << 2u;
        if (r < tokens) {
            const float dr = d_root_sh[r];
            threadgroup float4* p4 = reinterpret_cast<threadgroup float4*>(smem_main + r * 128u + c);
            *p4 = (*p4) * dr;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Store `mu0` into `smem_aux` (`8 * 128`), add to `smem_main[0..8]` and run epilogue for `0..min(tokens, 8)`.
    #pragma unroll
    for (uint s_idx = 0u; s_idx < STRIPS_PER_SG; ++s_idx) {
        const uint col_off = owner_dv_base + s_idx * 8u;
        simdgroup_store(mu0[s_idx], smem_aux + 0u * 128u + col_off, 128u, ulong2(0, 0), false);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint off = l * 4u;
    const float4 nw4 = *reinterpret_cast<device const float4*>(norm_weight + off);
    const uint c0 = min(tokens, 8u);
    if (sg < c0) {
        const float4 qh4 = *reinterpret_cast<threadgroup const float4*>(smem_main + sg * 128u + off);
        const float4 mu4 = *reinterpret_cast<threadgroup const float4*>(smem_aux + sg * 128u + off);
        const float4 d4 = qh4 + mu4;
        const ulong base = ulong(row_off + sg) * ulong(value_total) + ulong(head * 128u);
        const float4 z4 = *reinterpret_cast<device const float4*>(z_f32 + base + off);
        const float sq = fma(d4.x, d4.x, fma(d4.y, d4.y, fma(d4.z, d4.z, d4.w * d4.w)));
        const float inv_rms = rsqrt(simd_sum(sq) * (1.0f / 128.0f) + p.eps);
        const float4 sig_z = 1.0f / (1.0f + exp(-z4));
        *reinterpret_cast<device half4*>(out_half + base + off) = half4((d4 * inv_rms) * nw4 * sig_z);
    }

    if (full_tree) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint s_idx = 0u; s_idx < STRIPS_PER_SG; ++s_idx) {
            const uint col_off = owner_dv_base + s_idx * 8u;
            simdgroup_store(mu1[s_idx], smem_aux + 0u * 128u + col_off, 128u, ulong2(0, 0), false);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint c1 = tokens - 8u;
        if (sg < c1) {
            const uint gr = 8u + sg;
            const float4 qh4 = *reinterpret_cast<threadgroup const float4*>(smem_main + gr * 128u + off);
            const float4 mu4 = *reinterpret_cast<threadgroup const float4*>(smem_aux + sg * 128u + off);
            const float4 d4 = qh4 + mu4;
            const ulong base = ulong(row_off + gr) * ulong(value_total) + ulong(head * 128u);
            const float4 z4 = *reinterpret_cast<device const float4*>(z_f32 + base + off);
            const float sq = fma(d4.x, d4.x, fma(d4.y, d4.y, fma(d4.z, d4.z, d4.w * d4.w)));
            const float inv_rms = rsqrt(simd_sum(sq) * (1.0f / 128.0f) + p.eps);
            const float4 sig_z = 1.0f / (1.0f + exp(-z4));
            *reinterpret_cast<device half4*>(out_half + base + off) = half4((d4 * inv_rms) * nw4 * sig_z);
        }
    }
}

kernel void gdn_decode_tree_wy_deferred_f32_batched8_sg8(
    device const float* qkv_f32 [[buffer(0)]],
    device const float* z_f32 [[buffer(1)]],
    device const float* a_f32 [[buffer(2)]],
    device const float* b_f32 [[buffer(3)]],
    device const ushort* conv_weight [[buffer(4)]],
    device const float* a_log [[buffer(5)]],
    device const float* dt_bias [[buffer(6)]],
    device const float* norm_weight [[buffer(7)]],
    device half* out_half [[buffer(8)]],
    constant GdnDecodeDeferredBatched8Params& p [[buffer(9)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    // 14,592 B (`14.25 KiB <= 16 KiB` -> 2 TGs/core on Apple Silicon).
    alignas(16) threadgroup float smem_main[16u * 128u];
    alignas(16) threadgroup float smem_aux[8u * 128u];
    alignas(16) threadgroup float t_mat[16u * 16u];
    alignas(16) threadgroup float m_mat[16u * 16u];
    threadgroup int par_sh[16];
    threadgroup float g_sh[16];
    threadgroup float d_root_sh[16];
    threadgroup float beta_sh[16];
    gdn_decode_tree_wy_deferred_f32_batched8_impl<8u>(
        qkv_f32, z_f32, a_f32, b_f32, conv_weight, a_log, dt_bias, norm_weight, out_half, p, group, tid,
        smem_main, smem_aux, t_mat, m_mat, par_sh, g_sh, d_root_sh, beta_sh);
}

kernel void gdn_decode_tree_wy_deferred_f32_batched8_sg16(
    device const float* qkv_f32 [[buffer(0)]],
    device const float* z_f32 [[buffer(1)]],
    device const float* a_f32 [[buffer(2)]],
    device const float* b_f32 [[buffer(3)]],
    device const ushort* conv_weight [[buffer(4)]],
    device const float* a_log [[buffer(5)]],
    device const float* dt_bias [[buffer(6)]],
    device const float* norm_weight [[buffer(7)]],
    device half* out_half [[buffer(8)]],
    constant GdnDecodeDeferredBatched8Params& p [[buffer(9)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    // 14,592 B (`14.25 KiB <= 16 KiB` -> 2 TGs/core on Apple Silicon).
    alignas(16) threadgroup float smem_main[16u * 128u];
    alignas(16) threadgroup float smem_aux[8u * 128u];
    alignas(16) threadgroup float t_mat[16u * 16u];
    alignas(16) threadgroup float m_mat[16u * 16u];
    threadgroup int par_sh[16];
    threadgroup float g_sh[16];
    threadgroup float d_root_sh[16];
    threadgroup float beta_sh[16];
    gdn_decode_tree_wy_deferred_f32_batched8_impl<16u>(
        qkv_f32, z_f32, a_f32, b_f32, conv_weight, a_log, dt_bias, norm_weight, out_half, p, group, tid,
        smem_main, smem_aux, t_mat, m_mat, par_sh, g_sh, d_root_sh, beta_sh);
}
