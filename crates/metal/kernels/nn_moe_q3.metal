// Universal Metal 3 affine Q3G64 (3-bit unsigned packed + BF16 per-64 scales &
// biases) grouped 512-expert single-matrix MoE kernels (`genie.metallib`,
// Apple7-Apple11).
//
// Encoding contract (bit-exact with MLX `group_size=64, bits=3`):
// - Group size: `64` weights = `2` half-groups of `32` weights (`6` `uint32_t`
//   words = `24` bytes per group; `3` `uint32_t` words = `96` bits per 32 weights).
// - Per-64 scale & bias: `BF16` (`ushort`), `w = float(s) * float(q) + float(b)`.
// - Naming rule: `_r<rows>` for small-M GEMV row counts, `_m<tile>=16..` for
//   matrix tiles (never `_m1.._m15`).

#include <metal_stdlib>
#include <metal_simdgroup_matrix>

using namespace metal;

#define Q3MOE_INLINE inline __attribute__((always_inline))

constant uint Q3_G64_GROUP_SIZE = 64u;
constant uint Q3_G64_WORDS_PER_GROUP = 6u;
constant uint Q3_MOE_MAX_GEMV_TOKENS = 16u;

struct Q3MoeExecParams {
    uint num_tokens;
    uint hidden_size;
    uint intermediate_size;
    uint act_kind;         // 6 = ClampedSquaredRelu, 4 = SquaredRelu, 5 = Silu, else identity
    float clamp_scale;
    uint flags;            // bit 0: bf16 output (w2), bit 1: f16 output (w1 tensor)
    uint pad0;
    uint pad1;
};

Q3MOE_INLINE float q3_bf16_to_f32(ushort bits) {
    return as_type<float>(uint(bits) << 16u);
}

// Clamped squared ReLU: `(clamp_scale * tanh(max(x, 0) / clamp_scale))^2`.
Q3MOE_INLINE float q3_clamped_sq_relu(float x, float clamp_scale) {
    if (isnan(x)) {
        return x;
    }
    if (x <= 0.0f) {
        return 0.0f;
    }
    float r = x / clamp_scale;
    float t;
    if (r < 0.0625f) {
        float r2 = r * r;
        t = fma(r * r2, fma(r2, 2.0f / 15.0f, -1.0f / 3.0f), r);
    } else if (r >= 15.0f) {
        t = 1.0f;
    } else {
        t = precise::tanh(r);
    }
    float v = clamp_scale * t;
    return v * v;
}

// Elementwise SiLU: `x / (1 + exp(-x))` with overflow/NaN guards.
Q3MOE_INLINE float q3_silu(float x) {
    if (isnan(x)) {
        return x;
    }
    if (x < -80.0f) {
        return 0.0f;
    }
    if (x > 80.0f) {
        return x;
    }
    return x / (1.0f + precise::exp(-x));
}

Q3MOE_INLINE float q3_eval_single_act(float x, uint act_kind, float clamp_scale) {
    if (act_kind == 6u) {
        return q3_clamped_sq_relu(x, clamp_scale);
    }
    if (act_kind == 4u) {
        float r = max(x, 0.0f);
        return r * r;
    }
    if (act_kind == 5u) {
        return q3_silu(x);
    }
    return x;
}

// Zero-`uitofp` dot product of 8 unsigned 3-bit weights packed into `bits24[0..23]`
// against 8 FP32 activations (`x0, x1`) using IEEE-754 binary32 mantissa injection:
//   `as_type<float>(0x3F800000u | (q << 20u)) == 1.0f + float(q) * 0.125f`
// Exact in FP32 with ZERO integer-to-float conversions and ZERO bias subtractions;
// callers fold the affine identity as:
//   `s * dot(q, x) + b * sum_x = (8*s) * dot(1 + q/8, x) + (b - 8*s) * sum_x`.
Q3MOE_INLINE float q3_dot8_chunk24_unit(uint bits24, float4 x0, float4 x1) {
    const uint4 mask = uint4(0x00700000u);
    const uint4 one = uint4(0x3F800000u);
    float4 q0 = as_type<float4>(((uint4(bits24) << uint4(20u, 17u, 14u, 11u)) & mask) | one);
    uint4 hi_s = uint4(bits24 << 8u, bits24 << 5u, bits24 << 2u, bits24 >> 1u);
    float4 q1 = as_type<float4>((hi_s & mask) | one);
    return dot(q0, x0) + dot(q1, x1);
}

// Stream 32 FP32 activations (`2 x float4` live at a time = 8 VGPRs) against one
// exact 32-weight Q3G64 half-group (`u0, u1, u2`, `12` bytes, zero duplicate loads,
// zero cross-lane splits) and fold affine `(sc, bi)` once per 32 weights.
Q3MOE_INLINE float q3_fold32_u3_unit(device const float* xp_base,
                                     uint u0,
                                     uint u1,
                                     uint u2,
                                     float sc,
                                     float bi,
                                     float acc) {
    device const float4* xp = reinterpret_cast<device const float4*>(xp_base);
    float4 xs = float4(0.0f);
    float d = 0.0f;
    {
        float4 x0 = xp[0];
        float4 x1 = xp[1];
        xs += x0 + x1;
        d += q3_dot8_chunk24_unit(u0, x0, x1);
    }
    {
        float4 x2 = xp[2];
        float4 x3 = xp[3];
        xs += x2 + x3;
        d += q3_dot8_chunk24_unit((u0 >> 24u) | (u1 << 8u), x2, x3);
    }
    {
        float4 x4 = xp[4];
        float4 x5 = xp[5];
        xs += x4 + x5;
        d += q3_dot8_chunk24_unit((u1 >> 16u) | (u2 << 16u), x4, x5);
    }
    {
        float4 x6 = xp[6];
        float4 x7 = xp[7];
        xs += x6 + x7;
        d += q3_dot8_chunk24_unit(u2 >> 8u, x6, x7);
    }
    float sum_x = (xs.x + xs.y) + (xs.z + xs.w);
    float s8 = 8.0f * sc;
    return fma(s8, d, fma(bi - s8, sum_x, acc));
}

// 8-lane sub-warp reduction (`4` independent columns per 32-lane simdgroup).
Q3MOE_INLINE float q3_subwarp8_sum(float v) {
    v += simd_shuffle_xor(v, 4u);
    v += simd_shuffle_xor(v, 2u);
    v += simd_shuffle_xor(v, 1u);
    return v;
}

// ---------------------------------------------------------------------------
// 1. Grouped 512-Expert Single-Matrix Q3G64 MoE Indirect GEMV (`M <= 16`)
// ---------------------------------------------------------------------------
// 8-lane sub-warp layout (`4` independent columns per 32-lane simdgroup = `16` cols/TG):
// - Each lane processes 1 exact 32-weight half-group (`u0, u1, u2` = `12` bytes, zero
//   duplicate word loads, zero cross-lane splits, `2` scale/bias loads per 64-weight group).
// - Each 8-lane sub-warp spans `4` groups = `256` weights/step -> 100% SIMD lane occupancy
//   on BOTH `K = 768` (`3 x 256`) and `K = 4096` (`16 x 256`).
// - Only 1 scalar accumulator + 3 pointers per thread (~24 VGPRs -> max GPU occupancy),
//   3-shuffle sub-warp reduction, and 4-way parallel activation/atomic epilogue across
//   lanes `{0, 8, 16, 24}`. Zero `alloca` spills.

template <uint MAX_ROWS>
Q3MOE_INLINE void moe_gemv_w1_single_q3_g64_impl(device const float* x,
                                                 device const uint* packed,
                                                 device const ushort* scales,
                                                 device const ushort* biases,
                                                 device const uint* active_experts,
                                                 device const uint* expert_offsets,
                                                 device const uint* grouped_tokens,
                                                 device float* inter_out,
                                                 constant Q3MoeExecParams& p,
                                                 uint2 group,
                                                 uint tid,
                                                 uint simd_lane) {
    uint sg = tid >> 5u;
    uint col_base = (group.x * 4u + sg) * 4u;
    if (col_base >= p.intermediate_size) {
        return;
    }
    uint active_idx = group.y;
    uint expert_id = active_experts[active_idx];
    uint row_start = expert_offsets[active_idx];
    uint row_end = expert_offsets[active_idx + 1u];
    uint cnt = min(row_end - row_start, MAX_ROWS);
    if (cnt == 0u) {
        return;
    }

    uint sub_id = simd_lane >> 3u;   // 0..3 -> 4 columns per simdgroup
    uint sub_lane = simd_lane & 7u;  // 0..7 -> 4 groups x 2 half-groups = 256 weights/step
    uint col = col_base + sub_id;
    bool col_valid = (col < p.intermediate_size);
    uint safe_col = col_valid ? col : (p.intermediate_size - 1u);

    uint num_groups = p.hidden_size / Q3_G64_GROUP_SIZE;
    ulong packed_row_u32 = ulong(num_groups) * ulong(Q3_G64_WORDS_PER_GROUP);
    ulong sb_row_stride = ulong(num_groups);
    ulong expert_packed_base = ulong(expert_id) * ulong(p.intermediate_size) * packed_row_u32;
    ulong expert_sb_base = ulong(expert_id) * ulong(p.intermediate_size) * sb_row_stride;

    device const uint* w_row = packed + expert_packed_base + ulong(safe_col) * packed_row_u32;
    device const ushort* s_row = scales + expert_sb_base + ulong(safe_col) * sb_row_stride;
    device const ushort* b_row = biases + expert_sb_base + ulong(safe_col) * sb_row_stride;

    uint g_lane = sub_lane >> 1u;    // 0..3
    uint half_lane = sub_lane & 1u;  // 0..1
    uint full_groups = num_groups & ~3u;

    for (uint r = 0u; r < cnt; ++r) {
        uint tok = grouped_tokens[row_start + r];
        device const float* xr = x + ulong(tok) * ulong(p.hidden_size);
        float acc = 0.0f;

        if (col_valid) {
            for (uint g_base = 0u; g_base < full_groups; g_base += 4u) {
                uint g = g_base + g_lane;
                ulong w_off = ulong(g) * 6ul + ulong(half_lane) * 3ul;
                uint u0 = w_row[w_off + 0ul];
                uint u1 = w_row[w_off + 1ul];
                uint u2 = w_row[w_off + 2ul];
                float sc = q3_bf16_to_f32(s_row[g]);
                float bi = q3_bf16_to_f32(b_row[g]);
                uint k_base = g * Q3_G64_GROUP_SIZE + half_lane * 32u;
                acc = q3_fold32_u3_unit(xr + k_base, u0, u1, u2, sc, bi, acc);
            }
            if (full_groups < num_groups) {
                uint g = full_groups + g_lane;
                if (g < num_groups) {
                    ulong w_off = ulong(g) * 6ul + ulong(half_lane) * 3ul;
                    uint u0 = w_row[w_off + 0ul];
                    uint u1 = w_row[w_off + 1ul];
                    uint u2 = w_row[w_off + 2ul];
                    float sc = q3_bf16_to_f32(s_row[g]);
                    float bi = q3_bf16_to_f32(b_row[g]);
                    uint k_base = g * Q3_G64_GROUP_SIZE + half_lane * 32u;
                    acc = q3_fold32_u3_unit(xr + k_base, u0, u1, u2, sc, bi, acc);
                }
            }
        }

        float v = q3_subwarp8_sum(acc);
        if (sub_lane == 0u && col_valid) {
            ulong out_idx = ulong(row_start + r) * ulong(p.intermediate_size) + ulong(col);
            inter_out[out_idx] = q3_eval_single_act(v, p.act_kind, p.clamp_scale);
        }
        if (MAX_ROWS == 1u) {
            break;
        }
    }
}

kernel void moe_gemv_w1_single_q3_g64_r1(device const float* x [[buffer(0)]],
                                         device const uint* packed [[buffer(1)]],
                                         device const ushort* scales [[buffer(2)]],
                                         device const ushort* biases [[buffer(3)]],
                                         device const uint* active_experts [[buffer(4)]],
                                         device const uint* expert_offsets [[buffer(5)]],
                                         device const uint* grouped_tokens [[buffer(6)]],
                                         device float* inter_out [[buffer(7)]],
                                         constant Q3MoeExecParams& p [[buffer(8)]],
                                         uint2 group [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]],
                                         uint simd_lane [[thread_index_in_simdgroup]]) {
    moe_gemv_w1_single_q3_g64_impl<1u>(
        x, packed, scales, biases, active_experts, expert_offsets, grouped_tokens, inter_out,
        p, group, tid, simd_lane);
}

kernel void moe_gemv_w1_single_q3_g64_r4(device const float* x [[buffer(0)]],
                                         device const uint* packed [[buffer(1)]],
                                         device const ushort* scales [[buffer(2)]],
                                         device const ushort* biases [[buffer(3)]],
                                         device const uint* active_experts [[buffer(4)]],
                                         device const uint* expert_offsets [[buffer(5)]],
                                         device const uint* grouped_tokens [[buffer(6)]],
                                         device float* inter_out [[buffer(7)]],
                                         constant Q3MoeExecParams& p [[buffer(8)]],
                                         uint2 group [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]],
                                         uint simd_lane [[thread_index_in_simdgroup]]) {
    moe_gemv_w1_single_q3_g64_impl<4u>(
        x, packed, scales, biases, active_experts, expert_offsets, grouped_tokens, inter_out,
        p, group, tid, simd_lane);
}

kernel void moe_gemv_w1_single_q3_g64_r8(device const float* x [[buffer(0)]],
                                         device const uint* packed [[buffer(1)]],
                                         device const ushort* scales [[buffer(2)]],
                                         device const ushort* biases [[buffer(3)]],
                                         device const uint* active_experts [[buffer(4)]],
                                         device const uint* expert_offsets [[buffer(5)]],
                                         device const uint* grouped_tokens [[buffer(6)]],
                                         device float* inter_out [[buffer(7)]],
                                         constant Q3MoeExecParams& p [[buffer(8)]],
                                         uint2 group [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]],
                                         uint simd_lane [[thread_index_in_simdgroup]]) {
    moe_gemv_w1_single_q3_g64_impl<8u>(
        x, packed, scales, biases, active_experts, expert_offsets, grouped_tokens, inter_out,
        p, group, tid, simd_lane);
}

kernel void moe_gemv_w1_single_q3_g64(device const float* x [[buffer(0)]],
                                      device const uint* packed [[buffer(1)]],
                                      device const ushort* scales [[buffer(2)]],
                                      device const ushort* biases [[buffer(3)]],
                                      device const uint* active_experts [[buffer(4)]],
                                      device const uint* expert_offsets [[buffer(5)]],
                                      device const uint* grouped_tokens [[buffer(6)]],
                                      device float* inter_out [[buffer(7)]],
                                      constant Q3MoeExecParams& p [[buffer(8)]],
                                      uint2 group [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]],
                                      uint simd_lane [[thread_index_in_simdgroup]]) {
    moe_gemv_w1_single_q3_g64_impl<Q3_MOE_MAX_GEMV_TOKENS>(
        x, packed, scales, biases, active_experts, expert_offsets, grouped_tokens, inter_out,
        p, group, tid, simd_lane);
}

// Non-combine `w2` Q3G64 GEMV (`8` cols/TG, `2` 16-lane sub-warps per SG -> `512` weights/step).
template <uint MAX_ROWS>
Q3MOE_INLINE void moe_gemv_w2_q3_g64_impl(device const float* inter_in,
                                          device const uint* packed,
                                          device const ushort* scales,
                                          device const ushort* biases,
                                          device const uint* active_experts,
                                          device const uint* expert_offsets,
                                          device const float* grouped_weights,
                                          device float* expert_y,
                                          constant Q3MoeExecParams& p,
                                          uint2 group,
                                          uint tid,
                                          uint simd_lane) {
    uint sg = tid >> 5u;
    uint col_base = (group.x * 4u + sg) * 2u;
    if (col_base >= p.hidden_size) {
        return;
    }
    uint active_idx = group.y;
    uint expert_id = active_experts[active_idx];
    uint row_start = expert_offsets[active_idx];
    uint row_end = expert_offsets[active_idx + 1u];
    uint cnt = min(row_end - row_start, MAX_ROWS);
    if (cnt == 0u) {
        return;
    }

    uint sub_id = simd_lane >> 4u;    // 0..1 -> 2 columns per simdgroup
    uint sub_lane = simd_lane & 15u;  // 0..15 -> 8 groups x 2 half-groups = 512 weights/step
    uint col = col_base + sub_id;
    bool col_valid = (col < p.hidden_size);
    uint safe_col = col_valid ? col : (p.hidden_size - 1u);

    uint num_groups = p.intermediate_size / Q3_G64_GROUP_SIZE;
    ulong packed_row_u32 = ulong(num_groups) * ulong(Q3_G64_WORDS_PER_GROUP);
    ulong sb_row_stride = ulong(num_groups);
    ulong expert_packed_base = ulong(expert_id) * ulong(p.hidden_size) * packed_row_u32;
    ulong expert_sb_base = ulong(expert_id) * ulong(p.hidden_size) * sb_row_stride;

    device const uint* w_row = packed + expert_packed_base + ulong(safe_col) * packed_row_u32;
    device const ushort* s_row = scales + expert_sb_base + ulong(safe_col) * sb_row_stride;
    device const ushort* b_row = biases + expert_sb_base + ulong(safe_col) * sb_row_stride;

    uint g_lane = sub_lane >> 1u;    // 0..7
    uint half_lane = sub_lane & 1u;  // 0..1

    for (uint r = 0u; r < cnt; ++r) {
        device const float* xr = inter_in + ulong(row_start + r) * ulong(p.intermediate_size);
        float acc = 0.0f;
        if (col_valid) {
            for (uint g_base = 0u; g_base < num_groups; g_base += 8u) {
                uint g = g_base + g_lane;
                if (g < num_groups) {
                    ulong w_off = ulong(g) * 6ul + ulong(half_lane) * 3ul;
                    uint u0 = w_row[w_off + 0ul];
                    uint u1 = w_row[w_off + 1ul];
                    uint u2 = w_row[w_off + 2ul];
                    float sc = q3_bf16_to_f32(s_row[g]);
                    float bi = q3_bf16_to_f32(b_row[g]);
                    uint k_base = g * Q3_G64_GROUP_SIZE + half_lane * 32u;
                    acc = q3_fold32_u3_unit(xr + k_base, u0, u1, u2, sc, bi, acc);
                }
            }
        }
        acc += simd_shuffle_xor(acc, 8u);
        acc += simd_shuffle_xor(acc, 4u);
        acc += simd_shuffle_xor(acc, 2u);
        acc += simd_shuffle_xor(acc, 1u);
        if (sub_lane == 0u && col_valid) {
            uint rr = row_start + r;
            float rw = grouped_weights[rr];
            expert_y[ulong(rr) * ulong(p.hidden_size) + ulong(col)] = acc * rw;
        }
        if (MAX_ROWS == 1u) {
            break;
        }
    }
}

kernel void moe_gemv_w2_q3_g64_r1(device const float* inter_in [[buffer(0)]],
                                  device const uint* packed [[buffer(1)]],
                                  device const ushort* scales [[buffer(2)]],
                                  device const ushort* biases [[buffer(3)]],
                                  device const uint* active_experts [[buffer(4)]],
                                  device const uint* expert_offsets [[buffer(5)]],
                                  device const float* grouped_weights [[buffer(6)]],
                                  device float* expert_y [[buffer(7)]],
                                  constant Q3MoeExecParams& p [[buffer(8)]],
                                  uint2 group [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint simd_lane [[thread_index_in_simdgroup]]) {
    moe_gemv_w2_q3_g64_impl<1u>(
        inter_in, packed, scales, biases, active_experts, expert_offsets, grouped_weights,
        expert_y, p, group, tid, simd_lane);
}

kernel void moe_gemv_w2_q3_g64_r8(device const float* inter_in [[buffer(0)]],
                                  device const uint* packed [[buffer(1)]],
                                  device const ushort* scales [[buffer(2)]],
                                  device const ushort* biases [[buffer(3)]],
                                  device const uint* active_experts [[buffer(4)]],
                                  device const uint* expert_offsets [[buffer(5)]],
                                  device const float* grouped_weights [[buffer(6)]],
                                  device float* expert_y [[buffer(7)]],
                                  constant Q3MoeExecParams& p [[buffer(8)]],
                                  uint2 group [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint simd_lane [[thread_index_in_simdgroup]]) {
    moe_gemv_w2_q3_g64_impl<8u>(
        inter_in, packed, scales, biases, active_experts, expert_offsets, grouped_weights,
        expert_y, p, group, tid, simd_lane);
}

kernel void moe_gemv_w2_q3_g64(device const float* inter_in [[buffer(0)]],
                               device const uint* packed [[buffer(1)]],
                               device const ushort* scales [[buffer(2)]],
                               device const ushort* biases [[buffer(3)]],
                               device const uint* active_experts [[buffer(4)]],
                               device const uint* expert_offsets [[buffer(5)]],
                               device const float* grouped_weights [[buffer(6)]],
                               device float* expert_y [[buffer(7)]],
                               constant Q3MoeExecParams& p [[buffer(8)]],
                               uint2 group [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint simd_lane [[thread_index_in_simdgroup]]) {
    moe_gemv_w2_q3_g64_impl<Q3_MOE_MAX_GEMV_TOKENS>(
        inter_in, packed, scales, biases, active_experts, expert_offsets, grouped_weights,
        expert_y, p, group, tid, simd_lane);
}

// Fast FP32 zero-initializer for `moe_out [M, N]` prior to `moe_gemv_w2_combine_q3_g64_*`.
kernel void q3_moe_zero_f32(device float* out [[buffer(0)]],
                            constant uint& count [[buffer(1)]],
                            uint gid [[thread_position_in_grid]]) {
    uint idx4 = gid * 4u;
    if (idx4 >= count) {
        return;
    }
    if (idx4 + 3u < count && ((reinterpret_cast<ulong>(out) & 15ul) == 0ul)) {
        *reinterpret_cast<device float4*>(out + idx4) = float4(0.0f);
        return;
    }
    for (uint i = 0u; i < 4u && idx4 + i < count; ++i) {
        out[idx4 + i] = 0.0f;
    }
}

// Fused `w2` Q3G64 GEMV + `topk_probs` weighting + `atomic_fetch_add_explicit` combine into
// `moe_out [M, hidden_size]` (`16` cols/TG via `4` 8-lane sub-warps per SG, `32` weights/lane
// = `1` exact half-group = `256` weights/step, zero duplicate word loads, zero `uitofp`,
// 4-way parallel relaxed atomics across lanes `{0, 8, 16, 24}`).
template <uint MAX_ROWS>
Q3MOE_INLINE void moe_gemv_w2_combine_q3_g64_impl(device const float* inter_in,
                                                  device const uint* packed,
                                                  device const ushort* scales,
                                                  device const ushort* biases,
                                                  device const uint* active_experts,
                                                  device const uint* expert_offsets,
                                                  device const uint* grouped_tokens,
                                                  device const float* grouped_weights,
                                                  device atomic_float* moe_out,
                                                  constant Q3MoeExecParams& p,
                                                  uint2 group,
                                                  uint tid,
                                                  uint simd_lane) {
    uint sg = tid >> 5u;
    uint col_base = (group.x * 4u + sg) * 4u;
    if (col_base >= p.hidden_size) {
        return;
    }
    uint active_idx = group.y;
    uint expert_id = active_experts[active_idx];
    uint row_start = expert_offsets[active_idx];
    uint row_end = expert_offsets[active_idx + 1u];
    uint cnt = min(row_end - row_start, MAX_ROWS);
    if (cnt == 0u) {
        return;
    }

    uint sub_id = simd_lane >> 3u;
    uint sub_lane = simd_lane & 7u;
    uint col = col_base + sub_id;
    bool col_valid = (col < p.hidden_size);
    uint safe_col = col_valid ? col : (p.hidden_size - 1u);

    uint num_groups = p.intermediate_size / Q3_G64_GROUP_SIZE;
    ulong packed_row_u32 = ulong(num_groups) * ulong(Q3_G64_WORDS_PER_GROUP);
    ulong sb_row_stride = ulong(num_groups);
    ulong expert_packed_base = ulong(expert_id) * ulong(p.hidden_size) * packed_row_u32;
    ulong expert_sb_base = ulong(expert_id) * ulong(p.hidden_size) * sb_row_stride;

    device const uint* w_row = packed + expert_packed_base + ulong(safe_col) * packed_row_u32;
    device const ushort* s_row = scales + expert_sb_base + ulong(safe_col) * sb_row_stride;
    device const ushort* b_row = biases + expert_sb_base + ulong(safe_col) * sb_row_stride;

    uint g_lane = sub_lane >> 1u;
    uint half_lane = sub_lane & 1u;
    uint full_groups = num_groups & ~3u;

    for (uint r = 0u; r < cnt; ++r) {
        device const float* xr = inter_in + ulong(row_start + r) * ulong(p.intermediate_size);
        float acc = 0.0f;

        if (col_valid) {
            for (uint g_base = 0u; g_base < full_groups; g_base += 4u) {
                uint g = g_base + g_lane;
                ulong w_off = ulong(g) * 6ul + ulong(half_lane) * 3ul;
                uint u0 = w_row[w_off + 0ul];
                uint u1 = w_row[w_off + 1ul];
                uint u2 = w_row[w_off + 2ul];
                float sc = q3_bf16_to_f32(s_row[g]);
                float bi = q3_bf16_to_f32(b_row[g]);
                uint k_base = g * Q3_G64_GROUP_SIZE + half_lane * 32u;
                acc = q3_fold32_u3_unit(xr + k_base, u0, u1, u2, sc, bi, acc);
            }
            if (full_groups < num_groups) {
                uint g = full_groups + g_lane;
                if (g < num_groups) {
                    ulong w_off = ulong(g) * 6ul + ulong(half_lane) * 3ul;
                    uint u0 = w_row[w_off + 0ul];
                    uint u1 = w_row[w_off + 1ul];
                    uint u2 = w_row[w_off + 2ul];
                    float sc = q3_bf16_to_f32(s_row[g]);
                    float bi = q3_bf16_to_f32(b_row[g]);
                    uint k_base = g * Q3_G64_GROUP_SIZE + half_lane * 32u;
                    acc = q3_fold32_u3_unit(xr + k_base, u0, u1, u2, sc, bi, acc);
                }
            }
        }

        float v = q3_subwarp8_sum(acc);
        if (sub_lane == 0u && col_valid) {
            uint rr = row_start + r;
            uint tok = grouped_tokens[rr];
            float rw = grouped_weights[rr];
            device atomic_float* dst = moe_out + ulong(tok) * ulong(p.hidden_size) + ulong(col);
            atomic_fetch_add_explicit(dst, v * rw, memory_order_relaxed);
        }
        if (MAX_ROWS == 1u) {
            break;
        }
    }
}

kernel void moe_gemv_w2_combine_q3_g64_r1(device const float* inter_in [[buffer(0)]],
                                          device const uint* packed [[buffer(1)]],
                                          device const ushort* scales [[buffer(2)]],
                                          device const ushort* biases [[buffer(3)]],
                                          device const uint* active_experts [[buffer(4)]],
                                          device const uint* expert_offsets [[buffer(5)]],
                                          device const uint* grouped_tokens [[buffer(6)]],
                                          device const float* grouped_weights [[buffer(7)]],
                                          device atomic_float* moe_out [[buffer(8)]],
                                          constant Q3MoeExecParams& p [[buffer(9)]],
                                          uint2 group [[threadgroup_position_in_grid]],
                                          uint tid [[thread_index_in_threadgroup]],
                                          uint simd_lane [[thread_index_in_simdgroup]]) {
    moe_gemv_w2_combine_q3_g64_impl<1u>(
        inter_in, packed, scales, biases, active_experts, expert_offsets,
        grouped_tokens, grouped_weights, moe_out, p, group, tid, simd_lane);
}

kernel void moe_gemv_w2_combine_q3_g64_r4(device const float* inter_in [[buffer(0)]],
                                          device const uint* packed [[buffer(1)]],
                                          device const ushort* scales [[buffer(2)]],
                                          device const ushort* biases [[buffer(3)]],
                                          device const uint* active_experts [[buffer(4)]],
                                          device const uint* expert_offsets [[buffer(5)]],
                                          device const uint* grouped_tokens [[buffer(6)]],
                                          device const float* grouped_weights [[buffer(7)]],
                                          device atomic_float* moe_out [[buffer(8)]],
                                          constant Q3MoeExecParams& p [[buffer(9)]],
                                          uint2 group [[threadgroup_position_in_grid]],
                                          uint tid [[thread_index_in_threadgroup]],
                                          uint simd_lane [[thread_index_in_simdgroup]]) {
    moe_gemv_w2_combine_q3_g64_impl<4u>(
        inter_in, packed, scales, biases, active_experts, expert_offsets,
        grouped_tokens, grouped_weights, moe_out, p, group, tid, simd_lane);
}

kernel void moe_gemv_w2_combine_q3_g64_r8(device const float* inter_in [[buffer(0)]],
                                          device const uint* packed [[buffer(1)]],
                                          device const ushort* scales [[buffer(2)]],
                                          device const ushort* biases [[buffer(3)]],
                                          device const uint* active_experts [[buffer(4)]],
                                          device const uint* expert_offsets [[buffer(5)]],
                                          device const uint* grouped_tokens [[buffer(6)]],
                                          device const float* grouped_weights [[buffer(7)]],
                                          device atomic_float* moe_out [[buffer(8)]],
                                          constant Q3MoeExecParams& p [[buffer(9)]],
                                          uint2 group [[threadgroup_position_in_grid]],
                                          uint tid [[thread_index_in_threadgroup]],
                                          uint simd_lane [[thread_index_in_simdgroup]]) {
    moe_gemv_w2_combine_q3_g64_impl<8u>(
        inter_in, packed, scales, biases, active_experts, expert_offsets,
        grouped_tokens, grouped_weights, moe_out, p, group, tid, simd_lane);
}

kernel void moe_gemv_w2_combine_q3_g64(device const float* inter_in [[buffer(0)]],
                                       device const uint* packed [[buffer(1)]],
                                       device const ushort* scales [[buffer(2)]],
                                       device const ushort* biases [[buffer(3)]],
                                       device const uint* active_experts [[buffer(4)]],
                                       device const uint* expert_offsets [[buffer(5)]],
                                       device const uint* grouped_tokens [[buffer(6)]],
                                       device const float* grouped_weights [[buffer(7)]],
                                       device atomic_float* moe_out [[buffer(8)]],
                                       constant Q3MoeExecParams& p [[buffer(9)]],
                                       uint2 group [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]],
                                       uint simd_lane [[thread_index_in_simdgroup]]) {
    moe_gemv_w2_combine_q3_g64_impl<Q3_MOE_MAX_GEMV_TOKENS>(
        inter_in, packed, scales, biases, active_experts, expert_offsets,
        grouped_tokens, grouped_weights, moe_out, p, group, tid, simd_lane);
}

// ---------------------------------------------------------------------------
// 2. Grouped 512-Expert Single-Matrix Q3G64 MoE Bucketed HMMA (`{64, 32, 16}`)
// ---------------------------------------------------------------------------

Q3MOE_INLINE void q3_dequant16_to_tg_half(threadgroup half* dst,
                                          uint b_seg,
                                          uint u0,
                                          uint u1,
                                          uint u2,
                                          float sc,
                                          float bi) {
    if (b_seg == 0u) {
        dst[0]  = half(clamp(fma(sc, float((u0 >>  0u) & 7u), bi), -65504.0f, 65504.0f));
        dst[1]  = half(clamp(fma(sc, float((u0 >>  3u) & 7u), bi), -65504.0f, 65504.0f));
        dst[2]  = half(clamp(fma(sc, float((u0 >>  6u) & 7u), bi), -65504.0f, 65504.0f));
        dst[3]  = half(clamp(fma(sc, float((u0 >>  9u) & 7u), bi), -65504.0f, 65504.0f));
        dst[4]  = half(clamp(fma(sc, float((u0 >> 12u) & 7u), bi), -65504.0f, 65504.0f));
        dst[5]  = half(clamp(fma(sc, float((u0 >> 15u) & 7u), bi), -65504.0f, 65504.0f));
        dst[6]  = half(clamp(fma(sc, float((u0 >> 18u) & 7u), bi), -65504.0f, 65504.0f));
        dst[7]  = half(clamp(fma(sc, float((u0 >> 21u) & 7u), bi), -65504.0f, 65504.0f));
        dst[8]  = half(clamp(fma(sc, float((u0 >> 24u) & 7u), bi), -65504.0f, 65504.0f));
        dst[9]  = half(clamp(fma(sc, float((u0 >> 27u) & 7u), bi), -65504.0f, 65504.0f));
        dst[10] = half(clamp(fma(sc, float(((u0 >> 30u) & 3u) | ((u1 & 1u) << 2u)), bi), -65504.0f, 65504.0f));
        dst[11] = half(clamp(fma(sc, float((u1 >>  1u) & 7u), bi), -65504.0f, 65504.0f));
        dst[12] = half(clamp(fma(sc, float((u1 >>  4u) & 7u), bi), -65504.0f, 65504.0f));
        dst[13] = half(clamp(fma(sc, float((u1 >>  7u) & 7u), bi), -65504.0f, 65504.0f));
        dst[14] = half(clamp(fma(sc, float((u1 >> 10u) & 7u), bi), -65504.0f, 65504.0f));
        dst[15] = half(clamp(fma(sc, float((u1 >> 13u) & 7u), bi), -65504.0f, 65504.0f));
    } else {
        dst[0]  = half(clamp(fma(sc, float((u1 >> 16u) & 7u), bi), -65504.0f, 65504.0f));
        dst[1]  = half(clamp(fma(sc, float((u1 >> 19u) & 7u), bi), -65504.0f, 65504.0f));
        dst[2]  = half(clamp(fma(sc, float((u1 >> 22u) & 7u), bi), -65504.0f, 65504.0f));
        dst[3]  = half(clamp(fma(sc, float((u1 >> 25u) & 7u), bi), -65504.0f, 65504.0f));
        dst[4]  = half(clamp(fma(sc, float((u1 >> 28u) & 7u), bi), -65504.0f, 65504.0f));
        dst[5]  = half(clamp(fma(sc, float(((u1 >> 31u) & 1u) | ((u2 & 3u) << 1u)), bi), -65504.0f, 65504.0f));
        dst[6]  = half(clamp(fma(sc, float((u2 >>  2u) & 7u), bi), -65504.0f, 65504.0f));
        dst[7]  = half(clamp(fma(sc, float((u2 >>  5u) & 7u), bi), -65504.0f, 65504.0f));
        dst[8]  = half(clamp(fma(sc, float((u2 >>  8u) & 7u), bi), -65504.0f, 65504.0f));
        dst[9]  = half(clamp(fma(sc, float((u2 >> 11u) & 7u), bi), -65504.0f, 65504.0f));
        dst[10] = half(clamp(fma(sc, float((u2 >> 14u) & 7u), bi), -65504.0f, 65504.0f));
        dst[11] = half(clamp(fma(sc, float((u2 >> 17u) & 7u), bi), -65504.0f, 65504.0f));
        dst[12] = half(clamp(fma(sc, float((u2 >> 20u) & 7u), bi), -65504.0f, 65504.0f));
        dst[13] = half(clamp(fma(sc, float((u2 >> 23u) & 7u), bi), -65504.0f, 65504.0f));
        dst[14] = half(clamp(fma(sc, float((u2 >> 26u) & 7u), bi), -65504.0f, 65504.0f));
        dst[15] = half(clamp(fma(sc, float((u2 >> 29u) & 7u), bi), -65504.0f, 65504.0f));
    }
}

template <uint BM, bool IS_W1>
Q3MOE_INLINE void moe_gemm_q3_g64_mma_impl(device const float* x_in,
                                           device const uint* packed,
                                           device const ushort* scales,
                                           device const ushort* biases,
                                           device const uint4* tiles,
                                           device const uint* grouped_tokens,
                                           device const float* grouped_weights,
                                           device float* out,
                                           constant Q3MoeExecParams& p,
                                           uint2 group,
                                           uint tid,
                                           threadgroup half* a_tile,
                                           threadgroup half* b_tile,
                                           threadgroup float* c_tile,
                                           threadgroup uint* tok_map) {
    constexpr uint BN = 64u;
    constexpr uint BK = 32u;
    constexpr uint SG_ROWS = BM / 2u;       // 32, 16, or 8
    constexpr uint MI_TILES = SG_ROWS / 8u; // 4, 2, or 1

    uint4 tile = tiles[group.y];
    uint expert_id = tile.x;
    uint row_start = tile.y;
    uint row_count = min(tile.z, BM);
    uint n_base = group.x * BN;
    uint out_dim = IS_W1 ? p.intermediate_size : p.hidden_size;
    uint in_dim = IS_W1 ? p.hidden_size : p.intermediate_size;
    if (n_base >= out_dim || row_count == 0u) {
        return;
    }

    uint sg = tid >> 5u;
    uint sg_m = sg >> 1u;
    uint sg_n = sg & 1u;

    if (tid < BM) {
        if (tid < row_count) {
            tok_map[tid] = IS_W1 ? grouped_tokens[row_start + tid] : (row_start + tid);
        } else {
            tok_map[tid] = 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 acc[MI_TILES][4];
    #pragma unroll
    for (uint mi = 0u; mi < MI_TILES; ++mi) {
        #pragma unroll
        for (uint ni = 0u; ni < 4u; ++ni) {
            acc[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    uint num_groups = in_dim / Q3_G64_GROUP_SIZE;
    ulong packed_row_u32 = ulong(num_groups) * ulong(Q3_G64_WORDS_PER_GROUP);
    ulong sb_row_stride = ulong(num_groups);
    ulong expert_packed_base = ulong(expert_id) * ulong(out_dim) * packed_row_u32;
    ulong expert_sb_base = ulong(expert_id) * ulong(out_dim) * sb_row_stride;

    uint b_row = tid >> 1u;
    uint b_seg = tid & 1u;
    uint global_n = n_base + b_row;
    bool valid_n = (global_n < out_dim);

    for (uint g = 0u; g < num_groups; ++g) {
        float sc = 0.0f;
        float bi = 0.0f;
        device const uint* wp_group = packed;
        if (valid_n) {
            ulong sb_idx = expert_sb_base + ulong(global_n) * sb_row_stride + ulong(g);
            sc = q3_bf16_to_f32(scales[sb_idx]);
            bi = q3_bf16_to_f32(biases[sb_idx]);
            wp_group = packed + expert_packed_base + ulong(global_n) * packed_row_u32 + ulong(g) * 6ul;
        }

        for (uint half_idx = 0u; half_idx < 2u; ++half_idx) {
            uint k_base = g * Q3_G64_GROUP_SIZE + half_idx * BK;

            // Load A tile [BM, 32] (128 threads, strict row guard).
            for (uint idx4 = tid; idx4 < (BM * BK) / 4u; idx4 += 128u) {
                uint lm = idx4 >> 3u;
                uint lk = (idx4 & 7u) * 4u;
                if (lm < row_count) {
                    uint src_row = tok_map[lm];
                    float4 v = *reinterpret_cast<device const float4*>(
                        x_in + ulong(src_row) * ulong(in_dim) + ulong(k_base + lk));
                    a_tile[lm * BK + lk + 0u] = half(clamp(v.x, -65504.0f, 65504.0f));
                    a_tile[lm * BK + lk + 1u] = half(clamp(v.y, -65504.0f, 65504.0f));
                    a_tile[lm * BK + lk + 2u] = half(clamp(v.z, -65504.0f, 65504.0f));
                    a_tile[lm * BK + lk + 3u] = half(clamp(v.w, -65504.0f, 65504.0f));
                } else {
                    a_tile[lm * BK + lk + 0u] = 0.0h;
                    a_tile[lm * BK + lk + 1u] = 0.0h;
                    a_tile[lm * BK + lk + 2u] = 0.0h;
                    a_tile[lm * BK + lk + 3u] = 0.0h;
                }
            }

            // Dequantize B tile [64, 32] (`16` weights/thread, 100% coalesced).
            threadgroup half* b_dst = b_tile + b_row * BK + b_seg * 16u;
            if (valid_n) {
                device const uint* wp = wp_group + ulong(half_idx) * 3ul;
                uint u0 = (b_seg == 0u) ? wp[0] : 0u;
                uint u1 = wp[1];
                uint u2 = (b_seg == 1u) ? wp[2] : 0u;
                q3_dequant16_to_tg_half(b_dst, b_seg, u0, u1, u2, sc, bi);
            } else {
                #pragma unroll
                for (uint i = 0u; i < 16u; ++i) {
                    b_dst[i] = 0.0h;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0u; kk < BK; kk += 8u) {
                simdgroup_half8x8 a_frag[MI_TILES];
                simdgroup_half8x8 b_frag[4];
                #pragma unroll
                for (uint mi = 0u; mi < MI_TILES; ++mi) {
                    simdgroup_load(a_frag[mi], a_tile + (sg_m * SG_ROWS + mi * 8u) * BK + kk, BK);
                }
                #pragma unroll
                for (uint ni = 0u; ni < 4u; ++ni) {
                    simdgroup_load(b_frag[ni], b_tile + (sg_n * 32u + ni * 8u) * BK + kk, BK, ulong2(0, 0), true);
                }
                #pragma unroll
                for (uint mi = 0u; mi < MI_TILES; ++mi) {
                    #pragma unroll
                    for (uint ni = 0u; ni < 4u; ++ni) {
                        simdgroup_multiply_accumulate(acc[mi][ni], a_frag[mi], b_frag[ni], acc[mi][ni]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    #pragma unroll
    for (uint mi = 0u; mi < MI_TILES; ++mi) {
        #pragma unroll
        for (uint ni = 0u; ni < 4u; ++ni) {
            simdgroup_store(acc[mi][ni], c_tile + (sg_m * SG_ROWS + mi * 8u) * BN + sg_n * 32u + ni * 8u, BN);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < BM * BN; idx += 128u) {
        uint lm = idx / BN;
        uint ln = idx - lm * BN;
        uint gn = n_base + ln;
        if (lm < row_count && gn < out_dim) {
            float v = c_tile[idx];
            if (IS_W1) {
                v = q3_eval_single_act(v, p.act_kind, p.clamp_scale);
            } else {
                v *= grouped_weights[row_start + lm];
            }
            out[ulong(row_start + lm) * ulong(out_dim) + ulong(gn)] = v;
        }
    }
}

kernel void moe_gemm_w1_single_q3_g64_m64(device const float* x [[buffer(0)]],
                                          device const uint* packed [[buffer(1)]],
                                          device const ushort* scales [[buffer(2)]],
                                          device const ushort* biases [[buffer(3)]],
                                          device const uint4* tiles [[buffer(4)]],
                                          device const uint* grouped_tokens [[buffer(5)]],
                                          device float* inter_out [[buffer(6)]],
                                          constant Q3MoeExecParams& p [[buffer(7)]],
                                          uint2 group [[threadgroup_position_in_grid]],
                                          uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half a_tile[64u * 32u];
    threadgroup half b_tile[64u * 32u];
    threadgroup float c_tile[64u * 64u];
    threadgroup uint tok_map[64u];
    moe_gemm_q3_g64_mma_impl<64u, true>(
        x, packed, scales, biases, tiles, grouped_tokens, nullptr, inter_out,
        p, group, tid, a_tile, b_tile, c_tile, tok_map);
}

kernel void moe_gemm_w1_single_q3_g64_m32(device const float* x [[buffer(0)]],
                                          device const uint* packed [[buffer(1)]],
                                          device const ushort* scales [[buffer(2)]],
                                          device const ushort* biases [[buffer(3)]],
                                          device const uint4* tiles [[buffer(4)]],
                                          device const uint* grouped_tokens [[buffer(5)]],
                                          device float* inter_out [[buffer(6)]],
                                          constant Q3MoeExecParams& p [[buffer(7)]],
                                          uint2 group [[threadgroup_position_in_grid]],
                                          uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half a_tile[32u * 32u];
    threadgroup half b_tile[64u * 32u];
    threadgroup float c_tile[32u * 64u];
    threadgroup uint tok_map[32u];
    moe_gemm_q3_g64_mma_impl<32u, true>(
        x, packed, scales, biases, tiles, grouped_tokens, nullptr, inter_out,
        p, group, tid, a_tile, b_tile, c_tile, tok_map);
}

kernel void moe_gemm_w1_single_q3_g64_m16(device const float* x [[buffer(0)]],
                                          device const uint* packed [[buffer(1)]],
                                          device const ushort* scales [[buffer(2)]],
                                          device const ushort* biases [[buffer(3)]],
                                          device const uint4* tiles [[buffer(4)]],
                                          device const uint* grouped_tokens [[buffer(5)]],
                                          device float* inter_out [[buffer(6)]],
                                          constant Q3MoeExecParams& p [[buffer(7)]],
                                          uint2 group [[threadgroup_position_in_grid]],
                                          uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half a_tile[16u * 32u];
    threadgroup half b_tile[64u * 32u];
    threadgroup float c_tile[16u * 64u];
    threadgroup uint tok_map[16u];
    moe_gemm_q3_g64_mma_impl<16u, true>(
        x, packed, scales, biases, tiles, grouped_tokens, nullptr, inter_out,
        p, group, tid, a_tile, b_tile, c_tile, tok_map);
}

kernel void moe_gemm_w2_q3_g64_m64(device const float* inter_in [[buffer(0)]],
                                   device const uint* packed [[buffer(1)]],
                                   device const ushort* scales [[buffer(2)]],
                                   device const ushort* biases [[buffer(3)]],
                                   device const uint4* tiles [[buffer(4)]],
                                   device const float* grouped_weights [[buffer(5)]],
                                   device float* expert_y [[buffer(6)]],
                                   constant Q3MoeExecParams& p [[buffer(7)]],
                                   uint2 group [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half a_tile[64u * 32u];
    threadgroup half b_tile[64u * 32u];
    threadgroup float c_tile[64u * 64u];
    threadgroup uint tok_map[64u];
    moe_gemm_q3_g64_mma_impl<64u, false>(
        inter_in, packed, scales, biases, tiles, nullptr, grouped_weights, expert_y,
        p, group, tid, a_tile, b_tile, c_tile, tok_map);
}

kernel void moe_gemm_w2_q3_g64_m32(device const float* inter_in [[buffer(0)]],
                                   device const uint* packed [[buffer(1)]],
                                   device const ushort* scales [[buffer(2)]],
                                   device const ushort* biases [[buffer(3)]],
                                   device const uint4* tiles [[buffer(4)]],
                                   device const float* grouped_weights [[buffer(5)]],
                                   device float* expert_y [[buffer(6)]],
                                   constant Q3MoeExecParams& p [[buffer(7)]],
                                   uint2 group [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half a_tile[32u * 32u];
    threadgroup half b_tile[64u * 32u];
    threadgroup float c_tile[32u * 64u];
    threadgroup uint tok_map[32u];
    moe_gemm_q3_g64_mma_impl<32u, false>(
        inter_in, packed, scales, biases, tiles, nullptr, grouped_weights, expert_y,
        p, group, tid, a_tile, b_tile, c_tile, tok_map);
}

kernel void moe_gemm_w2_q3_g64_m16(device const float* inter_in [[buffer(0)]],
                                   device const uint* packed [[buffer(1)]],
                                   device const ushort* scales [[buffer(2)]],
                                   device const ushort* biases [[buffer(3)]],
                                   device const uint4* tiles [[buffer(4)]],
                                   device const float* grouped_weights [[buffer(5)]],
                                   device float* expert_y [[buffer(6)]],
                                   constant Q3MoeExecParams& p [[buffer(7)]],
                                   uint2 group [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half a_tile[16u * 32u];
    threadgroup half b_tile[64u * 32u];
    threadgroup float c_tile[16u * 64u];
    threadgroup uint tok_map[16u];
    moe_gemm_q3_g64_mma_impl<16u, false>(
        inter_in, packed, scales, biases, tiles, nullptr, grouped_weights, expert_y,
        p, group, tid, a_tile, b_tile, c_tile, tok_map);
}
