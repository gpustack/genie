// Sparse Mixture-of-Experts Grouped Execution Kernels (`nn_moe_grouped.metal`):
// - Deterministic zero-atomic Sigmoid/Softmax top-k router (`moe_route_topk_f32`).
// - Decode / verify (`M = 1..=16`) zero-atomic active-expert compaction + GPU indirect
//   dispatch grid emitter (`moe_plan_indirect_gemv`) and Indirect Grouped MoE GEMV across
//   `Q4G64`, `Q5G64`, `Q6G64`, `Q8G64`, `BF16`, and `F32` with fused `SITU` / `SwiGLU`.
// - Virtual-Layer-First prefill (`T > 1`) deterministic 3-pass sort (`moe_hist_experts` ->
//   `moe_scan_and_emit_buckets` -> `moe_place_tokens`) + 3-bucket `{64, 32, 16}` GPU-indirect
//   `simdgroup_half8x8` Grouped MoE GEMM across `Q4G64`, `Q5G64`, `Q6G64`, `Q8G64`, `BF16`
//   with register-pair fused `SITU` (`frag.x = gate`, `frag.y = up`) and zero-atomic combine.

#include <metal_stdlib>

using namespace metal;

#define MOEG_INLINE inline __attribute__((always_inline))

constant uint MOEG_MAX_TOPK = 32u;
constant uint MOEG_MAX_GEMV_TOKENS = 16u;

MOEG_INLINE float moeg_bf16_to_f32(ushort bits) {
    return as_type<float>(uint(bits) << 16u);
}

MOEG_INLINE ushort moeg_f32_to_bf16(float value) {
    uint bits = as_type<uint>(value);
    if ((bits & 0x7F800000u) == 0x7F800000u) {
        return ushort((bits >> 16u) | ((bits & 0x007FFFFFu) != 0u ? 1u : 0u));
    }
    uint rounding = 0x7FFFu + ((bits >> 16u) & 1u);
    return ushort((bits + rounding) >> 16u);
}

MOEG_INLINE float moeg_tanh_clamped(float x) {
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

MOEG_INLINE float moeg_sigmoid(float x) {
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

// `act_kind == 0`: `SwiGLU`, `act_kind == 1`: softcapped `SITU(gate_softcap, up_softcap)`,
// `act_kind == 2`: `ClampedSwiGLU(limit = gate_softcap)`: `min(silu(g), limit) * clamp(u, -limit, limit)`,
// `act_kind == 3`: `PreClampedSwiGLU(limit = gate_softcap)`: `silu(min(g, limit)) * clamp(u, -limit, limit)`.
MOEG_INLINE float moeg_eval_pair(float gate,
                                 float up,
                                 uint act_kind,
                                 float gate_softcap,
                                 float up_softcap) {
    float sig = moeg_sigmoid(gate);
    if (act_kind == 0u) {
        return (gate * sig) * up;
    }
    if (act_kind == 2u) {
        float lim = gate_softcap;
        float sg = gate * sig;
        float silu_clamped = (sg > lim) ? lim : sg;
        float up_clamped = (up < -lim) ? -lim : ((up > lim) ? lim : up);
        return silu_clamped * up_clamped;
    }
    if (act_kind == 3u) {
        float lim = gate_softcap;
        float gate_clamped = (gate > lim) ? lim : gate;
        float sig_clamped = moeg_sigmoid(gate_clamped);
        float up_clamped = (up < -lim) ? -lim : ((up > lim) ? lim : up);
        return (gate_clamped * sig_clamped) * up_clamped;
    }
    float gt = moeg_tanh_clamped(gate / gate_softcap);
    float ut = moeg_tanh_clamped(up / up_softcap);
    return (gate_softcap * gt * sig) * (up_softcap * ut);
}

MOEG_INLINE float moeg_sqrt_softplus(float x) {
    float sp = (x > 20.0f) ? x : precise::log(1.0f + precise::exp(x));
    return precise::sqrt(sp);
}

template <uint SLOTS_PER_LANE>
MOEG_INLINE void moeg_apply_noaux_tc(
    thread float (&sel)[SLOTS_PER_LANE],
    uint num_e,
    uint lane,
    uint group_count,
    uint group_used_count
) {
    if (group_count <= 1u || group_used_count == 0u || group_used_count >= group_count ||
        group_count > 64u || (num_e % group_count) != 0u) {
        return;
    }
    const uint group_size = num_e / group_count;
    float gscore0 = -INFINITY;
    float gscore1 = -INFINITY;

    for (uint g = 0u; g < group_count; ++g) {
        const uint g_lo = g * group_size;
        const uint g_hi = g_lo + group_size;
        float m1 = -INFINITY;
        float m2 = -INFINITY;
        #pragma unroll
        for (uint s = 0u; s < SLOTS_PER_LANE; ++s) {
            const uint eid = s * 32u + lane;
            if (eid >= g_lo && eid < g_hi) {
                const float v = sel[s];
                if (v > m1) {
                    m2 = m1;
                    m1 = v;
                } else if (v > m2) {
                    m2 = v;
                }
            }
        }
        #pragma unroll
        for (ushort mask = 16; mask >= 1; mask >>= 1) {
            const float o1 = simd_shuffle_xor(m1, mask);
            const float o2 = simd_shuffle_xor(m2, mask);
            if (o1 > m1) {
                m2 = (m1 > o2) ? m1 : o2;
                m1 = o1;
            } else if (o1 > m2) {
                m2 = o1;
            }
        }
        const float score = m1 + ((group_size > 1u) ? m2 : 0.0f);
        if (g < 32u) {
            if (lane == g) {
                gscore0 = score;
            }
        } else if (lane == (g - 32u)) {
            gscore1 = score;
        }
    }

    ulong kept_mask = 0ul;
    for (uint pick = 0u; pick < group_used_count; ++pick) {
        const uint g0 = lane;
        const bool v0 = (g0 < group_count) && (((kept_mask >> g0) & 1ul) == 0ul);
        float best_s = v0 ? gscore0 : -INFINITY;
        uint best_g = v0 ? g0 : 0xFFFFFFFFu;
        if (group_count > 32u) {
            const uint g1 = 32u + lane;
            const bool v1 = (g1 < group_count) && (((kept_mask >> g1) & 1ul) == 0ul);
            if (v1 && (gscore1 > best_s || (gscore1 == best_s && g1 < best_g))) {
                best_s = gscore1;
                best_g = g1;
            }
        }
        #pragma unroll
        for (ushort mask = 16; mask >= 1; mask >>= 1) {
            const float os = simd_shuffle_xor(best_s, mask);
            const uint og = simd_shuffle_xor(best_g, mask);
            if (os > best_s || (os == best_s && og < best_g)) {
                best_s = os;
                best_g = og;
            }
        }
        if (best_g < group_count) {
            kept_mask |= (1ul << ulong(best_g));
        }
    }

    #pragma unroll
    for (uint s = 0u; s < SLOTS_PER_LANE; ++s) {
        const uint eid = s * 32u + lane;
        if (eid < num_e) {
            const uint g = eid / group_size;
            if (((kept_mask >> g) & 1ul) == 0ul) {
                sel[s] = -INFINITY;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 1. Deterministic Sigmoid / Softmax Top-K Router (`E <= 256`, `top_k <= 32`)
// ---------------------------------------------------------------------------

struct MoeRouterParams {
    uint num_tokens;
    uint num_experts;
    uint top_k;
    uint scoring;         // 0 = Sigmoid, 1 = Softmax, 2 = SqrtSoftplus
    uint has_bias;        // 0 = no bias, 1 = add bias[e] for selection
    uint norm_topk_prob;  // 1 = normalize winning raw probs to sum to 1 before route_scale
    float route_scale;
    uint pad0;            // noaux_tc: group_count (bits 0..15) | (group_used_count << 16)
};

// 4 simdgroups (`128` threads) per threadgroup; 1 simdgroup (`32` lanes) routes 1 token.
// Exact tie-breaking: higher selection score wins; smaller `expert_id` wins ties.
kernel void moe_route_topk_f32(device const float* logits [[buffer(0)]],
                               device const float* bias [[buffer(1)]],
                               device uint* topk_ids [[buffer(2)]],
                               device float* topk_weights [[buffer(3)]],
                               constant MoeRouterParams& p [[buffer(4)]],
                               uint group_x [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint tok = group_x * 4u + sg;
    if (tok >= p.num_tokens) {
        return;
    }

    uint num_e = p.num_experts;
    uint k_sel = p.top_k;
    device const float* row = logits + ulong(tok) * ulong(num_e);

    float prob[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float sel[8] = {
        -INFINITY, -INFINITY, -INFINITY, -INFINITY,
        -INFINITY, -INFINITY, -INFINITY, -INFINITY
    };

    if (p.scoring == 0u) {
        for (uint s = 0u; s < 8u; ++s) {
            uint eid = s * 32u + lane;
            if (eid < num_e) {
                float pr = moeg_sigmoid(row[eid]);
                prob[s] = pr;
                sel[s] = (p.has_bias != 0u) ? (pr + bias[eid]) : pr;
            }
        }
    } else if (p.scoring == 2u) {
        for (uint s = 0u; s < 8u; ++s) {
            uint eid = s * 32u + lane;
            if (eid < num_e) {
                float pr = moeg_sqrt_softplus(row[eid]);
                prob[s] = pr;
                sel[s] = (p.has_bias != 0u) ? (pr + bias[eid]) : pr;
            }
        }
    } else {
        float local_max = -INFINITY;
        for (uint s = 0u; s < 8u; ++s) {
            uint eid = s * 32u + lane;
            if (eid < num_e) {
                local_max = max(local_max, row[eid]);
            }
        }
        float max_z = simd_max(local_max);
        float local_sum = 0.0f;
        for (uint s = 0u; s < 8u; ++s) {
            uint eid = s * 32u + lane;
            if (eid < num_e) {
                float e = precise::exp(row[eid] - max_z);
                prob[s] = e;
                local_sum += e;
            }
        }
        float inv_sum = 1.0f / simd_sum(local_sum);
        for (uint s = 0u; s < 8u; ++s) {
            uint eid = s * 32u + lane;
            if (eid < num_e) {
                float pr = prob[s] * inv_sum;
                prob[s] = pr;
                sel[s] = (p.has_bias != 0u) ? (pr + bias[eid]) : pr;
            }
        }
    }

    if (p.pad0 != 0u) {
        moeg_apply_noaux_tc<8u>(sel, num_e, lane, p.pad0 & 0xFFFFu, p.pad0 >> 16u);
    }

    uint chosen_ids[MOEG_MAX_TOPK];
    float chosen_probs[MOEG_MAX_TOPK];
    float wsum = 0.0f;

    for (uint j = 0u; j < k_sel; ++j) {
        float best_val = -INFINITY;
        uint best_eid = 0xFFFFFFFFu;
        for (uint s = 0u; s < 8u; ++s) {
            uint eid = s * 32u + lane;
            if (eid < num_e) {
                float v = sel[s];
                if (v > best_val || (v == best_val && eid < best_eid)) {
                    best_val = v;
                    best_eid = eid;
                }
            }
        }

        #pragma unroll
        for (ushort mask = 16; mask >= 1; mask >>= 1) {
            float o_val = simd_shuffle_xor(best_val, mask);
            uint o_eid = simd_shuffle_xor(best_eid, mask);
            if (o_val > best_val || (o_val == best_val && o_eid < best_eid)) {
                best_val = o_val;
                best_eid = o_eid;
            }
        }

        uint win_lane = best_eid & 31u;
        uint win_slot = best_eid >> 5u;
        float lane_prob = (lane == win_lane) ? prob[win_slot] : 0.0f;
        float win_prob = simd_sum(lane_prob);
        if (lane == win_lane) {
            sel[win_slot] = -INFINITY;
        }
        chosen_ids[j] = best_eid;
        chosen_probs[j] = win_prob;
        wsum += win_prob;
    }

    float denom = (p.scoring == 2u) ? (wsum + 1.0e-20f) : max(wsum, 1.0e-20f);
    float scale = (p.norm_topk_prob != 0u) ? (p.route_scale / denom) : p.route_scale;
    ulong out_base = ulong(tok) * ulong(k_sel);
    for (uint j = lane; j < k_sel; j += 32u) {
        topk_ids[out_base + ulong(j)] = chosen_ids[j];
        topk_weights[out_base + ulong(j)] = chosen_probs[j] * scale;
    }
}

// Additive 512-expert (`256 < E <= 512`, `top_k <= 32`) deterministic router.
// 4 simdgroups (`128` threads) per threadgroup; 1 simdgroup (`32` lanes x `16` slots) routes 1 token.
kernel void moe_route_topk_e512_f32(device const float* logits [[buffer(0)]],
                                    device const float* bias [[buffer(1)]],
                                    device uint* topk_ids [[buffer(2)]],
                                    device float* topk_weights [[buffer(3)]],
                                    constant MoeRouterParams& p [[buffer(4)]],
                                    uint group_x [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]]) {
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint tok = group_x * 4u + sg;
    if (tok >= p.num_tokens) {
        return;
    }

    uint num_e = p.num_experts;
    uint k_sel = p.top_k;
    device const float* row = logits + ulong(tok) * ulong(num_e);

    float prob[16];
    float sel[16];
    for (uint s = 0u; s < 16u; ++s) {
        prob[s] = 0.0f;
        sel[s] = -INFINITY;
    }

    if (p.scoring == 0u) {
        for (uint s = 0u; s < 16u; ++s) {
            uint eid = s * 32u + lane;
            if (eid < num_e) {
                float pr = moeg_sigmoid(row[eid]);
                prob[s] = pr;
                sel[s] = (p.has_bias != 0u) ? (pr + bias[eid]) : pr;
            }
        }
    } else if (p.scoring == 2u) {
        for (uint s = 0u; s < 16u; ++s) {
            uint eid = s * 32u + lane;
            if (eid < num_e) {
                float pr = moeg_sqrt_softplus(row[eid]);
                prob[s] = pr;
                sel[s] = (p.has_bias != 0u) ? (pr + bias[eid]) : pr;
            }
        }
    } else {
        float local_max = -INFINITY;
        for (uint s = 0u; s < 16u; ++s) {
            uint eid = s * 32u + lane;
            if (eid < num_e) {
                local_max = max(local_max, row[eid]);
            }
        }
        float max_z = simd_max(local_max);
        float local_sum = 0.0f;
        for (uint s = 0u; s < 16u; ++s) {
            uint eid = s * 32u + lane;
            if (eid < num_e) {
                float e = precise::exp(row[eid] - max_z);
                prob[s] = e;
                local_sum += e;
            }
        }
        float inv_sum = 1.0f / simd_sum(local_sum);
        for (uint s = 0u; s < 16u; ++s) {
            uint eid = s * 32u + lane;
            if (eid < num_e) {
                float pr = prob[s] * inv_sum;
                prob[s] = pr;
                sel[s] = (p.has_bias != 0u) ? (pr + bias[eid]) : pr;
            }
        }
    }

    if (p.pad0 != 0u) {
        moeg_apply_noaux_tc<16u>(sel, num_e, lane, p.pad0 & 0xFFFFu, p.pad0 >> 16u);
    }

    uint chosen_ids[MOEG_MAX_TOPK];
    float chosen_probs[MOEG_MAX_TOPK];
    float wsum = 0.0f;

    for (uint j = 0u; j < k_sel; ++j) {
        float best_val = -INFINITY;
        uint best_eid = 0xFFFFFFFFu;
        for (uint s = 0u; s < 16u; ++s) {
            uint eid = s * 32u + lane;
            if (eid < num_e) {
                float v = sel[s];
                if (v > best_val || (v == best_val && eid < best_eid)) {
                    best_val = v;
                    best_eid = eid;
                }
            }
        }

        #pragma unroll
        for (ushort mask = 16; mask >= 1; mask >>= 1) {
            float o_val = simd_shuffle_xor(best_val, mask);
            uint o_eid = simd_shuffle_xor(best_eid, mask);
            if (o_val > best_val || (o_val == best_val && o_eid < best_eid)) {
                best_val = o_val;
                best_eid = o_eid;
            }
        }

        uint win_lane = best_eid & 31u;
        uint win_slot = best_eid >> 5u;
        float lane_prob = (lane == win_lane) ? prob[win_slot] : 0.0f;
        float win_prob = simd_sum(lane_prob);
        if (lane == win_lane) {
            sel[win_slot] = -INFINITY;
        }
        chosen_ids[j] = best_eid;
        chosen_probs[j] = win_prob;
        wsum += win_prob;
    }

    float denom = (p.scoring == 2u) ? (wsum + 1.0e-20f) : max(wsum, 1.0e-20f);
    float scale = (p.norm_topk_prob != 0u) ? (p.route_scale / denom) : p.route_scale;
    ulong out_base = ulong(tok) * ulong(k_sel);
    for (uint j = lane; j < k_sel; j += 32u) {
        topk_ids[out_base + ulong(j)] = chosen_ids[j];
        topk_weights[out_base + ulong(j)] = chosen_probs[j] * scale;
    }
}

// ---------------------------------------------------------------------------
// 2. Zero-Atomic GPU Planners (Decode Indirect GEMV & Prefill 3-Bucket GEMM)
// ---------------------------------------------------------------------------

struct MoePlanParams {
    uint num_tokens;
    uint num_experts;
    uint top_k;
    uint hidden_size;
    uint intermediate_size;
    uint w13_groups_x;
    uint w2_groups_x;
    uint max_tile_tokens;
};

// Single-threadgroup (`256` threads) zero-atomic planner for `M <= 16` decode/verify.
// Emits compacted `active_experts`, `expert_offsets`, `grouped_tokens`, `grouped_weights`,
// `assign_to_grouped`, and 2 `MTLDispatchThreadgroupsIndirectArguments` (`[u32; 3]` each).
kernel void moe_plan_indirect_gemv(device const uint* topk_ids [[buffer(0)]],
                                   device const float* topk_weights [[buffer(1)]],
                                   device uint* active_experts [[buffer(2)]],
                                   device uint* expert_offsets [[buffer(3)]],
                                   device uint* grouped_tokens [[buffer(4)]],
                                   device float* grouped_weights [[buffer(5)]],
                                   device uint* assign_to_grouped [[buffer(6)]],
                                   device uint* indirect_args [[buffer(7)]],
                                   constant MoePlanParams& p [[buffer(8)]],
                                   uint tid [[thread_index_in_threadgroup]]) {
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint total_assign = p.num_tokens * p.top_k;

    threadgroup uint sg_act_sums[8];
    threadgroup uint sg_cnt_sums[8];

    uint cnt = 0u;
    if (tid < p.num_experts) {
        for (uint a = 0u; a < total_assign; ++a) {
            if (topk_ids[a] == tid) {
                ++cnt;
            }
        }
    }
    uint is_act = (cnt == 0u)
        ? 0u
        : ((p.max_tile_tokens != 0u) ? ((cnt + p.max_tile_tokens - 1u) / p.max_tile_tokens) : 1u);

    uint act_pre = simd_prefix_exclusive_sum(is_act);
    uint cnt_pre = simd_prefix_exclusive_sum(cnt);
    if (lane == 31u) {
        sg_act_sums[sg] = act_pre + is_act;
        sg_cnt_sums[sg] = cnt_pre + cnt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        uint a_val = (lane < 8u) ? sg_act_sums[lane] : 0u;
        uint c_val = (lane < 8u) ? sg_cnt_sums[lane] : 0u;
        uint a_exc = simd_prefix_exclusive_sum(a_val);
        uint c_exc = simd_prefix_exclusive_sum(c_val);
        if (lane < 8u) {
            sg_act_sums[lane] = a_exc;
            sg_cnt_sums[lane] = c_exc;
        }
        if (lane == 7u) {
            uint num_active = a_exc + a_val;
            expert_offsets[num_active] = c_exc + c_val;
            // Indirect dispatch 0 (`w13 + SITU`):
            indirect_args[0] = p.w13_groups_x;
            indirect_args[1] = num_active;
            indirect_args[2] = 1u;
            // Indirect dispatch 1 (`w2`):
            indirect_args[3] = p.w2_groups_x;
            indirect_args[4] = num_active;
            indirect_args[5] = 1u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (is_act != 0u) {
        uint act_idx = sg_act_sums[sg] + act_pre;
        uint dst_off = sg_cnt_sums[sg] + cnt_pre;
        if (p.max_tile_tokens != 0u) {
            for (uint t = 0u; t < is_act; ++t) {
                active_experts[act_idx + t] = tid;
                expert_offsets[act_idx + t] = dst_off + t * p.max_tile_tokens;
            }
        } else {
            active_experts[act_idx] = tid;
            expert_offsets[act_idx] = dst_off;
        }

        uint cursor = dst_off;
        for (uint a = 0u; a < total_assign; ++a) {
            if (topk_ids[a] == tid) {
                grouped_tokens[cursor] = a / p.top_k;
                grouped_weights[cursor] = topk_weights[a];
                assign_to_grouped[a] = cursor;
                ++cursor;
            }
        }
    }
}

// Additive 512-expert (`256 < E <= 512`) single-threadgroup (`512` threads = `16` simdgroups)
// zero-atomic indirect GEMV planner for `M <= 16` decode/verify.
kernel void moe_plan_indirect_gemv_e512(device const uint* topk_ids [[buffer(0)]],
                                        device const float* topk_weights [[buffer(1)]],
                                        device uint* active_experts [[buffer(2)]],
                                        device uint* expert_offsets [[buffer(3)]],
                                        device uint* grouped_tokens [[buffer(4)]],
                                        device float* grouped_weights [[buffer(5)]],
                                        device uint* assign_to_grouped [[buffer(6)]],
                                        device uint* indirect_args [[buffer(7)]],
                                        constant MoePlanParams& p [[buffer(8)]],
                                        uint tid [[thread_index_in_threadgroup]]) {
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint total_assign = p.num_tokens * p.top_k;

    threadgroup uint sg_act_sums[16];
    threadgroup uint sg_cnt_sums[16];

    uint cnt = 0u;
    if (tid < p.num_experts) {
        for (uint a = 0u; a < total_assign; ++a) {
            if (topk_ids[a] == tid) {
                ++cnt;
            }
        }
    }
    uint is_act = (cnt == 0u)
        ? 0u
        : ((p.max_tile_tokens != 0u) ? ((cnt + p.max_tile_tokens - 1u) / p.max_tile_tokens) : 1u);

    uint act_pre = simd_prefix_exclusive_sum(is_act);
    uint cnt_pre = simd_prefix_exclusive_sum(cnt);
    if (lane == 31u) {
        sg_act_sums[sg] = act_pre + is_act;
        sg_cnt_sums[sg] = cnt_pre + cnt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        uint a_val = (lane < 16u) ? sg_act_sums[lane] : 0u;
        uint c_val = (lane < 16u) ? sg_cnt_sums[lane] : 0u;
        uint a_exc = simd_prefix_exclusive_sum(a_val);
        uint c_exc = simd_prefix_exclusive_sum(c_val);
        if (lane < 16u) {
            sg_act_sums[lane] = a_exc;
            sg_cnt_sums[lane] = c_exc;
        }
        if (lane == 15u) {
            uint num_active = a_exc + a_val;
            expert_offsets[num_active] = c_exc + c_val;
            indirect_args[0] = p.w13_groups_x;
            indirect_args[1] = num_active;
            indirect_args[2] = 1u;
            indirect_args[3] = p.w2_groups_x;
            indirect_args[4] = num_active;
            indirect_args[5] = 1u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (is_act != 0u) {
        uint act_idx = sg_act_sums[sg] + act_pre;
        uint dst_off = sg_cnt_sums[sg] + cnt_pre;
        if (p.max_tile_tokens != 0u) {
            for (uint t = 0u; t < is_act; ++t) {
                active_experts[act_idx + t] = tid;
                expert_offsets[act_idx + t] = dst_off + t * p.max_tile_tokens;
            }
        } else {
            active_experts[act_idx] = tid;
            expert_offsets[act_idx] = dst_off;
        }

        uint cursor = dst_off;
        for (uint a = 0u; a < total_assign; ++a) {
            if (topk_ids[a] == tid) {
                grouped_tokens[cursor] = a / p.top_k;
                grouped_weights[cursor] = topk_weights[a];
                assign_to_grouped[a] = cursor;
                ++cursor;
            }
        }
    }
}

struct MoeRoutePlanGemvParams {
    uint num_tokens;
    uint num_experts;
    uint top_k;
    uint scoring;         // 0 = Sigmoid, 1 = Softmax
    uint has_bias;        // 0 = no bias, 1 = add bias[e] for selection
    uint norm_topk_prob;  // 1 = normalize winning raw probs to sum to 1 before route_scale
    float route_scale;
    uint w13_groups_x;
    uint w2_groups_x;
    uint max_tile_tokens;
    uint shared_mode;     // 0 = routed only, 1 = piggyback shared, 2 = piggyback sigmoid-gated shared
    uint pad2;
};

// Fused single-threadgroup (`256` threads = `8` simdgroups) deterministic top-k router +
// zero-atomic indirect GEMV planner for `1 <= num_tokens <= 16, num_experts <= 256, top_k <= 16`.
// Stages `topk_ids` and `topk_weights` in `2 KiB` threadgroup SRAM so Phase 2 scans zero-latency
// SRAM without a device-memory barrier or second kernel launch while also writing `topk_ids` and
// `topk_weights` to device buffers for downstream consumers.
kernel void moe_route_topk_plan_indirect_gemv_f32(device const float* logits [[buffer(0)]],
                                                  device const float* bias [[buffer(1)]],
                                                  device uint* topk_ids [[buffer(2)]],
                                                  device float* topk_weights [[buffer(3)]],
                                                  device uint* active_experts [[buffer(4)]],
                                                  device uint* expert_offsets [[buffer(5)]],
                                                  device uint* grouped_tokens [[buffer(6)]],
                                                  device float* grouped_weights [[buffer(7)]],
                                                  device uint* assign_to_grouped [[buffer(8)]],
                                                  device uint* indirect_args [[buffer(9)]],
                                                  constant MoeRoutePlanGemvParams& p [[buffer(10)]],
                                                  uint tid [[thread_index_in_threadgroup]]) {
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint num_e = p.num_experts;
    uint k_sel = p.top_k;

    threadgroup uint sh_ids[16u * MOEG_MAX_TOPK];
    threadgroup float sh_weights[16u * MOEG_MAX_TOPK];
    threadgroup uint sg_act_sums[8];
    threadgroup uint sg_cnt_sums[8];

    for (uint tok = sg; tok < p.num_tokens; tok += 8u) {
        device const float* row = logits + ulong(tok) * ulong(num_e);
        const uint e0 = 0u * 32u + lane;
        const uint e1 = 1u * 32u + lane;
        const uint e2 = 2u * 32u + lane;
        const uint e3 = 3u * 32u + lane;
        const uint e4 = 4u * 32u + lane;
        const uint e5 = 5u * 32u + lane;
        const uint e6 = 6u * 32u + lane;
        const uint e7 = 7u * 32u + lane;
        float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
        float p4 = 0.0f, p5 = 0.0f, p6 = 0.0f, p7 = 0.0f;
        float s0 = -INFINITY, s1 = -INFINITY, s2 = -INFINITY, s3 = -INFINITY;
        float s4 = -INFINITY, s5 = -INFINITY, s6 = -INFINITY, s7 = -INFINITY;

        if (p.scoring == 0u) {
            if (e0 < num_e) { p0 = moeg_sigmoid(row[e0]); s0 = (p.has_bias != 0u) ? (p0 + bias[e0]) : p0; }
            if (e1 < num_e) { p1 = moeg_sigmoid(row[e1]); s1 = (p.has_bias != 0u) ? (p1 + bias[e1]) : p1; }
            if (e2 < num_e) { p2 = moeg_sigmoid(row[e2]); s2 = (p.has_bias != 0u) ? (p2 + bias[e2]) : p2; }
            if (e3 < num_e) { p3 = moeg_sigmoid(row[e3]); s3 = (p.has_bias != 0u) ? (p3 + bias[e3]) : p3; }
            if (e4 < num_e) { p4 = moeg_sigmoid(row[e4]); s4 = (p.has_bias != 0u) ? (p4 + bias[e4]) : p4; }
            if (e5 < num_e) { p5 = moeg_sigmoid(row[e5]); s5 = (p.has_bias != 0u) ? (p5 + bias[e5]) : p5; }
            if (e6 < num_e) { p6 = moeg_sigmoid(row[e6]); s6 = (p.has_bias != 0u) ? (p6 + bias[e6]) : p6; }
            if (e7 < num_e) { p7 = moeg_sigmoid(row[e7]); s7 = (p.has_bias != 0u) ? (p7 + bias[e7]) : p7; }
        } else if (p.scoring == 2u) {
            if (e0 < num_e) { p0 = moeg_sqrt_softplus(row[e0]); s0 = (p.has_bias != 0u) ? (p0 + bias[e0]) : p0; }
            if (e1 < num_e) { p1 = moeg_sqrt_softplus(row[e1]); s1 = (p.has_bias != 0u) ? (p1 + bias[e1]) : p1; }
            if (e2 < num_e) { p2 = moeg_sqrt_softplus(row[e2]); s2 = (p.has_bias != 0u) ? (p2 + bias[e2]) : p2; }
            if (e3 < num_e) { p3 = moeg_sqrt_softplus(row[e3]); s3 = (p.has_bias != 0u) ? (p3 + bias[e3]) : p3; }
            if (e4 < num_e) { p4 = moeg_sqrt_softplus(row[e4]); s4 = (p.has_bias != 0u) ? (p4 + bias[e4]) : p4; }
            if (e5 < num_e) { p5 = moeg_sqrt_softplus(row[e5]); s5 = (p.has_bias != 0u) ? (p5 + bias[e5]) : p5; }
            if (e6 < num_e) { p6 = moeg_sqrt_softplus(row[e6]); s6 = (p.has_bias != 0u) ? (p6 + bias[e6]) : p6; }
            if (e7 < num_e) { p7 = moeg_sqrt_softplus(row[e7]); s7 = (p.has_bias != 0u) ? (p7 + bias[e7]) : p7; }
        } else {
            const float r0 = (e0 < num_e) ? row[e0] : -INFINITY;
            const float r1 = (e1 < num_e) ? row[e1] : -INFINITY;
            const float r2 = (e2 < num_e) ? row[e2] : -INFINITY;
            const float r3 = (e3 < num_e) ? row[e3] : -INFINITY;
            const float r4 = (e4 < num_e) ? row[e4] : -INFINITY;
            const float r5 = (e5 < num_e) ? row[e5] : -INFINITY;
            const float r6 = (e6 < num_e) ? row[e6] : -INFINITY;
            const float r7 = (e7 < num_e) ? row[e7] : -INFINITY;
            const float max_z = simd_max(max(max(max(r0, r1), max(r2, r3)), max(max(r4, r5), max(r6, r7))));
            p0 = (e0 < num_e) ? precise::exp(r0 - max_z) : 0.0f;
            p1 = (e1 < num_e) ? precise::exp(r1 - max_z) : 0.0f;
            p2 = (e2 < num_e) ? precise::exp(r2 - max_z) : 0.0f;
            p3 = (e3 < num_e) ? precise::exp(r3 - max_z) : 0.0f;
            p4 = (e4 < num_e) ? precise::exp(r4 - max_z) : 0.0f;
            p5 = (e5 < num_e) ? precise::exp(r5 - max_z) : 0.0f;
            p6 = (e6 < num_e) ? precise::exp(r6 - max_z) : 0.0f;
            p7 = (e7 < num_e) ? precise::exp(r7 - max_z) : 0.0f;
            const float local_sum = ((((((p0 + p1) + p2) + p3) + p4) + p5) + p6) + p7;
            const float inv_sum = 1.0f / simd_sum(local_sum);
            if (e0 < num_e) { p0 *= inv_sum; s0 = (p.has_bias != 0u) ? (p0 + bias[e0]) : p0; }
            if (e1 < num_e) { p1 *= inv_sum; s1 = (p.has_bias != 0u) ? (p1 + bias[e1]) : p1; }
            if (e2 < num_e) { p2 *= inv_sum; s2 = (p.has_bias != 0u) ? (p2 + bias[e2]) : p2; }
            if (e3 < num_e) { p3 *= inv_sum; s3 = (p.has_bias != 0u) ? (p3 + bias[e3]) : p3; }
            if (e4 < num_e) { p4 *= inv_sum; s4 = (p.has_bias != 0u) ? (p4 + bias[e4]) : p4; }
            if (e5 < num_e) { p5 *= inv_sum; s5 = (p.has_bias != 0u) ? (p5 + bias[e5]) : p5; }
            if (e6 < num_e) { p6 *= inv_sum; s6 = (p.has_bias != 0u) ? (p6 + bias[e6]) : p6; }
            if (e7 < num_e) { p7 *= inv_sum; s7 = (p.has_bias != 0u) ? (p7 + bias[e7]) : p7; }
        }

        if (p.pad2 != 0u) {
            float sel[8] = { s0, s1, s2, s3, s4, s5, s6, s7 };
            moeg_apply_noaux_tc<8u>(sel, num_e, lane, p.pad2 & 0xFFFFu, p.pad2 >> 16u);
            s0 = sel[0]; s1 = sel[1]; s2 = sel[2]; s3 = sel[3];
            s4 = sel[4]; s5 = sel[5]; s6 = sel[6]; s7 = sel[7];
        }

        uint my_eid = 0u;
        float my_prob = 0.0f;
        float wsum = 0.0f;

        for (uint j = 0u; j < k_sel; ++j) {
            float best_val = s0;
            float best_prob = p0;
            uint best_eid = (e0 < num_e) ? e0 : 0xFFFFFFFFu;
            if (e1 < num_e && (s1 > best_val || (s1 == best_val && e1 < best_eid))) { best_val = s1; best_prob = p1; best_eid = e1; }
            if (e2 < num_e && (s2 > best_val || (s2 == best_val && e2 < best_eid))) { best_val = s2; best_prob = p2; best_eid = e2; }
            if (e3 < num_e && (s3 > best_val || (s3 == best_val && e3 < best_eid))) { best_val = s3; best_prob = p3; best_eid = e3; }
            if (e4 < num_e && (s4 > best_val || (s4 == best_val && e4 < best_eid))) { best_val = s4; best_prob = p4; best_eid = e4; }
            if (e5 < num_e && (s5 > best_val || (s5 == best_val && e5 < best_eid))) { best_val = s5; best_prob = p5; best_eid = e5; }
            if (e6 < num_e && (s6 > best_val || (s6 == best_val && e6 < best_eid))) { best_val = s6; best_prob = p6; best_eid = e6; }
            if (e7 < num_e && (s7 > best_val || (s7 == best_val && e7 < best_eid))) { best_val = s7; best_prob = p7; best_eid = e7; }

            #pragma unroll
            for (ushort mask = 16; mask >= 1; mask >>= 1) {
                float o_val = simd_shuffle_xor(best_val, mask);
                float o_prob = simd_shuffle_xor(best_prob, mask);
                uint o_eid = simd_shuffle_xor(best_eid, mask);
                if (o_val > best_val || (o_val == best_val && o_eid < best_eid)) {
                    best_val = o_val;
                    best_prob = o_prob;
                    best_eid = o_eid;
                }
            }
            if (best_eid == e0) { s0 = -INFINITY; }
            if (best_eid == e1) { s1 = -INFINITY; }
            if (best_eid == e2) { s2 = -INFINITY; }
            if (best_eid == e3) { s3 = -INFINITY; }
            if (best_eid == e4) { s4 = -INFINITY; }
            if (best_eid == e5) { s5 = -INFINITY; }
            if (best_eid == e6) { s6 = -INFINITY; }
            if (best_eid == e7) { s7 = -INFINITY; }
            if (lane == j) {
                my_eid = best_eid;
                my_prob = best_prob;
            }
            wsum += best_prob;
        }

        float denom = (p.scoring == 2u) ? (wsum + 1.0e-20f) : max(wsum, 1.0e-20f);
        float scale = (p.norm_topk_prob != 0u) ? (p.route_scale / denom) : p.route_scale;
        uint out_base = tok * k_sel;
        if (lane < k_sel) {
            float wt = my_prob * scale;
            sh_ids[out_base + lane] = my_eid;
            sh_weights[out_base + lane] = wt;
            topk_ids[out_base + lane] = my_eid;
            topk_weights[out_base + lane] = wt;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint total_assign = p.num_tokens * k_sel;
    uint cnt = 0u;
    if (tid < num_e) {
        uint vec_end = total_assign & ~3u;
        for (uint a = 0u; a < vec_end; a += 4u) {
            uint4 ids = *reinterpret_cast<threadgroup const uint4*>(sh_ids + a);
            cnt += uint(ids.x == tid) + uint(ids.y == tid)
                 + uint(ids.z == tid) + uint(ids.w == tid);
        }
        for (uint a = vec_end; a < total_assign; ++a) {
            if (sh_ids[a] == tid) {
                ++cnt;
            }
        }
    }
    uint is_act = (cnt == 0u)
        ? 0u
        : ((p.max_tile_tokens != 0u) ? ((cnt + p.max_tile_tokens - 1u) / p.max_tile_tokens) : 1u);

    uint act_pre = simd_prefix_exclusive_sum(is_act);
    uint cnt_pre = simd_prefix_exclusive_sum(cnt);
    if (lane == 31u) {
        sg_act_sums[sg] = act_pre + is_act;
        sg_cnt_sums[sg] = cnt_pre + cnt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        uint a_val = (lane < 8u) ? sg_act_sums[lane] : 0u;
        uint c_val = (lane < 8u) ? sg_cnt_sums[lane] : 0u;
        uint a_exc = simd_prefix_exclusive_sum(a_val);
        uint c_exc = simd_prefix_exclusive_sum(c_val);
        if (lane < 8u) {
            sg_act_sums[lane] = a_exc;
            sg_cnt_sums[lane] = c_exc;
        }
        if (lane == 7u) {
            uint num_active = a_exc + a_val;
            expert_offsets[num_active] = c_exc + c_val;
            indirect_args[0] = p.w13_groups_x;
            indirect_args[1] = num_active;
            indirect_args[2] = 1u;
            indirect_args[3] = p.w2_groups_x;
            indirect_args[4] = num_active;
            indirect_args[5] = 1u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (is_act != 0u) {
        uint act_idx = sg_act_sums[sg] + act_pre;
        uint dst_off = sg_cnt_sums[sg] + cnt_pre;
        if (p.max_tile_tokens != 0u) {
            for (uint t = 0u; t < is_act; ++t) {
                active_experts[act_idx + t] = tid;
                expert_offsets[act_idx + t] = dst_off + t * p.max_tile_tokens;
            }
        } else {
            active_experts[act_idx] = tid;
            expert_offsets[act_idx] = dst_off;
        }

        uint cursor = dst_off;
        for (uint a = 0u; a < total_assign; ++a) {
            if (sh_ids[a] == tid) {
                grouped_tokens[cursor] = a / k_sel;
                grouped_weights[cursor] = sh_weights[a];
                assign_to_grouped[a] = cursor;
                ++cursor;
            }
        }
    }
}

// Additive 512-expert (`256 < E <= 512`, `1 <= num_tokens <= 16`, `top_k <= 32`) fused
// single-threadgroup (`512` threads = `16` simdgroups) deterministic top-k router +
// zero-atomic indirect GEMV planner.
kernel void moe_route_topk_plan_indirect_gemv_e512_f32(device const float* logits [[buffer(0)]],
                                                       device const float* bias [[buffer(1)]],
                                                       device uint* topk_ids [[buffer(2)]],
                                                       device float* topk_weights [[buffer(3)]],
                                                       device uint* active_experts [[buffer(4)]],
                                                       device uint* expert_offsets [[buffer(5)]],
                                                       device uint* grouped_tokens [[buffer(6)]],
                                                       device float* grouped_weights [[buffer(7)]],
                                                       device uint* assign_to_grouped [[buffer(8)]],
                                                       device uint* indirect_args [[buffer(9)]],
                                                       constant MoeRoutePlanGemvParams& p [[buffer(10)]],
                                                       uint tid [[thread_index_in_threadgroup]]) {
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint num_e = p.num_experts;
    uint k_sel = p.top_k;

    alignas(16) threadgroup uint sh_ids[16u * MOEG_MAX_TOPK];
    threadgroup float sh_weights[16u * MOEG_MAX_TOPK];
    threadgroup uint sg_act_sums[16];
    threadgroup uint sg_cnt_sums[16];

    for (uint tok = sg; tok < p.num_tokens; tok += 16u) {
        device const float* row = logits + ulong(tok) * ulong(num_e);
        float prob[16];
        float sel[16];
        for (uint s = 0u; s < 16u; ++s) {
            prob[s] = 0.0f;
            sel[s] = -INFINITY;
        }

        if (p.scoring == 0u) {
            for (uint s = 0u; s < 16u; ++s) {
                uint eid = s * 32u + lane;
                if (eid < num_e) {
                    float pr = moeg_sigmoid(row[eid]);
                    prob[s] = pr;
                    sel[s] = (p.has_bias != 0u) ? (pr + bias[eid]) : pr;
                }
            }
        } else if (p.scoring == 2u) {
            for (uint s = 0u; s < 16u; ++s) {
                uint eid = s * 32u + lane;
                if (eid < num_e) {
                    float pr = moeg_sqrt_softplus(row[eid]);
                    prob[s] = pr;
                    sel[s] = (p.has_bias != 0u) ? (pr + bias[eid]) : pr;
                }
            }
        } else {
            float local_max = -INFINITY;
            for (uint s = 0u; s < 16u; ++s) {
                uint eid = s * 32u + lane;
                if (eid < num_e) {
                    local_max = max(local_max, row[eid]);
                }
            }
            float max_z = simd_max(local_max);
            float local_sum = 0.0f;
            for (uint s = 0u; s < 16u; ++s) {
                uint eid = s * 32u + lane;
                if (eid < num_e) {
                    float e = precise::exp(row[eid] - max_z);
                    prob[s] = e;
                    local_sum += e;
                }
            }
            float inv_sum = 1.0f / simd_sum(local_sum);
            for (uint s = 0u; s < 16u; ++s) {
                uint eid = s * 32u + lane;
                if (eid < num_e) {
                    float pr = prob[s] * inv_sum;
                    prob[s] = pr;
                    sel[s] = (p.has_bias != 0u) ? (pr + bias[eid]) : pr;
                }
            }
        }

        if (p.pad2 != 0u) {
            moeg_apply_noaux_tc<16u>(sel, num_e, lane, p.pad2 & 0xFFFFu, p.pad2 >> 16u);
        }

        uint chosen_ids[MOEG_MAX_TOPK];
        float chosen_probs[MOEG_MAX_TOPK];
        float wsum = 0.0f;

        for (uint j = 0u; j < k_sel; ++j) {
            float best_val = -INFINITY;
            uint best_eid = 0xFFFFFFFFu;
            for (uint s = 0u; s < 16u; ++s) {
                uint eid = s * 32u + lane;
                if (eid < num_e) {
                    float v = sel[s];
                    if (v > best_val || (v == best_val && eid < best_eid)) {
                        best_val = v;
                        best_eid = eid;
                    }
                }
            }

            #pragma unroll
            for (ushort mask = 16; mask >= 1; mask >>= 1) {
                float o_val = simd_shuffle_xor(best_val, mask);
                uint o_eid = simd_shuffle_xor(best_eid, mask);
                if (o_val > best_val || (o_val == best_val && o_eid < best_eid)) {
                    best_val = o_val;
                    best_eid = o_eid;
                }
            }

            uint win_lane = best_eid & 31u;
            uint win_slot = best_eid >> 5u;
            float lane_prob = (lane == win_lane) ? prob[win_slot] : 0.0f;
            float win_prob = simd_sum(lane_prob);
            if (lane == win_lane) {
                sel[win_slot] = -INFINITY;
            }
            chosen_ids[j] = best_eid;
            chosen_probs[j] = win_prob;
            wsum += win_prob;
        }

        float denom = (p.scoring == 2u) ? (wsum + 1.0e-20f) : max(wsum, 1.0e-20f);
        float scale = (p.norm_topk_prob != 0u) ? (p.route_scale / denom) : p.route_scale;
        uint out_base = tok * k_sel;
        for (uint j = lane; j < k_sel; j += 32u) {
            uint eid = chosen_ids[j];
            float wt = chosen_probs[j] * scale;
            sh_ids[out_base + j] = eid;
            sh_weights[out_base + j] = wt;
            topk_ids[out_base + j] = eid;
            topk_weights[out_base + j] = wt;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint total_assign = p.num_tokens * k_sel;
    uint cnt = 0u;
    if (tid < num_e) {
        uint vec_end = total_assign & ~3u;
        for (uint a = 0u; a < vec_end; a += 4u) {
            uint4 ids = *reinterpret_cast<threadgroup const uint4*>(sh_ids + a);
            cnt += uint(ids.x == tid) + uint(ids.y == tid)
                 + uint(ids.z == tid) + uint(ids.w == tid);
        }
        for (uint a = vec_end; a < total_assign; ++a) {
            if (sh_ids[a] == tid) {
                ++cnt;
            }
        }
    }
    uint is_act = (cnt == 0u)
        ? 0u
        : ((p.max_tile_tokens != 0u) ? ((cnt + p.max_tile_tokens - 1u) / p.max_tile_tokens) : 1u);

    uint act_pre = simd_prefix_exclusive_sum(is_act);
    uint cnt_pre = simd_prefix_exclusive_sum(cnt);
    if (lane == 31u) {
        sg_act_sums[sg] = act_pre + is_act;
        sg_cnt_sums[sg] = cnt_pre + cnt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        uint a_val = (lane < 16u) ? sg_act_sums[lane] : 0u;
        uint c_val = (lane < 16u) ? sg_cnt_sums[lane] : 0u;
        uint a_exc = simd_prefix_exclusive_sum(a_val);
        uint c_exc = simd_prefix_exclusive_sum(c_val);
        if (lane < 16u) {
            sg_act_sums[lane] = a_exc;
            sg_cnt_sums[lane] = c_exc;
        }
        if (lane == 15u) {
            uint num_active = a_exc + a_val;
            expert_offsets[num_active] = c_exc + c_val;
            indirect_args[0] = p.w13_groups_x;
            indirect_args[1] = num_active;
            indirect_args[2] = 1u;
            indirect_args[3] = p.w2_groups_x;
            indirect_args[4] = num_active;
            indirect_args[5] = 1u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (is_act != 0u) {
        uint act_idx = sg_act_sums[sg] + act_pre;
        uint dst_off = sg_cnt_sums[sg] + cnt_pre;
        if (p.max_tile_tokens != 0u) {
            for (uint t = 0u; t < is_act; ++t) {
                active_experts[act_idx + t] = tid;
                expert_offsets[act_idx + t] = dst_off + t * p.max_tile_tokens;
            }
        } else {
            active_experts[act_idx] = tid;
            expert_offsets[act_idx] = dst_off;
        }

        uint cursor = dst_off;
        for (uint a = 0u; a < total_assign; ++a) {
            if (sh_ids[a] == tid) {
                grouped_tokens[cursor] = a / k_sel;
                grouped_weights[cursor] = sh_weights[a];
                assign_to_grouped[a] = cursor;
                ++cursor;
            }
        }
    }
}

struct MoeRouteRemapPlanParams {
    uint rows;
    uint num_experts;
    uint top_k;
    uint norm_topk_prob;
    uint scoring_func;
    float routed_scaling_factor;
    uint w1_tiles_per_expert;
    uint w2_tiles_per_expert;
    uint layer_tag;
    uint pad0; // bit 0: has_bias
};

// Transactional 512-thread (16-SG, 1-lane-per-expert) register top-k router +
// GPU `expert_to_slot` lookup + indirect grouped GEMV planner (`E <= 512, M <= 16, top_k <= 32`).
// Eliminates `chosen_ids[32]` / `chosen_probs[32]` stack spills, writes `raw_topk_ids_out`,
// and atomically latches `abort_layer` (0 -> layer_tag) + zeroes indirect args on any miss.
kernel void moe_route_remap_plan_e512_f32(device const float* logits [[buffer(0)]],
                                          device const float* bias [[buffer(1)]],
                                          device const uint* expert_to_slot [[buffer(2)]],
                                          device atomic_uint* abort_layer [[buffer(3)]],
                                          device uint* raw_topk_ids_out [[buffer(4)]],
                                          device uint* remapped_slots_out [[buffer(5)]],
                                          device float* topk_probs_out [[buffer(6)]],
                                          device uint* active_experts [[buffer(7)]],
                                          device uint* expert_offsets [[buffer(8)]],
                                          device uint* grouped_tokens [[buffer(9)]],
                                          device float* grouped_weights [[buffer(10)]],
                                          device uint* w1_indirect_args [[buffer(11)]],
                                          device uint* w2_indirect_args [[buffer(12)]],
                                          constant MoeRouteRemapPlanParams& p [[buffer(13)]],
                                          uint tid [[thread_index_in_threadgroup]]) {
    if (atomic_load_explicit(abort_layer, memory_order_relaxed) != 0u
        || p.rows == 0u || p.rows > MOEG_MAX_GEMV_TOKENS
        || p.num_experts == 0u || p.num_experts > 512u
        || p.top_k == 0u || p.top_k > MOEG_MAX_TOPK || p.top_k > p.num_experts) {
        if (tid == 0u) {
            w1_indirect_args[0] = 0u;
            w1_indirect_args[1] = 0u;
            w1_indirect_args[2] = 0u;
            w2_indirect_args[0] = 0u;
            w2_indirect_args[1] = 0u;
            w2_indirect_args[2] = 0u;
        }
        return;
    }

    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint num_e = p.num_experts;
    uint k_sel = p.top_k;
    bool has_bias = (p.pad0 & 1u) != 0u;

    alignas(16) threadgroup uint sh_ids[16u * MOEG_MAX_TOPK];
    threadgroup uint sh_slots[16u * MOEG_MAX_TOPK];
    threadgroup float sh_probs[16u * MOEG_MAX_TOPK];
    threadgroup float tg_red_f[16];
    threadgroup uint tg_best_eid[16];
    threadgroup float tg_scalar_f;
    threadgroup uint tg_win_eid;
    threadgroup uint tg_miss;
    threadgroup uint sg_act_sums[16];
    threadgroup uint sg_cnt_sums[16];

    for (uint tok = 0u; tok < p.rows; ++tok) {
        device const float* row = logits + ulong(tok) * ulong(num_e);
        float z = (tid < num_e) ? row[tid] : -INFINITY;
        float prob = 0.0f;
        float sel = -INFINITY;

        if (p.scoring_func == 0u) {
            if (tid < num_e) {
                prob = moeg_sigmoid(z);
                sel = has_bias ? (prob + bias[tid]) : prob;
            }
        } else {
            float sg_max = simd_max(z);
            if (lane == 0u) {
                tg_red_f[sg] = sg_max;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float v = (lane < 16u) ? tg_red_f[lane] : -INFINITY;
                float m = simd_max(v);
                if (lane == 0u) {
                    tg_scalar_f = m;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float max_z = tg_scalar_f;
            float e = (tid < num_e) ? precise::exp(z - max_z) : 0.0f;
            float sg_sum = simd_sum(e);
            if (lane == 0u) {
                tg_red_f[sg] = sg_sum;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float v = (lane < 16u) ? tg_red_f[lane] : 0.0f;
                float s = simd_sum(v);
                if (lane == 0u) {
                    tg_scalar_f = 1.0f / s;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < num_e) {
                prob = e * tg_scalar_f;
                sel = has_bias ? (prob + bias[tid]) : prob;
            }
        }

        bool active = (tid < num_e);
        for (uint j = 0u; j < k_sel; ++j) {
            float best_val = active ? sel : -INFINITY;
            uint best_eid = active ? tid : 0xFFFFFFFFu;

            #pragma unroll
            for (ushort mask = 16; mask >= 1; mask >>= 1) {
                float o_val = simd_shuffle_xor(best_val, mask);
                uint o_eid = simd_shuffle_xor(best_eid, mask);
                if (o_val > best_val || (o_val == best_val && o_eid < best_eid)) {
                    best_val = o_val;
                    best_eid = o_eid;
                }
            }

            if (lane == 0u) {
                tg_red_f[sg] = best_val;
                tg_best_eid[sg] = best_eid;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sg == 0u) {
                float sv = (lane < 16u) ? tg_red_f[lane] : -INFINITY;
                uint se = (lane < 16u) ? tg_best_eid[lane] : 0xFFFFFFFFu;
                #pragma unroll
                for (ushort mask = 8; mask >= 1; mask >>= 1) {
                    float o_val = simd_shuffle_xor(sv, mask);
                    uint o_eid = simd_shuffle_xor(se, mask);
                    if (o_val > sv || (o_val == sv && o_eid < se)) {
                        sv = o_val;
                        se = o_eid;
                    }
                }
                if (lane == 0u) {
                    tg_win_eid = se;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint win_eid = tg_win_eid;
            if (tid == win_eid) {
                uint out_idx = tok * k_sel + j;
                sh_ids[out_idx] = win_eid;
                sh_probs[out_idx] = prob;
                active = false;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (tid == 0u) {
        tg_miss = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint tok = sg; tok < p.rows; tok += 16u) {
        uint row_base = tok * k_sel;
        float pr = (lane < k_sel) ? sh_probs[row_base + lane] : 0.0f;
        float wsum = simd_sum(pr);
        float scale = (p.norm_topk_prob != 0u)
            ? (p.routed_scaling_factor / max(wsum, 1.0e-20f))
            : p.routed_scaling_factor;
        if (lane < k_sel) {
            uint eid = sh_ids[row_base + lane];
            float wt = pr * scale;
            uint slot = expert_to_slot[eid];
            uint out_idx = row_base + lane;
            raw_topk_ids_out[out_idx] = eid;
            topk_probs_out[out_idx] = wt;
            sh_probs[out_idx] = wt;
            sh_slots[out_idx] = slot;
            if (slot == 0xFFFFFFFFu) {
                tg_miss = 1u;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tg_miss != 0u) {
        if (tid == 0u) {
            uint expected = 0u;
            while (expected == 0u
                   && !atomic_compare_exchange_weak_explicit(
                       abort_layer, &expected, p.layer_tag,
                       memory_order_relaxed, memory_order_relaxed)) {
            }
            w1_indirect_args[0] = 0u;
            w1_indirect_args[1] = 0u;
            w1_indirect_args[2] = 0u;
            w2_indirect_args[0] = 0u;
            w2_indirect_args[1] = 0u;
            w2_indirect_args[2] = 0u;
        }
        return;
    }

    uint total_assign = p.rows * k_sel;
    for (uint a = tid; a < total_assign; a += 512u) {
        remapped_slots_out[a] = sh_slots[a];
    }

    uint cnt = 0u;
    if (tid < num_e) {
        for (uint a = 0u; a < total_assign; ++a) {
            if (sh_ids[a] == tid) {
                ++cnt;
            }
        }
    }
    uint is_act = (cnt != 0u) ? 1u : 0u;

    uint act_pre = simd_prefix_exclusive_sum(is_act);
    uint cnt_pre = simd_prefix_exclusive_sum(cnt);
    if (lane == 31u) {
        sg_act_sums[sg] = act_pre + is_act;
        sg_cnt_sums[sg] = cnt_pre + cnt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        uint a_val = (lane < 16u) ? sg_act_sums[lane] : 0u;
        uint c_val = (lane < 16u) ? sg_cnt_sums[lane] : 0u;
        uint a_exc = simd_prefix_exclusive_sum(a_val);
        uint c_exc = simd_prefix_exclusive_sum(c_val);
        if (lane < 16u) {
            sg_act_sums[lane] = a_exc;
            sg_cnt_sums[lane] = c_exc;
        }
        if (lane == 15u) {
            uint num_active = a_exc + a_val;
            expert_offsets[num_active] = c_exc + c_val;
            w1_indirect_args[0] = p.w1_tiles_per_expert;
            w1_indirect_args[1] = num_active;
            w1_indirect_args[2] = 1u;
            w2_indirect_args[0] = p.w2_tiles_per_expert;
            w2_indirect_args[1] = num_active;
            w2_indirect_args[2] = 1u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (is_act != 0u) {
        uint act_idx = sg_act_sums[sg] + act_pre;
        uint dst_off = sg_cnt_sums[sg] + cnt_pre;
        active_experts[act_idx] = expert_to_slot[tid];
        expert_offsets[act_idx] = dst_off;

        uint cursor = dst_off;
        for (uint a = 0u; a < total_assign; ++a) {
            if (sh_ids[a] == tid) {
                grouped_tokens[cursor] = a / k_sel;
                grouped_weights[cursor] = sh_probs[a];
                ++cursor;
            }
        }
    }
}

// Prefill Pass 1: Deterministic per-expert token histogram (`grid = num_experts`, 128 threads/TG).
kernel void moe_hist_experts(device const uint* topk_ids [[buffer(0)]],
                             device uint* expert_counts [[buffer(1)]],
                             constant MoePlanParams& p [[buffer(2)]],
                             uint eid [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]]) {
    if (eid >= p.num_experts) {
        return;
    }
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint total_assign = p.num_tokens * p.top_k;

    threadgroup uint sg_sums[4];
    uint local_cnt = 0u;
    uint vec_end = total_assign & ~3u;
    for (uint base = tid * 4u; base < vec_end; base += 512u) {
        uint4 ids = *reinterpret_cast<device const uint4*>(topk_ids + base);
        local_cnt += uint(ids.x == eid) + uint(ids.y == eid)
                   + uint(ids.z == eid) + uint(ids.w == eid);
    }
    for (uint a = vec_end + tid; a < total_assign; a += 128u) {
        if (topk_ids[a] == eid) {
            ++local_cnt;
        }
    }
    uint s = simd_sum(local_cnt);
    if (lane == 0u) {
        sg_sums[sg] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        expert_counts[eid] = (sg_sums[0] + sg_sums[1]) + (sg_sums[2] + sg_sums[3]);
    }
}

struct MoePlan4bParams {
    uint num_tokens;
    uint num_experts;
    uint top_k;
    uint hidden_size;
    uint intermediate_size;
    uint w13_groups_x;
    uint w2_groups_x;
    uint m128_cut;
    uint m64_cut;
    uint w13_m128_groups_x;
    uint w2_m128_groups_x;
    uint pad0;
};

MOEG_INLINE uint moeg_m16_groups_x(uint pad0, uint groups_x_bn64, uint total_cols) {
    if ((pad0 & 4u) != 0u) {
        return (total_cols + 31u) >> 5u;
    }
    if ((pad0 & 1u) != 0u) {
        return (groups_x_bn64 + 1u) >> 1u;
    }
    return groups_x_bn64;
}

// When `pad0 & 8u` is set (single-dispatch chained `w13 -> w2` `_r8`), emit a strict 1D grid
// `(w13_gx * total_16, 1, 1)` into `indirect_args[6..9]` so Apple Silicon launches all `G * live`
// W13 threadgroups strictly before any `D * live` W2 threadgroups (avoiding 2D tile-block launch
// order that starts high-`y` W2 TGs concurrently with low-`y` W13 TGs).
MOEG_INLINE void moeg_emit_m16_w13_indirect(device uint* indirect_args,
                                            uint pad0,
                                            uint w13_groups_x,
                                            uint intermediate_size,
                                            uint total_16) {
    const uint gx = moeg_m16_groups_x(pad0, w13_groups_x, 2u * intermediate_size);
    if ((pad0 & 8u) != 0u) {
        indirect_args[6] = gx * total_16;
        indirect_args[7] = 1u;
        indirect_args[8] = 1u;
    } else {
        indirect_args[6] = gx;
        indirect_args[7] = total_16;
        indirect_args[8] = 1u;
    }
}

// Prefill Pass 2 (4-Bucket Metal 4 TensorOps): Single-TG (`256` threads) exclusive scan over
// `expert_counts` + `{128, 64, 32, 16}` M-tile descriptor emission. Populates `indirect_args`
// (`[0..18]` for `{64, 32, 16}`) and `indirect_args_128` (`[0..6]` for `m128` `w13` & `w2`).
kernel void moe_scan_and_emit_buckets_4b(device const uint* expert_counts [[buffer(0)]],
                                         device uint* expert_offsets [[buffer(1)]],
                                         device uint4* tiles_128 [[buffer(2)]],
                                         device uint4* tiles_64 [[buffer(3)]],
                                         device uint4* tiles_32 [[buffer(4)]],
                                         device uint4* tiles_16 [[buffer(5)]],
                                         device uint* indirect_args [[buffer(6)]],
                                         device uint* indirect_args_128 [[buffer(7)]],
                                         constant MoePlan4bParams& p [[buffer(8)]],
                                         uint tid [[thread_index_in_threadgroup]]) {
    uint sg = tid >> 5u;
    uint lane = tid & 31u;

    threadgroup uint sg_off[8];
    threadgroup uint sg_t128[8];
    threadgroup uint sg_t64[8];
    threadgroup uint sg_t32[8];
    threadgroup uint sg_t16[8];

    uint cnt = (tid < p.num_experts) ? expert_counts[tid] : 0u;
    uint n128 = 0u;
    uint n64 = 0u;
    uint n32 = 0u;
    uint n16 = 0u;
    uint rem = cnt;
    if (p.m128_cut < 128u) {
        n128 = rem / 128u;
        rem = rem % 128u;
        if (rem > p.m128_cut) {
            n128 += 1u;
            rem = 0u;
        }
    }
    if (rem >= 64u) {
        n64 += rem / 64u;
        rem = rem % 64u;
    }
    if (rem > p.m64_cut) {
        n64 += 1u;
        rem = 0u;
    } else if ((p.pad0 & 2u) != 0u) {
        n16 = (rem + 15u) >> 4u;
    } else {
        if (rem > 16u) {
            n32 = 1u;
            rem = (rem > 32u) ? (rem - 32u) : 0u;
        }
        if (rem > 0u) {
            n16 = 1u;
        }
    }

    uint off_pre = simd_prefix_exclusive_sum(cnt);
    uint t128_pre = simd_prefix_exclusive_sum(n128);
    uint t64_pre = simd_prefix_exclusive_sum(n64);
    uint t32_pre = simd_prefix_exclusive_sum(n32);
    uint t16_pre = simd_prefix_exclusive_sum(n16);
    if (lane == 31u) {
        sg_off[sg] = off_pre + cnt;
        sg_t128[sg] = t128_pre + n128;
        sg_t64[sg] = t64_pre + n64;
        sg_t32[sg] = t32_pre + n32;
        sg_t16[sg] = t16_pre + n16;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        uint v_off = (lane < 8u) ? sg_off[lane] : 0u;
        uint v_128 = (lane < 8u) ? sg_t128[lane] : 0u;
        uint v_64 = (lane < 8u) ? sg_t64[lane] : 0u;
        uint v_32 = (lane < 8u) ? sg_t32[lane] : 0u;
        uint v_16 = (lane < 8u) ? sg_t16[lane] : 0u;

        uint e_off = simd_prefix_exclusive_sum(v_off);
        uint e_128 = simd_prefix_exclusive_sum(v_128);
        uint e_64 = simd_prefix_exclusive_sum(v_64);
        uint e_32 = simd_prefix_exclusive_sum(v_32);
        uint e_16 = simd_prefix_exclusive_sum(v_16);
        if (lane < 8u) {
            sg_off[lane] = e_off;
            sg_t128[lane] = e_128;
            sg_t64[lane] = e_64;
            sg_t32[lane] = e_32;
            sg_t16[lane] = e_16;
        }
        if (lane == 7u) {
            expert_offsets[p.num_experts] = e_off + v_off;
            uint total_128 = e_128 + v_128;
            uint total_64 = e_64 + v_64;
            uint total_32 = e_32 + v_32;
            uint total_16 = e_16 + v_16;

            // w13_situ indirect dispatches (64, 32, 16):
            indirect_args[0] = p.w13_groups_x;
            indirect_args[1] = total_64;
            indirect_args[2] = 1u;

            indirect_args[3] = p.w13_groups_x;
            indirect_args[4] = total_32;
            indirect_args[5] = 1u;

            moeg_emit_m16_w13_indirect(
                indirect_args, p.pad0, p.w13_groups_x, p.intermediate_size, total_16);

            // w2 indirect dispatches (64, 32, 16):
            indirect_args[9] = p.w2_groups_x;
            indirect_args[10] = total_64;
            indirect_args[11] = 1u;

            indirect_args[12] = p.w2_groups_x;
            indirect_args[13] = total_32;
            indirect_args[14] = 1u;

            indirect_args[15] = moeg_m16_groups_x(p.pad0, p.w2_groups_x, p.hidden_size);
            indirect_args[16] = total_16;
            indirect_args[17] = 1u;

            // m128 indirect dispatches (`w13` at [0..3], `w2` at [3..6]):
            indirect_args_128[0] = p.w13_m128_groups_x;
            indirect_args_128[1] = total_128;
            indirect_args_128[2] = 1u;

            indirect_args_128[3] = p.w2_m128_groups_x;
            indirect_args_128[4] = total_128;
            indirect_args_128[5] = 1u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < p.num_experts) {
        uint row_cursor = sg_off[sg] + off_pre;
        expert_offsets[tid] = row_cursor;
        uint rem_rows = cnt;
        uint idx128 = sg_t128[sg] + t128_pre;
        uint idx64 = sg_t64[sg] + t64_pre;
        uint idx32 = sg_t32[sg] + t32_pre;
        uint idx16 = sg_t16[sg] + t16_pre;

        if (p.m128_cut < 128u) {
            while (rem_rows >= 128u) {
                tiles_128[idx128++] = uint4(tid, row_cursor, 128u, 0u);
                row_cursor += 128u;
                rem_rows -= 128u;
            }
            if (rem_rows > p.m128_cut) {
                tiles_128[idx128++] = uint4(tid, row_cursor, rem_rows, 0u);
                row_cursor += rem_rows;
                rem_rows = 0u;
            }
        }
        while (rem_rows >= 64u) {
            tiles_64[idx64++] = uint4(tid, row_cursor, 64u, 0u);
            row_cursor += 64u;
            rem_rows -= 64u;
        }
        if (rem_rows > p.m64_cut) {
            tiles_64[idx64++] = uint4(tid, row_cursor, rem_rows, 0u);
        } else if ((p.pad0 & 2u) != 0u) {
            while (rem_rows > 0u) {
                uint take = min(rem_rows, 16u);
                tiles_16[idx16++] = uint4(tid, row_cursor, take, 0u);
                row_cursor += take;
                rem_rows -= take;
            }
        } else {
            if (rem_rows > 16u) {
                uint take = min(rem_rows, 32u);
                tiles_32[idx32] = uint4(tid, row_cursor, take, 0u);
                row_cursor += take;
                rem_rows -= take;
            }
            if (rem_rows > 0u) {
                tiles_16[idx16] = uint4(tid, row_cursor, rem_rows, 0u);
            }
        }
    }
}

// Additive 512-expert (`256 < E <= 512`) 4-bucket (`{128, 64, 32, 16}`) single-TG (`512` threads)
// exclusive scan over `expert_counts` + indirect grid emitter.
kernel void moe_scan_and_emit_buckets_4b_e512(device const uint* expert_counts [[buffer(0)]],
                                              device uint* expert_offsets [[buffer(1)]],
                                              device uint4* tiles_128 [[buffer(2)]],
                                              device uint4* tiles_64 [[buffer(3)]],
                                              device uint4* tiles_32 [[buffer(4)]],
                                              device uint4* tiles_16 [[buffer(5)]],
                                              device uint* indirect_args [[buffer(6)]],
                                              device uint* indirect_args_128 [[buffer(7)]],
                                              constant MoePlan4bParams& p [[buffer(8)]],
                                              uint tid [[thread_index_in_threadgroup]]) {
    uint sg = tid >> 5u;
    uint lane = tid & 31u;

    threadgroup uint sg_off[16];
    threadgroup uint sg_t128[16];
    threadgroup uint sg_t64[16];
    threadgroup uint sg_t32[16];
    threadgroup uint sg_t16[16];

    uint cnt = (tid < p.num_experts) ? expert_counts[tid] : 0u;
    uint n128 = 0u;
    uint n64 = 0u;
    uint n32 = 0u;
    uint n16 = 0u;
    uint rem = cnt;
    if (p.m128_cut < 128u) {
        n128 = rem / 128u;
        rem = rem % 128u;
        if (rem > p.m128_cut) {
            n128 += 1u;
            rem = 0u;
        }
    }
    if (rem >= 64u) {
        n64 += rem / 64u;
        rem = rem % 64u;
    }
    if (rem > p.m64_cut) {
        n64 += 1u;
        rem = 0u;
    } else if ((p.pad0 & 2u) != 0u) {
        n16 = (rem + 15u) >> 4u;
    } else {
        if (rem > 16u) {
            n32 = 1u;
            rem = (rem > 32u) ? (rem - 32u) : 0u;
        }
        if (rem > 0u) {
            n16 = 1u;
        }
    }

    uint off_pre = simd_prefix_exclusive_sum(cnt);
    uint t128_pre = simd_prefix_exclusive_sum(n128);
    uint t64_pre = simd_prefix_exclusive_sum(n64);
    uint t32_pre = simd_prefix_exclusive_sum(n32);
    uint t16_pre = simd_prefix_exclusive_sum(n16);
    if (lane == 31u) {
        sg_off[sg] = off_pre + cnt;
        sg_t128[sg] = t128_pre + n128;
        sg_t64[sg] = t64_pre + n64;
        sg_t32[sg] = t32_pre + n32;
        sg_t16[sg] = t16_pre + n16;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        uint v_off = (lane < 16u) ? sg_off[lane] : 0u;
        uint v_128 = (lane < 16u) ? sg_t128[lane] : 0u;
        uint v_64 = (lane < 16u) ? sg_t64[lane] : 0u;
        uint v_32 = (lane < 16u) ? sg_t32[lane] : 0u;
        uint v_16 = (lane < 16u) ? sg_t16[lane] : 0u;

        uint e_off = simd_prefix_exclusive_sum(v_off);
        uint e_128 = simd_prefix_exclusive_sum(v_128);
        uint e_64 = simd_prefix_exclusive_sum(v_64);
        uint e_32 = simd_prefix_exclusive_sum(v_32);
        uint e_16 = simd_prefix_exclusive_sum(v_16);
        if (lane < 16u) {
            sg_off[lane] = e_off;
            sg_t128[lane] = e_128;
            sg_t64[lane] = e_64;
            sg_t32[lane] = e_32;
            sg_t16[lane] = e_16;
        }
        if (lane == 15u) {
            expert_offsets[p.num_experts] = e_off + v_off;
            uint total_128 = e_128 + v_128;
            uint total_64 = e_64 + v_64;
            uint total_32 = e_32 + v_32;
            uint total_16 = e_16 + v_16;

            indirect_args[0] = p.w13_groups_x;
            indirect_args[1] = total_64;
            indirect_args[2] = 1u;

            indirect_args[3] = p.w13_groups_x;
            indirect_args[4] = total_32;
            indirect_args[5] = 1u;

            moeg_emit_m16_w13_indirect(
                indirect_args, p.pad0, p.w13_groups_x, p.intermediate_size, total_16);

            indirect_args[9] = p.w2_groups_x;
            indirect_args[10] = total_64;
            indirect_args[11] = 1u;

            indirect_args[12] = p.w2_groups_x;
            indirect_args[13] = total_32;
            indirect_args[14] = 1u;

            indirect_args[15] = moeg_m16_groups_x(p.pad0, p.w2_groups_x, p.hidden_size);
            indirect_args[16] = total_16;
            indirect_args[17] = 1u;

            indirect_args_128[0] = p.w13_m128_groups_x;
            indirect_args_128[1] = total_128;
            indirect_args_128[2] = 1u;

            indirect_args_128[3] = p.w2_m128_groups_x;
            indirect_args_128[4] = total_128;
            indirect_args_128[5] = 1u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < p.num_experts) {
        uint row_cursor = sg_off[sg] + off_pre;
        expert_offsets[tid] = row_cursor;
        uint rem_rows = cnt;
        uint idx128 = sg_t128[sg] + t128_pre;
        uint idx64 = sg_t64[sg] + t64_pre;
        uint idx32 = sg_t32[sg] + t32_pre;
        uint idx16 = sg_t16[sg] + t16_pre;

        if (p.m128_cut < 128u) {
            while (rem_rows >= 128u) {
                tiles_128[idx128++] = uint4(tid, row_cursor, 128u, 0u);
                row_cursor += 128u;
                rem_rows -= 128u;
            }
            if (rem_rows > p.m128_cut) {
                tiles_128[idx128++] = uint4(tid, row_cursor, rem_rows, 0u);
                row_cursor += rem_rows;
                rem_rows = 0u;
            }
        }
        while (rem_rows >= 64u) {
            tiles_64[idx64++] = uint4(tid, row_cursor, 64u, 0u);
            row_cursor += 64u;
            rem_rows -= 64u;
        }
        if (rem_rows > p.m64_cut) {
            tiles_64[idx64++] = uint4(tid, row_cursor, rem_rows, 0u);
        } else if ((p.pad0 & 2u) != 0u) {
            while (rem_rows > 0u) {
                uint take = min(rem_rows, 16u);
                tiles_16[idx16++] = uint4(tid, row_cursor, take, 0u);
                row_cursor += take;
                rem_rows -= take;
            }
        } else {
            if (rem_rows > 16u) {
                uint take = min(rem_rows, 32u);
                tiles_32[idx32] = uint4(tid, row_cursor, take, 0u);
                row_cursor += take;
                rem_rows -= take;
            }
            if (rem_rows > 0u) {
                tiles_16[idx16] = uint4(tid, row_cursor, rem_rows, 0u);
            }
        }
    }
}

// Single-TG (`256` threads) zero-atomic deterministic 4-bucket planner for `num_tokens <= 128`
// (`num_experts <= 256`), fusing `moe_hist_experts + moe_scan_and_emit_buckets_4b + moe_place_tokens`
// into one launch with exact ascending `a` token placement.
kernel void moe_plan_tensor_4b_small(device const uint* topk_ids [[buffer(0)]],
                                     device const float* topk_weights [[buffer(1)]],
                                     device uint* expert_offsets [[buffer(2)]],
                                     device uint* grouped_tokens [[buffer(3)]],
                                     device float* grouped_weights [[buffer(4)]],
                                     device uint* assign_to_grouped [[buffer(5)]],
                                     device uint4* tiles_128 [[buffer(6)]],
                                     device uint4* tiles_64 [[buffer(7)]],
                                     device uint4* tiles_32 [[buffer(8)]],
                                     device uint4* tiles_16 [[buffer(9)]],
                                     device uint* indirect_args [[buffer(10)]],
                                     device uint* indirect_args_128 [[buffer(11)]],
                                     constant MoePlan4bParams& p [[buffer(12)]],
                                     uint tid [[thread_index_in_threadgroup]]) {
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint total_assign = p.num_tokens * p.top_k;

    threadgroup uint sg_off[8];
    threadgroup uint sg_t128[8];
    threadgroup uint sg_t64[8];
    threadgroup uint sg_t32[8];
    threadgroup uint sg_t16[8];

    uint cnt = 0u;
    if (tid < p.num_experts) {
        uint vec_end = total_assign & ~3u;
        for (uint base = 0u; base < vec_end; base += 4u) {
            uint4 ids = *reinterpret_cast<device const uint4*>(topk_ids + base);
            cnt += uint(ids.x == tid) + uint(ids.y == tid)
                 + uint(ids.z == tid) + uint(ids.w == tid);
        }
        for (uint a = vec_end; a < total_assign; ++a) {
            if (topk_ids[a] == tid) {
                ++cnt;
            }
        }
    }

    uint n128 = 0u;
    uint n64 = 0u;
    uint n32 = 0u;
    uint n16 = 0u;
    uint rem = cnt;
    if (p.m128_cut < 128u) {
        n128 = rem / 128u;
        rem = rem % 128u;
        if (rem > p.m128_cut) {
            n128 += 1u;
            rem = 0u;
        }
    }
    if (rem >= 64u) {
        n64 += rem / 64u;
        rem = rem % 64u;
    }
    if (rem > p.m64_cut) {
        n64 += 1u;
        rem = 0u;
    } else if ((p.pad0 & 2u) != 0u) {
        n16 = (rem + 15u) >> 4u;
    } else {
        if (rem > 16u) {
            n32 = 1u;
            rem = (rem > 32u) ? (rem - 32u) : 0u;
        }
        if (rem > 0u) {
            n16 = 1u;
        }
    }

    uint off_pre = simd_prefix_exclusive_sum(cnt);
    uint t128_pre = simd_prefix_exclusive_sum(n128);
    uint t64_pre = simd_prefix_exclusive_sum(n64);
    uint t32_pre = simd_prefix_exclusive_sum(n32);
    uint t16_pre = simd_prefix_exclusive_sum(n16);
    if (lane == 31u) {
        sg_off[sg] = off_pre + cnt;
        sg_t128[sg] = t128_pre + n128;
        sg_t64[sg] = t64_pre + n64;
        sg_t32[sg] = t32_pre + n32;
        sg_t16[sg] = t16_pre + n16;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        uint v_off = (lane < 8u) ? sg_off[lane] : 0u;
        uint v_128 = (lane < 8u) ? sg_t128[lane] : 0u;
        uint v_64 = (lane < 8u) ? sg_t64[lane] : 0u;
        uint v_32 = (lane < 8u) ? sg_t32[lane] : 0u;
        uint v_16 = (lane < 8u) ? sg_t16[lane] : 0u;

        uint e_off = simd_prefix_exclusive_sum(v_off);
        uint e_128 = simd_prefix_exclusive_sum(v_128);
        uint e_64 = simd_prefix_exclusive_sum(v_64);
        uint e_32 = simd_prefix_exclusive_sum(v_32);
        uint e_16 = simd_prefix_exclusive_sum(v_16);
        if (lane < 8u) {
            sg_off[lane] = e_off;
            sg_t128[lane] = e_128;
            sg_t64[lane] = e_64;
            sg_t32[lane] = e_32;
            sg_t16[lane] = e_16;
        }
        if (lane == 7u) {
            expert_offsets[p.num_experts] = e_off + v_off;
            uint total_128 = e_128 + v_128;
            uint total_64 = e_64 + v_64;
            uint total_32 = e_32 + v_32;
            uint total_16 = e_16 + v_16;

            indirect_args[0] = p.w13_groups_x;
            indirect_args[1] = total_64;
            indirect_args[2] = 1u;

            indirect_args[3] = p.w13_groups_x;
            indirect_args[4] = total_32;
            indirect_args[5] = 1u;

            moeg_emit_m16_w13_indirect(
                indirect_args, p.pad0, p.w13_groups_x, p.intermediate_size, total_16);

            indirect_args[9] = p.w2_groups_x;
            indirect_args[10] = total_64;
            indirect_args[11] = 1u;

            indirect_args[12] = p.w2_groups_x;
            indirect_args[13] = total_32;
            indirect_args[14] = 1u;

            indirect_args[15] = moeg_m16_groups_x(p.pad0, p.w2_groups_x, p.hidden_size);
            indirect_args[16] = total_16;
            indirect_args[17] = 1u;

            indirect_args_128[0] = p.w13_m128_groups_x;
            indirect_args_128[1] = total_128;
            indirect_args_128[2] = 1u;

            indirect_args_128[3] = p.w2_m128_groups_x;
            indirect_args_128[4] = total_128;
            indirect_args_128[5] = 1u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < p.num_experts) {
        uint base_off = sg_off[sg] + off_pre;
        expert_offsets[tid] = base_off;
        if (cnt > 0u) {
            uint row_cursor = base_off;
            uint rem_rows = cnt;
            uint idx128 = sg_t128[sg] + t128_pre;
            uint idx64 = sg_t64[sg] + t64_pre;
            uint idx32 = sg_t32[sg] + t32_pre;
            uint idx16 = sg_t16[sg] + t16_pre;

            if (p.m128_cut < 128u) {
                while (rem_rows >= 128u) {
                    tiles_128[idx128++] = uint4(tid, row_cursor, 128u, 0u);
                    row_cursor += 128u;
                    rem_rows -= 128u;
                }
                if (rem_rows > p.m128_cut) {
                    tiles_128[idx128++] = uint4(tid, row_cursor, rem_rows, 0u);
                    row_cursor += rem_rows;
                    rem_rows = 0u;
                }
            }
            while (rem_rows >= 64u) {
                tiles_64[idx64++] = uint4(tid, row_cursor, 64u, 0u);
                row_cursor += 64u;
                rem_rows -= 64u;
            }
            if (rem_rows > p.m64_cut) {
                tiles_64[idx64++] = uint4(tid, row_cursor, rem_rows, 0u);
            } else if ((p.pad0 & 2u) != 0u) {
                while (rem_rows > 0u) {
                    uint take = min(rem_rows, 16u);
                    tiles_16[idx16++] = uint4(tid, row_cursor, take, 0u);
                    row_cursor += take;
                    rem_rows -= take;
                }
            } else {
                if (rem_rows > 16u) {
                    uint take = min(rem_rows, 32u);
                    tiles_32[idx32] = uint4(tid, row_cursor, take, 0u);
                    row_cursor += take;
                    rem_rows -= take;
                }
                if (rem_rows > 0u) {
                    tiles_16[idx16] = uint4(tid, row_cursor, rem_rows, 0u);
                }
            }

            const bool pow2_k = (p.top_k != 0u) && ((p.top_k & (p.top_k - 1u)) == 0u);
            const uint k_shift = ctz(p.top_k);
            uint cursor = base_off;
            const uint vec_end = total_assign & ~3u;
            for (uint base = 0u; base < vec_end; base += 4u) {
                const uint4 ids = *reinterpret_cast<device const uint4*>(topk_ids + base);
                uint m = (uint(ids.x == tid) << 0u)
                       | (uint(ids.y == tid) << 1u)
                       | (uint(ids.z == tid) << 2u)
                       | (uint(ids.w == tid) << 3u);
                while (m != 0u) {
                    const uint bit = ctz(m);
                    m &= (m - 1u);
                    const uint a = base + bit;
                    grouped_tokens[cursor] = pow2_k ? (a >> k_shift) : (a / p.top_k);
                    grouped_weights[cursor] = topk_weights[a];
                    assign_to_grouped[a] = cursor;
                    ++cursor;
                }
            }
            for (uint a = vec_end; a < total_assign; ++a) {
                if (topk_ids[a] == tid) {
                    grouped_tokens[cursor] = pow2_k ? (a >> k_shift) : (a / p.top_k);
                    grouped_weights[cursor] = topk_weights[a];
                    assign_to_grouped[a] = cursor;
                    ++cursor;
                }
            }
        }
    }
}

// Additive 512-expert (`256 < E <= 512`, `num_tokens <= 128`) single-TG (`512` threads)
// zero-atomic deterministic 4-bucket planner fusing hist + scan + ascending token placement.
kernel void moe_plan_tensor_4b_small_e512(device const uint* topk_ids [[buffer(0)]],
                                          device const float* topk_weights [[buffer(1)]],
                                          device uint* expert_offsets [[buffer(2)]],
                                          device uint* grouped_tokens [[buffer(3)]],
                                          device float* grouped_weights [[buffer(4)]],
                                          device uint* assign_to_grouped [[buffer(5)]],
                                          device uint4* tiles_128 [[buffer(6)]],
                                          device uint4* tiles_64 [[buffer(7)]],
                                          device uint4* tiles_32 [[buffer(8)]],
                                          device uint4* tiles_16 [[buffer(9)]],
                                          device uint* indirect_args [[buffer(10)]],
                                          device uint* indirect_args_128 [[buffer(11)]],
                                          constant MoePlan4bParams& p [[buffer(12)]],
                                          uint tid [[thread_index_in_threadgroup]]) {
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint total_assign = p.num_tokens * p.top_k;

    threadgroup uint sg_off[16];
    threadgroup uint sg_t128[16];
    threadgroup uint sg_t64[16];
    threadgroup uint sg_t32[16];
    threadgroup uint sg_t16[16];

    uint cnt = 0u;
    if (tid < p.num_experts) {
        uint vec_end = total_assign & ~3u;
        for (uint base = 0u; base < vec_end; base += 4u) {
            uint4 ids = *reinterpret_cast<device const uint4*>(topk_ids + base);
            cnt += uint(ids.x == tid) + uint(ids.y == tid)
                 + uint(ids.z == tid) + uint(ids.w == tid);
        }
        for (uint a = vec_end; a < total_assign; ++a) {
            if (topk_ids[a] == tid) {
                ++cnt;
            }
        }
    }

    uint n128 = 0u;
    uint n64 = 0u;
    uint n32 = 0u;
    uint n16 = 0u;
    uint rem = cnt;
    if (p.m128_cut < 128u) {
        n128 = rem / 128u;
        rem = rem % 128u;
        if (rem > p.m128_cut) {
            n128 += 1u;
            rem = 0u;
        }
    }
    if (rem >= 64u) {
        n64 += rem / 64u;
        rem = rem % 64u;
    }
    if (rem > p.m64_cut) {
        n64 += 1u;
        rem = 0u;
    } else if ((p.pad0 & 2u) != 0u) {
        n16 = (rem + 15u) >> 4u;
    } else {
        if (rem > 16u) {
            n32 = 1u;
            rem = (rem > 32u) ? (rem - 32u) : 0u;
        }
        if (rem > 0u) {
            n16 = 1u;
        }
    }

    uint off_pre = simd_prefix_exclusive_sum(cnt);
    uint t128_pre = simd_prefix_exclusive_sum(n128);
    uint t64_pre = simd_prefix_exclusive_sum(n64);
    uint t32_pre = simd_prefix_exclusive_sum(n32);
    uint t16_pre = simd_prefix_exclusive_sum(n16);
    if (lane == 31u) {
        sg_off[sg] = off_pre + cnt;
        sg_t128[sg] = t128_pre + n128;
        sg_t64[sg] = t64_pre + n64;
        sg_t32[sg] = t32_pre + n32;
        sg_t16[sg] = t16_pre + n16;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        uint v_off = (lane < 16u) ? sg_off[lane] : 0u;
        uint v_128 = (lane < 16u) ? sg_t128[lane] : 0u;
        uint v_64 = (lane < 16u) ? sg_t64[lane] : 0u;
        uint v_32 = (lane < 16u) ? sg_t32[lane] : 0u;
        uint v_16 = (lane < 16u) ? sg_t16[lane] : 0u;

        uint e_off = simd_prefix_exclusive_sum(v_off);
        uint e_128 = simd_prefix_exclusive_sum(v_128);
        uint e_64 = simd_prefix_exclusive_sum(v_64);
        uint e_32 = simd_prefix_exclusive_sum(v_32);
        uint e_16 = simd_prefix_exclusive_sum(v_16);
        if (lane < 16u) {
            sg_off[lane] = e_off;
            sg_t128[lane] = e_128;
            sg_t64[lane] = e_64;
            sg_t32[lane] = e_32;
            sg_t16[lane] = e_16;
        }
        if (lane == 15u) {
            expert_offsets[p.num_experts] = e_off + v_off;
            uint total_128 = e_128 + v_128;
            uint total_64 = e_64 + v_64;
            uint total_32 = e_32 + v_32;
            uint total_16 = e_16 + v_16;

            indirect_args[0] = p.w13_groups_x;
            indirect_args[1] = total_64;
            indirect_args[2] = 1u;

            indirect_args[3] = p.w13_groups_x;
            indirect_args[4] = total_32;
            indirect_args[5] = 1u;

            moeg_emit_m16_w13_indirect(
                indirect_args, p.pad0, p.w13_groups_x, p.intermediate_size, total_16);

            indirect_args[9] = p.w2_groups_x;
            indirect_args[10] = total_64;
            indirect_args[11] = 1u;

            indirect_args[12] = p.w2_groups_x;
            indirect_args[13] = total_32;
            indirect_args[14] = 1u;

            indirect_args[15] = moeg_m16_groups_x(p.pad0, p.w2_groups_x, p.hidden_size);
            indirect_args[16] = total_16;
            indirect_args[17] = 1u;

            indirect_args_128[0] = p.w13_m128_groups_x;
            indirect_args_128[1] = total_128;
            indirect_args_128[2] = 1u;

            indirect_args_128[3] = p.w2_m128_groups_x;
            indirect_args_128[4] = total_128;
            indirect_args_128[5] = 1u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < p.num_experts) {
        uint base_off = sg_off[sg] + off_pre;
        expert_offsets[tid] = base_off;
        if (cnt > 0u) {
            uint row_cursor = base_off;
            uint rem_rows = cnt;
            uint idx128 = sg_t128[sg] + t128_pre;
            uint idx64 = sg_t64[sg] + t64_pre;
            uint idx32 = sg_t32[sg] + t32_pre;
            uint idx16 = sg_t16[sg] + t16_pre;

            if (p.m128_cut < 128u) {
                while (rem_rows >= 128u) {
                    tiles_128[idx128++] = uint4(tid, row_cursor, 128u, 0u);
                    row_cursor += 128u;
                    rem_rows -= 128u;
                }
                if (rem_rows > p.m128_cut) {
                    tiles_128[idx128++] = uint4(tid, row_cursor, rem_rows, 0u);
                    row_cursor += rem_rows;
                    rem_rows = 0u;
                }
            }
            while (rem_rows >= 64u) {
                tiles_64[idx64++] = uint4(tid, row_cursor, 64u, 0u);
                row_cursor += 64u;
                rem_rows -= 64u;
            }
            if (rem_rows > p.m64_cut) {
                tiles_64[idx64++] = uint4(tid, row_cursor, rem_rows, 0u);
            } else if ((p.pad0 & 2u) != 0u) {
                while (rem_rows > 0u) {
                    uint take = min(rem_rows, 16u);
                    tiles_16[idx16++] = uint4(tid, row_cursor, take, 0u);
                    row_cursor += take;
                    rem_rows -= take;
                }
            } else {
                if (rem_rows > 16u) {
                    uint take = min(rem_rows, 32u);
                    tiles_32[idx32] = uint4(tid, row_cursor, take, 0u);
                    row_cursor += take;
                    rem_rows -= take;
                }
                if (rem_rows > 0u) {
                    tiles_16[idx16] = uint4(tid, row_cursor, rem_rows, 0u);
                }
            }

            const bool pow2_k = (p.top_k != 0u) && ((p.top_k & (p.top_k - 1u)) == 0u);
            const uint k_shift = ctz(p.top_k);
            uint cursor = base_off;
            const uint vec_end = total_assign & ~3u;
            for (uint base = 0u; base < vec_end; base += 4u) {
                const uint4 ids = *reinterpret_cast<device const uint4*>(topk_ids + base);
                uint m = (uint(ids.x == tid) << 0u)
                       | (uint(ids.y == tid) << 1u)
                       | (uint(ids.z == tid) << 2u)
                       | (uint(ids.w == tid) << 3u);
                while (m != 0u) {
                    const uint bit = ctz(m);
                    m &= (m - 1u);
                    const uint a = base + bit;
                    grouped_tokens[cursor] = pow2_k ? (a >> k_shift) : (a / p.top_k);
                    grouped_weights[cursor] = topk_weights[a];
                    assign_to_grouped[a] = cursor;
                    ++cursor;
                }
            }
            for (uint a = vec_end; a < total_assign; ++a) {
                if (topk_ids[a] == tid) {
                    grouped_tokens[cursor] = pow2_k ? (a >> k_shift) : (a / p.top_k);
                    grouped_weights[cursor] = topk_weights[a];
                    assign_to_grouped[a] = cursor;
                    ++cursor;
                }
            }
        }
    }
}

// Prefill Pass 2: Single-TG (`256` threads) exclusive scan over `expert_counts` +
// 3-bucket `{64, 32, 16}` M-tile descriptor emission + 6 indirect dispatch grids.
kernel void moe_scan_and_emit_buckets(device const uint* expert_counts [[buffer(0)]],
                                      device uint* expert_offsets [[buffer(1)]],
                                      device uint4* tiles_64 [[buffer(2)]],
                                      device uint4* tiles_32 [[buffer(3)]],
                                      device uint4* tiles_16 [[buffer(4)]],
                                      device uint* indirect_args [[buffer(5)]],
                                      constant MoePlanParams& p [[buffer(6)]],
                                      uint tid [[thread_index_in_threadgroup]]) {
    uint sg = tid >> 5u;
    uint lane = tid & 31u;

    threadgroup uint sg_off[8];
    threadgroup uint sg_t64[8];
    threadgroup uint sg_t32[8];
    threadgroup uint sg_t16[8];

    uint cnt = (tid < p.num_experts) ? expert_counts[tid] : 0u;
    uint n64 = cnt / 64u;
    uint rem = cnt % 64u;
    uint n32 = 0u;
    uint n16 = 0u;
    if (rem > 48u) {
        n64 += 1u;
    } else {
        if (rem > 16u) {
            n32 = 1u;
            rem = (rem > 32u) ? (rem - 32u) : 0u;
        }
        if (rem > 0u) {
            n16 = 1u;
        }
    }

    uint off_pre = simd_prefix_exclusive_sum(cnt);
    uint t64_pre = simd_prefix_exclusive_sum(n64);
    uint t32_pre = simd_prefix_exclusive_sum(n32);
    uint t16_pre = simd_prefix_exclusive_sum(n16);
    if (lane == 31u) {
        sg_off[sg] = off_pre + cnt;
        sg_t64[sg] = t64_pre + n64;
        sg_t32[sg] = t32_pre + n32;
        sg_t16[sg] = t16_pre + n16;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        uint v_off = (lane < 8u) ? sg_off[lane] : 0u;
        uint v_64 = (lane < 8u) ? sg_t64[lane] : 0u;
        uint v_32 = (lane < 8u) ? sg_t32[lane] : 0u;
        uint v_16 = (lane < 8u) ? sg_t16[lane] : 0u;

        uint e_off = simd_prefix_exclusive_sum(v_off);
        uint e_64 = simd_prefix_exclusive_sum(v_64);
        uint e_32 = simd_prefix_exclusive_sum(v_32);
        uint e_16 = simd_prefix_exclusive_sum(v_16);
        if (lane < 8u) {
            sg_off[lane] = e_off;
            sg_t64[lane] = e_64;
            sg_t32[lane] = e_32;
            sg_t16[lane] = e_16;
        }
        if (lane == 7u) {
            expert_offsets[p.num_experts] = e_off + v_off;
            uint total_64 = e_64 + v_64;
            uint total_32 = e_32 + v_32;
            uint total_16 = e_16 + v_16;

            // w13_situ indirect dispatches (64, 32, 16):
            indirect_args[0] = p.w13_groups_x;
            indirect_args[1] = total_64;
            indirect_args[2] = 1u;

            indirect_args[3] = p.w13_groups_x;
            indirect_args[4] = total_32;
            indirect_args[5] = 1u;

            indirect_args[6] = p.w13_groups_x;
            indirect_args[7] = total_16;
            indirect_args[8] = 1u;

            // w2 indirect dispatches (64, 32, 16):
            indirect_args[9] = p.w2_groups_x;
            indirect_args[10] = total_64;
            indirect_args[11] = 1u;

            indirect_args[12] = p.w2_groups_x;
            indirect_args[13] = total_32;
            indirect_args[14] = 1u;

            indirect_args[15] = p.w2_groups_x;
            indirect_args[16] = total_16;
            indirect_args[17] = 1u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < p.num_experts) {
        uint row_cursor = sg_off[sg] + off_pre;
        expert_offsets[tid] = row_cursor;
        uint rem_rows = cnt;
        uint idx64 = sg_t64[sg] + t64_pre;
        uint idx32 = sg_t32[sg] + t32_pre;
        uint idx16 = sg_t16[sg] + t16_pre;

        while (rem_rows >= 64u) {
            tiles_64[idx64++] = uint4(tid, row_cursor, 64u, 0u);
            row_cursor += 64u;
            rem_rows -= 64u;
        }
        if (rem_rows > 48u) {
            tiles_64[idx64] = uint4(tid, row_cursor, rem_rows, 0u);
        } else {
            if (rem_rows > 16u) {
                uint take = min(rem_rows, 32u);
                tiles_32[idx32] = uint4(tid, row_cursor, take, 0u);
                row_cursor += take;
                rem_rows -= take;
            }
            if (rem_rows > 0u) {
                tiles_16[idx16] = uint4(tid, row_cursor, rem_rows, 0u);
            }
        }
    }
}

// Additive 512-expert (`256 < E <= 512`) 3-bucket (`{64, 32, 16}`) single-TG (`512` threads)
// exclusive scan over `expert_counts` + 6 indirect dispatch grids.
kernel void moe_scan_and_emit_buckets_e512(device const uint* expert_counts [[buffer(0)]],
                                           device uint* expert_offsets [[buffer(1)]],
                                           device uint4* tiles_64 [[buffer(2)]],
                                           device uint4* tiles_32 [[buffer(3)]],
                                           device uint4* tiles_16 [[buffer(4)]],
                                           device uint* indirect_args [[buffer(5)]],
                                           constant MoePlanParams& p [[buffer(6)]],
                                           uint tid [[thread_index_in_threadgroup]]) {
    uint sg = tid >> 5u;
    uint lane = tid & 31u;

    threadgroup uint sg_off[16];
    threadgroup uint sg_t64[16];
    threadgroup uint sg_t32[16];
    threadgroup uint sg_t16[16];

    uint cnt = (tid < p.num_experts) ? expert_counts[tid] : 0u;
    uint n64 = cnt / 64u;
    uint rem = cnt % 64u;
    uint n32 = 0u;
    uint n16 = 0u;
    if (rem > 48u) {
        n64 += 1u;
    } else {
        if (rem > 16u) {
            n32 = 1u;
            rem = (rem > 32u) ? (rem - 32u) : 0u;
        }
        if (rem > 0u) {
            n16 = 1u;
        }
    }

    uint off_pre = simd_prefix_exclusive_sum(cnt);
    uint t64_pre = simd_prefix_exclusive_sum(n64);
    uint t32_pre = simd_prefix_exclusive_sum(n32);
    uint t16_pre = simd_prefix_exclusive_sum(n16);
    if (lane == 31u) {
        sg_off[sg] = off_pre + cnt;
        sg_t64[sg] = t64_pre + n64;
        sg_t32[sg] = t32_pre + n32;
        sg_t16[sg] = t16_pre + n16;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        uint v_off = (lane < 16u) ? sg_off[lane] : 0u;
        uint v_64 = (lane < 16u) ? sg_t64[lane] : 0u;
        uint v_32 = (lane < 16u) ? sg_t32[lane] : 0u;
        uint v_16 = (lane < 16u) ? sg_t16[lane] : 0u;

        uint e_off = simd_prefix_exclusive_sum(v_off);
        uint e_64 = simd_prefix_exclusive_sum(v_64);
        uint e_32 = simd_prefix_exclusive_sum(v_32);
        uint e_16 = simd_prefix_exclusive_sum(v_16);
        if (lane < 16u) {
            sg_off[lane] = e_off;
            sg_t64[lane] = e_64;
            sg_t32[lane] = e_32;
            sg_t16[lane] = e_16;
        }
        if (lane == 15u) {
            expert_offsets[p.num_experts] = e_off + v_off;
            uint total_64 = e_64 + v_64;
            uint total_32 = e_32 + v_32;
            uint total_16 = e_16 + v_16;

            indirect_args[0] = p.w13_groups_x;
            indirect_args[1] = total_64;
            indirect_args[2] = 1u;

            indirect_args[3] = p.w13_groups_x;
            indirect_args[4] = total_32;
            indirect_args[5] = 1u;

            indirect_args[6] = p.w13_groups_x;
            indirect_args[7] = total_16;
            indirect_args[8] = 1u;

            indirect_args[9] = p.w2_groups_x;
            indirect_args[10] = total_64;
            indirect_args[11] = 1u;

            indirect_args[12] = p.w2_groups_x;
            indirect_args[13] = total_32;
            indirect_args[14] = 1u;

            indirect_args[15] = p.w2_groups_x;
            indirect_args[16] = total_16;
            indirect_args[17] = 1u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < p.num_experts) {
        uint row_cursor = sg_off[sg] + off_pre;
        expert_offsets[tid] = row_cursor;
        uint rem_rows = cnt;
        uint idx64 = sg_t64[sg] + t64_pre;
        uint idx32 = sg_t32[sg] + t32_pre;
        uint idx16 = sg_t16[sg] + t16_pre;

        while (rem_rows >= 64u) {
            tiles_64[idx64++] = uint4(tid, row_cursor, 64u, 0u);
            row_cursor += 64u;
            rem_rows -= 64u;
        }
        if (rem_rows > 48u) {
            tiles_64[idx64] = uint4(tid, row_cursor, rem_rows, 0u);
        } else {
            if (rem_rows > 16u) {
                uint take = min(rem_rows, 32u);
                tiles_32[idx32] = uint4(tid, row_cursor, take, 0u);
                row_cursor += take;
                rem_rows -= take;
            }
            if (rem_rows > 0u) {
                tiles_16[idx16] = uint4(tid, row_cursor, rem_rows, 0u);
            }
        }
    }
}

// Prefill Pass 3: Deterministic zero-atomic token placement (`grid = num_experts`, 128 threads/TG).
// Walks `topk_ids` in chunks of 128 in exact ascending `a` order using intra-TG prefix scans.
kernel void moe_place_tokens(device const uint* topk_ids [[buffer(0)]],
                             device const float* topk_weights [[buffer(1)]],
                             device const uint* expert_offsets [[buffer(2)]],
                             device uint* grouped_tokens [[buffer(3)]],
                             device float* grouped_weights [[buffer(4)]],
                             device uint* assign_to_grouped [[buffer(5)]],
                             constant MoePlanParams& p [[buffer(6)]],
                             uint eid [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint threads [[threads_per_threadgroup]]) {
    if (eid >= p.num_experts) {
        return;
    }
    uint start = expert_offsets[eid];
    uint end = expert_offsets[eid + 1u];
    if (start == end) {
        return;
    }

    uint total_assign = p.num_tokens * p.top_k;
    const bool pow2_k = (p.top_k != 0u) && ((p.top_k & (p.top_k - 1u)) == 0u);
    const uint k_shift = ctz(p.top_k);
    // Fast single-simdgroup (`threads == 32`) path: zero `threadgroup_barrier`s,
    // zero shared memory, 128-assignment `uint4` coalesced scans preserving exact ascending `a` order.
    if (threads == 32u) {
        uint cursor = start;
        uint vec_end = total_assign & ~127u;
        for (uint base = 0u; base < vec_end; base += 128u) {
            uint a0 = base + tid * 4u;
            uint4 ids = *reinterpret_cast<device const uint4*>(topk_ids + a0);
            uint h0 = uint(ids.x == eid);
            uint h1 = uint(ids.y == eid);
            uint h2 = uint(ids.z == eid);
            uint h3 = uint(ids.w == eid);
            uint hit_cnt = (h0 + h1) + (h2 + h3);
            uint pre = simd_prefix_exclusive_sum(hit_cnt);
            if (hit_cnt != 0u) {
                uint dst = cursor + pre;
                if (h0 != 0u) {
                    grouped_tokens[dst] = pow2_k ? (a0 >> k_shift) : (a0 / p.top_k);
                    grouped_weights[dst] = topk_weights[a0];
                    assign_to_grouped[a0] = dst++;
                }
                if (h1 != 0u) {
                    uint a1 = a0 + 1u;
                    grouped_tokens[dst] = pow2_k ? (a1 >> k_shift) : (a1 / p.top_k);
                    grouped_weights[dst] = topk_weights[a1];
                    assign_to_grouped[a1] = dst++;
                }
                if (h2 != 0u) {
                    uint a2 = a0 + 2u;
                    grouped_tokens[dst] = pow2_k ? (a2 >> k_shift) : (a2 / p.top_k);
                    grouped_weights[dst] = topk_weights[a2];
                    assign_to_grouped[a2] = dst++;
                }
                if (h3 != 0u) {
                    uint a3 = a0 + 3u;
                    grouped_tokens[dst] = pow2_k ? (a3 >> k_shift) : (a3 / p.top_k);
                    grouped_weights[dst] = topk_weights[a3];
                    assign_to_grouped[a3] = dst;
                }
            }
            cursor += simd_broadcast(pre + hit_cnt, 31u);
        }
        for (uint base = vec_end; base < total_assign; base += 32u) {
            uint a = base + tid;
            uint hit = (a < total_assign && topk_ids[a] == eid) ? 1u : 0u;
            uint pre = simd_prefix_exclusive_sum(hit);
            if (hit != 0u) {
                uint dst = cursor + pre;
                grouped_tokens[dst] = pow2_k ? (a >> k_shift) : (a / p.top_k);
                grouped_weights[dst] = topk_weights[a];
                assign_to_grouped[a] = dst;
            }
            cursor += simd_broadcast(pre + hit, 31u);
        }
        return;
    }

    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    threadgroup uint sg_match[4];
    threadgroup uint shared_cursor;

    if (tid == 0u) {
        shared_cursor = start;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint base = 0u; base < total_assign; base += 128u) {
        uint a = base + tid;
        uint hit = (a < total_assign && topk_ids[a] == eid) ? 1u : 0u;
        uint pre = simd_prefix_exclusive_sum(hit);
        if (lane == 31u) {
            sg_match[sg] = pre + hit;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint chunk_base = shared_cursor;
        if (sg == 0u) {
            uint v = (lane < 4u) ? sg_match[lane] : 0u;
            uint exc = simd_prefix_exclusive_sum(v);
            if (lane < 4u) {
                sg_match[lane] = exc;
            }
            if (lane == 3u) {
                shared_cursor = chunk_base + exc + v;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (hit != 0u) {
            uint dst = chunk_base + sg_match[sg] + pre;
            grouped_tokens[dst] = a / p.top_k;
            grouped_weights[dst] = topk_weights[a];
            assign_to_grouped[a] = dst;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Saturated `FP32 -> FP16` (`[-65504, 65504]`) activation converter for Grouped GEMM.
kernel void moe_f32_to_f16_sat(device const float* x [[buffer(0)]],
                               device half* x_half [[buffer(1)]],
                               constant uint& count [[buffer(2)]],
                               uint tid [[thread_position_in_grid]]) {
    uint base = tid * 4u;
    if (base >= count) {
        return;
    }
    if (base + 3u < count) {
        float4 v = *reinterpret_cast<device const packed_float4*>(x + base);
        *reinterpret_cast<device packed_half4*>(x_half + base) =
            half4(clamp(v, float4(-65504.0f), float4(65504.0f)));
    } else {
        for (uint i = 0u; i < 4u && (base + i) < count; ++i) {
            x_half[base + i] = half(clamp(x[base + i], -65504.0f, 65504.0f));
        }
    }
}

struct MoeCombineParams {
    uint num_tokens;
    uint hidden_size;
    uint top_k;
    uint use_vec4;
};

// Zero-atomic deterministic top-k expert sum (`out[tok, d] = sum_{j=0..top_k-1} expert_y[gp, d]`).
// When `p.use_vec4 != 0` (`hidden_size % 4 == 0`), `gid.x` indexes `float4` vectors (`d4 = 0..hidden_size/4`).
kernel void moe_combine_topk_f32(device const float* expert_y [[buffer(0)]],
                                 device const uint* assign_to_grouped [[buffer(1)]],
                                 device float* out [[buffer(2)]],
                                 constant MoeCombineParams& p [[buffer(3)]],
                                 uint2 gid [[thread_position_in_grid]]) {
    uint tok = gid.y;
    if (tok >= p.num_tokens) {
        return;
    }
    ulong a_base = ulong(tok) * ulong(p.top_k);
    if (p.use_vec4 != 0u) {
        uint d4 = gid.x;
        uint d4_total = p.hidden_size >> 2u;
        if (d4 >= d4_total) {
            return;
        }
        device const float4* ey4 = reinterpret_cast<device const float4*>(expert_y);
        device float4* out4 = reinterpret_cast<device float4*>(out);
        if (p.top_k == 8u) {
            const uint4 gp03 = *reinterpret_cast<device const uint4*>(assign_to_grouped + a_base);
            const uint4 gp47 = *reinterpret_cast<device const uint4*>(assign_to_grouped + a_base + 4ul);
            const ulong stride4 = ulong(d4_total);
            const ulong col4 = ulong(d4);
            const float4 v0 = ey4[ulong(gp03.x) * stride4 + col4];
            const float4 v1 = ey4[ulong(gp03.y) * stride4 + col4];
            const float4 v2 = ey4[ulong(gp03.z) * stride4 + col4];
            const float4 v3 = ey4[ulong(gp03.w) * stride4 + col4];
            const float4 v4 = ey4[ulong(gp47.x) * stride4 + col4];
            const float4 v5 = ey4[ulong(gp47.y) * stride4 + col4];
            const float4 v6 = ey4[ulong(gp47.z) * stride4 + col4];
            const float4 v7 = ey4[ulong(gp47.w) * stride4 + col4];
            out4[ulong(tok) * stride4 + col4] =
                (((((((v0 + v1) + v2) + v3) + v4) + v5) + v6) + v7);
            return;
        }
        if (p.top_k == 4u) {
            const uint4 gp03 = *reinterpret_cast<device const uint4*>(assign_to_grouped + a_base);
            const ulong stride4 = ulong(d4_total);
            const ulong col4 = ulong(d4);
            const float4 v0 = ey4[ulong(gp03.x) * stride4 + col4];
            const float4 v1 = ey4[ulong(gp03.y) * stride4 + col4];
            const float4 v2 = ey4[ulong(gp03.z) * stride4 + col4];
            const float4 v3 = ey4[ulong(gp03.w) * stride4 + col4];
            out4[ulong(tok) * stride4 + col4] = (((v0 + v1) + v2) + v3);
            return;
        }
        if (p.top_k == 16u) {
            const ulong stride4 = ulong(d4_total);
            const ulong col4 = ulong(d4);
            float4 sum4 = float4(0.0f);
            #pragma unroll
            for (uint q = 0u; q < 4u; ++q) {
                const uint4 gp = *reinterpret_cast<device const uint4*>(assign_to_grouped + a_base + ulong(q * 4u));
                sum4 = (((sum4 + ey4[ulong(gp.x) * stride4 + col4])
                        + ey4[ulong(gp.y) * stride4 + col4])
                        + ey4[ulong(gp.z) * stride4 + col4])
                        + ey4[ulong(gp.w) * stride4 + col4];
            }
            out4[ulong(tok) * stride4 + col4] = sum4;
            return;
        }
        float4 sum4 = float4(0.0f);
        for (uint j = 0u; j < p.top_k; ++j) {
            uint gp = assign_to_grouped[a_base + ulong(j)];
            sum4 += ey4[ulong(gp) * ulong(d4_total) + ulong(d4)];
        }
        out4[ulong(tok) * ulong(d4_total) + ulong(d4)] = sum4;
        return;
    }
    uint d = gid.x;
    if (d >= p.hidden_size) {
        return;
    }
    float sum = 0.0f;
    for (uint j = 0u; j < p.top_k; ++j) {
        uint gp = assign_to_grouped[a_base + ulong(j)];
        sum += expert_y[ulong(gp) * ulong(p.hidden_size) + ulong(d)];
    }
    out[ulong(tok) * ulong(p.hidden_size) + ulong(d)] = sum;
}

// Half-bandwidth BF16 `expert_y` top-k combine (`2x` less scattered DRAM traffic than FP32,
// exact left-to-right FP32 accumulation).
kernel void moe_combine_topk_bf16(device const ushort* expert_y_bf16 [[buffer(0)]],
                                  device const uint* assign_to_grouped [[buffer(1)]],
                                  device float* out [[buffer(2)]],
                                  constant MoeCombineParams& p [[buffer(3)]],
                                  uint2 gid [[thread_position_in_grid]]) {
    uint tok = gid.y;
    if (tok >= p.num_tokens) {
        return;
    }
    ulong a_base = ulong(tok) * ulong(p.top_k);
    if (p.use_vec4 != 0u) {
        uint d4 = gid.x;
        uint d4_total = p.hidden_size >> 2u;
        if (d4 >= d4_total) {
            return;
        }
        device const ushort4* ey4 = reinterpret_cast<device const ushort4*>(expert_y_bf16);
        device float4* out4 = reinterpret_cast<device float4*>(out);
        if (p.top_k == 8u) {
            const uint4 gp03 = *reinterpret_cast<device const uint4*>(assign_to_grouped + a_base);
            const uint4 gp47 = *reinterpret_cast<device const uint4*>(assign_to_grouped + a_base + 4ul);
            const ulong stride4 = ulong(d4_total);
            const ulong col4 = ulong(d4);
            const float4 v0 = as_type<float4>(uint4(ey4[ulong(gp03.x) * stride4 + col4]) << 16u);
            const float4 v1 = as_type<float4>(uint4(ey4[ulong(gp03.y) * stride4 + col4]) << 16u);
            const float4 v2 = as_type<float4>(uint4(ey4[ulong(gp03.z) * stride4 + col4]) << 16u);
            const float4 v3 = as_type<float4>(uint4(ey4[ulong(gp03.w) * stride4 + col4]) << 16u);
            const float4 v4 = as_type<float4>(uint4(ey4[ulong(gp47.x) * stride4 + col4]) << 16u);
            const float4 v5 = as_type<float4>(uint4(ey4[ulong(gp47.y) * stride4 + col4]) << 16u);
            const float4 v6 = as_type<float4>(uint4(ey4[ulong(gp47.z) * stride4 + col4]) << 16u);
            const float4 v7 = as_type<float4>(uint4(ey4[ulong(gp47.w) * stride4 + col4]) << 16u);
            out4[ulong(tok) * stride4 + col4] =
                (((((((v0 + v1) + v2) + v3) + v4) + v5) + v6) + v7);
            return;
        }
        if (p.top_k == 4u) {
            const uint4 gp03 = *reinterpret_cast<device const uint4*>(assign_to_grouped + a_base);
            const ulong stride4 = ulong(d4_total);
            const ulong col4 = ulong(d4);
            const float4 v0 = as_type<float4>(uint4(ey4[ulong(gp03.x) * stride4 + col4]) << 16u);
            const float4 v1 = as_type<float4>(uint4(ey4[ulong(gp03.y) * stride4 + col4]) << 16u);
            const float4 v2 = as_type<float4>(uint4(ey4[ulong(gp03.z) * stride4 + col4]) << 16u);
            const float4 v3 = as_type<float4>(uint4(ey4[ulong(gp03.w) * stride4 + col4]) << 16u);
            out4[ulong(tok) * stride4 + col4] = (((v0 + v1) + v2) + v3);
            return;
        }
        if (p.top_k == 16u) {
            const ulong stride4 = ulong(d4_total);
            const ulong col4 = ulong(d4);
            float4 sum4 = float4(0.0f);
            #pragma unroll
            for (uint q = 0u; q < 4u; ++q) {
                const uint4 gp = *reinterpret_cast<device const uint4*>(assign_to_grouped + a_base + ulong(q * 4u));
                const float4 v0 = as_type<float4>(uint4(ey4[ulong(gp.x) * stride4 + col4]) << 16u);
                const float4 v1 = as_type<float4>(uint4(ey4[ulong(gp.y) * stride4 + col4]) << 16u);
                const float4 v2 = as_type<float4>(uint4(ey4[ulong(gp.z) * stride4 + col4]) << 16u);
                const float4 v3 = as_type<float4>(uint4(ey4[ulong(gp.w) * stride4 + col4]) << 16u);
                sum4 = (((sum4 + v0) + v1) + v2) + v3;
            }
            out4[ulong(tok) * stride4 + col4] = sum4;
            return;
        }
        float4 sum4 = float4(0.0f);
        for (uint j = 0u; j < p.top_k; ++j) {
            uint gp = assign_to_grouped[a_base + ulong(j)];
            sum4 += as_type<float4>(uint4(ey4[ulong(gp) * ulong(d4_total) + ulong(d4)]) << 16u);
        }
        out4[ulong(tok) * ulong(d4_total) + ulong(d4)] = sum4;
        return;
    }
    uint d = gid.x;
    if (d >= p.hidden_size) {
        return;
    }
    float sum = 0.0f;
    for (uint j = 0u; j < p.top_k; ++j) {
        uint gp = assign_to_grouped[a_base + ulong(j)];
        sum += moeg_bf16_to_f32(expert_y_bf16[ulong(gp) * ulong(p.hidden_size) + ulong(d)]);
    }
    out[ulong(tok) * ulong(p.hidden_size) + ulong(d)] = sum;
}

kernel void moe_combine_topk_f32_add(device const float* expert_y [[buffer(0)]],
                                     device const uint* assign_to_grouped [[buffer(1)]],
                                     device float* residual [[buffer(2)]],
                                     constant MoeCombineParams& p [[buffer(3)]],
                                     uint2 gid [[thread_position_in_grid]]) {
    uint tok = gid.y;
    if (tok >= p.num_tokens) {
        return;
    }
    ulong a_base = ulong(tok) * ulong(p.top_k);
    if (p.use_vec4 != 0u) {
        uint d4 = gid.x;
        uint d4_total = p.hidden_size >> 2u;
        if (d4 >= d4_total) {
            return;
        }
        device const float4* ey4 = reinterpret_cast<device const float4*>(expert_y);
        device float4* out4 = reinterpret_cast<device float4*>(residual);
        const ulong stride4 = ulong(d4_total);
        const ulong col4 = ulong(d4);
        float4 sum4 = float4(0.0f);
        for (uint j = 0u; j < p.top_k; ++j) {
            uint gp = assign_to_grouped[a_base + ulong(j)];
            sum4 += ey4[ulong(gp) * stride4 + col4];
        }
        out4[ulong(tok) * stride4 + col4] += sum4;
        return;
    }
    uint d = gid.x;
    if (d >= p.hidden_size) {
        return;
    }
    float sum = 0.0f;
    for (uint j = 0u; j < p.top_k; ++j) {
        uint gp = assign_to_grouped[a_base + ulong(j)];
        sum += expert_y[ulong(gp) * ulong(p.hidden_size) + ulong(d)];
    }
    residual[ulong(tok) * ulong(p.hidden_size) + ulong(d)] += sum;
}

kernel void moe_combine_topk_bf16_add(device const ushort* expert_y_bf16 [[buffer(0)]],
                                      device const uint* assign_to_grouped [[buffer(1)]],
                                      device float* residual [[buffer(2)]],
                                      constant MoeCombineParams& p [[buffer(3)]],
                                      uint2 gid [[thread_position_in_grid]]) {
    uint tok = gid.y;
    if (tok >= p.num_tokens) {
        return;
    }
    ulong a_base = ulong(tok) * ulong(p.top_k);
    if (p.use_vec4 != 0u) {
        uint d4 = gid.x;
        uint d4_total = p.hidden_size >> 2u;
        if (d4 >= d4_total) {
            return;
        }
        device const ushort4* ey4 = reinterpret_cast<device const ushort4*>(expert_y_bf16);
        device float4* out4 = reinterpret_cast<device float4*>(residual);
        const ulong stride4 = ulong(d4_total);
        const ulong col4 = ulong(d4);
        if (p.top_k == 16u) {
            float4 sum4 = float4(0.0f);
            #pragma unroll
            for (uint q = 0u; q < 4u; ++q) {
                const uint4 gp = *reinterpret_cast<device const uint4*>(assign_to_grouped + a_base + ulong(q * 4u));
                const float4 v0 = as_type<float4>(uint4(ey4[ulong(gp.x) * stride4 + col4]) << 16u);
                const float4 v1 = as_type<float4>(uint4(ey4[ulong(gp.y) * stride4 + col4]) << 16u);
                const float4 v2 = as_type<float4>(uint4(ey4[ulong(gp.z) * stride4 + col4]) << 16u);
                const float4 v3 = as_type<float4>(uint4(ey4[ulong(gp.w) * stride4 + col4]) << 16u);
                sum4 = (((sum4 + v0) + v1) + v2) + v3;
            }
            out4[ulong(tok) * stride4 + col4] += sum4;
            return;
        }
        if (p.top_k == 8u) {
            const uint4 gp03 = *reinterpret_cast<device const uint4*>(assign_to_grouped + a_base);
            const uint4 gp47 = *reinterpret_cast<device const uint4*>(assign_to_grouped + a_base + 4ul);
            const float4 v0 = as_type<float4>(uint4(ey4[ulong(gp03.x) * stride4 + col4]) << 16u);
            const float4 v1 = as_type<float4>(uint4(ey4[ulong(gp03.y) * stride4 + col4]) << 16u);
            const float4 v2 = as_type<float4>(uint4(ey4[ulong(gp03.z) * stride4 + col4]) << 16u);
            const float4 v3 = as_type<float4>(uint4(ey4[ulong(gp03.w) * stride4 + col4]) << 16u);
            const float4 v4 = as_type<float4>(uint4(ey4[ulong(gp47.x) * stride4 + col4]) << 16u);
            const float4 v5 = as_type<float4>(uint4(ey4[ulong(gp47.y) * stride4 + col4]) << 16u);
            const float4 v6 = as_type<float4>(uint4(ey4[ulong(gp47.z) * stride4 + col4]) << 16u);
            const float4 v7 = as_type<float4>(uint4(ey4[ulong(gp47.w) * stride4 + col4]) << 16u);
            out4[ulong(tok) * stride4 + col4] +=
                (((((((v0 + v1) + v2) + v3) + v4) + v5) + v6) + v7);
            return;
        }
        if (p.top_k == 4u) {
            const uint4 gp03 = *reinterpret_cast<device const uint4*>(assign_to_grouped + a_base);
            const float4 v0 = as_type<float4>(uint4(ey4[ulong(gp03.x) * stride4 + col4]) << 16u);
            const float4 v1 = as_type<float4>(uint4(ey4[ulong(gp03.y) * stride4 + col4]) << 16u);
            const float4 v2 = as_type<float4>(uint4(ey4[ulong(gp03.z) * stride4 + col4]) << 16u);
            const float4 v3 = as_type<float4>(uint4(ey4[ulong(gp03.w) * stride4 + col4]) << 16u);
            out4[ulong(tok) * stride4 + col4] += (((v0 + v1) + v2) + v3);
            return;
        }
        float4 sum4 = float4(0.0f);
        for (uint j = 0u; j < p.top_k; ++j) {
            uint gp = assign_to_grouped[a_base + ulong(j)];
            sum4 += as_type<float4>(uint4(ey4[ulong(gp) * stride4 + col4]) << 16u);
        }
        out4[ulong(tok) * stride4 + col4] += sum4;
        return;
    }
    uint d = gid.x;
    if (d >= p.hidden_size) {
        return;
    }
    float sum = 0.0f;
    for (uint j = 0u; j < p.top_k; ++j) {
        uint gp = assign_to_grouped[a_base + ulong(j)];
        sum += moeg_bf16_to_f32(expert_y_bf16[ulong(gp) * ulong(p.hidden_size) + ulong(d)]);
    }
    residual[ulong(tok) * ulong(p.hidden_size) + ulong(d)] += sum;
}

struct MoeCombineRmsNormParams {
    uint num_tokens;
    uint hidden_size;
    uint top_k;
    float eps;
};

template <bool EXPERT_Y_BF16>
MOEG_INLINE float4 moeg_combine_load_sum4(device const void* expert_y_raw,
                                          device const uint* assign_to_grouped,
                                          ulong a_base,
                                          uint top_k,
                                          ulong stride4,
                                          ulong d4) {
    float4 sum4 = float4(0.0f);
    if constexpr (EXPERT_Y_BF16) {
        device const ushort4* ey4 = reinterpret_cast<device const ushort4*>(expert_y_raw);
        if (top_k == 16u || top_k == 17u) {
            #pragma unroll
            for (uint q = 0u; q < 4u; ++q) {
                const uint4 gp = *reinterpret_cast<device const uint4*>(
                    assign_to_grouped + a_base + ulong(q * 4u)
                );
                const float4 v0 = as_type<float4>(uint4(ey4[ulong(gp.x) * stride4 + d4]) << 16u);
                const float4 v1 = as_type<float4>(uint4(ey4[ulong(gp.y) * stride4 + d4]) << 16u);
                const float4 v2 = as_type<float4>(uint4(ey4[ulong(gp.z) * stride4 + d4]) << 16u);
                const float4 v3 = as_type<float4>(uint4(ey4[ulong(gp.w) * stride4 + d4]) << 16u);
                sum4 = (((sum4 + v0) + v1) + v2) + v3;
            }
            if (top_k == 17u) {
                const uint gp16 = assign_to_grouped[a_base + 16ul];
                sum4 += as_type<float4>(uint4(ey4[ulong(gp16) * stride4 + d4]) << 16u);
            }
        } else if (top_k == 8u || top_k == 9u) {
            const uint4 gp03 = *reinterpret_cast<device const uint4*>(assign_to_grouped + a_base);
            const uint4 gp47 = *reinterpret_cast<device const uint4*>(assign_to_grouped + a_base + 4ul);
            const float4 v0 = as_type<float4>(uint4(ey4[ulong(gp03.x) * stride4 + d4]) << 16u);
            const float4 v1 = as_type<float4>(uint4(ey4[ulong(gp03.y) * stride4 + d4]) << 16u);
            const float4 v2 = as_type<float4>(uint4(ey4[ulong(gp03.z) * stride4 + d4]) << 16u);
            const float4 v3 = as_type<float4>(uint4(ey4[ulong(gp03.w) * stride4 + d4]) << 16u);
            const float4 v4 = as_type<float4>(uint4(ey4[ulong(gp47.x) * stride4 + d4]) << 16u);
            const float4 v5 = as_type<float4>(uint4(ey4[ulong(gp47.y) * stride4 + d4]) << 16u);
            const float4 v6 = as_type<float4>(uint4(ey4[ulong(gp47.z) * stride4 + d4]) << 16u);
            const float4 v7 = as_type<float4>(uint4(ey4[ulong(gp47.w) * stride4 + d4]) << 16u);
            sum4 = (((((((v0 + v1) + v2) + v3) + v4) + v5) + v6) + v7);
            if (top_k == 9u) {
                const uint gp8 = assign_to_grouped[a_base + 8ul];
                sum4 += as_type<float4>(uint4(ey4[ulong(gp8) * stride4 + d4]) << 16u);
            }
        } else {
            for (uint j = 0u; j < top_k; ++j) {
                const uint gp = assign_to_grouped[a_base + ulong(j)];
                sum4 += as_type<float4>(uint4(ey4[ulong(gp) * stride4 + d4]) << 16u);
            }
        }
    } else {
        device const float4* ey4 = reinterpret_cast<device const float4*>(expert_y_raw);
        for (uint j = 0u; j < top_k; ++j) {
            const uint gp = assign_to_grouped[a_base + ulong(j)];
            sum4 += ey4[ulong(gp) * stride4 + d4];
        }
    }
    return sum4;
}

// Fused top-k MoE combine + in-place FP32 residual add + next-layer RMSNorm:
//   residual[tok] += sum_{j=0..top_k-1} expert_y[assign_to_grouped[tok, j]]
//   norm_out[tok]  = rmsnorm(residual[tok], weight, eps)
// Dispatched as `(num_tokens, 1, 1)` threadgroups of `256` threads (8 simdgroups).
template <bool EXPERT_Y_BF16>
MOEG_INLINE void moeg_combine_topk_add_rmsnorm_impl(device const void* expert_y_raw,
                                                    device const uint* assign_to_grouped,
                                                    device float* residual,
                                                    device const float* norm_weight,
                                                    device float* norm_out,
                                                    constant MoeCombineRmsNormParams& p,
                                                    uint tok,
                                                    uint tid,
                                                    threadgroup float* sg_sq) {
    if (tok >= p.num_tokens || p.hidden_size == 0u) {
        return;
    }
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const ulong a_base = ulong(tok) * ulong(p.top_k);

    if ((p.hidden_size & 3u) == 0u) {
        const uint d4_total = p.hidden_size >> 2u;
        const ulong stride4 = ulong(d4_total);
        device float4* res4 = reinterpret_cast<device float4*>(residual) + ulong(tok) * stride4;
        device const float4* w4 = reinterpret_cast<device const float4*>(norm_weight);
        device float4* nout4 = reinterpret_cast<device float4*>(norm_out) + ulong(tok) * stride4;

        // Zero-spill register-resident fast path for `hidden_size <= 2048` (`d4_total <= 512`).
        if (d4_total <= 512u) {
            float4 h0 = float4(0.0f);
            float4 h1 = float4(0.0f);
            float local_sq = 0.0f;
            if (tid < d4_total) {
                h0 = res4[tid] + moeg_combine_load_sum4<EXPERT_Y_BF16>(
                    expert_y_raw, assign_to_grouped, a_base, p.top_k, stride4, ulong(tid)
                );
                res4[tid] = h0;
                local_sq = fma(h0.x, h0.x, fma(h0.y, h0.y, fma(h0.z, h0.z, h0.w * h0.w)));
            }
            const uint tid1 = tid + 256u;
            if (tid1 < d4_total) {
                h1 = res4[tid1] + moeg_combine_load_sum4<EXPERT_Y_BF16>(
                    expert_y_raw, assign_to_grouped, a_base, p.top_k, stride4, ulong(tid1)
                );
                res4[tid1] = h1;
                local_sq = fma(h1.x, h1.x, fma(h1.y, h1.y, fma(h1.z, h1.z, fma(h1.w, h1.w, local_sq))));
            }
            const float sg_sum = simd_sum(local_sq);
            if (lane == 0u) {
                sg_sq[sg] = sg_sum;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot_sq = (lane < 8u) ? sg_sq[lane] : 0.0f;
            tot_sq = simd_sum(tot_sq);
            if (tid == 0u) {
                sg_sq[0] = rsqrt(tot_sq / float(p.hidden_size) + p.eps);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float inv_rms = sg_sq[0];
            if (tid < d4_total) {
                nout4[tid] = h0 * inv_rms * w4[tid];
            }
            if (tid1 < d4_total) {
                nout4[tid1] = h1 * inv_rms * w4[tid1];
            }
            return;
        }

        float local_sq = 0.0f;
        for (uint d4 = tid; d4 < d4_total; d4 += 256u) {
            const float4 h = res4[d4] + moeg_combine_load_sum4<EXPERT_Y_BF16>(
                expert_y_raw, assign_to_grouped, a_base, p.top_k, stride4, ulong(d4)
            );
            res4[d4] = h;
            local_sq = fma(h.x, h.x, fma(h.y, h.y, fma(h.z, h.z, fma(h.w, h.w, local_sq))));
        }
        const float sg_sum = simd_sum(local_sq);
        if (lane == 0u) {
            sg_sq[sg] = sg_sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot_sq = (lane < 8u) ? sg_sq[lane] : 0.0f;
        tot_sq = simd_sum(tot_sq);
        if (tid == 0u) {
            sg_sq[0] = rsqrt(tot_sq / float(p.hidden_size) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_rms = sg_sq[0];
        for (uint d4 = tid; d4 < d4_total; d4 += 256u) {
            nout4[d4] = res4[d4] * inv_rms * w4[d4];
        }
        return;
    }

    // Scalar fallback when hidden_size is not a multiple of 4.
    device float* res = residual + ulong(tok) * ulong(p.hidden_size);
    device float* nout = norm_out + ulong(tok) * ulong(p.hidden_size);
    float local_sq = 0.0f;
    for (uint d = tid; d < p.hidden_size; d += 256u) {
        float sum = 0.0f;
        if constexpr (EXPERT_Y_BF16) {
            device const ushort* ey = reinterpret_cast<device const ushort*>(expert_y_raw);
            for (uint j = 0u; j < p.top_k; ++j) {
                const uint gp = assign_to_grouped[a_base + ulong(j)];
                sum += moeg_bf16_to_f32(ey[ulong(gp) * ulong(p.hidden_size) + ulong(d)]);
            }
        } else {
            device const float* ey = reinterpret_cast<device const float*>(expert_y_raw);
            for (uint j = 0u; j < p.top_k; ++j) {
                const uint gp = assign_to_grouped[a_base + ulong(j)];
                sum += ey[ulong(gp) * ulong(p.hidden_size) + ulong(d)];
            }
        }
        const float h = res[d] + sum;
        res[d] = h;
        local_sq = fma(h, h, local_sq);
    }
    const float sg_sum = simd_sum(local_sq);
    if (lane == 0u) {
        sg_sq[sg] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot_sq = (lane < 8u) ? sg_sq[lane] : 0.0f;
    tot_sq = simd_sum(tot_sq);
    if (tid == 0u) {
        sg_sq[0] = rsqrt(tot_sq / float(p.hidden_size) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = sg_sq[0];
    for (uint d = tid; d < p.hidden_size; d += 256u) {
        nout[d] = res[d] * inv_rms * norm_weight[d];
    }
}

kernel void moe_combine_topk_f32_add_rmsnorm(device const float* expert_y [[buffer(0)]],
                                             device const uint* assign_to_grouped [[buffer(1)]],
                                             device float* residual [[buffer(2)]],
                                             device const float* norm_weight [[buffer(3)]],
                                             device float* norm_out [[buffer(4)]],
                                             constant MoeCombineRmsNormParams& p [[buffer(5)]],
                                             uint tok [[threadgroup_position_in_grid]],
                                             uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sg_sq[8];
    moeg_combine_topk_add_rmsnorm_impl<false>(
        expert_y, assign_to_grouped, residual, norm_weight, norm_out, p, tok, tid, sg_sq
    );
}

kernel void moe_combine_topk_bf16_add_rmsnorm(device const ushort* expert_y_bf16 [[buffer(0)]],
                                              device const uint* assign_to_grouped [[buffer(1)]],
                                              device float* residual [[buffer(2)]],
                                              device const float* norm_weight [[buffer(3)]],
                                              device float* norm_out [[buffer(4)]],
                                              constant MoeCombineRmsNormParams& p [[buffer(5)]],
                                              uint tok [[threadgroup_position_in_grid]],
                                              uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sg_sq[8];
    moeg_combine_topk_add_rmsnorm_impl<true>(
        expert_y_bf16, assign_to_grouped, residual, norm_weight, norm_out, p, tok, tid, sg_sq
    );
}

struct MoeCombineShortConvParams {
    uint hidden_size;
    uint top_k;
    uint kernel_size;
    uint plain_scale;
    uint add_residual;
    uint num_lanes;
    uint max_rows;
    uint has_tree;
};

template <bool EY_BF16, bool FAST_TOP4, typename EYT>
MOEG_INLINE float4 moeg_gather_cur4(device const EYT* expert_y,
                                    device const uint* assign_to_grouped,
                                    uint top_k,
                                    ulong stride4,
                                    ulong col4,
                                    uint global_tok) {
    ulong a_base = ulong(global_tok) * ulong(top_k);
    if constexpr (EY_BF16) {
        device const ushort4* ey4 = reinterpret_cast<device const ushort4*>(expert_y);
        if (top_k == 8u) {
            const uint4 gp03 = *reinterpret_cast<device const uint4*>(assign_to_grouped + a_base);
            const uint4 gp47 = *reinterpret_cast<device const uint4*>(assign_to_grouped + a_base + 4ul);
            const float4 v0 = as_type<float4>(uint4(ey4[ulong(gp03.x) * stride4 + col4]) << 16u);
            const float4 v1 = as_type<float4>(uint4(ey4[ulong(gp03.y) * stride4 + col4]) << 16u);
            const float4 v2 = as_type<float4>(uint4(ey4[ulong(gp03.z) * stride4 + col4]) << 16u);
            const float4 v3 = as_type<float4>(uint4(ey4[ulong(gp03.w) * stride4 + col4]) << 16u);
            const float4 v4 = as_type<float4>(uint4(ey4[ulong(gp47.x) * stride4 + col4]) << 16u);
            const float4 v5 = as_type<float4>(uint4(ey4[ulong(gp47.y) * stride4 + col4]) << 16u);
            const float4 v6 = as_type<float4>(uint4(ey4[ulong(gp47.z) * stride4 + col4]) << 16u);
            const float4 v7 = as_type<float4>(uint4(ey4[ulong(gp47.w) * stride4 + col4]) << 16u);
            return (((((((v0 + v1) + v2) + v3) + v4) + v5) + v6) + v7);
        }
        if constexpr (FAST_TOP4) {
            if (top_k == 4u) {
                const uint4 gp03 = *reinterpret_cast<device const uint4*>(assign_to_grouped + a_base);
                const float4 v0 = as_type<float4>(uint4(ey4[ulong(gp03.x) * stride4 + col4]) << 16u);
                const float4 v1 = as_type<float4>(uint4(ey4[ulong(gp03.y) * stride4 + col4]) << 16u);
                const float4 v2 = as_type<float4>(uint4(ey4[ulong(gp03.z) * stride4 + col4]) << 16u);
                const float4 v3 = as_type<float4>(uint4(ey4[ulong(gp03.w) * stride4 + col4]) << 16u);
                return (((v0 + v1) + v2) + v3);
            }
        }
        float4 sum4 = float4(0.0f);
        for (uint j = 0u; j < top_k; ++j) {
            uint gp = assign_to_grouped[a_base + ulong(j)];
            sum4 += as_type<float4>(uint4(ey4[ulong(gp) * stride4 + col4]) << 16u);
        }
        return sum4;
    } else {
        device const float4* ey4 = reinterpret_cast<device const float4*>(expert_y);
        if (top_k == 8u) {
            const uint4 gp03 = *reinterpret_cast<device const uint4*>(assign_to_grouped + a_base);
            const uint4 gp47 = *reinterpret_cast<device const uint4*>(assign_to_grouped + a_base + 4ul);
            const float4 v0 = ey4[ulong(gp03.x) * stride4 + col4];
            const float4 v1 = ey4[ulong(gp03.y) * stride4 + col4];
            const float4 v2 = ey4[ulong(gp03.z) * stride4 + col4];
            const float4 v3 = ey4[ulong(gp03.w) * stride4 + col4];
            const float4 v4 = ey4[ulong(gp47.x) * stride4 + col4];
            const float4 v5 = ey4[ulong(gp47.y) * stride4 + col4];
            const float4 v6 = ey4[ulong(gp47.z) * stride4 + col4];
            const float4 v7 = ey4[ulong(gp47.w) * stride4 + col4];
            return (((((((v0 + v1) + v2) + v3) + v4) + v5) + v6) + v7);
        }
        if constexpr (FAST_TOP4) {
            if (top_k == 4u) {
                const uint4 gp03 = *reinterpret_cast<device const uint4*>(assign_to_grouped + a_base);
                const float4 v0 = ey4[ulong(gp03.x) * stride4 + col4];
                const float4 v1 = ey4[ulong(gp03.y) * stride4 + col4];
                const float4 v2 = ey4[ulong(gp03.z) * stride4 + col4];
                const float4 v3 = ey4[ulong(gp03.w) * stride4 + col4];
                return (((v0 + v1) + v2) + v3);
            }
        }
        float4 sum4 = float4(0.0f);
        for (uint j = 0u; j < top_k; ++j) {
            uint gp = assign_to_grouped[a_base + ulong(j)];
            sum4 += ey4[ulong(gp) * stride4 + col4];
        }
        return sum4;
    }
}

template <bool EY_BF16, typename EYT>
MOEG_INLINE float moeg_gather_cur(device const EYT* expert_y,
                                  device const uint* assign_to_grouped,
                                  uint top_k,
                                  uint c,
                                  uint ch,
                                  uint global_tok) {
    ulong a_base = ulong(global_tok) * ulong(top_k);
    float sum = 0.0f;
    for (uint j = 0u; j < top_k; ++j) {
        uint gp = assign_to_grouped[a_base + ulong(j)];
        ulong idx = ulong(gp) * ulong(c) + ulong(ch);
        if constexpr (EY_BF16) {
            sum += moeg_bf16_to_f32(expert_y[idx]);
        } else {
            sum += expert_y[idx];
        }
    }
    return sum;
}

template <bool EY_BF16, typename EYT>
MOEG_INLINE void moeg_combine_shortconv_batched_impl(device const EYT* expert_y,
                                                     device const uint* assign_to_grouped,
                                                     device const float* static_w,
                                                     device const float* residual,
                                                     device float* out,
                                                     device float* ring0,
                                                     device float* ring1,
                                                     device float* ring2,
                                                     device float* ring3,
                                                     device float* ring4,
                                                     device float* ring5,
                                                     device float* ring6,
                                                     device float* ring7,
                                                     device const uint4* tree_slots,
                                                     constant MoeCombineShortConvParams& p,
                                                     constant uint4* lane_meta,
                                                     uint2 group,
                                                     uint tid,
                                                     uint tg_width) {
    uint lane_idx = group.y;
    if (lane_idx >= p.num_lanes) {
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

    uint c = p.hidden_size;
    uint k = p.kernel_size;
    float norm_scale = (p.plain_scale == 0u) ? rsqrt(float(k + 1u)) : 1.0f;

    // Fast float4 path when `hidden_size % 4 == 0` and `kernel_size == 4`.
    if (((c & 3u) == 0u) && (k == 4u)) {
        uint d4 = group.x * tg_width + tid;
        uint d4_total = c >> 2u;
        if (d4 >= d4_total) {
            return;
        }
        device const float4* sw4 = reinterpret_cast<device const float4*>(static_w) + ulong(d4) * 4ul;
        float4 c0 = sw4[0];
        float4 c1 = sw4[1];
        float4 c2 = sw4[2];
        float4 c3 = sw4[3];
        float4 sw0 = float4(c0.w, c1.w, c2.w, c3.w);
        float4 sw1 = float4(c0.z, c1.z, c2.z, c3.z);
        float4 sw2 = float4(c0.y, c1.y, c2.y, c3.y);
        float4 sw3 = float4(c0.x, c1.x, c2.x, c3.x);

        device float4* ring4 = reinterpret_cast<device float4*>(ring);
        device const float4* res4 = reinterpret_cast<device const float4*>(residual);
        device float4* out4 = reinterpret_cast<device float4*>(out);
        ulong stride4 = ulong(d4_total);
        ulong col4 = ulong(d4);

        if (p.has_tree != 0u) {
            device const uint4* lslots = tree_slots + ulong(lane_idx) * ulong(p.max_rows);
            for (uint b = 0u; b < rows; ++b) {
                uint global_tok = row_off + b;
                ulong row_vec = ulong(global_tok) * stride4 + col4;
                float4 cur4 = moeg_gather_cur4<EY_BF16, true>(
                    expert_y, assign_to_grouped, p.top_k, stride4, col4, global_tok);
                uint4 sl = lslots[b];
                float4 prev1 = (sl.x != 0xFFFFFFFFu) ? ring4[ulong(sl.x) * stride4 + col4] : float4(0.0f);
                float4 prev2 = (sl.y != 0xFFFFFFFFu) ? ring4[ulong(sl.y) * stride4 + col4] : float4(0.0f);
                float4 prev3 = (sl.z != 0xFFFFFFFFu) ? ring4[ulong(sl.z) * stride4 + col4] : float4(0.0f);
                float4 acc4 = fma(cur4, sw0, fma(prev1, sw1, fma(prev2, sw2, prev3 * sw3)));
                float4 val4 = (p.plain_scale == 0u) ? ((cur4 + acc4) * norm_scale) : acc4;
                if (p.add_residual != 0u) {
                    val4 += res4[row_vec];
                }
                out4[row_vec] = val4;
                ring4[ulong(sl.w) * stride4 + col4] = cur4;
            }
            return;
        }

        float4 prev1 = (step_off >= 1u)
            ? ring4[ulong((step_off - 1u) % ring_slots) * stride4 + col4]
            : float4(0.0f);
        float4 prev2 = (step_off >= 2u)
            ? ring4[ulong((step_off - 2u) % ring_slots) * stride4 + col4]
            : float4(0.0f);
        float4 prev3 = (step_off >= 3u)
            ? ring4[ulong((step_off - 3u) % ring_slots) * stride4 + col4]
            : float4(0.0f);

        for (uint b = 0u; b < rows; ++b) {
            uint global_tok = row_off + b;
            ulong row_vec = ulong(global_tok) * stride4 + col4;
            float4 cur4 = moeg_gather_cur4<EY_BF16, true>(
                expert_y, assign_to_grouped, p.top_k, stride4, col4, global_tok);
            float4 acc4 = fma(cur4, sw0, fma(prev1, sw1, fma(prev2, sw2, prev3 * sw3)));
            float4 val4 = (p.plain_scale == 0u) ? ((cur4 + acc4) * norm_scale) : acc4;
            if (p.add_residual != 0u) {
                val4 += res4[row_vec];
            }
            out4[row_vec] = val4;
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
    if (ch >= c) {
        return;
    }
    device const float* sw = static_w + ulong(ch) * ulong(k);

    if (p.has_tree != 0u) {
        device const uint4* lslots = tree_slots + ulong(lane_idx) * ulong(p.max_rows);
        for (uint b = 0u; b < rows; ++b) {
            uint global_tok = row_off + b;
            ulong idx = ulong(global_tok) * ulong(c) + ulong(ch);
            float cur = moeg_gather_cur<EY_BF16>(
                expert_y, assign_to_grouped, p.top_k, c, ch, global_tok);
            uint4 sl = lslots[b];
            float samples[4] = {
                cur,
                (sl.x != 0xFFFFFFFFu) ? ring[ulong(sl.x) * ulong(c) + ulong(ch)] : 0.0f,
                (sl.y != 0xFFFFFFFFu) ? ring[ulong(sl.y) * ulong(c) + ulong(ch)] : 0.0f,
                (sl.z != 0xFFFFFFFFu) ? ring[ulong(sl.z) * ulong(c) + ulong(ch)] : 0.0f,
            };
            float acc = 0.0f;
            for (uint lag = 0u; lag < min(k, 4u); ++lag) {
                acc = fma(samples[lag], sw[k - 1u - lag], acc);
            }
            float val = (p.plain_scale == 0u) ? ((cur + acc) * norm_scale) : acc;
            if (p.add_residual != 0u) {
                val += residual[idx];
            }
            out[idx] = val;
            ring[ulong(sl.w) * ulong(c) + ulong(ch)] = cur;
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
        uint global_tok = row_off + b;
        ulong idx = ulong(global_tok) * ulong(c) + ulong(ch);
        float cur = moeg_gather_cur<EY_BF16>(
            expert_y, assign_to_grouped, p.top_k, c, ch, global_tok);
        float acc = 0.0f;
        for (uint lag = 0u; lag < k; ++lag) {
            float sample = (lag == 0u) ? cur : hist[lag - 1u];
            acc = fma(sample, sw[k - 1u - lag], acc);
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

kernel void moe_combine_shortconv_batched_f32(device const float* expert_y [[buffer(0)]],
                                              device const uint* assign_to_grouped [[buffer(1)]],
                                              device const float* static_w [[buffer(2)]],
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
                                              constant MoeCombineShortConvParams& p [[buffer(14)]],
                                              constant uint4* lane_meta [[buffer(15)]],
                                              uint2 group [[threadgroup_position_in_grid]],
                                              uint tid [[thread_index_in_threadgroup]],
                                              uint2 tg_size [[threads_per_threadgroup]]) {
    moeg_combine_shortconv_batched_impl<false>(
        expert_y, assign_to_grouped, static_w, residual, out,
        ring0, ring1, ring2, ring3, ring4, ring5, ring6, ring7,
        tree_slots, p, lane_meta, group, tid, tg_size.x
    );
}

kernel void moe_combine_shortconv_batched_bf16(device const ushort* expert_y_bf16 [[buffer(0)]],
                                               device const uint* assign_to_grouped [[buffer(1)]],
                                               device const float* static_w [[buffer(2)]],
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
                                               constant MoeCombineShortConvParams& p [[buffer(14)]],
                                               constant uint4* lane_meta [[buffer(15)]],
                                               uint2 group [[threadgroup_position_in_grid]],
                                               uint tid [[thread_index_in_threadgroup]],
                                               uint2 tg_size [[threads_per_threadgroup]]) {
    moeg_combine_shortconv_batched_impl<true>(
        expert_y_bf16, assign_to_grouped, static_w, residual, out,
        ring0, ring1, ring2, ring3, ring4, ring5, ring6, ring7,
        tree_slots, p, lane_meta, group, tid, tg_size.x
    );
}

// Parallel 3D (`grid = (ceil(D/32), ceil(max_lane_rows/32), num_lanes)`, `threads = 256`)
// prefill fusion of top-k `expert_y` combine + `kernel_size == 4` causal `ShortConv` + residual add.
// Reads historical `ring0..ring7` strictly read-only on `b < 3` so arbitrary `rows > ring_slots`
// execute in parallel across threadgroups without data races, followed by `moe_combine_update_ring_*`
// on only the final `min(rows, ring_slots)` tail rows per lane.
template <bool EY_BF16, typename EyT>
MOEG_INLINE void moeg_combine_shortconv_prefill_impl(device const EyT* expert_y,
                                                     device const uint* assign_to_grouped,
                                                     device const float* static_w,
                                                     device const float* residual,
                                                     device float* out,
                                                     device const float* ring0,
                                                     device const float* ring1,
                                                     device const float* ring2,
                                                     device const float* ring3,
                                                     device const float* ring4,
                                                     device const float* ring5,
                                                     device const float* ring6,
                                                     device const float* ring7,
                                                     constant MoeCombineShortConvParams& p,
                                                     constant uint4* lane_meta,
                                                     threadgroup float4* sh_cur,
                                                     uint3 group,
                                                     uint tid) {
    uint lane_idx = group.z;
    if (lane_idx >= p.num_lanes) {
        return;
    }
    uint4 meta = lane_meta[lane_idx];
    uint row_off = meta.x;
    uint rows = meta.y;
    uint ring_slots = meta.z;
    uint step_off = meta.w;
    uint b_base = group.y * 32u;
    if (rows == 0u || b_base >= rows) {
        return;
    }

    device const float* ring = ring0;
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

    uint c = p.hidden_size;
    uint d4_total = c >> 2u;
    uint tid_c = tid & 7u;
    uint tid_t = tid >> 3u;
    uint col4_u = group.x * 8u + tid_c;
    bool valid_col = (col4_u < d4_total);
    ulong stride4 = ulong(d4_total);
    ulong col4 = ulong(min(col4_u, d4_total - 1u));

    uint b = b_base + tid_t;
    sh_cur[(3u + tid_t) * 8u + tid_c] = (valid_col && b < rows)
        ? moeg_gather_cur4<EY_BF16, false>(
            expert_y, assign_to_grouped, p.top_k, stride4, col4, row_off + b)
        : float4(0.0f);

    if (tid_t < 3u) {
        uint lag = 3u - tid_t;
        float4 hval = float4(0.0f);
        if (valid_col) {
            if (b_base >= lag) {
                hval = moeg_gather_cur4<EY_BF16, false>(
                    expert_y, assign_to_grouped, p.top_k, stride4, col4, row_off + (b_base - lag));
            } else {
                uint rlag = lag - b_base;
                if (step_off >= rlag) {
                    device const float4* ring4 = reinterpret_cast<device const float4*>(ring);
                    hval = ring4[ulong((step_off - rlag) % ring_slots) * stride4 + col4];
                }
            }
        }
        sh_cur[tid_t * 8u + tid_c] = hval;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (!valid_col || b >= rows) {
        return;
    }

    device const float4* sw4 = reinterpret_cast<device const float4*>(static_w) + col4 * 4ul;
    float4 c0 = sw4[0];
    float4 c1 = sw4[1];
    float4 c2 = sw4[2];
    float4 c3 = sw4[3];
    float4 sw0 = float4(c0.w, c1.w, c2.w, c3.w);
    float4 sw1 = float4(c0.z, c1.z, c2.z, c3.z);
    float4 sw2 = float4(c0.y, c1.y, c2.y, c3.y);
    float4 sw3 = float4(c0.x, c1.x, c2.x, c3.x);

    float4 cur4 = sh_cur[(3u + tid_t) * 8u + tid_c];
    float4 prev1 = sh_cur[(2u + tid_t) * 8u + tid_c];
    float4 prev2 = sh_cur[(1u + tid_t) * 8u + tid_c];
    float4 prev3 = sh_cur[tid_t * 8u + tid_c];
    float4 acc4 = fma(cur4, sw0, fma(prev1, sw1, fma(prev2, sw2, prev3 * sw3)));
    float norm_scale = (p.plain_scale == 0u) ? rsqrt(float(p.kernel_size + 1u)) : 1.0f;
    float4 val4 = (p.plain_scale == 0u) ? ((cur4 + acc4) * norm_scale) : acc4;

    ulong row_vec = ulong(row_off + b) * stride4 + col4;
    if (p.add_residual != 0u) {
        val4 += reinterpret_cast<device const float4*>(residual)[row_vec];
    }
    reinterpret_cast<device float4*>(out)[row_vec] = val4;
}

template <bool EY_BF16, typename EyT>
MOEG_INLINE void moeg_combine_update_ring_impl(device const EyT* expert_y,
                                               device const uint* assign_to_grouped,
                                               device float* ring0,
                                               device float* ring1,
                                               device float* ring2,
                                               device float* ring3,
                                               device float* ring4,
                                               device float* ring5,
                                               device float* ring6,
                                               device float* ring7,
                                               constant MoeCombineShortConvParams& p,
                                               constant uint4* lane_meta,
                                               uint3 group,
                                               uint tid,
                                               uint tg_width) {
    uint lane_idx = group.z;
    if (lane_idx >= p.num_lanes) {
        return;
    }
    uint4 meta = lane_meta[lane_idx];
    uint row_off = meta.x;
    uint rows = meta.y;
    uint ring_slots = meta.z;
    uint step_off = meta.w;
    uint tail_rows = min(rows, ring_slots);
    uint t_idx = group.y;
    if (t_idx >= tail_rows || ring_slots == 0u) {
        return;
    }
    uint d4 = group.x * tg_width + tid;
    uint d4_total = p.hidden_size >> 2u;
    if (d4 >= d4_total) {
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

    uint b = (rows - tail_rows) + t_idx;
    ulong a_base = ulong(row_off + b) * ulong(p.top_k);
    ulong stride4 = ulong(d4_total);
    ulong col4 = ulong(d4);
    float4 sum4 = float4(0.0f);
    if constexpr (EY_BF16) {
        device const ushort4* ey4 = reinterpret_cast<device const ushort4*>(expert_y);
        for (uint j = 0u; j < p.top_k; ++j) {
            uint gp = assign_to_grouped[a_base + ulong(j)];
            sum4 += as_type<float4>(uint4(ey4[ulong(gp) * stride4 + col4]) << 16u);
        }
    } else {
        device const float4* ey4 = reinterpret_cast<device const float4*>(expert_y);
        for (uint j = 0u; j < p.top_k; ++j) {
            uint gp = assign_to_grouped[a_base + ulong(j)];
            sum4 += ey4[ulong(gp) * stride4 + col4];
        }
    }
    uint dst_slot = (step_off + b) % ring_slots;
    reinterpret_cast<device float4*>(ring)[ulong(dst_slot) * stride4 + col4] = sum4;
}

kernel void moe_combine_shortconv_prefill_f32(device const float* expert_y [[buffer(0)]],
                                              device const uint* assign_to_grouped [[buffer(1)]],
                                              device const float* static_w [[buffer(2)]],
                                              device const float* residual [[buffer(3)]],
                                              device float* out [[buffer(4)]],
                                              device const float* ring0 [[buffer(5)]],
                                              device const float* ring1 [[buffer(6)]],
                                              device const float* ring2 [[buffer(7)]],
                                              device const float* ring3 [[buffer(8)]],
                                              device const float* ring4 [[buffer(9)]],
                                              device const float* ring5 [[buffer(10)]],
                                              device const float* ring6 [[buffer(11)]],
                                              device const float* ring7 [[buffer(12)]],
                                              constant MoeCombineShortConvParams& p [[buffer(14)]],
                                              constant uint4* lane_meta [[buffer(15)]],
                                              uint3 group [[threadgroup_position_in_grid]],
                                              uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float4 sh_cur[35u * 8u];
    moeg_combine_shortconv_prefill_impl<false>(
        expert_y, assign_to_grouped, static_w, residual, out,
        ring0, ring1, ring2, ring3, ring4, ring5, ring6, ring7,
        p, lane_meta, sh_cur, group, tid
    );
}

kernel void moe_combine_shortconv_prefill_bf16(device const ushort* expert_y_bf16 [[buffer(0)]],
                                               device const uint* assign_to_grouped [[buffer(1)]],
                                               device const float* static_w [[buffer(2)]],
                                               device const float* residual [[buffer(3)]],
                                               device float* out [[buffer(4)]],
                                               device const float* ring0 [[buffer(5)]],
                                               device const float* ring1 [[buffer(6)]],
                                               device const float* ring2 [[buffer(7)]],
                                               device const float* ring3 [[buffer(8)]],
                                               device const float* ring4 [[buffer(9)]],
                                               device const float* ring5 [[buffer(10)]],
                                               device const float* ring6 [[buffer(11)]],
                                               device const float* ring7 [[buffer(12)]],
                                               constant MoeCombineShortConvParams& p [[buffer(14)]],
                                               constant uint4* lane_meta [[buffer(15)]],
                                               uint3 group [[threadgroup_position_in_grid]],
                                               uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float4 sh_cur[35u * 8u];
    moeg_combine_shortconv_prefill_impl<true>(
        expert_y_bf16, assign_to_grouped, static_w, residual, out,
        ring0, ring1, ring2, ring3, ring4, ring5, ring6, ring7,
        p, lane_meta, sh_cur, group, tid
    );
}

kernel void moe_combine_update_ring_f32(device const float* expert_y [[buffer(0)]],
                                        device const uint* assign_to_grouped [[buffer(1)]],
                                        device float* ring0 [[buffer(5)]],
                                        device float* ring1 [[buffer(6)]],
                                        device float* ring2 [[buffer(7)]],
                                        device float* ring3 [[buffer(8)]],
                                        device float* ring4 [[buffer(9)]],
                                        device float* ring5 [[buffer(10)]],
                                        device float* ring6 [[buffer(11)]],
                                        device float* ring7 [[buffer(12)]],
                                        constant MoeCombineShortConvParams& p [[buffer(14)]],
                                        constant uint4* lane_meta [[buffer(15)]],
                                        uint3 group [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]],
                                        uint3 tg_size [[threads_per_threadgroup]]) {
    moeg_combine_update_ring_impl<false>(
        expert_y, assign_to_grouped,
        ring0, ring1, ring2, ring3, ring4, ring5, ring6, ring7,
        p, lane_meta, group, tid, tg_size.x
    );
}

kernel void moe_combine_update_ring_bf16(device const ushort* expert_y_bf16 [[buffer(0)]],
                                         device const uint* assign_to_grouped [[buffer(1)]],
                                         device float* ring0 [[buffer(5)]],
                                         device float* ring1 [[buffer(6)]],
                                         device float* ring2 [[buffer(7)]],
                                         device float* ring3 [[buffer(8)]],
                                         device float* ring4 [[buffer(9)]],
                                         device float* ring5 [[buffer(10)]],
                                         device float* ring6 [[buffer(11)]],
                                         device float* ring7 [[buffer(12)]],
                                         constant MoeCombineShortConvParams& p [[buffer(14)]],
                                         constant uint4* lane_meta [[buffer(15)]],
                                         uint3 group [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]],
                                         uint3 tg_size [[threads_per_threadgroup]]) {
    moeg_combine_update_ring_impl<true>(
        expert_y_bf16, assign_to_grouped,
        ring0, ring1, ring2, ring3, ring4, ring5, ring6, ring7,
        p, lane_meta, group, tid, tg_size.x
    );
}

// ---------------------------------------------------------------------------
// 3. Bitstream Unpack Helpers (`Q4G64`, `Q5G64`, `Q6G64`, `Q8G64`)
// ---------------------------------------------------------------------------

enum MoeQuantFmt : uint {
    MOE_FMT_Q4 = 4u,
    MOE_FMT_Q5 = 5u,
    MOE_FMT_Q6 = 6u,
    MOE_FMT_Q8 = 8u,
    MOE_FMT_BF16 = 16u,
    MOE_FMT_F32 = 32u,
};

struct MoeChunk16 {
    float4 w0;
    float4 w1;
    float4 w2;
    float4 w3;
};

// Exact IEEE-754 bit-magic integer-to-float unpack: `0x4B000000u == 2^23 == 8388608.0f`,
// so OR-ing unsigned integers in `[0..255]` into the low mantissa bits and subtracting
// `8388608.0f` yields bit-exact `float(q)` without `utof` instructions.
MOEG_INLINE MoeChunk16 moeg_q4_unpack16_u2(uint2 uw) {
    const uint4 shifts = uint4(0u, 4u, 8u, 12u);
    const uint4 mask = uint4(0xFu);
    const uint4 magic = uint4(0x4B000000u);
    const float4 bias = float4(8388608.0f);
    MoeChunk16 out;
    out.w0 = as_type<float4>(((uint4(uw.x) >> shifts) & mask) | magic) - bias;
    out.w1 = as_type<float4>(((uint4(uw.x >> 16u) >> shifts) & mask) | magic) - bias;
    out.w2 = as_type<float4>(((uint4(uw.y) >> shifts) & mask) | magic) - bias;
    out.w3 = as_type<float4>(((uint4(uw.y >> 16u) >> shifts) & mask) | magic) - bias;
    return out;
}

MOEG_INLINE MoeChunk16 moeg_q4_unpack16(uint u0, uint u1) {
    return moeg_q4_unpack16_u2(uint2(u0, u1));
}

MOEG_INLINE void moeg_q4_unpack8_u1(uint uw, thread float4& w0, thread float4& w1) {
    const uint4 shifts = uint4(0u, 4u, 8u, 12u);
    const uint4 mask = uint4(0xFu);
    const uint4 magic = uint4(0x4B000000u);
    const float4 bias = float4(8388608.0f);
    w0 = as_type<float4>(((uint4(uw) >> shifts) & mask) | magic) - bias;
    w1 = as_type<float4>(((uint4(uw >> 16u) >> shifts) & mask) | magic) - bias;
}

MOEG_INLINE float4 moeg_q4_unpack4_u16(ushort hw) {
    const uint4 shifts = uint4(0u, 4u, 8u, 12u);
    const uint4 mask = uint4(0xFu);
    const uint4 magic = uint4(0x4B000000u);
    const float4 bias = float4(8388608.0f);
    return as_type<float4>(((uint4(uint(hw)) >> shifts) & mask) | magic) - bias;
}

MOEG_INLINE float moeg_fold8_factored(float4 x0,
                                      float4 x1,
                                      float4 w0,
                                      float4 w1,
                                      float scale,
                                      float bias,
                                      float acc) {
    float4 dq = fma(w1, x1, w0 * x0);
    float4 sx = x0 + x1;
    float dot_q = (dq.x + dq.y) + (dq.z + dq.w);
    float sum_x = (sx.x + sx.y) + (sx.z + sx.w);
    return fma(scale, dot_q, fma(bias, sum_x, acc));
}

MOEG_INLINE float moeg_fold4_factored(float4 x0,
                                      float4 w0,
                                      float scale,
                                      float bias,
                                      float acc) {
    float4 dq = w0 * x0;
    float dot_q = (dq.x + dq.y) + (dq.z + dq.w);
    float sum_x = (x0.x + x0.y) + (x0.z + x0.w);
    return fma(scale, dot_q, fma(bias, sum_x, acc));
}

MOEG_INLINE void moeg_q5_unpack8(uint a, uint b, thread float4& lo, thread float4& hi) {
    const uint4 mask = uint4(0x1Fu);
    const uint4 magic = uint4(0x4B000000u);
    const float4 bias = float4(8388608.0f);
    lo = as_type<float4>(((uint4(a) >> uint4(0u, 5u, 10u, 15u)) & mask) | magic) - bias;
    uint4 hi_u = uint4(a >> 20u, a >> 25u, b, b >> 5u) & mask;
    hi = as_type<float4>(hi_u | magic) - bias;
}

MOEG_INLINE float4 moeg_q6_unpack4(uint w) {
    const uint4 shifts = uint4(0u, 6u, 12u, 18u);
    return as_type<float4>(((uint4(w) >> shifts) & uint4(0x3Fu)) | uint4(0x4B000000u))
        - float4(8388608.0f);
}

MOEG_INLINE MoeChunk16 moeg_q6_unpack16(uint u0, uint u1, uint u2) {
    MoeChunk16 out;
    out.w0 = moeg_q6_unpack4(u0);
    out.w1 = moeg_q6_unpack4((u0 >> 24u) | (u1 << 8u));
    out.w2 = moeg_q6_unpack4((u1 >> 16u) | (u2 << 16u));
    out.w3 = moeg_q6_unpack4(u2 >> 8u);
    return out;
}

MOEG_INLINE MoeChunk16 moeg_q8_unpack16(uint4 qw) {
    MoeChunk16 out;
    out.w0 = float4(as_type<uchar4>(qw.x));
    out.w1 = float4(as_type<uchar4>(qw.y));
    out.w2 = float4(as_type<uchar4>(qw.z));
    out.w3 = float4(as_type<uchar4>(qw.w));
    return out;
}

template <uint FMT>
MOEG_INLINE MoeChunk16 moeg_load_chunk16(device const uint* w_ptr, uint c16) {
    if constexpr (FMT == MOE_FMT_Q4) {
        return moeg_q4_unpack16_u2(
            uint2(*reinterpret_cast<device const packed_uint2*>(w_ptr + c16 * 2u))
        );
    } else if constexpr (FMT == MOE_FMT_Q6) {
        uint wb = c16 * 3u;
        return moeg_q6_unpack16(w_ptr[wb], w_ptr[wb + 1u], w_ptr[wb + 2u]);
    } else {
        return moeg_q8_unpack16(
            uint4(*reinterpret_cast<device const packed_uint4*>(w_ptr + c16 * 4u))
        );
    }
}

MOEG_INLINE float moeg_fold16_factored(float4 x0,
                                       float4 x1,
                                       float4 x2,
                                       float4 x3,
                                       MoeChunk16 q,
                                       float scale,
                                       float bias,
                                       float acc) {
    float4 dq = q.w0 * x0;
    dq = fma(q.w1, x1, dq);
    dq = fma(q.w2, x2, dq);
    dq = fma(q.w3, x3, dq);
    float4 sx = (x0 + x1) + (x2 + x3);
    float dot_q = (dq.x + dq.y) + (dq.z + dq.w);
    float sum_x = (sx.x + sx.y) + (sx.z + sx.w);
    return fma(scale, dot_q, fma(bias, sum_x, acc));
}

// ---------------------------------------------------------------------------
// 4. Decode / Small-Batch Indirect Grouped MoE GEMV (`M = 1..=16`)
// ---------------------------------------------------------------------------

struct MoeExecParams {
    uint num_tokens;
    uint hidden_size;
    uint intermediate_size;
    uint act_kind;         // 0 = SwiGLU, 1 = SITU
    float gate_softcap;
    float up_softcap;
    uint shared_slot;      // piggyback shared expert slot (= top_k) when enabled, else 0
    uint flags;            // bit 0: shared_sigmoid_gated, bit 1: align16, bit 2: bf16_inter
};

// Dedicated `M = 1` single-token decode Indirect Grouped MoE `w13 + SITU` GEMV.
// Each simdgroup owns 2 intermediate columns (`8` cols per 128-thread TG), reusing
// each activation load across 4 weight rows (`gate0, up0, gate1, up1`) with pure
// scalar accumulators (zero arrays, zero stack spills).
template <uint FMT>
MOEG_INLINE void moeg_gemv_w13_situ_affine_r1(device const float* x,
                                              device const uint* packed,
                                              device const ushort* scales,
                                              device const ushort* biases,
                                              device const uint* active_experts,
                                              device const uint* expert_offsets,
                                              device const uint* grouped_tokens,
                                              device float* inter_out,
                                              constant MoeExecParams& p,
                                              uint2 group,
                                              uint tid) {
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint col0 = group.x * 8u + sg * 2u;
    if (col0 >= p.intermediate_size) {
        return;
    }
    bool has_col1 = (col0 + 1u) < p.intermediate_size;
    uint col1 = has_col1 ? (col0 + 1u) : col0;

    uint active_idx = group.y;
    uint eid = active_experts[active_idx];
    uint tok_start = expert_offsets[active_idx];
    uint tok_end = expert_offsets[active_idx + 1u];
    if (tok_end <= tok_start) {
        return;
    }
    uint tok = grouped_tokens[tok_start];

    uint d = p.hidden_size;
    uint out_f = 2u * p.intermediate_size;
    uint groups_per_row = d / 64u;
    uint words_per_group = (FMT == MOE_FMT_Q4) ? 8u
                         : (FMT == MOE_FMT_Q5) ? 10u
                         : (FMT == MOE_FMT_Q6) ? 12u
                                               : 16u;
    ulong words_per_row = ulong(groups_per_row) * ulong(words_per_group);
    ulong exp_base = ulong(eid) * ulong(out_f);

    ulong rg0 = exp_base + ulong(2u * col0);
    ulong ru0 = rg0 + 1ul;
    ulong rg1 = exp_base + ulong(2u * col1);
    ulong ru1 = rg1 + 1ul;

    device const uint* wg0 = packed + rg0 * words_per_row;
    device const uint* wu0 = packed + ru0 * words_per_row;
    device const ushort* sg0 = scales + rg0 * ulong(groups_per_row);
    device const ushort* su0 = scales + ru0 * ulong(groups_per_row);
    device const ushort* bg0 = biases + rg0 * ulong(groups_per_row);
    device const ushort* bu0 = biases + ru0 * ulong(groups_per_row);

    device const uint* wg1 = packed + rg1 * words_per_row;
    device const uint* wu1 = packed + ru1 * words_per_row;
    device const ushort* sg1 = scales + rg1 * ulong(groups_per_row);
    device const ushort* su1 = scales + ru1 * ulong(groups_per_row);
    device const ushort* bg1 = biases + rg1 * ulong(groups_per_row);
    device const ushort* bu1 = biases + ru1 * ulong(groups_per_row);

    device const float* x_row = x + ulong(tok) * ulong(d);

    float ag0 = 0.0f;
    float au0 = 0.0f;
    float ag1 = 0.0f;
    float au1 = 0.0f;

    if constexpr (FMT == MOE_FMT_Q5) {
        uint num_halves = groups_per_row * 2u;
        for (uint h = lane; h < num_halves; h += 32u) {
            uint g = h >> 1u;
            uint wb = h * 5u;
            device const float4* xv = reinterpret_cast<device const float4*>(x_row + ulong(h * 32u));
            float4 x0 = xv[0], x1 = xv[1], x2 = xv[2], x3 = xv[3];
            float4 x4 = xv[4], x5 = xv[5], x6 = xv[6], x7 = xv[7];

            {
                float sc_g = moeg_bf16_to_f32(sg0[g]);
                float bi_g = moeg_bf16_to_f32(bg0[g]);
                float sc_u = moeg_bf16_to_f32(su0[g]);
                float bi_u = moeg_bf16_to_f32(bu0[g]);
                uint g0 = wg0[wb + 0u], g1 = wg0[wb + 1u], g2 = wg0[wb + 2u],
                     g3 = wg0[wb + 3u], g4 = wg0[wb + 4u];
                uint u0 = wu0[wb + 0u], u1 = wu0[wb + 1u], u2 = wu0[wb + 2u],
                     u3 = wu0[wb + 3u], u4 = wu0[wb + 4u];
                MoeChunk16 qg_lo, qg_hi, qu_lo, qu_hi;
                moeg_q5_unpack8(g0, (g0 >> 30u) | (g1 << 2u), qg_lo.w0, qg_lo.w1);
                moeg_q5_unpack8((g1 >> 8u) | (g2 << 24u), g2 >> 6u, qg_lo.w2, qg_lo.w3);
                moeg_q5_unpack8((g2 >> 16u) | (g3 << 16u), g3 >> 14u, qg_hi.w0, qg_hi.w1);
                moeg_q5_unpack8((g3 >> 24u) | (g4 << 8u), g4 >> 22u, qg_hi.w2, qg_hi.w3);
                moeg_q5_unpack8(u0, (u0 >> 30u) | (u1 << 2u), qu_lo.w0, qu_lo.w1);
                moeg_q5_unpack8((u1 >> 8u) | (u2 << 24u), u2 >> 6u, qu_lo.w2, qu_lo.w3);
                moeg_q5_unpack8((u2 >> 16u) | (u3 << 16u), u3 >> 14u, qu_hi.w0, qu_hi.w1);
                moeg_q5_unpack8((u3 >> 24u) | (u4 << 8u), u4 >> 22u, qu_hi.w2, qu_hi.w3);
                ag0 = moeg_fold16_factored(x0, x1, x2, x3, qg_lo, sc_g, bi_g, ag0);
                ag0 = moeg_fold16_factored(x4, x5, x6, x7, qg_hi, sc_g, bi_g, ag0);
                au0 = moeg_fold16_factored(x0, x1, x2, x3, qu_lo, sc_u, bi_u, au0);
                au0 = moeg_fold16_factored(x4, x5, x6, x7, qu_hi, sc_u, bi_u, au0);
            }
            if (has_col1) {
                float sc_g = moeg_bf16_to_f32(sg1[g]);
                float bi_g = moeg_bf16_to_f32(bg1[g]);
                float sc_u = moeg_bf16_to_f32(su1[g]);
                float bi_u = moeg_bf16_to_f32(bu1[g]);
                uint g0 = wg1[wb + 0u], g1 = wg1[wb + 1u], g2 = wg1[wb + 2u],
                     g3 = wg1[wb + 3u], g4 = wg1[wb + 4u];
                uint u0 = wu1[wb + 0u], u1 = wu1[wb + 1u], u2 = wu1[wb + 2u],
                     u3 = wu1[wb + 3u], u4 = wu1[wb + 4u];
                MoeChunk16 qg_lo, qg_hi, qu_lo, qu_hi;
                moeg_q5_unpack8(g0, (g0 >> 30u) | (g1 << 2u), qg_lo.w0, qg_lo.w1);
                moeg_q5_unpack8((g1 >> 8u) | (g2 << 24u), g2 >> 6u, qg_lo.w2, qg_lo.w3);
                moeg_q5_unpack8((g2 >> 16u) | (g3 << 16u), g3 >> 14u, qg_hi.w0, qg_hi.w1);
                moeg_q5_unpack8((g3 >> 24u) | (g4 << 8u), g4 >> 22u, qg_hi.w2, qg_hi.w3);
                moeg_q5_unpack8(u0, (u0 >> 30u) | (u1 << 2u), qu_lo.w0, qu_lo.w1);
                moeg_q5_unpack8((u1 >> 8u) | (u2 << 24u), u2 >> 6u, qu_lo.w2, qu_lo.w3);
                moeg_q5_unpack8((u2 >> 16u) | (u3 << 16u), u3 >> 14u, qu_hi.w0, qu_hi.w1);
                moeg_q5_unpack8((u3 >> 24u) | (u4 << 8u), u4 >> 22u, qu_hi.w2, qu_hi.w3);
                ag1 = moeg_fold16_factored(x0, x1, x2, x3, qg_lo, sc_g, bi_g, ag1);
                ag1 = moeg_fold16_factored(x4, x5, x6, x7, qg_hi, sc_g, bi_g, ag1);
                au1 = moeg_fold16_factored(x0, x1, x2, x3, qu_lo, sc_u, bi_u, au1);
                au1 = moeg_fold16_factored(x4, x5, x6, x7, qu_hi, sc_u, bi_u, au1);
            }
        }
    } else if constexpr (FMT == MOE_FMT_Q4) {
        // 8-weight (`1 uint`) stride: `2304 / 8 = 288 = 9 * 32` exact waves (0% tail idle lanes!).
        uint chunks8 = d / 8u;
        for (uint c8 = lane; c8 < chunks8; c8 += 32u) {
            uint g = c8 >> 3u;
            device const float4* xv = reinterpret_cast<device const float4*>(x_row + ulong(c8 * 8u));
            float4 x0 = xv[0], x1 = xv[1];

            float4 qg0_0, qg0_1, qu0_0, qu0_1;
            moeg_q4_unpack8_u1(wg0[c8], qg0_0, qg0_1);
            moeg_q4_unpack8_u1(wu0[c8], qu0_0, qu0_1);
            ag0 = moeg_fold8_factored(
                x0, x1, qg0_0, qg0_1, moeg_bf16_to_f32(sg0[g]), moeg_bf16_to_f32(bg0[g]), ag0
            );
            au0 = moeg_fold8_factored(
                x0, x1, qu0_0, qu0_1, moeg_bf16_to_f32(su0[g]), moeg_bf16_to_f32(bu0[g]), au0
            );

            if (has_col1) {
                float4 qg1_0, qg1_1, qu1_0, qu1_1;
                moeg_q4_unpack8_u1(wg1[c8], qg1_0, qg1_1);
                moeg_q4_unpack8_u1(wu1[c8], qu1_0, qu1_1);
                ag1 = moeg_fold8_factored(
                    x0, x1, qg1_0, qg1_1, moeg_bf16_to_f32(sg1[g]), moeg_bf16_to_f32(bg1[g]), ag1
                );
                au1 = moeg_fold8_factored(
                    x0, x1, qu1_0, qu1_1, moeg_bf16_to_f32(su1[g]), moeg_bf16_to_f32(bu1[g]), au1
                );
            }
        }
    } else {
        uint chunks16 = d / 16u;
        for (uint c16 = lane; c16 < chunks16; c16 += 32u) {
            uint g = c16 >> 2u;
            device const float4* xv = reinterpret_cast<device const float4*>(x_row + ulong(c16 * 16u));
            float4 x0 = xv[0], x1 = xv[1], x2 = xv[2], x3 = xv[3];

            MoeChunk16 qg0 = moeg_load_chunk16<FMT>(wg0, c16);
            MoeChunk16 qu0 = moeg_load_chunk16<FMT>(wu0, c16);
            ag0 = moeg_fold16_factored(
                x0, x1, x2, x3, qg0, moeg_bf16_to_f32(sg0[g]), moeg_bf16_to_f32(bg0[g]), ag0
            );
            au0 = moeg_fold16_factored(
                x0, x1, x2, x3, qu0, moeg_bf16_to_f32(su0[g]), moeg_bf16_to_f32(bu0[g]), au0
            );

            if (has_col1) {
                MoeChunk16 qg1 = moeg_load_chunk16<FMT>(wg1, c16);
                MoeChunk16 qu1 = moeg_load_chunk16<FMT>(wu1, c16);
                ag1 = moeg_fold16_factored(
                    x0, x1, x2, x3, qg1, moeg_bf16_to_f32(sg1[g]), moeg_bf16_to_f32(bg1[g]), ag1
                );
                au1 = moeg_fold16_factored(
                    x0, x1, x2, x3, qu1, moeg_bf16_to_f32(su1[g]), moeg_bf16_to_f32(bu1[g]), au1
                );
            }
        }
    }

    float g_val0 = simd_sum(ag0);
    float u_val0 = simd_sum(au0);
    float g_val1 = simd_sum(ag1);
    float u_val1 = simd_sum(au1);
    if (lane == 0u) {
        ulong dst_base = ulong(tok_start) * ulong(p.intermediate_size);
        inter_out[dst_base + ulong(col0)] =
            moeg_eval_pair(g_val0, u_val0, p.act_kind, p.gate_softcap, p.up_softcap);
        if (has_col1) {
            inter_out[dst_base + ulong(col1)] =
                moeg_eval_pair(g_val1, u_val1, p.act_kind, p.gate_softcap, p.up_softcap);
        }
    }
}

// Multi-token (`M <= MAX_T`, `8` for verify `_r8` or `16` for `_m16`) Indirect Grouped MoE
// `w13 + SITU` GEMV with register-only scalar fast paths for `tok_cnt == 1, 2, <= 4` and
// statically unrolled `MAX_T` fallback (eliminating dynamic array stack spilling).
template <uint FMT, uint MAX_T>
MOEG_INLINE void moeg_gemv_w13_situ_affine(device const float* x,
                                           device const uint* packed,
                                           device const ushort* scales,
                                           device const ushort* biases,
                                           device const uint* active_experts,
                                           device const uint* expert_offsets,
                                           device const uint* grouped_tokens,
                                           device float* inter_out,
                                           constant MoeExecParams& p,
                                           uint2 group,
                                           uint tid) {
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint inter_col = group.x * 4u + sg;
    if (inter_col >= p.intermediate_size) {
        return;
    }

    uint active_idx = group.y;
    uint eid = active_experts[active_idx];
    uint tok_start = expert_offsets[active_idx];
    uint tok_end = expert_offsets[active_idx + 1u];
    uint tok_cnt = min(tok_end - tok_start, MAX_T);
    if (tok_cnt == 0u) {
        return;
    }

    uint d = p.hidden_size;
    uint out_f = 2u * p.intermediate_size;
    uint groups_per_row = d / 64u;
    uint words_per_group = (FMT == MOE_FMT_Q4) ? 8u
                         : (FMT == MOE_FMT_Q5) ? 10u
                         : (FMT == MOE_FMT_Q6) ? 12u
                                               : 16u;
    ulong words_per_row = ulong(groups_per_row) * ulong(words_per_group);

    ulong row_g = ulong(eid) * ulong(out_f) + ulong(2u * inter_col);
    ulong row_u = row_g + 1ul;
    device const uint* wg_ptr = packed + row_g * words_per_row;
    device const uint* wu_ptr = packed + row_u * words_per_row;
    device const ushort* sg_ptr = scales + row_g * ulong(groups_per_row);
    device const ushort* su_ptr = scales + row_u * ulong(groups_per_row);
    device const ushort* bg_ptr = biases + row_g * ulong(groups_per_row);
    device const ushort* bu_ptr = biases + row_u * ulong(groups_per_row);

    // Fast path 1 (`tok_cnt == 1`, >70% of active experts at M=8 verify): scalar accumulators.
    if (tok_cnt == 1u) {
        device const float* x0_row = x + ulong(grouped_tokens[tok_start]) * ulong(d);
        float ag = 0.0f;
        float au = 0.0f;
        if constexpr (FMT == MOE_FMT_Q5) {
            uint num_halves = groups_per_row * 2u;
            for (uint h = lane; h < num_halves; h += 32u) {
                uint g = h >> 1u;
                float sc_g = moeg_bf16_to_f32(sg_ptr[g]);
                float bi_g = moeg_bf16_to_f32(bg_ptr[g]);
                float sc_u = moeg_bf16_to_f32(su_ptr[g]);
                float bi_u = moeg_bf16_to_f32(bu_ptr[g]);
                uint wb = h * 5u;
                uint g0 = wg_ptr[wb + 0u], g1 = wg_ptr[wb + 1u], g2 = wg_ptr[wb + 2u],
                     g3 = wg_ptr[wb + 3u], g4 = wg_ptr[wb + 4u];
                uint u0 = wu_ptr[wb + 0u], u1 = wu_ptr[wb + 1u], u2 = wu_ptr[wb + 2u],
                     u3 = wu_ptr[wb + 3u], u4 = wu_ptr[wb + 4u];
                MoeChunk16 qg_lo, qg_hi, qu_lo, qu_hi;
                moeg_q5_unpack8(g0, (g0 >> 30u) | (g1 << 2u), qg_lo.w0, qg_lo.w1);
                moeg_q5_unpack8((g1 >> 8u) | (g2 << 24u), g2 >> 6u, qg_lo.w2, qg_lo.w3);
                moeg_q5_unpack8((g2 >> 16u) | (g3 << 16u), g3 >> 14u, qg_hi.w0, qg_hi.w1);
                moeg_q5_unpack8((g3 >> 24u) | (g4 << 8u), g4 >> 22u, qg_hi.w2, qg_hi.w3);
                moeg_q5_unpack8(u0, (u0 >> 30u) | (u1 << 2u), qu_lo.w0, qu_lo.w1);
                moeg_q5_unpack8((u1 >> 8u) | (u2 << 24u), u2 >> 6u, qu_lo.w2, qu_lo.w3);
                moeg_q5_unpack8((u2 >> 16u) | (u3 << 16u), u3 >> 14u, qu_hi.w0, qu_hi.w1);
                moeg_q5_unpack8((u3 >> 24u) | (u4 << 8u), u4 >> 22u, qu_hi.w2, qu_hi.w3);
                device const float4* xv = reinterpret_cast<device const float4*>(x0_row + ulong(h * 32u));
                float4 x0 = xv[0], x1 = xv[1], x2 = xv[2], x3 = xv[3];
                float4 x4 = xv[4], x5 = xv[5], x6 = xv[6], x7 = xv[7];
                ag = moeg_fold16_factored(x0, x1, x2, x3, qg_lo, sc_g, bi_g, ag);
                ag = moeg_fold16_factored(x4, x5, x6, x7, qg_hi, sc_g, bi_g, ag);
                au = moeg_fold16_factored(x0, x1, x2, x3, qu_lo, sc_u, bi_u, au);
                au = moeg_fold16_factored(x4, x5, x6, x7, qu_hi, sc_u, bi_u, au);
            }
        } else if constexpr (FMT == MOE_FMT_Q4) {
            uint chunks8 = d / 8u;
            for (uint c8 = lane; c8 < chunks8; c8 += 32u) {
                uint g = c8 >> 3u;
                float sc_g = moeg_bf16_to_f32(sg_ptr[g]);
                float bi_g = moeg_bf16_to_f32(bg_ptr[g]);
                float sc_u = moeg_bf16_to_f32(su_ptr[g]);
                float bi_u = moeg_bf16_to_f32(bu_ptr[g]);
                float4 qg0, qg1, qu0, qu1;
                moeg_q4_unpack8_u1(wg_ptr[c8], qg0, qg1);
                moeg_q4_unpack8_u1(wu_ptr[c8], qu0, qu1);
                device const float4* xv = reinterpret_cast<device const float4*>(x0_row + ulong(c8 * 8u));
                float4 x0 = xv[0], x1 = xv[1];
                ag = moeg_fold8_factored(x0, x1, qg0, qg1, sc_g, bi_g, ag);
                au = moeg_fold8_factored(x0, x1, qu0, qu1, sc_u, bi_u, au);
            }
        } else {
            uint chunks16 = d / 16u;
            for (uint c16 = lane; c16 < chunks16; c16 += 32u) {
                uint g = c16 >> 2u;
                float sc_g = moeg_bf16_to_f32(sg_ptr[g]);
                float bi_g = moeg_bf16_to_f32(bg_ptr[g]);
                float sc_u = moeg_bf16_to_f32(su_ptr[g]);
                float bi_u = moeg_bf16_to_f32(bu_ptr[g]);
                MoeChunk16 qg = moeg_load_chunk16<FMT>(wg_ptr, c16);
                MoeChunk16 qu = moeg_load_chunk16<FMT>(wu_ptr, c16);
                device const float4* xv = reinterpret_cast<device const float4*>(x0_row + ulong(c16 * 16u));
                float4 x0 = xv[0], x1 = xv[1], x2 = xv[2], x3 = xv[3];
                ag = moeg_fold16_factored(x0, x1, x2, x3, qg, sc_g, bi_g, ag);
                au = moeg_fold16_factored(x0, x1, x2, x3, qu, sc_u, bi_u, au);
            }
        }
        float g_val = simd_sum(ag);
        float u_val = simd_sum(au);
        if (lane == 0u) {
            inter_out[ulong(tok_start) * ulong(p.intermediate_size) + ulong(inter_col)] =
                moeg_eval_pair(g_val, u_val, p.act_kind, p.gate_softcap, p.up_softcap);
        }
        return;
    }

    // Fast path 2 (`tok_cnt == 2`, ~22% of active experts at M=8 verify): scalar pair.
    if (tok_cnt == 2u) {
        device const float* x0_row = x + ulong(grouped_tokens[tok_start]) * ulong(d);
        device const float* x1_row = x + ulong(grouped_tokens[tok_start + 1u]) * ulong(d);
        float ag0 = 0.0f, ag1 = 0.0f;
        float au0 = 0.0f, au1 = 0.0f;
        if constexpr (FMT == MOE_FMT_Q5) {
            uint num_halves = groups_per_row * 2u;
            for (uint h = lane; h < num_halves; h += 32u) {
                uint g = h >> 1u;
                float sc_g = moeg_bf16_to_f32(sg_ptr[g]);
                float bi_g = moeg_bf16_to_f32(bg_ptr[g]);
                float sc_u = moeg_bf16_to_f32(su_ptr[g]);
                float bi_u = moeg_bf16_to_f32(bu_ptr[g]);
                uint wb = h * 5u;
                uint g0 = wg_ptr[wb + 0u], g1 = wg_ptr[wb + 1u], g2 = wg_ptr[wb + 2u],
                     g3 = wg_ptr[wb + 3u], g4 = wg_ptr[wb + 4u];
                uint u0 = wu_ptr[wb + 0u], u1 = wu_ptr[wb + 1u], u2 = wu_ptr[wb + 2u],
                     u3 = wu_ptr[wb + 3u], u4 = wu_ptr[wb + 4u];
                MoeChunk16 qg_lo, qg_hi, qu_lo, qu_hi;
                moeg_q5_unpack8(g0, (g0 >> 30u) | (g1 << 2u), qg_lo.w0, qg_lo.w1);
                moeg_q5_unpack8((g1 >> 8u) | (g2 << 24u), g2 >> 6u, qg_lo.w2, qg_lo.w3);
                moeg_q5_unpack8((g2 >> 16u) | (g3 << 16u), g3 >> 14u, qg_hi.w0, qg_hi.w1);
                moeg_q5_unpack8((g3 >> 24u) | (g4 << 8u), g4 >> 22u, qg_hi.w2, qg_hi.w3);
                moeg_q5_unpack8(u0, (u0 >> 30u) | (u1 << 2u), qu_lo.w0, qu_lo.w1);
                moeg_q5_unpack8((u1 >> 8u) | (u2 << 24u), u2 >> 6u, qu_lo.w2, qu_lo.w3);
                moeg_q5_unpack8((u2 >> 16u) | (u3 << 16u), u3 >> 14u, qu_hi.w0, qu_hi.w1);
                moeg_q5_unpack8((u3 >> 24u) | (u4 << 8u), u4 >> 22u, qu_hi.w2, qu_hi.w3);
                ulong koff = ulong(h * 32u);
                device const float4* xv0 = reinterpret_cast<device const float4*>(x0_row + koff);
                device const float4* xv1 = reinterpret_cast<device const float4*>(x1_row + koff);
                ag0 = moeg_fold16_factored(xv0[0], xv0[1], xv0[2], xv0[3], qg_lo, sc_g, bi_g, ag0);
                ag0 = moeg_fold16_factored(xv0[4], xv0[5], xv0[6], xv0[7], qg_hi, sc_g, bi_g, ag0);
                au0 = moeg_fold16_factored(xv0[0], xv0[1], xv0[2], xv0[3], qu_lo, sc_u, bi_u, au0);
                au0 = moeg_fold16_factored(xv0[4], xv0[5], xv0[6], xv0[7], qu_hi, sc_u, bi_u, au0);
                ag1 = moeg_fold16_factored(xv1[0], xv1[1], xv1[2], xv1[3], qg_lo, sc_g, bi_g, ag1);
                ag1 = moeg_fold16_factored(xv1[4], xv1[5], xv1[6], xv1[7], qg_hi, sc_g, bi_g, ag1);
                au1 = moeg_fold16_factored(xv1[0], xv1[1], xv1[2], xv1[3], qu_lo, sc_u, bi_u, au1);
                au1 = moeg_fold16_factored(xv1[4], xv1[5], xv1[6], xv1[7], qu_hi, sc_u, bi_u, au1);
            }
        } else if constexpr (FMT == MOE_FMT_Q4) {
            uint chunks8 = d / 8u;
            for (uint c8 = lane; c8 < chunks8; c8 += 32u) {
                uint g = c8 >> 3u;
                float sc_g = moeg_bf16_to_f32(sg_ptr[g]);
                float bi_g = moeg_bf16_to_f32(bg_ptr[g]);
                float sc_u = moeg_bf16_to_f32(su_ptr[g]);
                float bi_u = moeg_bf16_to_f32(bu_ptr[g]);
                float4 qg0, qg1, qu0, qu1;
                moeg_q4_unpack8_u1(wg_ptr[c8], qg0, qg1);
                moeg_q4_unpack8_u1(wu_ptr[c8], qu0, qu1);
                ulong koff = ulong(c8 * 8u);
                device const float4* xv0 = reinterpret_cast<device const float4*>(x0_row + koff);
                device const float4* xv1 = reinterpret_cast<device const float4*>(x1_row + koff);
                float4 a0 = xv0[0], a1 = xv0[1];
                float4 b0 = xv1[0], b1 = xv1[1];
                ag0 = moeg_fold8_factored(a0, a1, qg0, qg1, sc_g, bi_g, ag0);
                au0 = moeg_fold8_factored(a0, a1, qu0, qu1, sc_u, bi_u, au0);
                ag1 = moeg_fold8_factored(b0, b1, qg0, qg1, sc_g, bi_g, ag1);
                au1 = moeg_fold8_factored(b0, b1, qu0, qu1, sc_u, bi_u, au1);
            }
        } else {
            uint chunks16 = d / 16u;
            for (uint c16 = lane; c16 < chunks16; c16 += 32u) {
                uint g = c16 >> 2u;
                float sc_g = moeg_bf16_to_f32(sg_ptr[g]);
                float bi_g = moeg_bf16_to_f32(bg_ptr[g]);
                float sc_u = moeg_bf16_to_f32(su_ptr[g]);
                float bi_u = moeg_bf16_to_f32(bu_ptr[g]);
                MoeChunk16 qg = moeg_load_chunk16<FMT>(wg_ptr, c16);
                MoeChunk16 qu = moeg_load_chunk16<FMT>(wu_ptr, c16);
                ulong koff = ulong(c16 * 16u);
                device const float4* xv0 = reinterpret_cast<device const float4*>(x0_row + koff);
                device const float4* xv1 = reinterpret_cast<device const float4*>(x1_row + koff);
                float4 a0 = xv0[0], a1 = xv0[1], a2 = xv0[2], a3 = xv0[3];
                float4 b0 = xv1[0], b1 = xv1[1], b2 = xv1[2], b3 = xv1[3];
                ag0 = moeg_fold16_factored(a0, a1, a2, a3, qg, sc_g, bi_g, ag0);
                au0 = moeg_fold16_factored(a0, a1, a2, a3, qu, sc_u, bi_u, au0);
                ag1 = moeg_fold16_factored(b0, b1, b2, b3, qg, sc_g, bi_g, ag1);
                au1 = moeg_fold16_factored(b0, b1, b2, b3, qu, sc_u, bi_u, au1);
            }
        }
        float gv0 = simd_sum(ag0), uv0 = simd_sum(au0);
        float gv1 = simd_sum(ag1), uv1 = simd_sum(au1);
        if (lane == 0u) {
            inter_out[ulong(tok_start) * ulong(p.intermediate_size) + ulong(inter_col)] =
                moeg_eval_pair(gv0, uv0, p.act_kind, p.gate_softcap, p.up_softcap);
            inter_out[ulong(tok_start + 1u) * ulong(p.intermediate_size) + ulong(inter_col)] =
                moeg_eval_pair(gv1, uv1, p.act_kind, p.gate_softcap, p.up_softcap);
        }
        return;
    }

    // General path (`3 <= tok_cnt <= MAX_T`): pre-load token indices once and statically
    // unroll accumulators across `0..MAX_T` so registers never spill to device stack.
    uint toks[MAX_T];
    float acc_g[MAX_T];
    float acc_u[MAX_T];
    #pragma unroll
    for (uint t = 0u; t < MAX_T; ++t) {
        toks[t] = (t < tok_cnt) ? grouped_tokens[tok_start + t] : 0u;
        acc_g[t] = 0.0f;
        acc_u[t] = 0.0f;
    }

    if constexpr (FMT == MOE_FMT_Q5) {
        uint num_halves = groups_per_row * 2u;
        for (uint h = lane; h < num_halves; h += 32u) {
            uint g = h >> 1u;
            float sc_g = moeg_bf16_to_f32(sg_ptr[g]);
            float bi_g = moeg_bf16_to_f32(bg_ptr[g]);
            float sc_u = moeg_bf16_to_f32(su_ptr[g]);
            float bi_u = moeg_bf16_to_f32(bu_ptr[g]);
            uint wb = h * 5u;
            uint g0 = wg_ptr[wb + 0u], g1 = wg_ptr[wb + 1u], g2 = wg_ptr[wb + 2u],
                 g3 = wg_ptr[wb + 3u], g4 = wg_ptr[wb + 4u];
            uint u0 = wu_ptr[wb + 0u], u1 = wu_ptr[wb + 1u], u2 = wu_ptr[wb + 2u],
                 u3 = wu_ptr[wb + 3u], u4 = wu_ptr[wb + 4u];

            MoeChunk16 qg_lo, qg_hi, qu_lo, qu_hi;
            moeg_q5_unpack8(g0, (g0 >> 30u) | (g1 << 2u), qg_lo.w0, qg_lo.w1);
            moeg_q5_unpack8((g1 >> 8u) | (g2 << 24u), g2 >> 6u, qg_lo.w2, qg_lo.w3);
            moeg_q5_unpack8((g2 >> 16u) | (g3 << 16u), g3 >> 14u, qg_hi.w0, qg_hi.w1);
            moeg_q5_unpack8((g3 >> 24u) | (g4 << 8u), g4 >> 22u, qg_hi.w2, qg_hi.w3);

            moeg_q5_unpack8(u0, (u0 >> 30u) | (u1 << 2u), qu_lo.w0, qu_lo.w1);
            moeg_q5_unpack8((u1 >> 8u) | (u2 << 24u), u2 >> 6u, qu_lo.w2, qu_lo.w3);
            moeg_q5_unpack8((u2 >> 16u) | (u3 << 16u), u3 >> 14u, qu_hi.w0, qu_hi.w1);
            moeg_q5_unpack8((u3 >> 24u) | (u4 << 8u), u4 >> 22u, qu_hi.w2, qu_hi.w3);

            uint k_off = h * 32u;
            #pragma unroll
            for (uint t = 0u; t < MAX_T; ++t) {
                if (t < tok_cnt) {
                    device const float4* xv = reinterpret_cast<device const float4*>(
                        x + ulong(toks[t]) * ulong(d) + ulong(k_off)
                    );
                    float4 x0 = xv[0], x1 = xv[1], x2 = xv[2], x3 = xv[3];
                    float4 x4 = xv[4], x5 = xv[5], x6 = xv[6], x7 = xv[7];
                    acc_g[t] = moeg_fold16_factored(x0, x1, x2, x3, qg_lo, sc_g, bi_g, acc_g[t]);
                    acc_g[t] = moeg_fold16_factored(x4, x5, x6, x7, qg_hi, sc_g, bi_g, acc_g[t]);
                    acc_u[t] = moeg_fold16_factored(x0, x1, x2, x3, qu_lo, sc_u, bi_u, acc_u[t]);
                    acc_u[t] = moeg_fold16_factored(x4, x5, x6, x7, qu_hi, sc_u, bi_u, acc_u[t]);
                }
            }
        }
    } else if constexpr (FMT == MOE_FMT_Q4) {
        uint chunks8 = d / 8u;
        for (uint c8 = lane; c8 < chunks8; c8 += 32u) {
            uint g = c8 >> 3u;
            float sc_g = moeg_bf16_to_f32(sg_ptr[g]);
            float bi_g = moeg_bf16_to_f32(bg_ptr[g]);
            float sc_u = moeg_bf16_to_f32(su_ptr[g]);
            float bi_u = moeg_bf16_to_f32(bu_ptr[g]);
            float4 qg0, qg1, qu0, qu1;
            moeg_q4_unpack8_u1(wg_ptr[c8], qg0, qg1);
            moeg_q4_unpack8_u1(wu_ptr[c8], qu0, qu1);
            uint k_off = c8 * 8u;
            #pragma unroll
            for (uint t = 0u; t < MAX_T; ++t) {
                if (t < tok_cnt) {
                    device const float4* xv = reinterpret_cast<device const float4*>(
                        x + ulong(toks[t]) * ulong(d) + ulong(k_off)
                    );
                    float4 x0 = xv[0], x1 = xv[1];
                    acc_g[t] = moeg_fold8_factored(x0, x1, qg0, qg1, sc_g, bi_g, acc_g[t]);
                    acc_u[t] = moeg_fold8_factored(x0, x1, qu0, qu1, sc_u, bi_u, acc_u[t]);
                }
            }
        }
    } else {
        uint chunks16 = d / 16u;
        for (uint c16 = lane; c16 < chunks16; c16 += 32u) {
            uint g = c16 >> 2u;
            float sc_g = moeg_bf16_to_f32(sg_ptr[g]);
            float bi_g = moeg_bf16_to_f32(bg_ptr[g]);
            float sc_u = moeg_bf16_to_f32(su_ptr[g]);
            float bi_u = moeg_bf16_to_f32(bu_ptr[g]);

            MoeChunk16 qg = moeg_load_chunk16<FMT>(wg_ptr, c16);
            MoeChunk16 qu = moeg_load_chunk16<FMT>(wu_ptr, c16);

            uint k_off = c16 * 16u;
            #pragma unroll
            for (uint t = 0u; t < MAX_T; ++t) {
                if (t < tok_cnt) {
                    device const float4* xv = reinterpret_cast<device const float4*>(
                        x + ulong(toks[t]) * ulong(d) + ulong(k_off)
                    );
                    float4 x0 = xv[0], x1 = xv[1], x2 = xv[2], x3 = xv[3];
                    acc_g[t] = moeg_fold16_factored(x0, x1, x2, x3, qg, sc_g, bi_g, acc_g[t]);
                    acc_u[t] = moeg_fold16_factored(x0, x1, x2, x3, qu, sc_u, bi_u, acc_u[t]);
                }
            }
        }
    }

    #pragma unroll
    for (uint t = 0u; t < MAX_T; ++t) {
        if (t < tok_cnt) {
            float g_val = simd_sum(acc_g[t]);
            float u_val = simd_sum(acc_u[t]);
            if (lane == 0u) {
                inter_out[ulong(tok_start + t) * ulong(p.intermediate_size) + ulong(inter_col)] =
                    moeg_eval_pair(g_val, u_val, p.act_kind, p.gate_softcap, p.up_softcap);
            }
        }
    }
}

template <bool W_BF16, typename WT>
MOEG_INLINE void moeg_gemv_w13_situ_dense(device const float* x,
                                          device const WT* weight,
                                          device const uint* active_experts,
                                          device const uint* expert_offsets,
                                          device const uint* grouped_tokens,
                                          device float* inter_out,
                                          constant MoeExecParams& p,
                                          uint2 group,
                                          uint tid) {
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint inter_col = group.x * 4u + sg;
    if (inter_col >= p.intermediate_size) {
        return;
    }

    uint active_idx = group.y;
    uint eid = active_experts[active_idx];
    uint tok_start = expert_offsets[active_idx];
    uint tok_end = expert_offsets[active_idx + 1u];
    uint tok_cnt = tok_end - tok_start;
    if (tok_cnt == 0u) {
        return;
    }

    uint d = p.hidden_size;
    uint out_f = 2u * p.intermediate_size;
    ulong row_g = ulong(eid) * ulong(out_f) + ulong(2u * inter_col);
    device const WT* wg_ptr = weight + row_g * ulong(d);
    device const WT* wu_ptr = wg_ptr + ulong(d);

    for (uint base_t = 0u; base_t < tok_cnt; base_t += MOEG_MAX_GEMV_TOKENS) {
        uint chunk_t = min(tok_cnt - base_t, MOEG_MAX_GEMV_TOKENS);
        float acc_g[MOEG_MAX_GEMV_TOKENS];
        float acc_u[MOEG_MAX_GEMV_TOKENS];
        for (uint t = 0u; t < chunk_t; ++t) {
            acc_g[t] = 0.0f;
            acc_u[t] = 0.0f;
        }

        uint vec_end = d & ~3u;
        for (uint k = lane * 4u; k < vec_end; k += 128u) {
            float4 wg4, wu4;
            if constexpr (W_BF16) {
                ushort4 gb = *reinterpret_cast<device const packed_ushort4*>(wg_ptr + k);
                ushort4 ub = *reinterpret_cast<device const packed_ushort4*>(wu_ptr + k);
                wg4 = as_type<float4>(uint4(gb) << 16u);
                wu4 = as_type<float4>(uint4(ub) << 16u);
            } else {
                wg4 = *reinterpret_cast<device const packed_float4*>(wg_ptr + k);
                wu4 = *reinterpret_cast<device const packed_float4*>(wu_ptr + k);
            }
            for (uint t = 0u; t < chunk_t; ++t) {
                uint tok = grouped_tokens[tok_start + base_t + t];
                float4 xv = *reinterpret_cast<device const packed_float4*>(
                    x + ulong(tok) * ulong(d) + ulong(k)
                );
                float4 pg = xv * wg4;
                float4 pu = xv * wu4;
                acc_g[t] += (pg.x + pg.y) + (pg.z + pg.w);
                acc_u[t] += (pu.x + pu.y) + (pu.z + pu.w);
            }
        }
        for (uint k = vec_end + lane; k < d; k += 32u) {
            float wg_s = W_BF16 ? moeg_bf16_to_f32(ushort(wg_ptr[k])) : float(wg_ptr[k]);
            float wu_s = W_BF16 ? moeg_bf16_to_f32(ushort(wu_ptr[k])) : float(wu_ptr[k]);
            for (uint t = 0u; t < chunk_t; ++t) {
                uint tok = grouped_tokens[tok_start + base_t + t];
                float xv = x[ulong(tok) * ulong(d) + ulong(k)];
                acc_g[t] = fma(xv, wg_s, acc_g[t]);
                acc_u[t] = fma(xv, wu_s, acc_u[t]);
            }
        }

        for (uint t = 0u; t < chunk_t; ++t) {
            float g_val = simd_sum(acc_g[t]);
            float u_val = simd_sum(acc_u[t]);
            if (lane == 0u) {
                inter_out[ulong(tok_start + base_t + t) * ulong(p.intermediate_size) + ulong(inter_col)] =
                    moeg_eval_pair(g_val, u_val, p.act_kind, p.gate_softcap, p.up_softcap);
            }
        }
    }
}

// Dedicated `M = 1` single-token decode Indirect Grouped MoE `w2` GEMV.
// Each simdgroup owns 2 output columns (`8` cols per 128-thread TG), reusing each
// intermediate activation load across 2 rows with pure scalar accumulators.
template <uint FMT>
MOEG_INLINE void moeg_gemv_w2_affine_r1(device const float* inter_in,
                                        device const uint* packed,
                                        device const ushort* scales,
                                        device const ushort* biases,
                                        device const uint* active_experts,
                                        device const uint* expert_offsets,
                                        device const float* grouped_weights,
                                        device float* expert_y,
                                        constant MoeExecParams& p,
                                        uint2 group,
                                        uint tid) {
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint col0 = group.x * 8u + sg * 2u;
    if (col0 >= p.hidden_size) {
        return;
    }
    bool has_col1 = (col0 + 1u) < p.hidden_size;
    uint col1 = has_col1 ? (col0 + 1u) : col0;

    uint active_idx = group.y;
    uint eid = active_experts[active_idx];
    uint tok_start = expert_offsets[active_idx];
    uint tok_end = expert_offsets[active_idx + 1u];
    if (tok_end <= tok_start) {
        return;
    }

    uint in_f = p.intermediate_size;
    uint groups_per_row = in_f / 64u;
    uint words_per_group = (FMT == MOE_FMT_Q4) ? 8u
                         : (FMT == MOE_FMT_Q5) ? 10u
                         : (FMT == MOE_FMT_Q6) ? 12u
                                               : 16u;
    ulong words_per_row = ulong(groups_per_row) * ulong(words_per_group);
    ulong exp_base = ulong(eid) * ulong(p.hidden_size);
    ulong row0 = exp_base + ulong(col0);
    ulong row1 = exp_base + ulong(col1);

    device const uint* w0_ptr = packed + row0 * words_per_row;
    device const ushort* s0_ptr = scales + row0 * ulong(groups_per_row);
    device const ushort* b0_ptr = biases + row0 * ulong(groups_per_row);

    device const uint* w1_ptr = packed + row1 * words_per_row;
    device const ushort* s1_ptr = scales + row1 * ulong(groups_per_row);
    device const ushort* b1_ptr = biases + row1 * ulong(groups_per_row);

    device const float* x_row = inter_in + ulong(tok_start) * ulong(in_f);
    float a0 = 0.0f;
    float a1 = 0.0f;

    if constexpr (FMT == MOE_FMT_Q5) {
        uint num_halves = groups_per_row * 2u;
        for (uint h = lane; h < num_halves; h += 32u) {
            uint g = h >> 1u;
            uint wb = h * 5u;
            device const float4* xv = reinterpret_cast<device const float4*>(x_row + ulong(h * 32u));
            float4 x0 = xv[0], x1 = xv[1], x2 = xv[2], x3 = xv[3];
            float4 x4 = xv[4], x5 = xv[5], x6 = xv[6], x7 = xv[7];
            {
                float sc = moeg_bf16_to_f32(s0_ptr[g]);
                float bi = moeg_bf16_to_f32(b0_ptr[g]);
                uint u0 = w0_ptr[wb + 0u], u1 = w0_ptr[wb + 1u], u2 = w0_ptr[wb + 2u],
                     u3 = w0_ptr[wb + 3u], u4 = w0_ptr[wb + 4u];
                MoeChunk16 q_lo, q_hi;
                moeg_q5_unpack8(u0, (u0 >> 30u) | (u1 << 2u), q_lo.w0, q_lo.w1);
                moeg_q5_unpack8((u1 >> 8u) | (u2 << 24u), u2 >> 6u, q_lo.w2, q_lo.w3);
                moeg_q5_unpack8((u2 >> 16u) | (u3 << 16u), u3 >> 14u, q_hi.w0, q_hi.w1);
                moeg_q5_unpack8((u3 >> 24u) | (u4 << 8u), u4 >> 22u, q_hi.w2, q_hi.w3);
                a0 = moeg_fold16_factored(x0, x1, x2, x3, q_lo, sc, bi, a0);
                a0 = moeg_fold16_factored(x4, x5, x6, x7, q_hi, sc, bi, a0);
            }
            if (has_col1) {
                float sc = moeg_bf16_to_f32(s1_ptr[g]);
                float bi = moeg_bf16_to_f32(b1_ptr[g]);
                uint u0 = w1_ptr[wb + 0u], u1 = w1_ptr[wb + 1u], u2 = w1_ptr[wb + 2u],
                     u3 = w1_ptr[wb + 3u], u4 = w1_ptr[wb + 4u];
                MoeChunk16 q_lo, q_hi;
                moeg_q5_unpack8(u0, (u0 >> 30u) | (u1 << 2u), q_lo.w0, q_lo.w1);
                moeg_q5_unpack8((u1 >> 8u) | (u2 << 24u), u2 >> 6u, q_lo.w2, q_lo.w3);
                moeg_q5_unpack8((u2 >> 16u) | (u3 << 16u), u3 >> 14u, q_hi.w0, q_hi.w1);
                moeg_q5_unpack8((u3 >> 24u) | (u4 << 8u), u4 >> 22u, q_hi.w2, q_hi.w3);
                a1 = moeg_fold16_factored(x0, x1, x2, x3, q_lo, sc, bi, a1);
                a1 = moeg_fold16_factored(x4, x5, x6, x7, q_hi, sc, bi, a1);
            }
        }
    } else {
        uint chunks16 = in_f / 16u;
        for (uint c16 = lane; c16 < chunks16; c16 += 32u) {
            uint g = c16 >> 2u;
            device const float4* xv = reinterpret_cast<device const float4*>(x_row + ulong(c16 * 16u));
            float4 x0 = xv[0], x1 = xv[1], x2 = xv[2], x3 = xv[3];

            MoeChunk16 q0 = moeg_load_chunk16<FMT>(w0_ptr, c16);
            a0 = moeg_fold16_factored(
                x0, x1, x2, x3, q0, moeg_bf16_to_f32(s0_ptr[g]), moeg_bf16_to_f32(b0_ptr[g]), a0
            );
            if (has_col1) {
                MoeChunk16 q1 = moeg_load_chunk16<FMT>(w1_ptr, c16);
                a1 = moeg_fold16_factored(
                    x0, x1, x2, x3, q1, moeg_bf16_to_f32(s1_ptr[g]), moeg_bf16_to_f32(b1_ptr[g]), a1
                );
            }
        }
    }

    float sum0 = simd_sum(a0);
    float sum1 = simd_sum(a1);
    if (lane == 0u) {
        float rw = grouped_weights[tok_start];
        ulong dst_base = ulong(tok_start) * ulong(p.hidden_size);
        expert_y[dst_base + ulong(col0)] = sum0 * rw;
        if (has_col1) {
            expert_y[dst_base + ulong(col1)] = sum1 * rw;
        }
    }
}

template <uint FMT, uint MAX_T>
MOEG_INLINE void moeg_gemv_w2_affine(device const float* inter_in,
                                     device const uint* packed,
                                     device const ushort* scales,
                                     device const ushort* biases,
                                     device const uint* active_experts,
                                     device const uint* expert_offsets,
                                     device const float* grouped_weights,
                                     device float* expert_y,
                                     constant MoeExecParams& p,
                                     uint2 group,
                                     uint tid) {
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint d_col = group.x * 4u + sg;
    if (d_col >= p.hidden_size) {
        return;
    }

    uint active_idx = group.y;
    uint eid = active_experts[active_idx];
    uint tok_start = expert_offsets[active_idx];
    uint tok_end = expert_offsets[active_idx + 1u];
    uint tok_cnt = min(tok_end - tok_start, MAX_T);
    if (tok_cnt == 0u) {
        return;
    }

    uint in_f = p.intermediate_size;
    uint groups_per_row = in_f / 64u;
    uint words_per_group = (FMT == MOE_FMT_Q4) ? 8u
                         : (FMT == MOE_FMT_Q5) ? 10u
                         : (FMT == MOE_FMT_Q6) ? 12u
                                               : 16u;
    ulong words_per_row = ulong(groups_per_row) * ulong(words_per_group);
    ulong row_idx = ulong(eid) * ulong(p.hidden_size) + ulong(d_col);

    device const uint* w_ptr = packed + row_idx * words_per_row;
    device const ushort* s_ptr = scales + row_idx * ulong(groups_per_row);
    device const ushort* b_ptr = biases + row_idx * ulong(groups_per_row);

    // Fast path 1 (`tok_cnt == 1`): pure scalar accumulator.
    if (tok_cnt == 1u) {
        device const float* x0_row = inter_in + ulong(tok_start) * ulong(in_f);
        float a0 = 0.0f;
        if constexpr (FMT == MOE_FMT_Q5) {
            uint num_halves = groups_per_row * 2u;
            for (uint h = lane; h < num_halves; h += 32u) {
                uint g = h >> 1u;
                float sc = moeg_bf16_to_f32(s_ptr[g]);
                float bi = moeg_bf16_to_f32(b_ptr[g]);
                uint wb = h * 5u;
                uint u0 = w_ptr[wb + 0u], u1 = w_ptr[wb + 1u], u2 = w_ptr[wb + 2u],
                     u3 = w_ptr[wb + 3u], u4 = w_ptr[wb + 4u];
                MoeChunk16 q_lo, q_hi;
                moeg_q5_unpack8(u0, (u0 >> 30u) | (u1 << 2u), q_lo.w0, q_lo.w1);
                moeg_q5_unpack8((u1 >> 8u) | (u2 << 24u), u2 >> 6u, q_lo.w2, q_lo.w3);
                moeg_q5_unpack8((u2 >> 16u) | (u3 << 16u), u3 >> 14u, q_hi.w0, q_hi.w1);
                moeg_q5_unpack8((u3 >> 24u) | (u4 << 8u), u4 >> 22u, q_hi.w2, q_hi.w3);
                device const float4* xv = reinterpret_cast<device const float4*>(x0_row + ulong(h * 32u));
                a0 = moeg_fold16_factored(xv[0], xv[1], xv[2], xv[3], q_lo, sc, bi, a0);
                a0 = moeg_fold16_factored(xv[4], xv[5], xv[6], xv[7], q_hi, sc, bi, a0);
            }
        } else {
            uint chunks16 = in_f / 16u;
            for (uint c16 = lane; c16 < chunks16; c16 += 32u) {
                uint g = c16 >> 2u;
                float sc = moeg_bf16_to_f32(s_ptr[g]);
                float bi = moeg_bf16_to_f32(b_ptr[g]);
                MoeChunk16 q = moeg_load_chunk16<FMT>(w_ptr, c16);
                device const float4* xv = reinterpret_cast<device const float4*>(x0_row + ulong(c16 * 16u));
                a0 = moeg_fold16_factored(xv[0], xv[1], xv[2], xv[3], q, sc, bi, a0);
            }
        }
        float sum = simd_sum(a0);
        if (lane == 0u) {
            expert_y[ulong(tok_start) * ulong(p.hidden_size) + ulong(d_col)] =
                sum * grouped_weights[tok_start];
        }
        return;
    }

    // Fast path 2 (`tok_cnt == 2`): scalar pair.
    if (tok_cnt == 2u) {
        device const float* x0_row = inter_in + ulong(tok_start) * ulong(in_f);
        device const float* x1_row = inter_in + ulong(tok_start + 1u) * ulong(in_f);
        float a0 = 0.0f;
        float a1 = 0.0f;
        if constexpr (FMT == MOE_FMT_Q5) {
            uint num_halves = groups_per_row * 2u;
            for (uint h = lane; h < num_halves; h += 32u) {
                uint g = h >> 1u;
                float sc = moeg_bf16_to_f32(s_ptr[g]);
                float bi = moeg_bf16_to_f32(b_ptr[g]);
                uint wb = h * 5u;
                uint u0 = w_ptr[wb + 0u], u1 = w_ptr[wb + 1u], u2 = w_ptr[wb + 2u],
                     u3 = w_ptr[wb + 3u], u4 = w_ptr[wb + 4u];
                MoeChunk16 q_lo, q_hi;
                moeg_q5_unpack8(u0, (u0 >> 30u) | (u1 << 2u), q_lo.w0, q_lo.w1);
                moeg_q5_unpack8((u1 >> 8u) | (u2 << 24u), u2 >> 6u, q_lo.w2, q_lo.w3);
                moeg_q5_unpack8((u2 >> 16u) | (u3 << 16u), u3 >> 14u, q_hi.w0, q_hi.w1);
                moeg_q5_unpack8((u3 >> 24u) | (u4 << 8u), u4 >> 22u, q_hi.w2, q_hi.w3);
                ulong koff = ulong(h * 32u);
                device const float4* xv0 = reinterpret_cast<device const float4*>(x0_row + koff);
                device const float4* xv1 = reinterpret_cast<device const float4*>(x1_row + koff);
                a0 = moeg_fold16_factored(xv0[0], xv0[1], xv0[2], xv0[3], q_lo, sc, bi, a0);
                a0 = moeg_fold16_factored(xv0[4], xv0[5], xv0[6], xv0[7], q_hi, sc, bi, a0);
                a1 = moeg_fold16_factored(xv1[0], xv1[1], xv1[2], xv1[3], q_lo, sc, bi, a1);
                a1 = moeg_fold16_factored(xv1[4], xv1[5], xv1[6], xv1[7], q_hi, sc, bi, a1);
            }
        } else {
            uint chunks16 = in_f / 16u;
            for (uint c16 = lane; c16 < chunks16; c16 += 32u) {
                uint g = c16 >> 2u;
                float sc = moeg_bf16_to_f32(s_ptr[g]);
                float bi = moeg_bf16_to_f32(b_ptr[g]);
                MoeChunk16 q = moeg_load_chunk16<FMT>(w_ptr, c16);
                ulong koff = ulong(c16 * 16u);
                device const float4* xv0 = reinterpret_cast<device const float4*>(x0_row + koff);
                device const float4* xv1 = reinterpret_cast<device const float4*>(x1_row + koff);
                a0 = moeg_fold16_factored(xv0[0], xv0[1], xv0[2], xv0[3], q, sc, bi, a0);
                a1 = moeg_fold16_factored(xv1[0], xv1[1], xv1[2], xv1[3], q, sc, bi, a1);
            }
        }
        float s0 = simd_sum(a0);
        float s1 = simd_sum(a1);
        if (lane == 0u) {
            expert_y[ulong(tok_start) * ulong(p.hidden_size) + ulong(d_col)] =
                s0 * grouped_weights[tok_start];
            expert_y[ulong(tok_start + 1u) * ulong(p.hidden_size) + ulong(d_col)] =
                s1 * grouped_weights[tok_start + 1u];
        }
        return;
    }

    float acc[MAX_T];
    #pragma unroll
    for (uint t = 0u; t < MAX_T; ++t) {
        acc[t] = 0.0f;
    }

    // Sub-group splitting (`32`-weight halves for Q5, `4`-weight chunks for Q4, `16`-weight chunks for Q6/Q8)
    // keeps all 32 SIMD lanes busy even when `intermediate_size / 64 < 32` (e.g. `1152 / 4 = 288 = 9 * 32`).
    if constexpr (FMT == MOE_FMT_Q5) {
        uint num_halves = groups_per_row * 2u;
        for (uint h = lane; h < num_halves; h += 32u) {
            uint g = h >> 1u;
            float sc = moeg_bf16_to_f32(s_ptr[g]);
            float bi = moeg_bf16_to_f32(b_ptr[g]);
            uint wb = h * 5u;
            uint u0 = w_ptr[wb + 0u], u1 = w_ptr[wb + 1u], u2 = w_ptr[wb + 2u],
                 u3 = w_ptr[wb + 3u], u4 = w_ptr[wb + 4u];
            MoeChunk16 q_lo, q_hi;
            moeg_q5_unpack8(u0, (u0 >> 30u) | (u1 << 2u), q_lo.w0, q_lo.w1);
            moeg_q5_unpack8((u1 >> 8u) | (u2 << 24u), u2 >> 6u, q_lo.w2, q_lo.w3);
            moeg_q5_unpack8((u2 >> 16u) | (u3 << 16u), u3 >> 14u, q_hi.w0, q_hi.w1);
            moeg_q5_unpack8((u3 >> 24u) | (u4 << 8u), u4 >> 22u, q_hi.w2, q_hi.w3);

            uint k_off = h * 32u;
            #pragma unroll
            for (uint t = 0u; t < MAX_T; ++t) {
                if (t < tok_cnt) {
                    device const float4* xv = reinterpret_cast<device const float4*>(
                        inter_in + ulong(tok_start + t) * ulong(in_f) + ulong(k_off)
                    );
                    acc[t] = moeg_fold16_factored(xv[0], xv[1], xv[2], xv[3], q_lo, sc, bi, acc[t]);
                    acc[t] = moeg_fold16_factored(xv[4], xv[5], xv[6], xv[7], q_hi, sc, bi, acc[t]);
                }
            }
        }
    } else {
        uint chunks16 = in_f / 16u;
        for (uint c16 = lane; c16 < chunks16; c16 += 32u) {
            uint g = c16 >> 2u;
            float sc = moeg_bf16_to_f32(s_ptr[g]);
            float bi = moeg_bf16_to_f32(b_ptr[g]);
            MoeChunk16 q = moeg_load_chunk16<FMT>(w_ptr, c16);
            uint k_off = c16 * 16u;
            #pragma unroll
            for (uint t = 0u; t < MAX_T; ++t) {
                if (t < tok_cnt) {
                    device const float4* xv = reinterpret_cast<device const float4*>(
                        inter_in + ulong(tok_start + t) * ulong(in_f) + ulong(k_off)
                    );
                    acc[t] = moeg_fold16_factored(xv[0], xv[1], xv[2], xv[3], q, sc, bi, acc[t]);
                }
            }
        }
    }

    #pragma unroll
    for (uint t = 0u; t < MAX_T; ++t) {
        if (t < tok_cnt) {
            float sum = simd_sum(acc[t]);
            if (lane == 0u) {
                uint gp = tok_start + t;
                expert_y[ulong(gp) * ulong(p.hidden_size) + ulong(d_col)] =
                    sum * grouped_weights[gp];
            }
        }
    }
}

template <bool W_BF16, typename WT>
MOEG_INLINE void moeg_gemv_w2_dense(device const float* inter_in,
                                    device const WT* weight,
                                    device const uint* active_experts,
                                    device const uint* expert_offsets,
                                    device const float* grouped_weights,
                                    device float* expert_y,
                                    constant MoeExecParams& p,
                                    uint2 group,
                                    uint tid) {
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint d_col = group.x * 4u + sg;
    if (d_col >= p.hidden_size) {
        return;
    }

    uint active_idx = group.y;
    uint eid = active_experts[active_idx];
    uint tok_start = expert_offsets[active_idx];
    uint tok_end = expert_offsets[active_idx + 1u];
    uint tok_cnt = tok_end - tok_start;
    if (tok_cnt == 0u) {
        return;
    }

    uint in_f = p.intermediate_size;
    ulong row_idx = ulong(eid) * ulong(p.hidden_size) + ulong(d_col);
    device const WT* w_ptr = weight + row_idx * ulong(in_f);

    for (uint base_t = 0u; base_t < tok_cnt; base_t += MOEG_MAX_GEMV_TOKENS) {
        uint chunk_t = min(tok_cnt - base_t, MOEG_MAX_GEMV_TOKENS);
        float acc[MOEG_MAX_GEMV_TOKENS];
        for (uint t = 0u; t < chunk_t; ++t) {
            acc[t] = 0.0f;
        }

        uint vec_end = in_f & ~3u;
        for (uint k = lane * 4u; k < vec_end; k += 128u) {
            float4 w4;
            if constexpr (W_BF16) {
                ushort4 wb = *reinterpret_cast<device const packed_ushort4*>(w_ptr + k);
                w4 = as_type<float4>(uint4(wb) << 16u);
            } else {
                w4 = *reinterpret_cast<device const packed_float4*>(w_ptr + k);
            }
            for (uint t = 0u; t < chunk_t; ++t) {
                float4 xv = *reinterpret_cast<device const packed_float4*>(
                    inter_in + ulong(tok_start + base_t + t) * ulong(in_f) + ulong(k)
                );
                float4 pr = xv * w4;
                acc[t] += (pr.x + pr.y) + (pr.z + pr.w);
            }
        }
        for (uint k = vec_end + lane; k < in_f; k += 32u) {
            float ws = W_BF16 ? moeg_bf16_to_f32(ushort(w_ptr[k])) : float(w_ptr[k]);
            for (uint t = 0u; t < chunk_t; ++t) {
                float xv = inter_in[ulong(tok_start + base_t + t) * ulong(in_f) + ulong(k)];
                acc[t] = fma(xv, ws, acc[t]);
            }
        }

        for (uint t = 0u; t < chunk_t; ++t) {
            float sum = simd_sum(acc[t]);
            if (lane == 0u) {
                uint gp = tok_start + base_t + t;
                expert_y[ulong(gp) * ulong(p.hidden_size) + ulong(d_col)] =
                    sum * grouped_weights[gp];
            }
        }
    }
}

#define DEFINE_MOE_GEMV_AFFINE(SUFFIX, FMT_ENUM)                                                \
    kernel void moe_gemv_w13_situ_##SUFFIX(                                                     \
        device const float* x [[buffer(0)]],                                                    \
        device const uint* packed [[buffer(1)]],                                                \
        device const ushort* scales [[buffer(2)]],                                              \
        device const ushort* biases [[buffer(3)]],                                              \
        device const uint* active_experts [[buffer(4)]],                                        \
        device const uint* expert_offsets [[buffer(5)]],                                        \
        device const uint* grouped_tokens [[buffer(6)]],                                        \
        device float* inter_out [[buffer(7)]],                                                  \
        constant MoeExecParams& p [[buffer(8)]],                                                \
        uint2 group [[threadgroup_position_in_grid]],                                           \
        uint tid [[thread_index_in_threadgroup]]                                                \
    ) {                                                                                         \
        moeg_gemv_w13_situ_affine<FMT_ENUM, MOEG_MAX_GEMV_TOKENS>(                              \
            x, packed, scales, biases, active_experts, expert_offsets, grouped_tokens,          \
            inter_out, p, group, tid                                                            \
        );                                                                                      \
    }                                                                                           \
    kernel void moe_gemv_w2_##SUFFIX(                                                           \
        device const float* inter_in [[buffer(0)]],                                             \
        device const uint* packed [[buffer(1)]],                                                \
        device const ushort* scales [[buffer(2)]],                                              \
        device const ushort* biases [[buffer(3)]],                                              \
        device const uint* active_experts [[buffer(4)]],                                        \
        device const uint* expert_offsets [[buffer(5)]],                                        \
        device const float* grouped_weights [[buffer(6)]],                                      \
        device float* expert_y [[buffer(7)]],                                                   \
        constant MoeExecParams& p [[buffer(8)]],                                                \
        uint2 group [[threadgroup_position_in_grid]],                                           \
        uint tid [[thread_index_in_threadgroup]]                                                \
    ) {                                                                                         \
        moeg_gemv_w2_affine<FMT_ENUM, MOEG_MAX_GEMV_TOKENS>(                                    \
            inter_in, packed, scales, biases, active_experts, expert_offsets, grouped_weights,  \
            expert_y, p, group, tid                                                             \
        );                                                                                      \
    }                                                                                           \
    kernel void moe_gemv_w13_situ_##SUFFIX##_r1(                                                \
        device const float* x [[buffer(0)]],                                                    \
        device const uint* packed [[buffer(1)]],                                                \
        device const ushort* scales [[buffer(2)]],                                              \
        device const ushort* biases [[buffer(3)]],                                              \
        device const uint* active_experts [[buffer(4)]],                                        \
        device const uint* expert_offsets [[buffer(5)]],                                        \
        device const uint* grouped_tokens [[buffer(6)]],                                        \
        device float* inter_out [[buffer(7)]],                                                  \
        constant MoeExecParams& p [[buffer(8)]],                                                \
        uint2 group [[threadgroup_position_in_grid]],                                           \
        uint tid [[thread_index_in_threadgroup]]                                                \
    ) {                                                                                         \
        moeg_gemv_w13_situ_affine_r1<FMT_ENUM>(                                                 \
            x, packed, scales, biases, active_experts, expert_offsets, grouped_tokens,          \
            inter_out, p, group, tid                                                            \
        );                                                                                      \
    }                                                                                           \
    kernel void moe_gemv_w2_##SUFFIX##_r1(                                                      \
        device const float* inter_in [[buffer(0)]],                                             \
        device const uint* packed [[buffer(1)]],                                                \
        device const ushort* scales [[buffer(2)]],                                              \
        device const ushort* biases [[buffer(3)]],                                              \
        device const uint* active_experts [[buffer(4)]],                                        \
        device const uint* expert_offsets [[buffer(5)]],                                        \
        device const float* grouped_weights [[buffer(6)]],                                      \
        device float* expert_y [[buffer(7)]],                                                   \
        constant MoeExecParams& p [[buffer(8)]],                                                \
        uint2 group [[threadgroup_position_in_grid]],                                           \
        uint tid [[thread_index_in_threadgroup]]                                                \
    ) {                                                                                         \
        moeg_gemv_w2_affine_r1<FMT_ENUM>(                                                       \
            inter_in, packed, scales, biases, active_experts, expert_offsets, grouped_weights,  \
            expert_y, p, group, tid                                                             \
        );                                                                                      \
    }                                                                                           \
    kernel void moe_gemv_w13_situ_##SUFFIX##_r8(                                                \
        device const float* x [[buffer(0)]],                                                    \
        device const uint* packed [[buffer(1)]],                                                \
        device const ushort* scales [[buffer(2)]],                                              \
        device const ushort* biases [[buffer(3)]],                                              \
        device const uint* active_experts [[buffer(4)]],                                        \
        device const uint* expert_offsets [[buffer(5)]],                                        \
        device const uint* grouped_tokens [[buffer(6)]],                                        \
        device float* inter_out [[buffer(7)]],                                                  \
        constant MoeExecParams& p [[buffer(8)]],                                                \
        uint2 group [[threadgroup_position_in_grid]],                                           \
        uint tid [[thread_index_in_threadgroup]]                                                \
    ) {                                                                                         \
        moeg_gemv_w13_situ_affine<FMT_ENUM, 8u>(                                                \
            x, packed, scales, biases, active_experts, expert_offsets, grouped_tokens,          \
            inter_out, p, group, tid                                                            \
        );                                                                                      \
    }                                                                                           \
    kernel void moe_gemv_w2_##SUFFIX##_r8(                                                      \
        device const float* inter_in [[buffer(0)]],                                             \
        device const uint* packed [[buffer(1)]],                                                \
        device const ushort* scales [[buffer(2)]],                                              \
        device const ushort* biases [[buffer(3)]],                                              \
        device const uint* active_experts [[buffer(4)]],                                        \
        device const uint* expert_offsets [[buffer(5)]],                                        \
        device const float* grouped_weights [[buffer(6)]],                                      \
        device float* expert_y [[buffer(7)]],                                                   \
        constant MoeExecParams& p [[buffer(8)]],                                                \
        uint2 group [[threadgroup_position_in_grid]],                                           \
        uint tid [[thread_index_in_threadgroup]]                                                \
    ) {                                                                                         \
        moeg_gemv_w2_affine<FMT_ENUM, 8u>(                                                      \
            inter_in, packed, scales, biases, active_experts, expert_offsets, grouped_weights,  \
            expert_y, p, group, tid                                                             \
        );                                                                                      \
    }

DEFINE_MOE_GEMV_AFFINE(q4, MOE_FMT_Q4)
DEFINE_MOE_GEMV_AFFINE(q5, MOE_FMT_Q5)
DEFINE_MOE_GEMV_AFFINE(q6, MOE_FMT_Q6)
DEFINE_MOE_GEMV_AFFINE(q8, MOE_FMT_Q8)

// Multi-column (`2` intermediate columns = `4` gate/up rows per simdgroup, `8` cols/TG) Q4G64
// Indirect Grouped MoE `w13 + SITU/SwiGLU` GEMV (`M <= MAX_T`), halving activation memory traffic
// and threadgroup dispatch count across all Apple Silicon tiers.
template <uint MAX_T>
MOEG_INLINE void moeg_gemv_w13_situ_q4_c2_impl(device const float* x,
                                               device const uint* packed,
                                               device const ushort* scales,
                                               device const ushort* biases,
                                               device const uint* active_experts,
                                               device const uint* expert_offsets,
                                               device const uint* grouped_tokens,
                                               device float* inter_out,
                                               constant MoeExecParams& p,
                                               uint2 group,
                                               uint tid) {
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint col0 = group.x * 8u + sg * 2u;
    if (col0 >= p.intermediate_size) {
        return;
    }
    bool has_col1 = (col0 + 1u) < p.intermediate_size;
    uint col1 = has_col1 ? (col0 + 1u) : col0;

    uint active_idx = group.y;
    uint eid = active_experts[active_idx];
    uint tok_start = expert_offsets[active_idx];
    uint tok_end = expert_offsets[active_idx + 1u];
    uint tok_cnt = min(tok_end - tok_start, MAX_T);
    if (tok_cnt == 0u) {
        return;
    }

    uint d = p.hidden_size;
    uint out_f = 2u * p.intermediate_size;
    uint groups_per_row = d >> 6u;
    ulong words_per_row = ulong(groups_per_row) * 8ul;
    ulong exp_base = ulong(eid) * ulong(out_f);

    ulong rg0 = exp_base + ulong(2u * col0);
    ulong ru0 = rg0 + 1ul;
    ulong rg1 = exp_base + ulong(2u * col1);
    ulong ru1 = rg1 + 1ul;

    device const uint* wg0 = packed + rg0 * words_per_row;
    device const uint* wu0 = packed + ru0 * words_per_row;
    device const ushort* sg0 = scales + rg0 * ulong(groups_per_row);
    device const ushort* su0 = scales + ru0 * ulong(groups_per_row);
    device const ushort* bg0 = biases + rg0 * ulong(groups_per_row);
    device const ushort* bu0 = biases + ru0 * ulong(groups_per_row);

    device const uint* wg1 = packed + rg1 * words_per_row;
    device const uint* wu1 = packed + ru1 * words_per_row;
    device const ushort* sg1 = scales + rg1 * ulong(groups_per_row);
    device const ushort* su1 = scales + ru1 * ulong(groups_per_row);
    device const ushort* bg1 = biases + rg1 * ulong(groups_per_row);
    device const ushort* bu1 = biases + ru1 * ulong(groups_per_row);

    uint chunks8 = d >> 3u;

    if (tok_cnt == 1u) {
        device const float* x0_row = x + ulong(grouped_tokens[tok_start]) * ulong(d);
        float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
        for (uint c8 = lane; c8 < chunks8; c8 += 32u) {
            uint g = c8 >> 3u;
            device const float4* xv = reinterpret_cast<device const float4*>(x0_row + ulong(c8 * 8u));
            float4 x0 = xv[0], x1 = xv[1];

            float4 qg0_0, qg0_1, qu0_0, qu0_1;
            moeg_q4_unpack8_u1(wg0[c8], qg0_0, qg0_1);
            moeg_q4_unpack8_u1(wu0[c8], qu0_0, qu0_1);
            ag0 = moeg_fold8_factored(x0, x1, qg0_0, qg0_1, moeg_bf16_to_f32(sg0[g]), moeg_bf16_to_f32(bg0[g]), ag0);
            au0 = moeg_fold8_factored(x0, x1, qu0_0, qu0_1, moeg_bf16_to_f32(su0[g]), moeg_bf16_to_f32(bu0[g]), au0);

            if (has_col1) {
                float4 qg1_0, qg1_1, qu1_0, qu1_1;
                moeg_q4_unpack8_u1(wg1[c8], qg1_0, qg1_1);
                moeg_q4_unpack8_u1(wu1[c8], qu1_0, qu1_1);
                ag1 = moeg_fold8_factored(x0, x1, qg1_0, qg1_1, moeg_bf16_to_f32(sg1[g]), moeg_bf16_to_f32(bg1[g]), ag1);
                au1 = moeg_fold8_factored(x0, x1, qu1_0, qu1_1, moeg_bf16_to_f32(su1[g]), moeg_bf16_to_f32(bu1[g]), au1);
            }
        }
        float gv0 = simd_sum(ag0), uv0 = simd_sum(au0);
        float gv1 = simd_sum(ag1), uv1 = simd_sum(au1);
        if (lane == 0u) {
            ulong dst_base = ulong(tok_start) * ulong(p.intermediate_size);
            inter_out[dst_base + ulong(col0)] =
                moeg_eval_pair(gv0, uv0, p.act_kind, p.gate_softcap, p.up_softcap);
            if (has_col1) {
                inter_out[dst_base + ulong(col1)] =
                    moeg_eval_pair(gv1, uv1, p.act_kind, p.gate_softcap, p.up_softcap);
            }
        }
        return;
    }

    if (tok_cnt == 2u) {
        device const float* x0_row = x + ulong(grouped_tokens[tok_start]) * ulong(d);
        device const float* x1_row = x + ulong(grouped_tokens[tok_start + 1u]) * ulong(d);
        float ag00 = 0.0f, au00 = 0.0f, ag01 = 0.0f, au01 = 0.0f;
        float ag10 = 0.0f, au10 = 0.0f, ag11 = 0.0f, au11 = 0.0f;
        for (uint c8 = lane; c8 < chunks8; c8 += 32u) {
            uint g = c8 >> 3u;
            ulong koff = ulong(c8 * 8u);
            device const float4* xv0 = reinterpret_cast<device const float4*>(x0_row + koff);
            device const float4* xv1 = reinterpret_cast<device const float4*>(x1_row + koff);
            float4 a0 = xv0[0], a1 = xv0[1];
            float4 b0 = xv1[0], b1 = xv1[1];

            float sc_g0 = moeg_bf16_to_f32(sg0[g]), bi_g0 = moeg_bf16_to_f32(bg0[g]);
            float sc_u0 = moeg_bf16_to_f32(su0[g]), bi_u0 = moeg_bf16_to_f32(bu0[g]);
            float4 qg0_0, qg0_1, qu0_0, qu0_1;
            moeg_q4_unpack8_u1(wg0[c8], qg0_0, qg0_1);
            moeg_q4_unpack8_u1(wu0[c8], qu0_0, qu0_1);
            ag00 = moeg_fold8_factored(a0, a1, qg0_0, qg0_1, sc_g0, bi_g0, ag00);
            au00 = moeg_fold8_factored(a0, a1, qu0_0, qu0_1, sc_u0, bi_u0, au00);
            ag10 = moeg_fold8_factored(b0, b1, qg0_0, qg0_1, sc_g0, bi_g0, ag10);
            au10 = moeg_fold8_factored(b0, b1, qu0_0, qu0_1, sc_u0, bi_u0, au10);

            if (has_col1) {
                float sc_g1 = moeg_bf16_to_f32(sg1[g]), bi_g1 = moeg_bf16_to_f32(bg1[g]);
                float sc_u1 = moeg_bf16_to_f32(su1[g]), bi_u1 = moeg_bf16_to_f32(bu1[g]);
                float4 qg1_0, qg1_1, qu1_0, qu1_1;
                moeg_q4_unpack8_u1(wg1[c8], qg1_0, qg1_1);
                moeg_q4_unpack8_u1(wu1[c8], qu1_0, qu1_1);
                ag01 = moeg_fold8_factored(a0, a1, qg1_0, qg1_1, sc_g1, bi_g1, ag01);
                au01 = moeg_fold8_factored(a0, a1, qu1_0, qu1_1, sc_u1, bi_u1, au01);
                ag11 = moeg_fold8_factored(b0, b1, qg1_0, qg1_1, sc_g1, bi_g1, ag11);
                au11 = moeg_fold8_factored(b0, b1, qu1_0, qu1_1, sc_u1, bi_u1, au11);
            }
        }
        float gv00 = simd_sum(ag00), uv00 = simd_sum(au00);
        float gv10 = simd_sum(ag10), uv10 = simd_sum(au10);
        float gv01 = simd_sum(ag01), uv01 = simd_sum(au01);
        float gv11 = simd_sum(ag11), uv11 = simd_sum(au11);
        if (lane == 0u) {
            ulong dst0 = ulong(tok_start) * ulong(p.intermediate_size);
            ulong dst1 = ulong(tok_start + 1u) * ulong(p.intermediate_size);
            inter_out[dst0 + ulong(col0)] = moeg_eval_pair(gv00, uv00, p.act_kind, p.gate_softcap, p.up_softcap);
            inter_out[dst1 + ulong(col0)] = moeg_eval_pair(gv10, uv10, p.act_kind, p.gate_softcap, p.up_softcap);
            if (has_col1) {
                inter_out[dst0 + ulong(col1)] = moeg_eval_pair(gv01, uv01, p.act_kind, p.gate_softcap, p.up_softcap);
                inter_out[dst1 + ulong(col1)] = moeg_eval_pair(gv11, uv11, p.act_kind, p.gate_softcap, p.up_softcap);
            }
        }
        return;
    }

    uint toks[MAX_T];
    float acc_g0[MAX_T], acc_u0[MAX_T], acc_g1[MAX_T], acc_u1[MAX_T];
    #pragma unroll
    for (uint t = 0u; t < MAX_T; ++t) {
        toks[t] = (t < tok_cnt) ? grouped_tokens[tok_start + t] : 0u;
        acc_g0[t] = 0.0f;
        acc_u0[t] = 0.0f;
        acc_g1[t] = 0.0f;
        acc_u1[t] = 0.0f;
    }

    for (uint c8 = lane; c8 < chunks8; c8 += 32u) {
        uint g = c8 >> 3u;
        float sc_g0 = moeg_bf16_to_f32(sg0[g]), bi_g0 = moeg_bf16_to_f32(bg0[g]);
        float sc_u0 = moeg_bf16_to_f32(su0[g]), bi_u0 = moeg_bf16_to_f32(bu0[g]);
        float4 qg0_0, qg0_1, qu0_0, qu0_1;
        moeg_q4_unpack8_u1(wg0[c8], qg0_0, qg0_1);
        moeg_q4_unpack8_u1(wu0[c8], qu0_0, qu0_1);

        float sc_g1 = 0.0f, bi_g1 = 0.0f, sc_u1 = 0.0f, bi_u1 = 0.0f;
        float4 qg1_0 = float4(0.0f), qg1_1 = float4(0.0f), qu1_0 = float4(0.0f), qu1_1 = float4(0.0f);
        if (has_col1) {
            sc_g1 = moeg_bf16_to_f32(sg1[g]);
            bi_g1 = moeg_bf16_to_f32(bg1[g]);
            sc_u1 = moeg_bf16_to_f32(su1[g]);
            bi_u1 = moeg_bf16_to_f32(bu1[g]);
            moeg_q4_unpack8_u1(wg1[c8], qg1_0, qg1_1);
            moeg_q4_unpack8_u1(wu1[c8], qu1_0, qu1_1);
        }

        uint k_off = c8 * 8u;
        #pragma unroll
        for (uint t = 0u; t < MAX_T; ++t) {
            if (t < tok_cnt) {
                device const float4* xv = reinterpret_cast<device const float4*>(
                    x + ulong(toks[t]) * ulong(d) + ulong(k_off)
                );
                float4 x0 = xv[0], x1 = xv[1];
                acc_g0[t] = moeg_fold8_factored(x0, x1, qg0_0, qg0_1, sc_g0, bi_g0, acc_g0[t]);
                acc_u0[t] = moeg_fold8_factored(x0, x1, qu0_0, qu0_1, sc_u0, bi_u0, acc_u0[t]);
                if (has_col1) {
                    acc_g1[t] = moeg_fold8_factored(x0, x1, qg1_0, qg1_1, sc_g1, bi_g1, acc_g1[t]);
                    acc_u1[t] = moeg_fold8_factored(x0, x1, qu1_0, qu1_1, sc_u1, bi_u1, acc_u1[t]);
                }
            }
        }
    }

    #pragma unroll
    for (uint t = 0u; t < MAX_T; ++t) {
        if (t < tok_cnt) {
            float gv0 = simd_sum(acc_g0[t]), uv0 = simd_sum(acc_u0[t]);
            float gv1 = simd_sum(acc_g1[t]), uv1 = simd_sum(acc_u1[t]);
            if (lane == 0u) {
                ulong dst_base = ulong(tok_start + t) * ulong(p.intermediate_size);
                inter_out[dst_base + ulong(col0)] =
                    moeg_eval_pair(gv0, uv0, p.act_kind, p.gate_softcap, p.up_softcap);
                if (has_col1) {
                    inter_out[dst_base + ulong(col1)] =
                        moeg_eval_pair(gv1, uv1, p.act_kind, p.gate_softcap, p.up_softcap);
                }
            }
        }
    }
}

// Half-warp (`16` lanes/half-warp x `2` half-warps/simdgroup = `32` lanes), 2-column-per-half-warp
// (`4` cols/SG = `16` cols/TG) Q4G64 Indirect Grouped MoE `w2` GEMV writing half-bandwidth BF16
// `expert_y`. Eliminates 25% idle lanes when `intermediate_size = 1152` (`1152 / 8 = 144 = 9 * 16`)
// while cutting TG count 4x and `expert_y` DRAM traffic 2x.
template <uint MAX_T>
MOEG_INLINE void moeg_gemv_w2_q4_hw2_bf16_impl(device const float* inter_in,
                                               device const uint* packed,
                                               device const ushort* scales,
                                               device const ushort* biases,
                                               device const uint* active_experts,
                                               device const uint* expert_offsets,
                                               device const float* grouped_weights,
                                               device ushort* expert_y_bf16,
                                               constant MoeExecParams& p,
                                               uint2 group,
                                               uint tid) {
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint hw = lane >> 4u;
    uint sub = lane & 15u;
    uint col0 = group.x * 16u + sg * 4u + hw * 2u;
    if (col0 >= p.hidden_size) {
        return;
    }
    bool has_col1 = (col0 + 1u) < p.hidden_size;
    uint col1 = has_col1 ? (col0 + 1u) : col0;

    uint active_idx = group.y;
    uint eid = active_experts[active_idx];
    uint tok_start = expert_offsets[active_idx];
    uint tok_end = expert_offsets[active_idx + 1u];
    uint tok_cnt = min(tok_end - tok_start, MAX_T);
    if (tok_cnt == 0u) {
        return;
    }

    uint in_f = p.intermediate_size;
    uint groups_per_row = in_f >> 6u;
    ulong words_per_row = ulong(groups_per_row) * 8ul;
    ulong exp_base = ulong(eid) * ulong(p.hidden_size);
    ulong row0 = exp_base + ulong(col0);
    ulong row1 = exp_base + ulong(col1);

    device const uint* w0_ptr = packed + row0 * words_per_row;
    device const ushort* s0_ptr = scales + row0 * ulong(groups_per_row);
    device const ushort* b0_ptr = biases + row0 * ulong(groups_per_row);

    device const uint* w1_ptr = packed + row1 * words_per_row;
    device const ushort* s1_ptr = scales + row1 * ulong(groups_per_row);
    device const ushort* b1_ptr = biases + row1 * ulong(groups_per_row);

    uint chunks8 = in_f >> 3u;

    if (tok_cnt == 1u) {
        device const float* x0_row = inter_in + ulong(tok_start) * ulong(in_f);
        float a0 = 0.0f, a1 = 0.0f;
        for (uint c8 = sub; c8 < chunks8; c8 += 16u) {
            uint g = c8 >> 3u;
            device const float4* xv = reinterpret_cast<device const float4*>(x0_row + ulong(c8 * 8u));
            float4 x0 = xv[0], x1 = xv[1];

            float4 q0_0, q0_1;
            moeg_q4_unpack8_u1(w0_ptr[c8], q0_0, q0_1);
            a0 = moeg_fold8_factored(x0, x1, q0_0, q0_1, moeg_bf16_to_f32(s0_ptr[g]), moeg_bf16_to_f32(b0_ptr[g]), a0);
            if (has_col1) {
                float4 q1_0, q1_1;
                moeg_q4_unpack8_u1(w1_ptr[c8], q1_0, q1_1);
                a1 = moeg_fold8_factored(x0, x1, q1_0, q1_1, moeg_bf16_to_f32(s1_ptr[g]), moeg_bf16_to_f32(b1_ptr[g]), a1);
            }
        }
        #pragma unroll
        for (ushort mask = 8u; mask >= 1u; mask >>= 1u) {
            a0 += simd_shuffle_xor(a0, mask);
            a1 += simd_shuffle_xor(a1, mask);
        }
        if (sub == 0u) {
            float rw = grouped_weights[tok_start];
            ulong dst = ulong(tok_start) * ulong(p.hidden_size) + ulong(col0);
            if (has_col1) {
                *reinterpret_cast<device ushort2*>(expert_y_bf16 + dst) =
                    ushort2(moeg_f32_to_bf16(a0 * rw), moeg_f32_to_bf16(a1 * rw));
            } else {
                expert_y_bf16[dst] = moeg_f32_to_bf16(a0 * rw);
            }
        }
        return;
    }

    if constexpr (MAX_T > 1u) {
        if (tok_cnt == 2u) {
            device const float* x0_row = inter_in + ulong(tok_start) * ulong(in_f);
            device const float* x1_row = inter_in + ulong(tok_start + 1u) * ulong(in_f);
            float a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f;
            for (uint c8 = sub; c8 < chunks8; c8 += 16u) {
                uint g = c8 >> 3u;
                ulong koff = ulong(c8 * 8u);
                device const float4* xv0 = reinterpret_cast<device const float4*>(x0_row + koff);
                device const float4* xv1 = reinterpret_cast<device const float4*>(x1_row + koff);
                float4 u0 = xv0[0], u1 = xv0[1];
                float4 v0 = xv1[0], v1 = xv1[1];

                float sc0 = moeg_bf16_to_f32(s0_ptr[g]), bi0 = moeg_bf16_to_f32(b0_ptr[g]);
                float4 q0_0, q0_1;
                moeg_q4_unpack8_u1(w0_ptr[c8], q0_0, q0_1);
                a00 = moeg_fold8_factored(u0, u1, q0_0, q0_1, sc0, bi0, a00);
                a10 = moeg_fold8_factored(v0, v1, q0_0, q0_1, sc0, bi0, a10);

                if (has_col1) {
                    float sc1 = moeg_bf16_to_f32(s1_ptr[g]), bi1 = moeg_bf16_to_f32(b1_ptr[g]);
                    float4 q1_0, q1_1;
                    moeg_q4_unpack8_u1(w1_ptr[c8], q1_0, q1_1);
                    a01 = moeg_fold8_factored(u0, u1, q1_0, q1_1, sc1, bi1, a01);
                    a11 = moeg_fold8_factored(v0, v1, q1_0, q1_1, sc1, bi1, a11);
                }
            }
            #pragma unroll
            for (ushort mask = 8u; mask >= 1u; mask >>= 1u) {
                a00 += simd_shuffle_xor(a00, mask);
                a01 += simd_shuffle_xor(a01, mask);
                a10 += simd_shuffle_xor(a10, mask);
                a11 += simd_shuffle_xor(a11, mask);
            }
            if (sub == 0u) {
                float rw0 = grouped_weights[tok_start];
                float rw1 = grouped_weights[tok_start + 1u];
                ulong dst0 = ulong(tok_start) * ulong(p.hidden_size) + ulong(col0);
                ulong dst1 = ulong(tok_start + 1u) * ulong(p.hidden_size) + ulong(col0);
                if (has_col1) {
                    *reinterpret_cast<device ushort2*>(expert_y_bf16 + dst0) =
                        ushort2(moeg_f32_to_bf16(a00 * rw0), moeg_f32_to_bf16(a01 * rw0));
                    *reinterpret_cast<device ushort2*>(expert_y_bf16 + dst1) =
                        ushort2(moeg_f32_to_bf16(a10 * rw1), moeg_f32_to_bf16(a11 * rw1));
                } else {
                    expert_y_bf16[dst0] = moeg_f32_to_bf16(a00 * rw0);
                    expert_y_bf16[dst1] = moeg_f32_to_bf16(a10 * rw1);
                }
            }
            return;
        }

        float acc0[MAX_T], acc1[MAX_T];
        #pragma unroll
        for (uint t = 0u; t < MAX_T; ++t) {
            acc0[t] = 0.0f;
            acc1[t] = 0.0f;
        }
        for (uint c8 = sub; c8 < chunks8; c8 += 16u) {
            uint g = c8 >> 3u;
            float sc0 = moeg_bf16_to_f32(s0_ptr[g]), bi0 = moeg_bf16_to_f32(b0_ptr[g]);
            float4 q0_0, q0_1;
            moeg_q4_unpack8_u1(w0_ptr[c8], q0_0, q0_1);

            float sc1 = 0.0f, bi1 = 0.0f;
            float4 q1_0 = float4(0.0f), q1_1 = float4(0.0f);
            if (has_col1) {
                sc1 = moeg_bf16_to_f32(s1_ptr[g]);
                bi1 = moeg_bf16_to_f32(b1_ptr[g]);
                moeg_q4_unpack8_u1(w1_ptr[c8], q1_0, q1_1);
            }

            uint k_off = c8 * 8u;
            #pragma unroll
            for (uint t = 0u; t < MAX_T; ++t) {
                if (t < tok_cnt) {
                    device const float4* xv = reinterpret_cast<device const float4*>(
                        inter_in + ulong(tok_start + t) * ulong(in_f) + ulong(k_off)
                    );
                    float4 x0 = xv[0], x1 = xv[1];
                    acc0[t] = moeg_fold8_factored(x0, x1, q0_0, q0_1, sc0, bi0, acc0[t]);
                    if (has_col1) {
                        acc1[t] = moeg_fold8_factored(x0, x1, q1_0, q1_1, sc1, bi1, acc1[t]);
                    }
                }
            }
        }

        #pragma unroll
        for (uint t = 0u; t < MAX_T; ++t) {
            if (t < tok_cnt) {
                float s0 = acc0[t];
                float s1 = acc1[t];
                #pragma unroll
                for (ushort mask = 8u; mask >= 1u; mask >>= 1u) {
                    s0 += simd_shuffle_xor(s0, mask);
                    s1 += simd_shuffle_xor(s1, mask);
                }
                if (sub == 0u) {
                    uint gp = tok_start + t;
                    float rw = grouped_weights[gp];
                    ulong dst = ulong(gp) * ulong(p.hidden_size) + ulong(col0);
                    if (has_col1) {
                        *reinterpret_cast<device ushort2*>(expert_y_bf16 + dst) =
                            ushort2(moeg_f32_to_bf16(s0 * rw), moeg_f32_to_bf16(s1 * rw));
                    } else {
                        expert_y_bf16[dst] = moeg_f32_to_bf16(s0 * rw);
                    }
                }
            }
        }
    }
}

kernel void moe_gemv_w13_situ_q4_c2_r8(device const float* x [[buffer(0)]],
                                       device const uint* packed [[buffer(1)]],
                                       device const ushort* scales [[buffer(2)]],
                                       device const ushort* biases [[buffer(3)]],
                                       device const uint* active_experts [[buffer(4)]],
                                       device const uint* expert_offsets [[buffer(5)]],
                                       device const uint* grouped_tokens [[buffer(6)]],
                                       device float* inter_out [[buffer(7)]],
                                       constant MoeExecParams& p [[buffer(8)]],
                                       uint2 group [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]]) {
    moeg_gemv_w13_situ_q4_c2_impl<8u>(
        x, packed, scales, biases, active_experts, expert_offsets, grouped_tokens,
        inter_out, p, group, tid
    );
}

kernel void moe_gemv_w13_situ_q4_c2_r16(device const float* x [[buffer(0)]],
                                        device const uint* packed [[buffer(1)]],
                                        device const ushort* scales [[buffer(2)]],
                                        device const ushort* biases [[buffer(3)]],
                                        device const uint* active_experts [[buffer(4)]],
                                        device const uint* expert_offsets [[buffer(5)]],
                                        device const uint* grouped_tokens [[buffer(6)]],
                                        device float* inter_out [[buffer(7)]],
                                        constant MoeExecParams& p [[buffer(8)]],
                                        uint2 group [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]]) {
    moeg_gemv_w13_situ_q4_c2_impl<16u>(
        x, packed, scales, biases, active_experts, expert_offsets, grouped_tokens,
        inter_out, p, group, tid
    );
}

kernel void moe_gemv_w2_q4_hw2_bf16_r1(device const float* inter_in [[buffer(0)]],
                                       device const uint* packed [[buffer(1)]],
                                       device const ushort* scales [[buffer(2)]],
                                       device const ushort* biases [[buffer(3)]],
                                       device const uint* active_experts [[buffer(4)]],
                                       device const uint* expert_offsets [[buffer(5)]],
                                       device const float* grouped_weights [[buffer(6)]],
                                       device ushort* expert_y_bf16 [[buffer(7)]],
                                       constant MoeExecParams& p [[buffer(8)]],
                                       uint2 group [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]]) {
    moeg_gemv_w2_q4_hw2_bf16_impl<1u>(
        inter_in, packed, scales, biases, active_experts, expert_offsets, grouped_weights,
        expert_y_bf16, p, group, tid
    );
}

kernel void moe_gemv_w2_q4_hw2_bf16_r8(device const float* inter_in [[buffer(0)]],
                                       device const uint* packed [[buffer(1)]],
                                       device const ushort* scales [[buffer(2)]],
                                       device const ushort* biases [[buffer(3)]],
                                       device const uint* active_experts [[buffer(4)]],
                                       device const uint* expert_offsets [[buffer(5)]],
                                       device const float* grouped_weights [[buffer(6)]],
                                       device ushort* expert_y_bf16 [[buffer(7)]],
                                       constant MoeExecParams& p [[buffer(8)]],
                                       uint2 group [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]]) {
    moeg_gemv_w2_q4_hw2_bf16_impl<8u>(
        inter_in, packed, scales, biases, active_experts, expert_offsets, grouped_weights,
        expert_y_bf16, p, group, tid
    );
}

kernel void moe_gemv_w2_q4_hw2_bf16_r16(device const float* inter_in [[buffer(0)]],
                                        device const uint* packed [[buffer(1)]],
                                        device const ushort* scales [[buffer(2)]],
                                        device const ushort* biases [[buffer(3)]],
                                        device const uint* active_experts [[buffer(4)]],
                                        device const uint* expert_offsets [[buffer(5)]],
                                        device const float* grouped_weights [[buffer(6)]],
                                        device ushort* expert_y_bf16 [[buffer(7)]],
                                        constant MoeExecParams& p [[buffer(8)]],
                                        uint2 group [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]]) {
    moeg_gemv_w2_q4_hw2_bf16_impl<16u>(
        inter_in, packed, scales, biases, active_experts, expert_offsets, grouped_weights,
        expert_y_bf16, p, group, tid
    );
}

// Inline 8-weight Q4 dot accumulation into `(dq, sx)` without persisting unpacked `float4`
// weight arrays across tokens (`16 B` `uint4` coalesced loads, `1x` scale/bias apply per
// 32 weights = `4x` fewer scale/bias FMAs than 8-weight chunks).
MOEG_INLINE void moeg_q4_accum_u1(uint uw,
                                  float4 x0,
                                  float4 x1,
                                  thread float4& dq,
                                  thread float4& sx) {
    const uint4 shifts = uint4(0u, 4u, 8u, 12u);
    const uint4 mask = uint4(0xFu);
    const uint4 magic = uint4(0x4B000000u);
    const float4 bias = float4(8388608.0f);
    float4 q0 = as_type<float4>(((uint4(uw) >> shifts) & mask) | magic) - bias;
    float4 q1 = as_type<float4>(((uint4(uw >> 16u) >> shifts) & mask) | magic) - bias;
    dq = fma(q0, x0, dq);
    dq = fma(q1, x1, dq);
    sx += x0 + x1;
}

MOEG_INLINE float moeg_q4_fold32_u4(uint4 w,
                                    device const float4* xv,
                                    float scale,
                                    float bias,
                                    float acc) {
    float4 dq = float4(0.0f);
    float4 sx = float4(0.0f);
    moeg_q4_accum_u1(w.x, xv[0], xv[1], dq, sx);
    moeg_q4_accum_u1(w.y, xv[2], xv[3], dq, sx);
    moeg_q4_accum_u1(w.z, xv[4], xv[5], dq, sx);
    moeg_q4_accum_u1(w.w, xv[6], xv[7], dq, sx);
    float dot_q = (dq.x + dq.y) + (dq.z + dq.w);
    float sum_x = (sx.x + sx.y) + (sx.z + sx.w);
    return fma(scale, dot_q, fma(bias, sum_x, acc));
}

// Quarter-warp (`8` lanes/col = `16` cols per 128-thread TG, coalesced `uint4` 128 B cache
// lines) Q4G64 `w2` BF16-output indirect GEMV for `r <= 8`.
// Uses `moeg_q4_fold32_u4` (`1x` scale/bias apply per 32 weights, compact `uint4` register
// footprint) across all `tok_cnt` branches (`1`, `2`, and `3..=8`).
kernel void moe_gemv_w2_q4_qw_bf16_r8(device const float* inter_in [[buffer(0)]],
                                      device const uint* packed [[buffer(1)]],
                                      device const ushort* scales [[buffer(2)]],
                                      device const ushort* biases [[buffer(3)]],
                                      device const uint* active_experts [[buffer(4)]],
                                      device const uint* expert_offsets [[buffer(5)]],
                                      device const float* grouped_weights [[buffer(6)]],
                                      device ushort* expert_y_bf16 [[buffer(7)]],
                                      constant MoeExecParams& p [[buffer(8)]],
                                      uint2 group [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint LANES_PER_COL = 8u;
    constexpr uint COLS_PER_TG = 128u / LANES_PER_COL;
    constexpr uint MAX_T = 8u;

    const uint col_local = tid / LANES_PER_COL;
    const uint sub = tid & (LANES_PER_COL - 1u);
    const uint d_col = group.x * COLS_PER_TG + col_local;
    if (d_col >= p.hidden_size) {
        return;
    }

    const uint active_idx = group.y;
    const uint eid = active_experts[active_idx];
    const uint tok_start = expert_offsets[active_idx];
    const uint tok_end = expert_offsets[active_idx + 1u];
    const uint tok_cnt = min(tok_end - tok_start, MAX_T);
    if (tok_cnt == 0u) {
        return;
    }

    const uint in_f = p.intermediate_size;
    const uint groups_per_row = in_f >> 6u;
    const ulong u4_per_row = ulong(groups_per_row) * 2ul;
    const ulong row_idx = ulong(eid) * ulong(p.hidden_size) + ulong(d_col);

    device const uint4* w_u4 = reinterpret_cast<device const uint4*>(packed) + row_idx * u4_per_row;
    device const ushort* s_ptr = scales + row_idx * ulong(groups_per_row);
    device const ushort* b_ptr = biases + row_idx * ulong(groups_per_row);
    const uint chunks32 = in_f >> 5u;

    if (tok_cnt == 1u) {
        device const float* x0_row = inter_in + ulong(tok_start) * ulong(in_f);
        float a0 = 0.0f;
        for (uint c32 = sub; c32 < chunks32; c32 += LANES_PER_COL) {
            uint g = c32 >> 1u;
            uint4 w = w_u4[c32];
            float sc = moeg_bf16_to_f32(s_ptr[g]);
            float bi = moeg_bf16_to_f32(b_ptr[g]);
            device const float4* xv = reinterpret_cast<device const float4*>(x0_row + ulong(c32 * 32u));
            a0 = moeg_q4_fold32_u4(w, xv, sc, bi, a0);
        }
        #pragma unroll
        for (ushort mask = LANES_PER_COL >> 1u; mask >= 1u; mask >>= 1u) {
            a0 += simd_shuffle_xor(a0, mask);
        }
        if (sub == 0u) {
            expert_y_bf16[ulong(tok_start) * ulong(p.hidden_size) + ulong(d_col)] =
                moeg_f32_to_bf16(a0 * grouped_weights[tok_start]);
        }
        return;
    }

    if (tok_cnt == 2u) {
        device const float* x0_row = inter_in + ulong(tok_start) * ulong(in_f);
        device const float* x1_row = inter_in + ulong(tok_start + 1u) * ulong(in_f);
        float a0 = 0.0f, a1 = 0.0f;
        for (uint c32 = sub; c32 < chunks32; c32 += LANES_PER_COL) {
            uint g = c32 >> 1u;
            uint4 w = w_u4[c32];
            float sc = moeg_bf16_to_f32(s_ptr[g]);
            float bi = moeg_bf16_to_f32(b_ptr[g]);
            ulong koff = ulong(c32 * 32u);
            device const float4* xv0 = reinterpret_cast<device const float4*>(x0_row + koff);
            device const float4* xv1 = reinterpret_cast<device const float4*>(x1_row + koff);
            a0 = moeg_q4_fold32_u4(w, xv0, sc, bi, a0);
            a1 = moeg_q4_fold32_u4(w, xv1, sc, bi, a1);
        }
        #pragma unroll
        for (ushort mask = LANES_PER_COL >> 1u; mask >= 1u; mask >>= 1u) {
            a0 += simd_shuffle_xor(a0, mask);
            a1 += simd_shuffle_xor(a1, mask);
        }
        if (sub == 0u) {
            expert_y_bf16[ulong(tok_start) * ulong(p.hidden_size) + ulong(d_col)] =
                moeg_f32_to_bf16(a0 * grouped_weights[tok_start]);
            expert_y_bf16[ulong(tok_start + 1u) * ulong(p.hidden_size) + ulong(d_col)] =
                moeg_f32_to_bf16(a1 * grouped_weights[tok_start + 1u]);
        }
        return;
    }

    float acc[MAX_T];
    #pragma unroll
    for (uint t = 0u; t < MAX_T; ++t) {
        acc[t] = 0.0f;
    }
    for (uint c32 = sub; c32 < chunks32; c32 += LANES_PER_COL) {
        uint g = c32 >> 1u;
        uint4 w = w_u4[c32];
        float sc = moeg_bf16_to_f32(s_ptr[g]);
        float bi = moeg_bf16_to_f32(b_ptr[g]);
        ulong koff = ulong(c32 * 32u);
        #pragma unroll
        for (uint t = 0u; t < MAX_T; ++t) {
            if (t < tok_cnt) {
                device const float4* xv = reinterpret_cast<device const float4*>(
                    inter_in + ulong(tok_start + t) * ulong(in_f) + koff
                );
                acc[t] = moeg_q4_fold32_u4(w, xv, sc, bi, acc[t]);
            }
        }
    }
    #pragma unroll
    for (uint t = 0u; t < MAX_T; ++t) {
        if (t < tok_cnt) {
            float s = acc[t];
            #pragma unroll
            for (ushort mask = LANES_PER_COL >> 1u; mask >= 1u; mask >>= 1u) {
                s += simd_shuffle_xor(s, mask);
            }
            if (sub == 0u) {
                uint gp = tok_start + t;
                expert_y_bf16[ulong(gp) * ulong(p.hidden_size) + ulong(d_col)] =
                    moeg_f32_to_bf16(s * grouped_weights[gp]);
            }
        }
    }
}

// Hybrid `r <= 8` Q4G64 Indirect Grouped MoE `w13 + SITU/SwiGLU` (`16` inter cols = `32` gate/up
// rows per 128-thread TG, `4` inter cols = `8` gate/up rows per SG):
// - `tok_cnt == 1..2`: zero-SRAM, zero-barrier exact-FP32 scalar GEMV sharing each activation load
//   across 8 weight rows (`4x` reuse vs `m8`).
// - `tok_cnt == 3..8`: single cooperative `float4` gather into `sh_x[8 x 72]` + `simdgroup_half8x8
//   -> simdgroup_float8x8` hardware MMA (`1` `8x8` accumulator per SG) + fused `SITU`/`SwiGLU`.
kernel void moe_gemv_w13_situ_q4_mma_r8(device const float* x [[buffer(0)]],
                                        device const uint* packed [[buffer(1)]],
                                        device const ushort* scales [[buffer(2)]],
                                        device const ushort* biases [[buffer(3)]],
                                        device const uint* active_experts [[buffer(4)]],
                                        device const uint* expert_offsets [[buffer(5)]],
                                        device const uint* grouped_tokens [[buffer(6)]],
                                        device float* inter_out [[buffer(7)]],
                                        constant MoeExecParams& p [[buffer(8)]],
                                        uint2 group [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half sh_x[8u * 72u];
    threadgroup half sh_w[4u * 64u * 16u];

    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const uint col0 = group.x * 16u + sg * 4u;
    const uint active_idx = group.y;
    const uint eid = active_experts[active_idx];
    const uint tok_start = expert_offsets[active_idx];
    const uint tok_end = expert_offsets[active_idx + 1u];
    const uint tok_cnt = min(tok_end - tok_start, 8u);
    if (tok_cnt == 0u || (group.x * 16u) >= p.intermediate_size) {
        return;
    }

    const uint d = p.hidden_size;
    const uint out_f = 2u * p.intermediate_size;
    const uint groups_per_row = d >> 6u;
    const ulong words_per_row = ulong(groups_per_row) * 8ul;
    const ulong exp_base = ulong(eid) * ulong(out_f);

    if (tok_cnt <= 2u) {
        if (col0 >= p.intermediate_size) {
            return;
        }
        device const uint* w_ptrs[8];
        device const ushort* s_ptrs[8];
        device const ushort* b_ptrs[8];
        #pragma unroll
        for (uint r = 0u; r < 8u; ++r) {
            const uint wc = min(2u * col0 + r, out_f - 1u);
            const ulong full_r = exp_base + ulong(wc);
            w_ptrs[r] = packed + full_r * words_per_row;
            s_ptrs[r] = scales + full_r * ulong(groups_per_row);
            b_ptrs[r] = biases + full_r * ulong(groups_per_row);
        }
        const uint chunks8 = d >> 3u;
        if (tok_cnt == 1u) {
            device const float* x0_row = x + ulong(grouped_tokens[tok_start]) * ulong(d);
            float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (uint c8 = lane; c8 < chunks8; c8 += 32u) {
                const uint g = c8 >> 3u;
                device const float4* xv = reinterpret_cast<device const float4*>(x0_row + ulong(c8 * 8u));
                const float4 x0 = xv[0], x1 = xv[1];
                #pragma unroll
                for (uint r = 0u; r < 8u; ++r) {
                    float4 q0, q1;
                    moeg_q4_unpack8_u1(w_ptrs[r][c8], q0, q1);
                    acc[r] = moeg_fold8_factored(
                        x0, x1, q0, q1, moeg_bf16_to_f32(s_ptrs[r][g]), moeg_bf16_to_f32(b_ptrs[r][g]), acc[r]
                    );
                }
            }
            const ulong dst_base = ulong(tok_start) * ulong(p.intermediate_size);
            #pragma unroll
            for (uint c = 0u; c < 4u; ++c) {
                const float gv = simd_sum(acc[2u * c]);
                const float uv = simd_sum(acc[2u * c + 1u]);
                if (lane == 0u && (col0 + c) < p.intermediate_size) {
                    inter_out[dst_base + ulong(col0 + c)] =
                        moeg_eval_pair(gv, uv, p.act_kind, p.gate_softcap, p.up_softcap);
                }
            }
            return;
        }

        device const float* x0_row = x + ulong(grouped_tokens[tok_start]) * ulong(d);
        device const float* x1_row = x + ulong(grouped_tokens[tok_start + 1u]) * ulong(d);
        float acc0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float acc1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (uint c8 = lane; c8 < chunks8; c8 += 32u) {
            const uint g = c8 >> 3u;
            const ulong koff = ulong(c8 * 8u);
            device const float4* xv0 = reinterpret_cast<device const float4*>(x0_row + koff);
            device const float4* xv1 = reinterpret_cast<device const float4*>(x1_row + koff);
            const float4 u0 = xv0[0], u1 = xv0[1];
            const float4 v0 = xv1[0], v1 = xv1[1];
            #pragma unroll
            for (uint r = 0u; r < 8u; ++r) {
                const float sc = moeg_bf16_to_f32(s_ptrs[r][g]);
                const float bi = moeg_bf16_to_f32(b_ptrs[r][g]);
                float4 q0, q1;
                moeg_q4_unpack8_u1(w_ptrs[r][c8], q0, q1);
                acc0[r] = moeg_fold8_factored(u0, u1, q0, q1, sc, bi, acc0[r]);
                acc1[r] = moeg_fold8_factored(v0, v1, q0, q1, sc, bi, acc1[r]);
            }
        }
        const ulong dst0 = ulong(tok_start) * ulong(p.intermediate_size);
        const ulong dst1 = ulong(tok_start + 1u) * ulong(p.intermediate_size);
        #pragma unroll
        for (uint c = 0u; c < 4u; ++c) {
            const float gv0 = simd_sum(acc0[2u * c]);
            const float uv0 = simd_sum(acc0[2u * c + 1u]);
            const float gv1 = simd_sum(acc1[2u * c]);
            const float uv1 = simd_sum(acc1[2u * c + 1u]);
            if (lane == 0u && (col0 + c) < p.intermediate_size) {
                inter_out[dst0 + ulong(col0 + c)] =
                    moeg_eval_pair(gv0, uv0, p.act_kind, p.gate_softcap, p.up_softcap);
                inter_out[dst1 + ulong(col0 + c)] =
                    moeg_eval_pair(gv1, uv1, p.act_kind, p.gate_softcap, p.up_softcap);
            }
        }
        return;
    }

    const uint xt = tid >> 4u;
    const uint xk = (tid & 15u) * 4u;
    const bool x_ok = (xt < tok_cnt);
    const uint x_tok = x_ok ? grouped_tokens[tok_start + xt] : 0u;
    device const float* x_row_base = x + ulong(x_tok) * ulong(d) + ulong(xk);

    const uint wn = lane >> 2u;
    const uint wk = (lane & 3u) * 16u;
    const uint w_col = 2u * col0 + wn;
    const bool w_ok = (w_col < out_f);
    const ulong w_full_row = exp_base + ulong(w_ok ? w_col : 0u);
    device const uint* w_row_ptr = packed + w_full_row * words_per_row + ulong((lane & 3u) * 2u);
    device const ushort* s_row_ptr = scales + w_full_row * ulong(groups_per_row);
    device const ushort* b_row_ptr = biases + w_full_row * ulong(groups_per_row);
    threadgroup half* w_sg = sh_w + sg * (64u * 16u);

    simdgroup_matrix<float, 8, 8> m_acc(0.0f);
    for (uint g = 0u; g < groups_per_row; ++g) {
        const float4 xv = x_ok
            ? *reinterpret_cast<device const float4*>(x_row_base + ulong(g * 64u))
            : float4(0.0f);
        *reinterpret_cast<threadgroup half4*>(sh_x + xt * 72u + xk) =
            half4(clamp(xv, float4(-65504.0f), float4(65504.0f)));

        threadgroup half* wd = w_sg + wk * 16u + wn;
        if (w_ok) {
            const float sc = moeg_bf16_to_f32(s_row_ptr[g]);
            const float bi = moeg_bf16_to_f32(b_row_ptr[g]);
            const uint2 uw = uint2(*reinterpret_cast<device const packed_uint2*>(w_row_ptr + ulong(g * 8u)));
            const MoeChunk16 q = moeg_q4_unpack16_u2(uw);
            const float4 s4 = float4(sc), b4 = float4(bi);
            const half4 d0 = half4(clamp(fma(q.w0, s4, b4), float4(-65504.0f), float4(65504.0f)));
            const half4 d1 = half4(clamp(fma(q.w1, s4, b4), float4(-65504.0f), float4(65504.0f)));
            const half4 d2 = half4(clamp(fma(q.w2, s4, b4), float4(-65504.0f), float4(65504.0f)));
            const half4 d3 = half4(clamp(fma(q.w3, s4, b4), float4(-65504.0f), float4(65504.0f)));
            wd[ 0u * 16u] = d0.x; wd[ 1u * 16u] = d0.y; wd[ 2u * 16u] = d0.z; wd[ 3u * 16u] = d0.w;
            wd[ 4u * 16u] = d1.x; wd[ 5u * 16u] = d1.y; wd[ 6u * 16u] = d1.z; wd[ 7u * 16u] = d1.w;
            wd[ 8u * 16u] = d2.x; wd[ 9u * 16u] = d2.y; wd[10u * 16u] = d2.z; wd[11u * 16u] = d2.w;
            wd[12u * 16u] = d3.x; wd[13u * 16u] = d3.y; wd[14u * 16u] = d3.z; wd[15u * 16u] = d3.w;
        } else {
            #pragma unroll
            for (uint e = 0u; e < 16u; ++e) {
                wd[e * 16u] = half(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint ks = 0u; ks < 64u; ks += 8u) {
            simdgroup_half8x8 ma, mb;
            simdgroup_load(ma, sh_x + ks, 72ul);
            simdgroup_load(mb, w_sg + ks * 16u, 16ul);
            simdgroup_multiply_accumulate(m_acc, ma, mb, m_acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* out_sg = reinterpret_cast<threadgroup float*>(w_sg);
    simdgroup_store(m_acc, out_sg, 8ul);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const uint ot = lane >> 2u;
    const uint oc = lane & 3u;
    if (ot < tok_cnt && (col0 + oc) < p.intermediate_size) {
        const float gv = out_sg[ot * 8u + 2u * oc];
        const float uv = out_sg[ot * 8u + 2u * oc + 1u];
        inter_out[ulong(tok_start + ot) * ulong(p.intermediate_size) + ulong(col0 + oc)] =
            moeg_eval_pair(gv, uv, p.act_kind, p.gate_softcap, p.up_softcap);
    }
}

// Hybrid `r <= 8` Q4G64 Indirect Grouped MoE `w2` (`32` cols per 128-thread TG, `8` cols per SG)
// writing half-bandwidth BF16 `expert_y`:
// - `tok_cnt == 1..2`: zero-SRAM half-warp (`16` lanes x `4` cols = `8` cols/SG) exact-FP32 GEMV.
// - `tok_cnt == 3..8`: contiguous `float4` staging + `simdgroup_half8x8 -> simdgroup_float8x8` MMA.
kernel void moe_gemv_w2_q4_mma_bf16_r8(device const float* inter_in [[buffer(0)]],
                                       device const uint* packed [[buffer(1)]],
                                       device const ushort* scales [[buffer(2)]],
                                       device const ushort* biases [[buffer(3)]],
                                       device const uint* active_experts [[buffer(4)]],
                                       device const uint* expert_offsets [[buffer(5)]],
                                       device const float* grouped_weights [[buffer(6)]],
                                       device ushort* expert_y_bf16 [[buffer(7)]],
                                       constant MoeExecParams& p [[buffer(8)]],
                                       uint2 group [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half sh_x[8u * 72u];
    threadgroup half sh_w[4u * 64u * 16u];

    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const uint col0 = group.x * 32u + sg * 8u;
    const uint active_idx = group.y;
    const uint eid = active_experts[active_idx];
    const uint tok_start = expert_offsets[active_idx];
    const uint tok_end = expert_offsets[active_idx + 1u];
    const uint tok_cnt = min(tok_end - tok_start, 8u);
    if (tok_cnt == 0u || (group.x * 32u) >= p.hidden_size) {
        return;
    }

    const uint in_f = p.intermediate_size;
    const uint groups_per_row = in_f >> 6u;
    const ulong words_per_row = ulong(groups_per_row) * 8ul;
    const ulong exp_base = ulong(eid) * ulong(p.hidden_size);

    if (tok_cnt <= 2u) {
        const uint hw = lane >> 4u;
        const uint sub = lane & 15u;
        const uint hc0 = col0 + hw * 4u;
        if (hc0 >= p.hidden_size) {
            return;
        }
        device const uint* w_ptrs[4];
        device const ushort* s_ptrs[4];
        device const ushort* b_ptrs[4];
        #pragma unroll
        for (uint c = 0u; c < 4u; ++c) {
            const uint wc = min(hc0 + c, p.hidden_size - 1u);
            const ulong full_r = exp_base + ulong(wc);
            w_ptrs[c] = packed + full_r * words_per_row;
            s_ptrs[c] = scales + full_r * ulong(groups_per_row);
            b_ptrs[c] = biases + full_r * ulong(groups_per_row);
        }
        const uint chunks8 = in_f >> 3u;
        if (tok_cnt == 1u) {
            device const float* x0_row = inter_in + ulong(tok_start) * ulong(in_f);
            float a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (uint c8 = sub; c8 < chunks8; c8 += 16u) {
                const uint g = c8 >> 3u;
                device const float4* xv = reinterpret_cast<device const float4*>(x0_row + ulong(c8 * 8u));
                const float4 x0 = xv[0], x1 = xv[1];
                #pragma unroll
                for (uint c = 0u; c < 4u; ++c) {
                    float4 q0, q1;
                    moeg_q4_unpack8_u1(w_ptrs[c][c8], q0, q1);
                    a[c] = moeg_fold8_factored(
                        x0, x1, q0, q1, moeg_bf16_to_f32(s_ptrs[c][g]), moeg_bf16_to_f32(b_ptrs[c][g]), a[c]
                    );
                }
            }
            #pragma unroll
            for (ushort mask = 8u; mask >= 1u; mask >>= 1u) {
                a[0] += simd_shuffle_xor(a[0], mask);
                a[1] += simd_shuffle_xor(a[1], mask);
                a[2] += simd_shuffle_xor(a[2], mask);
                a[3] += simd_shuffle_xor(a[3], mask);
            }
            if (sub == 0u) {
                const float rw = grouped_weights[tok_start];
                const ulong dst = ulong(tok_start) * ulong(p.hidden_size) + ulong(hc0);
                if (hc0 + 3u < p.hidden_size) {
                    *reinterpret_cast<device ushort4*>(expert_y_bf16 + dst) = ushort4(
                        moeg_f32_to_bf16(a[0] * rw),
                        moeg_f32_to_bf16(a[1] * rw),
                        moeg_f32_to_bf16(a[2] * rw),
                        moeg_f32_to_bf16(a[3] * rw)
                    );
                } else {
                    for (uint c = 0u; c < 4u && (hc0 + c) < p.hidden_size; ++c) {
                        expert_y_bf16[dst + ulong(c)] = moeg_f32_to_bf16(a[c] * rw);
                    }
                }
            }
            return;
        }

        device const float* x0_row = inter_in + ulong(tok_start) * ulong(in_f);
        device const float* x1_row = inter_in + ulong(tok_start + 1u) * ulong(in_f);
        float a0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float a1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint c8 = sub; c8 < chunks8; c8 += 16u) {
            const uint g = c8 >> 3u;
            const ulong koff = ulong(c8 * 8u);
            device const float4* xv0 = reinterpret_cast<device const float4*>(x0_row + koff);
            device const float4* xv1 = reinterpret_cast<device const float4*>(x1_row + koff);
            const float4 u0 = xv0[0], u1 = xv0[1];
            const float4 v0 = xv1[0], v1 = xv1[1];
            #pragma unroll
            for (uint c = 0u; c < 4u; ++c) {
                const float sc = moeg_bf16_to_f32(s_ptrs[c][g]);
                const float bi = moeg_bf16_to_f32(b_ptrs[c][g]);
                float4 q0, q1;
                moeg_q4_unpack8_u1(w_ptrs[c][c8], q0, q1);
                a0[c] = moeg_fold8_factored(u0, u1, q0, q1, sc, bi, a0[c]);
                a1[c] = moeg_fold8_factored(v0, v1, q0, q1, sc, bi, a1[c]);
            }
        }
        #pragma unroll
        for (ushort mask = 8u; mask >= 1u; mask >>= 1u) {
            #pragma unroll
            for (uint c = 0u; c < 4u; ++c) {
                a0[c] += simd_shuffle_xor(a0[c], mask);
                a1[c] += simd_shuffle_xor(a1[c], mask);
            }
        }
        if (sub == 0u) {
            const float rw0 = grouped_weights[tok_start];
            const float rw1 = grouped_weights[tok_start + 1u];
            const ulong dst0 = ulong(tok_start) * ulong(p.hidden_size) + ulong(hc0);
            const ulong dst1 = ulong(tok_start + 1u) * ulong(p.hidden_size) + ulong(hc0);
            if (hc0 + 3u < p.hidden_size) {
                *reinterpret_cast<device ushort4*>(expert_y_bf16 + dst0) = ushort4(
                    moeg_f32_to_bf16(a0[0] * rw0),
                    moeg_f32_to_bf16(a0[1] * rw0),
                    moeg_f32_to_bf16(a0[2] * rw0),
                    moeg_f32_to_bf16(a0[3] * rw0)
                );
                *reinterpret_cast<device ushort4*>(expert_y_bf16 + dst1) = ushort4(
                    moeg_f32_to_bf16(a1[0] * rw1),
                    moeg_f32_to_bf16(a1[1] * rw1),
                    moeg_f32_to_bf16(a1[2] * rw1),
                    moeg_f32_to_bf16(a1[3] * rw1)
                );
            } else {
                for (uint c = 0u; c < 4u && (hc0 + c) < p.hidden_size; ++c) {
                    expert_y_bf16[dst0 + ulong(c)] = moeg_f32_to_bf16(a0[c] * rw0);
                    expert_y_bf16[dst1 + ulong(c)] = moeg_f32_to_bf16(a1[c] * rw1);
                }
            }
        }
        return;
    }

    const uint xt = tid >> 4u;
    const uint xk = (tid & 15u) * 4u;
    const bool x_ok = (xt < tok_cnt);
    device const float* x_row_base = inter_in + ulong(tok_start + xt) * ulong(in_f) + ulong(xk);

    const uint wn = lane >> 2u;
    const uint wk = (lane & 3u) * 16u;
    const uint w_col = col0 + wn;
    const bool w_ok = (w_col < p.hidden_size);
    const ulong w_full_row = exp_base + ulong(w_ok ? w_col : 0u);
    device const uint* w_row_ptr = packed + w_full_row * words_per_row + ulong((lane & 3u) * 2u);
    device const ushort* s_row_ptr = scales + w_full_row * ulong(groups_per_row);
    device const ushort* b_row_ptr = biases + w_full_row * ulong(groups_per_row);
    threadgroup half* w_sg = sh_w + sg * (64u * 16u);

    simdgroup_matrix<float, 8, 8> m_acc(0.0f);
    for (uint g = 0u; g < groups_per_row; ++g) {
        const float4 xv = x_ok
            ? *reinterpret_cast<device const float4*>(x_row_base + ulong(g * 64u))
            : float4(0.0f);
        *reinterpret_cast<threadgroup half4*>(sh_x + xt * 72u + xk) =
            half4(clamp(xv, float4(-65504.0f), float4(65504.0f)));

        threadgroup half* wd = w_sg + wk * 16u + wn;
        if (w_ok) {
            const float sc = moeg_bf16_to_f32(s_row_ptr[g]);
            const float bi = moeg_bf16_to_f32(b_row_ptr[g]);
            const uint2 uw = uint2(*reinterpret_cast<device const packed_uint2*>(w_row_ptr + ulong(g * 8u)));
            const MoeChunk16 q = moeg_q4_unpack16_u2(uw);
            const float4 s4 = float4(sc), b4 = float4(bi);
            const half4 d0 = half4(clamp(fma(q.w0, s4, b4), float4(-65504.0f), float4(65504.0f)));
            const half4 d1 = half4(clamp(fma(q.w1, s4, b4), float4(-65504.0f), float4(65504.0f)));
            const half4 d2 = half4(clamp(fma(q.w2, s4, b4), float4(-65504.0f), float4(65504.0f)));
            const half4 d3 = half4(clamp(fma(q.w3, s4, b4), float4(-65504.0f), float4(65504.0f)));
            wd[ 0u * 16u] = d0.x; wd[ 1u * 16u] = d0.y; wd[ 2u * 16u] = d0.z; wd[ 3u * 16u] = d0.w;
            wd[ 4u * 16u] = d1.x; wd[ 5u * 16u] = d1.y; wd[ 6u * 16u] = d1.z; wd[ 7u * 16u] = d1.w;
            wd[ 8u * 16u] = d2.x; wd[ 9u * 16u] = d2.y; wd[10u * 16u] = d2.z; wd[11u * 16u] = d2.w;
            wd[12u * 16u] = d3.x; wd[13u * 16u] = d3.y; wd[14u * 16u] = d3.z; wd[15u * 16u] = d3.w;
        } else {
            #pragma unroll
            for (uint e = 0u; e < 16u; ++e) {
                wd[e * 16u] = half(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint ks = 0u; ks < 64u; ks += 8u) {
            simdgroup_half8x8 ma, mb;
            simdgroup_load(ma, sh_x + ks, 72ul);
            simdgroup_load(mb, w_sg + ks * 16u, 16ul);
            simdgroup_multiply_accumulate(m_acc, ma, mb, m_acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* out_sg = reinterpret_cast<threadgroup float*>(w_sg);
    simdgroup_store(m_acc, out_sg, 8ul);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const uint oc = lane & 7u;
    #pragma unroll
    for (uint ot_base = 0u; ot_base < 8u; ot_base += 4u) {
        const uint ot = ot_base + (lane >> 3u);
        if (ot < tok_cnt && (col0 + oc) < p.hidden_size) {
            const uint gp = tok_start + ot;
            expert_y_bf16[ulong(gp) * ulong(p.hidden_size) + ulong(col0 + oc)] =
                moeg_f32_to_bf16(out_sg[ot * 8u + oc] * grouped_weights[gp]);
        }
    }
}

kernel void moe_gemv_w13_situ_bf16(device const float* x [[buffer(0)]],
                                   device const ushort* weight [[buffer(1)]],
                                   device const uint* active_experts [[buffer(2)]],
                                   device const uint* expert_offsets [[buffer(3)]],
                                   device const uint* grouped_tokens [[buffer(4)]],
                                   device float* inter_out [[buffer(5)]],
                                   constant MoeExecParams& p [[buffer(6)]],
                                   uint2 group [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
    moeg_gemv_w13_situ_dense<true>(
        x, weight, active_experts, expert_offsets, grouped_tokens, inter_out, p, group, tid
    );
}

kernel void moe_gemv_w2_bf16(device const float* inter_in [[buffer(0)]],
                             device const ushort* weight [[buffer(1)]],
                             device const uint* active_experts [[buffer(2)]],
                             device const uint* expert_offsets [[buffer(3)]],
                             device const float* grouped_weights [[buffer(4)]],
                             device float* expert_y [[buffer(5)]],
                             constant MoeExecParams& p [[buffer(6)]],
                             uint2 group [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]]) {
    moeg_gemv_w2_dense<true>(
        inter_in, weight, active_experts, expert_offsets, grouped_weights, expert_y, p, group, tid
    );
}

kernel void moe_gemv_w13_situ_f32(device const float* x [[buffer(0)]],
                                  device const float* weight [[buffer(1)]],
                                  device const uint* active_experts [[buffer(2)]],
                                  device const uint* expert_offsets [[buffer(3)]],
                                  device const uint* grouped_tokens [[buffer(4)]],
                                  device float* inter_out [[buffer(5)]],
                                  constant MoeExecParams& p [[buffer(6)]],
                                  uint2 group [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]]) {
    moeg_gemv_w13_situ_dense<false>(
        x, weight, active_experts, expert_offsets, grouped_tokens, inter_out, p, group, tid
    );
}

kernel void moe_gemv_w2_f32(device const float* inter_in [[buffer(0)]],
                            device const float* weight [[buffer(1)]],
                            device const uint* active_experts [[buffer(2)]],
                            device const uint* expert_offsets [[buffer(3)]],
                            device const float* grouped_weights [[buffer(4)]],
                            device float* expert_y [[buffer(5)]],
                            constant MoeExecParams& p [[buffer(6)]],
                            uint2 group [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
    moeg_gemv_w2_dense<false>(
        inter_in, weight, active_experts, expert_offsets, grouped_weights, expert_y, p, group, tid
    );
}

// ---------------------------------------------------------------------------
// 5. Virtual-Layer-First 3-Bucket (`BM = 64, 32, 16`) Grouped MoE GEMM
// ---------------------------------------------------------------------------

constant uint MOEG_MMA_BN = 64u;
constant uint MOEG_MMA_NK = 32u;
constant uint MOEG_MMA_BKP = 40u;
constant uint MOEG_MMA_BNP = 72u;

MOEG_INLINE void moeg_store16_transposed(MoeChunk16 q,
                                         float scale,
                                         float bias,
                                         threadgroup half* wdst) {
    float4 s4 = float4(scale);
    float4 b4 = float4(bias);
    half4 d0 = half4(clamp(fma(q.w0, s4, b4), float4(-65504.0f), float4(65504.0f)));
    half4 d1 = half4(clamp(fma(q.w1, s4, b4), float4(-65504.0f), float4(65504.0f)));
    half4 d2 = half4(clamp(fma(q.w2, s4, b4), float4(-65504.0f), float4(65504.0f)));
    half4 d3 = half4(clamp(fma(q.w3, s4, b4), float4(-65504.0f), float4(65504.0f)));

    wdst[0u * MOEG_MMA_BNP] = d0.x;
    wdst[1u * MOEG_MMA_BNP] = d0.y;
    wdst[2u * MOEG_MMA_BNP] = d0.z;
    wdst[3u * MOEG_MMA_BNP] = d0.w;
    wdst[4u * MOEG_MMA_BNP] = d1.x;
    wdst[5u * MOEG_MMA_BNP] = d1.y;
    wdst[6u * MOEG_MMA_BNP] = d1.z;
    wdst[7u * MOEG_MMA_BNP] = d1.w;
    wdst[8u * MOEG_MMA_BNP] = d2.x;
    wdst[9u * MOEG_MMA_BNP] = d2.y;
    wdst[10u * MOEG_MMA_BNP] = d2.z;
    wdst[11u * MOEG_MMA_BNP] = d2.w;
    wdst[12u * MOEG_MMA_BNP] = d3.x;
    wdst[13u * MOEG_MMA_BNP] = d3.y;
    wdst[14u * MOEG_MMA_BNP] = d3.z;
    wdst[15u * MOEG_MMA_BNP] = d3.w;
}

template <uint FMT>
MOEG_INLINE void moeg_stage_affine_halfgroup(device const uint* w_ptr,
                                             uint sub32,
                                             uint w_sub,
                                             bool valid_col,
                                             float sc,
                                             float bi,
                                             threadgroup half* wdst) {
    if (!valid_col) {
        #pragma unroll
        for (uint e = 0u; e < 16u; ++e) {
            wdst[e * MOEG_MMA_BNP] = half(0.0h);
        }
        return;
    }
    MoeChunk16 q;
    if constexpr (FMT == MOE_FMT_Q4) {
        uint off = sub32 * 4u + w_sub * 2u;
        q = moeg_q4_unpack16(w_ptr[off], w_ptr[off + 1u]);
    } else if constexpr (FMT == MOE_FMT_Q5) {
        uint off = sub32 * 5u + w_sub * 2u;
        uint w0 = w_ptr[off + 0u];
        uint w1 = w_ptr[off + 1u];
        uint w2 = w_ptr[off + 2u];
        if (w_sub == 0u) {
            moeg_q5_unpack8(w0, (w0 >> 30u) | (w1 << 2u), q.w0, q.w1);
            moeg_q5_unpack8((w1 >> 8u) | (w2 << 24u), w2 >> 6u, q.w2, q.w3);
        } else {
            moeg_q5_unpack8((w0 >> 16u) | (w1 << 16u), w1 >> 14u, q.w0, q.w1);
            moeg_q5_unpack8((w1 >> 24u) | (w2 << 8u), w2 >> 22u, q.w2, q.w3);
        }
    } else if constexpr (FMT == MOE_FMT_Q6) {
        uint off = sub32 * 6u + w_sub * 3u;
        q = moeg_q6_unpack16(w_ptr[off], w_ptr[off + 1u], w_ptr[off + 2u]);
    } else {
        uint off = sub32 * 8u + w_sub * 4u;
        q = moeg_q8_unpack16(*reinterpret_cast<device const packed_uint4*>(w_ptr + off));
    }
    moeg_store16_transposed(q, sc, bi, wdst);
}

template <uint BM>
MOEG_INLINE void moeg_hmma_subtile(const threadgroup half* act_tile,
                                   const threadgroup half* w_tile,
                                   uint as_base,
                                   uint bs_base,
                                   thread simdgroup_matrix<float, 8, 8>* acc) {
    constexpr uint MTILES = (BM == 64u) ? 4u : 2u;
    constexpr uint NTILES = (BM == 16u) ? 2u : 4u;
    constexpr uint MSTRIDE = (BM == 16u) ? 8u : 16u;
    constexpr uint NSTRIDE = (BM == 16u) ? 8u : 16u;

    // 2-step fragment ping-pong (`ma0/mb0`, `ma1/mb1`) hides threadgroup SRAM load
    // latency behind `simdgroup_multiply_accumulate` on Apple8 (M2 Ultra) & Apple9.
    simdgroup_half8x8 ma0[MTILES], mb0[NTILES];
    simdgroup_half8x8 ma1[MTILES], mb1[NTILES];

    #pragma unroll
    for (uint m = 0u; m < MTILES; ++m) {
        reinterpret_cast<thread uint&>(ma0[m].thread_elements()) =
            *reinterpret_cast<const threadgroup uint*>(&act_tile[as_base + m * MSTRIDE * MOEG_MMA_BKP]);
        reinterpret_cast<thread uint&>(ma1[m].thread_elements()) =
            *reinterpret_cast<const threadgroup uint*>(&act_tile[as_base + 8u + m * MSTRIDE * MOEG_MMA_BKP]);
    }
    #pragma unroll
    for (uint n = 0u; n < NTILES; ++n) {
        reinterpret_cast<thread uint&>(mb0[n].thread_elements()) =
            *reinterpret_cast<const threadgroup uint*>(&w_tile[bs_base + n * NSTRIDE]);
        reinterpret_cast<thread uint&>(mb1[n].thread_elements()) =
            *reinterpret_cast<const threadgroup uint*>(&w_tile[bs_base + 8u * MOEG_MMA_BNP + n * NSTRIDE]);
    }

    #pragma unroll
    for (uint m = 0u; m < MTILES; ++m) {
        #pragma unroll
        for (uint n = 0u; n < NTILES; ++n) {
            uint ns = ((m & 1u) != 0u) ? (NTILES - 1u - n) : n;
            simdgroup_multiply_accumulate(acc[m * NTILES + ns], ma0[m], mb0[ns], acc[m * NTILES + ns]);
        }
    }

    #pragma unroll
    for (uint m = 0u; m < MTILES; ++m) {
        reinterpret_cast<thread uint&>(ma0[m].thread_elements()) =
            *reinterpret_cast<const threadgroup uint*>(&act_tile[as_base + 16u + m * MSTRIDE * MOEG_MMA_BKP]);
    }
    #pragma unroll
    for (uint n = 0u; n < NTILES; ++n) {
        reinterpret_cast<thread uint&>(mb0[n].thread_elements()) =
            *reinterpret_cast<const threadgroup uint*>(&w_tile[bs_base + 16u * MOEG_MMA_BNP + n * NSTRIDE]);
    }

    #pragma unroll
    for (uint m = 0u; m < MTILES; ++m) {
        #pragma unroll
        for (uint n = 0u; n < NTILES; ++n) {
            uint ns = ((m & 1u) != 0u) ? (NTILES - 1u - n) : n;
            simdgroup_multiply_accumulate(acc[m * NTILES + ns], ma1[m], mb1[ns], acc[m * NTILES + ns]);
        }
    }

    #pragma unroll
    for (uint m = 0u; m < MTILES; ++m) {
        reinterpret_cast<thread uint&>(ma1[m].thread_elements()) =
            *reinterpret_cast<const threadgroup uint*>(&act_tile[as_base + 24u + m * MSTRIDE * MOEG_MMA_BKP]);
    }
    #pragma unroll
    for (uint n = 0u; n < NTILES; ++n) {
        reinterpret_cast<thread uint&>(mb1[n].thread_elements()) =
            *reinterpret_cast<const threadgroup uint*>(&w_tile[bs_base + 24u * MOEG_MMA_BNP + n * NSTRIDE]);
    }

    #pragma unroll
    for (uint m = 0u; m < MTILES; ++m) {
        #pragma unroll
        for (uint n = 0u; n < NTILES; ++n) {
            uint ns = ((m & 1u) != 0u) ? (NTILES - 1u - n) : n;
            simdgroup_multiply_accumulate(acc[m * NTILES + ns], ma0[m], mb0[ns], acc[m * NTILES + ns]);
        }
    }
    #pragma unroll
    for (uint m = 0u; m < MTILES; ++m) {
        #pragma unroll
        for (uint n = 0u; n < NTILES; ++n) {
            uint ns = ((m & 1u) != 0u) ? (NTILES - 1u - n) : n;
            simdgroup_multiply_accumulate(acc[m * NTILES + ns], ma1[m], mb1[ns], acc[m * NTILES + ns]);
        }
    }
}

// `IS_W13 == true`: gathers `x_half[grouped_tokens[row], k]`, dots against `w13[eid]`,
// fuses `SITU`/`SwiGLU` in registers (`frag.x = gate`, `frag.y = up`), writes `half` `inter_half`.
// `IS_W13 == false`: reads contiguous `inter_half[row, k]`, dots against `w2[eid]`,
// scales by `grouped_weights[row]`, writes `float` `expert_y`.
template <uint FMT, uint BM, bool IS_W13, typename OutT>
MOEG_INLINE void moeg_gemm_impl(device const half* act_in,
                                device const uint* packed,
                                device const ushort* scales,
                                device const ushort* biases,
                                device const ushort* bf16_weight,
                                device const uint4* tile_descs,
                                device const uint* grouped_tokens,
                                device const float* grouped_weights,
                                device OutT* out,
                                constant MoeExecParams& p,
                                uint3 grid,
                                uint3 tid,
                                uint sgi,
                                threadgroup half* act_tile,
                                threadgroup half* w_tile) {
    uint4 desc = tile_descs[grid.y];
    uint eid = desc.x;
    uint row_start = desc.y;
    uint row_count = desc.z;

    uint out_features = IS_W13 ? (2u * p.intermediate_size) : p.hidden_size;
    uint in_features = IS_W13 ? p.hidden_size : p.intermediate_size;
    uint col_base = grid.x * MOEG_MMA_BN;
    if (col_base >= out_features || row_count == 0u) {
        return;
    }

    uint lane = tid.x;
    uint slid = lane & 31u;
    short qid = short(slid) / 4;
    short fm = (qid & 4) + ((short(slid) / 2) % 4);
    short fn = (qid & 2) * 2 + (short(slid) % 2) * 2;

    short tm = (BM == 16u) ? 0 : (8 * short(sgi >> 1u));
    short tn = (BM == 16u) ? (16 * short(sgi)) : (8 * short(sgi & 1u));

    uint as_base = uint(tm + fm) * MOEG_MMA_BKP + uint(fn);
    uint bs_base = uint(fm) * MOEG_MMA_BNP + uint(tn + fn);

    constexpr uint MTILES = (BM == 64u) ? 4u : 2u;
    constexpr uint NTILES = (BM == 16u) ? 2u : 4u;
    constexpr uint MSTRIDE = (BM == 16u) ? 8u : 16u;
    constexpr uint NSTRIDE = (BM == 16u) ? 8u : 16u;
    constexpr uint ACC_COUNT = MTILES * NTILES;
    constexpr uint M_SWEEPS = BM / 16u;

    simdgroup_matrix<float, 8, 8> acc[ACC_COUNT];
    #pragma unroll
    for (uint i = 0u; i < ACC_COUNT; ++i) {
        acc[i] = simdgroup_matrix<float, 8, 8>(0.0f);
    }

    uint ar0 = lane >> 3u;
    uint ak = (lane & 7u) * 4u;
    uint src_rows[M_SWEEPS];
    bool row_valid[M_SWEEPS];
    #pragma unroll
    for (uint mr = 0u; mr < M_SWEEPS; ++mr) {
        uint r_local = ar0 + mr * 16u;
        bool ok = r_local < row_count;
        row_valid[mr] = ok;
        if constexpr (IS_W13) {
            src_rows[mr] = ok ? grouped_tokens[row_start + r_local] : 0u;
        } else {
            src_rows[mr] = row_start + r_local;
        }
    }

    uint c = lane & 63u;
    uint w_sub = lane >> 6u;
    uint wcol = col_base + c;
    bool valid_col = wcol < out_features;
    ulong full_row_idx = ulong(eid) * ulong(out_features) + ulong(wcol);
    threadgroup half* wdst = w_tile + (w_sub * 16u) * MOEG_MMA_BNP + c;

    if constexpr (FMT == MOE_FMT_BF16) {
        bool aligned_k = (in_features & 3u) == 0u;
        for (uint k0 = 0u; k0 < in_features; k0 += MOEG_MMA_NK) {
            #pragma unroll
            for (uint mr = 0u; mr < M_SWEEPS; ++mr) {
                threadgroup half* adst = &act_tile[(ar0 + mr * 16u) * MOEG_MMA_BKP + ak];
                if (row_valid[mr] && aligned_k && (k0 + ak + 3u) < in_features) {
                    *reinterpret_cast<threadgroup half4*>(adst) =
                        *reinterpret_cast<device const packed_half4*>(
                            act_in + ulong(src_rows[mr]) * ulong(in_features) + ulong(k0 + ak)
                        );
                } else {
                    for (uint i = 0u; i < 4u; ++i) {
                        uint ki = k0 + ak + i;
                        adst[i] = (row_valid[mr] && ki < in_features)
                            ? act_in[ulong(src_rows[mr]) * ulong(in_features) + ulong(ki)]
                            : half(0.0h);
                    }
                }
            }

            uint wk_base = k0 + w_sub * 16u;
            if (valid_col && (wk_base + 15u) < in_features) {
                device const ushort* wp = bf16_weight + full_row_idx * ulong(in_features) + ulong(wk_base);
                #pragma unroll
                for (uint e = 0u; e < 16u; ++e) {
                    wdst[e * MOEG_MMA_BNP] =
                        half(clamp(moeg_bf16_to_f32(wp[e]), -65504.0f, 65504.0f));
                }
            } else {
                for (uint e = 0u; e < 16u; ++e) {
                    uint ki = wk_base + e;
                    float v = (valid_col && ki < in_features)
                        ? clamp(moeg_bf16_to_f32(bf16_weight[full_row_idx * ulong(in_features) + ulong(ki)]), -65504.0f, 65504.0f)
                        : 0.0f;
                    wdst[e * MOEG_MMA_BNP] = half(v);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            moeg_hmma_subtile<BM>(act_tile, w_tile, as_base, bs_base, acc);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        uint num_groups = in_features / 64u;
        uint words_per_group = (FMT == MOE_FMT_Q4) ? 8u
                             : (FMT == MOE_FMT_Q5) ? 10u
                             : (FMT == MOE_FMT_Q6) ? 12u
                                                   : 16u;
        ulong words_per_row = ulong(num_groups) * ulong(words_per_group);
        device const uint* w_ptr = valid_col ? (packed + full_row_idx * words_per_row) : packed;
        device const ushort* s_ptr = valid_col ? (scales + full_row_idx * ulong(num_groups)) : scales;
        device const ushort* b_ptr = valid_col ? (biases + full_row_idx * ulong(num_groups)) : biases;

        for (uint g = 0u; g < num_groups; ++g) {
            float sc = valid_col ? moeg_bf16_to_f32(s_ptr[g]) : 0.0f;
            float bi = valid_col ? moeg_bf16_to_f32(b_ptr[g]) : 0.0f;

            #pragma unroll
            for (uint sub = 0u; sub < 2u; ++sub) {
                uint k0 = g * 64u + sub * 32u;
                #pragma unroll
                for (uint mr = 0u; mr < M_SWEEPS; ++mr) {
                    threadgroup half4* adst = reinterpret_cast<threadgroup half4*>(
                        &act_tile[(ar0 + mr * 16u) * MOEG_MMA_BKP + ak]
                    );
                    *adst = row_valid[mr]
                        ? *reinterpret_cast<device const half4*>(
                              act_in + ulong(src_rows[mr]) * ulong(in_features) + ulong(k0 + ak)
                          )
                        : half4(0.0h);
                }
                moeg_stage_affine_halfgroup<FMT>(w_ptr, sub, w_sub, valid_col, sc, bi, wdst);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                moeg_hmma_subtile<BM>(act_tile, w_tile, as_base, bs_base, acc);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (valid_col) {
                w_ptr += words_per_group;
            }
        }
    }

    // Epilogue:
    #pragma unroll
    for (uint m = 0u; m < MTILES; ++m) {
        uint r_local = uint(tm + fm) + m * MSTRIDE;
        if (r_local < row_count) {
            uint gp = row_start + r_local;
            if constexpr (IS_W13) {
                #pragma unroll
                for (uint j = 0u; j < NTILES; ++j) {
                    uint c0 = col_base + uint(tn + fn) + j * NSTRIDE;
                    if (c0 < out_features) {
                        float2 frag =
                            reinterpret_cast<thread float2&>(acc[m * NTILES + j].thread_elements());
                        float act = moeg_eval_pair(
                            frag.x, frag.y, p.act_kind, p.gate_softcap, p.up_softcap
                        );
                        uint inter_col = c0 >> 1u;
                        out[ulong(gp) * ulong(p.intermediate_size) + ulong(inter_col)] =
                            OutT(half(clamp(act, -65504.0f, 65504.0f)));
                    }
                }
            } else {
                float rw = grouped_weights[gp];
                #pragma unroll
                for (uint j = 0u; j < NTILES; ++j) {
                    uint c0 = col_base + uint(tn + fn) + j * NSTRIDE;
                    float2 frag =
                        reinterpret_cast<thread float2&>(acc[m * NTILES + j].thread_elements());
                    if (c0 < out_features) {
                        out[ulong(gp) * ulong(out_features) + ulong(c0)] = OutT(frag.x * rw);
                    }
                    if (c0 + 1u < out_features) {
                        out[ulong(gp) * ulong(out_features) + ulong(c0 + 1u)] = OutT(frag.y * rw);
                    }
                }
            }
        }
    }
}

#define DEFINE_MOE_GEMM_BUCKET(SUFFIX, FMT_ENUM, BM_VAL, MTAG)                                  \
    kernel void moe_gemm_w13_situ_##SUFFIX##_##MTAG(                                            \
        device const half* x_half [[buffer(0)]],                                                \
        device const uint* packed [[buffer(1)]],                                                \
        device const ushort* scales [[buffer(2)]],                                              \
        device const ushort* biases [[buffer(3)]],                                              \
        device const uint4* tile_descs [[buffer(4)]],                                           \
        device const uint* grouped_tokens [[buffer(5)]],                                        \
        device half* inter_half [[buffer(6)]],                                                  \
        constant MoeExecParams& p [[buffer(7)]],                                                \
        uint3 grid [[threadgroup_position_in_grid]],                                            \
        uint3 tid [[thread_position_in_threadgroup]],                                           \
        uint sgi [[simdgroup_index_in_threadgroup]]                                             \
    ) {                                                                                         \
        alignas(16) threadgroup half act_tile[BM_VAL * MOEG_MMA_BKP];                           \
        alignas(16) threadgroup half w_tile[MOEG_MMA_NK * MOEG_MMA_BNP];                        \
        moeg_gemm_impl<FMT_ENUM, BM_VAL, true, half>(                                           \
            x_half, packed, scales, biases, nullptr, tile_descs, grouped_tokens, nullptr,       \
            inter_half, p, grid, tid, sgi, act_tile, w_tile                                     \
        );                                                                                      \
    }                                                                                           \
    kernel void moe_gemm_w2_##SUFFIX##_##MTAG(                                                  \
        device const half* inter_half [[buffer(0)]],                                            \
        device const uint* packed [[buffer(1)]],                                                \
        device const ushort* scales [[buffer(2)]],                                              \
        device const ushort* biases [[buffer(3)]],                                              \
        device const uint4* tile_descs [[buffer(4)]],                                           \
        device const float* grouped_weights [[buffer(5)]],                                      \
        device float* expert_y [[buffer(6)]],                                                   \
        constant MoeExecParams& p [[buffer(7)]],                                                \
        uint3 grid [[threadgroup_position_in_grid]],                                            \
        uint3 tid [[thread_position_in_threadgroup]],                                           \
        uint sgi [[simdgroup_index_in_threadgroup]]                                             \
    ) {                                                                                         \
        alignas(16) threadgroup half act_tile[BM_VAL * MOEG_MMA_BKP];                           \
        alignas(16) threadgroup half w_tile[MOEG_MMA_NK * MOEG_MMA_BNP];                        \
        moeg_gemm_impl<FMT_ENUM, BM_VAL, false, float>(                                         \
            inter_half, packed, scales, biases, nullptr, tile_descs, nullptr, grouped_weights,  \
            expert_y, p, grid, tid, sgi, act_tile, w_tile                                       \
        );                                                                                      \
    }

#define DEFINE_MOE_GEMM_ALL_BUCKETS(SUFFIX, FMT_ENUM)   \
    DEFINE_MOE_GEMM_BUCKET(SUFFIX, FMT_ENUM, 64u, m64)  \
    DEFINE_MOE_GEMM_BUCKET(SUFFIX, FMT_ENUM, 32u, m32)  \
    DEFINE_MOE_GEMM_BUCKET(SUFFIX, FMT_ENUM, 16u, m16)

DEFINE_MOE_GEMM_ALL_BUCKETS(q4, MOE_FMT_Q4)
DEFINE_MOE_GEMM_ALL_BUCKETS(q5, MOE_FMT_Q5)
DEFINE_MOE_GEMM_ALL_BUCKETS(q6, MOE_FMT_Q6)
DEFINE_MOE_GEMM_ALL_BUCKETS(q8, MOE_FMT_Q8)

#define DEFINE_MOE_GEMM_BF16_BUCKET(BM_VAL, MTAG)                                               \
    kernel void moe_gemm_w13_situ_bf16_##MTAG(                                                  \
        device const half* x_half [[buffer(0)]],                                                \
        device const ushort* weight [[buffer(1)]],                                              \
        device const uint4* tile_descs [[buffer(2)]],                                           \
        device const uint* grouped_tokens [[buffer(3)]],                                        \
        device half* inter_half [[buffer(4)]],                                                  \
        constant MoeExecParams& p [[buffer(5)]],                                                \
        uint3 grid [[threadgroup_position_in_grid]],                                            \
        uint3 tid [[thread_position_in_threadgroup]],                                           \
        uint sgi [[simdgroup_index_in_threadgroup]]                                             \
    ) {                                                                                         \
        alignas(16) threadgroup half act_tile[BM_VAL * MOEG_MMA_BKP];                           \
        alignas(16) threadgroup half w_tile[MOEG_MMA_NK * MOEG_MMA_BNP];                        \
        moeg_gemm_impl<MOE_FMT_BF16, BM_VAL, true, half>(                                       \
            x_half, nullptr, nullptr, nullptr, weight, tile_descs, grouped_tokens, nullptr,     \
            inter_half, p, grid, tid, sgi, act_tile, w_tile                                     \
        );                                                                                      \
    }                                                                                           \
    kernel void moe_gemm_w2_bf16_##MTAG(                                                        \
        device const half* inter_half [[buffer(0)]],                                            \
        device const ushort* weight [[buffer(1)]],                                              \
        device const uint4* tile_descs [[buffer(2)]],                                           \
        device const float* grouped_weights [[buffer(3)]],                                      \
        device float* expert_y [[buffer(4)]],                                                   \
        constant MoeExecParams& p [[buffer(5)]],                                                \
        uint3 grid [[threadgroup_position_in_grid]],                                            \
        uint3 tid [[thread_position_in_threadgroup]],                                           \
        uint sgi [[simdgroup_index_in_threadgroup]]                                             \
    ) {                                                                                         \
        alignas(16) threadgroup half act_tile[BM_VAL * MOEG_MMA_BKP];                           \
        alignas(16) threadgroup half w_tile[MOEG_MMA_NK * MOEG_MMA_BNP];                        \
        moeg_gemm_impl<MOE_FMT_BF16, BM_VAL, false, float>(                                     \
            inter_half, nullptr, nullptr, nullptr, weight, tile_descs, nullptr, grouped_weights,\
            expert_y, p, grid, tid, sgi, act_tile, w_tile                                       \
        );                                                                                      \
    }

DEFINE_MOE_GEMM_BF16_BUCKET(64u, m64)
DEFINE_MOE_GEMM_BF16_BUCKET(32u, m32)
DEFINE_MOE_GEMM_BF16_BUCKET(16u, m16)

// Exact FP32 grouped execution over `expert_offsets[0..num_experts+1]` for arbitrary-T
// unquantized FP32 synthetic reference models (including tiny non-multiple-of-64 fixtures).
kernel void moe_grouped_f32_w13_situ(device const float* x [[buffer(0)]],
                                     device const float* weight [[buffer(1)]],
                                     device const uint* expert_offsets [[buffer(2)]],
                                     device const uint* grouped_tokens [[buffer(3)]],
                                     device float* inter_out [[buffer(4)]],
                                     constant MoePlanParams& plan [[buffer(5)]],
                                     constant MoeExecParams& p [[buffer(6)]],
                                     uint2 gid [[thread_position_in_grid]]) {
    uint inter_col = gid.x;
    uint gp = gid.y;
    uint total_assign = plan.num_tokens * plan.top_k;
    if (inter_col >= p.intermediate_size || gp >= total_assign) {
        return;
    }

    uint lo = 0u;
    uint hi = plan.num_experts;
    while (lo + 1u < hi) {
        uint mid = (lo + hi) >> 1u;
        if (expert_offsets[mid] <= gp) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    uint eid = lo;
    uint tok = grouped_tokens[gp];
    uint d = p.hidden_size;
    ulong row_g = ulong(eid) * ulong(2u * p.intermediate_size) + ulong(2u * inter_col);
    device const float* wg = weight + row_g * ulong(d);
    device const float* wu = wg + ulong(d);
    device const float* xp = x + ulong(tok) * ulong(d);

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    for (uint k = 0u; k < d; ++k) {
        float xv = xp[k];
        g_acc = fma(xv, wg[k], g_acc);
        u_acc = fma(xv, wu[k], u_acc);
    }
    inter_out[ulong(gp) * ulong(p.intermediate_size) + ulong(inter_col)] =
        moeg_eval_pair(g_acc, u_acc, p.act_kind, p.gate_softcap, p.up_softcap);
}

kernel void moe_grouped_f32_w2(device const float* inter_in [[buffer(0)]],
                               device const float* weight [[buffer(1)]],
                               device const uint* expert_offsets [[buffer(2)]],
                               device const float* grouped_weights [[buffer(3)]],
                               device float* expert_y [[buffer(4)]],
                               constant MoePlanParams& plan [[buffer(5)]],
                               constant MoeExecParams& p [[buffer(6)]],
                               uint2 gid [[thread_position_in_grid]]) {
    uint d_col = gid.x;
    uint gp = gid.y;
    uint total_assign = plan.num_tokens * plan.top_k;
    if (d_col >= p.hidden_size || gp >= total_assign) {
        return;
    }

    uint lo = 0u;
    uint hi = plan.num_experts;
    while (lo + 1u < hi) {
        uint mid = (lo + hi) >> 1u;
        if (expert_offsets[mid] <= gp) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    uint eid = lo;
    uint in_f = p.intermediate_size;
    ulong row_idx = ulong(eid) * ulong(p.hidden_size) + ulong(d_col);
    device const float* wp = weight + row_idx * ulong(in_f);
    device const float* ip = inter_in + ulong(gp) * ulong(in_f);

    float acc = 0.0f;
    for (uint k = 0u; k < in_f; ++k) {
        acc = fma(ip[k], wp[k], acc);
    }
    expert_y[ulong(gp) * ulong(p.hidden_size) + ulong(d_col)] = acc * grouped_weights[gp];
}

// ---------------------------------------------------------------------------
// 6. Streamed MoE Wave-Scatter & Split-Expert W13 Interleave Kernels
// ---------------------------------------------------------------------------

constant uint MOEG_SLOT_ABSENT = 0xFFFFFFFFu;

struct MoeScatterWaveParams {
    uint total_assign;
    uint hidden_size;
    uint src_rows;
    uint pad1;
};

struct MoeInterleaveW13Params {
    uint count;
    uint half_rows;
    uint row_u16s;
    uint slot_count;
};

template <typename ElemT, typename Vec4T, typename PackedVec4T>
MOEG_INLINE void moeg_scatter_wave_y_impl(device const uint* wave_slot_ids,
                                          device const uint* assign_to_grouped,
                                          device const ElemT* src_expert_y,
                                          device ElemT* dst_wave_expert_y,
                                          constant MoeScatterWaveParams& p,
                                          uint2 gid) {
    uint a = gid.y;
    if (a >= p.total_assign || p.hidden_size == 0u) {
        return;
    }
    if (wave_slot_ids[a] == MOEG_SLOT_ABSENT) {
        return;
    }
    uint gp = assign_to_grouped[a];
    if (p.src_rows != 0u && gp >= p.src_rows) {
        return;
    }
    if ((p.hidden_size & 3u) == 0u) {
        ulong d4 = ulong(gid.x);
        ulong d4_total = ulong(p.hidden_size >> 2u);
        if (d4 >= d4_total) {
            return;
        }
        ulong src_off = ulong(gp) * ulong(p.hidden_size) + (d4 << 2u);
        ulong dst_off = ulong(a) * ulong(p.hidden_size) + (d4 << 2u);
        Vec4T v = Vec4T(*reinterpret_cast<device const PackedVec4T*>(src_expert_y + src_off));
        *reinterpret_cast<device PackedVec4T*>(dst_wave_expert_y + dst_off) = PackedVec4T(v);
        return;
    }
    uint col0 = gid.x * 4u;
    if (col0 >= p.hidden_size) {
        return;
    }
    ulong src_base = ulong(gp) * ulong(p.hidden_size) + ulong(col0);
    ulong dst_base = ulong(a) * ulong(p.hidden_size) + ulong(col0);
    for (uint k = 0u; k < 4u && (col0 + k) < p.hidden_size; ++k) {
        dst_wave_expert_y[dst_base + ulong(k)] = src_expert_y[src_base + ulong(k)];
    }
}

kernel void moe_scatter_wave_y_f32(device const uint* wave_slot_ids [[buffer(0)]],
                                   device const uint* assign_to_grouped [[buffer(1)]],
                                   device const float* src_expert_y [[buffer(2)]],
                                   device float* dst_wave_expert_y [[buffer(3)]],
                                   constant MoeScatterWaveParams& p [[buffer(4)]],
                                   uint2 gid [[thread_position_in_grid]]) {
    moeg_scatter_wave_y_impl<float, float4, packed_float4>(
        wave_slot_ids, assign_to_grouped, src_expert_y, dst_wave_expert_y, p, gid
    );
}

kernel void moe_scatter_wave_y_bf16(device const uint* wave_slot_ids [[buffer(0)]],
                                    device const uint* assign_to_grouped [[buffer(1)]],
                                    device const ushort* src_expert_y [[buffer(2)]],
                                    device ushort* dst_wave_expert_y [[buffer(3)]],
                                    constant MoeScatterWaveParams& p [[buffer(4)]],
                                    uint2 gid [[thread_position_in_grid]]) {
    moeg_scatter_wave_y_impl<ushort, ushort4, packed_ushort4>(
        wave_slot_ids, assign_to_grouped, src_expert_y, dst_wave_expert_y, p, gid
    );
}

kernel void moe_interleave_w13_slots(device const uint* dst_slots [[buffer(0)]],
                                     device const ushort* src_gate [[buffer(1)]],
                                     device const ushort* src_up [[buffer(2)]],
                                     device ushort* dst_w13 [[buffer(3)]],
                                     constant MoeInterleaveW13Params& p [[buffer(4)]],
                                     uint3 gid [[thread_position_in_grid]]) {
    uint i = gid.z;
    uint r = gid.y;
    if (i >= p.count || r >= p.half_rows || p.row_u16s == 0u) {
        return;
    }
    uint dst_slot = dst_slots[i];
    if (p.slot_count != 0u && dst_slot >= p.slot_count) {
        return;
    }
    ulong src_row_idx = ulong(i) * ulong(p.half_rows) + ulong(r);
    ulong dst_gate_row_idx = (ulong(dst_slot) * 2ul * ulong(p.half_rows)) + 2ul * ulong(r);
    ulong dst_up_row_idx = dst_gate_row_idx + 1ul;

    if ((p.row_u16s & 3u) == 0u) {
        ulong c4 = ulong(gid.x);
        ulong row_u64s = ulong(p.row_u16s >> 2u);
        if (c4 >= row_u64s) {
            return;
        }
        ulong src_off = src_row_idx * ulong(p.row_u16s) + (c4 << 2u);
        ulong dst_g_off = dst_gate_row_idx * ulong(p.row_u16s) + (c4 << 2u);
        ulong dst_u_off = dst_up_row_idx * ulong(p.row_u16s) + (c4 << 2u);
        ushort4 gv = ushort4(*reinterpret_cast<device const packed_ushort4*>(src_gate + src_off));
        ushort4 uv = ushort4(*reinterpret_cast<device const packed_ushort4*>(src_up + src_off));
        *reinterpret_cast<device packed_ushort4*>(dst_w13 + dst_g_off) = packed_ushort4(gv);
        *reinterpret_cast<device packed_ushort4*>(dst_w13 + dst_u_off) = packed_ushort4(uv);
        return;
    }

    uint c0 = gid.x * 4u;
    if (c0 >= p.row_u16s) {
        return;
    }
    ulong src_base = src_row_idx * ulong(p.row_u16s) + ulong(c0);
    ulong dst_g_base = dst_gate_row_idx * ulong(p.row_u16s) + ulong(c0);
    ulong dst_u_base = dst_up_row_idx * ulong(p.row_u16s) + ulong(c0);
    for (uint k = 0u; k < 4u && (c0 + k) < p.row_u16s; ++k) {
        dst_w13[dst_g_base + ulong(k)] = src_gate[src_base + ulong(k)];
        dst_w13[dst_u_base + ulong(k)] = src_up[src_base + ulong(k)];
    }
}

// ---------------------------------------------------------------------------
// 7. Fused Single-TG Top-K Router + 4-Bucket TensorOps Planner (`M * top_k <= 512`)
// ---------------------------------------------------------------------------

struct MoeRoutePlan4bParams {
    uint num_tokens;
    uint num_experts;
    uint top_k;
    uint scoring; // 0 = Sigmoid, 1 = Softmax
    uint has_bias;
    uint norm_topk_prob;
    float route_scale;
    uint hidden_size;
    uint intermediate_size;
    uint w13_groups_x;
    uint w2_groups_x;
    uint m128_cut;
    uint m64_cut;
    uint w13_m128_groups_x;
    uint w2_m128_groups_x;
    uint pad0;
};

static_assert(sizeof(MoeRoutePlan4bParams) == 64u, "MoeRoutePlan4bParams must be 64B");

template <uint NUM_SGS, uint SLOTS_PER_LANE>
MOEG_INLINE void moeg_route_topk_plan_4b_small_impl(
    device const float* logits,
    device const float* bias,
    device uint* topk_ids,
    device float* topk_weights,
    device uint* expert_offsets,
    device uint* grouped_tokens,
    device float* grouped_weights,
    device uint* assign_to_grouped,
    device uint4* tiles_128,
    device uint4* tiles_64,
    device uint4* tiles_32,
    device uint4* tiles_16,
    device uint* indirect_args,
    device uint* indirect_args_128,
    constant MoeRoutePlan4bParams& p,
    threadgroup uint* sh_ids,
    threadgroup float* sh_weights,
    threadgroup uint* sg_off,
    threadgroup uint* sg_t128,
    threadgroup uint* sg_t64,
    threadgroup uint* sg_t32,
    threadgroup uint* sg_t16,
    uint tid
) {
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const uint num_e = p.num_experts;
    const uint k_sel = p.top_k;
    const uint total_assign = p.num_tokens * k_sel;
    if (sg >= NUM_SGS || total_assign > 512u || k_sel == 0u || k_sel > MOEG_MAX_TOPK) {
        return;
    }

    for (uint tok = sg; tok < p.num_tokens; tok += NUM_SGS) {
        device const float* row = logits + ulong(tok) * ulong(num_e);
        float prob[SLOTS_PER_LANE];
        float sel[SLOTS_PER_LANE];
        #pragma unroll
        for (uint s = 0u; s < SLOTS_PER_LANE; ++s) {
            prob[s] = 0.0f;
            sel[s] = -INFINITY;
        }

        if (p.scoring == 0u) {
            #pragma unroll
            for (uint s = 0u; s < SLOTS_PER_LANE; ++s) {
                const uint eid = s * 32u + lane;
                if (eid < num_e) {
                    const float pr = moeg_sigmoid(row[eid]);
                    prob[s] = pr;
                    sel[s] = (p.has_bias != 0u) ? (pr + bias[eid]) : pr;
                }
            }
        } else if (p.scoring == 2u) {
            #pragma unroll
            for (uint s = 0u; s < SLOTS_PER_LANE; ++s) {
                const uint eid = s * 32u + lane;
                if (eid < num_e) {
                    const float pr = moeg_sqrt_softplus(row[eid]);
                    prob[s] = pr;
                    sel[s] = (p.has_bias != 0u) ? (pr + bias[eid]) : pr;
                }
            }
        } else {
            float local_max = -INFINITY;
            #pragma unroll
            for (uint s = 0u; s < SLOTS_PER_LANE; ++s) {
                const uint eid = s * 32u + lane;
                if (eid < num_e) {
                    local_max = max(local_max, row[eid]);
                }
            }
            const float max_z = simd_max(local_max);
            float local_sum = 0.0f;
            #pragma unroll
            for (uint s = 0u; s < SLOTS_PER_LANE; ++s) {
                const uint eid = s * 32u + lane;
                if (eid < num_e) {
                    const float e = precise::exp(row[eid] - max_z);
                    prob[s] = e;
                    local_sum += e;
                }
            }
            const float inv_sum = 1.0f / simd_sum(local_sum);
            #pragma unroll
            for (uint s = 0u; s < SLOTS_PER_LANE; ++s) {
                const uint eid = s * 32u + lane;
                if (eid < num_e) {
                    const float pr = prob[s] * inv_sum;
                    prob[s] = pr;
                    sel[s] = (p.has_bias != 0u) ? (pr + bias[eid]) : pr;
                }
            }
        }

        const uint noaux_groups = (p.pad0 >> 4u) & 0xFFFu;
        const uint noaux_used = (p.pad0 >> 16u) & 0xFFFu;
        if (noaux_groups > 1u) {
            moeg_apply_noaux_tc<SLOTS_PER_LANE>(sel, num_e, lane, noaux_groups, noaux_used);
        }

        float wsum = 0.0f;
        const uint out_base = tok * k_sel;

        for (uint j = 0u; j < k_sel; ++j) {
            float best_val = -INFINITY;
            float best_prob = 0.0f;
            uint best_eid = 0xFFFFFFFFu;
            #pragma unroll
            for (uint s = 0u; s < SLOTS_PER_LANE; ++s) {
                const uint eid = s * 32u + lane;
                if (eid < num_e) {
                    const float v = sel[s];
                    if (v > best_val || (v == best_val && eid < best_eid)) {
                        best_val = v;
                        best_prob = prob[s];
                        best_eid = eid;
                    }
                }
            }

            #pragma unroll
            for (ushort mask = 16; mask >= 1; mask >>= 1) {
                const float o_val = simd_shuffle_xor(best_val, mask);
                const float o_prob = simd_shuffle_xor(best_prob, mask);
                const uint o_eid = simd_shuffle_xor(best_eid, mask);
                if (o_val > best_val || (o_val == best_val && o_eid < best_eid)) {
                    best_val = o_val;
                    best_prob = o_prob;
                    best_eid = o_eid;
                }
            }

            #pragma unroll
            for (uint s = 0u; s < SLOTS_PER_LANE; ++s) {
                if (s * 32u + lane == best_eid) {
                    sel[s] = -INFINITY;
                }
            }
            if (lane == 0u) {
                sh_ids[out_base + j] = best_eid;
                sh_weights[out_base + j] = best_prob;
                topk_ids[out_base + j] = best_eid;
            }
            wsum += best_prob;
        }

        const float denom = (p.scoring == 2u) ? (wsum + 1.0e-20f) : max(wsum, 1.0e-20f);
        const float scale =
            (p.norm_topk_prob != 0u) ? (p.route_scale / denom) : p.route_scale;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = lane; j < k_sel; j += 32u) {
            const float wt = sh_weights[out_base + j] * scale;
            sh_weights[out_base + j] = wt;
            topk_weights[out_base + j] = wt;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint cnt = 0u;
    ulong hit_m0 = 0ul;
    ulong hit_m1 = 0ul;
    ulong hit_m2 = 0ul;
    ulong hit_m3 = 0ul;
    if (tid < num_e) {
        const uint vec_end = total_assign & ~3u;
        const uint fast_end = min(vec_end, 256u);
        for (uint base = 0u; base < fast_end; base += 4u) {
            const uint4 ids = *reinterpret_cast<threadgroup const uint4*>(sh_ids + base);
            const uint m = (uint(ids.x == tid) << 0u)
                         | (uint(ids.y == tid) << 1u)
                         | (uint(ids.z == tid) << 2u)
                         | (uint(ids.w == tid) << 3u);
            if (m != 0u) {
                cnt += popcount(m);
                const ulong bits = ulong(m) << ulong(base & 63u);
                const uint word = base >> 6u;
                if (word == 0u) {
                    hit_m0 |= bits;
                } else if (word == 1u) {
                    hit_m1 |= bits;
                } else if (word == 2u) {
                    hit_m2 |= bits;
                } else {
                    hit_m3 |= bits;
                }
            }
        }
        for (uint base = fast_end; base < vec_end; base += 4u) {
            const uint4 ids = *reinterpret_cast<threadgroup const uint4*>(sh_ids + base);
            cnt += uint(ids.x == tid) + uint(ids.y == tid)
                 + uint(ids.z == tid) + uint(ids.w == tid);
        }
        for (uint a = vec_end; a < total_assign; ++a) {
            if (sh_ids[a] == tid) {
                ++cnt;
                if (a < 256u) {
                    const ulong bit = 1ul << ulong(a & 63u);
                    const uint word = a >> 6u;
                    if (word == 0u) {
                        hit_m0 |= bit;
                    } else if (word == 1u) {
                        hit_m1 |= bit;
                    } else if (word == 2u) {
                        hit_m2 |= bit;
                    } else {
                        hit_m3 |= bit;
                    }
                }
            }
        }
    }

    // Fast path for `only_m16` small batches (`num_tokens <= 16`, `cnt <= 16`):
    // every active expert emits exactly 1 M=16 tile (`n128 = n64 = n32 = 0`),
    // eliminating 3 of 5 prefix-sum passes and all tile-sizing integer divisions.
    if (((p.pad0 & 2u) != 0u) && (p.num_tokens <= 16u)) {
        const uint n16 = (cnt > 0u) ? 1u : 0u;
        const uint off_pre = simd_prefix_exclusive_sum(cnt);
        const uint t16_pre = simd_prefix_exclusive_sum(n16);
        if (lane == 31u) {
            sg_off[sg] = off_pre + cnt;
            sg_t16[sg] = t16_pre + n16;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            const uint v_off = (lane < NUM_SGS) ? sg_off[lane] : 0u;
            const uint v_16 = (lane < NUM_SGS) ? sg_t16[lane] : 0u;
            const uint e_off = simd_prefix_exclusive_sum(v_off);
            const uint e_16 = simd_prefix_exclusive_sum(v_16);
            if (lane < NUM_SGS) {
                sg_off[lane] = e_off;
                sg_t16[lane] = e_16;
            }
            if (lane == (NUM_SGS - 1u)) {
                expert_offsets[num_e] = e_off + v_off;
                const uint total_16 = e_16 + v_16;

                indirect_args[0] = p.w13_groups_x;
                indirect_args[1] = 0u;
                indirect_args[2] = 1u;

                indirect_args[3] = p.w13_groups_x;
                indirect_args[4] = 0u;
                indirect_args[5] = 1u;

                moeg_emit_m16_w13_indirect(
                    indirect_args, p.pad0, p.w13_groups_x, p.intermediate_size, total_16);

                indirect_args[9] = p.w2_groups_x;
                indirect_args[10] = 0u;
                indirect_args[11] = 1u;

                indirect_args[12] = p.w2_groups_x;
                indirect_args[13] = 0u;
                indirect_args[14] = 1u;

                indirect_args[15] = moeg_m16_groups_x(p.pad0, p.w2_groups_x, p.hidden_size);
                indirect_args[16] = total_16;
                indirect_args[17] = 1u;

                indirect_args_128[0] = p.w13_m128_groups_x;
                indirect_args_128[1] = 0u;
                indirect_args_128[2] = 1u;

                indirect_args_128[3] = p.w2_m128_groups_x;
                indirect_args_128[4] = 0u;
                indirect_args_128[5] = 1u;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < num_e) {
            const uint base_off = sg_off[sg] + off_pre;
            expert_offsets[tid] = base_off;
            if (cnt > 0u) {
                tiles_16[sg_t16[sg] + t16_pre] = uint4(tid, base_off, cnt, 0u);
                const bool pow2_k = ((k_sel & (k_sel - 1u)) == 0u);
                const uint k_shift = ctz(k_sel);
                uint cursor = base_off;
                #define MOEG_EMIT_MASK_SMALL(WORD_MASK, BASE_A)                                    \
                    do {                                                                           \
                        ulong mk = (WORD_MASK);                                                    \
                        while (mk != 0ul) {                                                        \
                            const uint bit = uint(ctz(mk));                                        \
                            mk &= (mk - 1ul);                                                      \
                            const uint a = (BASE_A) + bit;                                         \
                            grouped_tokens[cursor] = pow2_k ? (a >> k_shift) : (a / k_sel);        \
                            grouped_weights[cursor] = sh_weights[a];                               \
                            assign_to_grouped[a] = cursor;                                         \
                            ++cursor;                                                              \
                        }                                                                          \
                    } while (false)
                MOEG_EMIT_MASK_SMALL(hit_m0, 0u);
                MOEG_EMIT_MASK_SMALL(hit_m1, 64u);
                MOEG_EMIT_MASK_SMALL(hit_m2, 128u);
                MOEG_EMIT_MASK_SMALL(hit_m3, 192u);
                #undef MOEG_EMIT_MASK_SMALL
            }
        }
        return;
    }

    uint n128 = 0u;
    uint n64 = 0u;
    uint n32 = 0u;
    uint n16 = 0u;
    uint rem = cnt;
    if (p.m128_cut < 128u) {
        n128 = rem / 128u;
        rem = rem % 128u;
        if (rem > p.m128_cut) {
            n128 += 1u;
            rem = 0u;
        }
    }
    if (rem >= 64u) {
        n64 += rem / 64u;
        rem = rem % 64u;
    }
    if (rem > p.m64_cut) {
        n64 += 1u;
        rem = 0u;
    } else if ((p.pad0 & 2u) != 0u) {
        n16 = (rem + 15u) >> 4u;
    } else {
        if (rem > 16u) {
            n32 = 1u;
            rem = (rem > 32u) ? (rem - 32u) : 0u;
        }
        if (rem > 0u) {
            n16 = 1u;
        }
    }

    const uint off_pre = simd_prefix_exclusive_sum(cnt);
    const uint t128_pre = simd_prefix_exclusive_sum(n128);
    const uint t64_pre = simd_prefix_exclusive_sum(n64);
    const uint t32_pre = simd_prefix_exclusive_sum(n32);
    const uint t16_pre = simd_prefix_exclusive_sum(n16);
    if (lane == 31u) {
        sg_off[sg] = off_pre + cnt;
        sg_t128[sg] = t128_pre + n128;
        sg_t64[sg] = t64_pre + n64;
        sg_t32[sg] = t32_pre + n32;
        sg_t16[sg] = t16_pre + n16;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        const uint v_off = (lane < NUM_SGS) ? sg_off[lane] : 0u;
        const uint v_128 = (lane < NUM_SGS) ? sg_t128[lane] : 0u;
        const uint v_64 = (lane < NUM_SGS) ? sg_t64[lane] : 0u;
        const uint v_32 = (lane < NUM_SGS) ? sg_t32[lane] : 0u;
        const uint v_16 = (lane < NUM_SGS) ? sg_t16[lane] : 0u;

        const uint e_off = simd_prefix_exclusive_sum(v_off);
        const uint e_128 = simd_prefix_exclusive_sum(v_128);
        const uint e_64 = simd_prefix_exclusive_sum(v_64);
        const uint e_32 = simd_prefix_exclusive_sum(v_32);
        const uint e_16 = simd_prefix_exclusive_sum(v_16);
        if (lane < NUM_SGS) {
            sg_off[lane] = e_off;
            sg_t128[lane] = e_128;
            sg_t64[lane] = e_64;
            sg_t32[lane] = e_32;
            sg_t16[lane] = e_16;
        }
        if (lane == (NUM_SGS - 1u)) {
            expert_offsets[num_e] = e_off + v_off;
            const uint total_128 = e_128 + v_128;
            const uint total_64 = e_64 + v_64;
            const uint total_32 = e_32 + v_32;
            const uint total_16 = e_16 + v_16;

            indirect_args[0] = p.w13_groups_x;
            indirect_args[1] = total_64;
            indirect_args[2] = 1u;

            indirect_args[3] = p.w13_groups_x;
            indirect_args[4] = total_32;
            indirect_args[5] = 1u;

            moeg_emit_m16_w13_indirect(
                indirect_args, p.pad0, p.w13_groups_x, p.intermediate_size, total_16);

            indirect_args[9] = p.w2_groups_x;
            indirect_args[10] = total_64;
            indirect_args[11] = 1u;

            indirect_args[12] = p.w2_groups_x;
            indirect_args[13] = total_32;
            indirect_args[14] = 1u;

            indirect_args[15] = moeg_m16_groups_x(p.pad0, p.w2_groups_x, p.hidden_size);
            indirect_args[16] = total_16;
            indirect_args[17] = 1u;

            indirect_args_128[0] = p.w13_m128_groups_x;
            indirect_args_128[1] = total_128;
            indirect_args_128[2] = 1u;

            indirect_args_128[3] = p.w2_m128_groups_x;
            indirect_args_128[4] = total_128;
            indirect_args_128[5] = 1u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < num_e) {
        const uint base_off = sg_off[sg] + off_pre;
        expert_offsets[tid] = base_off;
        if (cnt > 0u) {
            uint row_cursor = base_off;
            uint rem_rows = cnt;
            uint idx128 = sg_t128[sg] + t128_pre;
            uint idx64 = sg_t64[sg] + t64_pre;
            uint idx32 = sg_t32[sg] + t32_pre;
            uint idx16 = sg_t16[sg] + t16_pre;

            if (p.m128_cut < 128u) {
                while (rem_rows >= 128u) {
                    tiles_128[idx128++] = uint4(tid, row_cursor, 128u, 0u);
                    row_cursor += 128u;
                    rem_rows -= 128u;
                }
                if (rem_rows > p.m128_cut) {
                    tiles_128[idx128++] = uint4(tid, row_cursor, rem_rows, 0u);
                    row_cursor += rem_rows;
                    rem_rows = 0u;
                }
            }
            while (rem_rows >= 64u) {
                tiles_64[idx64++] = uint4(tid, row_cursor, 64u, 0u);
                row_cursor += 64u;
                rem_rows -= 64u;
            }
            if (rem_rows > p.m64_cut) {
                tiles_64[idx64++] = uint4(tid, row_cursor, rem_rows, 0u);
            } else if ((p.pad0 & 2u) != 0u) {
                while (rem_rows > 0u) {
                    const uint take = min(rem_rows, 16u);
                    tiles_16[idx16++] = uint4(tid, row_cursor, take, 0u);
                    row_cursor += take;
                    rem_rows -= take;
                }
            } else {
                if (rem_rows > 16u) {
                    const uint take = min(rem_rows, 32u);
                    tiles_32[idx32] = uint4(tid, row_cursor, take, 0u);
                    row_cursor += take;
                    rem_rows -= take;
                }
                if (rem_rows > 0u) {
                    tiles_16[idx16] = uint4(tid, row_cursor, rem_rows, 0u);
                }
            }

            const bool pow2_k = ((k_sel & (k_sel - 1u)) == 0u);
            const uint k_shift = ctz(k_sel);
            uint cursor = base_off;
            #define MOEG_EMIT_MASK(WORD_MASK, BASE_A)                                            \
                do {                                                                             \
                    ulong mk = (WORD_MASK);                                                      \
                    while (mk != 0ul) {                                                          \
                        const uint bit = uint(ctz(mk));                                          \
                        mk &= (mk - 1ul);                                                        \
                        const uint a = (BASE_A) + bit;                                           \
                        grouped_tokens[cursor] = pow2_k ? (a >> k_shift) : (a / k_sel);          \
                        grouped_weights[cursor] = sh_weights[a];                                 \
                        assign_to_grouped[a] = cursor;                                           \
                        ++cursor;                                                                \
                    }                                                                            \
                } while (false)
            MOEG_EMIT_MASK(hit_m0, 0u);
            MOEG_EMIT_MASK(hit_m1, 64u);
            MOEG_EMIT_MASK(hit_m2, 128u);
            MOEG_EMIT_MASK(hit_m3, 192u);
            #undef MOEG_EMIT_MASK
            if (total_assign > 256u) {
                const uint vec_end = total_assign & ~3u;
                for (uint base = 256u; base < vec_end; base += 4u) {
                    const uint4 ids = *reinterpret_cast<threadgroup const uint4*>(sh_ids + base);
                    uint m = (uint(ids.x == tid) << 0u)
                           | (uint(ids.y == tid) << 1u)
                           | (uint(ids.z == tid) << 2u)
                           | (uint(ids.w == tid) << 3u);
                    while (m != 0u) {
                        const uint bit = ctz(m);
                        m &= (m - 1u);
                        const uint a = base + bit;
                        grouped_tokens[cursor] = pow2_k ? (a >> k_shift) : (a / k_sel);
                        grouped_weights[cursor] = sh_weights[a];
                        assign_to_grouped[a] = cursor;
                        ++cursor;
                    }
                }
                for (uint a = max(256u, vec_end); a < total_assign; ++a) {
                    if (sh_ids[a] == tid) {
                        grouped_tokens[cursor] = pow2_k ? (a >> k_shift) : (a / k_sel);
                        grouped_weights[cursor] = sh_weights[a];
                        assign_to_grouped[a] = cursor;
                        ++cursor;
                    }
                }
            }
        }
    }
}

kernel void moe_route_topk_plan_tensor_4b_small_f32(
    device const float* logits [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device uint* topk_ids [[buffer(2)]],
    device float* topk_weights [[buffer(3)]],
    device uint* expert_offsets [[buffer(4)]],
    device uint* grouped_tokens [[buffer(5)]],
    device float* grouped_weights [[buffer(6)]],
    device uint* assign_to_grouped [[buffer(7)]],
    device uint4* tiles_128 [[buffer(8)]],
    device uint4* tiles_64 [[buffer(9)]],
    device uint4* tiles_32 [[buffer(10)]],
    device uint4* tiles_16 [[buffer(11)]],
    device uint* indirect_args [[buffer(12)]],
    device uint* indirect_args_128 [[buffer(13)]],
    constant MoeRoutePlan4bParams& p [[buffer(14)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    alignas(16) threadgroup uint sh_ids[512];
    alignas(16) threadgroup float sh_weights[512];
    threadgroup uint sg_off[8];
    threadgroup uint sg_t128[8];
    threadgroup uint sg_t64[8];
    threadgroup uint sg_t32[8];
    threadgroup uint sg_t16[8];

    if (p.num_experts <= 128u) {
        moeg_route_topk_plan_4b_small_impl<8u, 4u>(
            logits, bias, topk_ids, topk_weights, expert_offsets, grouped_tokens,
            grouped_weights, assign_to_grouped, tiles_128, tiles_64, tiles_32, tiles_16,
            indirect_args, indirect_args_128, p, sh_ids, sh_weights,
            sg_off, sg_t128, sg_t64, sg_t32, sg_t16, tid);
    } else {
        moeg_route_topk_plan_4b_small_impl<8u, 8u>(
            logits, bias, topk_ids, topk_weights, expert_offsets, grouped_tokens,
            grouped_weights, assign_to_grouped, tiles_128, tiles_64, tiles_32, tiles_16,
            indirect_args, indirect_args_128, p, sh_ids, sh_weights,
            sg_off, sg_t128, sg_t64, sg_t32, sg_t16, tid);
    }
}

kernel void moe_route_topk_plan_tensor_4b_small_e512_f32(
    device const float* logits [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device uint* topk_ids [[buffer(2)]],
    device float* topk_weights [[buffer(3)]],
    device uint* expert_offsets [[buffer(4)]],
    device uint* grouped_tokens [[buffer(5)]],
    device float* grouped_weights [[buffer(6)]],
    device uint* assign_to_grouped [[buffer(7)]],
    device uint4* tiles_128 [[buffer(8)]],
    device uint4* tiles_64 [[buffer(9)]],
    device uint4* tiles_32 [[buffer(10)]],
    device uint4* tiles_16 [[buffer(11)]],
    device uint* indirect_args [[buffer(12)]],
    device uint* indirect_args_128 [[buffer(13)]],
    constant MoeRoutePlan4bParams& p [[buffer(14)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    alignas(16) threadgroup uint sh_ids[512];
    alignas(16) threadgroup float sh_weights[512];
    threadgroup uint sg_off[16];
    threadgroup uint sg_t128[16];
    threadgroup uint sg_t64[16];
    threadgroup uint sg_t32[16];
    threadgroup uint sg_t16[16];

    moeg_route_topk_plan_4b_small_impl<16u, 16u>(
        logits, bias, topk_ids, topk_weights, expert_offsets, grouped_tokens,
        grouped_weights, assign_to_grouped, tiles_128, tiles_64, tiles_32, tiles_16,
        indirect_args, indirect_args_128, p, sh_ids, sh_weights,
        sg_off, sg_t128, sg_t64, sg_t32, sg_t16, tid);
}

// ---------------------------------------------------------------------------
// 8. Coalesced `float4` Causal-Tree ShortConv (`K+V` Paired & Single-Stream)
// ---------------------------------------------------------------------------

struct MoeShortConvTreeBatchedParams {
    uint channels;
    uint kernel_size;
    uint num_heads;
    uint has_dyn;
    uint plain_scale;
    uint add_residual;
    uint num_lanes;
    uint max_rows_stride;
};

static_assert(sizeof(MoeShortConvTreeBatchedParams) == 32u, "MoeShortConvTreeBatchedParams must be 32B");

kernel void shortconv_tree_vec4_batched_f32(
    device const float4* x4 [[buffer(0)]],
    device const float4* static_w4 [[buffer(1)]],
    device const float4* dyn_taps4 [[buffer(2)]],
    device const float4* residual4 [[buffer(3)]],
    device float4* out4 [[buffer(4)]],
    device float4* ring0 [[buffer(5)]],
    device float4* ring1 [[buffer(6)]],
    device float4* ring2 [[buffer(7)]],
    device float4* ring3 [[buffer(8)]],
    device float4* ring4 [[buffer(9)]],
    device float4* ring5 [[buffer(10)]],
    device float4* ring6 [[buffer(11)]],
    device float4* ring7 [[buffer(12)]],
    device const uint4* tree_slots [[buffer(13)]],
    constant MoeShortConvTreeBatchedParams& p [[buffer(14)]],
    constant uint4* lane_meta [[buffer(15)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_size [[threads_per_threadgroup]]
) {
    const uint d4_total = p.channels >> 2u;
    const uint d4 = group.x * tg_size.x + tid;
    const uint lane_idx = group.y;
    if (d4 >= d4_total || lane_idx >= p.num_lanes || p.kernel_size != 4u) {
        return;
    }
    const uint4 meta = lane_meta[lane_idx];
    const uint row_off = meta.x;
    const uint rows = meta.y;
    if (rows == 0u) {
        return;
    }

    device float4* ring = ring0;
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

    const uint head_dim4 = (p.has_dyn != 0u) ? (d4_total / p.num_heads) : d4_total;
    const uint hd_idx = (p.has_dyn != 0u) ? (d4 / head_dim4) : 0u;
    const float norm_scale = (p.plain_scale == 0u)
        ? rsqrt(float((p.has_dyn != 0u) ? 9.0f : 5.0f))
        : 1.0f;

    device const float4* sw4 = static_w4 + ulong(d4) * 4ul;
    const float4 c0 = sw4[0], c1 = sw4[1], c2 = sw4[2], c3 = sw4[3];
    const float4 sw0 = float4(c0.w, c1.w, c2.w, c3.w);
    const float4 sw1 = float4(c0.z, c1.z, c2.z, c3.z);
    const float4 sw2 = float4(c0.y, c1.y, c2.y, c3.y);
    const float4 sw3 = float4(c0.x, c1.x, c2.x, c3.x);

    const ulong stride4 = ulong(d4_total);
    const ulong col4 = ulong(d4);
    device const uint4* lslots = tree_slots + ulong(lane_idx) * ulong(p.max_rows_stride);

    for (uint b = 0u; b < rows; ++b) {
        const ulong idx4 = ulong(row_off + b) * stride4 + col4;
        const float4 cur4 = x4[idx4];
        const uint4 sl = lslots[b];
        const float4 prev1 = (sl.x != 0xFFFFFFFFu) ? ring[ulong(sl.x) * stride4 + col4] : float4(0.0f);
        const float4 prev2 = (sl.y != 0xFFFFFFFFu) ? ring[ulong(sl.y) * stride4 + col4] : float4(0.0f);
        const float4 prev3 = (sl.z != 0xFFFFFFFFu) ? ring[ulong(sl.z) * stride4 + col4] : float4(0.0f);
        float4 w0 = sw0, w1 = sw1, w2 = sw2, w3 = sw3;
        if (p.has_dyn != 0u) {
            const float4 dt = dyn_taps4[ulong(row_off + b) * ulong(p.num_heads) + ulong(hd_idx)];
            w0 += dt.x;
            w1 += dt.y;
            w2 += dt.z;
            w3 += dt.w;
        }
        const float4 acc4 = fma(cur4, w0, fma(prev1, w1, fma(prev2, w2, prev3 * w3)));
        float4 val4 = (p.plain_scale == 0u) ? ((cur4 + acc4) * norm_scale) : acc4;
        if (p.add_residual != 0u) {
            val4 += residual4[idx4];
        }
        out4[idx4] = val4;
        ring[ulong(sl.w) * stride4 + col4] = cur4;
    }
}

kernel void shortconv_kv_pair_tree_batched_f32(
    device const float* k_in [[buffer(0)]],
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
    device const uint4* tree_slots [[buffer(24)]],
    constant MoeShortConvTreeBatchedParams& p [[buffer(25)]],
    constant uint4* k_lane_meta [[buffer(26)]],
    constant uint4* v_lane_meta [[buffer(27)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_size [[threads_per_threadgroup]]
) {
    const uint total_y = p.num_lanes * 2u;
    if (group.y >= total_y) {
        return;
    }
    const bool is_v = (group.y >= p.num_lanes);
    const uint lane_idx = is_v ? (group.y - p.num_lanes) : group.y;
    const uint4 meta = is_v ? v_lane_meta[lane_idx] : k_lane_meta[lane_idx];
    const uint row_off = meta.x;
    const uint rows = meta.y;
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

    const uint c = p.channels;
    const uint k = p.kernel_size;
    const float norm_scale = (p.plain_scale == 0u)
        ? rsqrt(float((p.has_dyn != 0u) ? (2u * k + 1u) : (k + 1u)))
        : 1.0f;
    device const uint4* lslots = tree_slots + ulong(lane_idx) * ulong(p.max_rows_stride);

    if (p.add_residual != 0u) {
        // `add_residual` slot reused as `use_vec4` flag on KV-pair path (which never has residual).
        const uint d4_total = c >> 2u;
        const uint d4 = group.x * tg_size.x + tid;
        if (d4 >= d4_total) {
            return;
        }
        const uint head_dim4 = (p.has_dyn != 0u) ? (d4_total / p.num_heads) : d4_total;
        const uint hd_idx = (p.has_dyn != 0u) ? (d4 / head_dim4) : 0u;

        device const float4* sw4 = reinterpret_cast<device const float4*>(static_w) + ulong(d4) * 4ul;
        const float4 c0 = sw4[0], c1 = sw4[1], c2 = sw4[2], c3 = sw4[3];
        const float4 sw0 = float4(c0.w, c1.w, c2.w, c3.w);
        const float4 sw1 = float4(c0.z, c1.z, c2.z, c3.z);
        const float4 sw2 = float4(c0.y, c1.y, c2.y, c3.y);
        const float4 sw3 = float4(c0.x, c1.x, c2.x, c3.x);

        device const float4* x4 = reinterpret_cast<device const float4*>(x);
        device float4* out4 = reinterpret_cast<device float4*>(out);
        device float4* ring4 = reinterpret_cast<device float4*>(ring);
        const ulong stride4 = ulong(d4_total);
        const ulong col4 = ulong(d4);

        for (uint b = 0u; b < rows; ++b) {
            const ulong idx4 = ulong(row_off + b) * stride4 + col4;
            const float4 cur4 = x4[idx4];
            const uint4 sl = lslots[b];
            const float4 prev1 = (sl.x != 0xFFFFFFFFu) ? ring4[ulong(sl.x) * stride4 + col4] : float4(0.0f);
            const float4 prev2 = (sl.y != 0xFFFFFFFFu) ? ring4[ulong(sl.y) * stride4 + col4] : float4(0.0f);
            const float4 prev3 = (sl.z != 0xFFFFFFFFu) ? ring4[ulong(sl.z) * stride4 + col4] : float4(0.0f);
            float4 w0 = sw0, w1 = sw1, w2 = sw2, w3 = sw3;
            if (p.has_dyn != 0u) {
                const float4 dt = *reinterpret_cast<device const float4*>(
                    dyn_taps + (ulong(row_off + b) * ulong(p.num_heads) + ulong(hd_idx)) * 4ul
                );
                w0 += dt.x;
                w1 += dt.y;
                w2 += dt.z;
                w3 += dt.w;
            }
            const float4 acc4 = fma(cur4, w0, fma(prev1, w1, fma(prev2, w2, prev3 * w3)));
            out4[idx4] = (p.plain_scale == 0u) ? ((cur4 + acc4) * norm_scale) : acc4;
            ring4[ulong(sl.w) * stride4 + col4] = cur4;
        }
        return;
    }

    const uint ch = group.x * tg_size.x + tid;
    if (ch >= c) {
        return;
    }
    const uint head_dim = (p.has_dyn != 0u) ? (c / p.num_heads) : c;
    const uint hd_idx = (p.has_dyn != 0u) ? (ch / head_dim) : 0u;
    device const float* sw = static_w + ulong(ch) * ulong(k);

    for (uint b = 0u; b < rows; ++b) {
        const ulong idx = ulong(row_off + b) * ulong(c) + ulong(ch);
        const float cur = x[idx];
        const uint4 sl = lslots[b];
        float acc = cur * (sw[k - 1u] + ((p.has_dyn != 0u)
            ? dyn_taps[(ulong(row_off + b) * ulong(p.num_heads) + ulong(hd_idx)) * ulong(k)]
            : 0.0f));
        if (k >= 2u && sl.x != 0xFFFFFFFFu) {
            const float dt1 = (p.has_dyn != 0u)
                ? dyn_taps[(ulong(row_off + b) * ulong(p.num_heads) + ulong(hd_idx)) * ulong(k) + 1ul]
                : 0.0f;
            acc = fma(ring[ulong(sl.x) * ulong(c) + ulong(ch)], sw[k - 2u] + dt1, acc);
        }
        if (k >= 3u && sl.y != 0xFFFFFFFFu) {
            const float dt2 = (p.has_dyn != 0u)
                ? dyn_taps[(ulong(row_off + b) * ulong(p.num_heads) + ulong(hd_idx)) * ulong(k) + 2ul]
                : 0.0f;
            acc = fma(ring[ulong(sl.y) * ulong(c) + ulong(ch)], sw[k - 3u] + dt2, acc);
        }
        if (k >= 4u && sl.z != 0xFFFFFFFFu) {
            const float dt3 = (p.has_dyn != 0u)
                ? dyn_taps[(ulong(row_off + b) * ulong(p.num_heads) + ulong(hd_idx)) * ulong(k) + 3ul]
                : 0.0f;
            acc = fma(ring[ulong(sl.z) * ulong(c) + ulong(ch)], sw[0u] + dt3, acc);
        }
        out[idx] = (p.plain_scale == 0u) ? ((cur + acc) * norm_scale) : acc;
        ring[ulong(sl.w) * ulong(c) + ulong(ch)] = cur;
    }
}

struct ShortConvKvPrepPagedB4Params {
    ulong slot_bytes;
    uint k_offset;
    uint k_scale_offset;
    uint v_offset;
    uint v_scale_offset;
    uint page_size;
    uint num_kv_heads;
    uint num_lanes;
    uint max_rows_stride;
    uint has_dyn;
    uint plain_scale;
    float k_clip_threshold;
    float v_rms_eps;
};

static_assert(sizeof(ShortConvKvPrepPagedB4Params) == 56u, "ShortConvKvPrepPagedB4Params must be 56B");

// Fused `K + V` causal-tree 4-tap `ShortConv` (`head_dim == 128`, `1..=4` lanes) +
// `K` L2-clip + `V` RMSNorm + paged `Int8`/`Bf16` pool write.
// Grid `(num_kv_heads, num_lanes, 1)`, `32` threads (1 simdgroup = 1 full 128-dim head).
// Eliminates `ws.k_conv`/`ws.v_conv` DRAM round-trips and one dispatch/barrier per layer visit.
template <bool IS_INT8>
MOEG_INLINE void shortconv_kv_pair_tree_kv_prep_paged_b4_impl(
    device const float* k_in,
    device const float* v_in,
    device const float* k_static_w,
    device const float* v_static_w,
    device const float* k_dyn,
    device const float* v_dyn,
    device uchar* pool,
    device const uint4* tree_slots,
    device float* k_ring0,
    device float* k_ring1,
    device float* k_ring2,
    device float* k_ring3,
    device float* v_ring0,
    device float* v_ring1,
    device float* v_ring2,
    device float* v_ring3,
    device const uint* page_table0,
    device const uint* page_table1,
    device const uint* page_table2,
    device const uint* page_table3,
    constant ShortConvKvPrepPagedB4Params& p,
    constant uint4* lane_meta,
    uint2 group,
    uint lane
) {
    const uint kh = group.x;
    const uint lane_idx = group.y;
    if (kh >= p.num_kv_heads || lane_idx >= p.num_lanes || lane >= 32u) {
        return;
    }
    const uint4 meta = lane_meta[lane_idx];
    const uint row_off = meta.x;
    const uint rows = meta.y;
    const uint start_pos = meta.z;
    const uint max_pages = meta.w;
    if (rows == 0u) {
        return;
    }

    device float4* k_ring4 = reinterpret_cast<device float4*>(k_ring0);
    device float4* v_ring4 = reinterpret_cast<device float4*>(v_ring0);
    device const uint* pt = page_table0;
    switch (lane_idx) {
        case 1u:
            k_ring4 = reinterpret_cast<device float4*>(k_ring1);
            v_ring4 = reinterpret_cast<device float4*>(v_ring1);
            pt = page_table1;
            break;
        case 2u:
            k_ring4 = reinterpret_cast<device float4*>(k_ring2);
            v_ring4 = reinterpret_cast<device float4*>(v_ring2);
            pt = page_table2;
            break;
        case 3u:
            k_ring4 = reinterpret_cast<device float4*>(k_ring3);
            v_ring4 = reinterpret_cast<device float4*>(v_ring3);
            pt = page_table3;
            break;
        default:
            break;
    }

    const uint d4_total = p.num_kv_heads * 32u;
    const uint col4_u = kh * 32u + lane;
    const ulong stride4 = ulong(d4_total);
    const ulong col4 = ulong(col4_u);
    const uint kv_dim = p.num_kv_heads * 128u;
    const float norm_scale = (p.plain_scale == 0u)
        ? rsqrt(float((p.has_dyn != 0u) ? 9.0f : 5.0f))
        : 1.0f;

    device const float4* k_sw4 = reinterpret_cast<device const float4*>(k_static_w) + col4 * 4ul;
    const float4 kc0 = k_sw4[0], kc1 = k_sw4[1], kc2 = k_sw4[2], kc3 = k_sw4[3];
    const float4 ksw0 = float4(kc0.w, kc1.w, kc2.w, kc3.w);
    const float4 ksw1 = float4(kc0.z, kc1.z, kc2.z, kc3.z);
    const float4 ksw2 = float4(kc0.y, kc1.y, kc2.y, kc3.y);
    const float4 ksw3 = float4(kc0.x, kc1.x, kc2.x, kc3.x);

    device const float4* v_sw4 = reinterpret_cast<device const float4*>(v_static_w) + col4 * 4ul;
    const float4 vc0 = v_sw4[0], vc1 = v_sw4[1], vc2 = v_sw4[2], vc3 = v_sw4[3];
    const float4 vsw0 = float4(vc0.w, vc1.w, vc2.w, vc3.w);
    const float4 vsw1 = float4(vc0.z, vc1.z, vc2.z, vc3.z);
    const float4 vsw2 = float4(vc0.y, vc1.y, vc2.y, vc3.y);
    const float4 vsw3 = float4(vc0.x, vc1.x, vc2.x, vc3.x);

    device const float4* k_in4 = reinterpret_cast<device const float4*>(k_in);
    device const float4* v_in4 = reinterpret_cast<device const float4*>(v_in);
    device const float4* k_dyn4 = reinterpret_cast<device const float4*>(k_dyn);
    device const float4* v_dyn4 = reinterpret_cast<device const float4*>(v_dyn);
    device const uint4* lslots = tree_slots + ulong(lane_idx) * ulong(p.max_rows_stride);

    for (uint b = 0u; b < rows; ++b) {
        const ulong idx4 = ulong(row_off + b) * stride4 + col4;
        const float4 k_cur4 = k_in4[idx4];
        const float4 v_cur4 = v_in4[idx4];
        const uint4 sl = lslots[b];

        const float4 kp1 = (sl.x != 0xFFFFFFFFu) ? k_ring4[ulong(sl.x) * stride4 + col4] : float4(0.0f);
        const float4 kp2 = (sl.y != 0xFFFFFFFFu) ? k_ring4[ulong(sl.y) * stride4 + col4] : float4(0.0f);
        const float4 kp3 = (sl.z != 0xFFFFFFFFu) ? k_ring4[ulong(sl.z) * stride4 + col4] : float4(0.0f);
        const float4 vp1 = (sl.x != 0xFFFFFFFFu) ? v_ring4[ulong(sl.x) * stride4 + col4] : float4(0.0f);
        const float4 vp2 = (sl.y != 0xFFFFFFFFu) ? v_ring4[ulong(sl.y) * stride4 + col4] : float4(0.0f);
        const float4 vp3 = (sl.z != 0xFFFFFFFFu) ? v_ring4[ulong(sl.z) * stride4 + col4] : float4(0.0f);

        float4 kw0 = ksw0, kw1 = ksw1, kw2 = ksw2, kw3 = ksw3;
        float4 vw0 = vsw0, vw1 = vsw1, vw2 = vsw2, vw3 = vsw3;
        if (p.has_dyn != 0u) {
            const ulong dyn_idx = ulong(row_off + b) * ulong(p.num_kv_heads) + ulong(kh);
            const float4 kdt = k_dyn4[dyn_idx];
            const float4 vdt = v_dyn4[dyn_idx];
            kw0 += kdt.x; kw1 += kdt.y; kw2 += kdt.z; kw3 += kdt.w;
            vw0 += vdt.x; vw1 += vdt.y; vw2 += vdt.z; vw3 += vdt.w;
        }
        const float4 k_acc4 = fma(k_cur4, kw0, fma(kp1, kw1, fma(kp2, kw2, kp3 * kw3)));
        const float4 v_acc4 = fma(v_cur4, vw0, fma(vp1, vw1, fma(vp2, vw2, vp3 * vw3)));
        const float4 k_val4 = (p.plain_scale == 0u) ? ((k_cur4 + k_acc4) * norm_scale) : k_acc4;
        const float4 v_val4 = (p.plain_scale == 0u) ? ((v_cur4 + v_acc4) * norm_scale) : v_acc4;

        k_ring4[ulong(sl.w) * stride4 + col4] = k_cur4;
        v_ring4[ulong(sl.w) * stride4 + col4] = v_cur4;

        const uint abs_pos = start_pos + b;
        const uint page_idx = (p.page_size == 32u) ? (abs_pos >> 5u) : (abs_pos / p.page_size);
        if (page_idx >= max_pages) {
            continue;
        }
        const uint in_page = (p.page_size == 32u) ? (abs_pos & 31u) : (abs_pos % p.page_size);

        const float k_sq = simd_sum(dot(k_val4, k_val4));
        const float v_sq = simd_sum(dot(v_val4, v_val4));
        const float k_factor = min(1.0f, p.k_clip_threshold / (sqrt(k_sq) + 1.0e-6f));
        const float v_factor = rsqrt(v_sq * (1.0f / 128.0f) + p.v_rms_eps);
        const float4 kf4 = k_val4 * k_factor;
        const float4 vf4 = v_val4 * v_factor;

        const uint slot_id = pt[page_idx];
        const ulong slot_base = ulong(slot_id) * p.slot_bytes;
        const ulong elem_off4 = (ulong(in_page) * ulong(kv_dim) + ulong(kh) * 128ul) >> 2u;

        if constexpr (IS_INT8) {
            const float4 ka = fabs(kf4);
            const float4 va = fabs(vf4);
            const float k_amax = simd_max(max(max(ka.x, ka.y), max(ka.z, ka.w)));
            const float v_amax = simd_max(max(max(va.x, va.y), max(va.z, va.w)));
            const float k_sc = max(k_amax, 1.0e-8f) / 127.0f;
            const float v_sc = max(v_amax, 1.0e-8f) / 127.0f;
            if (lane == 0u) {
                const ulong sc_idx = ulong(in_page * p.num_kv_heads + kh) * 4ul;
                *reinterpret_cast<device float*>(pool + slot_base + ulong(p.k_scale_offset) + sc_idx) = k_sc;
                *reinterpret_cast<device float*>(pool + slot_base + ulong(p.v_scale_offset) + sc_idx) = v_sc;
            }
            const float4 kq = clamp(rint(kf4 * (1.0f / k_sc)), -127.0f, 127.0f);
            const float4 vq = clamp(rint(vf4 * (1.0f / v_sc)), -127.0f, 127.0f);
            device char4* dst_k4 = reinterpret_cast<device char4*>(pool + slot_base + ulong(p.k_offset)) + elem_off4;
            device char4* dst_v4 = reinterpret_cast<device char4*>(pool + slot_base + ulong(p.v_offset)) + elem_off4;
            dst_k4[lane] = char4(char(kq.x), char(kq.y), char(kq.z), char(kq.w));
            dst_v4[lane] = char4(char(vq.x), char(vq.y), char(vq.z), char(vq.w));
        } else {
            device ushort4* dst_k4 = reinterpret_cast<device ushort4*>(pool + slot_base + ulong(p.k_offset)) + elem_off4;
            device ushort4* dst_v4 = reinterpret_cast<device ushort4*>(pool + slot_base + ulong(p.v_offset)) + elem_off4;
            dst_k4[lane] = ushort4(
                moeg_f32_to_bf16(kf4.x), moeg_f32_to_bf16(kf4.y),
                moeg_f32_to_bf16(kf4.z), moeg_f32_to_bf16(kf4.w));
            dst_v4[lane] = ushort4(
                moeg_f32_to_bf16(vf4.x), moeg_f32_to_bf16(vf4.y),
                moeg_f32_to_bf16(vf4.z), moeg_f32_to_bf16(vf4.w));
        }
    }
}

kernel void shortconv_kv_pair_tree_kv_prep_paged_b4_int8(
    device const float* k_in [[buffer(0)]],
    device const float* v_in [[buffer(1)]],
    device const float* k_static_w [[buffer(2)]],
    device const float* v_static_w [[buffer(3)]],
    device const float* k_dyn [[buffer(4)]],
    device const float* v_dyn [[buffer(5)]],
    device uchar* pool [[buffer(6)]],
    device const uint4* tree_slots [[buffer(7)]],
    device float* k_ring0 [[buffer(8)]],
    device float* k_ring1 [[buffer(9)]],
    device float* k_ring2 [[buffer(10)]],
    device float* k_ring3 [[buffer(11)]],
    device float* v_ring0 [[buffer(12)]],
    device float* v_ring1 [[buffer(13)]],
    device float* v_ring2 [[buffer(14)]],
    device float* v_ring3 [[buffer(15)]],
    device const uint* page_table0 [[buffer(16)]],
    device const uint* page_table1 [[buffer(17)]],
    device const uint* page_table2 [[buffer(18)]],
    device const uint* page_table3 [[buffer(19)]],
    constant ShortConvKvPrepPagedB4Params& p [[buffer(20)]],
    constant uint4* lane_meta [[buffer(21)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    shortconv_kv_pair_tree_kv_prep_paged_b4_impl<true>(
        k_in, v_in, k_static_w, v_static_w, k_dyn, v_dyn, pool, tree_slots,
        k_ring0, k_ring1, k_ring2, k_ring3, v_ring0, v_ring1, v_ring2, v_ring3,
        page_table0, page_table1, page_table2, page_table3, p, lane_meta, group, lane);
}

kernel void shortconv_kv_pair_tree_kv_prep_paged_b4_bf16(
    device const float* k_in [[buffer(0)]],
    device const float* v_in [[buffer(1)]],
    device const float* k_static_w [[buffer(2)]],
    device const float* v_static_w [[buffer(3)]],
    device const float* k_dyn [[buffer(4)]],
    device const float* v_dyn [[buffer(5)]],
    device uchar* pool [[buffer(6)]],
    device const uint4* tree_slots [[buffer(7)]],
    device float* k_ring0 [[buffer(8)]],
    device float* k_ring1 [[buffer(9)]],
    device float* k_ring2 [[buffer(10)]],
    device float* k_ring3 [[buffer(11)]],
    device float* v_ring0 [[buffer(12)]],
    device float* v_ring1 [[buffer(13)]],
    device float* v_ring2 [[buffer(14)]],
    device float* v_ring3 [[buffer(15)]],
    device const uint* page_table0 [[buffer(16)]],
    device const uint* page_table1 [[buffer(17)]],
    device const uint* page_table2 [[buffer(18)]],
    device const uint* page_table3 [[buffer(19)]],
    constant ShortConvKvPrepPagedB4Params& p [[buffer(20)]],
    constant uint4* lane_meta [[buffer(21)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    shortconv_kv_pair_tree_kv_prep_paged_b4_impl<false>(
        k_in, v_in, k_static_w, v_static_w, k_dyn, v_dyn, pool, tree_slots,
        k_ring0, k_ring1, k_ring2, k_ring3, v_ring0, v_ring1, v_ring2, v_ring3,
        page_table0, page_table1, page_table2, page_table3, p, lane_meta, group, lane);
}

// ---------------------------------------------------------------------------
// 7. Zero-Copy Split Gate/Up and Byte-Addressed (`u8`) MoE Kernels
// ---------------------------------------------------------------------------
//
// Reads separate `[E, intermediate_size, hidden_size]` `gate` and `up` tensors
// (and unaligned `[E, hidden_size, intermediate_size]` `w2` tensors) directly
// from read-only file-backed `mmap` Metal buffers via 1-byte-aligned
// `device const uchar*` pointers, eliminating host-side weight interleaving
// and alignment copies across both aligned and unaligned safetensors shards.

MOEG_INLINE uint moeg_u8_u32(device const uchar* p) {
    return as_type<uint>(uchar4(*reinterpret_cast<device const packed_uchar4*>(p)));
}

MOEG_INLINE uint2 moeg_u8_u32x2(device const uchar* p) {
    return uint2(moeg_u8_u32(p), moeg_u8_u32(p + 4ul));
}

MOEG_INLINE uint4 moeg_u8_u32x4(device const uchar* p) {
    return uint4(
        moeg_u8_u32(p),
        moeg_u8_u32(p + 4ul),
        moeg_u8_u32(p + 8ul),
        moeg_u8_u32(p + 12ul)
    );
}

MOEG_INLINE ushort moeg_u8_u16(device const uchar* p) {
    return as_type<ushort>(uchar2(*reinterpret_cast<device const packed_uchar2*>(p)));
}

MOEG_INLINE ushort4 moeg_u8_u16x4(device const uchar* p) {
    return ushort4(
        moeg_u8_u16(p),
        moeg_u8_u16(p + 2ul),
        moeg_u8_u16(p + 4ul),
        moeg_u8_u16(p + 6ul)
    );
}

MOEG_INLINE float moeg_u8_f32(device const uchar* p) {
    return as_type<float>(moeg_u8_u32(p));
}

MOEG_INLINE float4 moeg_u8_f32x4(device const uchar* p) {
    return as_type<float4>(moeg_u8_u32x4(p));
}

template <uint FMT>
MOEG_INLINE MoeChunk16 moeg_load_chunk16_u8(device const uchar* w_ptr, uint c16) {
    if constexpr (FMT == MOE_FMT_Q4) {
        return moeg_q4_unpack16_u2(moeg_u8_u32x2(w_ptr + ulong(c16) * 8ul));
    } else if constexpr (FMT == MOE_FMT_Q6) {
        ulong b = ulong(c16) * 12ul;
        return moeg_q6_unpack16(
            moeg_u8_u32(w_ptr + b),
            moeg_u8_u32(w_ptr + b + 4ul),
            moeg_u8_u32(w_ptr + b + 8ul)
        );
    } else {
        return moeg_q8_unpack16(moeg_u8_u32x4(w_ptr + ulong(c16) * 16ul));
    }
}

template <uint FMT>
MOEG_INLINE void moeg_gemv_split_gate_up_situ_affine_r1(device const float* x,
                                                        device const uchar* gate_packed,
                                                        device const uchar* gate_scales,
                                                        device const uchar* gate_biases,
                                                        device const uchar* up_packed,
                                                        device const uchar* up_scales,
                                                        device const uchar* up_biases,
                                                        device const uint* active_experts,
                                                        device const uint* expert_offsets,
                                                        device const uint* grouped_tokens,
                                                        device float* inter_out,
                                                        constant MoeExecParams& p,
                                                        uint2 group,
                                                        uint tid) {
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint col0 = group.x * 8u + sg * 2u;
    if (col0 >= p.intermediate_size) {
        return;
    }
    bool has_col1 = (col0 + 1u) < p.intermediate_size;
    uint col1 = has_col1 ? (col0 + 1u) : col0;

    uint active_idx = group.y;
    uint eid = active_experts[active_idx];
    uint tok_start = expert_offsets[active_idx];
    uint tok_end = expert_offsets[active_idx + 1u];
    if (tok_end <= tok_start) {
        return;
    }
    uint tok = grouped_tokens[tok_start];

    uint d = p.hidden_size;
    uint groups_per_row = d / 64u;
    uint words_per_group = (FMT == MOE_FMT_Q4) ? 8u
                         : (FMT == MOE_FMT_Q5) ? 10u
                         : (FMT == MOE_FMT_Q6) ? 12u
                                               : 16u;
    ulong bytes_per_row = ulong(groups_per_row) * ulong(words_per_group) * 4ul;
    ulong sb_bytes_per_row = ulong(groups_per_row) * 2ul;
    ulong exp_base = ulong(eid) * ulong(p.intermediate_size);

    ulong r0 = exp_base + ulong(col0);
    ulong r1 = exp_base + ulong(col1);

    device const uchar* wg0 = gate_packed + r0 * bytes_per_row;
    device const uchar* wu0 = up_packed + r0 * bytes_per_row;
    device const uchar* sg0 = gate_scales + r0 * sb_bytes_per_row;
    device const uchar* su0 = up_scales + r0 * sb_bytes_per_row;
    device const uchar* bg0 = gate_biases + r0 * sb_bytes_per_row;
    device const uchar* bu0 = up_biases + r0 * sb_bytes_per_row;

    device const uchar* wg1 = gate_packed + r1 * bytes_per_row;
    device const uchar* wu1 = up_packed + r1 * bytes_per_row;
    device const uchar* sg1 = gate_scales + r1 * sb_bytes_per_row;
    device const uchar* su1 = up_scales + r1 * sb_bytes_per_row;
    device const uchar* bg1 = gate_biases + r1 * sb_bytes_per_row;
    device const uchar* bu1 = up_biases + r1 * sb_bytes_per_row;

    device const float* x_row = x + ulong(tok) * ulong(d);

    float ag0 = 0.0f;
    float au0 = 0.0f;
    float ag1 = 0.0f;
    float au1 = 0.0f;

    if constexpr (FMT == MOE_FMT_Q5) {
        uint num_halves = groups_per_row * 2u;
        for (uint h = lane; h < num_halves; h += 32u) {
            uint g = h >> 1u;
            ulong wb = ulong(h) * 20ul;
            ulong gb = ulong(g) * 2ul;
            device const float4* xv = reinterpret_cast<device const float4*>(x_row + ulong(h * 32u));
            float4 x0 = xv[0], x1 = xv[1], x2 = xv[2], x3 = xv[3];
            float4 x4 = xv[4], x5 = xv[5], x6 = xv[6], x7 = xv[7];

            {
                float sc_g = moeg_bf16_to_f32(moeg_u8_u16(sg0 + gb));
                float bi_g = moeg_bf16_to_f32(moeg_u8_u16(bg0 + gb));
                float sc_u = moeg_bf16_to_f32(moeg_u8_u16(su0 + gb));
                float bi_u = moeg_bf16_to_f32(moeg_u8_u16(bu0 + gb));
                uint g0 = moeg_u8_u32(wg0 + wb + 0ul), g1 = moeg_u8_u32(wg0 + wb + 4ul),
                     g2 = moeg_u8_u32(wg0 + wb + 8ul), g3 = moeg_u8_u32(wg0 + wb + 12ul),
                     g4 = moeg_u8_u32(wg0 + wb + 16ul);
                uint u0 = moeg_u8_u32(wu0 + wb + 0ul), u1 = moeg_u8_u32(wu0 + wb + 4ul),
                     u2 = moeg_u8_u32(wu0 + wb + 8ul), u3 = moeg_u8_u32(wu0 + wb + 12ul),
                     u4 = moeg_u8_u32(wu0 + wb + 16ul);
                MoeChunk16 qg_lo, qg_hi, qu_lo, qu_hi;
                moeg_q5_unpack8(g0, (g0 >> 30u) | (g1 << 2u), qg_lo.w0, qg_lo.w1);
                moeg_q5_unpack8((g1 >> 8u) | (g2 << 24u), g2 >> 6u, qg_lo.w2, qg_lo.w3);
                moeg_q5_unpack8((g2 >> 16u) | (g3 << 16u), g3 >> 14u, qg_hi.w0, qg_hi.w1);
                moeg_q5_unpack8((g3 >> 24u) | (g4 << 8u), g4 >> 22u, qg_hi.w2, qg_hi.w3);
                moeg_q5_unpack8(u0, (u0 >> 30u) | (u1 << 2u), qu_lo.w0, qu_lo.w1);
                moeg_q5_unpack8((u1 >> 8u) | (u2 << 24u), u2 >> 6u, qu_lo.w2, qu_lo.w3);
                moeg_q5_unpack8((u2 >> 16u) | (u3 << 16u), u3 >> 14u, qu_hi.w0, qu_hi.w1);
                moeg_q5_unpack8((u3 >> 24u) | (u4 << 8u), u4 >> 22u, qu_hi.w2, qu_hi.w3);
                ag0 = moeg_fold16_factored(x0, x1, x2, x3, qg_lo, sc_g, bi_g, ag0);
                ag0 = moeg_fold16_factored(x4, x5, x6, x7, qg_hi, sc_g, bi_g, ag0);
                au0 = moeg_fold16_factored(x0, x1, x2, x3, qu_lo, sc_u, bi_u, au0);
                au0 = moeg_fold16_factored(x4, x5, x6, x7, qu_hi, sc_u, bi_u, au0);
            }
            if (has_col1) {
                float sc_g = moeg_bf16_to_f32(moeg_u8_u16(sg1 + gb));
                float bi_g = moeg_bf16_to_f32(moeg_u8_u16(bg1 + gb));
                float sc_u = moeg_bf16_to_f32(moeg_u8_u16(su1 + gb));
                float bi_u = moeg_bf16_to_f32(moeg_u8_u16(bu1 + gb));
                uint g0 = moeg_u8_u32(wg1 + wb + 0ul), g1 = moeg_u8_u32(wg1 + wb + 4ul),
                     g2 = moeg_u8_u32(wg1 + wb + 8ul), g3 = moeg_u8_u32(wg1 + wb + 12ul),
                     g4 = moeg_u8_u32(wg1 + wb + 16ul);
                uint u0 = moeg_u8_u32(wu1 + wb + 0ul), u1 = moeg_u8_u32(wu1 + wb + 4ul),
                     u2 = moeg_u8_u32(wu1 + wb + 8ul), u3 = moeg_u8_u32(wu1 + wb + 12ul),
                     u4 = moeg_u8_u32(wu1 + wb + 16ul);
                MoeChunk16 qg_lo, qg_hi, qu_lo, qu_hi;
                moeg_q5_unpack8(g0, (g0 >> 30u) | (g1 << 2u), qg_lo.w0, qg_lo.w1);
                moeg_q5_unpack8((g1 >> 8u) | (g2 << 24u), g2 >> 6u, qg_lo.w2, qg_lo.w3);
                moeg_q5_unpack8((g2 >> 16u) | (g3 << 16u), g3 >> 14u, qg_hi.w0, qg_hi.w1);
                moeg_q5_unpack8((g3 >> 24u) | (g4 << 8u), g4 >> 22u, qg_hi.w2, qg_hi.w3);
                moeg_q5_unpack8(u0, (u0 >> 30u) | (u1 << 2u), qu_lo.w0, qu_lo.w1);
                moeg_q5_unpack8((u1 >> 8u) | (u2 << 24u), u2 >> 6u, qu_lo.w2, qu_lo.w3);
                moeg_q5_unpack8((u2 >> 16u) | (u3 << 16u), u3 >> 14u, qu_hi.w0, qu_hi.w1);
                moeg_q5_unpack8((u3 >> 24u) | (u4 << 8u), u4 >> 22u, qu_hi.w2, qu_hi.w3);
                ag1 = moeg_fold16_factored(x0, x1, x2, x3, qg_lo, sc_g, bi_g, ag1);
                ag1 = moeg_fold16_factored(x4, x5, x6, x7, qg_hi, sc_g, bi_g, ag1);
                au1 = moeg_fold16_factored(x0, x1, x2, x3, qu_lo, sc_u, bi_u, au1);
                au1 = moeg_fold16_factored(x4, x5, x6, x7, qu_hi, sc_u, bi_u, au1);
            }
        }
    } else if constexpr (FMT == MOE_FMT_Q4) {
        uint chunks8 = d / 8u;
        for (uint c8 = lane; c8 < chunks8; c8 += 32u) {
            uint g = c8 >> 3u;
            ulong co = ulong(c8) * 4ul;
            ulong gb = ulong(g) * 2ul;
            device const float4* xv = reinterpret_cast<device const float4*>(x_row + ulong(c8 * 8u));
            float4 x0 = xv[0], x1 = xv[1];

            float4 qg0_0, qg0_1, qu0_0, qu0_1;
            moeg_q4_unpack8_u1(moeg_u8_u32(wg0 + co), qg0_0, qg0_1);
            moeg_q4_unpack8_u1(moeg_u8_u32(wu0 + co), qu0_0, qu0_1);
            ag0 = moeg_fold8_factored(
                x0, x1, qg0_0, qg0_1,
                moeg_bf16_to_f32(moeg_u8_u16(sg0 + gb)),
                moeg_bf16_to_f32(moeg_u8_u16(bg0 + gb)), ag0
            );
            au0 = moeg_fold8_factored(
                x0, x1, qu0_0, qu0_1,
                moeg_bf16_to_f32(moeg_u8_u16(su0 + gb)),
                moeg_bf16_to_f32(moeg_u8_u16(bu0 + gb)), au0
            );

            if (has_col1) {
                float4 qg1_0, qg1_1, qu1_0, qu1_1;
                moeg_q4_unpack8_u1(moeg_u8_u32(wg1 + co), qg1_0, qg1_1);
                moeg_q4_unpack8_u1(moeg_u8_u32(wu1 + co), qu1_0, qu1_1);
                ag1 = moeg_fold8_factored(
                    x0, x1, qg1_0, qg1_1,
                    moeg_bf16_to_f32(moeg_u8_u16(sg1 + gb)),
                    moeg_bf16_to_f32(moeg_u8_u16(bg1 + gb)), ag1
                );
                au1 = moeg_fold8_factored(
                    x0, x1, qu1_0, qu1_1,
                    moeg_bf16_to_f32(moeg_u8_u16(su1 + gb)),
                    moeg_bf16_to_f32(moeg_u8_u16(bu1 + gb)), au1
                );
            }
        }
    } else {
        uint chunks16 = d / 16u;
        for (uint c16 = lane; c16 < chunks16; c16 += 32u) {
            uint g = c16 >> 2u;
            ulong gb = ulong(g) * 2ul;
            device const float4* xv = reinterpret_cast<device const float4*>(x_row + ulong(c16 * 16u));
            float4 x0 = xv[0], x1 = xv[1], x2 = xv[2], x3 = xv[3];

            MoeChunk16 qg0 = moeg_load_chunk16_u8<FMT>(wg0, c16);
            MoeChunk16 qu0 = moeg_load_chunk16_u8<FMT>(wu0, c16);
            ag0 = moeg_fold16_factored(
                x0, x1, x2, x3, qg0,
                moeg_bf16_to_f32(moeg_u8_u16(sg0 + gb)),
                moeg_bf16_to_f32(moeg_u8_u16(bg0 + gb)), ag0
            );
            au0 = moeg_fold16_factored(
                x0, x1, x2, x3, qu0,
                moeg_bf16_to_f32(moeg_u8_u16(su0 + gb)),
                moeg_bf16_to_f32(moeg_u8_u16(bu0 + gb)), au0
            );

            if (has_col1) {
                MoeChunk16 qg1 = moeg_load_chunk16_u8<FMT>(wg1, c16);
                MoeChunk16 qu1 = moeg_load_chunk16_u8<FMT>(wu1, c16);
                ag1 = moeg_fold16_factored(
                    x0, x1, x2, x3, qg1,
                    moeg_bf16_to_f32(moeg_u8_u16(sg1 + gb)),
                    moeg_bf16_to_f32(moeg_u8_u16(bg1 + gb)), ag1
                );
                au1 = moeg_fold16_factored(
                    x0, x1, x2, x3, qu1,
                    moeg_bf16_to_f32(moeg_u8_u16(su1 + gb)),
                    moeg_bf16_to_f32(moeg_u8_u16(bu1 + gb)), au1
                );
            }
        }
    }

    float g_val0 = simd_sum(ag0);
    float u_val0 = simd_sum(au0);
    float g_val1 = simd_sum(ag1);
    float u_val1 = simd_sum(au1);
    if (lane == 0u) {
        ulong dst_base = ulong(tok_start) * ulong(p.intermediate_size);
        inter_out[dst_base + ulong(col0)] =
            moeg_eval_pair(g_val0, u_val0, p.act_kind, p.gate_softcap, p.up_softcap);
        if (has_col1) {
            inter_out[dst_base + ulong(col1)] =
                moeg_eval_pair(g_val1, u_val1, p.act_kind, p.gate_softcap, p.up_softcap);
        }
    }
}

template <uint FMT, uint MAX_T>
MOEG_INLINE void moeg_gemv_split_gate_up_situ_affine(device const float* x,
                                                     device const uchar* gate_packed,
                                                     device const uchar* gate_scales,
                                                     device const uchar* gate_biases,
                                                     device const uchar* up_packed,
                                                     device const uchar* up_scales,
                                                     device const uchar* up_biases,
                                                     device const uint* active_experts,
                                                     device const uint* expert_offsets,
                                                     device const uint* grouped_tokens,
                                                     device float* inter_out,
                                                     constant MoeExecParams& p,
                                                     uint2 group,
                                                     uint tid) {
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint inter_col = group.x * 4u + sg;
    if (inter_col >= p.intermediate_size) {
        return;
    }

    uint active_idx = group.y;
    uint eid = active_experts[active_idx];
    uint tok_start = expert_offsets[active_idx];
    uint tok_end = expert_offsets[active_idx + 1u];
    uint tok_cnt = min(tok_end - tok_start, MAX_T);
    if (tok_cnt == 0u) {
        return;
    }

    uint d = p.hidden_size;
    uint groups_per_row = d / 64u;
    uint words_per_group = (FMT == MOE_FMT_Q4) ? 8u
                         : (FMT == MOE_FMT_Q5) ? 10u
                         : (FMT == MOE_FMT_Q6) ? 12u
                                               : 16u;
    ulong bytes_per_row = ulong(groups_per_row) * ulong(words_per_group) * 4ul;
    ulong sb_bytes_per_row = ulong(groups_per_row) * 2ul;

    ulong row_idx = ulong(eid) * ulong(p.intermediate_size) + ulong(inter_col);
    device const uchar* wg_ptr = gate_packed + row_idx * bytes_per_row;
    device const uchar* wu_ptr = up_packed + row_idx * bytes_per_row;
    device const uchar* sg_ptr = gate_scales + row_idx * sb_bytes_per_row;
    device const uchar* su_ptr = up_scales + row_idx * sb_bytes_per_row;
    device const uchar* bg_ptr = gate_biases + row_idx * sb_bytes_per_row;
    device const uchar* bu_ptr = up_biases + row_idx * sb_bytes_per_row;

    if (tok_cnt == 1u) {
        device const float* x0_row = x + ulong(grouped_tokens[tok_start]) * ulong(d);
        float ag = 0.0f;
        float au = 0.0f;
        if constexpr (FMT == MOE_FMT_Q5) {
            uint num_halves = groups_per_row * 2u;
            for (uint h = lane; h < num_halves; h += 32u) {
                uint g = h >> 1u;
                ulong gb = ulong(g) * 2ul;
                ulong wb = ulong(h) * 20ul;
                float sc_g = moeg_bf16_to_f32(moeg_u8_u16(sg_ptr + gb));
                float bi_g = moeg_bf16_to_f32(moeg_u8_u16(bg_ptr + gb));
                float sc_u = moeg_bf16_to_f32(moeg_u8_u16(su_ptr + gb));
                float bi_u = moeg_bf16_to_f32(moeg_u8_u16(bu_ptr + gb));
                uint g0 = moeg_u8_u32(wg_ptr + wb + 0ul), g1 = moeg_u8_u32(wg_ptr + wb + 4ul),
                     g2 = moeg_u8_u32(wg_ptr + wb + 8ul), g3 = moeg_u8_u32(wg_ptr + wb + 12ul),
                     g4 = moeg_u8_u32(wg_ptr + wb + 16ul);
                uint u0 = moeg_u8_u32(wu_ptr + wb + 0ul), u1 = moeg_u8_u32(wu_ptr + wb + 4ul),
                     u2 = moeg_u8_u32(wu_ptr + wb + 8ul), u3 = moeg_u8_u32(wu_ptr + wb + 12ul),
                     u4 = moeg_u8_u32(wu_ptr + wb + 16ul);
                MoeChunk16 qg_lo, qg_hi, qu_lo, qu_hi;
                moeg_q5_unpack8(g0, (g0 >> 30u) | (g1 << 2u), qg_lo.w0, qg_lo.w1);
                moeg_q5_unpack8((g1 >> 8u) | (g2 << 24u), g2 >> 6u, qg_lo.w2, qg_lo.w3);
                moeg_q5_unpack8((g2 >> 16u) | (g3 << 16u), g3 >> 14u, qg_hi.w0, qg_hi.w1);
                moeg_q5_unpack8((g3 >> 24u) | (g4 << 8u), g4 >> 22u, qg_hi.w2, qg_hi.w3);
                moeg_q5_unpack8(u0, (u0 >> 30u) | (u1 << 2u), qu_lo.w0, qu_lo.w1);
                moeg_q5_unpack8((u1 >> 8u) | (u2 << 24u), u2 >> 6u, qu_lo.w2, qu_lo.w3);
                moeg_q5_unpack8((u2 >> 16u) | (u3 << 16u), u3 >> 14u, qu_hi.w0, qu_hi.w1);
                moeg_q5_unpack8((u3 >> 24u) | (u4 << 8u), u4 >> 22u, qu_hi.w2, qu_hi.w3);
                device const float4* xv = reinterpret_cast<device const float4*>(x0_row + ulong(h * 32u));
                float4 x0 = xv[0], x1 = xv[1], x2 = xv[2], x3 = xv[3];
                float4 x4 = xv[4], x5 = xv[5], x6 = xv[6], x7 = xv[7];
                ag = moeg_fold16_factored(x0, x1, x2, x3, qg_lo, sc_g, bi_g, ag);
                ag = moeg_fold16_factored(x4, x5, x6, x7, qg_hi, sc_g, bi_g, ag);
                au = moeg_fold16_factored(x0, x1, x2, x3, qu_lo, sc_u, bi_u, au);
                au = moeg_fold16_factored(x4, x5, x6, x7, qu_hi, sc_u, bi_u, au);
            }
        } else if constexpr (FMT == MOE_FMT_Q4) {
            uint chunks8 = d / 8u;
            for (uint c8 = lane; c8 < chunks8; c8 += 32u) {
                uint g = c8 >> 3u;
                ulong gb = ulong(g) * 2ul;
                ulong co = ulong(c8) * 4ul;
                float sc_g = moeg_bf16_to_f32(moeg_u8_u16(sg_ptr + gb));
                float bi_g = moeg_bf16_to_f32(moeg_u8_u16(bg_ptr + gb));
                float sc_u = moeg_bf16_to_f32(moeg_u8_u16(su_ptr + gb));
                float bi_u = moeg_bf16_to_f32(moeg_u8_u16(bu_ptr + gb));
                float4 qg0, qg1, qu0, qu1;
                moeg_q4_unpack8_u1(moeg_u8_u32(wg_ptr + co), qg0, qg1);
                moeg_q4_unpack8_u1(moeg_u8_u32(wu_ptr + co), qu0, qu1);
                device const float4* xv = reinterpret_cast<device const float4*>(x0_row + ulong(c8 * 8u));
                float4 x0 = xv[0], x1 = xv[1];
                ag = moeg_fold8_factored(x0, x1, qg0, qg1, sc_g, bi_g, ag);
                au = moeg_fold8_factored(x0, x1, qu0, qu1, sc_u, bi_u, au);
            }
        } else {
            uint chunks16 = d / 16u;
            for (uint c16 = lane; c16 < chunks16; c16 += 32u) {
                uint g = c16 >> 2u;
                ulong gb = ulong(g) * 2ul;
                float sc_g = moeg_bf16_to_f32(moeg_u8_u16(sg_ptr + gb));
                float bi_g = moeg_bf16_to_f32(moeg_u8_u16(bg_ptr + gb));
                float sc_u = moeg_bf16_to_f32(moeg_u8_u16(su_ptr + gb));
                float bi_u = moeg_bf16_to_f32(moeg_u8_u16(bu_ptr + gb));
                MoeChunk16 qg = moeg_load_chunk16_u8<FMT>(wg_ptr, c16);
                MoeChunk16 qu = moeg_load_chunk16_u8<FMT>(wu_ptr, c16);
                device const float4* xv = reinterpret_cast<device const float4*>(x0_row + ulong(c16 * 16u));
                float4 x0 = xv[0], x1 = xv[1], x2 = xv[2], x3 = xv[3];
                ag = moeg_fold16_factored(x0, x1, x2, x3, qg, sc_g, bi_g, ag);
                au = moeg_fold16_factored(x0, x1, x2, x3, qu, sc_u, bi_u, au);
            }
        }
        float g_val = simd_sum(ag);
        float u_val = simd_sum(au);
        if (lane == 0u) {
            inter_out[ulong(tok_start) * ulong(p.intermediate_size) + ulong(inter_col)] =
                moeg_eval_pair(g_val, u_val, p.act_kind, p.gate_softcap, p.up_softcap);
        }
        return;
    }

    if (tok_cnt == 2u) {
        device const float* x0_row = x + ulong(grouped_tokens[tok_start]) * ulong(d);
        device const float* x1_row = x + ulong(grouped_tokens[tok_start + 1u]) * ulong(d);
        float ag0 = 0.0f, ag1 = 0.0f;
        float au0 = 0.0f, au1 = 0.0f;
        if constexpr (FMT == MOE_FMT_Q5) {
            uint num_halves = groups_per_row * 2u;
            for (uint h = lane; h < num_halves; h += 32u) {
                uint g = h >> 1u;
                ulong gb = ulong(g) * 2ul;
                ulong wb = ulong(h) * 20ul;
                float sc_g = moeg_bf16_to_f32(moeg_u8_u16(sg_ptr + gb));
                float bi_g = moeg_bf16_to_f32(moeg_u8_u16(bg_ptr + gb));
                float sc_u = moeg_bf16_to_f32(moeg_u8_u16(su_ptr + gb));
                float bi_u = moeg_bf16_to_f32(moeg_u8_u16(bu_ptr + gb));
                uint g0 = moeg_u8_u32(wg_ptr + wb + 0ul), g1 = moeg_u8_u32(wg_ptr + wb + 4ul),
                     g2 = moeg_u8_u32(wg_ptr + wb + 8ul), g3 = moeg_u8_u32(wg_ptr + wb + 12ul),
                     g4 = moeg_u8_u32(wg_ptr + wb + 16ul);
                uint u0 = moeg_u8_u32(wu_ptr + wb + 0ul), u1 = moeg_u8_u32(wu_ptr + wb + 4ul),
                     u2 = moeg_u8_u32(wu_ptr + wb + 8ul), u3 = moeg_u8_u32(wu_ptr + wb + 12ul),
                     u4 = moeg_u8_u32(wu_ptr + wb + 16ul);
                MoeChunk16 qg_lo, qg_hi, qu_lo, qu_hi;
                moeg_q5_unpack8(g0, (g0 >> 30u) | (g1 << 2u), qg_lo.w0, qg_lo.w1);
                moeg_q5_unpack8((g1 >> 8u) | (g2 << 24u), g2 >> 6u, qg_lo.w2, qg_lo.w3);
                moeg_q5_unpack8((g2 >> 16u) | (g3 << 16u), g3 >> 14u, qg_hi.w0, qg_hi.w1);
                moeg_q5_unpack8((g3 >> 24u) | (g4 << 8u), g4 >> 22u, qg_hi.w2, qg_hi.w3);
                moeg_q5_unpack8(u0, (u0 >> 30u) | (u1 << 2u), qu_lo.w0, qu_lo.w1);
                moeg_q5_unpack8((u1 >> 8u) | (u2 << 24u), u2 >> 6u, qu_lo.w2, qu_lo.w3);
                moeg_q5_unpack8((u2 >> 16u) | (u3 << 16u), u3 >> 14u, qu_hi.w0, qu_hi.w1);
                moeg_q5_unpack8((u3 >> 24u) | (u4 << 8u), u4 >> 22u, qu_hi.w2, qu_hi.w3);
                ulong koff = ulong(h * 32u);
                device const float4* xv0 = reinterpret_cast<device const float4*>(x0_row + koff);
                device const float4* xv1 = reinterpret_cast<device const float4*>(x1_row + koff);
                ag0 = moeg_fold16_factored(xv0[0], xv0[1], xv0[2], xv0[3], qg_lo, sc_g, bi_g, ag0);
                ag0 = moeg_fold16_factored(xv0[4], xv0[5], xv0[6], xv0[7], qg_hi, sc_g, bi_g, ag0);
                au0 = moeg_fold16_factored(xv0[0], xv0[1], xv0[2], xv0[3], qu_lo, sc_u, bi_u, au0);
                au0 = moeg_fold16_factored(xv0[4], xv0[5], xv0[6], xv0[7], qu_hi, sc_u, bi_u, au0);
                ag1 = moeg_fold16_factored(xv1[0], xv1[1], xv1[2], xv1[3], qg_lo, sc_g, bi_g, ag1);
                ag1 = moeg_fold16_factored(xv1[4], xv1[5], xv1[6], xv1[7], qg_hi, sc_g, bi_g, ag1);
                au1 = moeg_fold16_factored(xv1[0], xv1[1], xv1[2], xv1[3], qu_lo, sc_u, bi_u, au1);
                au1 = moeg_fold16_factored(xv1[4], xv1[5], xv1[6], xv1[7], qu_hi, sc_u, bi_u, au1);
            }
        } else if constexpr (FMT == MOE_FMT_Q4) {
            uint chunks8 = d / 8u;
            for (uint c8 = lane; c8 < chunks8; c8 += 32u) {
                uint g = c8 >> 3u;
                ulong gb = ulong(g) * 2ul;
                ulong co = ulong(c8) * 4ul;
                float sc_g = moeg_bf16_to_f32(moeg_u8_u16(sg_ptr + gb));
                float bi_g = moeg_bf16_to_f32(moeg_u8_u16(bg_ptr + gb));
                float sc_u = moeg_bf16_to_f32(moeg_u8_u16(su_ptr + gb));
                float bi_u = moeg_bf16_to_f32(moeg_u8_u16(bu_ptr + gb));
                float4 qg0, qg1, qu0, qu1;
                moeg_q4_unpack8_u1(moeg_u8_u32(wg_ptr + co), qg0, qg1);
                moeg_q4_unpack8_u1(moeg_u8_u32(wu_ptr + co), qu0, qu1);
                ulong koff = ulong(c8 * 8u);
                device const float4* xv0 = reinterpret_cast<device const float4*>(x0_row + koff);
                device const float4* xv1 = reinterpret_cast<device const float4*>(x1_row + koff);
                float4 a0 = xv0[0], a1 = xv0[1];
                float4 b0 = xv1[0], b1 = xv1[1];
                ag0 = moeg_fold8_factored(a0, a1, qg0, qg1, sc_g, bi_g, ag0);
                au0 = moeg_fold8_factored(a0, a1, qu0, qu1, sc_u, bi_u, au0);
                ag1 = moeg_fold8_factored(b0, b1, qg0, qg1, sc_g, bi_g, ag1);
                au1 = moeg_fold8_factored(b0, b1, qu0, qu1, sc_u, bi_u, au1);
            }
        } else {
            uint chunks16 = d / 16u;
            for (uint c16 = lane; c16 < chunks16; c16 += 32u) {
                uint g = c16 >> 2u;
                ulong gb = ulong(g) * 2ul;
                float sc_g = moeg_bf16_to_f32(moeg_u8_u16(sg_ptr + gb));
                float bi_g = moeg_bf16_to_f32(moeg_u8_u16(bg_ptr + gb));
                float sc_u = moeg_bf16_to_f32(moeg_u8_u16(su_ptr + gb));
                float bi_u = moeg_bf16_to_f32(moeg_u8_u16(bu_ptr + gb));
                MoeChunk16 qg = moeg_load_chunk16_u8<FMT>(wg_ptr, c16);
                MoeChunk16 qu = moeg_load_chunk16_u8<FMT>(wu_ptr, c16);
                ulong koff = ulong(c16 * 16u);
                device const float4* xv0 = reinterpret_cast<device const float4*>(x0_row + koff);
                device const float4* xv1 = reinterpret_cast<device const float4*>(x1_row + koff);
                float4 a0 = xv0[0], a1 = xv0[1], a2 = xv0[2], a3 = xv0[3];
                float4 b0 = xv1[0], b1 = xv1[1], b2 = xv1[2], b3 = xv1[3];
                ag0 = moeg_fold16_factored(a0, a1, a2, a3, qg, sc_g, bi_g, ag0);
                au0 = moeg_fold16_factored(a0, a1, a2, a3, qu, sc_u, bi_u, au0);
                ag1 = moeg_fold16_factored(b0, b1, b2, b3, qg, sc_g, bi_g, ag1);
                au1 = moeg_fold16_factored(b0, b1, b2, b3, qu, sc_u, bi_u, au1);
            }
        }
        float gv0 = simd_sum(ag0), uv0 = simd_sum(au0);
        float gv1 = simd_sum(ag1), uv1 = simd_sum(au1);
        if (lane == 0u) {
            inter_out[ulong(tok_start) * ulong(p.intermediate_size) + ulong(inter_col)] =
                moeg_eval_pair(gv0, uv0, p.act_kind, p.gate_softcap, p.up_softcap);
            inter_out[ulong(tok_start + 1u) * ulong(p.intermediate_size) + ulong(inter_col)] =
                moeg_eval_pair(gv1, uv1, p.act_kind, p.gate_softcap, p.up_softcap);
        }
        return;
    }

    uint toks[MAX_T];
    float acc_g[MAX_T];
    float acc_u[MAX_T];
    #pragma unroll
    for (uint t = 0u; t < MAX_T; ++t) {
        toks[t] = (t < tok_cnt) ? grouped_tokens[tok_start + t] : 0u;
        acc_g[t] = 0.0f;
        acc_u[t] = 0.0f;
    }

    if constexpr (FMT == MOE_FMT_Q5) {
        uint num_halves = groups_per_row * 2u;
        for (uint h = lane; h < num_halves; h += 32u) {
            uint g = h >> 1u;
            ulong gb = ulong(g) * 2ul;
            ulong wb = ulong(h) * 20ul;
            float sc_g = moeg_bf16_to_f32(moeg_u8_u16(sg_ptr + gb));
            float bi_g = moeg_bf16_to_f32(moeg_u8_u16(bg_ptr + gb));
            float sc_u = moeg_bf16_to_f32(moeg_u8_u16(su_ptr + gb));
            float bi_u = moeg_bf16_to_f32(moeg_u8_u16(bu_ptr + gb));
            uint g0 = moeg_u8_u32(wg_ptr + wb + 0ul), g1 = moeg_u8_u32(wg_ptr + wb + 4ul),
                 g2 = moeg_u8_u32(wg_ptr + wb + 8ul), g3 = moeg_u8_u32(wg_ptr + wb + 12ul),
                 g4 = moeg_u8_u32(wg_ptr + wb + 16ul);
            uint u0 = moeg_u8_u32(wu_ptr + wb + 0ul), u1 = moeg_u8_u32(wu_ptr + wb + 4ul),
                 u2 = moeg_u8_u32(wu_ptr + wb + 8ul), u3 = moeg_u8_u32(wu_ptr + wb + 12ul),
                 u4 = moeg_u8_u32(wu_ptr + wb + 16ul);

            MoeChunk16 qg_lo, qg_hi, qu_lo, qu_hi;
            moeg_q5_unpack8(g0, (g0 >> 30u) | (g1 << 2u), qg_lo.w0, qg_lo.w1);
            moeg_q5_unpack8((g1 >> 8u) | (g2 << 24u), g2 >> 6u, qg_lo.w2, qg_lo.w3);
            moeg_q5_unpack8((g2 >> 16u) | (g3 << 16u), g3 >> 14u, qg_hi.w0, qg_hi.w1);
            moeg_q5_unpack8((g3 >> 24u) | (g4 << 8u), g4 >> 22u, qg_hi.w2, qg_hi.w3);
            moeg_q5_unpack8(u0, (u0 >> 30u) | (u1 << 2u), qu_lo.w0, qu_lo.w1);
            moeg_q5_unpack8((u1 >> 8u) | (u2 << 24u), u2 >> 6u, qu_lo.w2, qu_lo.w3);
            moeg_q5_unpack8((u2 >> 16u) | (u3 << 16u), u3 >> 14u, qu_hi.w0, qu_hi.w1);
            moeg_q5_unpack8((u3 >> 24u) | (u4 << 8u), u4 >> 22u, qu_hi.w2, qu_hi.w3);

            uint k_off = h * 32u;
            #pragma unroll
            for (uint t = 0u; t < MAX_T; ++t) {
                if (t < tok_cnt) {
                    device const float4* xv = reinterpret_cast<device const float4*>(
                        x + ulong(toks[t]) * ulong(d) + ulong(k_off)
                    );
                    float4 x0 = xv[0], x1 = xv[1], x2 = xv[2], x3 = xv[3];
                    float4 x4 = xv[4], x5 = xv[5], x6 = xv[6], x7 = xv[7];
                    acc_g[t] = moeg_fold16_factored(x0, x1, x2, x3, qg_lo, sc_g, bi_g, acc_g[t]);
                    acc_g[t] = moeg_fold16_factored(x4, x5, x6, x7, qg_hi, sc_g, bi_g, acc_g[t]);
                    acc_u[t] = moeg_fold16_factored(x0, x1, x2, x3, qu_lo, sc_u, bi_u, acc_u[t]);
                    acc_u[t] = moeg_fold16_factored(x4, x5, x6, x7, qu_hi, sc_u, bi_u, acc_u[t]);
                }
            }
        }
    } else if constexpr (FMT == MOE_FMT_Q4) {
        uint chunks8 = d / 8u;
        for (uint c8 = lane; c8 < chunks8; c8 += 32u) {
            uint g = c8 >> 3u;
            ulong gb = ulong(g) * 2ul;
            ulong co = ulong(c8) * 4ul;
            float sc_g = moeg_bf16_to_f32(moeg_u8_u16(sg_ptr + gb));
            float bi_g = moeg_bf16_to_f32(moeg_u8_u16(bg_ptr + gb));
            float sc_u = moeg_bf16_to_f32(moeg_u8_u16(su_ptr + gb));
            float bi_u = moeg_bf16_to_f32(moeg_u8_u16(bu_ptr + gb));
            float4 qg0, qg1, qu0, qu1;
            moeg_q4_unpack8_u1(moeg_u8_u32(wg_ptr + co), qg0, qg1);
            moeg_q4_unpack8_u1(moeg_u8_u32(wu_ptr + co), qu0, qu1);
            uint k_off = c8 * 8u;
            #pragma unroll
            for (uint t = 0u; t < MAX_T; ++t) {
                if (t < tok_cnt) {
                    device const float4* xv = reinterpret_cast<device const float4*>(
                        x + ulong(toks[t]) * ulong(d) + ulong(k_off)
                    );
                    float4 x0 = xv[0], x1 = xv[1];
                    acc_g[t] = moeg_fold8_factored(x0, x1, qg0, qg1, sc_g, bi_g, acc_g[t]);
                    acc_u[t] = moeg_fold8_factored(x0, x1, qu0, qu1, sc_u, bi_u, acc_u[t]);
                }
            }
        }
    } else {
        uint chunks16 = d / 16u;
        for (uint c16 = lane; c16 < chunks16; c16 += 32u) {
            uint g = c16 >> 2u;
            ulong gb = ulong(g) * 2ul;
            float sc_g = moeg_bf16_to_f32(moeg_u8_u16(sg_ptr + gb));
            float bi_g = moeg_bf16_to_f32(moeg_u8_u16(bg_ptr + gb));
            float sc_u = moeg_bf16_to_f32(moeg_u8_u16(su_ptr + gb));
            float bi_u = moeg_bf16_to_f32(moeg_u8_u16(bu_ptr + gb));

            MoeChunk16 qg = moeg_load_chunk16_u8<FMT>(wg_ptr, c16);
            MoeChunk16 qu = moeg_load_chunk16_u8<FMT>(wu_ptr, c16);

            uint k_off = c16 * 16u;
            #pragma unroll
            for (uint t = 0u; t < MAX_T; ++t) {
                if (t < tok_cnt) {
                    device const float4* xv = reinterpret_cast<device const float4*>(
                        x + ulong(toks[t]) * ulong(d) + ulong(k_off)
                    );
                    float4 x0 = xv[0], x1 = xv[1], x2 = xv[2], x3 = xv[3];
                    acc_g[t] = moeg_fold16_factored(x0, x1, x2, x3, qg, sc_g, bi_g, acc_g[t]);
                    acc_u[t] = moeg_fold16_factored(x0, x1, x2, x3, qu, sc_u, bi_u, acc_u[t]);
                }
            }
        }
    }

    #pragma unroll
    for (uint t = 0u; t < MAX_T; ++t) {
        if (t < tok_cnt) {
            float g_val = simd_sum(acc_g[t]);
            float u_val = simd_sum(acc_u[t]);
            if (lane == 0u) {
                inter_out[ulong(tok_start + t) * ulong(p.intermediate_size) + ulong(inter_col)] =
                    moeg_eval_pair(g_val, u_val, p.act_kind, p.gate_softcap, p.up_softcap);
            }
        }
    }
}

template <uint MAX_T>
MOEG_INLINE void moeg_gemv_split_gate_up_situ_q4_c2_impl(device const float* x,
                                                         device const uchar* gate_packed,
                                                         device const uchar* gate_scales,
                                                         device const uchar* gate_biases,
                                                         device const uchar* up_packed,
                                                         device const uchar* up_scales,
                                                         device const uchar* up_biases,
                                                         device const uint* active_experts,
                                                         device const uint* expert_offsets,
                                                         device const uint* grouped_tokens,
                                                         device float* inter_out,
                                                         constant MoeExecParams& p,
                                                         uint2 group,
                                                         uint tid) {
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint col0 = group.x * 8u + sg * 2u;
    if (col0 >= p.intermediate_size) {
        return;
    }
    bool has_col1 = (col0 + 1u) < p.intermediate_size;
    uint col1 = has_col1 ? (col0 + 1u) : col0;

    uint active_idx = group.y;
    uint eid = active_experts[active_idx];
    uint tok_start = expert_offsets[active_idx];
    uint tok_end = expert_offsets[active_idx + 1u];
    uint tok_cnt = min(tok_end - tok_start, MAX_T);
    if (tok_cnt == 0u) {
        return;
    }

    uint d = p.hidden_size;
    uint groups_per_row = d >> 6u;
    ulong bytes_per_row = ulong(groups_per_row) * 32ul;
    ulong sb_bytes_per_row = ulong(groups_per_row) * 2ul;
    ulong exp_base = ulong(eid) * ulong(p.intermediate_size);

    ulong r0 = exp_base + ulong(col0);
    ulong r1 = exp_base + ulong(col1);

    device const uchar* wg0 = gate_packed + r0 * bytes_per_row;
    device const uchar* wu0 = up_packed + r0 * bytes_per_row;
    device const uchar* sg0 = gate_scales + r0 * sb_bytes_per_row;
    device const uchar* su0 = up_scales + r0 * sb_bytes_per_row;
    device const uchar* bg0 = gate_biases + r0 * sb_bytes_per_row;
    device const uchar* bu0 = up_biases + r0 * sb_bytes_per_row;

    device const uchar* wg1 = gate_packed + r1 * bytes_per_row;
    device const uchar* wu1 = up_packed + r1 * bytes_per_row;
    device const uchar* sg1 = gate_scales + r1 * sb_bytes_per_row;
    device const uchar* su1 = up_scales + r1 * sb_bytes_per_row;
    device const uchar* bg1 = gate_biases + r1 * sb_bytes_per_row;
    device const uchar* bu1 = up_biases + r1 * sb_bytes_per_row;

    uint chunks8 = d >> 3u;

    if (tok_cnt == 1u) {
        device const float* x0_row = x + ulong(grouped_tokens[tok_start]) * ulong(d);
        float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
        for (uint c8 = lane; c8 < chunks8; c8 += 32u) {
            uint g = c8 >> 3u;
            ulong co = ulong(c8) * 4ul;
            ulong gb = ulong(g) * 2ul;
            device const float4* xv = reinterpret_cast<device const float4*>(x0_row + ulong(c8 * 8u));
            float4 x0 = xv[0], x1 = xv[1];

            float4 qg0_0, qg0_1, qu0_0, qu0_1;
            moeg_q4_unpack8_u1(moeg_u8_u32(wg0 + co), qg0_0, qg0_1);
            moeg_q4_unpack8_u1(moeg_u8_u32(wu0 + co), qu0_0, qu0_1);
            ag0 = moeg_fold8_factored(x0, x1, qg0_0, qg0_1, moeg_bf16_to_f32(moeg_u8_u16(sg0 + gb)), moeg_bf16_to_f32(moeg_u8_u16(bg0 + gb)), ag0);
            au0 = moeg_fold8_factored(x0, x1, qu0_0, qu0_1, moeg_bf16_to_f32(moeg_u8_u16(su0 + gb)), moeg_bf16_to_f32(moeg_u8_u16(bu0 + gb)), au0);

            if (has_col1) {
                float4 qg1_0, qg1_1, qu1_0, qu1_1;
                moeg_q4_unpack8_u1(moeg_u8_u32(wg1 + co), qg1_0, qg1_1);
                moeg_q4_unpack8_u1(moeg_u8_u32(wu1 + co), qu1_0, qu1_1);
                ag1 = moeg_fold8_factored(x0, x1, qg1_0, qg1_1, moeg_bf16_to_f32(moeg_u8_u16(sg1 + gb)), moeg_bf16_to_f32(moeg_u8_u16(bg1 + gb)), ag1);
                au1 = moeg_fold8_factored(x0, x1, qu1_0, qu1_1, moeg_bf16_to_f32(moeg_u8_u16(su1 + gb)), moeg_bf16_to_f32(moeg_u8_u16(bu1 + gb)), au1);
            }
        }
        float gv0 = simd_sum(ag0), uv0 = simd_sum(au0);
        float gv1 = simd_sum(ag1), uv1 = simd_sum(au1);
        if (lane == 0u) {
            ulong dst_base = ulong(tok_start) * ulong(p.intermediate_size);
            inter_out[dst_base + ulong(col0)] =
                moeg_eval_pair(gv0, uv0, p.act_kind, p.gate_softcap, p.up_softcap);
            if (has_col1) {
                inter_out[dst_base + ulong(col1)] =
                    moeg_eval_pair(gv1, uv1, p.act_kind, p.gate_softcap, p.up_softcap);
            }
        }
        return;
    }

    if (tok_cnt == 2u) {
        device const float* x0_row = x + ulong(grouped_tokens[tok_start]) * ulong(d);
        device const float* x1_row = x + ulong(grouped_tokens[tok_start + 1u]) * ulong(d);
        float ag00 = 0.0f, au00 = 0.0f, ag01 = 0.0f, au01 = 0.0f;
        float ag10 = 0.0f, au10 = 0.0f, ag11 = 0.0f, au11 = 0.0f;
        for (uint c8 = lane; c8 < chunks8; c8 += 32u) {
            uint g = c8 >> 3u;
            ulong co = ulong(c8) * 4ul;
            ulong gb = ulong(g) * 2ul;
            ulong koff = ulong(c8 * 8u);
            device const float4* xv0 = reinterpret_cast<device const float4*>(x0_row + koff);
            device const float4* xv1 = reinterpret_cast<device const float4*>(x1_row + koff);
            float4 a0 = xv0[0], a1 = xv0[1];
            float4 b0 = xv1[0], b1 = xv1[1];

            float sc_g0 = moeg_bf16_to_f32(moeg_u8_u16(sg0 + gb));
            float bi_g0 = moeg_bf16_to_f32(moeg_u8_u16(bg0 + gb));
            float sc_u0 = moeg_bf16_to_f32(moeg_u8_u16(su0 + gb));
            float bi_u0 = moeg_bf16_to_f32(moeg_u8_u16(bu0 + gb));
            float4 qg0_0, qg0_1, qu0_0, qu0_1;
            moeg_q4_unpack8_u1(moeg_u8_u32(wg0 + co), qg0_0, qg0_1);
            moeg_q4_unpack8_u1(moeg_u8_u32(wu0 + co), qu0_0, qu0_1);
            ag00 = moeg_fold8_factored(a0, a1, qg0_0, qg0_1, sc_g0, bi_g0, ag00);
            au00 = moeg_fold8_factored(a0, a1, qu0_0, qu0_1, sc_u0, bi_u0, au00);
            ag10 = moeg_fold8_factored(b0, b1, qg0_0, qg0_1, sc_g0, bi_g0, ag10);
            au10 = moeg_fold8_factored(b0, b1, qu0_0, qu0_1, sc_u0, bi_u0, au10);

            if (has_col1) {
                float sc_g1 = moeg_bf16_to_f32(moeg_u8_u16(sg1 + gb));
                float bi_g1 = moeg_bf16_to_f32(moeg_u8_u16(bg1 + gb));
                float sc_u1 = moeg_bf16_to_f32(moeg_u8_u16(su1 + gb));
                float bi_u1 = moeg_bf16_to_f32(moeg_u8_u16(bu1 + gb));
                float4 qg1_0, qg1_1, qu1_0, qu1_1;
                moeg_q4_unpack8_u1(moeg_u8_u32(wg1 + co), qg1_0, qg1_1);
                moeg_q4_unpack8_u1(moeg_u8_u32(wu1 + co), qu1_0, qu1_1);
                ag01 = moeg_fold8_factored(a0, a1, qg1_0, qg1_1, sc_g1, bi_g1, ag01);
                au01 = moeg_fold8_factored(a0, a1, qu1_0, qu1_1, sc_u1, bi_u1, au01);
                ag11 = moeg_fold8_factored(b0, b1, qg1_0, qg1_1, sc_g1, bi_g1, ag11);
                au11 = moeg_fold8_factored(b0, b1, qu1_0, qu1_1, sc_u1, bi_u1, au11);
            }
        }
        float gv00 = simd_sum(ag00), uv00 = simd_sum(au00);
        float gv10 = simd_sum(ag10), uv10 = simd_sum(au10);
        float gv01 = simd_sum(ag01), uv01 = simd_sum(au01);
        float gv11 = simd_sum(ag11), uv11 = simd_sum(au11);
        if (lane == 0u) {
            ulong dst0 = ulong(tok_start) * ulong(p.intermediate_size);
            ulong dst1 = ulong(tok_start + 1u) * ulong(p.intermediate_size);
            inter_out[dst0 + ulong(col0)] = moeg_eval_pair(gv00, uv00, p.act_kind, p.gate_softcap, p.up_softcap);
            inter_out[dst1 + ulong(col0)] = moeg_eval_pair(gv10, uv10, p.act_kind, p.gate_softcap, p.up_softcap);
            if (has_col1) {
                inter_out[dst0 + ulong(col1)] = moeg_eval_pair(gv01, uv01, p.act_kind, p.gate_softcap, p.up_softcap);
                inter_out[dst1 + ulong(col1)] = moeg_eval_pair(gv11, uv11, p.act_kind, p.gate_softcap, p.up_softcap);
            }
        }
        return;
    }

    uint toks[MAX_T];
    float acc_g0[MAX_T], acc_u0[MAX_T], acc_g1[MAX_T], acc_u1[MAX_T];
    #pragma unroll
    for (uint t = 0u; t < MAX_T; ++t) {
        toks[t] = (t < tok_cnt) ? grouped_tokens[tok_start + t] : 0u;
        acc_g0[t] = 0.0f;
        acc_u0[t] = 0.0f;
        acc_g1[t] = 0.0f;
        acc_u1[t] = 0.0f;
    }

    for (uint c8 = lane; c8 < chunks8; c8 += 32u) {
        uint g = c8 >> 3u;
        ulong co = ulong(c8) * 4ul;
        ulong gb = ulong(g) * 2ul;
        float sc_g0 = moeg_bf16_to_f32(moeg_u8_u16(sg0 + gb));
        float bi_g0 = moeg_bf16_to_f32(moeg_u8_u16(bg0 + gb));
        float sc_u0 = moeg_bf16_to_f32(moeg_u8_u16(su0 + gb));
        float bi_u0 = moeg_bf16_to_f32(moeg_u8_u16(bu0 + gb));
        float4 qg0_0, qg0_1, qu0_0, qu0_1;
        moeg_q4_unpack8_u1(moeg_u8_u32(wg0 + co), qg0_0, qg0_1);
        moeg_q4_unpack8_u1(moeg_u8_u32(wu0 + co), qu0_0, qu0_1);

        float sc_g1 = 0.0f, bi_g1 = 0.0f, sc_u1 = 0.0f, bi_u1 = 0.0f;
        float4 qg1_0 = float4(0.0f), qg1_1 = float4(0.0f), qu1_0 = float4(0.0f), qu1_1 = float4(0.0f);
        if (has_col1) {
            sc_g1 = moeg_bf16_to_f32(moeg_u8_u16(sg1 + gb));
            bi_g1 = moeg_bf16_to_f32(moeg_u8_u16(bg1 + gb));
            sc_u1 = moeg_bf16_to_f32(moeg_u8_u16(su1 + gb));
            bi_u1 = moeg_bf16_to_f32(moeg_u8_u16(bu1 + gb));
            moeg_q4_unpack8_u1(moeg_u8_u32(wg1 + co), qg1_0, qg1_1);
            moeg_q4_unpack8_u1(moeg_u8_u32(wu1 + co), qu1_0, qu1_1);
        }

        uint k_off = c8 * 8u;
        #pragma unroll
        for (uint t = 0u; t < MAX_T; ++t) {
            if (t < tok_cnt) {
                device const float4* xv = reinterpret_cast<device const float4*>(
                    x + ulong(toks[t]) * ulong(d) + ulong(k_off)
                );
                float4 x0 = xv[0], x1 = xv[1];
                acc_g0[t] = moeg_fold8_factored(x0, x1, qg0_0, qg0_1, sc_g0, bi_g0, acc_g0[t]);
                acc_u0[t] = moeg_fold8_factored(x0, x1, qu0_0, qu0_1, sc_u0, bi_u0, acc_u0[t]);
                if (has_col1) {
                    acc_g1[t] = moeg_fold8_factored(x0, x1, qg1_0, qg1_1, sc_g1, bi_g1, acc_g1[t]);
                    acc_u1[t] = moeg_fold8_factored(x0, x1, qu1_0, qu1_1, sc_u1, bi_u1, acc_u1[t]);
                }
            }
        }
    }

    #pragma unroll
    for (uint t = 0u; t < MAX_T; ++t) {
        if (t < tok_cnt) {
            float gv0 = simd_sum(acc_g0[t]);
            float uv0 = simd_sum(acc_u0[t]);
            float gv1 = simd_sum(acc_g1[t]);
            float uv1 = simd_sum(acc_u1[t]);
            if (lane == 0u) {
                ulong dst = ulong(tok_start + t) * ulong(p.intermediate_size);
                inter_out[dst + ulong(col0)] =
                    moeg_eval_pair(gv0, uv0, p.act_kind, p.gate_softcap, p.up_softcap);
                if (has_col1) {
                    inter_out[dst + ulong(col1)] =
                        moeg_eval_pair(gv1, uv1, p.act_kind, p.gate_softcap, p.up_softcap);
                }
            }
        }
    }
}

template <bool W_BF16>
MOEG_INLINE void moeg_gemv_split_gate_up_situ_dense(device const float* x,
                                                    device const uchar* gate_weight,
                                                    device const uchar* up_weight,
                                                    device const uint* active_experts,
                                                    device const uint* expert_offsets,
                                                    device const uint* grouped_tokens,
                                                    device float* inter_out,
                                                    constant MoeExecParams& p,
                                                    uint2 group,
                                                    uint tid) {
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint inter_col = group.x * 4u + sg;
    if (inter_col >= p.intermediate_size) {
        return;
    }

    uint active_idx = group.y;
    uint eid = active_experts[active_idx];
    uint tok_start = expert_offsets[active_idx];
    uint tok_end = expert_offsets[active_idx + 1u];
    uint tok_cnt = tok_end - tok_start;
    if (tok_cnt == 0u) {
        return;
    }

    uint d = p.hidden_size;
    ulong elem_bytes = W_BF16 ? 2ul : 4ul;
    ulong row_bytes = ulong(d) * elem_bytes;
    ulong row_idx = ulong(eid) * ulong(p.intermediate_size) + ulong(inter_col);
    device const uchar* wg_ptr = gate_weight + row_idx * row_bytes;
    device const uchar* wu_ptr = up_weight + row_idx * row_bytes;

    for (uint base_t = 0u; base_t < tok_cnt; base_t += MOEG_MAX_GEMV_TOKENS) {
        uint chunk_t = min(tok_cnt - base_t, MOEG_MAX_GEMV_TOKENS);
        float acc_g[MOEG_MAX_GEMV_TOKENS];
        float acc_u[MOEG_MAX_GEMV_TOKENS];
        for (uint t = 0u; t < chunk_t; ++t) {
            acc_g[t] = 0.0f;
            acc_u[t] = 0.0f;
        }

        uint vec_end = d & ~3u;
        for (uint k = lane * 4u; k < vec_end; k += 128u) {
            float4 wg4, wu4;
            if constexpr (W_BF16) {
                ushort4 gb = moeg_u8_u16x4(wg_ptr + ulong(k) * 2ul);
                ushort4 ub = moeg_u8_u16x4(wu_ptr + ulong(k) * 2ul);
                wg4 = as_type<float4>(uint4(gb) << 16u);
                wu4 = as_type<float4>(uint4(ub) << 16u);
            } else {
                wg4 = moeg_u8_f32x4(wg_ptr + ulong(k) * 4ul);
                wu4 = moeg_u8_f32x4(wu_ptr + ulong(k) * 4ul);
            }
            for (uint t = 0u; t < chunk_t; ++t) {
                uint tok = grouped_tokens[tok_start + base_t + t];
                float4 xv = *reinterpret_cast<device const packed_float4*>(
                    x + ulong(tok) * ulong(d) + ulong(k)
                );
                float4 pg = xv * wg4;
                float4 pu = xv * wu4;
                acc_g[t] += (pg.x + pg.y) + (pg.z + pg.w);
                acc_u[t] += (pu.x + pu.y) + (pu.z + pu.w);
            }
        }
        for (uint k = vec_end + lane; k < d; k += 32u) {
            float wg_s = W_BF16
                ? moeg_bf16_to_f32(moeg_u8_u16(wg_ptr + ulong(k) * 2ul))
                : moeg_u8_f32(wg_ptr + ulong(k) * 4ul);
            float wu_s = W_BF16
                ? moeg_bf16_to_f32(moeg_u8_u16(wu_ptr + ulong(k) * 2ul))
                : moeg_u8_f32(wu_ptr + ulong(k) * 4ul);
            for (uint t = 0u; t < chunk_t; ++t) {
                uint tok = grouped_tokens[tok_start + base_t + t];
                float xv = x[ulong(tok) * ulong(d) + ulong(k)];
                acc_g[t] = fma(xv, wg_s, acc_g[t]);
                acc_u[t] = fma(xv, wu_s, acc_u[t]);
            }
        }

        for (uint t = 0u; t < chunk_t; ++t) {
            float g_val = simd_sum(acc_g[t]);
            float u_val = simd_sum(acc_u[t]);
            if (lane == 0u) {
                inter_out[ulong(tok_start + base_t + t) * ulong(p.intermediate_size) + ulong(inter_col)] =
                    moeg_eval_pair(g_val, u_val, p.act_kind, p.gate_softcap, p.up_softcap);
            }
        }
    }
}

template <uint FMT>
MOEG_INLINE void moeg_gemv_w2_u8_affine_r1(device const float* inter_in,
                                           device const uchar* packed,
                                           device const uchar* scales,
                                           device const uchar* biases,
                                           device const uint* active_experts,
                                           device const uint* expert_offsets,
                                           device const float* grouped_weights,
                                           device float* expert_y,
                                           constant MoeExecParams& p,
                                           uint2 group,
                                           uint tid) {
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint col0 = group.x * 8u + sg * 2u;
    if (col0 >= p.hidden_size) {
        return;
    }
    bool has_col1 = (col0 + 1u) < p.hidden_size;
    uint col1 = has_col1 ? (col0 + 1u) : col0;

    uint active_idx = group.y;
    uint eid = active_experts[active_idx];
    uint tok_start = expert_offsets[active_idx];
    uint tok_end = expert_offsets[active_idx + 1u];
    if (tok_end <= tok_start) {
        return;
    }

    uint in_f = p.intermediate_size;
    uint groups_per_row = in_f / 64u;
    uint words_per_group = (FMT == MOE_FMT_Q4) ? 8u
                         : (FMT == MOE_FMT_Q5) ? 10u
                         : (FMT == MOE_FMT_Q6) ? 12u
                                               : 16u;
    ulong bytes_per_row = ulong(groups_per_row) * ulong(words_per_group) * 4ul;
    ulong sb_bytes_per_row = ulong(groups_per_row) * 2ul;
    ulong exp_base = ulong(eid) * ulong(p.hidden_size);
    ulong row0 = exp_base + ulong(col0);
    ulong row1 = exp_base + ulong(col1);

    device const uchar* w0_ptr = packed + row0 * bytes_per_row;
    device const uchar* s0_ptr = scales + row0 * sb_bytes_per_row;
    device const uchar* b0_ptr = biases + row0 * sb_bytes_per_row;
    device const uchar* w1_ptr = packed + row1 * bytes_per_row;
    device const uchar* s1_ptr = scales + row1 * sb_bytes_per_row;
    device const uchar* b1_ptr = biases + row1 * sb_bytes_per_row;

    device const float* x_row = inter_in + ulong(tok_start) * ulong(in_f);
    float a0 = 0.0f;
    float a1 = 0.0f;

    if constexpr (FMT == MOE_FMT_Q5) {
        uint num_halves = groups_per_row * 2u;
        for (uint h = lane; h < num_halves; h += 32u) {
            uint g = h >> 1u;
            ulong gb = ulong(g) * 2ul;
            ulong wb = ulong(h) * 20ul;
            device const float4* xv = reinterpret_cast<device const float4*>(x_row + ulong(h * 32u));
            float4 x0 = xv[0], x1 = xv[1], x2 = xv[2], x3 = xv[3];
            float4 x4 = xv[4], x5 = xv[5], x6 = xv[6], x7 = xv[7];
            {
                float sc = moeg_bf16_to_f32(moeg_u8_u16(s0_ptr + gb));
                float bi = moeg_bf16_to_f32(moeg_u8_u16(b0_ptr + gb));
                uint u0 = moeg_u8_u32(w0_ptr + wb + 0ul), u1 = moeg_u8_u32(w0_ptr + wb + 4ul),
                     u2 = moeg_u8_u32(w0_ptr + wb + 8ul), u3 = moeg_u8_u32(w0_ptr + wb + 12ul),
                     u4 = moeg_u8_u32(w0_ptr + wb + 16ul);
                MoeChunk16 q_lo, q_hi;
                moeg_q5_unpack8(u0, (u0 >> 30u) | (u1 << 2u), q_lo.w0, q_lo.w1);
                moeg_q5_unpack8((u1 >> 8u) | (u2 << 24u), u2 >> 6u, q_lo.w2, q_lo.w3);
                moeg_q5_unpack8((u2 >> 16u) | (u3 << 16u), u3 >> 14u, q_hi.w0, q_hi.w1);
                moeg_q5_unpack8((u3 >> 24u) | (u4 << 8u), u4 >> 22u, q_hi.w2, q_hi.w3);
                a0 = moeg_fold16_factored(x0, x1, x2, x3, q_lo, sc, bi, a0);
                a0 = moeg_fold16_factored(x4, x5, x6, x7, q_hi, sc, bi, a0);
            }
            if (has_col1) {
                float sc = moeg_bf16_to_f32(moeg_u8_u16(s1_ptr + gb));
                float bi = moeg_bf16_to_f32(moeg_u8_u16(b1_ptr + gb));
                uint u0 = moeg_u8_u32(w1_ptr + wb + 0ul), u1 = moeg_u8_u32(w1_ptr + wb + 4ul),
                     u2 = moeg_u8_u32(w1_ptr + wb + 8ul), u3 = moeg_u8_u32(w1_ptr + wb + 12ul),
                     u4 = moeg_u8_u32(w1_ptr + wb + 16ul);
                MoeChunk16 q_lo, q_hi;
                moeg_q5_unpack8(u0, (u0 >> 30u) | (u1 << 2u), q_lo.w0, q_lo.w1);
                moeg_q5_unpack8((u1 >> 8u) | (u2 << 24u), u2 >> 6u, q_lo.w2, q_lo.w3);
                moeg_q5_unpack8((u2 >> 16u) | (u3 << 16u), u3 >> 14u, q_hi.w0, q_hi.w1);
                moeg_q5_unpack8((u3 >> 24u) | (u4 << 8u), u4 >> 22u, q_hi.w2, q_hi.w3);
                a1 = moeg_fold16_factored(x0, x1, x2, x3, q_lo, sc, bi, a1);
                a1 = moeg_fold16_factored(x4, x5, x6, x7, q_hi, sc, bi, a1);
            }
        }
    } else {
        uint chunks16 = in_f / 16u;
        for (uint c16 = lane; c16 < chunks16; c16 += 32u) {
            uint g = c16 >> 2u;
            ulong gb = ulong(g) * 2ul;
            device const float4* xv = reinterpret_cast<device const float4*>(x_row + ulong(c16 * 16u));
            float4 x0 = xv[0], x1 = xv[1], x2 = xv[2], x3 = xv[3];

            MoeChunk16 q0 = moeg_load_chunk16_u8<FMT>(w0_ptr, c16);
            a0 = moeg_fold16_factored(
                x0, x1, x2, x3, q0,
                moeg_bf16_to_f32(moeg_u8_u16(s0_ptr + gb)),
                moeg_bf16_to_f32(moeg_u8_u16(b0_ptr + gb)), a0
            );
            if (has_col1) {
                MoeChunk16 q1 = moeg_load_chunk16_u8<FMT>(w1_ptr, c16);
                a1 = moeg_fold16_factored(
                    x0, x1, x2, x3, q1,
                    moeg_bf16_to_f32(moeg_u8_u16(s1_ptr + gb)),
                    moeg_bf16_to_f32(moeg_u8_u16(b1_ptr + gb)), a1
                );
            }
        }
    }

    float sum0 = simd_sum(a0);
    float sum1 = simd_sum(a1);
    if (lane == 0u) {
        float rw = grouped_weights[tok_start];
        ulong dst_base = ulong(tok_start) * ulong(p.hidden_size);
        expert_y[dst_base + ulong(col0)] = sum0 * rw;
        if (has_col1) {
            expert_y[dst_base + ulong(col1)] = sum1 * rw;
        }
    }
}

template <uint FMT, uint MAX_T>
MOEG_INLINE void moeg_gemv_w2_u8_affine(device const float* inter_in,
                                        device const uchar* packed,
                                        device const uchar* scales,
                                        device const uchar* biases,
                                        device const uint* active_experts,
                                        device const uint* expert_offsets,
                                        device const float* grouped_weights,
                                        device float* expert_y,
                                        constant MoeExecParams& p,
                                        uint2 group,
                                        uint tid) {
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint d_col = group.x * 4u + sg;
    if (d_col >= p.hidden_size) {
        return;
    }

    uint active_idx = group.y;
    uint eid = active_experts[active_idx];
    uint tok_start = expert_offsets[active_idx];
    uint tok_end = expert_offsets[active_idx + 1u];
    uint tok_cnt = min(tok_end - tok_start, MAX_T);
    if (tok_cnt == 0u) {
        return;
    }

    uint in_f = p.intermediate_size;
    uint groups_per_row = in_f / 64u;
    uint words_per_group = (FMT == MOE_FMT_Q4) ? 8u
                         : (FMT == MOE_FMT_Q5) ? 10u
                         : (FMT == MOE_FMT_Q6) ? 12u
                                               : 16u;
    ulong bytes_per_row = ulong(groups_per_row) * ulong(words_per_group) * 4ul;
    ulong sb_bytes_per_row = ulong(groups_per_row) * 2ul;
    ulong row_idx = ulong(eid) * ulong(p.hidden_size) + ulong(d_col);

    device const uchar* w_ptr = packed + row_idx * bytes_per_row;
    device const uchar* s_ptr = scales + row_idx * sb_bytes_per_row;
    device const uchar* b_ptr = biases + row_idx * sb_bytes_per_row;

    if (tok_cnt == 1u) {
        device const float* x0_row = inter_in + ulong(tok_start) * ulong(in_f);
        float a0 = 0.0f;
        if constexpr (FMT == MOE_FMT_Q5) {
            uint num_halves = groups_per_row * 2u;
            for (uint h = lane; h < num_halves; h += 32u) {
                uint g = h >> 1u;
                ulong gb = ulong(g) * 2ul;
                ulong wb = ulong(h) * 20ul;
                float sc = moeg_bf16_to_f32(moeg_u8_u16(s_ptr + gb));
                float bi = moeg_bf16_to_f32(moeg_u8_u16(b_ptr + gb));
                uint u0 = moeg_u8_u32(w_ptr + wb + 0ul), u1 = moeg_u8_u32(w_ptr + wb + 4ul),
                     u2 = moeg_u8_u32(w_ptr + wb + 8ul), u3 = moeg_u8_u32(w_ptr + wb + 12ul),
                     u4 = moeg_u8_u32(w_ptr + wb + 16ul);
                MoeChunk16 q_lo, q_hi;
                moeg_q5_unpack8(u0, (u0 >> 30u) | (u1 << 2u), q_lo.w0, q_lo.w1);
                moeg_q5_unpack8((u1 >> 8u) | (u2 << 24u), u2 >> 6u, q_lo.w2, q_lo.w3);
                moeg_q5_unpack8((u2 >> 16u) | (u3 << 16u), u3 >> 14u, q_hi.w0, q_hi.w1);
                moeg_q5_unpack8((u3 >> 24u) | (u4 << 8u), u4 >> 22u, q_hi.w2, q_hi.w3);
                device const float4* xv = reinterpret_cast<device const float4*>(x0_row + ulong(h * 32u));
                a0 = moeg_fold16_factored(xv[0], xv[1], xv[2], xv[3], q_lo, sc, bi, a0);
                a0 = moeg_fold16_factored(xv[4], xv[5], xv[6], xv[7], q_hi, sc, bi, a0);
            }
        } else {
            uint chunks16 = in_f / 16u;
            for (uint c16 = lane; c16 < chunks16; c16 += 32u) {
                uint g = c16 >> 2u;
                ulong gb = ulong(g) * 2ul;
                float sc = moeg_bf16_to_f32(moeg_u8_u16(s_ptr + gb));
                float bi = moeg_bf16_to_f32(moeg_u8_u16(b_ptr + gb));
                MoeChunk16 q = moeg_load_chunk16_u8<FMT>(w_ptr, c16);
                device const float4* xv = reinterpret_cast<device const float4*>(x0_row + ulong(c16 * 16u));
                a0 = moeg_fold16_factored(xv[0], xv[1], xv[2], xv[3], q, sc, bi, a0);
            }
        }
        float sum = simd_sum(a0);
        if (lane == 0u) {
            expert_y[ulong(tok_start) * ulong(p.hidden_size) + ulong(d_col)] =
                sum * grouped_weights[tok_start];
        }
        return;
    }

    float acc[MAX_T];
    #pragma unroll
    for (uint t = 0u; t < MAX_T; ++t) {
        acc[t] = 0.0f;
    }

    if constexpr (FMT == MOE_FMT_Q5) {
        uint num_halves = groups_per_row * 2u;
        for (uint h = lane; h < num_halves; h += 32u) {
            uint g = h >> 1u;
            ulong gb = ulong(g) * 2ul;
            ulong wb = ulong(h) * 20ul;
            float sc = moeg_bf16_to_f32(moeg_u8_u16(s_ptr + gb));
            float bi = moeg_bf16_to_f32(moeg_u8_u16(b_ptr + gb));
            uint u0 = moeg_u8_u32(w_ptr + wb + 0ul), u1 = moeg_u8_u32(w_ptr + wb + 4ul),
                 u2 = moeg_u8_u32(w_ptr + wb + 8ul), u3 = moeg_u8_u32(w_ptr + wb + 12ul),
                 u4 = moeg_u8_u32(w_ptr + wb + 16ul);
            MoeChunk16 q_lo, q_hi;
            moeg_q5_unpack8(u0, (u0 >> 30u) | (u1 << 2u), q_lo.w0, q_lo.w1);
            moeg_q5_unpack8((u1 >> 8u) | (u2 << 24u), u2 >> 6u, q_lo.w2, q_lo.w3);
            moeg_q5_unpack8((u2 >> 16u) | (u3 << 16u), u3 >> 14u, q_hi.w0, q_hi.w1);
            moeg_q5_unpack8((u3 >> 24u) | (u4 << 8u), u4 >> 22u, q_hi.w2, q_hi.w3);
            uint k_off = h * 32u;
            #pragma unroll
            for (uint t = 0u; t < MAX_T; ++t) {
                if (t < tok_cnt) {
                    device const float4* xv = reinterpret_cast<device const float4*>(
                        inter_in + ulong(tok_start + t) * ulong(in_f) + ulong(k_off)
                    );
                    acc[t] = moeg_fold16_factored(xv[0], xv[1], xv[2], xv[3], q_lo, sc, bi, acc[t]);
                    acc[t] = moeg_fold16_factored(xv[4], xv[5], xv[6], xv[7], q_hi, sc, bi, acc[t]);
                }
            }
        }
    } else {
        uint chunks16 = in_f / 16u;
        for (uint c16 = lane; c16 < chunks16; c16 += 32u) {
            uint g = c16 >> 2u;
            ulong gb = ulong(g) * 2ul;
            float sc = moeg_bf16_to_f32(moeg_u8_u16(s_ptr + gb));
            float bi = moeg_bf16_to_f32(moeg_u8_u16(b_ptr + gb));
            MoeChunk16 q = moeg_load_chunk16_u8<FMT>(w_ptr, c16);
            uint k_off = c16 * 16u;
            #pragma unroll
            for (uint t = 0u; t < MAX_T; ++t) {
                if (t < tok_cnt) {
                    device const float4* xv = reinterpret_cast<device const float4*>(
                        inter_in + ulong(tok_start + t) * ulong(in_f) + ulong(k_off)
                    );
                    acc[t] = moeg_fold16_factored(xv[0], xv[1], xv[2], xv[3], q, sc, bi, acc[t]);
                }
            }
        }
    }

    #pragma unroll
    for (uint t = 0u; t < MAX_T; ++t) {
        if (t < tok_cnt) {
            float sum = simd_sum(acc[t]);
            if (lane == 0u) {
                uint gp = tok_start + t;
                expert_y[ulong(gp) * ulong(p.hidden_size) + ulong(d_col)] =
                    sum * grouped_weights[gp];
            }
        }
    }
}

template <uint MAX_T>
MOEG_INLINE void moeg_gemv_w2_u8_q4_hw2_bf16_impl(device const float* inter_in,
                                                  device const uchar* packed,
                                                  device const uchar* scales,
                                                  device const uchar* biases,
                                                  device const uint* active_experts,
                                                  device const uint* expert_offsets,
                                                  device const float* grouped_weights,
                                                  device ushort* expert_y_bf16,
                                                  constant MoeExecParams& p,
                                                  uint2 group,
                                                  uint tid) {
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint hw = lane >> 4u;
    uint sub = lane & 15u;
    uint col0 = group.x * 16u + sg * 4u + hw * 2u;
    if (col0 >= p.hidden_size) {
        return;
    }
    bool has_col1 = (col0 + 1u) < p.hidden_size;
    uint col1 = has_col1 ? (col0 + 1u) : col0;

    uint active_idx = group.y;
    uint eid = active_experts[active_idx];
    uint tok_start = expert_offsets[active_idx];
    uint tok_end = expert_offsets[active_idx + 1u];
    uint tok_cnt = min(tok_end - tok_start, MAX_T);
    if (tok_cnt == 0u) {
        return;
    }

    uint in_f = p.intermediate_size;
    uint groups_per_row = in_f >> 6u;
    ulong bytes_per_row = ulong(groups_per_row) * 32ul;
    ulong sb_bytes_per_row = ulong(groups_per_row) * 2ul;
    ulong exp_base = ulong(eid) * ulong(p.hidden_size);
    ulong row0 = exp_base + ulong(col0);
    ulong row1 = exp_base + ulong(col1);

    device const uchar* w0_ptr = packed + row0 * bytes_per_row;
    device const uchar* s0_ptr = scales + row0 * sb_bytes_per_row;
    device const uchar* b0_ptr = biases + row0 * sb_bytes_per_row;
    device const uchar* w1_ptr = packed + row1 * bytes_per_row;
    device const uchar* s1_ptr = scales + row1 * sb_bytes_per_row;
    device const uchar* b1_ptr = biases + row1 * sb_bytes_per_row;

    uint chunks8 = in_f >> 3u;

    if (tok_cnt == 1u) {
        device const float* x0_row = inter_in + ulong(tok_start) * ulong(in_f);
        float a0 = 0.0f, a1 = 0.0f;
        for (uint c8 = sub; c8 < chunks8; c8 += 16u) {
            uint g = c8 >> 3u;
            ulong co = ulong(c8) * 4ul;
            ulong gb = ulong(g) * 2ul;
            device const float4* xv = reinterpret_cast<device const float4*>(x0_row + ulong(c8 * 8u));
            float4 x0 = xv[0], x1 = xv[1];

            float4 q0_0, q0_1;
            moeg_q4_unpack8_u1(moeg_u8_u32(w0_ptr + co), q0_0, q0_1);
            a0 = moeg_fold8_factored(x0, x1, q0_0, q0_1, moeg_bf16_to_f32(moeg_u8_u16(s0_ptr + gb)), moeg_bf16_to_f32(moeg_u8_u16(b0_ptr + gb)), a0);
            if (has_col1) {
                float4 q1_0, q1_1;
                moeg_q4_unpack8_u1(moeg_u8_u32(w1_ptr + co), q1_0, q1_1);
                a1 = moeg_fold8_factored(x0, x1, q1_0, q1_1, moeg_bf16_to_f32(moeg_u8_u16(s1_ptr + gb)), moeg_bf16_to_f32(moeg_u8_u16(b1_ptr + gb)), a1);
            }
        }
        #pragma unroll
        for (ushort mask = 8u; mask >= 1u; mask >>= 1u) {
            a0 += simd_shuffle_xor(a0, mask);
            a1 += simd_shuffle_xor(a1, mask);
        }
        if (sub == 0u) {
            float rw = grouped_weights[tok_start];
            ulong dst = ulong(tok_start) * ulong(p.hidden_size) + ulong(col0);
            if (has_col1) {
                *reinterpret_cast<device ushort2*>(expert_y_bf16 + dst) =
                    ushort2(moeg_f32_to_bf16(a0 * rw), moeg_f32_to_bf16(a1 * rw));
            } else {
                expert_y_bf16[dst] = moeg_f32_to_bf16(a0 * rw);
            }
        }
        return;
    }

    if constexpr (MAX_T > 1u) {
        if (tok_cnt == 2u) {
            device const float* x0_row = inter_in + ulong(tok_start) * ulong(in_f);
            device const float* x1_row = inter_in + ulong(tok_start + 1u) * ulong(in_f);
            float a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f;
            for (uint c8 = sub; c8 < chunks8; c8 += 16u) {
                uint g = c8 >> 3u;
                ulong co = ulong(c8) * 4ul;
                ulong gb = ulong(g) * 2ul;
                ulong koff = ulong(c8 * 8u);
                device const float4* xv0 = reinterpret_cast<device const float4*>(x0_row + koff);
                device const float4* xv1 = reinterpret_cast<device const float4*>(x1_row + koff);
                float4 u0 = xv0[0], u1 = xv0[1];
                float4 v0 = xv1[0], v1 = xv1[1];

                float sc0 = moeg_bf16_to_f32(moeg_u8_u16(s0_ptr + gb));
                float bi0 = moeg_bf16_to_f32(moeg_u8_u16(b0_ptr + gb));
                float4 q0_0, q0_1;
                moeg_q4_unpack8_u1(moeg_u8_u32(w0_ptr + co), q0_0, q0_1);
                a00 = moeg_fold8_factored(u0, u1, q0_0, q0_1, sc0, bi0, a00);
                a10 = moeg_fold8_factored(v0, v1, q0_0, q0_1, sc0, bi0, a10);

                if (has_col1) {
                    float sc1 = moeg_bf16_to_f32(moeg_u8_u16(s1_ptr + gb));
                    float bi1 = moeg_bf16_to_f32(moeg_u8_u16(b1_ptr + gb));
                    float4 q1_0, q1_1;
                    moeg_q4_unpack8_u1(moeg_u8_u32(w1_ptr + co), q1_0, q1_1);
                    a01 = moeg_fold8_factored(u0, u1, q1_0, q1_1, sc1, bi1, a01);
                    a11 = moeg_fold8_factored(v0, v1, q1_0, q1_1, sc1, bi1, a11);
                }
            }
            #pragma unroll
            for (ushort mask = 8u; mask >= 1u; mask >>= 1u) {
                a00 += simd_shuffle_xor(a00, mask);
                a01 += simd_shuffle_xor(a01, mask);
                a10 += simd_shuffle_xor(a10, mask);
                a11 += simd_shuffle_xor(a11, mask);
            }
            if (sub == 0u) {
                float rw0 = grouped_weights[tok_start];
                float rw1 = grouped_weights[tok_start + 1u];
                ulong dst0 = ulong(tok_start) * ulong(p.hidden_size) + ulong(col0);
                ulong dst1 = ulong(tok_start + 1u) * ulong(p.hidden_size) + ulong(col0);
                if (has_col1) {
                    *reinterpret_cast<device ushort2*>(expert_y_bf16 + dst0) =
                        ushort2(moeg_f32_to_bf16(a00 * rw0), moeg_f32_to_bf16(a01 * rw0));
                    *reinterpret_cast<device ushort2*>(expert_y_bf16 + dst1) =
                        ushort2(moeg_f32_to_bf16(a10 * rw1), moeg_f32_to_bf16(a11 * rw1));
                } else {
                    expert_y_bf16[dst0] = moeg_f32_to_bf16(a00 * rw0);
                    expert_y_bf16[dst1] = moeg_f32_to_bf16(a10 * rw1);
                }
            }
            return;
        }

        float acc0[MAX_T], acc1[MAX_T];
        #pragma unroll
        for (uint t = 0u; t < MAX_T; ++t) {
            acc0[t] = 0.0f;
            acc1[t] = 0.0f;
        }
        for (uint c8 = sub; c8 < chunks8; c8 += 16u) {
            uint g = c8 >> 3u;
            ulong co = ulong(c8) * 4ul;
            ulong gb = ulong(g) * 2ul;
            float sc0 = moeg_bf16_to_f32(moeg_u8_u16(s0_ptr + gb));
            float bi0 = moeg_bf16_to_f32(moeg_u8_u16(b0_ptr + gb));
            float4 q0_0, q0_1;
            moeg_q4_unpack8_u1(moeg_u8_u32(w0_ptr + co), q0_0, q0_1);

            float sc1 = 0.0f, bi1 = 0.0f;
            float4 q1_0 = float4(0.0f), q1_1 = float4(0.0f);
            if (has_col1) {
                sc1 = moeg_bf16_to_f32(moeg_u8_u16(s1_ptr + gb));
                bi1 = moeg_bf16_to_f32(moeg_u8_u16(b1_ptr + gb));
                moeg_q4_unpack8_u1(moeg_u8_u32(w1_ptr + co), q1_0, q1_1);
            }

            uint k_off = c8 * 8u;
            #pragma unroll
            for (uint t = 0u; t < MAX_T; ++t) {
                if (t < tok_cnt) {
                    device const float4* xv = reinterpret_cast<device const float4*>(
                        inter_in + ulong(tok_start + t) * ulong(in_f) + ulong(k_off)
                    );
                    float4 x0 = xv[0], x1 = xv[1];
                    acc0[t] = moeg_fold8_factored(x0, x1, q0_0, q0_1, sc0, bi0, acc0[t]);
                    if (has_col1) {
                        acc1[t] = moeg_fold8_factored(x0, x1, q1_0, q1_1, sc1, bi1, acc1[t]);
                    }
                }
            }
        }

        #pragma unroll
        for (uint t = 0u; t < MAX_T; ++t) {
            if (t < tok_cnt) {
                float s0 = acc0[t];
                float s1 = acc1[t];
                #pragma unroll
                for (ushort mask = 8u; mask >= 1u; mask >>= 1u) {
                    s0 += simd_shuffle_xor(s0, mask);
                    s1 += simd_shuffle_xor(s1, mask);
                }
                if (sub == 0u) {
                    uint gp = tok_start + t;
                    float rw = grouped_weights[gp];
                    ulong dst = ulong(gp) * ulong(p.hidden_size) + ulong(col0);
                    if (has_col1) {
                        *reinterpret_cast<device ushort2*>(expert_y_bf16 + dst) =
                            ushort2(moeg_f32_to_bf16(s0 * rw), moeg_f32_to_bf16(s1 * rw));
                    } else {
                        expert_y_bf16[dst] = moeg_f32_to_bf16(s0 * rw);
                    }
                }
            }
        }
    }
}

template <bool W_BF16>
MOEG_INLINE void moeg_gemv_w2_u8_dense(device const float* inter_in,
                                       device const uchar* weight,
                                       device const uint* active_experts,
                                       device const uint* expert_offsets,
                                       device const float* grouped_weights,
                                       device float* expert_y,
                                       constant MoeExecParams& p,
                                       uint2 group,
                                       uint tid) {
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint d_col = group.x * 4u + sg;
    if (d_col >= p.hidden_size) {
        return;
    }

    uint active_idx = group.y;
    uint eid = active_experts[active_idx];
    uint tok_start = expert_offsets[active_idx];
    uint tok_end = expert_offsets[active_idx + 1u];
    uint tok_cnt = tok_end - tok_start;
    if (tok_cnt == 0u) {
        return;
    }

    uint in_f = p.intermediate_size;
    ulong elem_bytes = W_BF16 ? 2ul : 4ul;
    ulong row_idx = ulong(eid) * ulong(p.hidden_size) + ulong(d_col);
    device const uchar* w_ptr = weight + row_idx * ulong(in_f) * elem_bytes;

    for (uint base_t = 0u; base_t < tok_cnt; base_t += MOEG_MAX_GEMV_TOKENS) {
        uint chunk_t = min(tok_cnt - base_t, MOEG_MAX_GEMV_TOKENS);
        float acc[MOEG_MAX_GEMV_TOKENS];
        for (uint t = 0u; t < chunk_t; ++t) {
            acc[t] = 0.0f;
        }

        uint vec_end = in_f & ~3u;
        for (uint k = lane * 4u; k < vec_end; k += 128u) {
            float4 w4;
            if constexpr (W_BF16) {
                ushort4 wb = moeg_u8_u16x4(w_ptr + ulong(k) * 2ul);
                w4 = as_type<float4>(uint4(wb) << 16u);
            } else {
                w4 = moeg_u8_f32x4(w_ptr + ulong(k) * 4ul);
            }
            for (uint t = 0u; t < chunk_t; ++t) {
                float4 xv = *reinterpret_cast<device const packed_float4*>(
                    inter_in + ulong(tok_start + base_t + t) * ulong(in_f) + ulong(k)
                );
                float4 pr = xv * w4;
                acc[t] += (pr.x + pr.y) + (pr.z + pr.w);
            }
        }
        for (uint k = vec_end + lane; k < in_f; k += 32u) {
            float ws = W_BF16
                ? moeg_bf16_to_f32(moeg_u8_u16(w_ptr + ulong(k) * 2ul))
                : moeg_u8_f32(w_ptr + ulong(k) * 4ul);
            for (uint t = 0u; t < chunk_t; ++t) {
                float xv = inter_in[ulong(tok_start + base_t + t) * ulong(in_f) + ulong(k)];
                acc[t] = fma(xv, ws, acc[t]);
            }
        }

        for (uint t = 0u; t < chunk_t; ++t) {
            float sum = simd_sum(acc[t]);
            if (lane == 0u) {
                uint gp = tok_start + base_t + t;
                expert_y[ulong(gp) * ulong(p.hidden_size) + ulong(d_col)] =
                    sum * grouped_weights[gp];
            }
        }
    }
}

#define DEFINE_MOE_GEMV_SPLIT_AFFINE(SUFFIX, FMT_ENUM)                                          \
    kernel void moe_gemv_split_gate_up_situ_##SUFFIX(                                           \
        device const float* x [[buffer(0)]],                                                    \
        device const uchar* gate_packed [[buffer(1)]],                                          \
        device const uchar* gate_scales [[buffer(2)]],                                          \
        device const uchar* gate_biases [[buffer(3)]],                                          \
        device const uchar* up_packed [[buffer(4)]],                                            \
        device const uchar* up_scales [[buffer(5)]],                                            \
        device const uchar* up_biases [[buffer(6)]],                                            \
        device const uint* active_experts [[buffer(7)]],                                        \
        device const uint* expert_offsets [[buffer(8)]],                                        \
        device const uint* grouped_tokens [[buffer(9)]],                                        \
        device float* inter_out [[buffer(10)]],                                                 \
        constant MoeExecParams& p [[buffer(11)]],                                               \
        uint2 group [[threadgroup_position_in_grid]],                                           \
        uint tid [[thread_index_in_threadgroup]]                                                \
    ) {                                                                                         \
        moeg_gemv_split_gate_up_situ_affine<FMT_ENUM, MOEG_MAX_GEMV_TOKENS>(                    \
            x, gate_packed, gate_scales, gate_biases, up_packed, up_scales, up_biases,          \
            active_experts, expert_offsets, grouped_tokens, inter_out, p, group, tid            \
        );                                                                                      \
    }                                                                                           \
    kernel void moe_gemv_split_gate_up_situ_##SUFFIX##_r1(                                      \
        device const float* x [[buffer(0)]],                                                    \
        device const uchar* gate_packed [[buffer(1)]],                                          \
        device const uchar* gate_scales [[buffer(2)]],                                          \
        device const uchar* gate_biases [[buffer(3)]],                                          \
        device const uchar* up_packed [[buffer(4)]],                                            \
        device const uchar* up_scales [[buffer(5)]],                                            \
        device const uchar* up_biases [[buffer(6)]],                                            \
        device const uint* active_experts [[buffer(7)]],                                        \
        device const uint* expert_offsets [[buffer(8)]],                                        \
        device const uint* grouped_tokens [[buffer(9)]],                                        \
        device float* inter_out [[buffer(10)]],                                                 \
        constant MoeExecParams& p [[buffer(11)]],                                               \
        uint2 group [[threadgroup_position_in_grid]],                                           \
        uint tid [[thread_index_in_threadgroup]]                                                \
    ) {                                                                                         \
        moeg_gemv_split_gate_up_situ_affine_r1<FMT_ENUM>(                                       \
            x, gate_packed, gate_scales, gate_biases, up_packed, up_scales, up_biases,          \
            active_experts, expert_offsets, grouped_tokens, inter_out, p, group, tid            \
        );                                                                                      \
    }                                                                                           \
    kernel void moe_gemv_split_gate_up_situ_##SUFFIX##_r8(                                      \
        device const float* x [[buffer(0)]],                                                    \
        device const uchar* gate_packed [[buffer(1)]],                                          \
        device const uchar* gate_scales [[buffer(2)]],                                          \
        device const uchar* gate_biases [[buffer(3)]],                                          \
        device const uchar* up_packed [[buffer(4)]],                                            \
        device const uchar* up_scales [[buffer(5)]],                                            \
        device const uchar* up_biases [[buffer(6)]],                                            \
        device const uint* active_experts [[buffer(7)]],                                        \
        device const uint* expert_offsets [[buffer(8)]],                                        \
        device const uint* grouped_tokens [[buffer(9)]],                                        \
        device float* inter_out [[buffer(10)]],                                                 \
        constant MoeExecParams& p [[buffer(11)]],                                               \
        uint2 group [[threadgroup_position_in_grid]],                                           \
        uint tid [[thread_index_in_threadgroup]]                                                \
    ) {                                                                                         \
        moeg_gemv_split_gate_up_situ_affine<FMT_ENUM, 8u>(                                      \
            x, gate_packed, gate_scales, gate_biases, up_packed, up_scales, up_biases,          \
            active_experts, expert_offsets, grouped_tokens, inter_out, p, group, tid            \
        );                                                                                      \
    }                                                                                           \
    kernel void moe_gemv_w2_u8_##SUFFIX(                                                        \
        device const float* inter_in [[buffer(0)]],                                             \
        device const uchar* packed [[buffer(1)]],                                               \
        device const uchar* scales [[buffer(2)]],                                               \
        device const uchar* biases [[buffer(3)]],                                               \
        device const uint* active_experts [[buffer(4)]],                                        \
        device const uint* expert_offsets [[buffer(5)]],                                        \
        device const float* grouped_weights [[buffer(6)]],                                      \
        device float* expert_y [[buffer(7)]],                                                   \
        constant MoeExecParams& p [[buffer(8)]],                                                \
        uint2 group [[threadgroup_position_in_grid]],                                           \
        uint tid [[thread_index_in_threadgroup]]                                                \
    ) {                                                                                         \
        moeg_gemv_w2_u8_affine<FMT_ENUM, MOEG_MAX_GEMV_TOKENS>(                                 \
            inter_in, packed, scales, biases, active_experts, expert_offsets, grouped_weights,  \
            expert_y, p, group, tid                                                             \
        );                                                                                      \
    }                                                                                           \
    kernel void moe_gemv_w2_u8_##SUFFIX##_r1(                                                   \
        device const float* inter_in [[buffer(0)]],                                             \
        device const uchar* packed [[buffer(1)]],                                               \
        device const uchar* scales [[buffer(2)]],                                               \
        device const uchar* biases [[buffer(3)]],                                               \
        device const uint* active_experts [[buffer(4)]],                                        \
        device const uint* expert_offsets [[buffer(5)]],                                        \
        device const float* grouped_weights [[buffer(6)]],                                      \
        device float* expert_y [[buffer(7)]],                                                   \
        constant MoeExecParams& p [[buffer(8)]],                                                \
        uint2 group [[threadgroup_position_in_grid]],                                           \
        uint tid [[thread_index_in_threadgroup]]                                                \
    ) {                                                                                         \
        moeg_gemv_w2_u8_affine_r1<FMT_ENUM>(                                                    \
            inter_in, packed, scales, biases, active_experts, expert_offsets, grouped_weights,  \
            expert_y, p, group, tid                                                             \
        );                                                                                      \
    }                                                                                           \
    kernel void moe_gemv_w2_u8_##SUFFIX##_r8(                                                   \
        device const float* inter_in [[buffer(0)]],                                             \
        device const uchar* packed [[buffer(1)]],                                               \
        device const uchar* scales [[buffer(2)]],                                               \
        device const uchar* biases [[buffer(3)]],                                               \
        device const uint* active_experts [[buffer(4)]],                                        \
        device const uint* expert_offsets [[buffer(5)]],                                        \
        device const float* grouped_weights [[buffer(6)]],                                      \
        device float* expert_y [[buffer(7)]],                                                   \
        constant MoeExecParams& p [[buffer(8)]],                                                \
        uint2 group [[threadgroup_position_in_grid]],                                           \
        uint tid [[thread_index_in_threadgroup]]                                                \
    ) {                                                                                         \
        moeg_gemv_w2_u8_affine<FMT_ENUM, 8u>(                                                   \
            inter_in, packed, scales, biases, active_experts, expert_offsets, grouped_weights,  \
            expert_y, p, group, tid                                                             \
        );                                                                                      \
    }

DEFINE_MOE_GEMV_SPLIT_AFFINE(q4, MOE_FMT_Q4)
DEFINE_MOE_GEMV_SPLIT_AFFINE(q5, MOE_FMT_Q5)
DEFINE_MOE_GEMV_SPLIT_AFFINE(q6, MOE_FMT_Q6)
DEFINE_MOE_GEMV_SPLIT_AFFINE(q8, MOE_FMT_Q8)

kernel void moe_gemv_split_gate_up_situ_q4_c2_r8(device const float* x [[buffer(0)]],
                                                 device const uchar* gate_packed [[buffer(1)]],
                                                 device const uchar* gate_scales [[buffer(2)]],
                                                 device const uchar* gate_biases [[buffer(3)]],
                                                 device const uchar* up_packed [[buffer(4)]],
                                                 device const uchar* up_scales [[buffer(5)]],
                                                 device const uchar* up_biases [[buffer(6)]],
                                                 device const uint* active_experts [[buffer(7)]],
                                                 device const uint* expert_offsets [[buffer(8)]],
                                                 device const uint* grouped_tokens [[buffer(9)]],
                                                 device float* inter_out [[buffer(10)]],
                                                 constant MoeExecParams& p [[buffer(11)]],
                                                 uint2 group [[threadgroup_position_in_grid]],
                                                 uint tid [[thread_index_in_threadgroup]]) {
    moeg_gemv_split_gate_up_situ_q4_c2_impl<8u>(
        x, gate_packed, gate_scales, gate_biases, up_packed, up_scales, up_biases,
        active_experts, expert_offsets, grouped_tokens, inter_out, p, group, tid
    );
}

kernel void moe_gemv_split_gate_up_situ_q4_c2_r16(device const float* x [[buffer(0)]],
                                                  device const uchar* gate_packed [[buffer(1)]],
                                                  device const uchar* gate_scales [[buffer(2)]],
                                                  device const uchar* gate_biases [[buffer(3)]],
                                                  device const uchar* up_packed [[buffer(4)]],
                                                  device const uchar* up_scales [[buffer(5)]],
                                                  device const uchar* up_biases [[buffer(6)]],
                                                  device const uint* active_experts [[buffer(7)]],
                                                  device const uint* expert_offsets [[buffer(8)]],
                                                  device const uint* grouped_tokens [[buffer(9)]],
                                                  device float* inter_out [[buffer(10)]],
                                                  constant MoeExecParams& p [[buffer(11)]],
                                                  uint2 group [[threadgroup_position_in_grid]],
                                                  uint tid [[thread_index_in_threadgroup]]) {
    moeg_gemv_split_gate_up_situ_q4_c2_impl<16u>(
        x, gate_packed, gate_scales, gate_biases, up_packed, up_scales, up_biases,
        active_experts, expert_offsets, grouped_tokens, inter_out, p, group, tid
    );
}

kernel void moe_gemv_w2_u8_q4_hw2_bf16_r1(device const float* inter_in [[buffer(0)]],
                                          device const uchar* packed [[buffer(1)]],
                                          device const uchar* scales [[buffer(2)]],
                                          device const uchar* biases [[buffer(3)]],
                                          device const uint* active_experts [[buffer(4)]],
                                          device const uint* expert_offsets [[buffer(5)]],
                                          device const float* grouped_weights [[buffer(6)]],
                                          device ushort* expert_y_bf16 [[buffer(7)]],
                                          constant MoeExecParams& p [[buffer(8)]],
                                          uint2 group [[threadgroup_position_in_grid]],
                                          uint tid [[thread_index_in_threadgroup]]) {
    moeg_gemv_w2_u8_q4_hw2_bf16_impl<1u>(
        inter_in, packed, scales, biases, active_experts, expert_offsets, grouped_weights,
        expert_y_bf16, p, group, tid
    );
}

kernel void moe_gemv_w2_u8_q4_hw2_bf16_r8(device const float* inter_in [[buffer(0)]],
                                          device const uchar* packed [[buffer(1)]],
                                          device const uchar* scales [[buffer(2)]],
                                          device const uchar* biases [[buffer(3)]],
                                          device const uint* active_experts [[buffer(4)]],
                                          device const uint* expert_offsets [[buffer(5)]],
                                          device const float* grouped_weights [[buffer(6)]],
                                          device ushort* expert_y_bf16 [[buffer(7)]],
                                          constant MoeExecParams& p [[buffer(8)]],
                                          uint2 group [[threadgroup_position_in_grid]],
                                          uint tid [[thread_index_in_threadgroup]]) {
    moeg_gemv_w2_u8_q4_hw2_bf16_impl<8u>(
        inter_in, packed, scales, biases, active_experts, expert_offsets, grouped_weights,
        expert_y_bf16, p, group, tid
    );
}

kernel void moe_gemv_w2_u8_q4_hw2_bf16_r16(device const float* inter_in [[buffer(0)]],
                                           device const uchar* packed [[buffer(1)]],
                                           device const uchar* scales [[buffer(2)]],
                                           device const uchar* biases [[buffer(3)]],
                                           device const uint* active_experts [[buffer(4)]],
                                           device const uint* expert_offsets [[buffer(5)]],
                                           device const float* grouped_weights [[buffer(6)]],
                                           device ushort* expert_y_bf16 [[buffer(7)]],
                                           constant MoeExecParams& p [[buffer(8)]],
                                           uint2 group [[threadgroup_position_in_grid]],
                                           uint tid [[thread_index_in_threadgroup]]) {
    moeg_gemv_w2_u8_q4_hw2_bf16_impl<16u>(
        inter_in, packed, scales, biases, active_experts, expert_offsets, grouped_weights,
        expert_y_bf16, p, group, tid
    );
}

kernel void moe_gemv_split_gate_up_situ_bf16(device const float* x [[buffer(0)]],
                                             device const uchar* gate_weight [[buffer(1)]],
                                             device const uchar* up_weight [[buffer(2)]],
                                             device const uint* active_experts [[buffer(3)]],
                                             device const uint* expert_offsets [[buffer(4)]],
                                             device const uint* grouped_tokens [[buffer(5)]],
                                             device float* inter_out [[buffer(6)]],
                                             constant MoeExecParams& p [[buffer(7)]],
                                             uint2 group [[threadgroup_position_in_grid]],
                                             uint tid [[thread_index_in_threadgroup]]) {
    moeg_gemv_split_gate_up_situ_dense<true>(
        x, gate_weight, up_weight, active_experts, expert_offsets, grouped_tokens,
        inter_out, p, group, tid
    );
}

kernel void moe_gemv_split_gate_up_situ_f32(device const float* x [[buffer(0)]],
                                            device const uchar* gate_weight [[buffer(1)]],
                                            device const uchar* up_weight [[buffer(2)]],
                                            device const uint* active_experts [[buffer(3)]],
                                            device const uint* expert_offsets [[buffer(4)]],
                                            device const uint* grouped_tokens [[buffer(5)]],
                                            device float* inter_out [[buffer(6)]],
                                            constant MoeExecParams& p [[buffer(7)]],
                                            uint2 group [[threadgroup_position_in_grid]],
                                            uint tid [[thread_index_in_threadgroup]]) {
    moeg_gemv_split_gate_up_situ_dense<false>(
        x, gate_weight, up_weight, active_experts, expert_offsets, grouped_tokens,
        inter_out, p, group, tid
    );
}

kernel void moe_gemv_w2_u8_bf16(device const float* inter_in [[buffer(0)]],
                                device const uchar* weight [[buffer(1)]],
                                device const uint* active_experts [[buffer(2)]],
                                device const uint* expert_offsets [[buffer(3)]],
                                device const float* grouped_weights [[buffer(4)]],
                                device float* expert_y [[buffer(5)]],
                                constant MoeExecParams& p [[buffer(6)]],
                                uint2 group [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
    moeg_gemv_w2_u8_dense<true>(
        inter_in, weight, active_experts, expert_offsets, grouped_weights,
        expert_y, p, group, tid
    );
}

kernel void moe_gemv_w2_u8_f32(device const float* inter_in [[buffer(0)]],
                               device const uchar* weight [[buffer(1)]],
                               device const uint* active_experts [[buffer(2)]],
                               device const uint* expert_offsets [[buffer(3)]],
                               device const float* grouped_weights [[buffer(4)]],
                               device float* expert_y [[buffer(5)]],
                               constant MoeExecParams& p [[buffer(6)]],
                               uint2 group [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
    moeg_gemv_w2_u8_dense<false>(
        inter_in, weight, active_experts, expert_offsets, grouped_weights,
        expert_y, p, group, tid
    );
}

// Byte-addressed stage helper for 3-bucket Metal 3.1 HMMA GEMM.
template <uint FMT>
MOEG_INLINE void moeg_stage_affine_halfgroup_u8(device const uchar* w_ptr,
                                                uint sub32,
                                                uint w_sub,
                                                bool valid_col,
                                                float sc,
                                                float bi,
                                                threadgroup half* wdst) {
    if (!valid_col) {
        #pragma unroll
        for (uint e = 0u; e < 16u; ++e) {
            wdst[e * MOEG_MMA_BNP] = half(0.0h);
        }
        return;
    }
    MoeChunk16 q;
    if constexpr (FMT == MOE_FMT_Q4) {
        ulong off = ulong(sub32 * 4u + w_sub * 2u) * 4ul;
        q = moeg_q4_unpack16(moeg_u8_u32(w_ptr + off), moeg_u8_u32(w_ptr + off + 4ul));
    } else if constexpr (FMT == MOE_FMT_Q5) {
        ulong off = ulong(sub32 * 5u + w_sub * 2u) * 4ul;
        uint w0 = moeg_u8_u32(w_ptr + off + 0ul);
        uint w1 = moeg_u8_u32(w_ptr + off + 4ul);
        uint w2 = moeg_u8_u32(w_ptr + off + 8ul);
        if (w_sub == 0u) {
            moeg_q5_unpack8(w0, (w0 >> 30u) | (w1 << 2u), q.w0, q.w1);
            moeg_q5_unpack8((w1 >> 8u) | (w2 << 24u), w2 >> 6u, q.w2, q.w3);
        } else {
            moeg_q5_unpack8((w0 >> 16u) | (w1 << 16u), w1 >> 14u, q.w0, q.w1);
            moeg_q5_unpack8((w1 >> 24u) | (w2 << 8u), w2 >> 22u, q.w2, q.w3);
        }
    } else if constexpr (FMT == MOE_FMT_Q6) {
        ulong off = ulong(sub32 * 6u + w_sub * 3u) * 4ul;
        q = moeg_q6_unpack16(
            moeg_u8_u32(w_ptr + off + 0ul),
            moeg_u8_u32(w_ptr + off + 4ul),
            moeg_u8_u32(w_ptr + off + 8ul)
        );
    } else {
        ulong off = ulong(sub32 * 8u + w_sub * 4u) * 4ul;
        q = moeg_q8_unpack16(moeg_u8_u32x4(w_ptr + off));
    }
    moeg_store16_transposed(q, sc, bi, wdst);
}

// Unified byte-addressed 3-bucket Metal 3.1 `simdgroup_half8x8` Grouped MoE GEMM:
// - `IS_W13 == true`: even column `2*j` reads `gate[eid, j]`, odd column `2*j+1` reads `up[eid, j]`.
// - `IS_W13 == false`: column `c` reads `w2[eid, c]` from the primary (`gate_*`) buffers.
template <uint FMT, uint BM, bool IS_W13, typename OutT>
MOEG_INLINE void moeg_gemm_u8_impl(device const half* act_in,
                                   device const uchar* gate_packed,
                                   device const uchar* gate_scales,
                                   device const uchar* gate_biases,
                                   device const uchar* up_packed,
                                   device const uchar* up_scales,
                                   device const uchar* up_biases,
                                   device const uchar* gate_bf16,
                                   device const uchar* up_bf16,
                                   device const uint4* tile_descs,
                                   device const uint* grouped_tokens,
                                   device const float* grouped_weights,
                                   device OutT* out,
                                   constant MoeExecParams& p,
                                   uint3 grid,
                                   uint3 tid,
                                   uint sgi,
                                   threadgroup half* act_tile,
                                   threadgroup half* w_tile) {
    uint4 desc = tile_descs[grid.y];
    uint eid = desc.x;
    uint row_start = desc.y;
    uint row_count = desc.z;

    uint out_features = IS_W13 ? (2u * p.intermediate_size) : p.hidden_size;
    uint in_features = IS_W13 ? p.hidden_size : p.intermediate_size;
    uint col_base = grid.x * MOEG_MMA_BN;
    if (col_base >= out_features || row_count == 0u) {
        return;
    }

    uint lane = tid.x;
    uint slid = lane & 31u;
    short qid = short(slid) / 4;
    short fm = (qid & 4) + ((short(slid) / 2) % 4);
    short fn = (qid & 2) * 2 + (short(slid) % 2) * 2;

    short tm = (BM == 16u) ? 0 : (8 * short(sgi >> 1u));
    short tn = (BM == 16u) ? (16 * short(sgi)) : (8 * short(sgi & 1u));

    uint as_base = uint(tm + fm) * MOEG_MMA_BKP + uint(fn);
    uint bs_base = uint(fm) * MOEG_MMA_BNP + uint(tn + fn);

    constexpr uint MTILES = (BM == 64u) ? 4u : 2u;
    constexpr uint NTILES = (BM == 16u) ? 2u : 4u;
    constexpr uint MSTRIDE = (BM == 16u) ? 8u : 16u;
    constexpr uint NSTRIDE = (BM == 16u) ? 8u : 16u;
    constexpr uint ACC_COUNT = MTILES * NTILES;
    constexpr uint M_SWEEPS = BM / 16u;

    simdgroup_matrix<float, 8, 8> acc[ACC_COUNT];
    #pragma unroll
    for (uint i = 0u; i < ACC_COUNT; ++i) {
        acc[i] = simdgroup_matrix<float, 8, 8>(0.0f);
    }

    uint ar0 = lane >> 3u;
    uint ak = (lane & 7u) * 4u;
    uint src_rows[M_SWEEPS];
    bool row_valid[M_SWEEPS];
    #pragma unroll
    for (uint mr = 0u; mr < M_SWEEPS; ++mr) {
        uint r_local = ar0 + mr * 16u;
        bool ok = r_local < row_count;
        row_valid[mr] = ok;
        if constexpr (IS_W13) {
            src_rows[mr] = ok ? grouped_tokens[row_start + r_local] : 0u;
        } else {
            src_rows[mr] = row_start + r_local;
        }
    }

    uint c = lane & 63u;
    uint w_sub = lane >> 6u;
    uint wcol = col_base + c;
    bool valid_col = wcol < out_features;
    bool is_up = IS_W13 && ((wcol & 1u) != 0u);
    ulong logical_rows = IS_W13 ? ulong(p.intermediate_size) : ulong(p.hidden_size);
    ulong logical_col = IS_W13 ? ulong(wcol >> 1u) : ulong(wcol);
    ulong full_row_idx = ulong(eid) * logical_rows + logical_col;
    threadgroup half* wdst = w_tile + (w_sub * 16u) * MOEG_MMA_BNP + c;

    if constexpr (FMT == MOE_FMT_BF16) {
        device const uchar* bf16_src = is_up ? up_bf16 : gate_bf16;
        bool aligned_k = (in_features & 3u) == 0u;
        for (uint k0 = 0u; k0 < in_features; k0 += MOEG_MMA_NK) {
            #pragma unroll
            for (uint mr = 0u; mr < M_SWEEPS; ++mr) {
                threadgroup half* adst = &act_tile[(ar0 + mr * 16u) * MOEG_MMA_BKP + ak];
                if (row_valid[mr] && aligned_k && (k0 + ak + 3u) < in_features) {
                    *reinterpret_cast<threadgroup half4*>(adst) =
                        *reinterpret_cast<device const packed_half4*>(
                            act_in + ulong(src_rows[mr]) * ulong(in_features) + ulong(k0 + ak)
                        );
                } else {
                    for (uint i = 0u; i < 4u; ++i) {
                        uint ki = k0 + ak + i;
                        adst[i] = (row_valid[mr] && ki < in_features)
                            ? act_in[ulong(src_rows[mr]) * ulong(in_features) + ulong(ki)]
                            : half(0.0h);
                    }
                }
            }

            uint wk_base = k0 + w_sub * 16u;
            if (valid_col && (wk_base + 15u) < in_features) {
                device const uchar* wp = bf16_src + (full_row_idx * ulong(in_features) + ulong(wk_base)) * 2ul;
                #pragma unroll
                for (uint e = 0u; e < 16u; ++e) {
                    wdst[e * MOEG_MMA_BNP] =
                        half(clamp(moeg_bf16_to_f32(moeg_u8_u16(wp + ulong(e) * 2ul)), -65504.0f, 65504.0f));
                }
            } else {
                for (uint e = 0u; e < 16u; ++e) {
                    uint ki = wk_base + e;
                    float v = (valid_col && ki < in_features)
                        ? clamp(moeg_bf16_to_f32(moeg_u8_u16(bf16_src + (full_row_idx * ulong(in_features) + ulong(ki)) * 2ul)), -65504.0f, 65504.0f)
                        : 0.0f;
                    wdst[e * MOEG_MMA_BNP] = half(v);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            moeg_hmma_subtile<BM>(act_tile, w_tile, as_base, bs_base, acc);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        device const uchar* packed_src = is_up ? up_packed : gate_packed;
        device const uchar* scales_src = is_up ? up_scales : gate_scales;
        device const uchar* biases_src = is_up ? up_biases : gate_biases;
        uint num_groups = in_features / 64u;
        uint words_per_group = (FMT == MOE_FMT_Q4) ? 8u
                             : (FMT == MOE_FMT_Q5) ? 10u
                             : (FMT == MOE_FMT_Q6) ? 12u
                                                   : 16u;
        ulong group_bytes = ulong(words_per_group) * 4ul;
        ulong bytes_per_row = ulong(num_groups) * group_bytes;
        ulong sb_bytes_per_row = ulong(num_groups) * 2ul;
        device const uchar* w_ptr = valid_col ? (packed_src + full_row_idx * bytes_per_row) : packed_src;
        device const uchar* s_ptr = valid_col ? (scales_src + full_row_idx * sb_bytes_per_row) : scales_src;
        device const uchar* b_ptr = valid_col ? (biases_src + full_row_idx * sb_bytes_per_row) : biases_src;

        for (uint g = 0u; g < num_groups; ++g) {
            ulong gb = ulong(g) * 2ul;
            float sc = valid_col ? moeg_bf16_to_f32(moeg_u8_u16(s_ptr + gb)) : 0.0f;
            float bi = valid_col ? moeg_bf16_to_f32(moeg_u8_u16(b_ptr + gb)) : 0.0f;

            #pragma unroll
            for (uint sub = 0u; sub < 2u; ++sub) {
                uint k0 = g * 64u + sub * 32u;
                #pragma unroll
                for (uint mr = 0u; mr < M_SWEEPS; ++mr) {
                    threadgroup half4* adst = reinterpret_cast<threadgroup half4*>(
                        &act_tile[(ar0 + mr * 16u) * MOEG_MMA_BKP + ak]
                    );
                    *adst = row_valid[mr]
                        ? *reinterpret_cast<device const half4*>(
                              act_in + ulong(src_rows[mr]) * ulong(in_features) + ulong(k0 + ak)
                          )
                        : half4(0.0h);
                }
                moeg_stage_affine_halfgroup_u8<FMT>(w_ptr, sub, w_sub, valid_col, sc, bi, wdst);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                moeg_hmma_subtile<BM>(act_tile, w_tile, as_base, bs_base, acc);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (valid_col) {
                w_ptr += group_bytes;
            }
        }
    }

    #pragma unroll
    for (uint m = 0u; m < MTILES; ++m) {
        uint r_local = uint(tm + fm) + m * MSTRIDE;
        if (r_local < row_count) {
            uint gp = row_start + r_local;
            if constexpr (IS_W13) {
                #pragma unroll
                for (uint j = 0u; j < NTILES; ++j) {
                    uint c0 = col_base + uint(tn + fn) + j * NSTRIDE;
                    if (c0 < out_features) {
                        float2 frag =
                            reinterpret_cast<thread float2&>(acc[m * NTILES + j].thread_elements());
                        float act = moeg_eval_pair(
                            frag.x, frag.y, p.act_kind, p.gate_softcap, p.up_softcap
                        );
                        uint inter_col = c0 >> 1u;
                        out[ulong(gp) * ulong(p.intermediate_size) + ulong(inter_col)] =
                            OutT(half(clamp(act, -65504.0f, 65504.0f)));
                    }
                }
            } else {
                float rw = grouped_weights[gp];
                #pragma unroll
                for (uint j = 0u; j < NTILES; ++j) {
                    uint c0 = col_base + uint(tn + fn) + j * NSTRIDE;
                    float2 frag =
                        reinterpret_cast<thread float2&>(acc[m * NTILES + j].thread_elements());
                    if (c0 < out_features) {
                        out[ulong(gp) * ulong(out_features) + ulong(c0)] = OutT(frag.x * rw);
                    }
                    if (c0 + 1u < out_features) {
                        out[ulong(gp) * ulong(out_features) + ulong(c0 + 1u)] = OutT(frag.y * rw);
                    }
                }
            }
        }
    }
}

#define DEFINE_MOE_GEMM_SPLIT_BUCKET(SUFFIX, FMT_ENUM, BM_VAL, MTAG)                            \
    kernel void moe_gemm_split_gate_up_situ_##SUFFIX##_##MTAG(                                  \
        device const half* x_half [[buffer(0)]],                                                \
        device const uchar* gate_packed [[buffer(1)]],                                          \
        device const uchar* gate_scales [[buffer(2)]],                                          \
        device const uchar* gate_biases [[buffer(3)]],                                          \
        device const uchar* up_packed [[buffer(4)]],                                            \
        device const uchar* up_scales [[buffer(5)]],                                            \
        device const uchar* up_biases [[buffer(6)]],                                            \
        device const uint4* tile_descs [[buffer(7)]],                                           \
        device const uint* grouped_tokens [[buffer(8)]],                                        \
        device half* inter_half [[buffer(9)]],                                                  \
        constant MoeExecParams& p [[buffer(10)]],                                               \
        uint3 grid [[threadgroup_position_in_grid]],                                            \
        uint3 tid [[thread_position_in_threadgroup]],                                           \
        uint sgi [[simdgroup_index_in_threadgroup]]                                             \
    ) {                                                                                         \
        alignas(16) threadgroup half act_tile[BM_VAL * MOEG_MMA_BKP];                           \
        alignas(16) threadgroup half w_tile[MOEG_MMA_NK * MOEG_MMA_BNP];                        \
        moeg_gemm_u8_impl<FMT_ENUM, BM_VAL, true, half>(                                        \
            x_half, gate_packed, gate_scales, gate_biases, up_packed, up_scales, up_biases,     \
            nullptr, nullptr, tile_descs, grouped_tokens, nullptr,                              \
            inter_half, p, grid, tid, sgi, act_tile, w_tile                                     \
        );                                                                                      \
    }                                                                                           \
    kernel void moe_gemm_w2_u8_##SUFFIX##_##MTAG(                                               \
        device const half* inter_half [[buffer(0)]],                                            \
        device const uchar* packed [[buffer(1)]],                                               \
        device const uchar* scales [[buffer(2)]],                                               \
        device const uchar* biases [[buffer(3)]],                                               \
        device const uint4* tile_descs [[buffer(4)]],                                           \
        device const float* grouped_weights [[buffer(5)]],                                      \
        device float* expert_y [[buffer(6)]],                                                   \
        constant MoeExecParams& p [[buffer(7)]],                                                \
        uint3 grid [[threadgroup_position_in_grid]],                                            \
        uint3 tid [[thread_position_in_threadgroup]],                                           \
        uint sgi [[simdgroup_index_in_threadgroup]]                                             \
    ) {                                                                                         \
        alignas(16) threadgroup half act_tile[BM_VAL * MOEG_MMA_BKP];                           \
        alignas(16) threadgroup half w_tile[MOEG_MMA_NK * MOEG_MMA_BNP];                        \
        moeg_gemm_u8_impl<FMT_ENUM, BM_VAL, false, float>(                                      \
            inter_half, packed, scales, biases, nullptr, nullptr, nullptr,                      \
            nullptr, nullptr, tile_descs, nullptr, grouped_weights,                             \
            expert_y, p, grid, tid, sgi, act_tile, w_tile                                       \
        );                                                                                      \
    }

#define DEFINE_MOE_GEMM_SPLIT_ALL_BUCKETS(SUFFIX, FMT_ENUM)   \
    DEFINE_MOE_GEMM_SPLIT_BUCKET(SUFFIX, FMT_ENUM, 64u, m64)  \
    DEFINE_MOE_GEMM_SPLIT_BUCKET(SUFFIX, FMT_ENUM, 32u, m32)  \
    DEFINE_MOE_GEMM_SPLIT_BUCKET(SUFFIX, FMT_ENUM, 16u, m16)

DEFINE_MOE_GEMM_SPLIT_ALL_BUCKETS(q4, MOE_FMT_Q4)
DEFINE_MOE_GEMM_SPLIT_ALL_BUCKETS(q5, MOE_FMT_Q5)
DEFINE_MOE_GEMM_SPLIT_ALL_BUCKETS(q6, MOE_FMT_Q6)
DEFINE_MOE_GEMM_SPLIT_ALL_BUCKETS(q8, MOE_FMT_Q8)

#define DEFINE_MOE_GEMM_SPLIT_BF16_BUCKET(BM_VAL, MTAG)                                         \
    kernel void moe_gemm_split_gate_up_situ_bf16_##MTAG(                                        \
        device const half* x_half [[buffer(0)]],                                                \
        device const uchar* gate_weight [[buffer(1)]],                                          \
        device const uchar* up_weight [[buffer(2)]],                                            \
        device const uint4* tile_descs [[buffer(3)]],                                           \
        device const uint* grouped_tokens [[buffer(4)]],                                        \
        device half* inter_half [[buffer(5)]],                                                  \
        constant MoeExecParams& p [[buffer(6)]],                                                \
        uint3 grid [[threadgroup_position_in_grid]],                                            \
        uint3 tid [[thread_position_in_threadgroup]],                                           \
        uint sgi [[simdgroup_index_in_threadgroup]]                                             \
    ) {                                                                                         \
        alignas(16) threadgroup half act_tile[BM_VAL * MOEG_MMA_BKP];                           \
        alignas(16) threadgroup half w_tile[MOEG_MMA_NK * MOEG_MMA_BNP];                        \
        moeg_gemm_u8_impl<MOE_FMT_BF16, BM_VAL, true, half>(                                    \
            x_half, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,                       \
            gate_weight, up_weight, tile_descs, grouped_tokens, nullptr,                        \
            inter_half, p, grid, tid, sgi, act_tile, w_tile                                     \
        );                                                                                      \
    }                                                                                           \
    kernel void moe_gemm_w2_u8_bf16_##MTAG(                                                     \
        device const half* inter_half [[buffer(0)]],                                            \
        device const uchar* weight [[buffer(1)]],                                               \
        device const uint4* tile_descs [[buffer(2)]],                                           \
        device const float* grouped_weights [[buffer(3)]],                                      \
        device float* expert_y [[buffer(4)]],                                                   \
        constant MoeExecParams& p [[buffer(5)]],                                                \
        uint3 grid [[threadgroup_position_in_grid]],                                            \
        uint3 tid [[thread_position_in_threadgroup]],                                           \
        uint sgi [[simdgroup_index_in_threadgroup]]                                             \
    ) {                                                                                         \
        alignas(16) threadgroup half act_tile[BM_VAL * MOEG_MMA_BKP];                           \
        alignas(16) threadgroup half w_tile[MOEG_MMA_NK * MOEG_MMA_BNP];                        \
        moeg_gemm_u8_impl<MOE_FMT_BF16, BM_VAL, false, float>(                                  \
            inter_half, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,                   \
            weight, nullptr, tile_descs, nullptr, grouped_weights,                              \
            expert_y, p, grid, tid, sgi, act_tile, w_tile                                       \
        );                                                                                      \
    }

DEFINE_MOE_GEMM_SPLIT_BF16_BUCKET(64u, m64)
DEFINE_MOE_GEMM_SPLIT_BF16_BUCKET(32u, m32)
DEFINE_MOE_GEMM_SPLIT_BF16_BUCKET(16u, m16)

kernel void moe_grouped_f32_split_gate_up_situ(device const float* x [[buffer(0)]],
                                               device const uchar* gate_weight [[buffer(1)]],
                                               device const uchar* up_weight [[buffer(2)]],
                                               device const uint* expert_offsets [[buffer(3)]],
                                               device const uint* grouped_tokens [[buffer(4)]],
                                               device float* inter_out [[buffer(5)]],
                                               constant MoePlanParams& plan [[buffer(6)]],
                                               constant MoeExecParams& p [[buffer(7)]],
                                               uint2 gid [[thread_position_in_grid]]) {
    uint inter_col = gid.x;
    uint gp = gid.y;
    uint total_assign = plan.num_tokens * plan.top_k;
    if (inter_col >= p.intermediate_size || gp >= total_assign) {
        return;
    }

    uint lo = 0u;
    uint hi = plan.num_experts;
    while (lo + 1u < hi) {
        uint mid = (lo + hi) >> 1u;
        if (expert_offsets[mid] <= gp) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    uint eid = lo;
    uint tok = grouped_tokens[gp];
    uint d = p.hidden_size;
    ulong row_bytes = ulong(d) * 4ul;
    ulong row_idx = ulong(eid) * ulong(p.intermediate_size) + ulong(inter_col);
    device const uchar* wg = gate_weight + row_idx * row_bytes;
    device const uchar* wu = up_weight + row_idx * row_bytes;
    device const float* xp = x + ulong(tok) * ulong(d);

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    for (uint k = 0u; k < d; ++k) {
        float xv = xp[k];
        g_acc = fma(xv, moeg_u8_f32(wg + ulong(k) * 4ul), g_acc);
        u_acc = fma(xv, moeg_u8_f32(wu + ulong(k) * 4ul), u_acc);
    }
    inter_out[ulong(gp) * ulong(p.intermediate_size) + ulong(inter_col)] =
        moeg_eval_pair(g_acc, u_acc, p.act_kind, p.gate_softcap, p.up_softcap);
}

kernel void moe_grouped_f32_w2_u8(device const float* inter_in [[buffer(0)]],
                                  device const uchar* weight [[buffer(1)]],
                                  device const uint* expert_offsets [[buffer(2)]],
                                  device const float* grouped_weights [[buffer(3)]],
                                  device float* expert_y [[buffer(4)]],
                                  constant MoePlanParams& plan [[buffer(5)]],
                                  constant MoeExecParams& p [[buffer(6)]],
                                  uint2 gid [[thread_position_in_grid]]) {
    uint d_col = gid.x;
    uint gp = gid.y;
    uint total_assign = plan.num_tokens * plan.top_k;
    if (d_col >= p.hidden_size || gp >= total_assign) {
        return;
    }

    uint lo = 0u;
    uint hi = plan.num_experts;
    while (lo + 1u < hi) {
        uint mid = (lo + hi) >> 1u;
        if (expert_offsets[mid] <= gp) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    uint eid = lo;
    uint in_f = p.intermediate_size;
    ulong row_idx = ulong(eid) * ulong(p.hidden_size) + ulong(d_col);
    device const uchar* wp = weight + row_idx * ulong(in_f) * 4ul;
    device const float* ip = inter_in + ulong(gp) * ulong(in_f);

    float acc = 0.0f;
    for (uint k = 0u; k < in_f; ++k) {
        acc = fma(ip[k], moeg_u8_f32(wp + ulong(k) * 4ul), acc);
    }
    expert_y[ulong(gp) * ulong(p.hidden_size) + ulong(d_col)] = acc * grouped_weights[gp];
}

// ---------------------------------------------------------------------------
// Single-token (`num_tokens == 1`, `E <= 256`, `pad0 == 0`) single-simdgroup
// zero-barrier fused top-k router + indirect GEMV planner.
//
// For one token, all `top_k` chosen experts are distinct with count 1, so the
// active list, offsets, and indirect dispatch arguments are emitted directly
// by 1 simdgroup (32 threads) with zero threadgroup SRAM and zero barriers.
// ---------------------------------------------------------------------------
kernel void moe_route_topk_plan_indirect_gemv_r1_f32(device const float* logits [[buffer(0)]],
                                                     device const float* bias [[buffer(1)]],
                                                     device uint* topk_ids [[buffer(2)]],
                                                     device float* topk_weights [[buffer(3)]],
                                                     device uint* active_experts [[buffer(4)]],
                                                     device uint* expert_offsets [[buffer(5)]],
                                                     device uint* grouped_tokens [[buffer(6)]],
                                                     device float* grouped_weights [[buffer(7)]],
                                                     device uint* assign_to_grouped [[buffer(8)]],
                                                     device uint* indirect_args [[buffer(9)]],
                                                     constant MoeRoutePlanGemvParams& p [[buffer(10)]],
                                                     uint lane [[thread_index_in_simdgroup]],
                                                     uint tid [[thread_index_in_threadgroup]],
                                                     uint tpg [[threads_per_threadgroup]]) {
    const uint num_e = p.num_experts;
    const uint k_sel = p.top_k;

    if (tpg == 256u) {
        const uint sg = tid >> 5u;
        const uint e = tid;
        threadgroup float tg_val[8];
        threadgroup float tg_prob[8];
        threadgroup uint tg_eid[8];
        threadgroup float tg_aux[8];
        threadgroup uint tg_win_eid;

        float prob = 0.0f;
        float score = -INFINITY;
        if (p.scoring == 0u) {
            if (e < num_e) {
                prob = moeg_sigmoid(logits[e]);
                score = (p.has_bias != 0u) ? (prob + bias[e]) : prob;
            }
        } else {
            const float l = (e < num_e) ? logits[e] : -INFINITY;
            const float w_max = simd_max(l);
            if (lane == 0u) {
                tg_aux[sg] = w_max;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                const float m = simd_max((lane < 8u) ? tg_aux[lane] : -INFINITY);
                if (lane == 0u) {
                    tg_aux[0] = m;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float max_z = tg_aux[0];
            if (e < num_e) {
                prob = precise::exp(l - max_z);
            }
            const float w_sum = simd_sum(prob);
            if (lane == 0u) {
                tg_aux[sg] = w_sum;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                const float tot = simd_sum((lane < 8u) ? tg_aux[lane] : 0.0f);
                if (lane == 0u) {
                    tg_aux[0] = 1.0f / tot;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (e < num_e) {
                prob *= tg_aux[0];
                score = (p.has_bias != 0u) ? (prob + bias[e]) : prob;
            }
        }

        float w_val = score;
        float w_prob = prob;
        uint w_eid = (e < num_e) ? e : 0xFFFFFFFFu;
        #pragma unroll
        for (ushort mask = 16u; mask >= 1u; mask >>= 1u) {
            const float o_val = simd_shuffle_xor(w_val, mask);
            const float o_prob = simd_shuffle_xor(w_prob, mask);
            const uint o_eid = simd_shuffle_xor(w_eid, mask);
            if (o_val > w_val || (o_val == w_val && o_eid < w_eid)) {
                w_val = o_val;
                w_prob = o_prob;
                w_eid = o_eid;
            }
        }
        if (lane == 0u) {
            tg_val[sg] = w_val;
            tg_prob[sg] = w_prob;
            tg_eid[sg] = w_eid;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float my_prob = 0.0f;
        float wsum = 0.0f;
        for (uint j = 0u; j < k_sel; ++j) {
            if (sg == 0u) {
                float bv = (lane < 8u) ? tg_val[lane] : -INFINITY;
                float bp = (lane < 8u) ? tg_prob[lane] : 0.0f;
                uint be = (lane < 8u) ? tg_eid[lane] : 0xFFFFFFFFu;
                #pragma unroll
                for (ushort mask = 4u; mask >= 1u; mask >>= 1u) {
                    const float ov = simd_shuffle_xor(bv, mask);
                    const float op = simd_shuffle_xor(bp, mask);
                    const uint oe = simd_shuffle_xor(be, mask);
                    if (ov > bv || (ov == bv && oe < be)) {
                        bv = ov;
                        bp = op;
                        be = oe;
                    }
                }
                bv = simd_broadcast(bv, 0u);
                bp = simd_broadcast(bp, 0u);
                be = simd_broadcast(be, 0u);
                if (lane == j) {
                    my_prob = bp;
                    topk_ids[j] = be;
                    active_experts[j] = be;
                    expert_offsets[j] = j;
                    grouped_tokens[j] = 0u;
                    assign_to_grouped[j] = j;
                }
                if (lane == 0u) {
                    tg_win_eid = be;
                }
                wsum += bp;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if ((j + 1u) < k_sel) {
                const uint win_eid = tg_win_eid;
                if (sg == (win_eid >> 5u)) {
                    if (e == win_eid) {
                        score = -INFINITY;
                    }
                    float nv = score;
                    float np = prob;
                    uint ne = (e < num_e) ? e : 0xFFFFFFFFu;
                    #pragma unroll
                    for (ushort mask = 16u; mask >= 1u; mask >>= 1u) {
                        const float ov = simd_shuffle_xor(nv, mask);
                        const float op = simd_shuffle_xor(np, mask);
                        const uint oe = simd_shuffle_xor(ne, mask);
                        if (ov > nv || (ov == nv && oe < ne)) {
                            nv = ov;
                            np = op;
                            ne = oe;
                        }
                    }
                    if (lane == 0u) {
                        tg_val[sg] = nv;
                        tg_prob[sg] = np;
                        tg_eid[sg] = ne;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        if (sg == 0u) {
            const float scale = (p.norm_topk_prob != 0u)
                ? (p.route_scale / max(wsum, 1.0e-20f))
                : p.route_scale;
            if (lane < k_sel) {
                const float wt = my_prob * scale;
                topk_weights[lane] = wt;
                grouped_weights[lane] = wt;
            }
            if (lane == 0u) {
                if (p.shared_mode != 0u) {
                    if (p.shared_mode == 2u) {
                        grouped_weights[k_sel] = moeg_sigmoid(logits[num_e]);
                    }
                    assign_to_grouped[k_sel] = k_sel;
                }
                expert_offsets[k_sel] = k_sel;
                indirect_args[0] = p.w13_groups_x;
                indirect_args[1] = k_sel;
                indirect_args[2] = 1u;
                indirect_args[3] = p.w2_groups_x;
                indirect_args[4] = k_sel;
                indirect_args[5] = 1u;
            }
        }
        return;
    }

    // Named scalar registers avoid Metal `-O2` thread-local `alloca` stack spills
    // that occur when `float[8]` arrays are indexed by runtime `win_slot` / loop counters.
    float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
    float p4 = 0.0f, p5 = 0.0f, p6 = 0.0f, p7 = 0.0f;
    float s0 = -INFINITY, s1 = -INFINITY, s2 = -INFINITY, s3 = -INFINITY;
    float s4 = -INFINITY, s5 = -INFINITY, s6 = -INFINITY, s7 = -INFINITY;

    const uint e0 = 0u * 32u + lane;
    const uint e1 = 1u * 32u + lane;
    const uint e2 = 2u * 32u + lane;
    const uint e3 = 3u * 32u + lane;
    const uint e4 = 4u * 32u + lane;
    const uint e5 = 5u * 32u + lane;
    const uint e6 = 6u * 32u + lane;
    const uint e7 = 7u * 32u + lane;

    if (p.scoring == 0u) {
        if (e0 < num_e) { p0 = moeg_sigmoid(logits[e0]); s0 = (p.has_bias != 0u) ? (p0 + bias[e0]) : p0; }
        if (e1 < num_e) { p1 = moeg_sigmoid(logits[e1]); s1 = (p.has_bias != 0u) ? (p1 + bias[e1]) : p1; }
        if (e2 < num_e) { p2 = moeg_sigmoid(logits[e2]); s2 = (p.has_bias != 0u) ? (p2 + bias[e2]) : p2; }
        if (e3 < num_e) { p3 = moeg_sigmoid(logits[e3]); s3 = (p.has_bias != 0u) ? (p3 + bias[e3]) : p3; }
        if (e4 < num_e) { p4 = moeg_sigmoid(logits[e4]); s4 = (p.has_bias != 0u) ? (p4 + bias[e4]) : p4; }
        if (e5 < num_e) { p5 = moeg_sigmoid(logits[e5]); s5 = (p.has_bias != 0u) ? (p5 + bias[e5]) : p5; }
        if (e6 < num_e) { p6 = moeg_sigmoid(logits[e6]); s6 = (p.has_bias != 0u) ? (p6 + bias[e6]) : p6; }
        if (e7 < num_e) { p7 = moeg_sigmoid(logits[e7]); s7 = (p.has_bias != 0u) ? (p7 + bias[e7]) : p7; }
    } else {
        const float l0 = (e0 < num_e) ? logits[e0] : -INFINITY;
        const float l1 = (e1 < num_e) ? logits[e1] : -INFINITY;
        const float l2 = (e2 < num_e) ? logits[e2] : -INFINITY;
        const float l3 = (e3 < num_e) ? logits[e3] : -INFINITY;
        const float l4 = (e4 < num_e) ? logits[e4] : -INFINITY;
        const float l5 = (e5 < num_e) ? logits[e5] : -INFINITY;
        const float l6 = (e6 < num_e) ? logits[e6] : -INFINITY;
        const float l7 = (e7 < num_e) ? logits[e7] : -INFINITY;
        const float local_max = max(max(max(l0, l1), max(l2, l3)), max(max(l4, l5), max(l6, l7)));
        const float max_z = simd_max(local_max);
        if (e0 < num_e) { p0 = precise::exp(l0 - max_z); }
        if (e1 < num_e) { p1 = precise::exp(l1 - max_z); }
        if (e2 < num_e) { p2 = precise::exp(l2 - max_z); }
        if (e3 < num_e) { p3 = precise::exp(l3 - max_z); }
        if (e4 < num_e) { p4 = precise::exp(l4 - max_z); }
        if (e5 < num_e) { p5 = precise::exp(l5 - max_z); }
        if (e6 < num_e) { p6 = precise::exp(l6 - max_z); }
        if (e7 < num_e) { p7 = precise::exp(l7 - max_z); }
        const float local_sum = ((((((p0 + p1) + p2) + p3) + p4) + p5) + p6) + p7;
        const float inv_sum = 1.0f / simd_sum(local_sum);
        if (e0 < num_e) { p0 *= inv_sum; s0 = (p.has_bias != 0u) ? (p0 + bias[e0]) : p0; }
        if (e1 < num_e) { p1 *= inv_sum; s1 = (p.has_bias != 0u) ? (p1 + bias[e1]) : p1; }
        if (e2 < num_e) { p2 *= inv_sum; s2 = (p.has_bias != 0u) ? (p2 + bias[e2]) : p2; }
        if (e3 < num_e) { p3 *= inv_sum; s3 = (p.has_bias != 0u) ? (p3 + bias[e3]) : p3; }
        if (e4 < num_e) { p4 *= inv_sum; s4 = (p.has_bias != 0u) ? (p4 + bias[e4]) : p4; }
        if (e5 < num_e) { p5 *= inv_sum; s5 = (p.has_bias != 0u) ? (p5 + bias[e5]) : p5; }
        if (e6 < num_e) { p6 *= inv_sum; s6 = (p.has_bias != 0u) ? (p6 + bias[e6]) : p6; }
        if (e7 < num_e) { p7 *= inv_sum; s7 = (p.has_bias != 0u) ? (p7 + bias[e7]) : p7; }
    }

    float my_prob = 0.0f;
    float wsum = 0.0f;

    for (uint j = 0u; j < k_sel; ++j) {
        float best_val = s0;
        float best_prob = p0;
        uint best_eid = (e0 < num_e) ? e0 : 0xFFFFFFFFu;
        if (e1 < num_e && (s1 > best_val || (s1 == best_val && e1 < best_eid))) { best_val = s1; best_prob = p1; best_eid = e1; }
        if (e2 < num_e && (s2 > best_val || (s2 == best_val && e2 < best_eid))) { best_val = s2; best_prob = p2; best_eid = e2; }
        if (e3 < num_e && (s3 > best_val || (s3 == best_val && e3 < best_eid))) { best_val = s3; best_prob = p3; best_eid = e3; }
        if (e4 < num_e && (s4 > best_val || (s4 == best_val && e4 < best_eid))) { best_val = s4; best_prob = p4; best_eid = e4; }
        if (e5 < num_e && (s5 > best_val || (s5 == best_val && e5 < best_eid))) { best_val = s5; best_prob = p5; best_eid = e5; }
        if (e6 < num_e && (s6 > best_val || (s6 == best_val && e6 < best_eid))) { best_val = s6; best_prob = p6; best_eid = e6; }
        if (e7 < num_e && (s7 > best_val || (s7 == best_val && e7 < best_eid))) { best_val = s7; best_prob = p7; best_eid = e7; }

        #pragma unroll
        for (ushort mask = 16u; mask >= 1u; mask >>= 1u) {
            const float o_val = simd_shuffle_xor(best_val, mask);
            const float o_prob = simd_shuffle_xor(best_prob, mask);
            const uint o_eid = simd_shuffle_xor(best_eid, mask);
            if (o_val > best_val || (o_val == best_val && o_eid < best_eid)) {
                best_val = o_val;
                best_prob = o_prob;
                best_eid = o_eid;
            }
        }
        if (best_eid == e0) { s0 = -INFINITY; }
        if (best_eid == e1) { s1 = -INFINITY; }
        if (best_eid == e2) { s2 = -INFINITY; }
        if (best_eid == e3) { s3 = -INFINITY; }
        if (best_eid == e4) { s4 = -INFINITY; }
        if (best_eid == e5) { s5 = -INFINITY; }
        if (best_eid == e6) { s6 = -INFINITY; }
        if (best_eid == e7) { s7 = -INFINITY; }
        if (lane == j) {
            my_prob = best_prob;
            topk_ids[j] = best_eid;
            active_experts[j] = best_eid;
            expert_offsets[j] = j;
            grouped_tokens[j] = 0u;
            assign_to_grouped[j] = j;
        }
        wsum += best_prob;
    }

    const float scale = (p.norm_topk_prob != 0u)
        ? (p.route_scale / max(wsum, 1.0e-20f))
        : p.route_scale;
    if (lane < k_sel) {
        const float wt = my_prob * scale;
        topk_weights[lane] = wt;
        grouped_weights[lane] = wt;
    }
    if (lane == 0u) {
        if (p.shared_mode != 0u) {
            if (p.shared_mode == 2u) {
                grouped_weights[k_sel] = moeg_sigmoid(logits[num_e]);
            }
            assign_to_grouped[k_sel] = k_sel;
        }
        expert_offsets[k_sel] = k_sel;
        indirect_args[0] = p.w13_groups_x;
        indirect_args[1] = k_sel;
        indirect_args[2] = 1u;
        indirect_args[3] = p.w2_groups_x;
        indirect_args[4] = k_sel;
        indirect_args[5] = 1u;
    }
}

// ---------------------------------------------------------------------------
// 4-byte-aligned coalesced `packed_uint4` + IEEE-754 `half2` exponent-injection
// Q4G64 Indirect Grouped MoE GEMV kernels (`w13` split gate/up + `w2` quarter-warp).
//
// Safe on zero-copy `mmap` safetensors tensors whose offsets are 4/8-byte aligned
// (not 16-byte aligned), loading 16 B (`packed_uint4` = 32 Q4 weights) per lane
// with 1x scale/bias fetch per 32 weights and shared activation `sum_x` factoring.
// ---------------------------------------------------------------------------
MOEG_INLINE float moeg_q4_dot8_h2(uint bits, float4 lo, float4 hi, float acc) {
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

MOEG_INLINE float4 moeg_hw16_sum4(float4 v) {
    v += simd_shuffle_xor(v, ushort(8));
    v += simd_shuffle_xor(v, ushort(4));
    v += simd_shuffle_xor(v, ushort(2));
    v += simd_shuffle_xor(v, ushort(1));
    return v;
}

MOEG_INLINE uint4 moeg_load_u32x4(device const uint* p, ulong off, bool align16) {
    return align16
        ? *reinterpret_cast<device const uint4*>(p + off)
        : uint4(*reinterpret_cast<device const packed_uint4*>(p + off));
}

MOEG_INLINE float moeg_q4_fold32_h2(uint4 w,
                                    device const float4* xv,
                                    float scale,
                                    float bias,
                                    float acc) {
    float dot = 0.0f;
    float4 sx = float4(0.0f);
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        const float4 a0 = xv[2u * i];
        const float4 a1 = xv[2u * i + 1u];
        sx += a0 + a1;
        dot = moeg_q4_dot8_h2(w[i], a0, a1, dot);
    }
    const float sum_x = (sx.x + sx.y) + (sx.z + sx.w);
    return fma(dot, scale, fma(sum_x, bias, acc));
}

template <uint MAX_T>
MOEG_INLINE void moeg_gemv_split_gate_up_situ_q4_p4_impl(device const float* x,
                                                         device const uint* gate_packed,
                                                         device const ushort* gate_scales,
                                                         device const ushort* gate_biases,
                                                         device const uint* up_packed,
                                                         device const ushort* up_scales,
                                                         device const ushort* up_biases,
                                                         device const uint* active_experts,
                                                         device const uint* expert_offsets,
                                                         device const uint* grouped_tokens,
                                                         device float* inter_out,
                                                         constant MoeExecParams& p,
                                                         uint2 group,
                                                         uint tid,
                                                         threadgroup float* x_tile,
                                                         threadgroup float* x_sum32) {
    if constexpr (MAX_T == 8u) {
        const uint pair_local = tid >> 4u;
        const uint sub = tid & 15u;
        const uint col0 = group.x * 16u + pair_local * 2u;
        const uint active_idx = group.y;
        const uint eid = active_experts[active_idx];
        const uint tok_start = expert_offsets[active_idx];
        const uint tok_end = expert_offsets[active_idx + 1u];
        const uint tok_cnt = min(tok_end - tok_start, 8u);
        if (tok_cnt == 0u || p.intermediate_size == 0u) {
            return;
        }
        const bool align16 = (p.flags & 2u) != 0u;
        const uint c0 = min(col0, p.intermediate_size - 1u);
        const bool has_col1 = (col0 + 1u) < p.intermediate_size;
        const uint c1 = has_col1 ? (col0 + 1u) : c0;

        const uint d = p.hidden_size;
        const uint chunks32 = d >> 5u;
        const ulong packed_stride = ulong(d >> 3u);
        const ulong group_stride = ulong(d >> 6u);
        const ulong exp_base = ulong(eid) * ulong(p.intermediate_size);
        const ulong r0 = exp_base + ulong(c0);
        const ulong r1 = exp_base + ulong(c1);

        device const uint* wg0 = gate_packed + r0 * packed_stride;
        device const uint* wu0 = up_packed + r0 * packed_stride;
        device const ushort* sg0 = gate_scales + r0 * group_stride;
        device const ushort* su0 = up_scales + r0 * group_stride;
        device const ushort* bg0 = gate_biases + r0 * group_stride;
        device const ushort* bu0 = up_biases + r0 * group_stride;

        device const uint* wg1 = gate_packed + r1 * packed_stride;
        device const uint* wu1 = up_packed + r1 * packed_stride;
        device const ushort* sg1 = gate_scales + r1 * group_stride;
        device const ushort* su1 = up_scales + r1 * group_stride;
        device const ushort* bg1 = gate_biases + r1 * group_stride;
        device const ushort* bu1 = up_biases + r1 * group_stride;

        if (tok_cnt == 1u) {
            device const float* x_row = x + ulong(grouped_tokens[tok_start]) * ulong(d);
            float4 total = float4(0.0f);
            for (uint k_base = 0u; k_base < d; k_base += 512u) {
                const uint k_local = tid * 4u;
                float s_part = 0.0f;
                if (k_base + k_local < d) {
                    const float4 xv = *reinterpret_cast<device const float4*>(x_row + ulong(k_base + k_local));
                    *reinterpret_cast<threadgroup float4*>(x_tile + k_local) = xv;
                    s_part = (xv.x + xv.y) + (xv.z + xv.w);
                }
                s_part += simd_shuffle_xor(s_part, ushort(4));
                s_part += simd_shuffle_xor(s_part, ushort(2));
                s_part += simd_shuffle_xor(s_part, ushort(1));
                if ((tid & 7u) == 0u) {
                    x_sum32[tid >> 3u] = s_part;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const uint chunks_in_tile = min(512u, d - k_base) >> 5u;
                if (sub < chunks_in_tile) {
                    const uint c32 = (k_base >> 5u) + sub;
                    const ulong w_off = ulong(c32) * 4ul;
                    const ulong g_off = ulong(c32 >> 1u);
                    const uint4 gw0 = moeg_load_u32x4(wg0, w_off, align16);
                    const uint4 uw0 = moeg_load_u32x4(wu0, w_off, align16);
                    const uint4 gw1 = moeg_load_u32x4(wg1, w_off, align16);
                    const uint4 uw1 = moeg_load_u32x4(wu1, w_off, align16);
                    threadgroup const float4* xt = reinterpret_cast<threadgroup const float4*>(x_tile + sub * 32u);
                    float4 dt = float4(0.0f);
                    #pragma unroll
                    for (uint w = 0u; w < 4u; ++w) {
                        const float4 a0 = xt[2u * w];
                        const float4 a1 = xt[2u * w + 1u];
                        dt.x = moeg_q4_dot8_h2(gw0[w], a0, a1, dt.x);
                        dt.y = moeg_q4_dot8_h2(uw0[w], a0, a1, dt.y);
                        dt.z = moeg_q4_dot8_h2(gw1[w], a0, a1, dt.z);
                        dt.w = moeg_q4_dot8_h2(uw1[w], a0, a1, dt.w);
                    }
                    const float sum_x = x_sum32[sub];
                    total.x = fma(dt.x, moeg_bf16_to_f32(sg0[g_off]), fma(sum_x, moeg_bf16_to_f32(bg0[g_off]), total.x));
                    total.y = fma(dt.y, moeg_bf16_to_f32(su0[g_off]), fma(sum_x, moeg_bf16_to_f32(bu0[g_off]), total.y));
                    total.z = fma(dt.z, moeg_bf16_to_f32(sg1[g_off]), fma(sum_x, moeg_bf16_to_f32(bg1[g_off]), total.z));
                    total.w = fma(dt.w, moeg_bf16_to_f32(su1[g_off]), fma(sum_x, moeg_bf16_to_f32(bu1[g_off]), total.w));
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            const float4 sums = moeg_hw16_sum4(total);
            if (sub == 0u && col0 < p.intermediate_size) {
                const ulong dst_base = ulong(tok_start) * ulong(p.intermediate_size);
                inter_out[dst_base + ulong(col0)] = moeg_eval_pair(sums.x, sums.y, p.act_kind, p.gate_softcap, p.up_softcap);
                if (has_col1) {
                    inter_out[dst_base + ulong(c1)] = moeg_eval_pair(sums.z, sums.w, p.act_kind, p.gate_softcap, p.up_softcap);
                }
            }
            return;
        }

        const uint tok0 = grouped_tokens[tok_start + 0u];
        const uint tok1 = grouped_tokens[tok_start + 1u];
        const uint tok2 = (2u < tok_cnt) ? grouped_tokens[tok_start + 2u] : 0u;
        const uint tok3 = (3u < tok_cnt) ? grouped_tokens[tok_start + 3u] : 0u;
        const uint tok4 = (4u < tok_cnt) ? grouped_tokens[tok_start + 4u] : 0u;
        const uint tok5 = (5u < tok_cnt) ? grouped_tokens[tok_start + 5u] : 0u;
        const uint tok6 = (6u < tok_cnt) ? grouped_tokens[tok_start + 6u] : 0u;
        const uint tok7 = (7u < tok_cnt) ? grouped_tokens[tok_start + 7u] : 0u;
        float4 tot0 = float4(0.0f), tot1 = float4(0.0f), tot2 = float4(0.0f), tot3 = float4(0.0f);
        float4 tot4 = float4(0.0f), tot5 = float4(0.0f), tot6 = float4(0.0f), tot7 = float4(0.0f);

        for (uint c32 = sub; c32 < chunks32; c32 += 16u) {
            const ulong w_off = ulong(c32) * 4ul;
            const ulong g_off = ulong(c32 >> 1u);
            const uint4 gw0 = moeg_load_u32x4(wg0, w_off, align16);
            const uint4 uw0 = moeg_load_u32x4(wu0, w_off, align16);
            const uint4 gw1 = moeg_load_u32x4(wg1, w_off, align16);
            const uint4 uw1 = moeg_load_u32x4(wu1, w_off, align16);
            const float sc_g0 = moeg_bf16_to_f32(sg0[g_off]), bi_g0 = moeg_bf16_to_f32(bg0[g_off]);
            const float sc_u0 = moeg_bf16_to_f32(su0[g_off]), bi_u0 = moeg_bf16_to_f32(bu0[g_off]);
            const float sc_g1 = moeg_bf16_to_f32(sg1[g_off]), bi_g1 = moeg_bf16_to_f32(bg1[g_off]);
            const float sc_u1 = moeg_bf16_to_f32(su1[g_off]), bi_u1 = moeg_bf16_to_f32(bu1[g_off]);
            const ulong x_off = ulong(c32 * 32u);

            #define MOEG_HW16_ACCUM_TOK(IDX, TOK, TOT) \
                if ((IDX) < tok_cnt) { \
                    device const float* xp = x + ulong(TOK) * ulong(d) + x_off; \
                    float4 dt = float4(0.0f), sx = float4(0.0f); \
                    for (uint w = 0u; w < 4u; ++w) { \
                        const float4 a0 = *reinterpret_cast<device const float4*>(xp + 8u * w); \
                        const float4 a1 = *reinterpret_cast<device const float4*>(xp + 8u * w + 4u); \
                        sx += a0 + a1; \
                        dt.x = moeg_q4_dot8_h2(gw0[w], a0, a1, dt.x); \
                        dt.y = moeg_q4_dot8_h2(uw0[w], a0, a1, dt.y); \
                        dt.z = moeg_q4_dot8_h2(gw1[w], a0, a1, dt.z); \
                        dt.w = moeg_q4_dot8_h2(uw1[w], a0, a1, dt.w); \
                    } \
                    const float sum_x = (sx.x + sx.y) + (sx.z + sx.w); \
                    (TOT).x = fma(dt.x, sc_g0, fma(sum_x, bi_g0, (TOT).x)); \
                    (TOT).y = fma(dt.y, sc_u0, fma(sum_x, bi_u0, (TOT).y)); \
                    (TOT).z = fma(dt.z, sc_g1, fma(sum_x, bi_g1, (TOT).z)); \
                    (TOT).w = fma(dt.w, sc_u1, fma(sum_x, bi_u1, (TOT).w)); \
                }
            MOEG_HW16_ACCUM_TOK(0u, tok0, tot0)
            MOEG_HW16_ACCUM_TOK(1u, tok1, tot1)
            MOEG_HW16_ACCUM_TOK(2u, tok2, tot2)
            MOEG_HW16_ACCUM_TOK(3u, tok3, tot3)
            MOEG_HW16_ACCUM_TOK(4u, tok4, tot4)
            MOEG_HW16_ACCUM_TOK(5u, tok5, tot5)
            MOEG_HW16_ACCUM_TOK(6u, tok6, tot6)
            MOEG_HW16_ACCUM_TOK(7u, tok7, tot7)
            #undef MOEG_HW16_ACCUM_TOK
        }

        #define MOEG_HW16_STORE_TOK(IDX, TOT) \
            if ((IDX) < tok_cnt) { \
                const float4 s = moeg_hw16_sum4(TOT); \
                if (sub == 0u && col0 < p.intermediate_size) { \
                    const ulong dst = ulong(tok_start + (IDX)) * ulong(p.intermediate_size); \
                    inter_out[dst + ulong(col0)] = moeg_eval_pair(s.x, s.y, p.act_kind, p.gate_softcap, p.up_softcap); \
                    if (has_col1) { \
                        inter_out[dst + ulong(c1)] = moeg_eval_pair(s.z, s.w, p.act_kind, p.gate_softcap, p.up_softcap); \
                    } \
                } \
            }
        MOEG_HW16_STORE_TOK(0u, tot0)
        MOEG_HW16_STORE_TOK(1u, tot1)
        MOEG_HW16_STORE_TOK(2u, tot2)
        MOEG_HW16_STORE_TOK(3u, tot3)
        MOEG_HW16_STORE_TOK(4u, tot4)
        MOEG_HW16_STORE_TOK(5u, tot5)
        MOEG_HW16_STORE_TOK(6u, tot6)
        MOEG_HW16_STORE_TOK(7u, tot7)
        #undef MOEG_HW16_STORE_TOK
        return;
    }

    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const uint col0 = group.x * 8u + sg * 2u;
    if (col0 >= p.intermediate_size) {
        return;
    }
    const bool has_col1 = (col0 + 1u) < p.intermediate_size;
    const uint col1 = has_col1 ? (col0 + 1u) : col0;

    const uint active_idx = group.y;
    const uint eid = active_experts[active_idx];
    const uint tok_start = expert_offsets[active_idx];
    const uint tok_end = expert_offsets[active_idx + 1u];
    const uint tok_cnt = min(tok_end - tok_start, MAX_T);
    if (tok_cnt == 0u) {
        return;
    }

    const uint d = p.hidden_size;
    const ulong packed_stride = ulong(d >> 3u);
    const ulong group_stride = ulong(d >> 6u);
    const ulong exp_base = ulong(eid) * ulong(p.intermediate_size);
    const ulong r0 = exp_base + ulong(col0);
    const ulong r1 = exp_base + ulong(col1);

    device const uint* wg0 = gate_packed + r0 * packed_stride;
    device const uint* wu0 = up_packed + r0 * packed_stride;
    device const ushort* sg0 = gate_scales + r0 * group_stride;
    device const ushort* su0 = up_scales + r0 * group_stride;
    device const ushort* bg0 = gate_biases + r0 * group_stride;
    device const ushort* bu0 = up_biases + r0 * group_stride;

    device const uint* wg1 = gate_packed + r1 * packed_stride;
    device const uint* wu1 = up_packed + r1 * packed_stride;
    device const ushort* sg1 = gate_scales + r1 * group_stride;
    device const ushort* su1 = up_scales + r1 * group_stride;
    device const ushort* bg1 = gate_biases + r1 * group_stride;
    device const ushort* bu1 = up_biases + r1 * group_stride;

    const uint steps1024 = d >> 10u;

    if (tok_cnt == 1u) {
        device const float* x_row = x + ulong(grouped_tokens[tok_start]) * ulong(d);
        float4 total = float4(0.0f);

        for (uint step = 0u; step < steps1024; ++step) {
            const ulong w_off = ulong(step) * 128ul + ulong(4u * lane);
            const ulong g_off = ulong(step) * 16ul + ulong(lane >> 1u);
            const uint4 gw0 = uint4(*reinterpret_cast<device const packed_uint4*>(wg0 + w_off));
            const uint4 uw0 = uint4(*reinterpret_cast<device const packed_uint4*>(wu0 + w_off));
            const uint4 gw1 = uint4(*reinterpret_cast<device const packed_uint4*>(wg1 + w_off));
            const uint4 uw1 = uint4(*reinterpret_cast<device const packed_uint4*>(wu1 + w_off));
            const float sc_g0 = moeg_bf16_to_f32(sg0[g_off]);
            const float bi_g0 = moeg_bf16_to_f32(bg0[g_off]);
            const float sc_u0 = moeg_bf16_to_f32(su0[g_off]);
            const float bi_u0 = moeg_bf16_to_f32(bu0[g_off]);
            const float sc_g1 = moeg_bf16_to_f32(sg1[g_off]);
            const float bi_g1 = moeg_bf16_to_f32(bg1[g_off]);
            const float sc_u1 = moeg_bf16_to_f32(su1[g_off]);
            const float bi_u1 = moeg_bf16_to_f32(bu1[g_off]);

            device const float* x_ptr = x_row + ulong(step) * 1024ul + ulong(32u * lane);
            float4 dot = float4(0.0f);
            float4 sx = float4(0.0f);
            #pragma unroll
            for (uint w = 0u; w < 4u; ++w) {
                const float4 a0 = *reinterpret_cast<device const float4*>(x_ptr + 8u * w);
                const float4 a1 = *reinterpret_cast<device const float4*>(x_ptr + 8u * w + 4u);
                sx += a0 + a1;
                dot.x = moeg_q4_dot8_h2(gw0[w], a0, a1, dot.x);
                dot.y = moeg_q4_dot8_h2(uw0[w], a0, a1, dot.y);
                dot.z = moeg_q4_dot8_h2(gw1[w], a0, a1, dot.z);
                dot.w = moeg_q4_dot8_h2(uw1[w], a0, a1, dot.w);
            }
            const float sum_x = (sx.x + sx.y) + (sx.z + sx.w);
            total.x = fma(dot.x, sc_g0, fma(sum_x, bi_g0, total.x));
            total.y = fma(dot.y, sc_u0, fma(sum_x, bi_u0, total.y));
            total.z = fma(dot.z, sc_g1, fma(sum_x, bi_g1, total.z));
            total.w = fma(dot.w, sc_u1, fma(sum_x, bi_u1, total.w));
        }

        uint k_off = steps1024 * 1024u;
        uint rem_k = d - k_off;
        if (rem_k >= 512u) {
            const ulong w_off = ulong(k_off >> 3u) + ulong(2u * lane);
            const ulong g_off = ulong(k_off >> 6u) + ulong(lane >> 2u);
            const uint2 gw0 = uint2(*reinterpret_cast<device const packed_uint2*>(wg0 + w_off));
            const uint2 uw0 = uint2(*reinterpret_cast<device const packed_uint2*>(wu0 + w_off));
            const uint2 gw1 = uint2(*reinterpret_cast<device const packed_uint2*>(wg1 + w_off));
            const uint2 uw1 = uint2(*reinterpret_cast<device const packed_uint2*>(wu1 + w_off));
            const float sc_g0 = moeg_bf16_to_f32(sg0[g_off]);
            const float bi_g0 = moeg_bf16_to_f32(bg0[g_off]);
            const float sc_u0 = moeg_bf16_to_f32(su0[g_off]);
            const float bi_u0 = moeg_bf16_to_f32(bu0[g_off]);
            const float sc_g1 = moeg_bf16_to_f32(sg1[g_off]);
            const float bi_g1 = moeg_bf16_to_f32(bg1[g_off]);
            const float sc_u1 = moeg_bf16_to_f32(su1[g_off]);
            const float bi_u1 = moeg_bf16_to_f32(bu1[g_off]);

            device const float* x_ptr = x_row + ulong(k_off) + ulong(16u * lane);
            float4 dot = float4(0.0f);
            float4 sx = float4(0.0f);
            #pragma unroll
            for (uint w = 0u; w < 2u; ++w) {
                const float4 a0 = *reinterpret_cast<device const float4*>(x_ptr + 8u * w);
                const float4 a1 = *reinterpret_cast<device const float4*>(x_ptr + 8u * w + 4u);
                sx += a0 + a1;
                dot.x = moeg_q4_dot8_h2(gw0[w], a0, a1, dot.x);
                dot.y = moeg_q4_dot8_h2(uw0[w], a0, a1, dot.y);
                dot.z = moeg_q4_dot8_h2(gw1[w], a0, a1, dot.z);
                dot.w = moeg_q4_dot8_h2(uw1[w], a0, a1, dot.w);
            }
            const float sum_x = (sx.x + sx.y) + (sx.z + sx.w);
            total.x = fma(dot.x, sc_g0, fma(sum_x, bi_g0, total.x));
            total.y = fma(dot.y, sc_u0, fma(sum_x, bi_u0, total.y));
            total.z = fma(dot.z, sc_g1, fma(sum_x, bi_g1, total.z));
            total.w = fma(dot.w, sc_u1, fma(sum_x, bi_u1, total.w));
            k_off += 512u;
            rem_k -= 512u;
        }
        if (rem_k > 0u) {
            const uint chunks8 = rem_k >> 3u;
            for (uint c8 = lane; c8 < chunks8; c8 += 32u) {
                const ulong w_off = ulong(k_off >> 3u) + ulong(c8);
                const ulong g_off = ulong(k_off >> 6u) + ulong(c8 >> 3u);
                device const float* x_ptr = x_row + ulong(k_off) + ulong(c8 * 8u);
                const float4 a0 = *reinterpret_cast<device const float4*>(x_ptr);
                const float4 a1 = *reinterpret_cast<device const float4*>(x_ptr + 4u);
                const float4 sx4 = a0 + a1;
                const float sum_x = (sx4.x + sx4.y) + (sx4.z + sx4.w);
                total.x = fma(moeg_q4_dot8_h2(wg0[w_off], a0, a1, 0.0f), moeg_bf16_to_f32(sg0[g_off]),
                              fma(sum_x, moeg_bf16_to_f32(bg0[g_off]), total.x));
                total.y = fma(moeg_q4_dot8_h2(wu0[w_off], a0, a1, 0.0f), moeg_bf16_to_f32(su0[g_off]),
                              fma(sum_x, moeg_bf16_to_f32(bu0[g_off]), total.y));
                total.z = fma(moeg_q4_dot8_h2(wg1[w_off], a0, a1, 0.0f), moeg_bf16_to_f32(sg1[g_off]),
                              fma(sum_x, moeg_bf16_to_f32(bg1[g_off]), total.z));
                total.w = fma(moeg_q4_dot8_h2(wu1[w_off], a0, a1, 0.0f), moeg_bf16_to_f32(su1[g_off]),
                              fma(sum_x, moeg_bf16_to_f32(bu1[g_off]), total.w));
            }
        }

        const float4 sums = simd_sum(total);
        if (lane == 0u) {
            const ulong dst_base = ulong(tok_start) * ulong(p.intermediate_size);
            inter_out[dst_base + ulong(col0)] =
                moeg_eval_pair(sums.x, sums.y, p.act_kind, p.gate_softcap, p.up_softcap);
            if (has_col1) {
                inter_out[dst_base + ulong(col1)] =
                    moeg_eval_pair(sums.z, sums.w, p.act_kind, p.gate_softcap, p.up_softcap);
            }
        }
        return;
    }

    if constexpr (MAX_T > 1u) {
        if (tok_cnt == 2u) {
            device const float* x0_row = x + ulong(grouped_tokens[tok_start]) * ulong(d);
            device const float* x1_row = x + ulong(grouped_tokens[tok_start + 1u]) * ulong(d);
            float4 tot0 = float4(0.0f);
            float4 tot1 = float4(0.0f);

            for (uint step = 0u; step < steps1024; ++step) {
                const ulong w_off = ulong(step) * 128ul + ulong(4u * lane);
                const ulong g_off = ulong(step) * 16ul + ulong(lane >> 1u);
                const uint4 gw0 = uint4(*reinterpret_cast<device const packed_uint4*>(wg0 + w_off));
                const uint4 uw0 = uint4(*reinterpret_cast<device const packed_uint4*>(wu0 + w_off));
                const uint4 gw1 = uint4(*reinterpret_cast<device const packed_uint4*>(wg1 + w_off));
                const uint4 uw1 = uint4(*reinterpret_cast<device const packed_uint4*>(wu1 + w_off));
                const float sc_g0 = moeg_bf16_to_f32(sg0[g_off]);
                const float bi_g0 = moeg_bf16_to_f32(bg0[g_off]);
                const float sc_u0 = moeg_bf16_to_f32(su0[g_off]);
                const float bi_u0 = moeg_bf16_to_f32(bu0[g_off]);
                const float sc_g1 = moeg_bf16_to_f32(sg1[g_off]);
                const float bi_g1 = moeg_bf16_to_f32(bg1[g_off]);
                const float sc_u1 = moeg_bf16_to_f32(su1[g_off]);
                const float bi_u1 = moeg_bf16_to_f32(bu1[g_off]);

                const ulong x_off = ulong(step) * 1024ul + ulong(32u * lane);
                device const float* xp0 = x0_row + x_off;
                device const float* xp1 = x1_row + x_off;
                float4 d0 = float4(0.0f), d1 = float4(0.0f);
                float4 sx0 = float4(0.0f), sx1 = float4(0.0f);
                #pragma unroll
                for (uint w = 0u; w < 4u; ++w) {
                    const float4 a0 = *reinterpret_cast<device const float4*>(xp0 + 8u * w);
                    const float4 a1 = *reinterpret_cast<device const float4*>(xp0 + 8u * w + 4u);
                    sx0 += a0 + a1;
                    d0.x = moeg_q4_dot8_h2(gw0[w], a0, a1, d0.x);
                    d0.y = moeg_q4_dot8_h2(uw0[w], a0, a1, d0.y);
                    d0.z = moeg_q4_dot8_h2(gw1[w], a0, a1, d0.z);
                    d0.w = moeg_q4_dot8_h2(uw1[w], a0, a1, d0.w);

                    const float4 b0 = *reinterpret_cast<device const float4*>(xp1 + 8u * w);
                    const float4 b1 = *reinterpret_cast<device const float4*>(xp1 + 8u * w + 4u);
                    sx1 += b0 + b1;
                    d1.x = moeg_q4_dot8_h2(gw0[w], b0, b1, d1.x);
                    d1.y = moeg_q4_dot8_h2(uw0[w], b0, b1, d1.y);
                    d1.z = moeg_q4_dot8_h2(gw1[w], b0, b1, d1.z);
                    d1.w = moeg_q4_dot8_h2(uw1[w], b0, b1, d1.w);
                }
                const float sum_x0 = (sx0.x + sx0.y) + (sx0.z + sx0.w);
                tot0.x = fma(d0.x, sc_g0, fma(sum_x0, bi_g0, tot0.x));
                tot0.y = fma(d0.y, sc_u0, fma(sum_x0, bi_u0, tot0.y));
                tot0.z = fma(d0.z, sc_g1, fma(sum_x0, bi_g1, tot0.z));
                tot0.w = fma(d0.w, sc_u1, fma(sum_x0, bi_u1, tot0.w));
                const float sum_x1 = (sx1.x + sx1.y) + (sx1.z + sx1.w);
                tot1.x = fma(d1.x, sc_g0, fma(sum_x1, bi_g0, tot1.x));
                tot1.y = fma(d1.y, sc_u0, fma(sum_x1, bi_u0, tot1.y));
                tot1.z = fma(d1.z, sc_g1, fma(sum_x1, bi_g1, tot1.z));
                tot1.w = fma(d1.w, sc_u1, fma(sum_x1, bi_u1, tot1.w));
            }

            const uint k_off = steps1024 * 1024u;
            const uint rem_k = d - k_off;
            if (rem_k > 0u) {
                const uint chunks8 = rem_k >> 3u;
                for (uint c8 = lane; c8 < chunks8; c8 += 32u) {
                    const ulong w_off = ulong(k_off >> 3u) + ulong(c8);
                    const ulong g_off = ulong(k_off >> 6u) + ulong(c8 >> 3u);
                    const uint wgw0 = wg0[w_off], wuw0 = wu0[w_off];
                    const uint wgw1 = wg1[w_off], wuw1 = wu1[w_off];
                    const float sc_g0 = moeg_bf16_to_f32(sg0[g_off]), bi_g0 = moeg_bf16_to_f32(bg0[g_off]);
                    const float sc_u0 = moeg_bf16_to_f32(su0[g_off]), bi_u0 = moeg_bf16_to_f32(bu0[g_off]);
                    const float sc_g1 = moeg_bf16_to_f32(sg1[g_off]), bi_g1 = moeg_bf16_to_f32(bg1[g_off]);
                    const float sc_u1 = moeg_bf16_to_f32(su1[g_off]), bi_u1 = moeg_bf16_to_f32(bu1[g_off]);

                    const ulong x_off = ulong(k_off) + ulong(c8 * 8u);
                    const float4 a0 = *reinterpret_cast<device const float4*>(x0_row + x_off);
                    const float4 a1 = *reinterpret_cast<device const float4*>(x0_row + x_off + 4u);
                    const float4 sx0 = a0 + a1;
                    const float sum_x0 = (sx0.x + sx0.y) + (sx0.z + sx0.w);
                    tot0.x = fma(moeg_q4_dot8_h2(wgw0, a0, a1, 0.0f), sc_g0, fma(sum_x0, bi_g0, tot0.x));
                    tot0.y = fma(moeg_q4_dot8_h2(wuw0, a0, a1, 0.0f), sc_u0, fma(sum_x0, bi_u0, tot0.y));
                    tot0.z = fma(moeg_q4_dot8_h2(wgw1, a0, a1, 0.0f), sc_g1, fma(sum_x0, bi_g1, tot0.z));
                    tot0.w = fma(moeg_q4_dot8_h2(wuw1, a0, a1, 0.0f), sc_u1, fma(sum_x0, bi_u1, tot0.w));

                    const float4 b0 = *reinterpret_cast<device const float4*>(x1_row + x_off);
                    const float4 b1 = *reinterpret_cast<device const float4*>(x1_row + x_off + 4u);
                    const float4 sx1 = b0 + b1;
                    const float sum_x1 = (sx1.x + sx1.y) + (sx1.z + sx1.w);
                    tot1.x = fma(moeg_q4_dot8_h2(wgw0, b0, b1, 0.0f), sc_g0, fma(sum_x1, bi_g0, tot1.x));
                    tot1.y = fma(moeg_q4_dot8_h2(wuw0, b0, b1, 0.0f), sc_u0, fma(sum_x1, bi_u0, tot1.y));
                    tot1.z = fma(moeg_q4_dot8_h2(wgw1, b0, b1, 0.0f), sc_g1, fma(sum_x1, bi_g1, tot1.z));
                    tot1.w = fma(moeg_q4_dot8_h2(wuw1, b0, b1, 0.0f), sc_u1, fma(sum_x1, bi_u1, tot1.w));
                }
            }

            const float4 s0 = simd_sum(tot0);
            const float4 s1 = simd_sum(tot1);
            if (lane == 0u) {
                const ulong dst0 = ulong(tok_start) * ulong(p.intermediate_size);
                const ulong dst1 = ulong(tok_start + 1u) * ulong(p.intermediate_size);
                inter_out[dst0 + ulong(col0)] = moeg_eval_pair(s0.x, s0.y, p.act_kind, p.gate_softcap, p.up_softcap);
                inter_out[dst1 + ulong(col0)] = moeg_eval_pair(s1.x, s1.y, p.act_kind, p.gate_softcap, p.up_softcap);
                if (has_col1) {
                    inter_out[dst0 + ulong(col1)] = moeg_eval_pair(s0.z, s0.w, p.act_kind, p.gate_softcap, p.up_softcap);
                    inter_out[dst1 + ulong(col1)] = moeg_eval_pair(s1.z, s1.w, p.act_kind, p.gate_softcap, p.up_softcap);
                }
            }
            return;
        }

        if constexpr (MAX_T == 8u) {
            const uint tok0 = grouped_tokens[tok_start + 0u];
            const uint tok1 = grouped_tokens[tok_start + 1u];
            const uint tok2 = grouped_tokens[tok_start + 2u];
            const uint tok3 = (3u < tok_cnt) ? grouped_tokens[tok_start + 3u] : 0u;
            const uint tok4 = (4u < tok_cnt) ? grouped_tokens[tok_start + 4u] : 0u;
            const uint tok5 = (5u < tok_cnt) ? grouped_tokens[tok_start + 5u] : 0u;
            const uint tok6 = (6u < tok_cnt) ? grouped_tokens[tok_start + 6u] : 0u;
            const uint tok7 = (7u < tok_cnt) ? grouped_tokens[tok_start + 7u] : 0u;
            float4 tot0 = float4(0.0f), tot1 = float4(0.0f), tot2 = float4(0.0f), tot3 = float4(0.0f);
            float4 tot4 = float4(0.0f), tot5 = float4(0.0f), tot6 = float4(0.0f), tot7 = float4(0.0f);

            for (uint step = 0u; step < steps1024; ++step) {
                const ulong w_off = ulong(step) * 128ul + ulong(4u * lane);
                const ulong g_off = ulong(step) * 16ul + ulong(lane >> 1u);
                const uint4 gw0 = uint4(*reinterpret_cast<device const packed_uint4*>(wg0 + w_off));
                const uint4 uw0 = uint4(*reinterpret_cast<device const packed_uint4*>(wu0 + w_off));
                const uint4 gw1 = uint4(*reinterpret_cast<device const packed_uint4*>(wg1 + w_off));
                const uint4 uw1 = uint4(*reinterpret_cast<device const packed_uint4*>(wu1 + w_off));
                const float sc_g0 = moeg_bf16_to_f32(sg0[g_off]), bi_g0 = moeg_bf16_to_f32(bg0[g_off]);
                const float sc_u0 = moeg_bf16_to_f32(su0[g_off]), bi_u0 = moeg_bf16_to_f32(bu0[g_off]);
                const float sc_g1 = moeg_bf16_to_f32(sg1[g_off]), bi_g1 = moeg_bf16_to_f32(bg1[g_off]);
                const float sc_u1 = moeg_bf16_to_f32(su1[g_off]), bi_u1 = moeg_bf16_to_f32(bu1[g_off]);
                const ulong x_off = ulong(step) * 1024ul + ulong(32u * lane);

                #define MOEG_SPLIT_P4_ACCUM_TOK(IDX, TOK, TOT) \
                    if ((IDX) < tok_cnt) { \
                        device const float* xp = x + ulong(TOK) * ulong(d) + x_off; \
                        float4 dt = float4(0.0f); \
                        float4 sx = float4(0.0f); \
                        for (uint w = 0u; w < 4u; ++w) { \
                            const float4 a0 = *reinterpret_cast<device const float4*>(xp + 8u * w); \
                            const float4 a1 = *reinterpret_cast<device const float4*>(xp + 8u * w + 4u); \
                            sx += a0 + a1; \
                            dt.x = moeg_q4_dot8_h2(gw0[w], a0, a1, dt.x); \
                            dt.y = moeg_q4_dot8_h2(uw0[w], a0, a1, dt.y); \
                            dt.z = moeg_q4_dot8_h2(gw1[w], a0, a1, dt.z); \
                            dt.w = moeg_q4_dot8_h2(uw1[w], a0, a1, dt.w); \
                        } \
                        const float sum_x = (sx.x + sx.y) + (sx.z + sx.w); \
                        (TOT).x = fma(dt.x, sc_g0, fma(sum_x, bi_g0, (TOT).x)); \
                        (TOT).y = fma(dt.y, sc_u0, fma(sum_x, bi_u0, (TOT).y)); \
                        (TOT).z = fma(dt.z, sc_g1, fma(sum_x, bi_g1, (TOT).z)); \
                        (TOT).w = fma(dt.w, sc_u1, fma(sum_x, bi_u1, (TOT).w)); \
                    }
                MOEG_SPLIT_P4_ACCUM_TOK(0u, tok0, tot0)
                MOEG_SPLIT_P4_ACCUM_TOK(1u, tok1, tot1)
                MOEG_SPLIT_P4_ACCUM_TOK(2u, tok2, tot2)
                MOEG_SPLIT_P4_ACCUM_TOK(3u, tok3, tot3)
                MOEG_SPLIT_P4_ACCUM_TOK(4u, tok4, tot4)
                MOEG_SPLIT_P4_ACCUM_TOK(5u, tok5, tot5)
                MOEG_SPLIT_P4_ACCUM_TOK(6u, tok6, tot6)
                MOEG_SPLIT_P4_ACCUM_TOK(7u, tok7, tot7)
                #undef MOEG_SPLIT_P4_ACCUM_TOK
            }

            const uint k_off = steps1024 * 1024u;
            const uint rem_k = d - k_off;
            if (rem_k > 0u) {
                const uint chunks8 = rem_k >> 3u;
                for (uint c8 = lane; c8 < chunks8; c8 += 32u) {
                    const ulong w_off = ulong(k_off >> 3u) + ulong(c8);
                    const ulong g_off = ulong(k_off >> 6u) + ulong(c8 >> 3u);
                    const uint wgw0 = wg0[w_off], wuw0 = wu0[w_off];
                    const uint wgw1 = wg1[w_off], wuw1 = wu1[w_off];
                    const float sc_g0 = moeg_bf16_to_f32(sg0[g_off]), bi_g0 = moeg_bf16_to_f32(bg0[g_off]);
                    const float sc_u0 = moeg_bf16_to_f32(su0[g_off]), bi_u0 = moeg_bf16_to_f32(bu0[g_off]);
                    const float sc_g1 = moeg_bf16_to_f32(sg1[g_off]), bi_g1 = moeg_bf16_to_f32(bg1[g_off]);
                    const float sc_u1 = moeg_bf16_to_f32(su1[g_off]), bi_u1 = moeg_bf16_to_f32(bu1[g_off]);
                    const ulong x_off = ulong(k_off) + ulong(c8 * 8u);

                    #define MOEG_SPLIT_P4_REM_TOK(IDX, TOK, TOT) \
                        if ((IDX) < tok_cnt) { \
                            device const float* xp = x + ulong(TOK) * ulong(d) + x_off; \
                            const float4 a0 = *reinterpret_cast<device const float4*>(xp); \
                            const float4 a1 = *reinterpret_cast<device const float4*>(xp + 4u); \
                            const float4 sx = a0 + a1; \
                            const float sum_x = (sx.x + sx.y) + (sx.z + sx.w); \
                            (TOT).x = fma(moeg_q4_dot8_h2(wgw0, a0, a1, 0.0f), sc_g0, fma(sum_x, bi_g0, (TOT).x)); \
                            (TOT).y = fma(moeg_q4_dot8_h2(wuw0, a0, a1, 0.0f), sc_u0, fma(sum_x, bi_u0, (TOT).y)); \
                            (TOT).z = fma(moeg_q4_dot8_h2(wgw1, a0, a1, 0.0f), sc_g1, fma(sum_x, bi_g1, (TOT).z)); \
                            (TOT).w = fma(moeg_q4_dot8_h2(wuw1, a0, a1, 0.0f), sc_u1, fma(sum_x, bi_u1, (TOT).w)); \
                        }
                    MOEG_SPLIT_P4_REM_TOK(0u, tok0, tot0)
                    MOEG_SPLIT_P4_REM_TOK(1u, tok1, tot1)
                    MOEG_SPLIT_P4_REM_TOK(2u, tok2, tot2)
                    MOEG_SPLIT_P4_REM_TOK(3u, tok3, tot3)
                    MOEG_SPLIT_P4_REM_TOK(4u, tok4, tot4)
                    MOEG_SPLIT_P4_REM_TOK(5u, tok5, tot5)
                    MOEG_SPLIT_P4_REM_TOK(6u, tok6, tot6)
                    MOEG_SPLIT_P4_REM_TOK(7u, tok7, tot7)
                    #undef MOEG_SPLIT_P4_REM_TOK
                }
            }

            #define MOEG_SPLIT_P4_STORE_TOK(IDX, TOT) \
                if ((IDX) < tok_cnt) { \
                    const float4 s = simd_sum(TOT); \
                    if (lane == 0u) { \
                        const ulong dst = ulong(tok_start + (IDX)) * ulong(p.intermediate_size); \
                        inter_out[dst + ulong(col0)] = moeg_eval_pair(s.x, s.y, p.act_kind, p.gate_softcap, p.up_softcap); \
                        if (has_col1) { \
                            inter_out[dst + ulong(col1)] = moeg_eval_pair(s.z, s.w, p.act_kind, p.gate_softcap, p.up_softcap); \
                        } \
                    } \
                }
            MOEG_SPLIT_P4_STORE_TOK(0u, tot0)
            MOEG_SPLIT_P4_STORE_TOK(1u, tot1)
            MOEG_SPLIT_P4_STORE_TOK(2u, tot2)
            MOEG_SPLIT_P4_STORE_TOK(3u, tot3)
            MOEG_SPLIT_P4_STORE_TOK(4u, tot4)
            MOEG_SPLIT_P4_STORE_TOK(5u, tot5)
            MOEG_SPLIT_P4_STORE_TOK(6u, tot6)
            MOEG_SPLIT_P4_STORE_TOK(7u, tot7)
            #undef MOEG_SPLIT_P4_STORE_TOK
            return;
        }

        uint toks[MAX_T];
        #pragma unroll
        for (uint t = 0u; t < MAX_T; ++t) {
            toks[t] = (t < tok_cnt) ? grouped_tokens[tok_start + t] : 0u;
        }
        float4 tot[MAX_T];
        #pragma unroll
        for (uint t = 0u; t < MAX_T; ++t) {
            tot[t] = float4(0.0f);
        }

        for (uint step = 0u; step < steps1024; ++step) {
            const ulong w_off = ulong(step) * 128ul + ulong(4u * lane);
            const ulong g_off = ulong(step) * 16ul + ulong(lane >> 1u);
            const uint4 gw0 = uint4(*reinterpret_cast<device const packed_uint4*>(wg0 + w_off));
            const uint4 uw0 = uint4(*reinterpret_cast<device const packed_uint4*>(wu0 + w_off));
            const uint4 gw1 = uint4(*reinterpret_cast<device const packed_uint4*>(wg1 + w_off));
            const uint4 uw1 = uint4(*reinterpret_cast<device const packed_uint4*>(wu1 + w_off));
            const float sc_g0 = moeg_bf16_to_f32(sg0[g_off]), bi_g0 = moeg_bf16_to_f32(bg0[g_off]);
            const float sc_u0 = moeg_bf16_to_f32(su0[g_off]), bi_u0 = moeg_bf16_to_f32(bu0[g_off]);
            const float sc_g1 = moeg_bf16_to_f32(sg1[g_off]), bi_g1 = moeg_bf16_to_f32(bg1[g_off]);
            const float sc_u1 = moeg_bf16_to_f32(su1[g_off]), bi_u1 = moeg_bf16_to_f32(bu1[g_off]);
            const ulong x_off = ulong(step) * 1024ul + ulong(32u * lane);

            #pragma unroll
            for (uint t = 0u; t < MAX_T; ++t) {
                if (t < tok_cnt) {
                    device const float* xp = x + ulong(toks[t]) * ulong(d) + x_off;
                    float4 dt = float4(0.0f);
                    float4 sx = float4(0.0f);
                    #pragma unroll
                    for (uint w = 0u; w < 4u; ++w) {
                        const float4 a0 = *reinterpret_cast<device const float4*>(xp + 8u * w);
                        const float4 a1 = *reinterpret_cast<device const float4*>(xp + 8u * w + 4u);
                        sx += a0 + a1;
                        dt.x = moeg_q4_dot8_h2(gw0[w], a0, a1, dt.x);
                        dt.y = moeg_q4_dot8_h2(uw0[w], a0, a1, dt.y);
                        dt.z = moeg_q4_dot8_h2(gw1[w], a0, a1, dt.z);
                        dt.w = moeg_q4_dot8_h2(uw1[w], a0, a1, dt.w);
                    }
                    const float sum_x = (sx.x + sx.y) + (sx.z + sx.w);
                    tot[t].x = fma(dt.x, sc_g0, fma(sum_x, bi_g0, tot[t].x));
                    tot[t].y = fma(dt.y, sc_u0, fma(sum_x, bi_u0, tot[t].y));
                    tot[t].z = fma(dt.z, sc_g1, fma(sum_x, bi_g1, tot[t].z));
                    tot[t].w = fma(dt.w, sc_u1, fma(sum_x, bi_u1, tot[t].w));
                }
            }
        }

        const uint k_off = steps1024 * 1024u;
        const uint rem_k = d - k_off;
        if (rem_k > 0u) {
            const uint chunks8 = rem_k >> 3u;
            for (uint c8 = lane; c8 < chunks8; c8 += 32u) {
                const ulong w_off = ulong(k_off >> 3u) + ulong(c8);
                const ulong g_off = ulong(k_off >> 6u) + ulong(c8 >> 3u);
                const uint wgw0 = wg0[w_off], wuw0 = wu0[w_off];
                const uint wgw1 = wg1[w_off], wuw1 = wu1[w_off];
                const float sc_g0 = moeg_bf16_to_f32(sg0[g_off]), bi_g0 = moeg_bf16_to_f32(bg0[g_off]);
                const float sc_u0 = moeg_bf16_to_f32(su0[g_off]), bi_u0 = moeg_bf16_to_f32(bu0[g_off]);
                const float sc_g1 = moeg_bf16_to_f32(sg1[g_off]), bi_g1 = moeg_bf16_to_f32(bg1[g_off]);
                const float sc_u1 = moeg_bf16_to_f32(su1[g_off]), bi_u1 = moeg_bf16_to_f32(bu1[g_off]);
                const ulong x_off = ulong(k_off) + ulong(c8 * 8u);

                #pragma unroll
                for (uint t = 0u; t < MAX_T; ++t) {
                    if (t < tok_cnt) {
                        device const float* xp = x + ulong(toks[t]) * ulong(d) + x_off;
                        const float4 a0 = *reinterpret_cast<device const float4*>(xp);
                        const float4 a1 = *reinterpret_cast<device const float4*>(xp + 4u);
                        const float4 sx = a0 + a1;
                        const float sum_x = (sx.x + sx.y) + (sx.z + sx.w);
                        tot[t].x = fma(moeg_q4_dot8_h2(wgw0, a0, a1, 0.0f), sc_g0, fma(sum_x, bi_g0, tot[t].x));
                        tot[t].y = fma(moeg_q4_dot8_h2(wuw0, a0, a1, 0.0f), sc_u0, fma(sum_x, bi_u0, tot[t].y));
                        tot[t].z = fma(moeg_q4_dot8_h2(wgw1, a0, a1, 0.0f), sc_g1, fma(sum_x, bi_g1, tot[t].z));
                        tot[t].w = fma(moeg_q4_dot8_h2(wuw1, a0, a1, 0.0f), sc_u1, fma(sum_x, bi_u1, tot[t].w));
                    }
                }
            }
        }

        #pragma unroll
        for (uint t = 0u; t < MAX_T; ++t) {
            if (t < tok_cnt) {
                const float4 s = simd_sum(tot[t]);
                if (lane == 0u) {
                    const ulong dst = ulong(tok_start + t) * ulong(p.intermediate_size);
                    inter_out[dst + ulong(col0)] =
                        moeg_eval_pair(s.x, s.y, p.act_kind, p.gate_softcap, p.up_softcap);
                    if (has_col1) {
                        inter_out[dst + ulong(col1)] =
                            moeg_eval_pair(s.z, s.w, p.act_kind, p.gate_softcap, p.up_softcap);
                    }
                }
            }
        }
    }
}

kernel void moe_gemv_split_gate_up_situ_q4_p4_r1(device const float* x [[buffer(0)]],
                                                 device const uint* gate_packed [[buffer(1)]],
                                                 device const ushort* gate_scales [[buffer(2)]],
                                                 device const ushort* gate_biases [[buffer(3)]],
                                                 device const uint* up_packed [[buffer(4)]],
                                                 device const ushort* up_scales [[buffer(5)]],
                                                 device const ushort* up_biases [[buffer(6)]],
                                                 device const uint* active_experts [[buffer(7)]],
                                                 device const uint* expert_offsets [[buffer(8)]],
                                                 device const uint* grouped_tokens [[buffer(9)]],
                                                 device float* inter_out [[buffer(10)]],
                                                 constant MoeExecParams& p [[buffer(11)]],
                                                 uint2 group [[threadgroup_position_in_grid]],
                                                 uint tid [[thread_index_in_threadgroup]]) {
    moeg_gemv_split_gate_up_situ_q4_p4_impl<1u>(
        x, gate_packed, gate_scales, gate_biases, up_packed, up_scales, up_biases,
        active_experts, expert_offsets, grouped_tokens, inter_out, p, group, tid,
        nullptr, nullptr
    );
}

kernel void moe_gemv_split_gate_up_situ_q4_p4_r8(device const float* x [[buffer(0)]],
                                                 device const uint* gate_packed [[buffer(1)]],
                                                 device const ushort* gate_scales [[buffer(2)]],
                                                 device const ushort* gate_biases [[buffer(3)]],
                                                 device const uint* up_packed [[buffer(4)]],
                                                 device const ushort* up_scales [[buffer(5)]],
                                                 device const ushort* up_biases [[buffer(6)]],
                                                 device const uint* active_experts [[buffer(7)]],
                                                 device const uint* expert_offsets [[buffer(8)]],
                                                 device const uint* grouped_tokens [[buffer(9)]],
                                                 device float* inter_out [[buffer(10)]],
                                                 constant MoeExecParams& p [[buffer(11)]],
                                                 uint2 group [[threadgroup_position_in_grid]],
                                                 uint tid [[thread_index_in_threadgroup]]) {
    alignas(16) threadgroup float x_tile[512];
    threadgroup float x_sum32[16];
    moeg_gemv_split_gate_up_situ_q4_p4_impl<8u>(
        x, gate_packed, gate_scales, gate_biases, up_packed, up_scales, up_biases,
        active_experts, expert_offsets, grouped_tokens, inter_out, p, group, tid,
        x_tile, x_sum32
    );
}

MOEG_INLINE float2 moeg_q4_fold32_pair_h2(uint4 w0,
                                          uint4 w1,
                                          device const float4* xv,
                                          float sc0,
                                          float bi0,
                                          float sc1,
                                          float bi1,
                                          float2 acc) {
    float d0 = 0.0f;
    float d1 = 0.0f;
    float4 sx = float4(0.0f);
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        const float4 a0 = xv[2u * i];
        const float4 a1 = xv[2u * i + 1u];
        sx += a0 + a1;
        d0 = moeg_q4_dot8_h2(w0[i], a0, a1, d0);
        d1 = moeg_q4_dot8_h2(w1[i], a0, a1, d1);
    }
    const float sum_x = (sx.x + sx.y) + (sx.z + sx.w);
    return float2(fma(d0, sc0, fma(sum_x, bi0, acc.x)),
                  fma(d1, sc1, fma(sum_x, bi1, acc.y)));
}

template <uint MAX_T, bool ALIGN16>
MOEG_INLINE void moeg_gemv_w2_q4_qw_p4_bf16_impl(device const float* inter_in,
                                                 device const uint* packed,
                                                 device const ushort* scales,
                                                 device const ushort* biases,
                                                 device const uint* active_experts,
                                                 device const uint* expert_offsets,
                                                 device const float* grouped_weights,
                                                 device ushort* expert_y_bf16,
                                                 constant MoeExecParams& p,
                                                 uint2 group,
                                                 uint tid) {
    constexpr uint LANES_PER_COL = 8u;
    constexpr uint COLS_PER_TG = 128u / LANES_PER_COL;

    const uint col_local = tid >> 3u;
    const uint sub = tid & (LANES_PER_COL - 1u);
    const uint d_col = group.x * COLS_PER_TG + col_local;
    if (d_col >= p.hidden_size) {
        return;
    }

    const uint active_idx = group.y;
    const uint eid = active_experts[active_idx];
    const uint tok_start = expert_offsets[active_idx];
    const uint tok_end = expert_offsets[active_idx + 1u];
    const uint tok_cnt = min(tok_end - tok_start, MAX_T);
    if (tok_cnt == 0u) {
        return;
    }

    const uint in_f = p.intermediate_size;
    const uint groups_per_row = in_f >> 6u;
    const ulong words_per_row = ulong(groups_per_row) * 8ul;
    const ulong row_idx = ulong(eid) * ulong(p.hidden_size) + ulong(d_col);

    device const uint* w_ptr = packed + row_idx * words_per_row;
    device const ushort* s_ptr = scales + row_idx * ulong(groups_per_row);
    device const ushort* b_ptr = biases + row_idx * ulong(groups_per_row);
    const uint chunks32 = in_f >> 5u;

    if (tok_cnt == 1u) {
        device const float* x0_row = inter_in + ulong(tok_start) * ulong(in_f);
        float a0 = 0.0f;
        for (uint c32 = sub; c32 < chunks32; c32 += LANES_PER_COL) {
            const uint g = c32 >> 1u;
            const uint4 w = moeg_load_u32x4(w_ptr, ulong(c32) * 4ul, ALIGN16);
            const float sc = moeg_bf16_to_f32(s_ptr[g]);
            const float bi = moeg_bf16_to_f32(b_ptr[g]);
            device const float4* xv = reinterpret_cast<device const float4*>(x0_row + ulong(c32 * 32u));
            a0 = moeg_q4_fold32_h2(w, xv, sc, bi, a0);
        }
        #pragma unroll
        for (ushort mask = LANES_PER_COL >> 1u; mask >= 1u; mask >>= 1u) {
            a0 += simd_shuffle_xor(a0, mask);
        }
        if (sub == 0u) {
            expert_y_bf16[ulong(tok_start) * ulong(p.hidden_size) + ulong(d_col)] =
                moeg_f32_to_bf16(a0 * grouped_weights[tok_start]);
        }
        return;
    }

    if constexpr (MAX_T > 1u) {
        if (tok_cnt == 2u) {
            device const float* x0_row = inter_in + ulong(tok_start) * ulong(in_f);
            device const float* x1_row = inter_in + ulong(tok_start + 1u) * ulong(in_f);
            float a0 = 0.0f, a1 = 0.0f;
            for (uint c32 = sub; c32 < chunks32; c32 += LANES_PER_COL) {
                const uint g = c32 >> 1u;
                const uint4 w = moeg_load_u32x4(w_ptr, ulong(c32) * 4ul, ALIGN16);
                const float sc = moeg_bf16_to_f32(s_ptr[g]);
                const float bi = moeg_bf16_to_f32(b_ptr[g]);
                const ulong x_off = ulong(c32 * 32u);
                a0 = moeg_q4_fold32_h2(w, reinterpret_cast<device const float4*>(x0_row + x_off), sc, bi, a0);
                a1 = moeg_q4_fold32_h2(w, reinterpret_cast<device const float4*>(x1_row + x_off), sc, bi, a1);
            }
            #pragma unroll
            for (ushort mask = LANES_PER_COL >> 1u; mask >= 1u; mask >>= 1u) {
                a0 += simd_shuffle_xor(a0, mask);
                a1 += simd_shuffle_xor(a1, mask);
            }
            if (sub == 0u) {
                expert_y_bf16[ulong(tok_start) * ulong(p.hidden_size) + ulong(d_col)] =
                    moeg_f32_to_bf16(a0 * grouped_weights[tok_start]);
                expert_y_bf16[ulong(tok_start + 1u) * ulong(p.hidden_size) + ulong(d_col)] =
                    moeg_f32_to_bf16(a1 * grouped_weights[tok_start + 1u]);
            }
            return;
        }

        if constexpr (MAX_T == 8u) {
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
            for (uint c32 = sub; c32 < chunks32; c32 += LANES_PER_COL) {
                const uint g = c32 >> 1u;
                const uint4 w = moeg_load_u32x4(w_ptr, ulong(c32) * 4ul, ALIGN16);
                const float sc = moeg_bf16_to_f32(s_ptr[g]);
                const float bi = moeg_bf16_to_f32(b_ptr[g]);
                const ulong x_off = ulong(c32 * 32u);
                acc0 = moeg_q4_fold32_h2(w, reinterpret_cast<device const float4*>(inter_in + ulong(tok_start + 0u) * ulong(in_f) + x_off), sc, bi, acc0);
                acc1 = moeg_q4_fold32_h2(w, reinterpret_cast<device const float4*>(inter_in + ulong(tok_start + 1u) * ulong(in_f) + x_off), sc, bi, acc1);
                acc2 = moeg_q4_fold32_h2(w, reinterpret_cast<device const float4*>(inter_in + ulong(tok_start + 2u) * ulong(in_f) + x_off), sc, bi, acc2);
                if (3u < tok_cnt) acc3 = moeg_q4_fold32_h2(w, reinterpret_cast<device const float4*>(inter_in + ulong(tok_start + 3u) * ulong(in_f) + x_off), sc, bi, acc3);
                if (4u < tok_cnt) acc4 = moeg_q4_fold32_h2(w, reinterpret_cast<device const float4*>(inter_in + ulong(tok_start + 4u) * ulong(in_f) + x_off), sc, bi, acc4);
                if (5u < tok_cnt) acc5 = moeg_q4_fold32_h2(w, reinterpret_cast<device const float4*>(inter_in + ulong(tok_start + 5u) * ulong(in_f) + x_off), sc, bi, acc5);
                if (6u < tok_cnt) acc6 = moeg_q4_fold32_h2(w, reinterpret_cast<device const float4*>(inter_in + ulong(tok_start + 6u) * ulong(in_f) + x_off), sc, bi, acc6);
                if (7u < tok_cnt) acc7 = moeg_q4_fold32_h2(w, reinterpret_cast<device const float4*>(inter_in + ulong(tok_start + 7u) * ulong(in_f) + x_off), sc, bi, acc7);
            }
            #define MOEG_W2_QW_STORE_TOK(IDX, ACC) \
                if ((IDX) < tok_cnt) { \
                    float v = (ACC); \
                    v += simd_shuffle_xor(v, 4u); \
                    v += simd_shuffle_xor(v, 2u); \
                    v += simd_shuffle_xor(v, 1u); \
                    if (sub == 0u) { \
                        const uint gp = tok_start + (IDX); \
                        expert_y_bf16[ulong(gp) * ulong(p.hidden_size) + ulong(d_col)] = \
                            moeg_f32_to_bf16(v * grouped_weights[gp]); \
                    } \
                }
            MOEG_W2_QW_STORE_TOK(0u, acc0)
            MOEG_W2_QW_STORE_TOK(1u, acc1)
            MOEG_W2_QW_STORE_TOK(2u, acc2)
            MOEG_W2_QW_STORE_TOK(3u, acc3)
            MOEG_W2_QW_STORE_TOK(4u, acc4)
            MOEG_W2_QW_STORE_TOK(5u, acc5)
            MOEG_W2_QW_STORE_TOK(6u, acc6)
            MOEG_W2_QW_STORE_TOK(7u, acc7)
            #undef MOEG_W2_QW_STORE_TOK
            return;
        }
    }
}

kernel void moe_gemv_w2_q4_qw_p4_bf16_r1(device const float* inter_in [[buffer(0)]],
                                         device const uint* packed [[buffer(1)]],
                                         device const ushort* scales [[buffer(2)]],
                                         device const ushort* biases [[buffer(3)]],
                                         device const uint* active_experts [[buffer(4)]],
                                         device const uint* expert_offsets [[buffer(5)]],
                                         device const float* grouped_weights [[buffer(6)]],
                                         device ushort* expert_y_bf16 [[buffer(7)]],
                                         constant MoeExecParams& p [[buffer(8)]],
                                         uint2 group [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]]) {
    // 2 output columns per quarter-warp (`8` lanes) = `32` cols per 128-thread TG:
    // shares activation loads and `sum_x` across 2 rows, keeps 2x `packed_uint4`
    // loads in flight per lane, and emits coalesced `ushort2` BF16 stores.
    constexpr uint LANES_PER_PAIR = 8u;
    constexpr uint PAIRS_PER_TG = 128u / LANES_PER_PAIR;

    const uint pair_local = tid >> 3u;
    const uint sub = tid & (LANES_PER_PAIR - 1u);
    const uint col0 = group.x * (PAIRS_PER_TG * 2u) + pair_local * 2u;
    if (col0 >= p.hidden_size) {
        return;
    }
    const bool has_col1 = (col0 + 1u) < p.hidden_size;
    const uint col1 = has_col1 ? (col0 + 1u) : col0;

    const uint active_idx = group.y;
    const uint eid = active_experts[active_idx];
    const uint tok_start = expert_offsets[active_idx];
    const uint tok_end = expert_offsets[active_idx + 1u];
    if (tok_end <= tok_start) {
        return;
    }

    const uint in_f = p.intermediate_size;
    const uint groups_per_row = in_f >> 6u;
    const ulong words_per_row = ulong(groups_per_row) * 8ul;
    const ulong exp_base = ulong(eid) * ulong(p.hidden_size);
    const ulong row0 = exp_base + ulong(col0);
    const ulong row1 = exp_base + ulong(col1);

    device const uint* w0_ptr = packed + row0 * words_per_row;
    device const ushort* s0_ptr = scales + row0 * ulong(groups_per_row);
    device const ushort* b0_ptr = biases + row0 * ulong(groups_per_row);
    device const uint* w1_ptr = packed + row1 * words_per_row;
    device const ushort* s1_ptr = scales + row1 * ulong(groups_per_row);
    device const ushort* b1_ptr = biases + row1 * ulong(groups_per_row);

    const uint chunks32 = in_f >> 5u;
    device const float* x0_row = inter_in + ulong(tok_start) * ulong(in_f);
    float a0 = 0.0f;
    float a1 = 0.0f;
    for (uint c32 = sub; c32 < chunks32; c32 += LANES_PER_PAIR) {
        const uint g = c32 >> 1u;
        const ulong w_off = ulong(c32) * 4ul;
        const uint4 w0 = uint4(*reinterpret_cast<device const packed_uint4*>(w0_ptr + w_off));
        const uint4 w1 = uint4(*reinterpret_cast<device const packed_uint4*>(w1_ptr + w_off));
        const float sc0 = moeg_bf16_to_f32(s0_ptr[g]);
        const float bi0 = moeg_bf16_to_f32(b0_ptr[g]);
        const float sc1 = moeg_bf16_to_f32(s1_ptr[g]);
        const float bi1 = moeg_bf16_to_f32(b1_ptr[g]);
        device const float4* xv = reinterpret_cast<device const float4*>(x0_row + ulong(c32 * 32u));
        float d0 = 0.0f;
        float d1 = 0.0f;
        float4 sx = float4(0.0f);
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            const float4 x_lo = xv[2u * i];
            const float4 x_hi = xv[2u * i + 1u];
            sx += x_lo + x_hi;
            d0 = moeg_q4_dot8_h2(w0[i], x_lo, x_hi, d0);
            d1 = moeg_q4_dot8_h2(w1[i], x_lo, x_hi, d1);
        }
        const float sum_x = (sx.x + sx.y) + (sx.z + sx.w);
        a0 = fma(d0, sc0, fma(sum_x, bi0, a0));
        a1 = fma(d1, sc1, fma(sum_x, bi1, a1));
    }
    #pragma unroll
    for (ushort mask = LANES_PER_PAIR >> 1u; mask >= 1u; mask >>= 1u) {
        a0 += simd_shuffle_xor(a0, mask);
        a1 += simd_shuffle_xor(a1, mask);
    }
    if (sub == 0u) {
        const float rw = grouped_weights[tok_start];
        const ulong dst = ulong(tok_start) * ulong(p.hidden_size) + ulong(col0);
        if (has_col1) {
            *reinterpret_cast<device ushort2*>(expert_y_bf16 + dst) =
                ushort2(moeg_f32_to_bf16(a0 * rw), moeg_f32_to_bf16(a1 * rw));
        } else {
            expert_y_bf16[dst] = moeg_f32_to_bf16(a0 * rw);
        }
    }
}

kernel void moe_gemv_w2_q4_qw_p4_bf16_r8(device const float* inter_in [[buffer(0)]],
                                         device const uint* packed [[buffer(1)]],
                                         device const ushort* scales [[buffer(2)]],
                                         device const ushort* biases [[buffer(3)]],
                                         device const uint* active_experts [[buffer(4)]],
                                         device const uint* expert_offsets [[buffer(5)]],
                                         device const float* grouped_weights [[buffer(6)]],
                                         device ushort* expert_y_bf16 [[buffer(7)]],
                                         constant MoeExecParams& p [[buffer(8)]],
                                         uint2 group [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]]) {
    if ((p.flags & 4u) != 0u) {
        moeg_gemv_w2_q4_qw_p4_bf16_impl<8u, true>(
            inter_in, packed, scales, biases, active_experts, expert_offsets, grouped_weights,
            expert_y_bf16, p, group, tid
        );
    } else {
        moeg_gemv_w2_q4_qw_p4_bf16_impl<8u, false>(
            inter_in, packed, scales, biases, active_experts, expert_offsets, grouped_weights,
            expert_y_bf16, p, group, tid
        );
    }
}

// Piggybacked single-token (`M = 1`) split Q4G64 `w13` + shared expert kernel.
// Launched directly with `grid.y = top_k + 1`: `group.y < p.shared_slot` evaluates routed
// expert `active_experts[group.y]`, while `group.y == p.shared_slot` evaluates the
// same-shape shared expert into `inter_out[top_k * intermediate_size + col]`.
kernel void moe_gemv_split_gate_up_situ_q4_p4_shared_r1(device const float* x [[buffer(0)]],
                                                        device const uint* gate_packed [[buffer(1)]],
                                                        device const ushort* gate_scales [[buffer(2)]],
                                                        device const ushort* gate_biases [[buffer(3)]],
                                                        device const uint* up_packed [[buffer(4)]],
                                                        device const ushort* up_scales [[buffer(5)]],
                                                        device const ushort* up_biases [[buffer(6)]],
                                                        device const uint* active_experts [[buffer(7)]],
                                                        device const uint* expert_offsets [[buffer(8)]],
                                                        device const uint* grouped_tokens [[buffer(9)]],
                                                        device float* inter_out [[buffer(10)]],
                                                        constant MoeExecParams& p [[buffer(11)]],
                                                        device const uint* shared_gp [[buffer(12)]],
                                                        device const ushort* shared_gs [[buffer(13)]],
                                                        device const ushort* shared_gb [[buffer(14)]],
                                                        device const uint* shared_up [[buffer(15)]],
                                                        device const ushort* shared_us [[buffer(16)]],
                                                        device const ushort* shared_ub [[buffer(17)]],
                                                        uint2 group [[threadgroup_position_in_grid]],
                                                        uint tid [[thread_index_in_threadgroup]]) {
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const uint col0 = group.x * 8u + sg * 2u;
    if (col0 >= p.intermediate_size) {
        return;
    }
    const bool has_col1 = (col0 + 1u) < p.intermediate_size;
    const uint col1 = has_col1 ? (col0 + 1u) : col0;

    const uint d = p.hidden_size;
    const ulong packed_stride = ulong(d >> 3u);
    const ulong group_stride = ulong(d >> 6u);
    const bool is_shared = (group.y == p.shared_slot);

    uint dst_slot;
    device const float* x_row;
    device const uint* wg0;
    device const uint* wu0;
    device const ushort* sg0;
    device const ushort* su0;
    device const ushort* bg0;
    device const ushort* bu0;
    device const uint* wg1;
    device const uint* wu1;
    device const ushort* sg1;
    device const ushort* su1;
    device const ushort* bg1;
    device const ushort* bu1;

    if (is_shared) {
        dst_slot = p.shared_slot;
        x_row = x;
        wg0 = shared_gp + ulong(col0) * packed_stride;
        wu0 = shared_up + ulong(col0) * packed_stride;
        sg0 = shared_gs + ulong(col0) * group_stride;
        su0 = shared_us + ulong(col0) * group_stride;
        bg0 = shared_gb + ulong(col0) * group_stride;
        bu0 = shared_ub + ulong(col0) * group_stride;
        wg1 = shared_gp + ulong(col1) * packed_stride;
        wu1 = shared_up + ulong(col1) * packed_stride;
        sg1 = shared_gs + ulong(col1) * group_stride;
        su1 = shared_us + ulong(col1) * group_stride;
        bg1 = shared_gb + ulong(col1) * group_stride;
        bu1 = shared_ub + ulong(col1) * group_stride;
    } else {
        const uint active_idx = group.y;
        const uint eid = active_experts[active_idx];
        const uint tok_start = expert_offsets[active_idx];
        const uint tok_end = expert_offsets[active_idx + 1u];
        if (tok_end <= tok_start) {
            return;
        }
        dst_slot = tok_start;
        x_row = x + ulong(grouped_tokens[tok_start]) * ulong(d);
        const ulong exp_base = ulong(eid) * ulong(p.intermediate_size);
        const ulong r0 = exp_base + ulong(col0);
        const ulong r1 = exp_base + ulong(col1);
        wg0 = gate_packed + r0 * packed_stride;
        wu0 = up_packed + r0 * packed_stride;
        sg0 = gate_scales + r0 * group_stride;
        su0 = up_scales + r0 * group_stride;
        bg0 = gate_biases + r0 * group_stride;
        bu0 = up_biases + r0 * group_stride;
        wg1 = gate_packed + r1 * packed_stride;
        wu1 = up_packed + r1 * packed_stride;
        sg1 = gate_scales + r1 * group_stride;
        su1 = up_scales + r1 * group_stride;
        bg1 = gate_biases + r1 * group_stride;
        bu1 = up_biases + r1 * group_stride;
    }

    const uint steps1024 = d >> 10u;
    float4 total = float4(0.0f);

    for (uint step = 0u; step < steps1024; ++step) {
        const ulong w_off = ulong(step) * 128ul + ulong(4u * lane);
        const ulong g_off = ulong(step) * 16ul + ulong(lane >> 1u);
        const uint4 gw0 = uint4(*reinterpret_cast<device const packed_uint4*>(wg0 + w_off));
        const uint4 uw0 = uint4(*reinterpret_cast<device const packed_uint4*>(wu0 + w_off));
        const uint4 gw1 = uint4(*reinterpret_cast<device const packed_uint4*>(wg1 + w_off));
        const uint4 uw1 = uint4(*reinterpret_cast<device const packed_uint4*>(wu1 + w_off));
        const float sc_g0 = moeg_bf16_to_f32(sg0[g_off]);
        const float bi_g0 = moeg_bf16_to_f32(bg0[g_off]);
        const float sc_u0 = moeg_bf16_to_f32(su0[g_off]);
        const float bi_u0 = moeg_bf16_to_f32(bu0[g_off]);
        const float sc_g1 = moeg_bf16_to_f32(sg1[g_off]);
        const float bi_g1 = moeg_bf16_to_f32(bg1[g_off]);
        const float sc_u1 = moeg_bf16_to_f32(su1[g_off]);
        const float bi_u1 = moeg_bf16_to_f32(bu1[g_off]);

        device const float* x_ptr = x_row + ulong(step) * 1024ul + ulong(32u * lane);
        float4 dot = float4(0.0f);
        float4 sx = float4(0.0f);
        #pragma unroll
        for (uint w = 0u; w < 4u; ++w) {
            const float4 a0 = *reinterpret_cast<device const float4*>(x_ptr + 8u * w);
            const float4 a1 = *reinterpret_cast<device const float4*>(x_ptr + 8u * w + 4u);
            sx += a0 + a1;
            dot.x = moeg_q4_dot8_h2(gw0[w], a0, a1, dot.x);
            dot.y = moeg_q4_dot8_h2(uw0[w], a0, a1, dot.y);
            dot.z = moeg_q4_dot8_h2(gw1[w], a0, a1, dot.z);
            dot.w = moeg_q4_dot8_h2(uw1[w], a0, a1, dot.w);
        }
        const float sum_x = (sx.x + sx.y) + (sx.z + sx.w);
        total.x = fma(dot.x, sc_g0, fma(sum_x, bi_g0, total.x));
        total.y = fma(dot.y, sc_u0, fma(sum_x, bi_u0, total.y));
        total.z = fma(dot.z, sc_g1, fma(sum_x, bi_g1, total.z));
        total.w = fma(dot.w, sc_u1, fma(sum_x, bi_u1, total.w));
    }

    uint k_off = steps1024 * 1024u;
    uint rem_k = d - k_off;
    if (rem_k >= 512u) {
        const ulong w_off = ulong(k_off >> 3u) + ulong(2u * lane);
        const ulong g_off = ulong(k_off >> 6u) + ulong(lane >> 2u);
        const uint2 gw0 = uint2(*reinterpret_cast<device const packed_uint2*>(wg0 + w_off));
        const uint2 uw0 = uint2(*reinterpret_cast<device const packed_uint2*>(wu0 + w_off));
        const uint2 gw1 = uint2(*reinterpret_cast<device const packed_uint2*>(wg1 + w_off));
        const uint2 uw1 = uint2(*reinterpret_cast<device const packed_uint2*>(wu1 + w_off));
        const float sc_g0 = moeg_bf16_to_f32(sg0[g_off]);
        const float bi_g0 = moeg_bf16_to_f32(bg0[g_off]);
        const float sc_u0 = moeg_bf16_to_f32(su0[g_off]);
        const float bi_u0 = moeg_bf16_to_f32(bu0[g_off]);
        const float sc_g1 = moeg_bf16_to_f32(sg1[g_off]);
        const float bi_g1 = moeg_bf16_to_f32(bg1[g_off]);
        const float sc_u1 = moeg_bf16_to_f32(su1[g_off]);
        const float bi_u1 = moeg_bf16_to_f32(bu1[g_off]);

        device const float* x_ptr = x_row + ulong(k_off) + ulong(16u * lane);
        float4 dot = float4(0.0f);
        float4 sx = float4(0.0f);
        #pragma unroll
        for (uint w = 0u; w < 2u; ++w) {
            const float4 a0 = *reinterpret_cast<device const float4*>(x_ptr + 8u * w);
            const float4 a1 = *reinterpret_cast<device const float4*>(x_ptr + 8u * w + 4u);
            sx += a0 + a1;
            dot.x = moeg_q4_dot8_h2(gw0[w], a0, a1, dot.x);
            dot.y = moeg_q4_dot8_h2(uw0[w], a0, a1, dot.y);
            dot.z = moeg_q4_dot8_h2(gw1[w], a0, a1, dot.z);
            dot.w = moeg_q4_dot8_h2(uw1[w], a0, a1, dot.w);
        }
        const float sum_x = (sx.x + sx.y) + (sx.z + sx.w);
        total.x = fma(dot.x, sc_g0, fma(sum_x, bi_g0, total.x));
        total.y = fma(dot.y, sc_u0, fma(sum_x, bi_u0, total.y));
        total.z = fma(dot.z, sc_g1, fma(sum_x, bi_g1, total.z));
        total.w = fma(dot.w, sc_u1, fma(sum_x, bi_u1, total.w));
        k_off += 512u;
        rem_k -= 512u;
    }
    if (rem_k > 0u) {
        const uint chunks8 = rem_k >> 3u;
        for (uint c8 = lane; c8 < chunks8; c8 += 32u) {
            const ulong w_off = ulong(k_off >> 3u) + ulong(c8);
            const ulong g_off = ulong(k_off >> 6u) + ulong(c8 >> 3u);
            device const float* x_ptr = x_row + ulong(k_off) + ulong(c8 * 8u);
            const float4 a0 = *reinterpret_cast<device const float4*>(x_ptr);
            const float4 a1 = *reinterpret_cast<device const float4*>(x_ptr + 4u);
            const float4 sx4 = a0 + a1;
            const float sum_x = (sx4.x + sx4.y) + (sx4.z + sx4.w);
            total.x = fma(moeg_q4_dot8_h2(wg0[w_off], a0, a1, 0.0f), moeg_bf16_to_f32(sg0[g_off]),
                          fma(sum_x, moeg_bf16_to_f32(bg0[g_off]), total.x));
            total.y = fma(moeg_q4_dot8_h2(wu0[w_off], a0, a1, 0.0f), moeg_bf16_to_f32(su0[g_off]),
                          fma(sum_x, moeg_bf16_to_f32(bu0[g_off]), total.y));
            total.z = fma(moeg_q4_dot8_h2(wg1[w_off], a0, a1, 0.0f), moeg_bf16_to_f32(sg1[g_off]),
                          fma(sum_x, moeg_bf16_to_f32(bg1[g_off]), total.z));
            total.w = fma(moeg_q4_dot8_h2(wu1[w_off], a0, a1, 0.0f), moeg_bf16_to_f32(su1[g_off]),
                          fma(sum_x, moeg_bf16_to_f32(bu1[g_off]), total.w));
        }
    }

    const float4 sums = simd_sum(total);
    if (lane == 0u) {
        const ulong dst_base = ulong(dst_slot) * ulong(p.intermediate_size);
        inter_out[dst_base + ulong(col0)] =
            moeg_eval_pair(sums.x, sums.y, p.act_kind, p.gate_softcap, p.up_softcap);
        if (has_col1) {
            inter_out[dst_base + ulong(col1)] =
                moeg_eval_pair(sums.z, sums.w, p.act_kind, p.gate_softcap, p.up_softcap);
        }
    }
}

// Half-warp (`16` lanes/pair = `8` pairs = `16` output cols per 128-thread TG) piggybacked
// single-token (`M = 1`) split Q4G64 `w13` + shared expert kernel (`grid = (ceil_div(I, 16), top_k + 1)`).
// Keeps minimal 2-col VGPRs (`0` spill) + FP16 `half2` `moeg_q4_dot8_h2`, coalesces weights to
// `256 B` (2 full 128B cache lines) per half-warp, broadcasts `x_row` across half-warps, and fits
// `32 * 9 = 288` TGs (`1,152` warps = 90% Apple10 occupancy) in ONE single wave on 40 cores.
template <bool ALIGN16>
MOEG_INLINE float4 moeg_hw_p4_shared_r1_loop(device const float* x_row,
                                             device const uint* wg0,
                                             device const uint* wu0,
                                             device const ushort* sg0,
                                             device const ushort* su0,
                                             device const ushort* bg0,
                                             device const ushort* bu0,
                                             device const uint* wg1,
                                             device const uint* wu1,
                                             device const ushort* sg1,
                                             device const ushort* su1,
                                             device const ushort* bg1,
                                             device const ushort* bu1,
                                             uint chunks32,
                                             uint sub) {
    float4 total = float4(0.0f);
    for (uint c32 = sub; c32 < chunks32; c32 += 16u) {
        const ulong w_off = ulong(c32) * 4ul;
        const ulong g_off = ulong(c32 >> 1u);
        const uint4 gw0 = moeg_load_u32x4(wg0, w_off, ALIGN16);
        const uint4 uw0 = moeg_load_u32x4(wu0, w_off, ALIGN16);
        const uint4 gw1 = moeg_load_u32x4(wg1, w_off, ALIGN16);
        const uint4 uw1 = moeg_load_u32x4(wu1, w_off, ALIGN16);
        device const float* x_ptr = x_row + ulong(c32 * 32u);
        float4 dt = float4(0.0f);
        float4 sx = float4(0.0f);
        #pragma unroll
        for (uint w = 0u; w < 4u; ++w) {
            const float4 a0 = *reinterpret_cast<device const float4*>(x_ptr + 8u * w);
            const float4 a1 = *reinterpret_cast<device const float4*>(x_ptr + 8u * w + 4u);
            sx += a0 + a1;
            dt.x = moeg_q4_dot8_h2(gw0[w], a0, a1, dt.x);
            dt.y = moeg_q4_dot8_h2(uw0[w], a0, a1, dt.y);
            dt.z = moeg_q4_dot8_h2(gw1[w], a0, a1, dt.z);
            dt.w = moeg_q4_dot8_h2(uw1[w], a0, a1, dt.w);
        }
        const float sum_x = (sx.x + sx.y) + (sx.z + sx.w);
        total.x = fma(dt.x, moeg_bf16_to_f32(sg0[g_off]), fma(sum_x, moeg_bf16_to_f32(bg0[g_off]), total.x));
        total.y = fma(dt.y, moeg_bf16_to_f32(su0[g_off]), fma(sum_x, moeg_bf16_to_f32(bu0[g_off]), total.y));
        total.z = fma(dt.z, moeg_bf16_to_f32(sg1[g_off]), fma(sum_x, moeg_bf16_to_f32(bg1[g_off]), total.z));
        total.w = fma(dt.w, moeg_bf16_to_f32(su1[g_off]), fma(sum_x, moeg_bf16_to_f32(bu1[g_off]), total.w));
    }
    return total;
}

kernel void moe_gemv_split_gate_up_situ_q4_hw_p4_shared_r1(device const float* x [[buffer(0)]],
                                                           device const uint* gate_packed [[buffer(1)]],
                                                           device const ushort* gate_scales [[buffer(2)]],
                                                           device const ushort* gate_biases [[buffer(3)]],
                                                           device const uint* up_packed [[buffer(4)]],
                                                           device const ushort* up_scales [[buffer(5)]],
                                                           device const ushort* up_biases [[buffer(6)]],
                                                           device const uint* active_experts [[buffer(7)]],
                                                           device const uint* expert_offsets [[buffer(8)]],
                                                           device const uint* grouped_tokens [[buffer(9)]],
                                                           device float* inter_out [[buffer(10)]],
                                                           constant MoeExecParams& p [[buffer(11)]],
                                                           device const uint* shared_gp [[buffer(12)]],
                                                           device const ushort* shared_gs [[buffer(13)]],
                                                           device const ushort* shared_gb [[buffer(14)]],
                                                           device const uint* shared_up [[buffer(15)]],
                                                           device const ushort* shared_us [[buffer(16)]],
                                                           device const ushort* shared_ub [[buffer(17)]],
                                                           uint2 group [[threadgroup_position_in_grid]],
                                                           uint tid [[thread_index_in_threadgroup]]) {
    const uint pair_local = tid >> 4u;
    const uint sub = tid & 15u;
    const uint col0 = group.x * 16u + pair_local * 2u;
    if (p.intermediate_size == 0u) {
        return;
    }
    const uint c0 = min(col0, p.intermediate_size - 1u);
    const bool has_col1 = (col0 + 1u) < p.intermediate_size;
    const uint c1 = has_col1 ? (col0 + 1u) : c0;

    const uint d = p.hidden_size;
    const ulong packed_stride = ulong(d >> 3u);
    const ulong group_stride = ulong(d >> 6u);
    const bool is_shared = (group.y == p.shared_slot);

    uint dst_slot;
    device const float* x_row;
    device const uint* wg0;
    device const uint* wu0;
    device const ushort* sg0;
    device const ushort* su0;
    device const ushort* bg0;
    device const ushort* bu0;
    device const uint* wg1;
    device const uint* wu1;
    device const ushort* sg1;
    device const ushort* su1;
    device const ushort* bg1;
    device const ushort* bu1;

    if (is_shared) {
        dst_slot = p.shared_slot;
        x_row = x;
        wg0 = shared_gp + ulong(c0) * packed_stride;
        wu0 = shared_up + ulong(c0) * packed_stride;
        sg0 = shared_gs + ulong(c0) * group_stride;
        su0 = shared_us + ulong(c0) * group_stride;
        bg0 = shared_gb + ulong(c0) * group_stride;
        bu0 = shared_ub + ulong(c0) * group_stride;
        wg1 = shared_gp + ulong(c1) * packed_stride;
        wu1 = shared_up + ulong(c1) * packed_stride;
        sg1 = shared_gs + ulong(c1) * group_stride;
        su1 = shared_us + ulong(c1) * group_stride;
        bg1 = shared_gb + ulong(c1) * group_stride;
        bu1 = shared_ub + ulong(c1) * group_stride;
    } else {
        const uint active_idx = group.y;
        const uint eid = active_experts[active_idx];
        const uint tok_start = expert_offsets[active_idx];
        const uint tok_end = expert_offsets[active_idx + 1u];
        if (tok_end <= tok_start) {
            return;
        }
        dst_slot = tok_start;
        x_row = x + ulong(grouped_tokens[tok_start]) * ulong(d);
        const ulong exp_base = ulong(eid) * ulong(p.intermediate_size);
        const ulong r0 = exp_base + ulong(c0);
        const ulong r1 = exp_base + ulong(c1);
        wg0 = gate_packed + r0 * packed_stride;
        wu0 = up_packed + r0 * packed_stride;
        sg0 = gate_scales + r0 * group_stride;
        su0 = up_scales + r0 * group_stride;
        bg0 = gate_biases + r0 * group_stride;
        bu0 = up_biases + r0 * group_stride;
        wg1 = gate_packed + r1 * packed_stride;
        wu1 = up_packed + r1 * packed_stride;
        sg1 = gate_scales + r1 * group_stride;
        su1 = up_scales + r1 * group_stride;
        bg1 = gate_biases + r1 * group_stride;
        bu1 = up_biases + r1 * group_stride;
    }

    const uint chunks32 = d >> 5u;
    float4 total = float4(0.0f);
    for (uint c32 = sub; c32 < chunks32; c32 += 16u) {
        const ulong w_off = ulong(c32) * 4ul;
        const ulong g_off = ulong(c32 >> 1u);
        const uint4 gw0 = uint4(*reinterpret_cast<device const packed_uint4*>(wg0 + w_off));
        const uint4 uw0 = uint4(*reinterpret_cast<device const packed_uint4*>(wu0 + w_off));
        const uint4 gw1 = uint4(*reinterpret_cast<device const packed_uint4*>(wg1 + w_off));
        const uint4 uw1 = uint4(*reinterpret_cast<device const packed_uint4*>(wu1 + w_off));
        device const float* x_ptr = x_row + ulong(c32 * 32u);
        float4 dt = float4(0.0f);
        float4 sx = float4(0.0f);
        #pragma unroll
        for (uint w = 0u; w < 4u; ++w) {
            const float4 a0 = *reinterpret_cast<device const float4*>(x_ptr + 8u * w);
            const float4 a1 = *reinterpret_cast<device const float4*>(x_ptr + 8u * w + 4u);
            sx += a0 + a1;
            dt.x = moeg_q4_dot8_h2(gw0[w], a0, a1, dt.x);
            dt.y = moeg_q4_dot8_h2(uw0[w], a0, a1, dt.y);
            dt.z = moeg_q4_dot8_h2(gw1[w], a0, a1, dt.z);
            dt.w = moeg_q4_dot8_h2(uw1[w], a0, a1, dt.w);
        }
        const float sum_x = (sx.x + sx.y) + (sx.z + sx.w);
        total.x = fma(dt.x, moeg_bf16_to_f32(sg0[g_off]), fma(sum_x, moeg_bf16_to_f32(bg0[g_off]), total.x));
        total.y = fma(dt.y, moeg_bf16_to_f32(su0[g_off]), fma(sum_x, moeg_bf16_to_f32(bu0[g_off]), total.y));
        total.z = fma(dt.z, moeg_bf16_to_f32(sg1[g_off]), fma(sum_x, moeg_bf16_to_f32(bg1[g_off]), total.z));
        total.w = fma(dt.w, moeg_bf16_to_f32(su1[g_off]), fma(sum_x, moeg_bf16_to_f32(bu1[g_off]), total.w));
    }

    const float4 sums = moeg_hw16_sum4(total);
    if (sub == 0u && col0 < p.intermediate_size) {
        const ulong dst_base = ulong(dst_slot) * ulong(p.intermediate_size);
        inter_out[dst_base + ulong(col0)] =
            moeg_eval_pair(sums.x, sums.y, p.act_kind, p.gate_softcap, p.up_softcap);
        if (has_col1) {
            inter_out[dst_base + ulong(c1)] =
                moeg_eval_pair(sums.z, sums.w, p.act_kind, p.gate_softcap, p.up_softcap);
        }
    }
}

template <bool ALIGN16>
MOEG_INLINE float2 moeg_w2_qw_p4_shared_r1_loop(device const float* x0_row,
                                                device const uint* w0_ptr,
                                                device const ushort* s0_ptr,
                                                device const ushort* b0_ptr,
                                                device const uint* w1_ptr,
                                                device const ushort* s1_ptr,
                                                device const ushort* b1_ptr,
                                                uint chunks32,
                                                uint sub) {
    float2 acc = float2(0.0f);
    for (uint c32 = sub; c32 < chunks32; c32 += 8u) {
        const uint g = c32 >> 1u;
        const ulong w_off = ulong(c32) * 4ul;
        const uint4 w0 = moeg_load_u32x4(w0_ptr, w_off, ALIGN16);
        const uint4 w1 = moeg_load_u32x4(w1_ptr, w_off, ALIGN16);
        acc = moeg_q4_fold32_pair_h2(
            w0, w1, reinterpret_cast<device const float4*>(x0_row + ulong(c32 * 32u)),
            moeg_bf16_to_f32(s0_ptr[g]), moeg_bf16_to_f32(b0_ptr[g]),
            moeg_bf16_to_f32(s1_ptr[g]), moeg_bf16_to_f32(b1_ptr[g]), acc);
    }
    return acc;
}

// Piggybacked single-token (`M = 1`) quarter-warp 2-col Q4G64 `w2` + shared expert.
// Launched directly with `grid.y = top_k + 1`: `group.y == p.shared_slot` evaluates the
// shared expert `down_proj` with weight `1.0` into `expert_y_bf16[top_k]`.
kernel void moe_gemv_w2_q4_qw_p4_shared_bf16_r1(device const float* inter_in [[buffer(0)]],
                                                device const uint* packed [[buffer(1)]],
                                                device const ushort* scales [[buffer(2)]],
                                                device const ushort* biases [[buffer(3)]],
                                                device const uint* active_experts [[buffer(4)]],
                                                device const uint* expert_offsets [[buffer(5)]],
                                                device const float* grouped_weights [[buffer(6)]],
                                                device ushort* expert_y_bf16 [[buffer(7)]],
                                                constant MoeExecParams& p [[buffer(8)]],
                                                device const uint* shared_dp [[buffer(9)]],
                                                device const ushort* shared_ds [[buffer(10)]],
                                                device const ushort* shared_db [[buffer(11)]],
                                                uint2 group [[threadgroup_position_in_grid]],
                                                uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint LANES_PER_PAIR = 8u;
    constexpr uint PAIRS_PER_TG = 128u / LANES_PER_PAIR;

    const uint pair_local = tid >> 3u;
    const uint sub = tid & (LANES_PER_PAIR - 1u);
    const uint col0 = group.x * (PAIRS_PER_TG * 2u) + pair_local * 2u;
    if (col0 >= p.hidden_size) {
        return;
    }
    const bool has_col1 = (col0 + 1u) < p.hidden_size;
    const uint col1 = has_col1 ? (col0 + 1u) : col0;

    const uint in_f = p.intermediate_size;
    const uint groups_per_row = in_f >> 6u;
    const ulong words_per_row = ulong(groups_per_row) * 8ul;
    const bool is_shared = (group.y == p.shared_slot);

    uint dst_slot;
    float rw;
    device const uint* w0_ptr;
    device const ushort* s0_ptr;
    device const ushort* b0_ptr;
    device const uint* w1_ptr;
    device const ushort* s1_ptr;
    device const ushort* b1_ptr;

    if (is_shared) {
        dst_slot = p.shared_slot;
        rw = ((p.flags & 1u) != 0u) ? grouped_weights[p.shared_slot] : 1.0f;
        w0_ptr = shared_dp + ulong(col0) * words_per_row;
        s0_ptr = shared_ds + ulong(col0) * ulong(groups_per_row);
        b0_ptr = shared_db + ulong(col0) * ulong(groups_per_row);
        w1_ptr = shared_dp + ulong(col1) * words_per_row;
        s1_ptr = shared_ds + ulong(col1) * ulong(groups_per_row);
        b1_ptr = shared_db + ulong(col1) * ulong(groups_per_row);
    } else {
        const uint active_idx = group.y;
        const uint eid = active_experts[active_idx];
        const uint tok_start = expert_offsets[active_idx];
        const uint tok_end = expert_offsets[active_idx + 1u];
        if (tok_end <= tok_start) {
            return;
        }
        dst_slot = tok_start;
        rw = grouped_weights[tok_start];
        const ulong exp_base = ulong(eid) * ulong(p.hidden_size);
        const ulong row0 = exp_base + ulong(col0);
        const ulong row1 = exp_base + ulong(col1);
        w0_ptr = packed + row0 * words_per_row;
        s0_ptr = scales + row0 * ulong(groups_per_row);
        b0_ptr = biases + row0 * ulong(groups_per_row);
        w1_ptr = packed + row1 * words_per_row;
        s1_ptr = scales + row1 * ulong(groups_per_row);
        b1_ptr = biases + row1 * ulong(groups_per_row);
    }

    const uint chunks32 = in_f >> 5u;
    device const float* x0_row = inter_in + ulong(dst_slot) * ulong(in_f);
    float2 a = ((p.flags & 4u) != 0u)
        ? moeg_w2_qw_p4_shared_r1_loop<true>(x0_row, w0_ptr, s0_ptr, b0_ptr, w1_ptr, s1_ptr, b1_ptr, chunks32, sub)
        : moeg_w2_qw_p4_shared_r1_loop<false>(x0_row, w0_ptr, s0_ptr, b0_ptr, w1_ptr, s1_ptr, b1_ptr, chunks32, sub);
    #pragma unroll
    for (ushort mask = LANES_PER_PAIR >> 1u; mask >= 1u; mask >>= 1u) {
        a += simd_shuffle_xor(a, mask);
    }
    if (sub == 0u) {
        const ulong dst = ulong(dst_slot) * ulong(p.hidden_size) + ulong(col0);
        if (has_col1) {
            *reinterpret_cast<device ushort2*>(expert_y_bf16 + dst) =
                ushort2(moeg_f32_to_bf16(a.x * rw), moeg_f32_to_bf16(a.y * rw));
        } else {
            expert_y_bf16[dst] = moeg_f32_to_bf16(a.x * rw);
        }
    }
}

// ---------------------------------------------------------------------------
// Zero-spill Q5G64 Indirect MoE GEMV (`p4` + Quarter-Warp `w2` BF16)
//
// Safe on zero-copy `mmap` safetensors tensors whose offsets are 4-byte aligned
// (packed) and 2-byte aligned (scales/biases). Loads 5 contiguous `uint` words
// (`20 B` = 32 Q5 weights) per half-group via `packed_uint4` + scalar `uint`,
// decodes via IEEE-754 binary16 exponent injection (`0x64006400u`, zero
// `uitofp`, zero unpacked weight arrays), and shares activation `sum_x`.
// ---------------------------------------------------------------------------
MOEG_INLINE float moeg_q5_dot8_h2(uint a, uint b, float4 lo, float4 hi, float acc) {
    const uint p04 = (a & 0x1Fu) | ((a >> 4u) & 0x001F0000u);
    const uint p15 = ((a >> 5u) & 0x1Fu) | ((a >> 9u) & 0x001F0000u);
    const uint p26 = ((a >> 10u) & 0x1Fu) | ((b << 16u) & 0x001F0000u);
    const uint p37 = ((a >> 15u) & 0x1Fu) | ((b << 11u) & 0x001F0000u);
    const half2 q04 = as_type<half2>(p04 | 0x64006400u) - half2(1024.0h);
    const half2 q15 = as_type<half2>(p15 | 0x64006400u) - half2(1024.0h);
    const half2 q26 = as_type<half2>(p26 | 0x64006400u) - half2(1024.0h);
    const half2 q37 = as_type<half2>(p37 | 0x64006400u) - half2(1024.0h);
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

MOEG_INLINE float2 moeg_hw16_sum2(float2 v) {
    v += simd_shuffle_xor(v, ushort(8));
    v += simd_shuffle_xor(v, ushort(4));
    v += simd_shuffle_xor(v, ushort(2));
    v += simd_shuffle_xor(v, ushort(1));
    return v;
}

struct MoeQ5Group64 {
    uint2 p0;
    uint2 p1;
    uint2 p2;
    uint2 p3;
    uint2 p4;
};

MOEG_INLINE MoeQ5Group64 moeg_q5_load64(device const uint* wp, ulong g64) {
    // One 64-weight Q5G64 group is `10 u32 = 40 B` (`0 mod 8`), so whenever the
    // row/tensor base is 8-byte aligned every group is 8-byte aligned (`5 x uint2`
    // `align 8` loads). Misaligned 4-byte-only mmap/test views fall back to
    // `packed_uint2` (`align 4`).
    device const uint* ptr = wp + g64 * 10ul;
    MoeQ5Group64 q;
    if ((reinterpret_cast<uintptr_t>(wp) & 7ul) == 0ul) {
        device const uint2* v = reinterpret_cast<device const uint2*>(ptr);
        q.p0 = v[0u];
        q.p1 = v[1u];
        q.p2 = v[2u];
        q.p3 = v[3u];
        q.p4 = v[4u];
    } else {
        device const packed_uint2* v = reinterpret_cast<device const packed_uint2*>(ptr);
        q.p0 = uint2(v[0u]);
        q.p1 = uint2(v[1u]);
        q.p2 = uint2(v[2u]);
        q.p3 = uint2(v[3u]);
        q.p4 = uint2(v[4u]);
    }
    return q;
}

MOEG_INLINE float moeg_q5_dot32_h2(uint w0,
                                   uint w1,
                                   uint w2,
                                   uint w3,
                                   uint w4,
                                   device const float4* xv,
                                   thread float4& sx,
                                   float dot) {
    {
        const float4 a0 = xv[0u];
        const float4 a1 = xv[1u];
        sx += a0 + a1;
        dot = moeg_q5_dot8_h2(w0, (w0 >> 30u) | (w1 << 2u), a0, a1, dot);
    }
    {
        const float4 a0 = xv[2u];
        const float4 a1 = xv[3u];
        sx += a0 + a1;
        dot = moeg_q5_dot8_h2((w1 >> 8u) | (w2 << 24u), w2 >> 6u, a0, a1, dot);
    }
    {
        const float4 a0 = xv[4u];
        const float4 a1 = xv[5u];
        sx += a0 + a1;
        dot = moeg_q5_dot8_h2((w2 >> 16u) | (w3 << 16u), w3 >> 14u, a0, a1, dot);
    }
    {
        const float4 a0 = xv[6u];
        const float4 a1 = xv[7u];
        sx += a0 + a1;
        dot = moeg_q5_dot8_h2((w3 >> 24u) | (w4 << 8u), w4 >> 22u, a0, a1, dot);
    }
    return dot;
}

MOEG_INLINE float moeg_q5_fold64_h2(MoeQ5Group64 w,
                                    device const float4* xv,
                                    float scale,
                                    float bias,
                                    float acc) {
    float4 sx = float4(0.0f);
    float dot = moeg_q5_dot32_h2(w.p0.x, w.p0.y, w.p1.x, w.p1.y, w.p2.x, xv, sx, 0.0f);
    dot = moeg_q5_dot32_h2(w.p2.y, w.p3.x, w.p3.y, w.p4.x, w.p4.y, xv + 8u, sx, dot);
    const float sum_x = (sx.x + sx.y) + (sx.z + sx.w);
    return fma(dot, scale, fma(sum_x, bias, acc));
}

MOEG_INLINE float2 moeg_q5_dot32_pair_h2(uint w0_0,
                                         uint w0_1,
                                         uint w0_2,
                                         uint w0_3,
                                         uint w0_4,
                                         uint w1_0,
                                         uint w1_1,
                                         uint w1_2,
                                         uint w1_3,
                                         uint w1_4,
                                         device const float4* xv,
                                         thread float4& sx,
                                         float2 dot) {
    {
        const float4 a0 = xv[0u];
        const float4 a1 = xv[1u];
        sx += a0 + a1;
        dot.x = moeg_q5_dot8_h2(w0_0, (w0_0 >> 30u) | (w0_1 << 2u), a0, a1, dot.x);
        dot.y = moeg_q5_dot8_h2(w1_0, (w1_0 >> 30u) | (w1_1 << 2u), a0, a1, dot.y);
    }
    {
        const float4 a0 = xv[2u];
        const float4 a1 = xv[3u];
        sx += a0 + a1;
        dot.x = moeg_q5_dot8_h2((w0_1 >> 8u) | (w0_2 << 24u), w0_2 >> 6u, a0, a1, dot.x);
        dot.y = moeg_q5_dot8_h2((w1_1 >> 8u) | (w1_2 << 24u), w1_2 >> 6u, a0, a1, dot.y);
    }
    {
        const float4 a0 = xv[4u];
        const float4 a1 = xv[5u];
        sx += a0 + a1;
        dot.x = moeg_q5_dot8_h2((w0_2 >> 16u) | (w0_3 << 16u), w0_3 >> 14u, a0, a1, dot.x);
        dot.y = moeg_q5_dot8_h2((w1_2 >> 16u) | (w1_3 << 16u), w1_3 >> 14u, a0, a1, dot.y);
    }
    {
        const float4 a0 = xv[6u];
        const float4 a1 = xv[7u];
        sx += a0 + a1;
        dot.x = moeg_q5_dot8_h2((w0_3 >> 24u) | (w0_4 << 8u), w0_4 >> 22u, a0, a1, dot.x);
        dot.y = moeg_q5_dot8_h2((w1_3 >> 24u) | (w1_4 << 8u), w1_4 >> 22u, a0, a1, dot.y);
    }
    return dot;
}

MOEG_INLINE float2 moeg_q5_fold64_pair_h2(MoeQ5Group64 w0,
                                          MoeQ5Group64 w1,
                                          device const float4* xv,
                                          float sc0,
                                          float bi0,
                                          float sc1,
                                          float bi1,
                                          float2 acc) {
    float4 sx = float4(0.0f);
    float2 dot = moeg_q5_dot32_pair_h2(
        w0.p0.x, w0.p0.y, w0.p1.x, w0.p1.y, w0.p2.x,
        w1.p0.x, w1.p0.y, w1.p1.x, w1.p1.y, w1.p2.x,
        xv, sx, float2(0.0f)
    );
    dot = moeg_q5_dot32_pair_h2(
        w0.p2.y, w0.p3.x, w0.p3.y, w0.p4.x, w0.p4.y,
        w1.p2.y, w1.p3.x, w1.p3.y, w1.p4.x, w1.p4.y,
        xv + 8u, sx, dot
    );
    const float sum_x = (sx.x + sx.y) + (sx.z + sx.w);
    return float2(fma(dot.x, sc0, fma(sum_x, bi0, acc.x)),
                  fma(dot.y, sc1, fma(sum_x, bi1, acc.y)));
}

MOEG_INLINE float moeg_q5_fold32_tg_half_h2(uint w0,
                                            uint w1,
                                            uint w2,
                                            uint w3,
                                            uint w4,
                                            threadgroup const half4* xv,
                                            float scale,
                                            float bias,
                                            float acc) {
    float dot = 0.0f;
    float4 sx = float4(0.0f);
    {
        const float4 a0 = float4(xv[0u]);
        const float4 a1 = float4(xv[1u]);
        sx += a0 + a1;
        dot = moeg_q5_dot8_h2(w0, (w0 >> 30u) | (w1 << 2u), a0, a1, dot);
    }
    {
        const float4 a0 = float4(xv[2u]);
        const float4 a1 = float4(xv[3u]);
        sx += a0 + a1;
        dot = moeg_q5_dot8_h2((w1 >> 8u) | (w2 << 24u), w2 >> 6u, a0, a1, dot);
    }
    {
        const float4 a0 = float4(xv[4u]);
        const float4 a1 = float4(xv[5u]);
        sx += a0 + a1;
        dot = moeg_q5_dot8_h2((w2 >> 16u) | (w3 << 16u), w3 >> 14u, a0, a1, dot);
    }
    {
        const float4 a0 = float4(xv[6u]);
        const float4 a1 = float4(xv[7u]);
        sx += a0 + a1;
        dot = moeg_q5_dot8_h2((w3 >> 24u) | (w4 << 8u), w4 >> 22u, a0, a1, dot);
    }
    const float sum_x = (sx.x + sx.y) + (sx.z + sx.w);
    return fma(dot, scale, fma(sum_x, bias, acc));
}

kernel void moe_gemv_split_gate_up_situ_q5_p4_r1(device const float* x [[buffer(0)]],
                                                 device const uint* gate_packed [[buffer(1)]],
                                                 device const ushort* gate_scales [[buffer(2)]],
                                                 device const ushort* gate_biases [[buffer(3)]],
                                                 device const uint* up_packed [[buffer(4)]],
                                                 device const ushort* up_scales [[buffer(5)]],
                                                 device const ushort* up_biases [[buffer(6)]],
                                                 device const uint* active_experts [[buffer(7)]],
                                                 device const uint* expert_offsets [[buffer(8)]],
                                                 device const uint* grouped_tokens [[buffer(9)]],
                                                 device float* inter_out [[buffer(10)]],
                                                 constant MoeExecParams& p [[buffer(11)]],
                                                 uint2 group [[threadgroup_position_in_grid]],
                                                 uint tid [[thread_index_in_threadgroup]]) {
    // 1 `(gate, up)` output column per 16-lane half-warp = 8 cols per 128-thread TG
    // (`w13_gx = ceil(I / 8)`). Each lane loads 1 full 64-weight group (`40 B` =
    // `5 x uint2` `align 8`), so 16 lanes cover 1,024 weights (`640 B` = 5 exact
    // 128 B cache lines) per step with 1x scale/bias load and 0 barriers.
    const uint pair_local = tid >> 4u;
    const uint sub = tid & 15u;
    const uint col = group.x * 8u + pair_local;
    if (col >= p.intermediate_size) {
        return;
    }

    const uint active_idx = group.y;
    const uint eid = active_experts[active_idx];
    const uint tok_start = expert_offsets[active_idx];
    const uint tok_end = expert_offsets[active_idx + 1u];
    if (tok_end <= tok_start) {
        return;
    }

    const uint d = p.hidden_size;
    const uint groups = d >> 6u;
    const ulong packed_stride = ulong(groups) * 10ul;
    const ulong group_stride = ulong(groups);
    const ulong row = ulong(eid) * ulong(p.intermediate_size) + ulong(col);

    device const uint* wg = gate_packed + row * packed_stride;
    device const uint* wu = up_packed + row * packed_stride;
    device const ushort* sg = gate_scales + row * group_stride;
    device const ushort* su = up_scales + row * group_stride;
    device const ushort* bg = gate_biases + row * group_stride;
    device const ushort* bu = up_biases + row * group_stride;

    device const float* x_row = x + ulong(grouped_tokens[tok_start]) * ulong(d);
    float2 total = float2(0.0f);

    for (uint g = sub; g < groups; g += 16u) {
        const MoeQ5Group64 gw = moeg_q5_load64(wg, ulong(g));
        const MoeQ5Group64 uw = moeg_q5_load64(wu, ulong(g));
        total = moeg_q5_fold64_pair_h2(
            gw, uw,
            reinterpret_cast<device const float4*>(x_row + ulong(g) * 64ul),
            moeg_bf16_to_f32(sg[g]), moeg_bf16_to_f32(bg[g]),
            moeg_bf16_to_f32(su[g]), moeg_bf16_to_f32(bu[g]),
            total
        );
    }

    const float2 sums = moeg_hw16_sum2(total);
    if (sub == 0u) {
        inter_out[ulong(tok_start) * ulong(p.intermediate_size) + ulong(col)] =
            moeg_eval_pair(sums.x, sums.y, p.act_kind, p.gate_softcap, p.up_softcap);
    }
}

kernel void moe_gemv_split_gate_up_situ_q5_p4_r8(device const float* x [[buffer(0)]],
                                                 device const uint* gate_packed [[buffer(1)]],
                                                 device const ushort* gate_scales [[buffer(2)]],
                                                 device const ushort* gate_biases [[buffer(3)]],
                                                 device const uint* up_packed [[buffer(4)]],
                                                 device const ushort* up_scales [[buffer(5)]],
                                                 device const ushort* up_biases [[buffer(6)]],
                                                 device const uint* active_experts [[buffer(7)]],
                                                 device const uint* expert_offsets [[buffer(8)]],
                                                 device const uint* grouped_tokens [[buffer(9)]],
                                                 device float* inter_out [[buffer(10)]],
                                                 constant MoeExecParams& p [[buffer(11)]],
                                                 uint2 group [[threadgroup_position_in_grid]],
                                                 uint tid [[thread_index_in_threadgroup]]) {
    // 1 `(gate, up)` output column per 16-lane half-warp = 8 cols per 128-thread TG
    // (`w13_gx = ceil(I / 8)`). Zero TG SRAM and zero barriers: `tok_cnt == 1`
    // streams `float2 a0`, `tok_cnt == 2` streams `float2 a0, a1` (4 VGPRs), and
    // `tok_cnt in 3..=8` holds `float2 tot0..tot7` (16 VGPRs) reading `x[tok]`
    // once per token with `40 B` `5 x uint2` `align 8` full-group weight loads.
    const uint pair_local = tid >> 4u;
    const uint sub = tid & 15u;
    const uint col = group.x * 8u + pair_local;
    if (col >= p.intermediate_size) {
        return;
    }

    const uint active_idx = group.y;
    const uint eid = active_experts[active_idx];
    const uint tok_start = expert_offsets[active_idx];
    const uint tok_end = expert_offsets[active_idx + 1u];
    const uint tok_cnt = min(tok_end - tok_start, 8u);
    if (tok_cnt == 0u) {
        return;
    }

    const uint d = p.hidden_size;
    const uint groups = d >> 6u;
    const ulong packed_stride = ulong(groups) * 10ul;
    const ulong group_stride = ulong(groups);
    const ulong row = ulong(eid) * ulong(p.intermediate_size) + ulong(col);

    device const uint* wg = gate_packed + row * packed_stride;
    device const uint* wu = up_packed + row * packed_stride;
    device const ushort* sg = gate_scales + row * group_stride;
    device const ushort* su = up_scales + row * group_stride;
    device const ushort* bg = gate_biases + row * group_stride;
    device const ushort* bu = up_biases + row * group_stride;

    if (tok_cnt == 1u) {
        device const float* x0_row = x + ulong(grouped_tokens[tok_start]) * ulong(d);
        float2 a0 = float2(0.0f);
        for (uint g = sub; g < groups; g += 16u) {
            const MoeQ5Group64 gw = moeg_q5_load64(wg, ulong(g));
            const MoeQ5Group64 uw = moeg_q5_load64(wu, ulong(g));
            a0 = moeg_q5_fold64_pair_h2(
                gw, uw,
                reinterpret_cast<device const float4*>(x0_row + ulong(g) * 64ul),
                moeg_bf16_to_f32(sg[g]), moeg_bf16_to_f32(bg[g]),
                moeg_bf16_to_f32(su[g]), moeg_bf16_to_f32(bu[g]),
                a0
            );
        }
        const float2 s0 = moeg_hw16_sum2(a0);
        if (sub == 0u) {
            inter_out[ulong(tok_start) * ulong(p.intermediate_size) + ulong(col)] =
                moeg_eval_pair(s0.x, s0.y, p.act_kind, p.gate_softcap, p.up_softcap);
        }
        return;
    }

    if (tok_cnt == 2u) {
        device const float* x0_row = x + ulong(grouped_tokens[tok_start + 0u]) * ulong(d);
        device const float* x1_row = x + ulong(grouped_tokens[tok_start + 1u]) * ulong(d);
        float2 a0 = float2(0.0f);
        float2 a1 = float2(0.0f);
        for (uint g = sub; g < groups; g += 16u) {
            const MoeQ5Group64 gw = moeg_q5_load64(wg, ulong(g));
            const MoeQ5Group64 uw = moeg_q5_load64(wu, ulong(g));
            const float sc_g = moeg_bf16_to_f32(sg[g]);
            const float bi_g = moeg_bf16_to_f32(bg[g]);
            const float sc_u = moeg_bf16_to_f32(su[g]);
            const float bi_u = moeg_bf16_to_f32(bu[g]);
            const ulong x_off = ulong(g) * 64ul;
            a0 = moeg_q5_fold64_pair_h2(
                gw, uw, reinterpret_cast<device const float4*>(x0_row + x_off),
                sc_g, bi_g, sc_u, bi_u, a0
            );
            a1 = moeg_q5_fold64_pair_h2(
                gw, uw, reinterpret_cast<device const float4*>(x1_row + x_off),
                sc_g, bi_g, sc_u, bi_u, a1
            );
        }
        const float2 s0 = moeg_hw16_sum2(a0);
        const float2 s1 = moeg_hw16_sum2(a1);
        if (sub == 0u) {
            inter_out[ulong(tok_start + 0u) * ulong(p.intermediate_size) + ulong(col)] =
                moeg_eval_pair(s0.x, s0.y, p.act_kind, p.gate_softcap, p.up_softcap);
            inter_out[ulong(tok_start + 1u) * ulong(p.intermediate_size) + ulong(col)] =
                moeg_eval_pair(s1.x, s1.y, p.act_kind, p.gate_softcap, p.up_softcap);
        }
        return;
    }

    float2 tot0 = float2(0.0f), tot1 = float2(0.0f), tot2 = float2(0.0f), tot3 = float2(0.0f);
    float2 tot4 = float2(0.0f), tot5 = float2(0.0f), tot6 = float2(0.0f), tot7 = float2(0.0f);

    for (uint g = sub; g < groups; g += 16u) {
        const MoeQ5Group64 gw = moeg_q5_load64(wg, ulong(g));
        const MoeQ5Group64 uw = moeg_q5_load64(wu, ulong(g));
        const float sc_g = moeg_bf16_to_f32(sg[g]);
        const float bi_g = moeg_bf16_to_f32(bg[g]);
        const float sc_u = moeg_bf16_to_f32(su[g]);
        const float bi_u = moeg_bf16_to_f32(bu[g]);
        const ulong x_off = ulong(g) * 64ul;

        for (uint t = 0u; t < tok_cnt; ++t) {
            const uint tok = grouped_tokens[tok_start + t];
            const float2 delta = moeg_q5_fold64_pair_h2(
                gw, uw, reinterpret_cast<device const float4*>(x + ulong(tok) * ulong(d) + x_off),
                sc_g, bi_g, sc_u, bi_u, float2(0.0f)
            );
            switch (t) {
                case 0u: tot0 += delta; break;
                case 1u: tot1 += delta; break;
                case 2u: tot2 += delta; break;
                case 3u: tot3 += delta; break;
                case 4u: tot4 += delta; break;
                case 5u: tot5 += delta; break;
                case 6u: tot6 += delta; break;
                default: tot7 += delta; break;
            }
        }
    }

    for (uint t = 0u; t < tok_cnt; ++t) {
        float2 tot;
        switch (t) {
            case 0u: tot = tot0; break;
            case 1u: tot = tot1; break;
            case 2u: tot = tot2; break;
            case 3u: tot = tot3; break;
            case 4u: tot = tot4; break;
            case 5u: tot = tot5; break;
            case 6u: tot = tot6; break;
            default: tot = tot7; break;
        }
        const float2 s = moeg_hw16_sum2(tot);
        if (sub == 0u) {
            inter_out[ulong(tok_start + t) * ulong(p.intermediate_size) + ulong(col)] =
                moeg_eval_pair(s.x, s.y, p.act_kind, p.gate_softcap, p.up_softcap);
        }
    }
}

kernel void moe_gemv_w2_q5_qw_p4_bf16_r1(device const float* inter_in [[buffer(0)]],
                                         device const uint* packed [[buffer(1)]],
                                         device const ushort* scales [[buffer(2)]],
                                         device const ushort* biases [[buffer(3)]],
                                         device const uint* active_experts [[buffer(4)]],
                                         device const uint* expert_offsets [[buffer(5)]],
                                         device const float* grouped_weights [[buffer(6)]],
                                         device ushort* expert_y_bf16 [[buffer(7)]],
                                         constant MoeExecParams& p [[buffer(8)]],
                                         uint2 group [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]]) {
    // 2 output columns per quarter-warp (`8` lanes) = `32` cols per 128-thread TG:
    // 8 lanes x 64 weights = 512 weights per step (`5 x uint2` `align 8` loads,
    // 1x scale/bias, shared `sum_x`), and coalesced `ushort2` BF16 stores.
    constexpr uint LANES_PER_PAIR = 8u;
    constexpr uint PAIRS_PER_TG = 128u / LANES_PER_PAIR;

    const uint pair_local = tid >> 3u;
    const uint sub = tid & (LANES_PER_PAIR - 1u);
    const uint col0 = group.x * (PAIRS_PER_TG * 2u) + pair_local * 2u;
    if (col0 >= p.hidden_size) {
        return;
    }
    const bool has_col1 = (col0 + 1u) < p.hidden_size;
    const uint col1 = has_col1 ? (col0 + 1u) : col0;

    const uint active_idx = group.y;
    const uint eid = active_experts[active_idx];
    const uint tok_start = expert_offsets[active_idx];
    const uint tok_end = expert_offsets[active_idx + 1u];
    if (tok_end <= tok_start) {
        return;
    }

    const uint in_f = p.intermediate_size;
    const uint groups_per_row = in_f >> 6u;
    const ulong words_per_row = ulong(groups_per_row) * 10ul;
    const ulong exp_base = ulong(eid) * ulong(p.hidden_size);
    const ulong row0 = exp_base + ulong(col0);
    const ulong row1 = exp_base + ulong(col1);

    device const uint* w0_ptr = packed + row0 * words_per_row;
    device const ushort* s0_ptr = scales + row0 * ulong(groups_per_row);
    device const ushort* b0_ptr = biases + row0 * ulong(groups_per_row);
    device const uint* w1_ptr = packed + row1 * words_per_row;
    device const ushort* s1_ptr = scales + row1 * ulong(groups_per_row);
    device const ushort* b1_ptr = biases + row1 * ulong(groups_per_row);

    device const float* x0_row = inter_in + ulong(tok_start) * ulong(in_f);
    float2 a = float2(0.0f);
    for (uint g = sub; g < groups_per_row; g += LANES_PER_PAIR) {
        const MoeQ5Group64 w0 = moeg_q5_load64(w0_ptr, ulong(g));
        const MoeQ5Group64 w1 = moeg_q5_load64(w1_ptr, ulong(g));
        a = moeg_q5_fold64_pair_h2(
            w0, w1,
            reinterpret_cast<device const float4*>(x0_row + ulong(g) * 64ul),
            moeg_bf16_to_f32(s0_ptr[g]), moeg_bf16_to_f32(b0_ptr[g]),
            moeg_bf16_to_f32(s1_ptr[g]), moeg_bf16_to_f32(b1_ptr[g]),
            a
        );
    }
    #pragma unroll
    for (ushort mask = LANES_PER_PAIR >> 1u; mask >= 1u; mask >>= 1u) {
        a += simd_shuffle_xor(a, mask);
    }
    if (sub == 0u) {
        const float rw = grouped_weights[tok_start];
        const ulong dst = ulong(tok_start) * ulong(p.hidden_size) + ulong(col0);
        if (has_col1) {
            *reinterpret_cast<device ushort2*>(expert_y_bf16 + dst) =
                ushort2(moeg_f32_to_bf16(a.x * rw), moeg_f32_to_bf16(a.y * rw));
        } else {
            expert_y_bf16[dst] = moeg_f32_to_bf16(a.x * rw);
        }
    }
}

kernel void moe_gemv_w2_q5_qw_p4_bf16_r8(device const float* inter_in [[buffer(0)]],
                                         device const uint* packed [[buffer(1)]],
                                         device const ushort* scales [[buffer(2)]],
                                         device const ushort* biases [[buffer(3)]],
                                         device const uint* active_experts [[buffer(4)]],
                                         device const uint* expert_offsets [[buffer(5)]],
                                         device const float* grouped_weights [[buffer(6)]],
                                         device ushort* expert_y_bf16 [[buffer(7)]],
                                         constant MoeExecParams& p [[buffer(8)]],
                                         uint2 group [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]]) {
    // 1 output column per quarter-warp (`8` lanes) = `16` cols per 128-thread TG:
    // - `tok_cnt in {1, 2}`: zero barriers, `8` lanes x `64` weights = `512` weights
    //   per step (`1` single step at `I = 512`, `5 x uint2` `align 8` loads).
    // - `tok_cnt in 3..=8`: stage `[tok_cnt, min(256, rem_k)]` into `4.0 KiB` TG
    //   SRAM (`half x_sh[8][256]`, preserving `8` TGs/core on 32 KiB SRAM) so all
    //   16 columns share one L2 read of `inter_in`, while even lanes load `40 B`
    //   `5 x uint2` `align 8` groups and shuffle the upper half to odd lanes.
    constexpr uint LANES_PER_COL = 8u;
    constexpr uint COLS_PER_TG = 128u / LANES_PER_COL;

    alignas(16) threadgroup half x_sh[8][256];

    const uint col_local = tid >> 3u;
    const uint sub = tid & (LANES_PER_COL - 1u);
    const uint d_col = group.x * COLS_PER_TG + col_local;

    const uint active_idx = group.y;
    const uint eid = active_experts[active_idx];
    const uint tok_start = expert_offsets[active_idx];
    const uint tok_end = expert_offsets[active_idx + 1u];
    const uint tok_cnt = min(tok_end - tok_start, 8u);
    if (tok_cnt == 0u || p.hidden_size == 0u) {
        return;
    }

    const bool valid_col = d_col < p.hidden_size;
    const uint safe_col = valid_col ? d_col : (p.hidden_size - 1u);

    const uint in_f = p.intermediate_size;
    const uint groups_per_row = in_f >> 6u;
    const ulong words_per_row = ulong(groups_per_row) * 10ul;
    const ulong row_idx = ulong(eid) * ulong(p.hidden_size) + ulong(safe_col);

    device const uint* w_ptr = packed + row_idx * words_per_row;
    device const ushort* s_ptr = scales + row_idx * ulong(groups_per_row);
    device const ushort* b_ptr = biases + row_idx * ulong(groups_per_row);

    if (tok_cnt == 1u) {
        if (!valid_col) {
            return;
        }
        device const float* x0_row = inter_in + ulong(tok_start) * ulong(in_f);
        float a0 = 0.0f;
        for (uint g = sub; g < groups_per_row; g += LANES_PER_COL) {
            const MoeQ5Group64 w = moeg_q5_load64(w_ptr, ulong(g));
            a0 = moeg_q5_fold64_h2(
                w,
                reinterpret_cast<device const float4*>(x0_row + ulong(g) * 64ul),
                moeg_bf16_to_f32(s_ptr[g]),
                moeg_bf16_to_f32(b_ptr[g]),
                a0
            );
        }
        #pragma unroll
        for (ushort mask = LANES_PER_COL >> 1u; mask >= 1u; mask >>= 1u) {
            a0 += simd_shuffle_xor(a0, mask);
        }
        if (sub == 0u) {
            expert_y_bf16[ulong(tok_start) * ulong(p.hidden_size) + ulong(d_col)] =
                moeg_f32_to_bf16(a0 * grouped_weights[tok_start]);
        }
        return;
    }

    if (tok_cnt == 2u) {
        if (!valid_col) {
            return;
        }
        device const float* x0_row = inter_in + ulong(tok_start) * ulong(in_f);
        device const float* x1_row = inter_in + ulong(tok_start + 1u) * ulong(in_f);
        float a0 = 0.0f;
        float a1 = 0.0f;
        for (uint g = sub; g < groups_per_row; g += LANES_PER_COL) {
            const MoeQ5Group64 w = moeg_q5_load64(w_ptr, ulong(g));
            const float sc = moeg_bf16_to_f32(s_ptr[g]);
            const float bi = moeg_bf16_to_f32(b_ptr[g]);
            const ulong x_off = ulong(g) * 64ul;
            a0 = moeg_q5_fold64_h2(
                w, reinterpret_cast<device const float4*>(x0_row + x_off), sc, bi, a0
            );
            a1 = moeg_q5_fold64_h2(
                w, reinterpret_cast<device const float4*>(x1_row + x_off), sc, bi, a1
            );
        }
        #pragma unroll
        for (ushort mask = LANES_PER_COL >> 1u; mask >= 1u; mask >>= 1u) {
            a0 += simd_shuffle_xor(a0, mask);
            a1 += simd_shuffle_xor(a1, mask);
        }
        if (sub == 0u) {
            expert_y_bf16[ulong(tok_start) * ulong(p.hidden_size) + ulong(d_col)] =
                moeg_f32_to_bf16(a0 * grouped_weights[tok_start]);
            expert_y_bf16[ulong(tok_start + 1u) * ulong(p.hidden_size) + ulong(d_col)] =
                moeg_f32_to_bf16(a1 * grouped_weights[tok_start + 1u]);
        }
        return;
    }

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
    const uint vec_idx = tid & 63u;
    const uint t_half = tid >> 6u;

    for (uint k_base = 0u; k_base < in_f; k_base += 256u) {
        const uint tile_k = min(256u, in_f - k_base);
        for (uint t = t_half; t < tok_cnt; t += 2u) {
            const uint k_off = vec_idx * 4u;
            if (k_off < tile_k) {
                const float4 xv = *reinterpret_cast<device const float4*>(
                    inter_in + ulong(tok_start + t) * ulong(in_f) + ulong(k_base + k_off));
                *reinterpret_cast<threadgroup half4*>(&x_sh[t][k_off]) = half4(xv);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool lane_active = valid_col && ((sub * 32u) < tile_k);
        const uint g = (k_base >> 6u) + (sub >> 1u);
        MoeQ5Group64 q = { uint2(0u), uint2(0u), uint2(0u), uint2(0u), uint2(0u) };
        if (((sub & 1u) == 0u) && lane_active) {
            q = moeg_q5_load64(w_ptr, ulong(g));
        }
        const uint hi0 = simd_shuffle_xor(q.p2.y, ushort(1));
        const uint hi1 = simd_shuffle_xor(q.p3.x, ushort(1));
        const uint hi2 = simd_shuffle_xor(q.p3.y, ushort(1));
        const uint hi3 = simd_shuffle_xor(q.p4.x, ushort(1));
        const uint hi4 = simd_shuffle_xor(q.p4.y, ushort(1));

        if (lane_active) {
            const bool is_even = (sub & 1u) == 0u;
            const uint w0 = is_even ? q.p0.x : hi0;
            const uint w1 = is_even ? q.p0.y : hi1;
            const uint w2 = is_even ? q.p1.x : hi2;
            const uint w3 = is_even ? q.p1.y : hi3;
            const uint w4 = is_even ? q.p2.x : hi4;
            const float sc = moeg_bf16_to_f32(s_ptr[g]);
            const float bi = moeg_bf16_to_f32(b_ptr[g]);
            const uint x_col = sub * 32u;

            for (uint t = 0u; t < tok_cnt; ++t) {
                const float delta = moeg_q5_fold32_tg_half_h2(
                    w0, w1, w2, w3, w4,
                    reinterpret_cast<threadgroup const half4*>(&x_sh[t][x_col]),
                    sc, bi, 0.0f
                );
                switch (t) {
                    case 0u: acc0 += delta; break;
                    case 1u: acc1 += delta; break;
                    case 2u: acc2 += delta; break;
                    case 3u: acc3 += delta; break;
                    case 4u: acc4 += delta; break;
                    case 5u: acc5 += delta; break;
                    case 6u: acc6 += delta; break;
                    default: acc7 += delta; break;
                }
            }
        }

        if (k_base + 256u < in_f) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    for (uint t = 0u; t < tok_cnt; ++t) {
        float v;
        switch (t) {
            case 0u: v = acc0; break;
            case 1u: v = acc1; break;
            case 2u: v = acc2; break;
            case 3u: v = acc3; break;
            case 4u: v = acc4; break;
            case 5u: v = acc5; break;
            case 6u: v = acc6; break;
            default: v = acc7; break;
        }
        v += simd_shuffle_xor(v, ushort(4));
        v += simd_shuffle_xor(v, ushort(2));
        v += simd_shuffle_xor(v, ushort(1));
        if (sub == 0u && valid_col) {
            const uint gp = tok_start + t;
            expert_y_bf16[ulong(gp) * ulong(p.hidden_size) + ulong(d_col)] =
                moeg_f32_to_bf16(v * grouped_weights[gp]);
        }
    }
}

// ===========================================================================
// Block-Level MoE Cumulative Top-K Routing-Mass Coreset Masking
// ===========================================================================

constant uint MOE_CORESET_MAX_INLINE_BLOCKS = 8u;
constant uint MOE_CORESET_MAX_BLOCK_LEN = 32u;
constant uint MOE_CORESET_MAX_TOPK = 16u;
constant uint MOE_CORESET_MAX_EXPERTS = 512u;
constant uint MOE_CORESET_MAX_SLOTS = MOE_CORESET_MAX_BLOCK_LEN * MOE_CORESET_MAX_TOPK;
constant uint MOE_CORESET_BITMASK_CAP_SLOTS = 128u;
constant uint MOE_CORESET_BITMASK_WORDS_PER_EXPERT = 4u;
constant uint MOE_CORESET_BITMASK_WORDS = 256u * MOE_CORESET_BITMASK_WORDS_PER_EXPERT;
constant uint MOE_CORESET_FLAG_USE_MASK_BUF = 1u << 0;

struct MoeBlockCoresetParams {
    uint num_blocks;
    uint block_len;
    uint num_experts;
    uint top_k;
    float top_p;
    float eps;
    uint flags;
    uint pad0;
    uint inline_valid_masks[MOE_CORESET_MAX_INLINE_BLOCKS];
};

MOEG_INLINE bool moeg_f32_is_finite_bits(float x) {
    return (as_type<uint>(x) & 0x7F800000u) != 0x7F800000u;
}

MOEG_INLINE void moeg_coreset_bitonic_intra_sg(thread float& val,
                                               thread uint& id,
                                               uint idx,
                                               uint k_start,
                                               uint k_end) {
    for (uint k = k_start; k <= k_end; k <<= 1u) {
        const bool dir_asc = (idx & k) == 0u;
        for (uint j = min(k >> 1u, 16u); j >= 1u; j >>= 1u) {
            const float o_val = simd_shuffle_xor(val, ushort(j));
            const uint o_id = simd_shuffle_xor(id, ushort(j));
            const bool is_hi = (idx & j) != 0u;
            const bool b_before_a = (o_val > val) || (o_val == val && o_id < id);
            const bool should_swap = (dir_asc != is_hi) ? b_before_a : !b_before_a;
            if (should_swap) {
                val = o_val;
                id = o_id;
            }
        }
    }
}

MOEG_INLINE float4 moeg_coreset_load4(device const float* row,
                                      bool row_aligned16,
                                      uint base_eid,
                                      uint num_experts,
                                      thread uint& picked_mask,
                                      uint chunk_bit_shift) {
    if (row_aligned16 && base_eid + 3u < num_experts) {
        return reinterpret_cast<device const float4*>(row)[base_eid >> 2u];
    }
    const float neg_inf = as_type<float>(0xFF800000u);
    float4 out = float4(neg_inf);
    if (base_eid + 0u < num_experts) {
        out.x = row[base_eid + 0u];
    } else {
        picked_mask |= (1u << (chunk_bit_shift + 0u));
    }
    if (base_eid + 1u < num_experts) {
        out.y = row[base_eid + 1u];
    } else {
        picked_mask |= (1u << (chunk_bit_shift + 1u));
    }
    if (base_eid + 2u < num_experts) {
        out.z = row[base_eid + 2u];
    } else {
        picked_mask |= (1u << (chunk_bit_shift + 2u));
    }
    if (base_eid + 3u < num_experts) {
        out.w = row[base_eid + 3u];
    } else {
        picked_mask |= (1u << (chunk_bit_shift + 3u));
    }
    return out;
}

MOEG_INLINE void moeg_coreset_max4(float4 z,
                                     uint picked4,
                                     thread float& local_max,
                                     thread bool& has_finite) {
    if ((picked4 & 1u) == 0u && moeg_f32_is_finite_bits(z.x)) {
        local_max = has_finite ? max(local_max, z.x) : z.x;
        has_finite = true;
    }
    if ((picked4 & 2u) == 0u && moeg_f32_is_finite_bits(z.y)) {
        local_max = has_finite ? max(local_max, z.y) : z.y;
        has_finite = true;
    }
    if ((picked4 & 4u) == 0u && moeg_f32_is_finite_bits(z.z)) {
        local_max = has_finite ? max(local_max, z.z) : z.z;
        has_finite = true;
    }
    if ((picked4 & 8u) == 0u && moeg_f32_is_finite_bits(z.w)) {
        local_max = has_finite ? max(local_max, z.w) : z.w;
        has_finite = true;
    }
}

MOEG_INLINE float4 moeg_coreset_exp4(float4 z,
                                     uint picked4,
                                     float sg_max,
                                     thread float& local_sum) {
    float4 p = float4(0.0f);
    if ((picked4 & 1u) == 0u && moeg_f32_is_finite_bits(z.x)) {
        p.x = precise::exp(z.x - sg_max);
        local_sum += p.x;
    }
    if ((picked4 & 2u) == 0u && moeg_f32_is_finite_bits(z.y)) {
        p.y = precise::exp(z.y - sg_max);
        local_sum += p.y;
    }
    if ((picked4 & 4u) == 0u && moeg_f32_is_finite_bits(z.z)) {
        p.z = precise::exp(z.z - sg_max);
        local_sum += p.z;
    }
    if ((picked4 & 8u) == 0u && moeg_f32_is_finite_bits(z.w)) {
        p.w = precise::exp(z.w - sg_max);
        local_sum += p.w;
    }
    return p;
}

MOEG_INLINE void moeg_coreset_pick4(float4 z,
                                      uint picked4,
                                      uint base_eid,
                                      thread float& best_val,
                                      thread uint& best_id,
                                      thread bool& best_valid) {
    if ((picked4 & 1u) == 0u) {
        const uint eid = base_eid + 0u;
        if (!best_valid || z.x > best_val || (z.x == best_val && eid < best_id)) {
            best_val = z.x;
            best_id = eid;
            best_valid = true;
        }
    }
    if ((picked4 & 2u) == 0u) {
        const uint eid = base_eid + 1u;
        if (!best_valid || z.y > best_val || (z.y == best_val && eid < best_id)) {
            best_val = z.y;
            best_id = eid;
            best_valid = true;
        }
    }
    if ((picked4 & 4u) == 0u) {
        const uint eid = base_eid + 2u;
        if (!best_valid || z.z > best_val || (z.z == best_val && eid < best_id)) {
            best_val = z.z;
            best_id = eid;
            best_valid = true;
        }
    }
    if ((picked4 & 8u) == 0u) {
        const uint eid = base_eid + 3u;
        if (!best_valid || z.w > best_val || (z.w == best_val && eid < best_id)) {
            best_val = z.w;
            best_id = eid;
            best_valid = true;
        }
    }
}

MOEG_INLINE float moeg_coreset_lane_prob4(float4 p, uint q) {
    if (q == 0u) {
        return p.x;
    }
    if (q == 1u) {
        return p.y;
    }
    if (q == 2u) {
        return p.z;
    }
    return p.w;
}

template <uint N_SORT>
MOEG_INLINE void moe_block_coreset_mask_impl(device const float* in_logits,
                                             device float* out_logits,
                                             constant MoeBlockCoresetParams& p,
                                             threadgroup uint* tg_win_id,
                                             threadgroup float* tg_win_prob,
                                             threadgroup atomic_uint* tg_expert_slots,
                                             threadgroup float* tg_vals,
                                             threadgroup uint* tg_ids,
                                             threadgroup uchar4* tg_allowed4,
                                             threadgroup float* tg_simd,
                                             threadgroup uint* tg_simd_u0,
                                             threadgroup uint* tg_simd_u1,
                                             uint b,
                                             uint mask,
                                             uint tid) {
    constexpr uint TG_THREADS = 256u;
    constexpr uint NUM_SGS = TG_THREADS >> 5u;
    constexpr uint ELEMS = N_SORT / TG_THREADS;

    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const uint k_sel = min(p.top_k, min(p.num_experts, MOE_CORESET_MAX_TOPK));
    const uint valid_tokens = uint(popcount(mask));
    const uint total_slots = valid_tokens * k_sel;
    const bool use_bitmask = (N_SORT <= 256u) && (total_slots <= MOE_CORESET_BITMASK_CAP_SLOTS);
    const ulong rows_base = ulong(b) * ulong(p.block_len);
    threadgroup uchar* tg_allowed = reinterpret_cast<threadgroup uchar*>(tg_allowed4);

    if (use_bitmask && tid < p.num_experts) {
        const uint base_w = tid * MOE_CORESET_BITMASK_WORDS_PER_EXPERT;
        #pragma unroll
        for (uint w = 0u; w < MOE_CORESET_BITMASK_WORDS_PER_EXPERT; ++w) {
            atomic_store_explicit(&tg_expert_slots[base_w + w], 0u, memory_order_relaxed);
        }
    }
    if (use_bitmask) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Step 1: Register-resident 1-SG-per-row FP32 softmax + top-k selection (ties -> smaller eid).
    const uint b0 = lane * 4u;
    const uint b1 = 128u + lane * 4u;
    const uint b2 = 256u + lane * 4u;
    const uint b3 = 384u + lane * 4u;

    for (uint v_idx = sg; v_idx < valid_tokens; v_idx += NUM_SGS) {
        uint rem_bits = mask;
        for (uint skip = 0u; skip < v_idx; ++skip) {
            rem_bits &= (rem_bits - 1u);
        }
        const uint t = uint(ctz(rem_bits));
        const uint slot_base = v_idx * k_sel;

        device const float* row = in_logits + (rows_base + ulong(t)) * ulong(p.num_experts);
        const bool row_aligned16 = (reinterpret_cast<ulong>(row) & 15ul) == 0ul;

        uint picked_mask = 0u;
        const float4 z0 =
            moeg_coreset_load4(row, row_aligned16, b0, p.num_experts, picked_mask, 0u);
        const float4 z1 =
            moeg_coreset_load4(row, row_aligned16, b1, p.num_experts, picked_mask, 4u);
        const float4 z2 = (N_SORT > 256u)
            ? moeg_coreset_load4(row, row_aligned16, b2, p.num_experts, picked_mask, 8u)
            : float4(0.0f);
        const float4 z3 = (N_SORT > 256u)
            ? moeg_coreset_load4(row, row_aligned16, b3, p.num_experts, picked_mask, 12u)
            : float4(0.0f);

        float local_max = as_type<float>(0xFF800000u);
        bool has_finite = false;
        moeg_coreset_max4(z0, picked_mask & 15u, local_max, has_finite);
        moeg_coreset_max4(z1, (picked_mask >> 4u) & 15u, local_max, has_finite);
        if (N_SORT > 256u) {
            moeg_coreset_max4(z2, (picked_mask >> 8u) & 15u, local_max, has_finite);
            moeg_coreset_max4(z3, (picked_mask >> 12u) & 15u, local_max, has_finite);
        }

        // Reduce finite maximum across the simdgroup without -ffast-math -INF collapse.
        float sg_max = local_max;
        bool sg_has_finite = has_finite;
        #pragma unroll
        for (ushort m = 16u; m >= 1u; m >>= 1u) {
            const float o_max = simd_shuffle_xor(sg_max, m);
            const bool o_fin = simd_shuffle_xor(sg_has_finite ? 1u : 0u, m) != 0u;
            if (o_fin && (!sg_has_finite || o_max > sg_max)) {
                sg_max = o_max;
                sg_has_finite = true;
            }
        }

        float4 p0 = float4(0.0f);
        float4 p1 = float4(0.0f);
        float4 p2 = float4(0.0f);
        float4 p3 = float4(0.0f);
        if (sg_has_finite) {
            float local_sum = 0.0f;
            p0 = moeg_coreset_exp4(z0, picked_mask & 15u, sg_max, local_sum);
            p1 = moeg_coreset_exp4(z1, (picked_mask >> 4u) & 15u, sg_max, local_sum);
            if (N_SORT > 256u) {
                p2 = moeg_coreset_exp4(z2, (picked_mask >> 8u) & 15u, sg_max, local_sum);
                p3 = moeg_coreset_exp4(z3, (picked_mask >> 12u) & 15u, sg_max, local_sum);
            }
            const float sum_exp = simd_sum(local_sum);
            const float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
            p0 *= inv_sum;
            p1 *= inv_sum;
            if (N_SORT > 256u) {
                p2 *= inv_sum;
                p3 *= inv_sum;
            }
        }

        for (uint r = 0u; r < k_sel; ++r) {
            float best_val = as_type<float>(0xFF800000u);
            uint best_id = 0xFFFFFFFFu;
            bool best_valid = false;
            moeg_coreset_pick4(z0, picked_mask & 15u, b0, best_val, best_id, best_valid);
            moeg_coreset_pick4(z1, (picked_mask >> 4u) & 15u, b1, best_val, best_id, best_valid);
            if (N_SORT > 256u) {
                moeg_coreset_pick4(
                    z2, (picked_mask >> 8u) & 15u, b2, best_val, best_id, best_valid);
                moeg_coreset_pick4(
                    z3, (picked_mask >> 12u) & 15u, b3, best_val, best_id, best_valid);
            }
            #pragma unroll
            for (ushort m = 16u; m >= 1u; m >>= 1u) {
                const float o_val = simd_shuffle_xor(best_val, m);
                const uint o_id = simd_shuffle_xor(best_id, m);
                const bool o_valid = simd_shuffle_xor(best_valid ? 1u : 0u, m) != 0u;
                if (o_valid
                    && (!best_valid || o_val > best_val || (o_val == best_val && o_id < best_id))) {
                    best_val = o_val;
                    best_id = o_id;
                    best_valid = true;
                }
            }

            const uint win_lane = (best_id >> 2u) & 31u;
            const uint win_slot = ((best_id >> 7u) << 2u) | (best_id & 3u);
            const uint win_chunk = win_slot >> 2u;
            const uint win_sub = win_slot & 3u;
            float my_win_prob = 0.0f;
            if (win_chunk == 0u) {
                my_win_prob = moeg_coreset_lane_prob4(p0, win_sub);
            } else if (win_chunk == 1u) {
                my_win_prob = moeg_coreset_lane_prob4(p1, win_sub);
            } else if (N_SORT > 256u && win_chunk == 2u) {
                my_win_prob = moeg_coreset_lane_prob4(p2, win_sub);
            } else if (N_SORT > 256u) {
                my_win_prob = moeg_coreset_lane_prob4(p3, win_sub);
            }
            const float bcast_prob =
                simd_broadcast(my_win_prob, ushort(best_valid ? win_lane : 0u));
            const float win_prob = best_valid ? bcast_prob : 0.0f;
            if (best_valid && lane == win_lane) {
                picked_mask |= (1u << win_slot);
            }
            if (lane == 0u) {
                const uint slot = slot_base + r;
                if (use_bitmask) {
                    tg_win_prob[slot] = win_prob;
                    if (best_valid) {
                        atomic_fetch_or_explicit(
                            &tg_expert_slots[best_id * MOE_CORESET_BITMASK_WORDS_PER_EXPERT
                                             + (slot >> 5u)],
                            1u << (slot & 31u),
                            memory_order_relaxed);
                    }
                } else {
                    tg_win_id[slot] = best_valid ? best_id : 0xFFFFFFFFu;
                    tg_win_prob[slot] = win_prob;
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 2: Deterministic ascending-slot FP32 accumulation + active-only prefix compaction.
    float e_total0 = 0.0f;
    float e_total1 = 0.0f;
    if (use_bitmask) {
        if (tid < p.num_experts) {
            const uint base_w = tid * MOE_CORESET_BITMASK_WORDS_PER_EXPERT;
            #pragma unroll
            for (uint w = 0u; w < MOE_CORESET_BITMASK_WORDS_PER_EXPERT; ++w) {
                uint bits = atomic_load_explicit(&tg_expert_slots[base_w + w], memory_order_relaxed);
                const uint base_slot = w * 32u;
                while (bits != 0u) {
                    const uint bit = uint(ctz(bits));
                    bits &= (bits - 1u);
                    e_total0 += tg_win_prob[base_slot + bit];
                }
            }
        }
    } else {
        if (tid < p.num_experts) {
            for (uint s = 0u; s < total_slots; ++s) {
                if (tg_win_id[s] == tid) {
                    e_total0 += tg_win_prob[s];
                }
            }
        }
        if (ELEMS > 1u && (tid + TG_THREADS) < p.num_experts) {
            const uint eid1 = tid + TG_THREADS;
            for (uint s = 0u; s < total_slots; ++s) {
                if (tg_win_id[s] == eid1) {
                    e_total1 += tg_win_prob[s];
                }
            }
        }
    }

    const float sg_mass = simd_sum(e_total0 + e_total1);
    if (lane == 0u) {
        tg_simd[sg] = sg_mass;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float total_mass = simd_sum((lane < NUM_SGS) ? tg_simd[lane] : 0.0f);
    const float denom = max(total_mass, p.eps);
    const float m0 = (tid < p.num_experts) ? (e_total0 / denom) : 0.0f;
    const bool act0 = (m0 > 0.0f);
    const uint eid1 = tid + TG_THREADS;
    const float m1 = (ELEMS > 1u && eid1 < p.num_experts) ? (e_total1 / denom) : 0.0f;
    const bool act1 = (m1 > 0.0f);

    if (tid < p.num_experts) {
        tg_allowed[tid] = act0 ? uchar(0u) : uchar(2u);
    }
    if (ELEMS > 1u && eid1 < p.num_experts) {
        tg_allowed[eid1] = act1 ? uchar(0u) : uchar(2u);
    }

    const uint a0_u = act0 ? 1u : 0u;
    const uint sg_excl0 = simd_prefix_exclusive_sum(a0_u);
    const uint sg_cnt0 = simd_sum(a0_u);
    if (lane == 0u) {
        tg_simd_u0[sg] = sg_cnt0;
    }
    uint sg_excl1 = 0u;
    if (ELEMS > 1u) {
        const uint a1_u = act1 ? 1u : 0u;
        sg_excl1 = simd_prefix_exclusive_sum(a1_u);
        const uint sg_cnt1 = simd_sum(a1_u);
        if (lane == 0u) {
            tg_simd_u1[sg] = sg_cnt1;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint pass0_tot = 0u;
    uint base0 = 0u;
    #pragma unroll
    for (uint s = 0u; s < NUM_SGS; ++s) {
        const uint cnt = tg_simd_u0[s];
        if (s < sg) {
            base0 += cnt;
        }
        pass0_tot += cnt;
    }
    uint active_count = pass0_tot;
    uint base1 = pass0_tot;
    if (ELEMS > 1u) {
        uint pass1_tot = 0u;
        #pragma unroll
        for (uint s = 0u; s < NUM_SGS; ++s) {
            const uint cnt = tg_simd_u1[s];
            if (s < sg) {
                base1 += cnt;
            }
            pass1_tot += cnt;
        }
        active_count += pass1_tot;
    }

    bool allow_zero = false;
    if (active_count == 0u) {
        if (tid < p.num_experts) {
            tg_allowed[tid] = (tid == 0u || 0.0f < p.top_p) ? uchar(1u) : uchar(0u);
        }
        if (ELEMS > 1u && eid1 < p.num_experts) {
            tg_allowed[eid1] = (0.0f < p.top_p) ? uchar(1u) : uchar(0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        uint n_active = 32u;
        if (active_count > 256u) {
            n_active = 512u;
        } else if (active_count > 128u) {
            n_active = 256u;
        } else if (active_count > 64u) {
            n_active = 128u;
        } else if (active_count > 32u) {
            n_active = 64u;
        }

        if (act0) {
            const uint dst0 = base0 + sg_excl0;
            tg_vals[dst0] = m0;
            tg_ids[dst0] = tid;
        }
        if (ELEMS > 1u && act1) {
            const uint dst1 = base1 + sg_excl1;
            tg_vals[dst1] = m1;
            tg_ids[dst1] = eid1;
        }
        if (tid >= active_count && tid < n_active) {
            tg_vals[tid] = -1.0f;
            tg_ids[tid] = p.num_experts + tid;
        }
        if (n_active == 512u && eid1 >= active_count) {
            tg_vals[eid1] = -1.0f;
            tg_ids[eid1] = p.num_experts + eid1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Step 3: Active-only stable bitonic sort on (mass DESC, eid ASC) with intra-SG shuffles.
        float va0 = 0.0f;
        uint ia0 = 0u;
        float va1 = 0.0f;
        uint ia1 = 0u;

        if (tid < n_active) {
            va0 = tg_vals[tid];
            ia0 = tg_ids[tid];
            moeg_coreset_bitonic_intra_sg(va0, ia0, tid, 2u, 32u);
        }
        if (n_active == 512u) {
            va1 = tg_vals[eid1];
            ia1 = tg_ids[eid1];
            moeg_coreset_bitonic_intra_sg(va1, ia1, eid1, 2u, 32u);
        }
        if (n_active > 32u) {
            if (tid < n_active) {
                tg_vals[tid] = va0;
                tg_ids[tid] = ia0;
            }
            if (n_active == 512u) {
                tg_vals[eid1] = va1;
                tg_ids[eid1] = ia1;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint k = 64u; k <= n_active; k <<= 1u) {
                for (uint j = k >> 1u; j >= 32u; j >>= 1u) {
                    if (tid < n_active) {
                        const uint ixj = tid ^ j;
                        if (ixj > tid) {
                            const bool ascending_dir = (tid & k) == 0u;
                            const float va = tg_vals[tid];
                            const uint ia = tg_ids[tid];
                            const float vb = tg_vals[ixj];
                            const uint ib = tg_ids[ixj];
                            const bool b_before_a = (vb > va) || (vb == va && ib < ia);
                            const bool should_swap = ascending_dir ? b_before_a : !b_before_a;
                            if (should_swap) {
                                tg_vals[tid] = vb;
                                tg_ids[tid] = ib;
                                tg_vals[ixj] = va;
                                tg_ids[ixj] = ia;
                            }
                        }
                    }
                    if (n_active == 512u) {
                        const uint ixj1 = eid1 ^ j;
                        if (ixj1 > eid1) {
                            const bool ascending_dir = (eid1 & k) == 0u;
                            const float va = tg_vals[eid1];
                            const uint ia = tg_ids[eid1];
                            const float vb = tg_vals[ixj1];
                            const uint ib = tg_ids[ixj1];
                            const bool b_before_a = (vb > va) || (vb == va && ib < ia);
                            const bool should_swap = ascending_dir ? b_before_a : !b_before_a;
                            if (should_swap) {
                                tg_vals[eid1] = vb;
                                tg_ids[eid1] = ib;
                                tg_vals[ixj1] = va;
                                tg_ids[ixj1] = ia;
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }

                if (tid < n_active) {
                    va0 = tg_vals[tid];
                    ia0 = tg_ids[tid];
                    moeg_coreset_bitonic_intra_sg(va0, ia0, tid, k, k);
                }
                if (n_active == 512u) {
                    va1 = tg_vals[eid1];
                    ia1 = tg_ids[eid1];
                    moeg_coreset_bitonic_intra_sg(va1, ia1, eid1, k, k);
                }
                if (k < n_active) {
                    if (tid < n_active) {
                        tg_vals[tid] = va0;
                        tg_ids[tid] = ia0;
                    }
                    if (n_active == 512u) {
                        tg_vals[eid1] = va1;
                        tg_ids[eid1] = ia1;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }

        // Step 4: Exclusive cumulative mass scan over active experts + explicit rank-0 retention.
        const float my_val0 = (tid < active_count) ? va0 : 0.0f;
        const float sg_excl_m0 = simd_prefix_exclusive_sum(my_val0);
        const float sg_tot_m0 = simd_sum(my_val0);
        if (lane == 0u) {
            tg_simd[sg] = sg_tot_m0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float prefix_base_m0 = 0.0f;
        float total_sorted_mass = 0.0f;
        #pragma unroll
        for (uint s = 0u; s < NUM_SGS; ++s) {
            const float v = tg_simd[s];
            if (s < sg) {
                prefix_base_m0 += v;
            }
            total_sorted_mass += v;
        }
        if (tid < active_count) {
            const float excl = prefix_base_m0 + sg_excl_m0;
            const bool keep = (tid == 0u) || (excl < p.top_p);
            tg_allowed[ia0] = keep ? uchar(1u) : uchar(0u);
        }

        if (active_count > TG_THREADS) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float my_val1 = (eid1 < active_count) ? va1 : 0.0f;
            const float sg_excl_m1 = simd_prefix_exclusive_sum(my_val1);
            const float sg_tot_m1 = simd_sum(my_val1);
            if (lane == 0u) {
                tg_simd[sg] = sg_tot_m1;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float prefix_base_m1 = total_sorted_mass;
            #pragma unroll
            for (uint s = 0u; s < NUM_SGS; ++s) {
                const float v = tg_simd[s];
                if (s < sg) {
                    prefix_base_m1 += v;
                }
                total_sorted_mass += v;
            }
            if (eid1 < active_count) {
                const float excl = prefix_base_m1 + sg_excl_m1;
                const bool keep = (excl < p.top_p);
                tg_allowed[ia1] = keep ? uchar(1u) : uchar(0u);
            }
        }

        allow_zero = (total_sorted_mass < p.top_p);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Step 5: Vectorized uchar4 / float4 mask write (and copy+mask when out_logits != in_logits).
    const bool in_place = (static_cast<device const float*>(out_logits) == in_logits);
    const float neg_inf = as_type<float>(0xFF800000u);
    const uint vec4_count = p.num_experts >> 2u;
    const uint vec4_end = vec4_count << 2u;

    for (uint t = sg; t < p.block_len; t += NUM_SGS) {
        const bool valid_row = ((mask >> t) & 1u) != 0u;
        if (!valid_row && in_place) {
            continue;
        }
        const ulong row_off = (rows_base + ulong(t)) * ulong(p.num_experts);
        device const float* row_in = in_logits + row_off;
        device float* row_out = out_logits + row_off;
        const bool out_aligned16 = (reinterpret_cast<ulong>(row_out) & 15ul) == 0ul;
        const bool in_aligned16 = (reinterpret_cast<ulong>(row_in) & 15ul) == 0ul;

        if (!valid_row) {
            if (out_aligned16 && in_aligned16) {
                device const float4* in4 = reinterpret_cast<device const float4*>(row_in);
                device float4* out4 = reinterpret_cast<device float4*>(row_out);
                for (uint c4 = lane; c4 < vec4_count; c4 += 32u) {
                    out4[c4] = in4[c4];
                }
            } else {
                for (uint c = lane; c < vec4_end; c += 32u) {
                    row_out[c] = row_in[c];
                }
            }
            for (uint c = vec4_end + lane; c < p.num_experts; c += 32u) {
                row_out[c] = row_in[c];
            }
            continue;
        }

        for (uint c4 = lane; c4 < vec4_count; c4 += 32u) {
            const uchar4 st4 = tg_allowed4[c4];
            const bool a0 = (st4.x == 1u) || (st4.x == 2u && allow_zero);
            const bool a1 = (st4.y == 1u) || (st4.y == 2u && allow_zero);
            const bool a2 = (st4.z == 1u) || (st4.z == 2u && allow_zero);
            const bool a3 = (st4.w == 1u) || (st4.w == 2u && allow_zero);

            if (in_place) {
                if (!a0 && !a1 && !a2 && !a3 && out_aligned16) {
                    reinterpret_cast<device float4*>(row_out)[c4] = float4(neg_inf);
                } else if (!(a0 && a1 && a2 && a3)) {
                    const uint c = c4 << 2u;
                    if (!a0) {
                        row_out[c + 0u] = neg_inf;
                    }
                    if (!a1) {
                        row_out[c + 1u] = neg_inf;
                    }
                    if (!a2) {
                        row_out[c + 2u] = neg_inf;
                    }
                    if (!a3) {
                        row_out[c + 3u] = neg_inf;
                    }
                }
            } else {
                float4 vals;
                if (!a0 && !a1 && !a2 && !a3) {
                    vals = float4(neg_inf);
                } else {
                    if (in_aligned16) {
                        vals = reinterpret_cast<device const float4*>(row_in)[c4];
                    } else {
                        const uint c = c4 << 2u;
                        vals = float4(
                            row_in[c + 0u], row_in[c + 1u], row_in[c + 2u], row_in[c + 3u]);
                    }
                    if (!a0) {
                        vals.x = neg_inf;
                    }
                    if (!a1) {
                        vals.y = neg_inf;
                    }
                    if (!a2) {
                        vals.z = neg_inf;
                    }
                    if (!a3) {
                        vals.w = neg_inf;
                    }
                }
                if (out_aligned16) {
                    reinterpret_cast<device float4*>(row_out)[c4] = vals;
                } else {
                    const uint c = c4 << 2u;
                    row_out[c + 0u] = vals.x;
                    row_out[c + 1u] = vals.y;
                    row_out[c + 2u] = vals.z;
                    row_out[c + 3u] = vals.w;
                }
            }
        }

        for (uint c = vec4_end + lane; c < p.num_experts; c += 32u) {
            const uchar st = tg_allowed[c];
            const bool allow = (st == 1u) || (st == 2u && allow_zero);
            if (!allow) {
                row_out[c] = neg_inf;
            } else if (!in_place) {
                row_out[c] = row_in[c];
            }
        }
    }
}

kernel void moe_block_coreset_mask_f32(device const float* in_logits [[buffer(0)]],
                                       device float* out_logits [[buffer(1)]],
                                       device const uint* valid_masks_buf [[buffer(2)]],
                                       constant MoeBlockCoresetParams& p [[buffer(3)]],
                                       uint b [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]]) {
    if (b >= p.num_blocks
        || p.block_len == 0u
        || p.block_len > MOE_CORESET_MAX_BLOCK_LEN
        || p.num_experts == 0u
        || p.num_experts > MOE_CORESET_MAX_EXPERTS
        || p.top_k == 0u
        || p.top_k > MOE_CORESET_MAX_TOPK) {
        return;
    }

    const bool use_mask_buf = (p.flags & MOE_CORESET_FLAG_USE_MASK_BUF) != 0u;
    if (!use_mask_buf && b >= MOE_CORESET_MAX_INLINE_BLOCKS) {
        return;
    }
    const uint raw_mask = use_mask_buf ? valid_masks_buf[b] : p.inline_valid_masks[b];
    const uint mask = (p.block_len >= 32u) ? raw_mask : (raw_mask & ((1u << p.block_len) - 1u));
    const uint tg_threads = 256u;

    if (mask == 0u || p.top_p >= 1.0f) {
        if (static_cast<device const float*>(out_logits) != in_logits) {
            const ulong rows_base = ulong(b) * ulong(p.block_len);
            const ulong block_off = rows_base * ulong(p.num_experts);
            device const float* blk_in = in_logits + block_off;
            device float* blk_out = out_logits + block_off;
            const uint elems = p.block_len * p.num_experts;
            if (((reinterpret_cast<ulong>(blk_in) & 15ul) == 0ul)
                && ((reinterpret_cast<ulong>(blk_out) & 15ul) == 0ul)) {
                const uint vec4_elems = elems >> 2u;
                device const float4* in4 = reinterpret_cast<device const float4*>(blk_in);
                device float4* out4 = reinterpret_cast<device float4*>(blk_out);
                for (uint idx = tid; idx < vec4_elems; idx += tg_threads) {
                    out4[idx] = in4[idx];
                }
                for (uint idx = (vec4_elems << 2u) + tid; idx < elems; idx += tg_threads) {
                    blk_out[idx] = blk_in[idx];
                }
            } else {
                for (uint idx = tid; idx < elems; idx += tg_threads) {
                    blk_out[idx] = blk_in[idx];
                }
            }
        }
        return;
    }

    threadgroup uint tg_win_id[MOE_CORESET_MAX_SLOTS];
    threadgroup float tg_win_prob[MOE_CORESET_MAX_SLOTS];
    threadgroup atomic_uint tg_expert_slots[MOE_CORESET_BITMASK_WORDS];
    threadgroup float tg_vals[MOE_CORESET_MAX_EXPERTS];
    threadgroup uint tg_ids[MOE_CORESET_MAX_EXPERTS];
    threadgroup uchar4 tg_allowed4[MOE_CORESET_MAX_EXPERTS / 4u];
    threadgroup float tg_simd[16];
    threadgroup uint tg_simd_u0[16];
    threadgroup uint tg_simd_u1[16];

    if (p.num_experts <= 256u) {
        moe_block_coreset_mask_impl<256u>(
            in_logits, out_logits, p,
            tg_win_id, tg_win_prob, tg_expert_slots,
            tg_vals, tg_ids, tg_allowed4, tg_simd, tg_simd_u0, tg_simd_u1,
            b, mask, tid);
    } else {
        moe_block_coreset_mask_impl<512u>(
            in_logits, out_logits, p,
            tg_win_id, tg_win_prob, tg_expert_slots,
            tg_vals, tg_ids, tg_allowed4, tg_simd, tg_simd_u0, tg_simd_u1,
            b, mask, tid);
    }
}
