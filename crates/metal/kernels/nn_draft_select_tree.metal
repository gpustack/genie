// Single-threadgroup GPU speculative draft tree selector (`draft_select_tree_gpu`).
//
// Consumes the compact per-lane candidate IDs, unary scores, and pair tables
// produced by block-diffusion drafting directly on the device, and builds the
// canonicalized verification tree without host readback:
//   - Greedy (`temperature <= 0`): best-first calibrated tree growth + optional
//     suffix-lookup chain merge, canonicalized longest-spine-first.
//   - Stochastic (`temperature > 0`): exact 4-child without-replacement
//     Gumbel-top-k (`ln(q_T) + G`) tree growth + optional suffix-lookup merge,
//     canonicalized primary-child-first, additionally emitting the packed
//     `SpecTreeRejectMeta` buffer consumed directly by `sample_topk32_tree_reject`.
//
// Portable Metal 3.1 compute kernel (Apple7-Apple10+):
//   - 1 threadgroup of 32 threads (1 simdgroup) per lane, ~5 KiB TG SRAM.
//   - Zero device-stack allocas: all tree rows, 16-lane register priority
//     queues, 4-step greedy top-4 extraction, slim 16-lane bitonic sort,
//     softmax/nucleus/min-p filtering, and Gumbel-top-4 draws run in registers.
//   - On-demand expansion computes only the <= 15 expanded parent rows instead
//     of all `slots * top_k` lattice entries.

#include <metal_stdlib>

using namespace metal;

constant uint DST_TG_THREADS = 32u;
constant uint DST_MAX_WIDTH = 16u;
constant uint DST_MAX_NODES = 15u;
constant uint DST_MAX_POSITIONS = 15u;
constant uint DST_MAX_TOP_K = 16u;
constant uint DST_MAX_POOL_CANDS = 18u; // <= 16 drafter candidates + 1 suffix-lookup token
constant uint DST_MAX_CHILDREN = 4u;
constant uint DST_MAX_GREEDY_ROW_CHILDREN = 5u; // <= 4 draft + 1 separate lookup
constant uint DST_CAL_POSITIONS = 7u;
constant uint DST_MAX_SPEC_CANDS = 32u;
constant uchar DST_NO_CAND = 0xFFu;

// Byte offsets inside one lane's packed `SpecTreeRejectMeta` region (4608 bytes):
//   [   0..2048) cand_ids   : uint[16][32]
//   [2048..4096) cand_probs : float[16][32]
//   [4096..4224) edge_meta  : uint2[16]     (child_row, cand_slot)
//   [4224..4480) row_meta   : uint4[16]     (num_cands, num_children, edge_offset, depth)
//   [4480..4608) row_steps  : ulong[16]     (step_base + depth)
constant ulong DST_SPEC_META_CAND_IDS_OFF = 0ul;
constant ulong DST_SPEC_META_CAND_PROBS_OFF = 2048ul;
constant ulong DST_SPEC_META_EDGE_META_OFF = 4096ul;
constant ulong DST_SPEC_META_ROW_META_OFF = 4224ul;
constant ulong DST_SPEC_META_ROW_STEPS_OFF = 4480ul;
constant ulong DST_SPEC_META_STRIDE_BYTES = 4608ul;

constant uint DST_MAX_EOS_MASK = 8u;

// Host-staged per-lane descriptor (exact 304 bytes, matching Rust `DraftSelectTreeLaneDesc`).
struct DraftSelectTreeLaneDesc {
    ulong seed;
    ulong step_base;
    uint anchor;
    uint max_nodes;
    uint slots;
    uint top_k;
    float temperature;
    float top_p;
    float min_p;
    int sample_top_k;
    float softcap;
    uint softcap_mode;
    float calibration_slope;
    float calibration_intercepts[7];
    uint lookup_match_tokens;
    uint lookup_len;
    uint lookup_tokens[15];
    float lookup_rates[24]; // [depth_bucket: 6][agreement: 4]
    uint flags;             // bit 0: 1 = deterministic pre-sampling estimates (no Gumbel)
    float marginal_cost_floor;
    uint min_nodes;
    uint eos_mask_count;
    uint eos_mask_tokens[8];
    uint _eos_pad;
};

static_assert(sizeof(DraftSelectTreeLaneDesc) == 304,
              "DraftSelectTreeLaneDesc must be 304 bytes");

inline bool dst_is_masked_eos(device const DraftSelectTreeLaneDesc& desc, uint tok) {
    uint count = min(desc.eos_mask_count, DST_MAX_EOS_MASK);
    for (uint e = 0u; e < count; ++e) {
        if (desc.eos_mask_tokens[e] == tok) {
            return true;
        }
    }
    return false;
}

inline bool dst_is_finite(float f) {
    return (as_type<uint>(f) & 0x7F800000u) != 0x7F800000u;
}

inline uint dst_simd_ballot32(bool pred) {
    return uint(simd_vote::vote_t(simd_ballot(pred)));
}

// Exact IEEE-754 total-order key matching Rust `f32::total_cmp`.
inline uint dst_float_total_key(float f) {
    uint b = as_type<uint>(f);
    return ((b >> 31u) != 0u) ? ~b : (b | 0x80000000u);
}

inline float dst_total_key_to_float(uint k) {
    uint b = ((k & 0x80000000u) != 0u) ? (k & 0x7FFFFFFFu) : ~k;
    return as_type<float>(b);
}

inline float dst_score_edge(float u, float pair, float softcap, uint softcap_mode) {
    if (!(softcap > 0.0f) || !dst_is_finite(softcap)) {
        return u + pair;
    }
    if (softcap_mode == 0u) {
        return softcap * tanh(u / softcap) + pair;
    }
    float raw = u + pair;
    return softcap * tanh(raw / softcap);
}

inline float dst_cal_estimate(float slope, float intercept, float q) {
    if (!dst_is_finite(q) || q <= 0.0f) {
        return 0.0f;
    }
    float qc = clamp(q, 1.0e-6f, 1.0f - 1.0e-6f);
    float logit_q = log(qc / (1.0f - qc));
    float z = slope * logit_q + intercept;
    return 1.0f / (1.0f + exp(-z));
}

inline uint dst_lookup_depth_bucket(uint depth) {
    if (depth == 0u) {
        return 0u;
    }
    if (depth == 1u) {
        return 1u;
    }
    if (depth <= 3u) {
        return 2u;
    }
    if (depth <= 7u) {
        return 3u;
    }
    if (depth <= 15u) {
        return 4u;
    }
    return 5u;
}

inline ulong dst_tree_hash(ulong value) {
    value = (value ^ (value >> 30u)) * 0xBF58476D1CE4E5B9ul;
    value = (value ^ (value >> 27u)) * 0x94D049BB133111EBul;
    return value ^ (value >> 31u);
}

inline ulong dst_tree_root_key(ulong seed, ulong step_base) {
    return dst_tree_hash(seed ^ ((step_base + 1ul) * 0x9E3779B97F4A7C15ul));
}

inline ulong dst_tree_child_key(ulong parent_key, uint token) {
    return dst_tree_hash(parent_key + 0x9E3779B97F4A7C15ul * (ulong(token) + 1ul));
}

inline float dst_tree_gumbel(ulong row_key, uint token) {
    ulong h = dst_tree_hash(row_key ^ (0xD1B54A32D192ED03ul * (ulong(token) + 1ul)));
    float uniform = (float(h >> 41u) + 0.5f) * 0x1.0p-23f;
    return -log(-log(uniform));
}

// Slim 10-step register bitonic sort over lanes 0..16, descending by
// `(valid, key, -cand_idx)`.
inline void dst_bitonic_sort16_slim(uint lane,
                                    thread uint& key,
                                    thread uint& meta,
                                    thread uint& tok) {
    #define DST_BS_STEP(K, J)                                                                      \
        {                                                                                          \
            uint o_key = simd_shuffle_xor(key, (J));                                               \
            uint o_meta = simd_shuffle_xor(meta, (J));                                             \
            uint o_tok = simd_shuffle_xor(tok, (J));                                               \
            uint mv = meta >> 8u;                                                                  \
            uint ov = o_meta >> 8u;                                                                \
            uint mi = meta & 0xFFu;                                                                \
            uint oi = o_meta & 0xFFu;                                                              \
            bool o_better = (ov > mv) || (ov == mv && (o_key > key || (o_key == key && oi < mi))); \
            bool m_better = (mv > ov) || (mv == ov && (key > o_key || (key == o_key && mi < oi))); \
            bool ascending = ((lane & (K)) != 0u);                                                 \
            bool want_better = (lane < (lane ^ (J))) != ascending;                                 \
            if ((lane < 16u) && (want_better ? o_better : m_better)) {                             \
                key = o_key;                                                                       \
                meta = o_meta;                                                                     \
                tok = o_tok;                                                                       \
            }                                                                                      \
        }
    DST_BS_STEP(2u, 1u)
    DST_BS_STEP(4u, 2u)
    DST_BS_STEP(4u, 1u)
    DST_BS_STEP(8u, 4u)
    DST_BS_STEP(8u, 2u)
    DST_BS_STEP(8u, 1u)
    DST_BS_STEP(16u, 8u)
    DST_BS_STEP(16u, 4u)
    DST_BS_STEP(16u, 2u)
    DST_BS_STEP(16u, 1u)
    #undef DST_BS_STEP
}

struct DstGreedyChildEntry {
    float estimate;
    float cum_logp;
    uint seq;
    uint token;
    uint meta; // slot | (cand_opt << 8) | (on_lookup << 16)
};

inline bool dst_greedy_entry_better(DstGreedyChildEntry a, DstGreedyChildEntry b) {
    uint ka = dst_float_total_key(a.estimate);
    uint kb = dst_float_total_key(b.estimate);
    if (ka != kb) {
        return ka > kb;
    }
    uint la = dst_float_total_key(a.cum_logp);
    uint lb = dst_float_total_key(b.cum_logp);
    if (la != lb) {
        return la > lb;
    }
    return a.seq < b.seq;
}

struct DstGreedyState {
    DstGreedyChildEntry row_children[DST_MAX_WIDTH][DST_MAX_GREEDY_ROW_CHILDREN];
    uchar row_child_count[DST_MAX_WIDTH];
    uchar row_child_cursor[DST_MAX_WIDTH];
    // Threadgroup scratch for zero-alloca top-4 extraction & spine reversal.
    uint drawn_tok[DST_MAX_CHILDREN];
    uchar drawn_idx[DST_MAX_CHILDREN];
    float drawn_rate[DST_MAX_CHILDREN];
    float drawn_lp[DST_MAX_CHILDREN];
    uint spine[DST_MAX_WIDTH];
};

struct DstStochState {
    uint pool_tok[DST_MAX_WIDTH][DST_MAX_POOL_CANDS];
    float pool_rem_w[DST_MAX_WIDTH][DST_MAX_POOL_CANDS];
    uchar pool_cand_opt[DST_MAX_WIDTH][DST_MAX_POOL_CANDS];
    ulong pool_row_key[DST_MAX_WIDTH];
    float pool_drawn_est[DST_MAX_WIDTH][DST_MAX_CHILDREN];
    uchar pool_len[DST_MAX_WIDTH];
    uchar pool_drawn_len[DST_MAX_WIDTH];
    uchar pool_drawn[DST_MAX_WIDTH][DST_MAX_CHILDREN];
    uchar pool_slot[DST_MAX_WIDTH];
    uchar row_on_lookup[DST_MAX_WIDTH];
    uchar row_draft_expanded[DST_MAX_WIDTH];
    float edge_probs[DST_MAX_WIDTH][DST_MAX_POOL_CANDS];
    uchar edge_child_row[DST_MAX_WIDTH];
    uchar edge_cand_slot[DST_MAX_WIDTH];
    uchar row_edge_count[DST_MAX_WIDTH];
    uchar row_edge_ids[DST_MAX_WIDTH][DST_MAX_CHILDREN];
    uint compact_tok[DST_MAX_TOP_K];
    uchar compact_idx[DST_MAX_TOP_K];
    float compact_scaled[DST_MAX_TOP_K];
};

union DstModeWork {
    DstGreedyState greedy;
    DstStochState stoch;
};

inline float dst_lookup_chain_rate_simd(device const DraftSelectTreeLaneDesc& desc,
                                        device const uint* lane_ids,
                                        uint slot,
                                        uint slots,
                                        uint top_k,
                                        uint top_k_stride,
                                        uint lane) {
    uint ltok = desc.lookup_tokens[slot];
    uint agr = 3u;
    if (slot < slots && top_k > 0u) {
        bool in_slice = (lane < top_k);
        uint orig_tok = in_slice ? lane_ids[slot * top_k_stride + lane] : 0u;
        uint mask = dst_simd_ballot32(in_slice && orig_tok == ltok);
        if (mask != 0u) {
            agr = (ctz(mask) == 0u) ? 0u : 1u;
        } else {
            agr = 2u;
        }
    }
    return clamp(desc.lookup_rates[dst_lookup_depth_bucket(slot) * 4u + agr], 0.0f, 0.99f);
}

constant uint DST_FLAG_DETERMINISTIC_ESTIMATES = 1u;
constant uint DST_FLAG_LINEAR_CHAIN = 2u;
constant uint DST_FLAG_ALLOW_WIDE_LOOKUP = 4u;

inline float dst_linear_splitmix_unit(ulong seed, ulong step) {
    ulong z = dst_tree_hash(seed ^ (step * 0x9E3779B97F4A7C15ul) ^ 0xD1A5F1A5D1A5F1A5ul);
    return (float(z >> 41u) + 0.5f) * 0x1.0p-23f;
}

// Single-threadgroup-per-lane speculative draft tree builder.
//
// Dispatch: `(lanes, 1, 1)` threadgroups of `32` threads (1 simdgroup).
// `dispatch_meta = uint4(lanes, positions_stride, top_k_stride, emit_spec_meta)`.
kernel void draft_select_tree_gpu(device const uint* top_k_ids                [[buffer(0)]],
                                  device const float* unary                   [[buffer(1)]],
                                  device const float* pairs                   [[buffer(2)]],
                                  device const DraftSelectTreeLaneDesc* descs [[buffer(3)]],
                                  device uint* verify_tokens                  [[buffer(4)]],
                                  device int* verify_parent                   [[buffer(5)]],
                                  device uint* verify_depths                  [[buffer(6)]],
                                  device uint* verify_anc_masks               [[buffer(7)]],
                                  device uint* verify_width                   [[buffer(8)]],
                                  device uchar* spec_meta                     [[buffer(9)]],
                                  constant uint4& dispatch_meta               [[buffer(10)]],
                                  device float* verify_estimates              [[buffer(11)]],
                                  uint tg_id                                  [[threadgroup_position_in_grid]],
                                  uint lane                                   [[thread_index_in_threadgroup]]) {
    uint lanes = dispatch_meta.x;
    uint pos_stride = dispatch_meta.y;
    uint top_k_stride = dispatch_meta.z;
    bool emit_spec_meta = (dispatch_meta.w != 0u);
    if (tg_id >= lanes || lane >= DST_TG_THREADS) {
        return;
    }

    device const DraftSelectTreeLaneDesc& desc = descs[tg_id];

    threadgroup uint order[DST_MAX_WIDTH];
    threadgroup uint old_to_new[DST_MAX_WIDTH];
    threadgroup uint tg_raw_tokens[DST_MAX_WIDTH];
    threadgroup int tg_raw_parent[DST_MAX_WIDTH];
    threadgroup uint tg_raw_depths[DST_MAX_WIDTH];
    threadgroup float tg_raw_estimates[DST_MAX_WIDTH];
    threadgroup uint tg_out_masks[DST_MAX_WIDTH];
    threadgroup uint tg_row_edge_offset[DST_MAX_WIDTH];
    threadgroup DstModeWork work;

    uint max_nodes = min(desc.max_nodes, DST_MAX_NODES);
    uint slots = min(desc.slots, DST_MAX_POSITIONS);
    uint top_k = min(desc.top_k, DST_MAX_TOP_K);
    uint lookup_len = min(desc.lookup_len, DST_MAX_NODES);
    bool lookup_valid = (desc.lookup_match_tokens >= 3u) && (lookup_len > 0u);
    bool is_stochastic = (desc.temperature > 0.0f) && dst_is_finite(desc.temperature);
    bool sample_random = (desc.flags & DST_FLAG_DETERMINISTIC_ESTIMATES) == 0u;
    bool linear_chain = (desc.flags & DST_FLAG_LINEAR_CHAIN) != 0u;

    ulong lane_id_off = ulong(tg_id) * ulong(pos_stride) * ulong(top_k_stride);
    ulong lane_pair_off = lane_id_off * ulong(top_k_stride);
    device const uint* lane_ids = top_k_ids + lane_id_off;
    device const float* lane_unary = unary + lane_id_off;
    device const float* lane_pairs = pairs + lane_pair_off;

    if (linear_chain) {
        // Self-contained linear-chain selection mode (reuses `encode_batch_tree_scores`
        // inputs and emits the exact 4608-byte `SpecTreeRejectMeta` ABI without altering
        // non-causal tree behavior).
        uint out_base = tg_id * DST_MAX_WIDTH;
        uint w_lin = 1u;
        if (lane == 0u) {
            tg_raw_tokens[0] = desc.anchor;
            tg_raw_estimates[0] = 1.0f;
        }

        device uchar* meta_base = spec_meta + ulong(tg_id) * DST_SPEC_META_STRIDE_BYTES;
        device uint* meta_cand_ids =
            reinterpret_cast<device uint*>(meta_base + DST_SPEC_META_CAND_IDS_OFF);
        device float* meta_cand_probs =
            reinterpret_cast<device float*>(meta_base + DST_SPEC_META_CAND_PROBS_OFF);
        device uint2* meta_edge_meta =
            reinterpret_cast<device uint2*>(meta_base + DST_SPEC_META_EDGE_META_OFF);
        device uint4* meta_row_meta =
            reinterpret_cast<device uint4*>(meta_base + DST_SPEC_META_ROW_META_OFF);
        device ulong* meta_row_steps =
            reinterpret_cast<device ulong*>(meta_base + DST_SPEC_META_ROW_STEPS_OFF);

        bool has_lookup = (desc.lookup_match_tokens >= 3u) && (lookup_len > 0u);
        bool allow_wide = (desc.flags & DST_FLAG_ALLOW_WIDE_LOOKUP) != 0u;

        if (!is_stochastic) {
            uint prev_cand = 0u;
            uint max_draft_steps = min(max_nodes, slots);
            bool used_lookup = false;
            float lin_est = 1.0f;
            if (max_nodes > 0u && slots > 0u && top_k > 0u) {
                for (uint slot = 0u; slot < max_draft_steps; ++slot) {
                    uint u_base = slot * top_k_stride;
                    uint p_base = (slot * top_k_stride + prev_cand) * top_k_stride;
                    bool raw_active = (lane < top_k);
                    uint orig_tok = raw_active ? lane_ids[u_base + lane] : 0u;
                    bool active = raw_active && !dst_is_masked_eos(desc, orig_tok);
                    float s = active
                        ? dst_score_edge(
                            lane_unary[u_base + lane],
                            lane_pairs[p_base + lane],
                            desc.softcap,
                            desc.softcap_mode)
                        : -INFINITY;
                    float fin_s = (active && dst_is_finite(s)) ? s : -INFINITY;

                    float max_val = simd_max(fin_s);
                    float q = 0.0f;
                    if (dst_is_finite(max_val)) {
                        float e = (active && dst_is_finite(s)) ? exp(s - max_val) : 0.0f;
                        float sum_e = simd_sum(e);
                        q = (sum_e > 0.0f && dst_is_finite(sum_e)) ? (e / sum_e) : 0.0f;
                    } else if (active) {
                        q = 1.0f / float(top_k);
                    }

                    if (slot == 0u && has_lookup) {
                        uint ltok0 = desc.lookup_tokens[0];
                        float step0_prob = simd_sum((active && orig_tok == ltok0) ? q : 0.0f);
                        bool match_ok = (desc.lookup_match_tokens >= 10u)
                            || (desc.lookup_match_tokens >= 6u && step0_prob >= 0.05f)
                            || (desc.lookup_match_tokens >= 4u && step0_prob >= 0.18f)
                            || (desc.lookup_match_tokens >= 3u && step0_prob >= 0.25f);
                        bool wide_ok = allow_wide && (desc.lookup_match_tokens >= 4u) && match_ok;
                        bool short_ok = !wide_ok && match_ok;
                        if (wide_ok || short_ok) {
                            uint lcap = wide_ok
                                ? min(max_nodes, lookup_len)
                                : min(max_nodes, min(slots, lookup_len));
                            float l_est = 1.0f;
                            for (uint ls = 0u; ls < lcap; ++ls) {
                                float cr = dst_lookup_chain_rate_simd(
                                    desc, lane_ids, ls, slots, top_k, top_k_stride, lane);
                                l_est = min(l_est, l_est * cr);
                                if (lane == 0u) {
                                    tg_raw_tokens[1u + ls] = desc.lookup_tokens[ls];
                                    tg_raw_estimates[1u + ls] = l_est;
                                }
                            }
                            w_lin = 1u + lcap;
                            used_lookup = true;
                            break;
                        }
                    }

                    uint skey = (active && dst_is_finite(s)) ? dst_float_total_key(s) : 0u;
                    uint valid_mask = dst_simd_ballot32(active && dst_is_finite(s));
                    if (valid_mask == 0u) {
                        break;
                    }
                    uint best_k = simd_max((active && dst_is_finite(s)) ? skey : 0u);
                    uint win = ctz(dst_simd_ballot32(active && dst_is_finite(s) && skey == best_k));
                    uint chosen_tok = simd_broadcast(orig_tok, ushort(win));
                    float chosen_q = simd_broadcast(q, ushort(win));
                    uint cal_slot = min(slot, DST_CAL_POSITIONS - 1u);
                    float dr = dst_cal_estimate(
                        desc.calibration_slope, desc.calibration_intercepts[cal_slot], chosen_q);
                    lin_est = min(lin_est, lin_est * clamp(dr, 0.0f, 1.0f));
                    if (lane == 0u) {
                        tg_raw_tokens[w_lin] = chosen_tok;
                        tg_raw_estimates[w_lin] = lin_est;
                    }
                    w_lin += 1u;
                    prev_cand = win;
                }
            }
            (void)used_lookup;
            if (emit_spec_meta && lane < DST_MAX_WIDTH) {
                if (lane < w_lin) {
                    meta_row_meta[lane] = uint4(0u, 0u, 0u, lane);
                    meta_row_steps[lane] = desc.step_base + ulong(lane);
                } else {
                    meta_row_meta[lane] = uint4(0u, 0u, 0u, 0u);
                    meta_row_steps[lane] = desc.step_base;
                }
            }
        } else {
            // Stochastic linear-chain mode (`temperature > 0`) with exact top_k / top_p / min_p
            // filtering, step-0 pre-draw lookup corroboration, and exact `SpecTreeRejectMeta`.
            threadgroup DstStochState& stoch = work.stoch;
            uint prev_cand = 0u;
            uint max_draft_steps = min(max_nodes, slots);
            uint emitted_edges = 0u;
            float lin_est = 1.0f;

            if (max_nodes > 0u && slots > 0u && top_k > 0u) {
                for (uint slot = 0u; slot < max_draft_steps; ++slot) {
                    bool raw_in_slice = (lane < top_k);
                    uint u_base = slot * top_k_stride;
                    uint p_base = (slot * top_k_stride + prev_cand) * top_k_stride;
                    uint orig_tok = raw_in_slice ? lane_ids[u_base + lane] : 0u;
                    bool in_slice = raw_in_slice && !dst_is_masked_eos(desc, orig_tok);
                    uint skey = 0u;
                    uint smeta = DST_NO_CAND;
                    uint tok = 0u;
                    if (in_slice) {
                        float s = dst_score_edge(
                            lane_unary[u_base + lane],
                            lane_pairs[p_base + lane],
                            desc.softcap,
                            desc.softcap_mode);
                        if (dst_is_finite(s)) {
                            float sc = s * (1.0f / desc.temperature);
                            skey = dst_float_total_key(sc);
                            smeta = (1u << 8u) | lane;
                            tok = orig_tok;
                        }
                    }

                    dst_bitonic_sort16_slim(lane, skey, smeta, tok);
                    uint valid = (lane < 16u) ? (smeta >> 8u) : 0u;
                    uint cidx = (lane < 16u) ? (smeta & 0xFFu) : DST_NO_CAND;
                    float scaled = (valid != 0u) ? dst_total_key_to_float(skey) : -INFINITY;

                    uint alive_count = popcount(dst_simd_ballot32(valid != 0u));
                    bool is_dup = false;
                    for (uint j = 0u; j < alive_count; ++j) {
                        uint jt = simd_broadcast(tok, ushort(j));
                        if (j < lane && valid != 0u && jt == tok) {
                            is_dup = true;
                        }
                    }
                    uint n = alive_count;
                    if (dst_simd_ballot32(is_dup) != 0u) {
                        bool keep = (valid != 0u) && !is_dup;
                        uint keep_mask = dst_simd_ballot32(keep);
                        uint dst_pos = popcount(keep_mask & ((1u << lane) - 1u));
                        if (keep) {
                            stoch.compact_tok[dst_pos] = tok;
                            stoch.compact_idx[dst_pos] = uchar(cidx);
                            stoch.compact_scaled[dst_pos] = scaled;
                        }
                        n = popcount(keep_mask);
                        if (lane < n) {
                            valid = 1u;
                            tok = stoch.compact_tok[lane];
                            cidx = uint(stoch.compact_idx[lane]);
                            scaled = stoch.compact_scaled[lane];
                        } else {
                            valid = 0u;
                            cidx = DST_NO_CAND;
                            scaled = -INFINITY;
                        }
                    }
                    if (n == 0u) {
                        break;
                    }

                    // Apply `sample_top_k` cutoff (ties survive).
                    if (desc.sample_top_k > 0 && uint(desc.sample_top_k) < n) {
                        float cutoff = simd_broadcast(scaled, ushort(uint(desc.sample_top_k) - 1u));
                        uint keep_mask = dst_simd_ballot32(lane < n && scaled >= cutoff);
                        n = popcount(keep_mask);
                    }
                    // Apply `top_p` nucleus cutoff (ties survive).
                    float max_s = simd_broadcast(scaled, 0u);
                    if (desc.top_p < 1.0f && dst_is_finite(desc.top_p) && n > 1u) {
                        float raw_w = (lane < n) ? exp(scaled - max_s) : 0.0f;
                        float total_w = simd_sum(raw_w);
                        if (total_w > 0.0f && dst_is_finite(total_w)) {
                            float want = desc.top_p * total_w;
                            float pref = simd_prefix_inclusive_sum(raw_w);
                            uint hit_mask = dst_simd_ballot32(lane < n && pref >= want);
                            uint cut_idx = (hit_mask != 0u) ? ctz(hit_mask) : (n - 1u);
                            float cutoff = simd_broadcast(scaled, ushort(cut_idx));
                            uint keep_mask = dst_simd_ballot32(lane < n && scaled >= cutoff);
                            n = popcount(keep_mask);
                        }
                    }
                    // Apply `min_p` cutoff in logit space.
                    if (desc.min_p > 0.0f && dst_is_finite(desc.min_p) && n > 0u) {
                        float floor_s = max_s + log(desc.min_p);
                        uint keep_mask = dst_simd_ballot32(lane < n && scaled >= floor_s);
                        n = popcount(keep_mask);
                    }
                    if (n == 0u) {
                        break;
                    }

                    float final_max = simd_broadcast(scaled, 0u);
                    float pw = (lane < n) ? exp(scaled - final_max) : 0.0f;
                    pw = (lane < n && dst_is_finite(pw) && pw > 0.0f) ? pw : 0.0f;
                    float sum_p = simd_sum(pw);
                    if (sum_p <= 0.0f || !dst_is_finite(sum_p)) {
                        break;
                    }
                    pw = (lane < n) ? (pw / sum_p) : 0.0f;

                    // Pre-draw step-0 suffix-lookup corroboration (depends strictly on `pw`,
                    // never on the realized draw, preserving exact lossless rejection).
                    if (slot == 0u && has_lookup) {
                        uint ltok0 = desc.lookup_tokens[0];
                        uint lm = dst_simd_ballot32(lane < n && tok == ltok0);
                        float step0_prob = (lm != 0u) ? simd_broadcast(pw, ushort(ctz(lm))) : 0.0f;
                        bool match_ok = (desc.lookup_match_tokens >= 10u)
                            || (desc.lookup_match_tokens >= 6u && step0_prob >= 0.05f)
                            || (desc.lookup_match_tokens >= 4u && step0_prob >= 0.18f)
                            || (desc.lookup_match_tokens >= 3u && step0_prob >= 0.25f);
                        bool wide_ok = allow_wide && (desc.lookup_match_tokens >= 4u) && match_ok;
                        bool short_ok = !wide_ok && match_ok;
                        if (wide_ok || short_ok) {
                            uint lcap = wide_ok
                                ? min(max_nodes, lookup_len)
                                : min(max_nodes, min(slots, lookup_len));
                            float l_est = 1.0f;
                            for (uint ls = 0u; ls < lcap; ++ls) {
                                float cr = dst_lookup_chain_rate_simd(
                                    desc, lane_ids, ls, slots, top_k, top_k_stride, lane);
                                l_est = min(l_est, l_est * cr);
                                if (lane == 0u) {
                                    tg_raw_estimates[1u + ls] = l_est;
                                }
                            }
                            if (lane < lcap) {
                                uint ltok = desc.lookup_tokens[lane];
                                tg_raw_tokens[1u + lane] = ltok;
                                if (emit_spec_meta) {
                                    meta_cand_ids[lane * DST_MAX_SPEC_CANDS] = ltok;
                                    meta_cand_probs[lane * DST_MAX_SPEC_CANDS] = 1.0f;
                                    meta_edge_meta[lane] = uint2(lane + 1u, 0u);
                                    meta_row_meta[lane] = uint4(1u, 1u, lane, lane);
                                    meta_row_steps[lane] = desc.step_base + ulong(lane);
                                }
                            }
                            w_lin = 1u + lcap;
                            emitted_edges = lcap;
                            break;
                        }
                    }

                    // Sample token from filtered `pw[0..n]` using exact `draft_splitmix_unit`.
                    uint pick = 0u;
                    if (sample_random) {
                        float u = dst_linear_splitmix_unit(desc.seed, desc.step_base + ulong(slot));
                        float cdf = simd_prefix_inclusive_sum(pw);
                        uint hit_mask = dst_simd_ballot32(lane < n && u <= cdf);
                        pick = (hit_mask != 0u) ? ctz(hit_mask) : (n - 1u);
                    }
                    uint chosen_tok = simd_broadcast(tok, ushort(pick));
                    uint chosen_cidx = simd_broadcast(cidx, ushort(pick));
                    float chosen_p = simd_broadcast(pw, ushort(pick));
                    uint cal_slot = min(slot, DST_CAL_POSITIONS - 1u);
                    float est_c = dst_cal_estimate(
                        desc.calibration_slope, desc.calibration_intercepts[cal_slot], chosen_p);
                    lin_est = min(lin_est, lin_est * clamp(est_c, 0.0f, 1.0f));

                    if (lane == 0u) {
                        tg_raw_tokens[w_lin] = chosen_tok;
                        tg_raw_estimates[w_lin] = lin_est;
                    }
                    if (emit_spec_meta) {
                        if (lane < n) {
                            meta_cand_ids[slot * DST_MAX_SPEC_CANDS + lane] = tok;
                            meta_cand_probs[slot * DST_MAX_SPEC_CANDS + lane] = pw;
                        }
                        if (lane == 0u) {
                            meta_edge_meta[slot] = uint2(slot + 1u, pick);
                            meta_row_meta[slot] = uint4(n, 1u, slot, slot);
                            meta_row_steps[slot] = desc.step_base + ulong(slot);
                        }
                    }
                    w_lin += 1u;
                    emitted_edges = slot + 1u;
                    prev_cand = chosen_cidx;
                }
            }

            if (emit_spec_meta && lane < DST_MAX_WIDTH) {
                if (lane == emitted_edges) {
                    meta_row_meta[lane] = uint4(0u, 0u, emitted_edges, emitted_edges);
                    meta_row_steps[lane] = desc.step_base + ulong(emitted_edges);
                } else if (lane > emitted_edges) {
                    meta_row_meta[lane] = uint4(0u, 0u, 0u, 0u);
                    meta_row_steps[lane] = desc.step_base;
                }
            }
        }

        if (lane < DST_MAX_WIDTH) {
            if (lane < w_lin) {
                verify_tokens[out_base + lane] = tg_raw_tokens[lane];
                verify_parent[out_base + lane] = int(lane) - 1;
                verify_depths[out_base + lane] = lane;
                verify_anc_masks[out_base + lane] = (1u << (lane + 1u)) - 1u;
                verify_estimates[out_base + lane] = tg_raw_estimates[lane];
            } else {
                verify_tokens[out_base + lane] = desc.anchor;
                verify_parent[out_base + lane] = -1;
                verify_depths[out_base + lane] = 0u;
                verify_anc_masks[out_base + lane] = 0u;
                verify_estimates[out_base + lane] = 0.0f;
            }
        }
        if (lane == 0u) {
            verify_width[tg_id] = w_lin;
        }
        return;
    }

    uint max_width = 1u + max_nodes;
    uint w = 1u;

    // Optional wide-lookup fast-path when `DST_FLAG_ALLOW_WIDE_LOOKUP` is set in
    // tree mode: corroborated `>= 4`-token matches (or unconditional `>= 10`-token
    // matches) emit a full wide linear chain up to `min(max_nodes, lookup_len)`
    // (`W <= 16`), while uncorroborated matches fall straight through into the
    // calibrated branching tree builder instead of degrading to a linear chain.
    bool allow_wide_tree = (desc.flags & DST_FLAG_ALLOW_WIDE_LOOKUP) != 0u;
    if (allow_wide_tree && lookup_valid && max_nodes > 0u && desc.lookup_match_tokens >= 4u) {
        bool take_wide = (desc.lookup_match_tokens >= 10u);
        if (!take_wide && slots > 0u && top_k > 0u) {
            bool raw_active = (lane < top_k);
            uint orig_tok = raw_active ? lane_ids[lane] : 0u;
            bool active = raw_active && !dst_is_masked_eos(desc, orig_tok);
            float s = active
                ? dst_score_edge(
                    lane_unary[lane],
                    lane_pairs[lane],
                    desc.softcap,
                    desc.softcap_mode)
                : -INFINITY;
            float scaled_s = (active && dst_is_finite(s))
                ? (is_stochastic ? (s * (1.0f / desc.temperature)) : s)
                : -INFINITY;
            float max_val = simd_max(scaled_s);
            float q = 0.0f;
            if (dst_is_finite(max_val)) {
                float e = (active && dst_is_finite(scaled_s)) ? exp(scaled_s - max_val) : 0.0f;
                float sum_e = simd_sum(e);
                q = (sum_e > 0.0f && dst_is_finite(sum_e)) ? (e / sum_e) : 0.0f;
            } else if (active) {
                q = 1.0f / float(top_k);
            }
            uint ltok0 = desc.lookup_tokens[0];
            float step0_prob = simd_sum((active && orig_tok == ltok0) ? q : 0.0f);
            take_wide = (desc.lookup_match_tokens >= 6u && step0_prob >= 0.05f)
                || (desc.lookup_match_tokens >= 4u && step0_prob >= 0.14f);
        }
        if (take_wide) {
            uint out_base = tg_id * DST_MAX_WIDTH;
            uint lcap = min(max_nodes, lookup_len);
            uint w_wide = 1u + lcap;
            if (lane == 0u) {
                tg_raw_estimates[0] = 1.0f;
            }
            float l_est = 1.0f;
            for (uint ls = 0u; ls < lcap; ++ls) {
                float cr = dst_lookup_chain_rate_simd(
                    desc, lane_ids, ls, slots, top_k, top_k_stride, lane);
                l_est = min(l_est, l_est * cr);
                if (lane == 0u) {
                    tg_raw_estimates[1u + ls] = l_est;
                }
            }
            if (lane < DST_MAX_WIDTH) {
                if (lane == 0u) {
                    verify_tokens[out_base] = desc.anchor;
                    verify_parent[out_base] = -1;
                    verify_depths[out_base] = 0u;
                    verify_anc_masks[out_base] = 1u;
                    verify_estimates[out_base] = 1.0f;
                } else if (lane < w_wide) {
                    verify_tokens[out_base + lane] = desc.lookup_tokens[lane - 1u];
                    verify_parent[out_base + lane] = int(lane) - 1;
                    verify_depths[out_base + lane] = lane;
                    verify_anc_masks[out_base + lane] = (1u << (lane + 1u)) - 1u;
                    verify_estimates[out_base + lane] = tg_raw_estimates[lane];
                } else {
                    verify_tokens[out_base + lane] = desc.anchor;
                    verify_parent[out_base + lane] = -1;
                    verify_depths[out_base + lane] = 0u;
                    verify_anc_masks[out_base + lane] = 0u;
                    verify_estimates[out_base + lane] = 0.0f;
                }
            }
            if (emit_spec_meta && lane < DST_MAX_WIDTH) {
                device uchar* meta_base = spec_meta + ulong(tg_id) * DST_SPEC_META_STRIDE_BYTES;
                device uint* meta_cand_ids =
                    reinterpret_cast<device uint*>(meta_base + DST_SPEC_META_CAND_IDS_OFF);
                device float* meta_cand_probs =
                    reinterpret_cast<device float*>(meta_base + DST_SPEC_META_CAND_PROBS_OFF);
                device uint2* meta_edge_meta =
                    reinterpret_cast<device uint2*>(meta_base + DST_SPEC_META_EDGE_META_OFF);
                device uint4* meta_row_meta =
                    reinterpret_cast<device uint4*>(meta_base + DST_SPEC_META_ROW_META_OFF);
                device ulong* meta_row_steps =
                    reinterpret_cast<device ulong*>(meta_base + DST_SPEC_META_ROW_STEPS_OFF);
                if (!is_stochastic) {
                    if (lane < w_wide) {
                        meta_row_meta[lane] = uint4(0u, 0u, 0u, lane);
                        meta_row_steps[lane] = desc.step_base + ulong(lane);
                    } else {
                        meta_row_meta[lane] = uint4(0u, 0u, 0u, 0u);
                        meta_row_steps[lane] = desc.step_base;
                    }
                } else {
                    if (lane < lcap) {
                        meta_cand_ids[lane * DST_MAX_SPEC_CANDS] = desc.lookup_tokens[lane];
                        meta_cand_probs[lane * DST_MAX_SPEC_CANDS] = 1.0f;
                        meta_edge_meta[lane] = uint2(lane + 1u, 0u);
                        meta_row_meta[lane] = uint4(1u, 1u, lane, lane);
                        meta_row_steps[lane] = desc.step_base + ulong(lane);
                    } else if (lane == lcap) {
                        meta_row_meta[lane] = uint4(0u, 0u, lcap, lcap);
                        meta_row_steps[lane] = desc.step_base + ulong(lcap);
                    } else {
                        meta_row_meta[lane] = uint4(0u, 0u, 0u, 0u);
                        meta_row_steps[lane] = desc.step_base;
                    }
                }
            }
            if (lane == 0u) {
                verify_width[tg_id] = w_wide;
            }
            return;
        }
        // Uncorroborated lookup falls straight through into the calibrated
        // branched neural tree builder up to the caller's full `max_nodes <= 15`
        // (`W <= 16`) without clamping down to `slots`.
    }

    // Register-resident raw tree arrays (lane `r` owns row `r` for `r < 16`).
    uint r_token = (lane == 0u) ? desc.anchor : 0u;
    int r_parent = -1;
    uint r_depth = 0u;
    float r_est = (lane == 0u) ? 1.0f : 0.0f;

    if (!is_stochastic) {
        threadgroup DstGreedyState& gs = work.greedy;
        if (lane < DST_MAX_WIDTH) {
            gs.row_child_count[lane] = 0u;
            gs.row_child_cursor[lane] = 0u;
        }
        bool pq_active = false;
        uint pq_est_key = 0u;
        uint pq_cum_key = 0u;
        uint pq_seq = 0xFFFFFFFFu;
        uint next_seq = 0u;

        if (max_nodes > 0u && ((slots > 0u && top_k > 0u) || lookup_valid)) {
            bool has_expand = true;
            uint exp_row = 0u;
            float exp_cum = 0.0f;
            float exp_est = 1.0f;
            uint exp_slot = 0u;
            uchar exp_cand = (slots > 0u && top_k > 0u) ? 0u : DST_NO_CAND;
            bool exp_on_lookup = lookup_valid;

            for (;;) {
                if (has_expand) {
                    bool has_lookup_step = lookup_valid && exp_on_lookup && (exp_slot < lookup_len);
                    uint ltok = has_lookup_step ? desc.lookup_tokens[exp_slot] : 0u;
                    bool has_draft = (exp_cand != DST_NO_CAND) && (exp_slot < slots) && (top_k > 0u);

                    uint dlen = 0u;
                    uchar cand_in_slice = DST_NO_CAND;
                    float lookup_orig_lp = -INFINITY;

                    if (has_draft) {
                        uint u_base = exp_slot * top_k_stride;
                        uint p_base = (exp_slot * top_k_stride + uint(exp_cand)) * top_k_stride;
                        bool raw_active = (lane < top_k);
                        uint orig_tok = raw_active ? lane_ids[u_base + lane] : 0u;
                        bool active = raw_active && !dst_is_masked_eos(desc, orig_tok);
                        float s = active
                            ? dst_score_edge(
                                lane_unary[u_base + lane],
                                lane_pairs[p_base + lane],
                                desc.softcap,
                                desc.softcap_mode)
                            : -INFINITY;

                        float fin_s = (active && dst_is_finite(s)) ? s : -INFINITY;
                        float max_val = simd_max(fin_s);
                        float lp = -INFINITY;
                        if (!dst_is_finite(max_val)) {
                            lp = active ? -log(float(top_k)) : -INFINITY;
                        } else {
                            float e = (active && dst_is_finite(s)) ? exp(s - max_val) : 0.0f;
                            float log_sum = log(simd_sum(e));
                            lp = (active && dst_is_finite(s)) ? ((s - max_val) - log_sum) : -INFINITY;
                        }

                        if (has_lookup_step) {
                            uint mm = dst_simd_ballot32(active && orig_tok == ltok);
                            if (mm != 0u) {
                                cand_in_slice = uchar(ctz(mm));
                                lookup_orig_lp = simd_broadcast(lp, ushort(cand_in_slice));
                            }
                        }

                        float q = (active && dst_is_finite(lp)) ? exp(lp) : 0.0f;
                        uint cal_slot = min(exp_slot, DST_CAL_POSITIONS - 1u);
                        float dr = (q > 0.0f && dst_is_finite(q))
                            ? dst_cal_estimate(desc.calibration_slope, desc.calibration_intercepts[cal_slot], q)
                            : 0.0f;

                        uint skey = active ? dst_float_total_key(s) : 0u;
                        bool alive = active;
                        for (uint c = 0u; c < DST_MAX_CHILDREN; ++c) {
                            if (dst_simd_ballot32(alive) == 0u) {
                                break;
                            }
                            uint bk = simd_max(alive ? skey : 0u);
                            uint win = ctz(dst_simd_ballot32(alive && skey == bk));
                            float oq = simd_broadcast(q, ushort(win));
                            if (!dst_is_finite(oq) || oq <= 0.0f) {
                                break;
                            }
                            uint otok = simd_broadcast(orig_tok, ushort(win));
                            float odr = simd_broadcast(dr, ushort(win));
                            float olp = simd_broadcast(lp, ushort(win));
                            if (lane == 0u) {
                                gs.drawn_tok[dlen] = otok;
                                gs.drawn_idx[dlen] = uchar(win);
                                gs.drawn_rate[dlen] = odr;
                                gs.drawn_lp[dlen] = olp;
                            }
                            dlen += 1u;
                            if (orig_tok == otok) {
                                alive = false;
                            }
                        }
                    } else if (has_lookup_step && exp_slot < slots && top_k > 0u) {
                        uint mm = dst_simd_ballot32(lane < top_k && lane_ids[exp_slot * top_k_stride + lane] == ltok);
                        if (mm != 0u) {
                            cand_in_slice = uchar(ctz(mm));
                        }
                    }

                    if (lane == 0u) {
                        uint cnt = 0u;
                        if (has_draft) {
                            float left = 1.0f;
                            bool has_joined = false;
                            uint joined_tok = 0u;
                            float joined_rate = 0.0f;
                            if (has_lookup_step) {
                                uint agr = 2u;
                                if (dlen > 0u && gs.drawn_tok[0] == ltok) {
                                    agr = 0u;
                                } else if (cand_in_slice != DST_NO_CAND) {
                                    agr = 1u;
                                }
                                float rl = desc.lookup_rates[dst_lookup_depth_bucket(exp_slot) * 4u + agr];
                                bool in_drawn = false;
                                for (uint d = 0u; d < dlen; ++d) {
                                    if (gs.drawn_tok[d] == ltok) {
                                        in_drawn = true;
                                        break;
                                    }
                                }
                                if (in_drawn) {
                                    has_joined = true;
                                    joined_tok = ltok;
                                    joined_rate = rl;
                                } else if (rl > 0.0f) {
                                    float own = clamp(rl, 0.0f, 1.0f);
                                    left = max(1.0f - own, 0.0f);
                                    float bound = exp_est * own;
                                    float llp = log(max(own, 1.0e-6f));
                                    float clp = (cand_in_slice != DST_NO_CAND && dst_is_finite(lookup_orig_lp))
                                        ? max(lookup_orig_lp, llp)
                                        : llp;
                                    float cum = exp_cum + clp;
                                    if (dst_is_finite(cum) && bound > 0.0f) {
                                        gs.row_children[exp_row][cnt].estimate = bound;
                                        gs.row_children[exp_row][cnt].cum_logp = cum;
                                        gs.row_children[exp_row][cnt].seq = next_seq++;
                                        gs.row_children[exp_row][cnt].token = ltok;
                                        gs.row_children[exp_row][cnt].meta =
                                            (exp_slot & 0xFFu) | (uint(cand_in_slice) << 8u) | (1u << 16u);
                                        cnt += 1u;
                                    }
                                }
                            }
                            if (has_joined && dlen > 1u) {
                                for (uint pos = 1u; pos < dlen; ++pos) {
                                    if (gs.drawn_tok[pos] == joined_tok) {
                                        if (max(gs.drawn_rate[pos], joined_rate) > gs.drawn_rate[0]) {
                                            uint pt = gs.drawn_tok[pos];
                                            uchar pi = gs.drawn_idx[pos];
                                            float pr = gs.drawn_rate[pos];
                                            float pl = gs.drawn_lp[pos];
                                            for (uint s_i = pos; s_i > 0u; --s_i) {
                                                gs.drawn_tok[s_i] = gs.drawn_tok[s_i - 1u];
                                                gs.drawn_idx[s_i] = gs.drawn_idx[s_i - 1u];
                                                gs.drawn_rate[s_i] = gs.drawn_rate[s_i - 1u];
                                                gs.drawn_lp[s_i] = gs.drawn_lp[s_i - 1u];
                                            }
                                            gs.drawn_tok[0] = pt;
                                            gs.drawn_idx[0] = pi;
                                            gs.drawn_rate[0] = pr;
                                            gs.drawn_lp[0] = pl;
                                        }
                                        break;
                                    }
                                }
                            }
                            for (uint d = 0u; d < dlen; ++d) {
                                float cap = left;
                                float eff_rate = gs.drawn_rate[d];
                                float eff_lp = gs.drawn_lp[d];
                                bool on_l = false;
                                if (has_joined && gs.drawn_tok[d] == joined_tok) {
                                    eff_rate = max(gs.drawn_rate[d], joined_rate);
                                    eff_lp = max(gs.drawn_lp[d], log(max(joined_rate, 1.0e-6f)));
                                    on_l = true;
                                }
                                float own = clamp(eff_rate, 0.0f, cap);
                                left = max(left - own, 0.0f);
                                float bound = exp_est * own;
                                float cum = exp_cum + eff_lp;
                                if (dst_is_finite(cum) && bound > 0.0f) {
                                    gs.row_children[exp_row][cnt].estimate = bound;
                                    gs.row_children[exp_row][cnt].cum_logp = cum;
                                    gs.row_children[exp_row][cnt].seq = next_seq++;
                                    gs.row_children[exp_row][cnt].token = gs.drawn_tok[d];
                                    gs.row_children[exp_row][cnt].meta = (exp_slot & 0xFFu)
                                        | (uint(gs.drawn_idx[d]) << 8u)
                                        | (on_l ? (1u << 16u) : 0u);
                                    cnt += 1u;
                                }
                            }
                        } else if (has_lookup_step) {
                            uint agr = 3u;
                            if (exp_slot < slots && top_k > 0u) {
                                agr = (cand_in_slice == 0u) ? 0u : ((cand_in_slice != DST_NO_CAND) ? 1u : 2u);
                            }
                            float own = clamp(desc.lookup_rates[dst_lookup_depth_bucket(exp_slot) * 4u + agr], 0.0f, 1.0f);
                            float bound = exp_est * own;
                            float cum = exp_cum + log(max(own, 1.0e-6f));
                            if (dst_is_finite(cum) && bound > 0.0f) {
                                gs.row_children[exp_row][0].estimate = bound;
                                gs.row_children[exp_row][0].cum_logp = cum;
                                gs.row_children[exp_row][0].seq = next_seq++;
                                gs.row_children[exp_row][0].token = ltok;
                                gs.row_children[exp_row][0].meta =
                                    (exp_slot & 0xFFu) | (uint(cand_in_slice) << 8u) | (1u << 16u);
                                cnt = 1u;
                            }
                        }

                        // Insertion-sort <= 5 children directly in TG memory (zero local stack allocas).
                        for (uint i = 1u; i < cnt; ++i) {
                            DstGreedyChildEntry key = gs.row_children[exp_row][i];
                            int j = int(i) - 1;
                            while (j >= 0 && dst_greedy_entry_better(key, gs.row_children[exp_row][j])) {
                                gs.row_children[exp_row][j + 1] = gs.row_children[exp_row][j];
                                j -= 1;
                            }
                            gs.row_children[exp_row][j + 1] = key;
                        }
                        gs.row_child_count[exp_row] = uchar(cnt);
                        gs.row_child_cursor[exp_row] = 0u;
                    }

                    uint cnt_b = simd_broadcast(uint(gs.row_child_count[exp_row]), 0u);
                    if (cnt_b > 0u && lane == exp_row) {
                        DstGreedyChildEntry front = gs.row_children[exp_row][0];
                        pq_active = true;
                        pq_est_key = dst_float_total_key(front.estimate);
                        pq_cum_key = dst_float_total_key(front.cum_logp);
                        pq_seq = front.seq;
                    }
                    has_expand = false;
                }

                if (w >= max_width || dst_simd_ballot32(pq_active) == 0u) {
                    break;
                }

                uint best_ek = simd_max(pq_active ? pq_est_key : 0u);
                uint m1 = dst_simd_ballot32(pq_active && pq_est_key == best_ek);
                uint win_parent = ctz(m1);
                if (popcount(m1) > 1u) {
                    bool in1 = pq_active && (pq_est_key == best_ek);
                    uint best_ck = simd_max(in1 ? pq_cum_key : 0u);
                    uint m2 = dst_simd_ballot32(in1 && pq_cum_key == best_ck);
                    win_parent = ctz(m2);
                    if (popcount(m2) > 1u) {
                        bool in2 = in1 && (pq_cum_key == best_ck);
                        uint min_sq = simd_min(in2 ? pq_seq : 0xFFFFFFFFu);
                        win_parent = ctz(dst_simd_ballot32(in2 && pq_seq == min_sq));
                    }
                }

                uint cur_idx = uint(gs.row_child_cursor[win_parent]);
                DstGreedyChildEntry popped = gs.row_children[win_parent][cur_idx];
                uint next_cur = cur_idx + 1u;
                uint row_cnt = uint(gs.row_child_count[win_parent]);
                if (lane == win_parent) {
                    gs.row_child_cursor[win_parent] = uchar(next_cur);
                    if (next_cur < row_cnt) {
                        DstGreedyChildEntry nxt = gs.row_children[win_parent][next_cur];
                        pq_est_key = dst_float_total_key(nxt.estimate);
                        pq_cum_key = dst_float_total_key(nxt.cum_logp);
                        pq_seq = nxt.seq;
                    } else {
                        pq_active = false;
                        pq_est_key = 0u;
                        pq_cum_key = 0u;
                        pq_seq = 0xFFFFFFFFu;
                    }
                }

                if (dst_simd_ballot32(lane > 0u && lane < w && r_parent == int(win_parent) && r_token == popped.token) != 0u) {
                    continue;
                }

                uint new_row = w++;
                float prev_est = simd_broadcast(r_est, ushort(new_row - 1u));
                float mono_est = min(popped.estimate, prev_est);
                uint parent_depth = simd_broadcast(r_depth, ushort(win_parent));
                if (lane == new_row) {
                    r_token = popped.token;
                    r_parent = int(win_parent);
                    r_depth = parent_depth + 1u;
                    r_est = mono_est;
                }

                uint e_slot = popped.meta & 0xFFu;
                uchar e_cand_opt = uchar((popped.meta >> 8u) & 0xFFu);
                bool e_on_lookup = ((popped.meta >> 16u) & 1u) != 0u;
                uint next_slot = e_slot + 1u;
                bool can_draft = (e_cand_opt != DST_NO_CAND) && (next_slot < slots) && (top_k > 0u);
                bool can_lookup = e_on_lookup && lookup_valid && (next_slot < lookup_len);
                if ((can_draft || can_lookup) && w < max_width) {
                    has_expand = true;
                    exp_row = new_row;
                    exp_cum = popped.cum_logp;
                    exp_est = mono_est;
                    exp_slot = next_slot;
                    exp_cand = e_cand_opt;
                    exp_on_lookup = e_on_lookup;
                }
            }
        }

        float cost_floor =
            (desc.marginal_cost_floor > 0.0f && dst_is_finite(desc.marginal_cost_floor))
            ? desc.marginal_cost_floor
            : 0.0f;
        if (cost_floor > 0.0f && w > 1u) {
            uint min_w = min(w, 1u + min(desc.min_nodes, max_nodes));
            uint keep_mask = dst_simd_ballot32(
                lane < w && (lane < min_w || (dst_is_finite(r_est) && r_est >= cost_floor)));
            w = min(w, uint(ctz(~keep_mask)));
        }

        // Register-only best-leaf selection + zero-alloca canonicalization.
        uint max_d = simd_max((lane < w) ? r_depth : 0u);
        bool at_d = (lane < w) && (r_depth == max_d);
        uint max_ek = simd_max(at_d ? dst_float_total_key(r_est) : 0u);
        uint best_leaf = ctz(dst_simd_ballot32(at_d && dst_float_total_key(r_est) == max_ek));

        if (lane < DST_MAX_WIDTH) {
            tg_raw_tokens[lane] = r_token;
            tg_raw_parent[lane] = r_parent;
            tg_raw_depths[lane] = r_depth;
            tg_raw_estimates[lane] = r_est;
        }
        if (lane == 0u) {
            uint spine_len = 0u;
            int cur = int(best_leaf);
            while (cur >= 0) {
                gs.spine[spine_len++] = uint(cur);
                cur = tg_raw_parent[cur];
            }
            uint in_spine_mask = 0u;
            uint ord_len = 0u;
            for (uint i = spine_len; i > 0u; --i) {
                uint r = gs.spine[i - 1u];
                order[ord_len++] = r;
                in_spine_mask |= (1u << r);
            }
            for (uint r = 0u; r < w; ++r) {
                if ((in_spine_mask & (1u << r)) == 0u) {
                    order[ord_len++] = r;
                }
            }
            for (uint ni = 0u; ni < w; ++ni) {
                old_to_new[order[ni]] = ni;
            }
            for (uint ni = 0u; ni < w; ++ni) {
                int op = tg_raw_parent[order[ni]];
                if (op < 0) {
                    tg_out_masks[ni] = 1u << ni;
                } else {
                    uint np = old_to_new[op];
                    tg_out_masks[ni] = tg_out_masks[np] | (1u << ni);
                }
                tg_row_edge_offset[ni] = 0u;
            }
        }
    } else {
        // Stochastic mode (`temperature > 0`): per-drawn-child calibrated estimates over
        // full `q_T` (without double-truncating the 16-candidate drafter lattice) alongside
        // a deterministic parallel suffix-lookup chain that deduplicates with draft draws.
        threadgroup DstStochState& stoch = work.stoch;
        if (lane < DST_MAX_WIDTH) {
            stoch.pool_len[lane] = 0u;
            stoch.pool_drawn_len[lane] = 0u;
            stoch.row_edge_count[lane] = 0u;
            stoch.row_on_lookup[lane] = 0u;
            stoch.row_draft_expanded[lane] = 0u;
        }

        bool pq_active = false;
        uint pq_est_key = 0u;
        uint pq_seq = 0xFFFFFFFFu;
        uint pq_ord = 4u;
        uint next_seq = 0u;
        uint edge_alloc = 0u;

        // Single parallel lookup-chain frontier cursor.
        bool lq_active = false;
        uint lq_est_key = 0u;
        uint lq_seq = 0xFFFFFFFFu;
        uint lq_parent_row = 0u;
        uint lq_slot = 0u;

        if (max_nodes > 0u) {
            if (lane == 0u) {
                stoch.row_on_lookup[0] = lookup_valid ? 1u : 0u;
            }
            if (lookup_valid && lookup_len > 0u) {
                float cr0 = dst_lookup_chain_rate_simd(desc, lane_ids, 0u, slots, top_k, top_k_stride, lane);
                if (cr0 > 0.0f) {
                    lq_active = true;
                    lq_est_key = dst_float_total_key(cr0);
                    lq_seq = next_seq++;
                }
            }

            bool has_build = (slots > 0u && top_k > 0u);
            uint b_row = 0u;
            uint b_slot = 0u;
            uchar b_cand = has_build ? 0u : DST_NO_CAND;
            ulong b_key = dst_tree_root_key(desc.seed, desc.step_base);
            float b_parent_est = 1.0f;

            for (;;) {
                if (has_build) {
                    if (b_cand != DST_NO_CAND
                        && b_slot < slots
                        && top_k > 0u
                        && stoch.row_draft_expanded[b_row] == 0u) {
                        if (lane == 0u) {
                            stoch.row_draft_expanded[b_row] = 1u;
                        }
                        uint n = 0u;
                        uint tok = 0u;
                        uint cidx = DST_NO_CAND;
                        float pw = 0.0f;

                        bool raw_in_slice = (lane < top_k);
                        uint orig_tok = raw_in_slice ? lane_ids[b_slot * top_k_stride + lane] : 0u;
                        bool in_slice = raw_in_slice && !dst_is_masked_eos(desc, orig_tok);
                        uint u_base = b_slot * top_k_stride;
                        uint p_base = (b_slot * top_k_stride + uint(b_cand)) * top_k_stride;
                        uint skey = 0u;
                        uint smeta = DST_NO_CAND;
                        if (in_slice) {
                            float s = dst_score_edge(
                                lane_unary[u_base + lane],
                                lane_pairs[p_base + lane],
                                desc.softcap,
                                desc.softcap_mode);
                            if (dst_is_finite(s)) {
                                float sc = s * (1.0f / desc.temperature);
                                skey = dst_float_total_key(sc);
                                smeta = (1u << 8u) | lane;
                                tok = orig_tok;
                            }
                        }

                        dst_bitonic_sort16_slim(lane, skey, smeta, tok);
                        uint valid = (lane < 16u) ? (smeta >> 8u) : 0u;
                        cidx = (lane < 16u) ? (smeta & 0xFFu) : DST_NO_CAND;
                        float scaled = (valid != 0u) ? dst_total_key_to_float(skey) : -INFINITY;

                        uint alive_count = popcount(dst_simd_ballot32(valid != 0u));
                        bool is_dup = false;
                        for (uint j = 0u; j < alive_count; ++j) {
                            uint jt = simd_broadcast(tok, ushort(j));
                            if (j < lane && valid != 0u && jt == tok) {
                                is_dup = true;
                            }
                        }
                        if (dst_simd_ballot32(is_dup) != 0u) {
                            bool keep = (valid != 0u) && !is_dup;
                            uint keep_mask = dst_simd_ballot32(keep);
                            uint dst_pos = popcount(keep_mask & ((1u << lane) - 1u));
                            if (keep) {
                                stoch.compact_tok[dst_pos] = tok;
                                stoch.compact_idx[dst_pos] = uchar(cidx);
                                stoch.compact_scaled[dst_pos] = scaled;
                            }
                            n = popcount(keep_mask);
                            if (lane < n) {
                                valid = 1u;
                                tok = stoch.compact_tok[lane];
                                cidx = uint(stoch.compact_idx[lane]);
                                scaled = stoch.compact_scaled[lane];
                            } else {
                                valid = 0u;
                                cidx = DST_NO_CAND;
                                scaled = -INFINITY;
                            }
                        } else {
                            n = alive_count;
                        }

                        if (n > 0u) {
                            float max_s = simd_broadcast(scaled, 0u);
                            float raw_w = (valid != 0u) ? exp(scaled - max_s) : 0.0f;
                            pw = (valid != 0u && dst_is_finite(raw_w) && raw_w > 0.0f) ? raw_w : 0.0f;
                            float sum_w = simd_sum(pw);
                            if (sum_w > 0.0f && dst_is_finite(sum_w)) {
                                pw /= sum_w;
                            } else {
                                pw = 0.0f;
                                n = 0u;
                            }
                        }

                        if (n > 0u) {
                            if (lane < n) {
                                stoch.pool_tok[b_row][lane] = tok;
                                stoch.pool_rem_w[b_row][lane] = pw;
                                stoch.pool_cand_opt[b_row][lane] = uchar(cidx);
                            }
                            float gkey = -INFINITY;
                            if (lane < n && dst_is_finite(pw) && pw > 0.0f) {
                                gkey = sample_random ? (log(pw) + dst_tree_gumbel(b_key, tok)) : pw;
                            }
                            bool taken = false;
                            uint drawn_len = 0u;
                            uint limit = min(n, DST_MAX_CHILDREN);
                            for (uint c = 0u; c < limit; ++c) {
                                float ck = (!taken && gkey > -INFINITY) ? gkey : -INFINITY;
                                float bk = simd_max(ck);
                                if (!(bk > -INFINITY)) {
                                    break;
                                }
                                uint win = ctz(dst_simd_ballot32(!taken && ck == bk));
                                if (lane == win) {
                                    taken = true;
                                }
                                if (lane == 0u) {
                                    stoch.pool_drawn[b_row][c] = uchar(win);
                                }
                                drawn_len = c + 1u;
                            }

                            bool row_has_chain = lookup_valid
                                && (stoch.row_on_lookup[b_row] != 0u)
                                && (b_slot < lookup_len);
                            float chain_rate = row_has_chain
                                ? dst_lookup_chain_rate_simd(desc, lane_ids, b_slot, slots, top_k, top_k_stride, lane)
                                : 0.0f;
                            uint chain_tok = row_has_chain ? desc.lookup_tokens[b_slot] : 0u;

                            if (lane == 0u) {
                                stoch.pool_len[b_row] = uchar(n);
                                stoch.pool_drawn_len[b_row] = uchar(drawn_len);
                                stoch.pool_slot[b_row] = uchar(b_slot);
                                stoch.pool_row_key[b_row] = b_key;
                                float left = max(1.0f - chain_rate, 0.0f);
                                float reserved = chain_rate;
                                float bound = b_parent_est;
                                uint slot_idx = min(b_slot, DST_CAL_POSITIONS - 1u);
                                float slope = desc.calibration_slope;
                                float intercept = desc.calibration_intercepts[slot_idx];
                                for (uint c = 0u; c < drawn_len; ++c) {
                                    uint idx = uint(stoch.pool_drawn[b_row][c]);
                                    uint ctok = stoch.pool_tok[b_row][idx];
                                    float cq = stoch.pool_rem_w[b_row][idx];
                                    bool joins = row_has_chain && (chain_rate > 0.0f) && (ctok == chain_tok);
                                    float cap = joins ? (left + reserved) : left;
                                    float est_c = dst_cal_estimate(slope, intercept, cq);
                                    float own = min(est_c, cap);
                                    left = max(0.0f, joins ? (cap - max(own, reserved)) : (left - own));
                                    if (joins) {
                                        reserved = 0.0f;
                                    }
                                    bound = min(bound, b_parent_est * own);
                                    stoch.pool_drawn_est[b_row][c] = bound;
                                }
                            }
                            float est0 = (drawn_len > 0u) ? stoch.pool_drawn_est[b_row][0] : 0.0f;
                            if (drawn_len > 0u && est0 > 0.0f) {
                                uint seq0 = next_seq++;
                                if (lane == b_row) {
                                    pq_active = true;
                                    pq_est_key = dst_float_total_key(est0);
                                    pq_seq = seq0;
                                    pq_ord = 0u;
                                }
                            }
                        }
                    }
                    has_build = false;
                }

                uint draft_mask = dst_simd_ballot32(pq_active);
                if (w >= max_width || (draft_mask == 0u && !lq_active)) {
                    break;
                }

                uint best_ek = (draft_mask != 0u) ? simd_max(pq_active ? pq_est_key : 0u) : 0u;
                uint p_row = 0u;
                uint best_seq = 0xFFFFFFFFu;
                if (draft_mask != 0u) {
                    uint m1 = dst_simd_ballot32(pq_active && pq_est_key == best_ek);
                    p_row = ctz(m1);
                    if (popcount(m1) > 1u) {
                        bool in1 = pq_active && (pq_est_key == best_ek);
                        uint min_sq = simd_min(in1 ? pq_seq : 0xFFFFFFFFu);
                        p_row = ctz(dst_simd_ballot32(in1 && pq_seq == min_sq));
                    }
                    best_seq = simd_broadcast(pq_seq, ushort(p_row));
                }

                bool pick_lookup = lq_active
                    && (draft_mask == 0u
                        || lq_est_key > best_ek
                        || (lq_est_key == best_ek && lq_seq < best_seq));

                if (pick_lookup) {
                    lq_active = false;
                    uint ltok = desc.lookup_tokens[lq_slot];
                    uint dup_mask = dst_simd_ballot32(
                        lane >= 1u && lane < w && r_parent == int(lq_parent_row) && r_token == ltok);
                    if (dup_mask == 0u) {
                        uint child_row = w++;
                        float l_est = dst_total_key_to_float(lq_est_key);
                        float prev_est = simd_broadcast(r_est, ushort(child_row - 1u));
                        float mono_est = min(l_est, prev_est);
                        uint child_depth = lq_slot + 1u;
                        if (lane == child_row) {
                            r_token = ltok;
                            r_parent = int(lq_parent_row);
                            r_depth = child_depth;
                            r_est = mono_est;
                        }
                        if (lane == 0u) {
                            stoch.row_on_lookup[child_row] = 1u;
                        }
                        lq_parent_row = child_row;
                        lq_slot = child_depth;
                        if (lq_slot < lookup_len && w < max_width) {
                            float cr = dst_lookup_chain_rate_simd(
                                desc, lane_ids, lq_slot, slots, top_k, top_k_stride, lane);
                            if (cr > 0.0f) {
                                lq_active = true;
                                lq_est_key = dst_float_total_key(min(mono_est, mono_est * cr));
                                lq_seq = next_seq++;
                            }
                        }
                    }
                    continue;
                }

                float s_est = dst_total_key_to_float(best_ek);
                uint ch_ord = simd_broadcast(pq_ord, ushort(p_row));
                if (lane == p_row) {
                    pq_active = false;
                    pq_est_key = 0u;
                    pq_seq = 0xFFFFFFFFu;
                    pq_ord = 4u;
                }

                uint plen = uint(stoch.pool_len[p_row]);
                uint dlen = uint(stoch.pool_drawn_len[p_row]);
                if (plen == 0u || ch_ord >= dlen) {
                    continue;
                }
                uint picked = uint(stoch.pool_drawn[p_row][ch_ord]);
                float rw = (lane < plen) ? stoch.pool_rem_w[p_row][lane] : 0.0f;
                float sum_rem = simd_sum(rw);
                float picked_w = simd_broadcast(rw, ushort(picked));
                if (sum_rem <= 0.0f || !dst_is_finite(sum_rem) || !(picked_w > 0.0f)) {
                    continue;
                }

                uint eid = edge_alloc++;
                if (lane < plen) {
                    stoch.edge_probs[eid][lane] = rw / sum_rem;
                    if (lane == picked) {
                        stoch.pool_rem_w[p_row][lane] = 0.0f;
                    }
                }

                uint next_ord = ch_ord + 1u;
                uint max_ch = min(dlen, DST_MAX_CHILDREN);
                if (next_ord < max_ch) {
                    float sib_est = stoch.pool_drawn_est[p_row][next_ord];
                    if (sib_est > 0.0f) {
                        uint sseq = next_seq++;
                        if (lane == p_row) {
                            pq_active = true;
                            pq_est_key = dst_float_total_key(sib_est);
                            pq_seq = sseq;
                            pq_ord = next_ord;
                        }
                    }
                }

                uint chosen_tok = stoch.pool_tok[p_row][picked];
                uchar chosen_cand = stoch.pool_cand_opt[p_row][picked];
                ulong parent_key = stoch.pool_row_key[p_row];
                uint child_depth = simd_broadcast(r_depth, ushort(p_row)) + 1u;
                uint next_slot = child_depth;

                uint dup_mask = dst_simd_ballot32(
                    lane >= 1u && lane < w && r_parent == int(p_row) && r_token == chosen_tok);
                if (dup_mask != 0u) {
                    uint existing_row = ctz(dup_mask);
                    if (lane == 0u) {
                        stoch.edge_child_row[eid] = uchar(existing_row);
                        stoch.edge_cand_slot[eid] = uchar(picked);
                        uint ec = uint(stoch.row_edge_count[p_row]);
                        stoch.row_edge_ids[p_row][ec] = uchar(eid);
                        stoch.row_edge_count[p_row] = uchar(ec + 1u);
                    }
                    if (stoch.row_draft_expanded[existing_row] == 0u
                        && chosen_cand != DST_NO_CAND
                        && next_slot < slots
                        && top_k > 0u
                        && w < max_width) {
                        has_build = true;
                        b_row = existing_row;
                        b_slot = next_slot;
                        b_cand = chosen_cand;
                        b_key = dst_tree_child_key(parent_key, chosen_tok);
                        b_parent_est = simd_broadcast(r_est, ushort(existing_row));
                    }
                    continue;
                }

                uint child_row = w++;
                float prev_est = simd_broadcast(r_est, ushort(child_row - 1u));
                float mono_est = min(s_est, prev_est);
                if (lane == child_row) {
                    r_token = chosen_tok;
                    r_parent = int(p_row);
                    r_depth = child_depth;
                    r_est = mono_est;
                }
                if (lane == 0u) {
                    stoch.edge_child_row[eid] = uchar(child_row);
                    stoch.edge_cand_slot[eid] = uchar(picked);
                    uint ec = uint(stoch.row_edge_count[p_row]);
                    stoch.row_edge_ids[p_row][ec] = uchar(eid);
                    stoch.row_edge_count[p_row] = uchar(ec + 1u);
                }

                if (lookup_valid
                    && (p_row == lq_parent_row)
                    && (lq_slot < lookup_len)
                    && (chosen_tok == desc.lookup_tokens[lq_slot])) {
                    if (lane == 0u) {
                        stoch.row_on_lookup[child_row] = 1u;
                    }
                    lq_parent_row = child_row;
                    lq_slot = child_depth;
                    lq_active = false;
                    if (lq_slot < lookup_len && w < max_width) {
                        float cr = dst_lookup_chain_rate_simd(
                            desc, lane_ids, lq_slot, slots, top_k, top_k_stride, lane);
                        if (cr > 0.0f) {
                            lq_active = true;
                            lq_est_key = dst_float_total_key(min(mono_est, mono_est * cr));
                            lq_seq = next_seq++;
                        }
                    }
                }

                if (chosen_cand != DST_NO_CAND && next_slot < slots && top_k > 0u && w < max_width) {
                    has_build = true;
                    b_row = child_row;
                    b_slot = next_slot;
                    b_cand = chosen_cand;
                    b_key = dst_tree_child_key(parent_key, chosen_tok);
                    b_parent_est = mono_est;
                }
            }
        }

        float cost_floor =
            (desc.marginal_cost_floor > 0.0f && dst_is_finite(desc.marginal_cost_floor))
            ? desc.marginal_cost_floor
            : 0.0f;
        if (cost_floor > 0.0f && w > 1u) {
            uint min_w = min(w, 1u + min(desc.min_nodes, max_nodes));
            uint keep_mask = dst_simd_ballot32(
                lane < w && (lane < min_w || (dst_is_finite(r_est) && r_est >= cost_floor)));
            w = min(w, uint(ctz(~keep_mask)));
        }

        if (lane < DST_MAX_WIDTH) {
            tg_raw_tokens[lane] = r_token;
            tg_raw_parent[lane] = r_parent;
            tg_raw_depths[lane] = r_depth;
            tg_raw_estimates[lane] = r_est;
        }
        if (lane == 0u) {
            if (cost_floor > 0.0f) {
                for (uint r = 0u; r < w; ++r) {
                    uint ec = uint(stoch.row_edge_count[r]);
                    uint kept_ec = 0u;
                    for (uint j = 0u; j < ec; ++j) {
                        uint eid = uint(stoch.row_edge_ids[r][j]);
                        if (uint(stoch.edge_child_row[eid]) < w) {
                            kept_ec += 1u;
                        } else {
                            break;
                        }
                    }
                    stoch.row_edge_count[r] = uchar(kept_ec);
                }
            }
            uint in_spine_mask = 0u;
            uint ord_len = 0u;
            uint cur = 0u;
            for (;;) {
                order[ord_len++] = cur;
                in_spine_mask |= (1u << cur);
                uint next_c = DST_MAX_WIDTH;
                for (uint r = cur + 1u; r < w; ++r) {
                    if (tg_raw_parent[r] == int(cur)) {
                        next_c = r;
                        break;
                    }
                }
                if (next_c < w) {
                    cur = next_c;
                } else {
                    break;
                }
            }
            for (uint r = 0u; r < w; ++r) {
                if ((in_spine_mask & (1u << r)) == 0u) {
                    order[ord_len++] = r;
                }
            }
            for (uint ni = 0u; ni < w; ++ni) {
                old_to_new[order[ni]] = ni;
            }
            uint edge_cursor = 0u;
            for (uint ni = 0u; ni < w; ++ni) {
                uint oi = order[ni];
                int op = tg_raw_parent[oi];
                if (op < 0) {
                    tg_out_masks[ni] = 1u << ni;
                } else {
                    uint np = old_to_new[op];
                    tg_out_masks[ni] = tg_out_masks[np] | (1u << ni);
                }
                tg_row_edge_offset[ni] = edge_cursor;
                edge_cursor += uint(stoch.row_edge_count[oi]);
            }
        }
    }

    // Parallel coalesced writeout (all 32 lanes in lockstep — zero TG barrier needed inside 1 SG!).
    uint out_base = tg_id * DST_MAX_WIDTH;
    if (lane < DST_MAX_WIDTH) {
        if (lane < w) {
            uint oi = order[lane];
            int op = tg_raw_parent[oi];
            verify_tokens[out_base + lane] = tg_raw_tokens[oi];
            verify_parent[out_base + lane] = (op < 0) ? -1 : int(old_to_new[op]);
            verify_depths[out_base + lane] = tg_raw_depths[oi];
            verify_anc_masks[out_base + lane] = tg_out_masks[lane];
            verify_estimates[out_base + lane] = tg_raw_estimates[oi];
        } else {
            verify_tokens[out_base + lane] = desc.anchor;
            verify_parent[out_base + lane] = -1;
            verify_depths[out_base + lane] = 0u;
            verify_anc_masks[out_base + lane] = 0u;
            verify_estimates[out_base + lane] = 0.0f;
        }
    }
    if (lane == 0u) {
        verify_width[tg_id] = w;
    }

    if (emit_spec_meta) {
        device uchar* meta_base = spec_meta + ulong(tg_id) * DST_SPEC_META_STRIDE_BYTES;
        device uint* meta_cand_ids = reinterpret_cast<device uint*>(meta_base + DST_SPEC_META_CAND_IDS_OFF);
        device float* meta_cand_probs = reinterpret_cast<device float*>(meta_base + DST_SPEC_META_CAND_PROBS_OFF);
        device uint2* meta_edge_meta = reinterpret_cast<device uint2*>(meta_base + DST_SPEC_META_EDGE_META_OFF);
        device uint4* meta_row_meta = reinterpret_cast<device uint4*>(meta_base + DST_SPEC_META_ROW_META_OFF);
        device ulong* meta_row_steps = reinterpret_cast<device ulong*>(meta_base + DST_SPEC_META_ROW_STEPS_OFF);

        threadgroup DstStochState& stoch = work.stoch;

        if (lane < DST_MAX_WIDTH) {
            if (lane < w) {
                uint oi = order[lane];
                uint dep = tg_raw_depths[oi];
                uint n_ch = is_stochastic ? uint(stoch.row_edge_count[oi]) : 0u;
                uint n_cands = (n_ch > 0u) ? uint(stoch.pool_len[oi]) : 0u;
                uint e_off = tg_row_edge_offset[lane];
                meta_row_meta[lane] = uint4(n_cands, n_ch, e_off, dep);
                meta_row_steps[lane] = desc.step_base + ulong(dep);
            } else {
                meta_row_meta[lane] = uint4(0u, 0u, 0u, 0u);
                meta_row_steps[lane] = desc.step_base;
            }
        }

        if (is_stochastic) {
            for (uint ni = 0u; ni < w; ++ni) {
                uint oi = order[ni];
                uint n_ch = uint(stoch.row_edge_count[oi]);
                if (n_ch == 0u) {
                    continue;
                }
                uint n_cands = uint(stoch.pool_len[oi]);
                if (lane < n_cands) {
                    meta_cand_ids[ni * DST_MAX_SPEC_CANDS + lane] = stoch.pool_tok[oi][lane];
                }
                uint e_base = tg_row_edge_offset[ni];
                for (uint j = 0u; j < n_ch; ++j) {
                    uint eid = uint(stoch.row_edge_ids[oi][j]);
                    uint out_e = e_base + j;
                    if (lane == 0u) {
                        uint new_child = old_to_new[stoch.edge_child_row[eid]];
                        meta_edge_meta[out_e] = uint2(new_child, uint(stoch.edge_cand_slot[eid]));
                    }
                    if (lane < n_cands) {
                        meta_cand_probs[out_e * DST_MAX_SPEC_CANDS + lane] = stoch.edge_probs[eid][lane];
                    }
                }
            }
        }
    }
}


// =============================================================================
// Cross-lane GPU pooled verify row allocator (`draft_select_tree_pool_rows`).
// =============================================================================
//
// Consumes the per-lane canonicalized trees and calibrated acceptance estimates
// emitted by `draft_select_tree_gpu`, globally maximizes
//   sum_l expected_accepted_tokens_l / (step_cost_ms[total_rows] + kv_pass_ms)
// across all active lanes within `[min_total_rows, max_total_rows]` and
// `1 <= W_l <= lane_caps[l]`, compacts pruned lanes in-place (preserving valid
// parent/depth/ancestor-mask invariants and lossless `SpecTreeRejectMeta`), and
// optionally packs contiguous verify tokens + per-lane `(offset, width)` metadata.
//
// `verify_estimates` is strictly read-only so host readback after the round sync
// still sees every lane's full un-pruned `W <= 16` calibrated tree estimates.

constant uint DST_POOL_MAX_LANES = 8u;
constant uint DST_POOL_MAX_TOTAL_ROWS = 32u;
constant uint DST_POOL_FLAG_EMIT_SPEC_META = 1u;
constant uint DST_POOL_FLAG_WRITE_PACKED = 2u;

struct DraftSelectPoolParams {
    uint lanes;
    uint min_total_rows;
    uint max_total_rows;
    uint flags;
    uint is_stochastic_mask;
    float per_pass_ms_per_1k_kv;
    float min_node_probability;
    uint _pad0;
    uint lane_caps[8];
    uint lane_min_widths[8];
    float lane_kv_1k[8];
    float step_cost_ms[33];
    uint _pad1[3];
};

static_assert(sizeof(DraftSelectPoolParams) == 272,
              "DraftSelectPoolParams must be 272 bytes");

inline float dst_pool_eval_cost(constant DraftSelectPoolParams& params,
                                uint total_rows,
                                float kv_passes_1k) {
    uint idx = min(total_rows, DST_POOL_MAX_TOTAL_ROWS);
    float base_c = params.step_cost_ms[idx];
    if (!(base_c > 0.0f) || !dst_is_finite(base_c)) {
        base_c = float(max(total_rows, 1u));
    }
    float kv_c = (params.per_pass_ms_per_1k_kv > 0.0f && dst_is_finite(params.per_pass_ms_per_1k_kv))
        ? (params.per_pass_ms_per_1k_kv * max(kv_passes_1k, 0.0f))
        : 0.0f;
    return max(base_c + kv_c, 1.0e-6f);
}

// Single-threadgroup (`32` threads = 1 simdgroup) cross-lane pooled row selector.
kernel void draft_select_tree_pool_rows(device uint* verify_tokens                  [[buffer(0)]],
                                        device int* verify_parent                   [[buffer(1)]],
                                        device uint* verify_depths                  [[buffer(2)]],
                                        device uint* verify_anc_masks               [[buffer(3)]],
                                        device uint* verify_width                   [[buffer(4)]],
                                        device const float* verify_estimates        [[buffer(5)]],
                                        device uchar* spec_meta                     [[buffer(6)]],
                                        device uint* packed_tokens                  [[buffer(7)]],
                                        device uint* packed_lane_meta               [[buffer(8)]],
                                        constant DraftSelectPoolParams& params      [[buffer(9)]],
                                        uint lane                                   [[thread_index_in_threadgroup]]) {
    if (lane >= DST_TG_THREADS) {
        return;
    }
    uint lanes = min(params.lanes, DST_POOL_MAX_LANES);
    if (lanes == 0u) {
        return;
    }

    bool emit_spec_meta = (params.flags & DST_POOL_FLAG_EMIT_SPEC_META) != 0u;
    bool write_packed = (params.flags & DST_POOL_FLAG_WRITE_PACKED) != 0u;

    threadgroup uint raw_w[DST_POOL_MAX_LANES];
    threadgroup uint avail_w[DST_POOL_MAX_LANES];
    threadgroup uint best_w[DST_POOL_MAX_LANES];
    threadgroup uint ranked_row[DST_POOL_MAX_LANES][DST_MAX_NODES];
    threadgroup float ranked_est[DST_POOL_MAX_LANES][DST_MAX_NODES];
    threadgroup uint lane_off[DST_POOL_MAX_LANES + 1u];

    threadgroup uint new_order[DST_MAX_WIDTH];
    threadgroup uint old_to_new[DST_MAX_WIDTH];
    threadgroup uint new_tokens[DST_MAX_WIDTH];
    threadgroup int new_parent[DST_MAX_WIDTH];
    threadgroup uint new_depths[DST_MAX_WIDTH];
    threadgroup uint new_anc_masks[DST_MAX_WIDTH];
    threadgroup uint4 old_row_meta[DST_MAX_WIDTH];
    threadgroup uint2 old_edge_meta[DST_MAX_WIDTH];
    threadgroup ulong old_row_steps[DST_MAX_WIDTH];
    threadgroup uint4 new_row_meta[DST_MAX_WIDTH];
    threadgroup uint2 new_edge_meta[DST_MAX_WIDTH];
    threadgroup ulong new_row_steps[DST_MAX_WIDTH];

    // Step 1: For each lane, rank ALL non-root nodes `1..raw_w[l]` descending by
    // `(estimate DESC, depth ASC, canonical_row ASC)` while capping Step 2 selection
    // at `avail_w[l] = min(raw_w[l], cap_w)`. Because `draft_select_tree_gpu`
    // canonicalizes trees longest-spine-first, ranking the full `1..rw` tree ensures
    // high-probability off-spine branches past `cap_w` are never dropped before
    // top-k selection, and because `est[parent] >= est[child]` and
    // `depth[parent] < depth[child]` across all `1..rw`, every prefix `0..k` plus
    // root `0` is guaranteed to be a connected valid subtree and to keep a
    // contiguous prefix of every stochastic parent's without-replacement edges.
    for (uint l = 0u; l < lanes; ++l) {
        uint rw = clamp(verify_width[l], 1u, DST_MAX_WIDTH);
        uint cap_w = clamp(params.lane_caps[l], 1u, DST_MAX_WIDTH);
        uint aw = max(1u, min(rw, cap_w));
        if (lane == 0u) {
            raw_w[l] = rw;
            avail_w[l] = aw;
        }
        uint base = l * DST_MAX_WIDTH;
        bool active = (lane >= 1u && lane < rw);
        float est_v = active ? verify_estimates[base + lane] : -INFINITY;
        if (active && (!dst_is_finite(est_v) || est_v < 0.0f)) {
            est_v = 0.0f;
        }
        uint my_ek = active ? dst_float_total_key(est_v) : 0u;
        uint my_dep = active ? verify_depths[base + lane] : 0xFFFFFFFFu;
        uint rank = 0u;
        for (uint other = 1u; other < rw; ++other) {
            uint o_ek = simd_broadcast(my_ek, ushort(other));
            uint o_dep = simd_broadcast(my_dep, ushort(other));
            if (active && other != lane) {
                bool o_better = (o_ek > my_ek)
                    || (o_ek == my_ek && (o_dep < my_dep || (o_dep == my_dep && other < lane)));
                if (o_better) {
                    rank += 1u;
                }
            }
        }
        if (active && rank < DST_MAX_NODES) {
            ranked_row[l][rank] = lane;
            ranked_est[l][rank] = est_v;
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    // Step 2: Cross-lane global best-first marginal yield optimization.
    if (lane == 0u) {
        uint min_tot = clamp(params.min_total_rows, lanes, DST_POOL_MAX_TOTAL_ROWS);
        uint max_tot = clamp(params.max_total_rows, min_tot, DST_POOL_MAX_TOTAL_ROWS);
        float min_prob = (params.min_node_probability > 0.0f && dst_is_finite(params.min_node_probability))
            ? params.min_node_probability
            : 0.0f;

        uint cur_w[DST_POOL_MAX_LANES];
        uint cur_total = 0u;
        for (uint l = 0u; l < lanes; ++l) {
            uint mw = max(1u, min(params.lane_min_widths[l], avail_w[l]));
            cur_w[l] = mw;
            cur_total += mw;
        }
        while (cur_total > max_tot) {
            uint trim_l = DST_POOL_MAX_LANES;
            uint max_w_l = 1u;
            for (uint l = 0u; l < lanes; ++l) {
                if (cur_w[l] > max_w_l) {
                    max_w_l = cur_w[l];
                    trim_l = l;
                }
            }
            if (trim_l >= lanes) {
                break;
            }
            cur_w[trim_l] -= 1u;
            cur_total -= 1u;
        }

        float cur_expected = 0.0f;
        float cur_kv_passes = 0.0f;
        for (uint l = 0u; l < lanes; ++l) {
            cur_expected += 1.0f;
            for (uint j = 0u; j + 1u < cur_w[l]; ++j) {
                cur_expected += ranked_est[l][j];
            }
            uint passes = (cur_w[l] + 7u) / 8u;
            cur_kv_passes += float(passes) * max(params.lane_kv_1k[l], 0.0f);
        }

        bool has_best = false;
        float best_yield = -1.0f;
        uint best_total = cur_total;
        for (uint l = 0u; l < lanes; ++l) {
            best_w[l] = cur_w[l];
        }
        if (cur_total >= min_tot) {
            has_best = true;
            best_yield = cur_expected / dst_pool_eval_cost(params, cur_total, cur_kv_passes);
            best_total = cur_total;
        }

        while (cur_total < max_tot) {
            uint win_l = DST_POOL_MAX_LANES;
            float win_gain = -1.0f;
            for (uint l = 0u; l < lanes; ++l) {
                if (cur_w[l] < avail_w[l]) {
                    float g = ranked_est[l][cur_w[l] - 1u];
                    if (g > win_gain) {
                        win_gain = g;
                        win_l = l;
                    }
                }
            }
            if (win_l >= lanes) {
                break;
            }
            if (cur_total >= min_tot && win_gain < min_prob) {
                break;
            }
            uint prev_w = cur_w[win_l];
            uint next_w = prev_w + 1u;
            cur_w[win_l] = next_w;
            cur_total += 1u;
            cur_expected += win_gain;
            uint prev_passes = (prev_w + 7u) / 8u;
            uint next_passes = (next_w + 7u) / 8u;
            if (next_passes > prev_passes) {
                cur_kv_passes += float(next_passes - prev_passes) * max(params.lane_kv_1k[win_l], 0.0f);
            }
            if (cur_total >= min_tot) {
                float y = cur_expected / dst_pool_eval_cost(params, cur_total, cur_kv_passes);
                if (!has_best || y > best_yield) {
                    has_best = true;
                    best_yield = y;
                    best_total = cur_total;
                    for (uint l = 0u; l < lanes; ++l) {
                        best_w[l] = cur_w[l];
                    }
                }
            }
        }
        if (!has_best) {
            best_total = cur_total;
            for (uint l = 0u; l < lanes; ++l) {
                best_w[l] = cur_w[l];
            }
        }
        lane_off[0] = 0u;
        for (uint l = 0u; l < lanes; ++l) {
            lane_off[l + 1u] = lane_off[l] + best_w[l];
        }
        (void)best_total;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    // Step 3: Per-lane in-place tree compaction & `SpecTreeRejectMeta` remapping.
    for (uint l = 0u; l < lanes; ++l) {
        uint old_w = raw_w[l];
        uint new_w = best_w[l];
        uint base = l * DST_MAX_WIDTH;
        uint anchor = verify_tokens[base];

        if (new_w < old_w) {
            if (lane == 0u) {
                uint keep_mask = 1u;
                for (uint j = 0u; j + 1u < new_w; ++j) {
                    keep_mask |= (1u << ranked_row[l][j]);
                }
                uint cnt = 0u;
                for (uint oi = 0u; oi < old_w; ++oi) {
                    if ((keep_mask & (1u << oi)) != 0u) {
                        new_order[cnt] = oi;
                        old_to_new[oi] = cnt;
                        cnt += 1u;
                    } else {
                        old_to_new[oi] = DST_MAX_WIDTH;
                    }
                }
                for (uint ni = 0u; ni < new_w; ++ni) {
                    uint oi = new_order[ni];
                    new_tokens[ni] = verify_tokens[base + oi];
                    int op = verify_parent[base + oi];
                    if (op < 0 || oi == 0u) {
                        new_parent[ni] = -1;
                        new_depths[ni] = 0u;
                        new_anc_masks[ni] = 1u << ni;
                    } else {
                        uint np = old_to_new[uint(op)];
                        new_parent[ni] = int(np);
                        new_depths[ni] = new_depths[np] + 1u;
                        new_anc_masks[ni] = new_anc_masks[np] | (1u << ni);
                    }
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            if (lane < DST_MAX_WIDTH) {
                if (lane < new_w) {
                    verify_tokens[base + lane] = new_tokens[lane];
                    verify_parent[base + lane] = new_parent[lane];
                    verify_depths[base + lane] = new_depths[lane];
                    verify_anc_masks[base + lane] = new_anc_masks[lane];
                } else {
                    verify_tokens[base + lane] = anchor;
                    verify_parent[base + lane] = -1;
                    verify_depths[base + lane] = 0u;
                    verify_anc_masks[base + lane] = 0u;
                }
            }
            if (lane == 0u) {
                verify_width[l] = new_w;
            }

            if (emit_spec_meta) {
                device uchar* meta_base = spec_meta + ulong(l) * DST_SPEC_META_STRIDE_BYTES;
                device uint* meta_cand_ids =
                    reinterpret_cast<device uint*>(meta_base + DST_SPEC_META_CAND_IDS_OFF);
                device float* meta_cand_probs =
                    reinterpret_cast<device float*>(meta_base + DST_SPEC_META_CAND_PROBS_OFF);
                device uint2* meta_edge_meta =
                    reinterpret_cast<device uint2*>(meta_base + DST_SPEC_META_EDGE_META_OFF);
                device uint4* meta_row_meta =
                    reinterpret_cast<device uint4*>(meta_base + DST_SPEC_META_ROW_META_OFF);
                device ulong* meta_row_steps =
                    reinterpret_cast<device ulong*>(meta_base + DST_SPEC_META_ROW_STEPS_OFF);

                if (lane < DST_MAX_WIDTH) {
                    old_row_meta[lane] = meta_row_meta[lane];
                    old_edge_meta[lane] = meta_edge_meta[lane];
                    old_row_steps[lane] = meta_row_steps[lane];
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);

                bool is_stoch = ((params.is_stochastic_mask >> l) & 1u) != 0u;
                if (is_stoch) {
                    uint edge_cursor = 0u;
                    for (uint ni = 0u; ni < new_w; ++ni) {
                        uint oi = new_order[ni];
                        uint4 rm = old_row_meta[oi];
                        uint n_cands = min(rm.x, DST_MAX_SPEC_CANDS);
                        uint n_ch = rm.y;
                        uint old_e0 = rm.z;
                        uint row_e0 = edge_cursor;
                        uint kept_ch = 0u;

                        if (n_ch > 0u && n_cands > 0u) {
                            // `ni <= oi` always holds in strictly ascending compaction, so
                            // disjoint row copies never overwrite unread source rows.
                            if (ni != oi && lane < n_cands) {
                                meta_cand_ids[ni * DST_MAX_SPEC_CANDS + lane] =
                                    meta_cand_ids[oi * DST_MAX_SPEC_CANDS + lane];
                            }
                            for (uint j = 0u; j < n_ch; ++j) {
                                uint old_e = old_e0 + j;
                                if (old_e >= DST_MAX_WIDTH) {
                                    break;
                                }
                                uint2 em = old_edge_meta[old_e];
                                uint mapped_child = (em.x < old_w) ? old_to_new[em.x] : DST_MAX_WIDTH;
                                if (mapped_child < new_w && edge_cursor < DST_MAX_WIDTH) {
                                    if (edge_cursor != old_e && lane < n_cands) {
                                        meta_cand_probs[edge_cursor * DST_MAX_SPEC_CANDS + lane] =
                                            meta_cand_probs[old_e * DST_MAX_SPEC_CANDS + lane];
                                    }
                                    if (lane == 0u) {
                                        new_edge_meta[edge_cursor] = uint2(mapped_child, em.y);
                                    }
                                    edge_cursor += 1u;
                                    kept_ch += 1u;
                                }
                            }
                        }
                        if (lane == 0u) {
                            new_row_meta[ni] = uint4(
                                (kept_ch > 0u) ? n_cands : 0u,
                                kept_ch,
                                row_e0,
                                new_depths[ni]);
                            new_row_steps[ni] = old_row_steps[oi];
                        }
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    if (lane < DST_MAX_WIDTH) {
                        if (lane < new_w) {
                            meta_row_meta[lane] = new_row_meta[lane];
                            meta_row_steps[lane] = new_row_steps[lane];
                        } else {
                            meta_row_meta[lane] = uint4(0u, 0u, 0u, 0u);
                            meta_row_steps[lane] = old_row_steps[0];
                        }
                        if (lane < edge_cursor) {
                            meta_edge_meta[lane] = new_edge_meta[lane];
                        }
                    }
                } else if (lane < DST_MAX_WIDTH) {
                    if (lane < new_w) {
                        uint oi = new_order[lane];
                        meta_row_meta[lane] = uint4(0u, 0u, 0u, new_depths[lane]);
                        meta_row_steps[lane] = old_row_steps[oi];
                    } else {
                        meta_row_meta[lane] = uint4(0u, 0u, 0u, 0u);
                        meta_row_steps[lane] = old_row_steps[0];
                    }
                }
            }
        } else if (lane == 0u) {
            verify_width[l] = new_w;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Step 4: Optionally write packed cross-lane contiguous verify tokens & lane metadata.
    if (write_packed) {
        if (lane < lanes) {
            packed_lane_meta[lane * 2u] = lane_off[lane];
            packed_lane_meta[lane * 2u + 1u] = best_w[lane];
        }
        if (lane == 0u) {
            packed_lane_meta[lanes * 2u] = lane_off[lanes];
        }
        for (uint l = 0u; l < lanes; ++l) {
            uint w_l = best_w[l];
            uint off_l = lane_off[l];
            if (lane < w_l && (off_l + lane) < DST_POOL_MAX_TOTAL_ROWS) {
                packed_tokens[off_l + lane] = verify_tokens[l * DST_MAX_WIDTH + lane];
            }
        }
    }
}
