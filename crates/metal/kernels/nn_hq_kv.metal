// Universal Metal 3.1+ full-head folded-Hadamard `HqK4V3` dense paged KV
// codec, rotation bridges, compaction, and paged attention kernels.
//
// Strictly model-agnostic and parameterized by `(head_dim in {128, 256})`:
// - Rotation: per-`(attn_layer, kv_head)` SplitMix64 Rademacher signs +
//   full-head normalized Walsh-Hadamard `H_d` + per-pair `SO(2)` `2x2` Haar
//   (`Full-H_d + 2x2 Haar`), executed purely in SIMD warp registers with
//   `0 B` threadgroup SRAM and `0` threadgroup barriers.
// - Keys (`K4`): `256` 2D `half2` Lloyd-Max centroids (`1 KiB`), `128x128 tau=4`
//   `uchar4` shortlist LUT (`64 KiB`, `100.000%` exact coverage), 1-pass
//   norm-correcting `half` scale `s_nc = ||y|| / ||c_hat||`, `head_dim / 2` B/row.
// - Values (`V3`): `64` 2D `half2` Lloyd-Max centroids (`256 B`), `128x128 tau=4`
//   `uchar4` shortlist LUT (`64 KiB`, `100.000%` exact coverage), 1-pass
//   norm-correcting `half` scale `s_nc = ||y|| / ||c_hat||`, SIMD-coalesced
//   split-plane `4+2` packing (`12 B` per 32 dims -> `3 * head_dim / 8` B/row).
// - All pool byte offsets use 64-bit `ulong` arithmetic (`> 4 GiB` safe).

#include <metal_stdlib>

using namespace metal;

constant constexpr uint HQ_LANES = 32u;
constant constexpr uint HQ_SHORTLIST_GRID = 128u;
constant constexpr float HQ_SHORTLIST_BOUND = 5.0f;
constant constexpr float HQ_SHORTLIST_SCALE = 12.8f; // 128.0 / (2.0 * 5.0)
constant constexpr float HQ_NORM_SQ_EPS = 1e-24f;
constant constexpr float HQ_INV_SQRT_128 = 0.08838834764831845f;
constant constexpr float HQ_INV_SQRT_256 = 0.0625f;
constant constexpr uint HQ_TREE_MAX_WIDTH = 32u;

// ---------------------------------------------------------------------------
// 1:1 Parameter Structs (mirrored in `crates/metal/src/hq_kv.rs`)
// ---------------------------------------------------------------------------

struct HqRotParams {
    uint rows;
    uint num_q_heads;
    uint num_kv_heads;
    uint head_dim;
    uint attn_layer;
    uint q_row_stride;
    uint gate_row_stride;
    uint out_row_stride;
};

struct HqWriteKPagedParams {
    uint tokens;
    uint num_kv_heads;
    uint head_dim;
    uint rotary_dim;
    uint start_pos;
    uint rotary_angle;
    uint page_size;
    uint attn_layer;
    uint slot_bytes;
    uint k_data_offset;
    uint k_scale_offset;
    uint k_src_row_stride;
    uint k_src_col_offset;
    float rope_theta;
};

struct HqWriteKTreePagedParams {
    HqWriteKPagedParams base;
    uint depths[HQ_TREE_MAX_WIDTH];
};

struct HqWriteVPagedParams {
    uint tokens;
    uint num_kv_heads;
    uint head_dim;
    uint start_pos;
    uint page_size;
    uint attn_layer;
    uint slot_bytes;
    uint v_data_offset;
    uint v_scale_offset;
    uint v_src_row_stride;
    uint v_src_col_offset;
    uint _pad0;
};

struct HqCompactTreePagedParams {
    uint slot_bytes;
    uint layer_stride;
    uint k_data_offset0;
    uint k_scale_offset0;
    uint v_data_offset0;
    uint v_scale_offset0;
    uint page_size;
    uint num_kv_heads;
    uint head_dim;
    uint num_layers;
    uint base_pos;
    uint accepted_count;
    uint accepted_rows[HQ_TREE_MAX_WIDTH];
};

struct HqAttnPagedParams {
    uint tokens;
    uint num_q_heads;
    uint num_kv_heads;
    uint head_dim;
    uint offset;
    uint page_size;
    uint attn_layer;
    uint slot_bytes;
    uint k_data_offset;
    uint k_scale_offset;
    uint v_data_offset;
    uint v_scale_offset;
    uint splits;
    uint chunk;
    float scale;
    uint _pad0;
};

struct HqAttnTreePagedParams {
    HqAttnPagedParams base;
    uint anc_masks[HQ_TREE_MAX_WIDTH];
};

// ---------------------------------------------------------------------------
// Warp-Register Full-H_d + SO(2) 2x2 Haar Helpers (0 B SRAM, 0 barriers)
// ---------------------------------------------------------------------------

static inline float4 hq_apply_signs4(float4 v, uint sign_word, uint bit_shift) {
    uint bits = (sign_word >> bit_shift) & 0x0fu;
    v.x = ((bits & 1u) != 0u) ? -v.x : v.x;
    v.y = ((bits & 2u) != 0u) ? -v.y : v.y;
    v.z = ((bits & 4u) != 0u) ? -v.z : v.z;
    v.w = ((bits & 8u) != 0u) ? -v.w : v.w;
    return v;
}

static inline float4 hq_fwht_local4(float4 v) {
    // Stage 0 (stride 1)
    float a0 = v.x + v.y;
    float a1 = v.x - v.y;
    float a2 = v.z + v.w;
    float a3 = v.z - v.w;
    // Stage 1 (stride 2)
    return float4(a0 + a2, a1 + a3, a0 - a2, a1 - a3);
}

static inline float4 hq_fwht_full_128(float4 v, uint lane) {
    v = hq_fwht_local4(v);
    for (uint s = 0u; s < 5u; ++s) {
        const ushort mask = ushort(1u << s);
        const float4 peer = simd_shuffle_xor(v, mask);
        v = ((lane & uint(mask)) == 0u) ? (v + peer) : (peer - v);
    }
    return v * HQ_INV_SQRT_128;
}

static inline void hq_fwht_full_256(thread float4& v0, thread float4& v1, uint lane) {
    v0 = hq_fwht_local4(v0);
    v1 = hq_fwht_local4(v1);
    // Stage 2 (stride 4: local between v0 and v1)
    const float4 s0 = v0 + v1;
    const float4 s1 = v0 - v1;
    v0 = s0;
    v1 = s1;
    for (uint s = 0u; s < 5u; ++s) {
        const ushort mask = ushort(1u << s);
        const float4 p0 = simd_shuffle_xor(v0, mask);
        const float4 p1 = simd_shuffle_xor(v1, mask);
        const bool is_lo = (lane & uint(mask)) == 0u;
        v0 = is_lo ? (v0 + p0) : (p0 - v0);
        v1 = is_lo ? (v1 + p1) : (p1 - v1);
    }
    v0 *= HQ_INV_SQRT_256;
    v1 *= HQ_INV_SQRT_256;
}

static inline float4 hq_haar_fwd4(float4 v, float2 h0, float2 h1) {
    return float4(
        h0.x * v.x - h0.y * v.y,
        h0.y * v.x + h0.x * v.y,
        h1.x * v.z - h1.y * v.w,
        h1.y * v.z + h1.x * v.w);
}

static inline float4 hq_haar_inv4(float4 v, float2 h0, float2 h1) {
    return float4(
        h0.x * v.x + h0.y * v.y,
       -h0.y * v.x + h0.x * v.y,
        h1.x * v.z + h1.y * v.w,
       -h1.y * v.z + h1.x * v.w);
}

static inline float4 hq_rotate_fwd_128(
    float4 v,
    uint lane,
    device const uint* head_signs,
    device const float2* head_haar) {
    const uint sw = head_signs[lane >> 3u];
    v = hq_apply_signs4(v, sw, (lane & 7u) * 4u);
    v = hq_fwht_full_128(v, lane);
    return hq_haar_fwd4(v, head_haar[lane * 2u], head_haar[lane * 2u + 1u]);
}

static inline float4 hq_rotate_inv_128(
    float4 v,
    uint lane,
    device const uint* head_signs,
    device const float2* head_haar) {
    v = hq_haar_inv4(v, head_haar[lane * 2u], head_haar[lane * 2u + 1u]);
    v = hq_fwht_full_128(v, lane);
    const uint sw = head_signs[lane >> 3u];
    return hq_apply_signs4(v, sw, (lane & 7u) * 4u);
}

static inline void hq_rotate_fwd_256(
    thread float4& v0,
    thread float4& v1,
    uint lane,
    device const uint* head_signs,
    device const float2* head_haar) {
    const uint sw = head_signs[lane >> 2u];
    const uint sh = (lane & 3u) * 8u;
    v0 = hq_apply_signs4(v0, sw, sh);
    v1 = hq_apply_signs4(v1, sw, sh + 4u);
    hq_fwht_full_256(v0, v1, lane);
    v0 = hq_haar_fwd4(v0, head_haar[lane * 4u + 0u], head_haar[lane * 4u + 1u]);
    v1 = hq_haar_fwd4(v1, head_haar[lane * 4u + 2u], head_haar[lane * 4u + 3u]);
}

static inline void hq_rotate_inv_256(
    thread float4& v0,
    thread float4& v1,
    uint lane,
    device const uint* head_signs,
    device const float2* head_haar) {
    v0 = hq_haar_inv4(v0, head_haar[lane * 4u + 0u], head_haar[lane * 4u + 1u]);
    v1 = hq_haar_inv4(v1, head_haar[lane * 4u + 2u], head_haar[lane * 4u + 3u]);
    hq_fwht_full_256(v0, v1, lane);
    const uint sw = head_signs[lane >> 2u];
    const uint sh = (lane & 3u) * 8u;
    v0 = hq_apply_signs4(v0, sw, sh);
    v1 = hq_apply_signs4(v1, sw, sh + 4u);
}

// ---------------------------------------------------------------------------
// 128x128 tau=4 Shortlist Nearest-Centroid Assignment & Codebook Loads
// ---------------------------------------------------------------------------

static inline uchar hq_assign_pair(
    float z0,
    float z1,
    constant half2* centroids,
    device const uchar4* shortlist,
    thread float& norm_c_sq_acc) {
    const int ix = clamp(int(floor((z0 + HQ_SHORTLIST_BOUND) * HQ_SHORTLIST_SCALE)), 0, int(HQ_SHORTLIST_GRID) - 1);
    const int iy = clamp(int(floor((z1 + HQ_SHORTLIST_BOUND) * HQ_SHORTLIST_SCALE)), 0, int(HQ_SHORTLIST_GRID) - 1);
    const uchar4 cand = shortlist[uint(ix) * HQ_SHORTLIST_GRID + uint(iy)];

    uchar best_idx = cand.x;
    float2 best_c = float2(centroids[best_idx]);
    float dx = z0 - best_c.x;
    float dy = z1 - best_c.y;
    float best_d2 = dx * dx + dy * dy;

    const uchar others[3] = { cand.y, cand.z, cand.w };
    for (uint k = 0u; k < 3u; ++k) {
        const uchar cid = others[k];
        const float2 c = float2(centroids[cid]);
        const float cx = z0 - c.x;
        const float cy = z1 - c.y;
        const float d2 = cx * cx + cy * cy;
        if (d2 < best_d2 || (d2 == best_d2 && cid < best_idx)) {
            best_d2 = d2;
            best_idx = cid;
            best_c = c;
        }
    }
    norm_c_sq_acc += best_c.x * best_c.x + best_c.y * best_c.y;
    return best_idx;
}

// Load 4 rotated K4 elements for lane `lane` (HD=128).
static inline float4 hq_load_k4_128(
    device const uchar* k_row,
    float k_scale,
    uint lane,
    constant half2* k4_centroids) {
    const ushort codes = reinterpret_cast<device const ushort*>(k_row)[lane];
    const float2 p0 = float2(k4_centroids[codes & 0xffu]);
    const float2 p1 = float2(k4_centroids[codes >> 8u]);
    return float4(p0.x, p0.y, p1.x, p1.y) * k_scale;
}

// Load 8 rotated K4 elements for lane `lane` (HD=256).
static inline void hq_load_k4_256(
    device const uchar* k_row,
    float k_scale,
    uint lane,
    constant half2* k4_centroids,
    thread float4& out0,
    thread float4& out1) {
    const uchar4 codes = reinterpret_cast<device const uchar4*>(k_row)[lane];
    const float2 p0 = float2(k4_centroids[codes.x]);
    const float2 p1 = float2(k4_centroids[codes.y]);
    const float2 p2 = float2(k4_centroids[codes.z]);
    const float2 p3 = float2(k4_centroids[codes.w]);
    out0 = float4(p0.x, p0.y, p1.x, p1.y) * k_scale;
    out1 = float4(p2.x, p2.y, p3.x, p3.y) * k_scale;
}

// Load 4 rotated V3 elements for lane `lane` (HD=128) from split-plane 4+2 layout.
static inline float4 hq_load_v3_128(
    device const uchar* v_row,
    float v_scale,
    uint lane,
    constant half2* v3_centroids) {
    const uint chunk = lane >> 3u;
    const uint sub = lane & 7u;
    const uint base = chunk * 12u;
    const uchar lo_byte = v_row[base + sub];
    const uchar hi_byte = v_row[base + 8u + (sub >> 1u)];
    const uchar hi_nib = ((sub & 1u) == 0u) ? (hi_byte & 0x0fu) : (hi_byte >> 4u);
    const uchar idx0 = (lo_byte & 0x0fu) | ((hi_nib & 0x03u) << 4u);
    const uchar idx1 = (lo_byte >> 4u) | ((hi_nib & 0x0cu) << 2u);
    const float2 p0 = float2(v3_centroids[idx0]);
    const float2 p1 = float2(v3_centroids[idx1]);
    return float4(p0.x, p0.y, p1.x, p1.y) * v_scale;
}

// Load 8 rotated V3 elements for lane `lane` (HD=256) from split-plane 4+2 layout.
static inline void hq_load_v3_256(
    device const uchar* v_row,
    float v_scale,
    uint lane,
    constant half2* v3_centroids,
    thread float4& out0,
    thread float4& out1) {
    const uint chunk = lane >> 2u;
    const uint sub = lane & 3u;
    const uint base = chunk * 12u;
    const ushort lo2 = *reinterpret_cast<device const ushort*>(v_row + base + 2u * sub);
    const uchar lo0 = uchar(lo2 & 0xffu);
    const uchar lo1 = uchar(lo2 >> 8u);
    const uchar hi = v_row[base + 8u + sub];
    const uchar idx0 = (lo0 & 0x0fu) | ((hi & 0x03u) << 4u);
    const uchar idx1 = (lo0 >> 4u) | ((hi & 0x0cu) << 2u);
    const uchar idx2 = (lo1 & 0x0fu) | (hi & 0x30u);
    const uchar idx3 = (lo1 >> 4u) | ((hi & 0xc0u) >> 2u);
    const float2 p0 = float2(v3_centroids[idx0]);
    const float2 p1 = float2(v3_centroids[idx1]);
    const float2 p2 = float2(v3_centroids[idx2]);
    const float2 p3 = float2(v3_centroids[idx3]);
    out0 = float4(p0.x, p0.y, p1.x, p1.y) * v_scale;
    out1 = float4(p2.x, p2.y, p3.x, p3.y) * v_scale;
}

// ---------------------------------------------------------------------------
// Store Helpers: 1-Pass Norm-Correcting K4 & Split-Plane 4+2 V3
// ---------------------------------------------------------------------------

static inline void hq_encode_store_k4_128(
    float4 y,
    uint lane,
    constant half2* k4_centroids,
    device const uchar4* k4_shortlist,
    device uchar* k_dst,
    device half* k_scale_dst) {
    const float norm_y_sq = simd_sum(dot(y, y));
    if (norm_y_sq <= HQ_NORM_SQ_EPS) {
        reinterpret_cast<device ushort*>(k_dst)[lane] = ushort(0u);
        if (lane == 0u) {
            *k_scale_dst = half(0.0f);
        }
        return;
    }
    const float norm_y = sqrt(norm_y_sq);
    const float inv_s0 = sqrt(128.0f) / norm_y;
    float local_c_sq = 0.0f;
    const uchar c0 = hq_assign_pair(y.x * inv_s0, y.y * inv_s0, k4_centroids, k4_shortlist, local_c_sq);
    const uchar c1 = hq_assign_pair(y.z * inv_s0, y.w * inv_s0, k4_centroids, k4_shortlist, local_c_sq);
    reinterpret_cast<device ushort*>(k_dst)[lane] = ushort(uint(c0) | (uint(c1) << 8u));
    const float norm_c_sq = simd_sum(local_c_sq);
    if (lane == 0u) {
        *k_scale_dst = (norm_c_sq > HQ_NORM_SQ_EPS) ? half(norm_y / sqrt(norm_c_sq)) : half(0.0f);
    }
}

static inline void hq_encode_store_k4_256(
    float4 y0,
    float4 y1,
    uint lane,
    constant half2* k4_centroids,
    device const uchar4* k4_shortlist,
    device uchar* k_dst,
    device half* k_scale_dst) {
    const float norm_y_sq = simd_sum(dot(y0, y0) + dot(y1, y1));
    if (norm_y_sq <= HQ_NORM_SQ_EPS) {
        reinterpret_cast<device uchar4*>(k_dst)[lane] = uchar4(0u);
        if (lane == 0u) {
            *k_scale_dst = half(0.0f);
        }
        return;
    }
    const float norm_y = sqrt(norm_y_sq);
    const float inv_s0 = 16.0f / norm_y; // sqrt(256) = 16
    float local_c_sq = 0.0f;
    const uchar c0 = hq_assign_pair(y0.x * inv_s0, y0.y * inv_s0, k4_centroids, k4_shortlist, local_c_sq);
    const uchar c1 = hq_assign_pair(y0.z * inv_s0, y0.w * inv_s0, k4_centroids, k4_shortlist, local_c_sq);
    const uchar c2 = hq_assign_pair(y1.x * inv_s0, y1.y * inv_s0, k4_centroids, k4_shortlist, local_c_sq);
    const uchar c3 = hq_assign_pair(y1.z * inv_s0, y1.w * inv_s0, k4_centroids, k4_shortlist, local_c_sq);
    reinterpret_cast<device uchar4*>(k_dst)[lane] = uchar4(c0, c1, c2, c3);
    const float norm_c_sq = simd_sum(local_c_sq);
    if (lane == 0u) {
        *k_scale_dst = (norm_c_sq > HQ_NORM_SQ_EPS) ? half(norm_y / sqrt(norm_c_sq)) : half(0.0f);
    }
}

static inline void hq_encode_store_v3_128(
    float4 y,
    uint lane,
    constant half2* v3_centroids,
    device const uchar4* v3_shortlist,
    device uchar* v_dst,
    device half* v_scale_dst) {
    const uint chunk = lane >> 3u;
    const uint sub = lane & 7u;
    const uint base = chunk * 12u;
    const float norm_y_sq = simd_sum(dot(y, y));
    if (norm_y_sq <= HQ_NORM_SQ_EPS) {
        v_dst[base + sub] = uchar(0u);
        if ((lane & 1u) == 0u) {
            v_dst[base + 8u + (sub >> 1u)] = uchar(0u);
        }
        if (lane == 0u) {
            *v_scale_dst = half(0.0f);
        }
        return;
    }
    const float norm_y = sqrt(norm_y_sq);
    const float inv_s0 = sqrt(128.0f) / norm_y;
    float local_c_sq = 0.0f;
    const uchar c0 = hq_assign_pair(y.x * inv_s0, y.y * inv_s0, v3_centroids, v3_shortlist, local_c_sq);
    const uchar c1 = hq_assign_pair(y.z * inv_s0, y.w * inv_s0, v3_centroids, v3_shortlist, local_c_sq);
    v_dst[base + sub] = uchar((c0 & 0x0fu) | ((c1 & 0x0fu) << 4u));
    const uint my_hi = ((uint(c0) >> 4u) & 3u) | (((uint(c1) >> 4u) & 3u) << 2u);
    const uint peer_hi = simd_shuffle_xor(my_hi, ushort(1));
    if ((lane & 1u) == 0u) {
        v_dst[base + 8u + (sub >> 1u)] = uchar(my_hi | (peer_hi << 4u));
    }
    const float norm_c_sq = simd_sum(local_c_sq);
    if (lane == 0u) {
        *v_scale_dst = (norm_c_sq > HQ_NORM_SQ_EPS) ? half(norm_y / sqrt(norm_c_sq)) : half(0.0f);
    }
}

static inline void hq_encode_store_v3_256(
    float4 y0,
    float4 y1,
    uint lane,
    constant half2* v3_centroids,
    device const uchar4* v3_shortlist,
    device uchar* v_dst,
    device half* v_scale_dst) {
    const uint chunk = lane >> 2u;
    const uint sub = lane & 3u;
    const uint base = chunk * 12u;
    const float norm_y_sq = simd_sum(dot(y0, y0) + dot(y1, y1));
    if (norm_y_sq <= HQ_NORM_SQ_EPS) {
        *reinterpret_cast<device ushort*>(v_dst + base + 2u * sub) = ushort(0u);
        v_dst[base + 8u + sub] = uchar(0u);
        if (lane == 0u) {
            *v_scale_dst = half(0.0f);
        }
        return;
    }
    const float norm_y = sqrt(norm_y_sq);
    const float inv_s0 = 16.0f / norm_y;
    float local_c_sq = 0.0f;
    const uchar c0 = hq_assign_pair(y0.x * inv_s0, y0.y * inv_s0, v3_centroids, v3_shortlist, local_c_sq);
    const uchar c1 = hq_assign_pair(y0.z * inv_s0, y0.w * inv_s0, v3_centroids, v3_shortlist, local_c_sq);
    const uchar c2 = hq_assign_pair(y1.x * inv_s0, y1.y * inv_s0, v3_centroids, v3_shortlist, local_c_sq);
    const uchar c3 = hq_assign_pair(y1.z * inv_s0, y1.w * inv_s0, v3_centroids, v3_shortlist, local_c_sq);
    const uchar lo0 = uchar((c0 & 0x0fu) | ((c1 & 0x0fu) << 4u));
    const uchar lo1 = uchar((c2 & 0x0fu) | ((c3 & 0x0fu) << 4u));
    *reinterpret_cast<device ushort*>(v_dst + base + 2u * sub) = ushort(uint(lo0) | (uint(lo1) << 8u));
    v_dst[base + 8u + sub] = uchar(
        ((uint(c0) >> 4u) & 3u)
        | (((uint(c1) >> 4u) & 3u) << 2u)
        | (((uint(c2) >> 4u) & 3u) << 4u)
        | (((uint(c3) >> 4u) & 3u) << 6u));
    const float norm_c_sq = simd_sum(local_c_sq);
    if (lane == 0u) {
        *v_scale_dst = (norm_c_sq > HQ_NORM_SQ_EPS) ? half(norm_y / sqrt(norm_c_sq)) : half(0.0f);
    }
}

// ---------------------------------------------------------------------------
// Query Forward Rotation & Output Inverse Rotation (+ Pre-Gate Fused Bridge)
// ---------------------------------------------------------------------------

kernel void hq_rot_q_f32(
    device const float* q_in [[buffer(0)]],
    device float* q_out [[buffer(1)]],
    device const uint* sign_words [[buffer(2)]],
    device const float2* haar_pairs [[buffer(3)]],
    constant HqRotParams& p [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint t = group.x;
    const uint qh = group.y;
    if (t >= p.rows || qh >= p.num_q_heads) {
        return;
    }
    const uint repeat = p.num_q_heads / p.num_kv_heads;
    const uint kvh = qh / repeat;
    const ulong head_id = ulong(p.attn_layer) * ulong(p.num_kv_heads) + ulong(kvh);
    device const uint* head_signs = sign_words + head_id * ulong(p.head_dim / 32u);
    device const float2* head_haar = haar_pairs + head_id * ulong(p.head_dim / 2u);

    device const float* src = q_in + ulong(t) * ulong(p.q_row_stride) + ulong(qh) * ulong(p.head_dim);
    device float* dst = q_out + ulong(t) * ulong(p.out_row_stride) + ulong(qh) * ulong(p.head_dim);

    if (p.head_dim == 128u) {
        float4 v = reinterpret_cast<device const float4*>(src)[lane];
        v = hq_rotate_fwd_128(v, lane, head_signs, head_haar);
        reinterpret_cast<device float4*>(dst)[lane] = v;
    } else {
        float4 v0 = reinterpret_cast<device const float4*>(src)[lane * 2u + 0u];
        float4 v1 = reinterpret_cast<device const float4*>(src)[lane * 2u + 1u];
        hq_rotate_fwd_256(v0, v1, lane, head_signs, head_haar);
        reinterpret_cast<device float4*>(dst)[lane * 2u + 0u] = v0;
        reinterpret_cast<device float4*>(dst)[lane * 2u + 1u] = v1;
    }
}

kernel void hq_inv_rot_out_f32(
    device const float* o_in [[buffer(0)]],
    device float* o_out [[buffer(1)]],
    device const uint* sign_words [[buffer(2)]],
    device const float2* haar_pairs [[buffer(3)]],
    constant HqRotParams& p [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint t = group.x;
    const uint qh = group.y;
    if (t >= p.rows || qh >= p.num_q_heads) {
        return;
    }
    const uint repeat = p.num_q_heads / p.num_kv_heads;
    const uint kvh = qh / repeat;
    const ulong head_id = ulong(p.attn_layer) * ulong(p.num_kv_heads) + ulong(kvh);
    device const uint* head_signs = sign_words + head_id * ulong(p.head_dim / 32u);
    device const float2* head_haar = haar_pairs + head_id * ulong(p.head_dim / 2u);

    device const float* src = o_in + ulong(t) * ulong(p.q_row_stride) + ulong(qh) * ulong(p.head_dim);
    device float* dst = o_out + ulong(t) * ulong(p.out_row_stride) + ulong(qh) * ulong(p.head_dim);

    if (p.head_dim == 128u) {
        float4 v = reinterpret_cast<device const float4*>(src)[lane];
        v = hq_rotate_inv_128(v, lane, head_signs, head_haar);
        reinterpret_cast<device float4*>(dst)[lane] = v;
    } else {
        float4 v0 = reinterpret_cast<device const float4*>(src)[lane * 2u + 0u];
        float4 v1 = reinterpret_cast<device const float4*>(src)[lane * 2u + 1u];
        hq_rotate_inv_256(v0, v1, lane, head_signs, head_haar);
        reinterpret_cast<device float4*>(dst)[lane * 2u + 0u] = v0;
        reinterpret_cast<device float4*>(dst)[lane * 2u + 1u] = v1;
    }
}

kernel void hq_inv_rot_mul_sigmoid_f32(
    device const float* o_rot [[buffer(0)]],
    device const float* gate [[buffer(1)]],
    device float* o_out [[buffer(2)]],
    device const uint* sign_words [[buffer(3)]],
    device const float2* haar_pairs [[buffer(4)]],
    constant HqRotParams& p [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint t = group.x;
    const uint qh = group.y;
    if (t >= p.rows || qh >= p.num_q_heads) {
        return;
    }
    const uint repeat = p.num_q_heads / p.num_kv_heads;
    const uint kvh = qh / repeat;
    const ulong head_id = ulong(p.attn_layer) * ulong(p.num_kv_heads) + ulong(kvh);
    device const uint* head_signs = sign_words + head_id * ulong(p.head_dim / 32u);
    device const float2* head_haar = haar_pairs + head_id * ulong(p.head_dim / 2u);

    device const float* src = o_rot + ulong(t) * ulong(p.q_row_stride) + ulong(qh) * ulong(p.head_dim);
    device const float* gsrc = gate + ulong(t) * ulong(p.gate_row_stride) + ulong(qh) * ulong(p.head_dim);
    device float* dst = o_out + ulong(t) * ulong(p.out_row_stride) + ulong(qh) * ulong(p.head_dim);

    if (p.head_dim == 128u) {
        float4 v = reinterpret_cast<device const float4*>(src)[lane];
        v = hq_rotate_inv_128(v, lane, head_signs, head_haar);
        const float4 g = reinterpret_cast<device const float4*>(gsrc)[lane];
        const float4 sig = 1.0f / (1.0f + exp(-g));
        reinterpret_cast<device float4*>(dst)[lane] = v * sig;
    } else {
        float4 v0 = reinterpret_cast<device const float4*>(src)[lane * 2u + 0u];
        float4 v1 = reinterpret_cast<device const float4*>(src)[lane * 2u + 1u];
        hq_rotate_inv_256(v0, v1, lane, head_signs, head_haar);
        const float4 g0 = reinterpret_cast<device const float4*>(gsrc)[lane * 2u + 0u];
        const float4 g1 = reinterpret_cast<device const float4*>(gsrc)[lane * 2u + 1u];
        reinterpret_cast<device float4*>(dst)[lane * 2u + 0u] = v0 * (1.0f / (1.0f + exp(-g0)));
        reinterpret_cast<device float4*>(dst)[lane * 2u + 1u] = v1 * (1.0f / (1.0f + exp(-g1)));
    }
}

// ---------------------------------------------------------------------------
// Fused Paged Key Writers: RoPE / M-RoPE / Tree RoPE + Rotate + K4 Encode
// ---------------------------------------------------------------------------

static inline float hq_rope_elem(
    device const float* src,
    uint col,
    uint rot_half,
    uint rotary_dim,
    float pos,
    float theta_base) {
    if (col < rot_half) {
        const float freq = pos * pow(theta_base, -2.0f * float(col) / float(rotary_dim));
        const float c = cos(freq);
        const float s = sin(freq);
        return src[col] * c - src[col + rot_half] * s;
    } else if (col < rotary_dim) {
        const uint pair = col - rot_half;
        const float freq = pos * pow(theta_base, -2.0f * float(pair) / float(rotary_dim));
        const float c = cos(freq);
        const float s = sin(freq);
        return src[pair] * s + src[col] * c;
    }
    return src[col];
}

static inline float hq_mrope_elem(
    device const float* src,
    uint col,
    uint rot_half,
    uint rotary_dim,
    uint abs_pos,
    device const uint* positions,
    device const uchar* selector,
    float theta_base) {
    if (col < rot_half) {
        const uint axis = uint(selector[col]);
        const float coord = float(positions[abs_pos * 3u + axis]);
        const float freq = coord * pow(theta_base, -2.0f * float(col) / float(rotary_dim));
        const float c = cos(freq);
        const float s = sin(freq);
        return src[col] * c - src[col + rot_half] * s;
    } else if (col < rotary_dim) {
        const uint pair = col - rot_half;
        const uint axis = uint(selector[pair]);
        const float coord = float(positions[abs_pos * 3u + axis]);
        const float freq = coord * pow(theta_base, -2.0f * float(pair) / float(rotary_dim));
        const float c = cos(freq);
        const float s = sin(freq);
        return src[pair] * s + src[col] * c;
    }
    return src[col];
}

kernel void rope_k_paged_hqk4v3(
    device const float* k [[buffer(0)]],
    device uchar* pool [[buffer(1)]],
    device const uint* page_table [[buffer(2)]],
    constant half2* k4_centroids [[buffer(3)]],
    device const uchar4* k4_shortlist [[buffer(4)]],
    device const uint* sign_words [[buffer(5)]],
    device const float2* haar_pairs [[buffer(6)]],
    constant HqWriteKPagedParams& p [[buffer(7)]],
    device const uint* abort_flag [[buffer(8)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    if (*abort_flag != 0u) {
        return;
    }
    const uint t = group.x;
    const uint kvh = group.y;
    if (t >= p.tokens || kvh >= p.num_kv_heads) {
        return;
    }
    device const float* src = k
        + ulong(t) * ulong(p.k_src_row_stride)
        + ulong(p.k_src_col_offset)
        + ulong(kvh) * ulong(p.head_dim);
    const uint rot_half = p.rotary_dim / 2u;
    const float pos = float(p.rotary_angle + t);
    const uint abs_pos = p.start_pos + t;
    const uint phys = page_table[abs_pos / p.page_size];
    const uint in_page = abs_pos % p.page_size;
    const ulong slot_base = ulong(phys) * ulong(p.slot_bytes);
    const ulong head_slot = ulong(in_page) * ulong(p.num_kv_heads) + ulong(kvh);
    const ulong k_row_bytes = ulong(p.head_dim / 2u);
    device uchar* k_dst = pool + slot_base + ulong(p.k_data_offset) + head_slot * k_row_bytes;
    device half* k_scale_dst = reinterpret_cast<device half*>(
        pool + slot_base + ulong(p.k_scale_offset) + head_slot * 2ul);

    const ulong head_id = ulong(p.attn_layer) * ulong(p.num_kv_heads) + ulong(kvh);
    device const uint* head_signs = sign_words + head_id * ulong(p.head_dim / 32u);
    device const float2* head_haar = haar_pairs + head_id * ulong(p.head_dim / 2u);

    if (p.head_dim == 128u) {
        const uint c0 = lane * 4u;
        float4 v = float4(
            hq_rope_elem(src, c0 + 0u, rot_half, p.rotary_dim, pos, p.rope_theta),
            hq_rope_elem(src, c0 + 1u, rot_half, p.rotary_dim, pos, p.rope_theta),
            hq_rope_elem(src, c0 + 2u, rot_half, p.rotary_dim, pos, p.rope_theta),
            hq_rope_elem(src, c0 + 3u, rot_half, p.rotary_dim, pos, p.rope_theta));
        v = hq_rotate_fwd_128(v, lane, head_signs, head_haar);
        hq_encode_store_k4_128(v, lane, k4_centroids, k4_shortlist, k_dst, k_scale_dst);
    } else {
        const uint c0 = lane * 8u;
        float4 v0 = float4(
            hq_rope_elem(src, c0 + 0u, rot_half, p.rotary_dim, pos, p.rope_theta),
            hq_rope_elem(src, c0 + 1u, rot_half, p.rotary_dim, pos, p.rope_theta),
            hq_rope_elem(src, c0 + 2u, rot_half, p.rotary_dim, pos, p.rope_theta),
            hq_rope_elem(src, c0 + 3u, rot_half, p.rotary_dim, pos, p.rope_theta));
        float4 v1 = float4(
            hq_rope_elem(src, c0 + 4u, rot_half, p.rotary_dim, pos, p.rope_theta),
            hq_rope_elem(src, c0 + 5u, rot_half, p.rotary_dim, pos, p.rope_theta),
            hq_rope_elem(src, c0 + 6u, rot_half, p.rotary_dim, pos, p.rope_theta),
            hq_rope_elem(src, c0 + 7u, rot_half, p.rotary_dim, pos, p.rope_theta));
        hq_rotate_fwd_256(v0, v1, lane, head_signs, head_haar);
        hq_encode_store_k4_256(v0, v1, lane, k4_centroids, k4_shortlist, k_dst, k_scale_dst);
    }
}

kernel void mrope_k_paged_hqk4v3(
    device const float* k [[buffer(0)]],
    device const uint* positions [[buffer(1)]],
    device const uchar* selector [[buffer(2)]],
    device uchar* pool [[buffer(3)]],
    device const uint* page_table [[buffer(4)]],
    constant half2* k4_centroids [[buffer(5)]],
    device const uchar4* k4_shortlist [[buffer(6)]],
    device const uint* sign_words [[buffer(7)]],
    device const float2* haar_pairs [[buffer(8)]],
    constant HqWriteKPagedParams& p [[buffer(9)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint t = group.x;
    const uint kvh = group.y;
    if (t >= p.tokens || kvh >= p.num_kv_heads) {
        return;
    }
    device const float* src = k
        + ulong(t) * ulong(p.k_src_row_stride)
        + ulong(p.k_src_col_offset)
        + ulong(kvh) * ulong(p.head_dim);
    const uint rot_half = p.rotary_dim / 2u;
    const uint abs_pos = p.start_pos + t;
    const uint phys = page_table[abs_pos / p.page_size];
    const uint in_page = abs_pos % p.page_size;
    const ulong slot_base = ulong(phys) * ulong(p.slot_bytes);
    const ulong head_slot = ulong(in_page) * ulong(p.num_kv_heads) + ulong(kvh);
    const ulong k_row_bytes = ulong(p.head_dim / 2u);
    device uchar* k_dst = pool + slot_base + ulong(p.k_data_offset) + head_slot * k_row_bytes;
    device half* k_scale_dst = reinterpret_cast<device half*>(
        pool + slot_base + ulong(p.k_scale_offset) + head_slot * 2ul);

    const ulong head_id = ulong(p.attn_layer) * ulong(p.num_kv_heads) + ulong(kvh);
    device const uint* head_signs = sign_words + head_id * ulong(p.head_dim / 32u);
    device const float2* head_haar = haar_pairs + head_id * ulong(p.head_dim / 2u);

    if (p.head_dim == 128u) {
        const uint c0 = lane * 4u;
        float4 v = float4(
            hq_mrope_elem(src, c0 + 0u, rot_half, p.rotary_dim, abs_pos, positions, selector, p.rope_theta),
            hq_mrope_elem(src, c0 + 1u, rot_half, p.rotary_dim, abs_pos, positions, selector, p.rope_theta),
            hq_mrope_elem(src, c0 + 2u, rot_half, p.rotary_dim, abs_pos, positions, selector, p.rope_theta),
            hq_mrope_elem(src, c0 + 3u, rot_half, p.rotary_dim, abs_pos, positions, selector, p.rope_theta));
        v = hq_rotate_fwd_128(v, lane, head_signs, head_haar);
        hq_encode_store_k4_128(v, lane, k4_centroids, k4_shortlist, k_dst, k_scale_dst);
    } else {
        const uint c0 = lane * 8u;
        float4 v0 = float4(
            hq_mrope_elem(src, c0 + 0u, rot_half, p.rotary_dim, abs_pos, positions, selector, p.rope_theta),
            hq_mrope_elem(src, c0 + 1u, rot_half, p.rotary_dim, abs_pos, positions, selector, p.rope_theta),
            hq_mrope_elem(src, c0 + 2u, rot_half, p.rotary_dim, abs_pos, positions, selector, p.rope_theta),
            hq_mrope_elem(src, c0 + 3u, rot_half, p.rotary_dim, abs_pos, positions, selector, p.rope_theta));
        float4 v1 = float4(
            hq_mrope_elem(src, c0 + 4u, rot_half, p.rotary_dim, abs_pos, positions, selector, p.rope_theta),
            hq_mrope_elem(src, c0 + 5u, rot_half, p.rotary_dim, abs_pos, positions, selector, p.rope_theta),
            hq_mrope_elem(src, c0 + 6u, rot_half, p.rotary_dim, abs_pos, positions, selector, p.rope_theta),
            hq_mrope_elem(src, c0 + 7u, rot_half, p.rotary_dim, abs_pos, positions, selector, p.rope_theta));
        hq_rotate_fwd_256(v0, v1, lane, head_signs, head_haar);
        hq_encode_store_k4_256(v0, v1, lane, k4_centroids, k4_shortlist, k_dst, k_scale_dst);
    }
}

kernel void rope_k_paged_tree_hqk4v3(
    device const float* k [[buffer(0)]],
    device uchar* pool [[buffer(1)]],
    device const uint* page_table [[buffer(2)]],
    constant half2* k4_centroids [[buffer(3)]],
    device const uchar4* k4_shortlist [[buffer(4)]],
    device const uint* sign_words [[buffer(5)]],
    device const float2* haar_pairs [[buffer(6)]],
    constant HqWriteKTreePagedParams& pt [[buffer(7)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const HqWriteKPagedParams p = pt.base;
    const uint t = group.x;
    const uint kvh = group.y;
    if (p.tokens > HQ_TREE_MAX_WIDTH || t >= p.tokens || kvh >= p.num_kv_heads) {
        return;
    }
    device const float* src = k
        + ulong(t) * ulong(p.k_src_row_stride)
        + ulong(p.k_src_col_offset)
        + ulong(kvh) * ulong(p.head_dim);
    const uint rot_half = p.rotary_dim / 2u;
    const float pos = float(p.rotary_angle + pt.depths[t]);
    const uint abs_pos = p.start_pos + t;
    const uint phys = page_table[abs_pos / p.page_size];
    const uint in_page = abs_pos % p.page_size;
    const ulong slot_base = ulong(phys) * ulong(p.slot_bytes);
    const ulong head_slot = ulong(in_page) * ulong(p.num_kv_heads) + ulong(kvh);
    const ulong k_row_bytes = ulong(p.head_dim / 2u);
    device uchar* k_dst = pool + slot_base + ulong(p.k_data_offset) + head_slot * k_row_bytes;
    device half* k_scale_dst = reinterpret_cast<device half*>(
        pool + slot_base + ulong(p.k_scale_offset) + head_slot * 2ul);

    const ulong head_id = ulong(p.attn_layer) * ulong(p.num_kv_heads) + ulong(kvh);
    device const uint* head_signs = sign_words + head_id * ulong(p.head_dim / 32u);
    device const float2* head_haar = haar_pairs + head_id * ulong(p.head_dim / 2u);

    if (p.head_dim == 128u) {
        const uint c0 = lane * 4u;
        float4 v = float4(
            hq_rope_elem(src, c0 + 0u, rot_half, p.rotary_dim, pos, p.rope_theta),
            hq_rope_elem(src, c0 + 1u, rot_half, p.rotary_dim, pos, p.rope_theta),
            hq_rope_elem(src, c0 + 2u, rot_half, p.rotary_dim, pos, p.rope_theta),
            hq_rope_elem(src, c0 + 3u, rot_half, p.rotary_dim, pos, p.rope_theta));
        v = hq_rotate_fwd_128(v, lane, head_signs, head_haar);
        hq_encode_store_k4_128(v, lane, k4_centroids, k4_shortlist, k_dst, k_scale_dst);
    } else {
        const uint c0 = lane * 8u;
        float4 v0 = float4(
            hq_rope_elem(src, c0 + 0u, rot_half, p.rotary_dim, pos, p.rope_theta),
            hq_rope_elem(src, c0 + 1u, rot_half, p.rotary_dim, pos, p.rope_theta),
            hq_rope_elem(src, c0 + 2u, rot_half, p.rotary_dim, pos, p.rope_theta),
            hq_rope_elem(src, c0 + 3u, rot_half, p.rotary_dim, pos, p.rope_theta));
        float4 v1 = float4(
            hq_rope_elem(src, c0 + 4u, rot_half, p.rotary_dim, pos, p.rope_theta),
            hq_rope_elem(src, c0 + 5u, rot_half, p.rotary_dim, pos, p.rope_theta),
            hq_rope_elem(src, c0 + 6u, rot_half, p.rotary_dim, pos, p.rope_theta),
            hq_rope_elem(src, c0 + 7u, rot_half, p.rotary_dim, pos, p.rope_theta));
        hq_rotate_fwd_256(v0, v1, lane, head_signs, head_haar);
        hq_encode_store_k4_256(v0, v1, lane, k4_centroids, k4_shortlist, k_dst, k_scale_dst);
    }
}

// ---------------------------------------------------------------------------
// Fused Paged Value Writers: Rotate + V3 Split-Plane 4+2 Encode
// ---------------------------------------------------------------------------

kernel void cache_write_v_paged_hqk4v3(
    device const float* v [[buffer(0)]],
    device uchar* pool [[buffer(1)]],
    device const uint* page_table [[buffer(2)]],
    constant half2* v3_centroids [[buffer(3)]],
    device const uchar4* v3_shortlist [[buffer(4)]],
    device const uint* sign_words [[buffer(5)]],
    device const float2* haar_pairs [[buffer(6)]],
    constant HqWriteVPagedParams& p [[buffer(7)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint t = group.x;
    const uint kvh = group.y;
    if (t >= p.tokens || kvh >= p.num_kv_heads) {
        return;
    }
    device const float* src = v
        + ulong(t) * ulong(p.v_src_row_stride)
        + ulong(p.v_src_col_offset)
        + ulong(kvh) * ulong(p.head_dim);
    const uint abs_pos = p.start_pos + t;
    const uint phys = page_table[abs_pos / p.page_size];
    const uint in_page = abs_pos % p.page_size;
    const ulong slot_base = ulong(phys) * ulong(p.slot_bytes);
    const ulong head_slot = ulong(in_page) * ulong(p.num_kv_heads) + ulong(kvh);
    const ulong v_row_bytes = ulong((p.head_dim / 32u) * 12u);
    device uchar* v_dst = pool + slot_base + ulong(p.v_data_offset) + head_slot * v_row_bytes;
    device half* v_scale_dst = reinterpret_cast<device half*>(
        pool + slot_base + ulong(p.v_scale_offset) + head_slot * 2ul);

    const ulong head_id = ulong(p.attn_layer) * ulong(p.num_kv_heads) + ulong(kvh);
    device const uint* head_signs = sign_words + head_id * ulong(p.head_dim / 32u);
    device const float2* head_haar = haar_pairs + head_id * ulong(p.head_dim / 2u);

    if (p.head_dim == 128u) {
        float4 val = reinterpret_cast<device const float4*>(src)[lane];
        val = hq_rotate_fwd_128(val, lane, head_signs, head_haar);
        hq_encode_store_v3_128(val, lane, v3_centroids, v3_shortlist, v_dst, v_scale_dst);
    } else {
        float4 val0 = reinterpret_cast<device const float4*>(src)[lane * 2u + 0u];
        float4 val1 = reinterpret_cast<device const float4*>(src)[lane * 2u + 1u];
        hq_rotate_fwd_256(val0, val1, lane, head_signs, head_haar);
        hq_encode_store_v3_256(val0, val1, lane, v3_centroids, v3_shortlist, v_dst, v_scale_dst);
    }
}

kernel void cache_write_v_paged_strided_hqk4v3(
    device const float* v [[buffer(0)]],
    device uchar* pool [[buffer(1)]],
    device const uint* page_table [[buffer(2)]],
    constant half2* v3_centroids [[buffer(3)]],
    device const uchar4* v3_shortlist [[buffer(4)]],
    device const uint* sign_words [[buffer(5)]],
    device const float2* haar_pairs [[buffer(6)]],
    constant HqWriteVPagedParams& p [[buffer(7)]],
    device const uint* abort_flag [[buffer(8)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    if (*abort_flag != 0u) {
        return;
    }
    const uint t = group.x;
    const uint kvh = group.y;
    if (t >= p.tokens || kvh >= p.num_kv_heads) {
        return;
    }
    device const float* src = v
        + ulong(t) * ulong(p.v_src_row_stride)
        + ulong(p.v_src_col_offset)
        + ulong(kvh) * ulong(p.head_dim);
    const uint abs_pos = p.start_pos + t;
    const uint phys = page_table[abs_pos / p.page_size];
    const uint in_page = abs_pos % p.page_size;
    const ulong slot_base = ulong(phys) * ulong(p.slot_bytes);
    const ulong head_slot = ulong(in_page) * ulong(p.num_kv_heads) + ulong(kvh);
    const ulong v_row_bytes = ulong((p.head_dim / 32u) * 12u);
    device uchar* v_dst = pool + slot_base + ulong(p.v_data_offset) + head_slot * v_row_bytes;
    device half* v_scale_dst = reinterpret_cast<device half*>(
        pool + slot_base + ulong(p.v_scale_offset) + head_slot * 2ul);

    const ulong head_id = ulong(p.attn_layer) * ulong(p.num_kv_heads) + ulong(kvh);
    device const uint* head_signs = sign_words + head_id * ulong(p.head_dim / 32u);
    device const float2* head_haar = haar_pairs + head_id * ulong(p.head_dim / 2u);

    if (p.head_dim == 128u) {
        float4 val = reinterpret_cast<device const float4*>(src)[lane];
        val = hq_rotate_fwd_128(val, lane, head_signs, head_haar);
        hq_encode_store_v3_128(val, lane, v3_centroids, v3_shortlist, v_dst, v_scale_dst);
    } else {
        float4 val0 = reinterpret_cast<device const float4*>(src)[lane * 2u + 0u];
        float4 val1 = reinterpret_cast<device const float4*>(src)[lane * 2u + 1u];
        hq_rotate_fwd_256(val0, val1, lane, head_signs, head_haar);
        hq_encode_store_v3_256(val0, val1, lane, v3_centroids, v3_shortlist, v_dst, v_scale_dst);
    }
}

// ---------------------------------------------------------------------------
// Accepted Tree KV Compaction for `HqK4V3` Pages
// ---------------------------------------------------------------------------

kernel void kv_compact_tree_paged_hqk4v3(
    device uchar* pool [[buffer(0)]],
    device const uint* page_table [[buffer(1)]],
    constant HqCompactTreePagedParams& p [[buffer(2)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint kvh = group.x;
    const uint attn_layer = group.y;
    if (kvh >= p.num_kv_heads
        || attn_layer >= p.num_layers
        || p.accepted_count <= 1u
        || p.accepted_count > HQ_TREE_MAX_WIDTH) {
        return;
    }

    const ulong layer_off = ulong(attn_layer) * ulong(p.layer_stride);
    const ulong k_off = ulong(p.k_data_offset0) + layer_off;
    const ulong ks_off = ulong(p.k_scale_offset0) + layer_off;
    const ulong v_off = ulong(p.v_data_offset0) + layer_off;
    const ulong vs_off = ulong(p.v_scale_offset0) + layer_off;
    const ulong k_row_bytes = ulong(p.head_dim / 2u);
    const ulong v_row_bytes = ulong((p.head_dim / 32u) * 12u);

    for (uint i = 1u; i < p.accepted_count; ++i) {
        const uint src_row = p.accepted_rows[i];
        if (src_row <= i) {
            continue;
        }
        const uint src_pos = p.base_pos + src_row;
        const uint dst_pos = p.base_pos + i;
        const uint src_phys = page_table[src_pos / p.page_size];
        const uint src_in = src_pos % p.page_size;
        const uint dst_phys = page_table[dst_pos / p.page_size];
        const uint dst_in = dst_pos % p.page_size;

        const ulong src_slot = ulong(src_phys) * ulong(p.slot_bytes);
        const ulong dst_slot = ulong(dst_phys) * ulong(p.slot_bytes);
        const ulong src_h = ulong(src_in) * ulong(p.num_kv_heads) + ulong(kvh);
        const ulong dst_h = ulong(dst_in) * ulong(p.num_kv_heads) + ulong(kvh);

        device const uchar* k_src = pool + src_slot + k_off + src_h * k_row_bytes;
        device uchar* k_dst = pool + dst_slot + k_off + dst_h * k_row_bytes;
        for (uint b = lane; b < uint(k_row_bytes); b += HQ_LANES) {
            k_dst[b] = k_src[b];
        }

        device const uchar* v_src = pool + src_slot + v_off + src_h * v_row_bytes;
        device uchar* v_dst = pool + dst_slot + v_off + dst_h * v_row_bytes;
        for (uint b = lane; b < uint(v_row_bytes); b += HQ_LANES) {
            v_dst[b] = v_src[b];
        }

        if (lane == 0u) {
            *reinterpret_cast<device half*>(pool + dst_slot + ks_off + dst_h * 2ul) =
                *reinterpret_cast<device const half*>(pool + src_slot + ks_off + src_h * 2ul);
            *reinterpret_cast<device half*>(pool + dst_slot + vs_off + dst_h * 2ul) =
                *reinterpret_cast<device const half*>(pool + src_slot + vs_off + src_h * 2ul);
        }
    }
}

// ---------------------------------------------------------------------------
// Universal Metal 3.1 Dense Paged `HqK4V3` Attention (Causal, Split, Tree)
// ---------------------------------------------------------------------------

kernel void attention_paged_hqk4v3(
    device const float* q [[buffer(0)]],
    device const uchar* pool [[buffer(1)]],
    device const uint* page_table [[buffer(2)]],
    constant half2* k4_centroids [[buffer(3)]],
    constant half2* v3_centroids [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant HqAttnPagedParams& p [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint t = group.x;
    const uint h = group.y;
    if (t >= p.tokens || h >= p.num_q_heads) {
        return;
    }
    const uint repeat = p.num_q_heads / p.num_kv_heads;
    const uint kvh = h / repeat;
    const uint visible = p.offset + t + 1u;
    const ulong k_row_bytes = ulong(p.head_dim / 2u);
    const ulong v_row_bytes = ulong((p.head_dim / 32u) * 12u);
    const ulong k_stride = ulong(p.num_kv_heads) * k_row_bytes;
    const ulong v_stride = ulong(p.num_kv_heads) * v_row_bytes;
    const ulong k_head_off = ulong(kvh) * k_row_bytes;
    const ulong v_head_off = ulong(kvh) * v_row_bytes;

    device const float* qrow = q + ulong(t * p.num_q_heads + h) * ulong(p.head_dim);
    device float* orow = out + ulong(t * p.num_q_heads + h) * ulong(p.head_dim);
    const uint total_pages = (visible + p.page_size - 1u) / p.page_size;

    if (p.head_dim == 256u) {
        const float4 q0 = reinterpret_cast<device const float4*>(qrow)[lane * 2u + 0u];
        const float4 q1 = reinterpret_cast<device const float4*>(qrow)[lane * 2u + 1u];
        float4 acc0 = float4(0.0f);
        float4 acc1 = float4(0.0f);
        float running = -INFINITY;
        float denominator = 0.0f;

        for (uint page_idx = 0u; page_idx < total_pages; ++page_idx) {
            const uint page_base = page_idx * p.page_size;
            const uint page_end = min(p.page_size, visible - page_base);
            const ulong slot_base = ulong(page_table[page_idx]) * ulong(p.slot_bytes);
            device const uchar* kb = pool + slot_base + ulong(p.k_data_offset) + k_head_off;
            device const uchar* vb = pool + slot_base + ulong(p.v_data_offset) + v_head_off;
            device const half* ks_ptr = reinterpret_cast<device const half*>(pool + slot_base + ulong(p.k_scale_offset));
            device const half* vs_ptr = reinterpret_cast<device const half*>(pool + slot_base + ulong(p.v_scale_offset));

            uint in_page = 0u;
            for (; in_page + 4u <= page_end; in_page += 4u) {
                const float ks0 = float(ks_ptr[(in_page + 0u) * p.num_kv_heads + kvh]);
                const float ks1 = float(ks_ptr[(in_page + 1u) * p.num_kv_heads + kvh]);
                const float ks2 = float(ks_ptr[(in_page + 2u) * p.num_kv_heads + kvh]);
                const float ks3 = float(ks_ptr[(in_page + 3u) * p.num_kv_heads + kvh]);

                float4 k0_0, k0_1, k1_0, k1_1, k2_0, k2_1, k3_0, k3_1;
                hq_load_k4_256(kb,                  ks0, lane, k4_centroids, k0_0, k0_1);
                hq_load_k4_256(kb + k_stride,       ks1, lane, k4_centroids, k1_0, k1_1);
                hq_load_k4_256(kb + 2ul * k_stride, ks2, lane, k4_centroids, k2_0, k2_1);
                hq_load_k4_256(kb + 3ul * k_stride, ks3, lane, k4_centroids, k3_0, k3_1);

                const float4 p0 = fma(q0, k0_0, q1 * k0_1);
                const float4 p1 = fma(q0, k1_0, q1 * k1_1);
                const float4 p2 = fma(q0, k2_0, q1 * k2_1);
                const float4 p3 = fma(q0, k3_0, q1 * k3_1);
                float4 dots = float4(
                    (p0.x + p0.y) + (p0.z + p0.w),
                    (p1.x + p1.y) + (p1.z + p1.w),
                    (p2.x + p2.y) + (p2.z + p2.w),
                    (p3.x + p3.y) + (p3.z + p3.w));
                dots += simd_shuffle_xor(dots, ushort(1));
                dots += simd_shuffle_xor(dots, ushort(2));
                dots += simd_shuffle_xor(dots, ushort(4));
                dots += simd_shuffle_xor(dots, ushort(8));
                dots += simd_shuffle_xor(dots, ushort(16));
                dots *= p.scale;

                const float vs0 = float(vs_ptr[(in_page + 0u) * p.num_kv_heads + kvh]);
                const float vs1 = float(vs_ptr[(in_page + 1u) * p.num_kv_heads + kvh]);
                const float vs2 = float(vs_ptr[(in_page + 2u) * p.num_kv_heads + kvh]);
                const float vs3 = float(vs_ptr[(in_page + 3u) * p.num_kv_heads + kvh]);

                float4 v0_0, v0_1, v1_0, v1_1, v2_0, v2_1, v3_0, v3_1;
                hq_load_v3_256(vb,                  vs0, lane, v3_centroids, v0_0, v0_1);
                hq_load_v3_256(vb + v_stride,       vs1, lane, v3_centroids, v1_0, v1_1);
                hq_load_v3_256(vb + 2ul * v_stride, vs2, lane, v3_centroids, v2_0, v2_1);
                hq_load_v3_256(vb + 3ul * v_stride, vs3, lane, v3_centroids, v3_0, v3_1);

                const float bmax = max(max(dots.x, dots.y), max(dots.z, dots.w));
                const float mn = max(running, bmax);
                const float factor = (running == -INFINITY) ? 0.0f : exp(running - mn);
                const float4 w = exp(dots - float4(mn));
                running = mn;
                denominator = fma(denominator, factor, (w.x + w.y) + (w.z + w.w));
                acc0 *= factor;
                acc1 *= factor;
                acc0 = fma(float4(w.x), v0_0, acc0);
                acc1 = fma(float4(w.x), v0_1, acc1);
                acc0 = fma(float4(w.y), v1_0, acc0);
                acc1 = fma(float4(w.y), v1_1, acc1);
                acc0 = fma(float4(w.z), v2_0, acc0);
                acc1 = fma(float4(w.z), v2_1, acc1);
                acc0 = fma(float4(w.w), v3_0, acc0);
                acc1 = fma(float4(w.w), v3_1, acc1);

                kb += 4ul * k_stride;
                vb += 4ul * v_stride;
            }

            for (; in_page < page_end; ++in_page) {
                const float ks = float(ks_ptr[in_page * p.num_kv_heads + kvh]);
                const float vs = float(vs_ptr[in_page * p.num_kv_heads + kvh]);
                float4 k0, k1, v0, v1;
                hq_load_k4_256(kb, ks, lane, k4_centroids, k0, k1);
                hq_load_v3_256(vb, vs, lane, v3_centroids, v0, v1);

                const float4 pr = fma(q0, k0, q1 * k1);
                const float score = simd_sum((pr.x + pr.y) + (pr.z + pr.w)) * p.scale;
                float weight;
                if (score > running) {
                    const float factor = (running == -INFINITY) ? 0.0f : exp(running - score);
                    running = score;
                    denominator = fma(denominator, factor, 1.0f);
                    acc0 *= factor;
                    acc1 *= factor;
                    weight = 1.0f;
                } else {
                    weight = exp(score - running);
                    denominator += weight;
                }
                acc0 = fma(float4(weight), v0, acc0);
                acc1 = fma(float4(weight), v1, acc1);
                kb += k_stride;
                vb += v_stride;
            }
        }

        const float inv_denom = (denominator > 0.0f) ? (1.0f / denominator) : 0.0f;
        reinterpret_cast<device float4*>(orow)[lane * 2u + 0u] = acc0 * inv_denom;
        reinterpret_cast<device float4*>(orow)[lane * 2u + 1u] = acc1 * inv_denom;
    } else {
        const float4 q0 = reinterpret_cast<device const float4*>(qrow)[lane];
        float4 acc0 = float4(0.0f);
        float running = -INFINITY;
        float denominator = 0.0f;

        for (uint page_idx = 0u; page_idx < total_pages; ++page_idx) {
            const uint page_base = page_idx * p.page_size;
            const uint page_end = min(p.page_size, visible - page_base);
            const ulong slot_base = ulong(page_table[page_idx]) * ulong(p.slot_bytes);
            device const uchar* kb = pool + slot_base + ulong(p.k_data_offset) + k_head_off;
            device const uchar* vb = pool + slot_base + ulong(p.v_data_offset) + v_head_off;
            device const half* ks_ptr = reinterpret_cast<device const half*>(pool + slot_base + ulong(p.k_scale_offset));
            device const half* vs_ptr = reinterpret_cast<device const half*>(pool + slot_base + ulong(p.v_scale_offset));

            uint in_page = 0u;
            for (; in_page + 4u <= page_end; in_page += 4u) {
                const float ks0 = float(ks_ptr[(in_page + 0u) * p.num_kv_heads + kvh]);
                const float ks1 = float(ks_ptr[(in_page + 1u) * p.num_kv_heads + kvh]);
                const float ks2 = float(ks_ptr[(in_page + 2u) * p.num_kv_heads + kvh]);
                const float ks3 = float(ks_ptr[(in_page + 3u) * p.num_kv_heads + kvh]);

                const float4 k0 = hq_load_k4_128(kb,                  ks0, lane, k4_centroids);
                const float4 k1 = hq_load_k4_128(kb + k_stride,       ks1, lane, k4_centroids);
                const float4 k2 = hq_load_k4_128(kb + 2ul * k_stride, ks2, lane, k4_centroids);
                const float4 k3 = hq_load_k4_128(kb + 3ul * k_stride, ks3, lane, k4_centroids);

                float4 dots = float4(dot(q0, k0), dot(q0, k1), dot(q0, k2), dot(q0, k3));
                dots += simd_shuffle_xor(dots, ushort(1));
                dots += simd_shuffle_xor(dots, ushort(2));
                dots += simd_shuffle_xor(dots, ushort(4));
                dots += simd_shuffle_xor(dots, ushort(8));
                dots += simd_shuffle_xor(dots, ushort(16));
                dots *= p.scale;

                const float vs0 = float(vs_ptr[(in_page + 0u) * p.num_kv_heads + kvh]);
                const float vs1 = float(vs_ptr[(in_page + 1u) * p.num_kv_heads + kvh]);
                const float vs2 = float(vs_ptr[(in_page + 2u) * p.num_kv_heads + kvh]);
                const float vs3 = float(vs_ptr[(in_page + 3u) * p.num_kv_heads + kvh]);

                const float4 v0 = hq_load_v3_128(vb,                  vs0, lane, v3_centroids);
                const float4 v1 = hq_load_v3_128(vb + v_stride,       vs1, lane, v3_centroids);
                const float4 v2 = hq_load_v3_128(vb + 2ul * v_stride, vs2, lane, v3_centroids);
                const float4 v3 = hq_load_v3_128(vb + 3ul * v_stride, vs3, lane, v3_centroids);

                const float bmax = max(max(dots.x, dots.y), max(dots.z, dots.w));
                const float mn = max(running, bmax);
                const float factor = (running == -INFINITY) ? 0.0f : exp(running - mn);
                const float4 w = exp(dots - float4(mn));
                running = mn;
                denominator = fma(denominator, factor, (w.x + w.y) + (w.z + w.w));
                acc0 *= factor;
                acc0 = fma(float4(w.x), v0, acc0);
                acc0 = fma(float4(w.y), v1, acc0);
                acc0 = fma(float4(w.z), v2, acc0);
                acc0 = fma(float4(w.w), v3, acc0);

                kb += 4ul * k_stride;
                vb += 4ul * v_stride;
            }

            for (; in_page < page_end; ++in_page) {
                const float ks = float(ks_ptr[in_page * p.num_kv_heads + kvh]);
                const float vs = float(vs_ptr[in_page * p.num_kv_heads + kvh]);
                const float4 k0 = hq_load_k4_128(kb, ks, lane, k4_centroids);
                const float4 v0 = hq_load_v3_128(vb, vs, lane, v3_centroids);

                const float score = simd_sum(dot(q0, k0)) * p.scale;
                float weight;
                if (score > running) {
                    const float factor = (running == -INFINITY) ? 0.0f : exp(running - score);
                    running = score;
                    denominator = fma(denominator, factor, 1.0f);
                    acc0 *= factor;
                    weight = 1.0f;
                } else {
                    weight = exp(score - running);
                    denominator += weight;
                }
                acc0 = fma(float4(weight), v0, acc0);
                kb += k_stride;
                vb += v_stride;
            }
        }

        const float inv_denom = (denominator > 0.0f) ? (1.0f / denominator) : 0.0f;
        reinterpret_cast<device float4*>(orow)[lane] = acc0 * inv_denom;
    }
}

kernel void attention_split_online_paged_hqk4v3(
    device const float* q [[buffer(0)]],
    device const uchar* pool [[buffer(1)]],
    device const uint* page_table [[buffer(2)]],
    constant half2* k4_centroids [[buffer(3)]],
    constant half2* v3_centroids [[buffer(4)]],
    device float* partial [[buffer(5)]],
    device float* meta [[buffer(6)]],
    constant HqAttnPagedParams& p [[buffer(7)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint split = group.x;
    const uint index = group.y;
    if (split >= p.splits || index >= p.tokens * p.num_q_heads) {
        return;
    }

    const uint t = index / p.num_q_heads;
    const uint h = index % p.num_q_heads;
    const uint repeat = p.num_q_heads / p.num_kv_heads;
    const uint kvh = h / repeat;

    const uint visible = p.offset + t + 1u;
    const uint start = split * p.chunk;
    const uint end = min(visible, start + p.chunk);
    device float* acc = partial + ulong(index * p.splits + split) * ulong(p.head_dim);

    if (start >= end) {
        if (p.head_dim == 256u) {
            reinterpret_cast<device float4*>(acc)[lane * 2u + 0u] = float4(0.0f);
            reinterpret_cast<device float4*>(acc)[lane * 2u + 1u] = float4(0.0f);
        } else {
            reinterpret_cast<device float4*>(acc)[lane] = float4(0.0f);
        }
        if (lane == 0u) {
            device float* slot = meta + ulong(index * p.splits + split) * 2ul;
            slot[0] = -INFINITY;
            slot[1] = 0.0f;
        }
        return;
    }

    const ulong k_row_bytes = ulong(p.head_dim / 2u);
    const ulong v_row_bytes = ulong((p.head_dim / 32u) * 12u);
    const ulong k_stride = ulong(p.num_kv_heads) * k_row_bytes;
    const ulong v_stride = ulong(p.num_kv_heads) * v_row_bytes;
    const ulong k_head_off = ulong(kvh) * k_row_bytes;
    const ulong v_head_off = ulong(kvh) * v_row_bytes;
    device const float* qrow = q + ulong(t * p.num_q_heads + h) * ulong(p.head_dim);

    uint page_idx = start / p.page_size;
    uint in_page = start % p.page_size;
    ulong slot_base = ulong(page_table[page_idx]) * ulong(p.slot_bytes);

    if (p.head_dim == 256u) {
        const float4 q0 = reinterpret_cast<device const float4*>(qrow)[lane * 2u + 0u];
        const float4 q1 = reinterpret_cast<device const float4*>(qrow)[lane * 2u + 1u];
        float4 acc0 = float4(0.0f);
        float4 acc1 = float4(0.0f);
        float running = -INFINITY;
        float denominator = 0.0f;

        uint j = start;
        while (j < end) {
            device const uchar* kb = pool + slot_base + ulong(p.k_data_offset) + ulong(in_page) * k_stride + k_head_off;
            device const uchar* vb = pool + slot_base + ulong(p.v_data_offset) + ulong(in_page) * v_stride + v_head_off;
            device const half* ks_ptr = reinterpret_cast<device const half*>(pool + slot_base + ulong(p.k_scale_offset));
            device const half* vs_ptr = reinterpret_cast<device const half*>(pool + slot_base + ulong(p.v_scale_offset));

            if (j + 4u <= end && in_page + 4u <= p.page_size) {
                const float ks0 = float(ks_ptr[(in_page + 0u) * p.num_kv_heads + kvh]);
                const float ks1 = float(ks_ptr[(in_page + 1u) * p.num_kv_heads + kvh]);
                const float ks2 = float(ks_ptr[(in_page + 2u) * p.num_kv_heads + kvh]);
                const float ks3 = float(ks_ptr[(in_page + 3u) * p.num_kv_heads + kvh]);

                float4 k0_0, k0_1, k1_0, k1_1, k2_0, k2_1, k3_0, k3_1;
                hq_load_k4_256(kb,                  ks0, lane, k4_centroids, k0_0, k0_1);
                hq_load_k4_256(kb + k_stride,       ks1, lane, k4_centroids, k1_0, k1_1);
                hq_load_k4_256(kb + 2ul * k_stride, ks2, lane, k4_centroids, k2_0, k2_1);
                hq_load_k4_256(kb + 3ul * k_stride, ks3, lane, k4_centroids, k3_0, k3_1);

                const float4 p0 = fma(q0, k0_0, q1 * k0_1);
                const float4 p1 = fma(q0, k1_0, q1 * k1_1);
                const float4 p2 = fma(q0, k2_0, q1 * k2_1);
                const float4 p3 = fma(q0, k3_0, q1 * k3_1);
                float4 dots = float4(
                    (p0.x + p0.y) + (p0.z + p0.w),
                    (p1.x + p1.y) + (p1.z + p1.w),
                    (p2.x + p2.y) + (p2.z + p2.w),
                    (p3.x + p3.y) + (p3.z + p3.w));
                dots += simd_shuffle_xor(dots, ushort(1));
                dots += simd_shuffle_xor(dots, ushort(2));
                dots += simd_shuffle_xor(dots, ushort(4));
                dots += simd_shuffle_xor(dots, ushort(8));
                dots += simd_shuffle_xor(dots, ushort(16));
                dots *= p.scale;

                const float vs0 = float(vs_ptr[(in_page + 0u) * p.num_kv_heads + kvh]);
                const float vs1 = float(vs_ptr[(in_page + 1u) * p.num_kv_heads + kvh]);
                const float vs2 = float(vs_ptr[(in_page + 2u) * p.num_kv_heads + kvh]);
                const float vs3 = float(vs_ptr[(in_page + 3u) * p.num_kv_heads + kvh]);

                float4 v0_0, v0_1, v1_0, v1_1, v2_0, v2_1, v3_0, v3_1;
                hq_load_v3_256(vb,                  vs0, lane, v3_centroids, v0_0, v0_1);
                hq_load_v3_256(vb + v_stride,       vs1, lane, v3_centroids, v1_0, v1_1);
                hq_load_v3_256(vb + 2ul * v_stride, vs2, lane, v3_centroids, v2_0, v2_1);
                hq_load_v3_256(vb + 3ul * v_stride, vs3, lane, v3_centroids, v3_0, v3_1);

                const float bmax = max(max(dots.x, dots.y), max(dots.z, dots.w));
                const float mn = max(running, bmax);
                const float factor = (running == -INFINITY) ? 0.0f : exp(running - mn);
                const float4 w = exp(dots - float4(mn));
                running = mn;
                denominator = fma(denominator, factor, (w.x + w.y) + (w.z + w.w));
                acc0 *= factor;
                acc1 *= factor;
                acc0 = fma(float4(w.x), v0_0, acc0);
                acc1 = fma(float4(w.x), v0_1, acc1);
                acc0 = fma(float4(w.y), v1_0, acc0);
                acc1 = fma(float4(w.y), v1_1, acc1);
                acc0 = fma(float4(w.z), v2_0, acc0);
                acc1 = fma(float4(w.z), v2_1, acc1);
                acc0 = fma(float4(w.w), v3_0, acc0);
                acc1 = fma(float4(w.w), v3_1, acc1);

                j += 4u;
                in_page += 4u;
            } else {
                const float ks = float(ks_ptr[in_page * p.num_kv_heads + kvh]);
                const float vs = float(vs_ptr[in_page * p.num_kv_heads + kvh]);
                float4 k0, k1, v0, v1;
                hq_load_k4_256(kb, ks, lane, k4_centroids, k0, k1);
                hq_load_v3_256(vb, vs, lane, v3_centroids, v0, v1);

                const float4 pr = fma(q0, k0, q1 * k1);
                const float score = simd_sum((pr.x + pr.y) + (pr.z + pr.w)) * p.scale;
                float weight;
                if (score > running) {
                    const float factor = (running == -INFINITY) ? 0.0f : exp(running - score);
                    running = score;
                    denominator = fma(denominator, factor, 1.0f);
                    acc0 *= factor;
                    acc1 *= factor;
                    weight = 1.0f;
                } else {
                    weight = exp(score - running);
                    denominator += weight;
                }
                acc0 = fma(float4(weight), v0, acc0);
                acc1 = fma(float4(weight), v1, acc1);

                ++j;
                ++in_page;
            }
            if (j < end && in_page == p.page_size) {
                in_page = 0u;
                ++page_idx;
                slot_base = ulong(page_table[page_idx]) * ulong(p.slot_bytes);
            }
        }

        reinterpret_cast<device float4*>(acc)[lane * 2u + 0u] = acc0;
        reinterpret_cast<device float4*>(acc)[lane * 2u + 1u] = acc1;
        if (lane == 0u) {
            device float* slot = meta + ulong(index * p.splits + split) * 2ul;
            slot[0] = running;
            slot[1] = denominator;
        }
    } else {
        const float4 q0 = reinterpret_cast<device const float4*>(qrow)[lane];
        float4 acc0 = float4(0.0f);
        float running = -INFINITY;
        float denominator = 0.0f;

        uint j = start;
        while (j < end) {
            device const uchar* kb = pool + slot_base + ulong(p.k_data_offset) + ulong(in_page) * k_stride + k_head_off;
            device const uchar* vb = pool + slot_base + ulong(p.v_data_offset) + ulong(in_page) * v_stride + v_head_off;
            device const half* ks_ptr = reinterpret_cast<device const half*>(pool + slot_base + ulong(p.k_scale_offset));
            device const half* vs_ptr = reinterpret_cast<device const half*>(pool + slot_base + ulong(p.v_scale_offset));

            if (j + 4u <= end && in_page + 4u <= p.page_size) {
                const float ks0 = float(ks_ptr[(in_page + 0u) * p.num_kv_heads + kvh]);
                const float ks1 = float(ks_ptr[(in_page + 1u) * p.num_kv_heads + kvh]);
                const float ks2 = float(ks_ptr[(in_page + 2u) * p.num_kv_heads + kvh]);
                const float ks3 = float(ks_ptr[(in_page + 3u) * p.num_kv_heads + kvh]);

                const float4 k0 = hq_load_k4_128(kb,                  ks0, lane, k4_centroids);
                const float4 k1 = hq_load_k4_128(kb + k_stride,       ks1, lane, k4_centroids);
                const float4 k2 = hq_load_k4_128(kb + 2ul * k_stride, ks2, lane, k4_centroids);
                const float4 k3 = hq_load_k4_128(kb + 3ul * k_stride, ks3, lane, k4_centroids);

                float4 dots = float4(dot(q0, k0), dot(q0, k1), dot(q0, k2), dot(q0, k3));
                dots += simd_shuffle_xor(dots, ushort(1));
                dots += simd_shuffle_xor(dots, ushort(2));
                dots += simd_shuffle_xor(dots, ushort(4));
                dots += simd_shuffle_xor(dots, ushort(8));
                dots += simd_shuffle_xor(dots, ushort(16));
                dots *= p.scale;

                const float vs0 = float(vs_ptr[(in_page + 0u) * p.num_kv_heads + kvh]);
                const float vs1 = float(vs_ptr[(in_page + 1u) * p.num_kv_heads + kvh]);
                const float vs2 = float(vs_ptr[(in_page + 2u) * p.num_kv_heads + kvh]);
                const float vs3 = float(vs_ptr[(in_page + 3u) * p.num_kv_heads + kvh]);

                const float4 v0 = hq_load_v3_128(vb,                  vs0, lane, v3_centroids);
                const float4 v1 = hq_load_v3_128(vb + v_stride,       vs1, lane, v3_centroids);
                const float4 v2 = hq_load_v3_128(vb + 2ul * v_stride, vs2, lane, v3_centroids);
                const float4 v3 = hq_load_v3_128(vb + 3ul * v_stride, vs3, lane, v3_centroids);

                const float bmax = max(max(dots.x, dots.y), max(dots.z, dots.w));
                const float mn = max(running, bmax);
                const float factor = (running == -INFINITY) ? 0.0f : exp(running - mn);
                const float4 w = exp(dots - float4(mn));
                running = mn;
                denominator = fma(denominator, factor, (w.x + w.y) + (w.z + w.w));
                acc0 *= factor;
                acc0 = fma(float4(w.x), v0, acc0);
                acc0 = fma(float4(w.y), v1, acc0);
                acc0 = fma(float4(w.z), v2, acc0);
                acc0 = fma(float4(w.w), v3, acc0);

                j += 4u;
                in_page += 4u;
            } else {
                const float ks = float(ks_ptr[in_page * p.num_kv_heads + kvh]);
                const float vs = float(vs_ptr[in_page * p.num_kv_heads + kvh]);
                const float4 k0 = hq_load_k4_128(kb, ks, lane, k4_centroids);
                const float4 v0 = hq_load_v3_128(vb, vs, lane, v3_centroids);

                const float score = simd_sum(dot(q0, k0)) * p.scale;
                float weight;
                if (score > running) {
                    const float factor = (running == -INFINITY) ? 0.0f : exp(running - score);
                    running = score;
                    denominator = fma(denominator, factor, 1.0f);
                    acc0 *= factor;
                    weight = 1.0f;
                } else {
                    weight = exp(score - running);
                    denominator += weight;
                }
                acc0 = fma(float4(weight), v0, acc0);

                ++j;
                ++in_page;
            }
            if (j < end && in_page == p.page_size) {
                in_page = 0u;
                ++page_idx;
                slot_base = ulong(page_table[page_idx]) * ulong(p.slot_bytes);
            }
        }

        reinterpret_cast<device float4*>(acc)[lane] = acc0;
        if (lane == 0u) {
            device float* slot = meta + ulong(index * p.splits + split) * 2ul;
            slot[0] = running;
            slot[1] = denominator;
        }
    }
}

kernel void attention_paged_tree_hqk4v3(
    device const float* q [[buffer(0)]],
    device const uchar* pool [[buffer(1)]],
    device const uint* page_table [[buffer(2)]],
    constant half2* k4_centroids [[buffer(3)]],
    constant half2* v3_centroids [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant HqAttnTreePagedParams& pt [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const HqAttnPagedParams p = pt.base;
    const uint t = group.x;
    const uint h = group.y;
    if (p.tokens == 0u || p.tokens > HQ_TREE_MAX_WIDTH || t >= p.tokens || h >= p.num_q_heads) {
        return;
    }
    const uint repeat = p.num_q_heads / p.num_kv_heads;
    const uint kvh = h / repeat;
    const uint mask = pt.anc_masks[t];
    const ulong k_row_bytes = ulong(p.head_dim / 2u);
    const ulong v_row_bytes = ulong((p.head_dim / 32u) * 12u);
    const ulong k_stride = ulong(p.num_kv_heads) * k_row_bytes;
    const ulong v_stride = ulong(p.num_kv_heads) * v_row_bytes;
    const ulong k_head_off = ulong(kvh) * k_row_bytes;
    const ulong v_head_off = ulong(kvh) * v_row_bytes;

    device const float* qrow = q + ulong(t * p.num_q_heads + h) * ulong(p.head_dim);
    device float* orow = out + ulong(t * p.num_q_heads + h) * ulong(p.head_dim);

    if (p.head_dim == 256u) {
        const float4 q0 = reinterpret_cast<device const float4*>(qrow)[lane * 2u + 0u];
        const float4 q1 = reinterpret_cast<device const float4*>(qrow)[lane * 2u + 1u];
        float4 acc0 = float4(0.0f);
        float4 acc1 = float4(0.0f);
        float running = -INFINITY;
        float denominator = 0.0f;

        // 1) Committed prefix [0 .. p.offset)
        const uint prefix_pages = (p.offset + p.page_size - 1u) / p.page_size;
        for (uint page_idx = 0u; page_idx < prefix_pages; ++page_idx) {
            const uint page_base = page_idx * p.page_size;
            const uint page_end = min(p.page_size, p.offset - page_base);
            const ulong slot_base = ulong(page_table[page_idx]) * ulong(p.slot_bytes);
            device const uchar* kb = pool + slot_base + ulong(p.k_data_offset) + k_head_off;
            device const uchar* vb = pool + slot_base + ulong(p.v_data_offset) + v_head_off;
            device const half* ks_ptr = reinterpret_cast<device const half*>(pool + slot_base + ulong(p.k_scale_offset));
            device const half* vs_ptr = reinterpret_cast<device const half*>(pool + slot_base + ulong(p.v_scale_offset));

            uint in_page = 0u;
            for (; in_page + 4u <= page_end; in_page += 4u) {
                const float ks0 = float(ks_ptr[(in_page + 0u) * p.num_kv_heads + kvh]);
                const float ks1 = float(ks_ptr[(in_page + 1u) * p.num_kv_heads + kvh]);
                const float ks2 = float(ks_ptr[(in_page + 2u) * p.num_kv_heads + kvh]);
                const float ks3 = float(ks_ptr[(in_page + 3u) * p.num_kv_heads + kvh]);

                float4 k0_0, k0_1, k1_0, k1_1, k2_0, k2_1, k3_0, k3_1;
                hq_load_k4_256(kb,                  ks0, lane, k4_centroids, k0_0, k0_1);
                hq_load_k4_256(kb + k_stride,       ks1, lane, k4_centroids, k1_0, k1_1);
                hq_load_k4_256(kb + 2ul * k_stride, ks2, lane, k4_centroids, k2_0, k2_1);
                hq_load_k4_256(kb + 3ul * k_stride, ks3, lane, k4_centroids, k3_0, k3_1);

                const float4 p0 = fma(q0, k0_0, q1 * k0_1);
                const float4 p1 = fma(q0, k1_0, q1 * k1_1);
                const float4 p2 = fma(q0, k2_0, q1 * k2_1);
                const float4 p3 = fma(q0, k3_0, q1 * k3_1);
                float4 dots = float4(
                    (p0.x + p0.y) + (p0.z + p0.w),
                    (p1.x + p1.y) + (p1.z + p1.w),
                    (p2.x + p2.y) + (p2.z + p2.w),
                    (p3.x + p3.y) + (p3.z + p3.w));
                dots += simd_shuffle_xor(dots, ushort(1));
                dots += simd_shuffle_xor(dots, ushort(2));
                dots += simd_shuffle_xor(dots, ushort(4));
                dots += simd_shuffle_xor(dots, ushort(8));
                dots += simd_shuffle_xor(dots, ushort(16));
                dots *= p.scale;

                const float vs0 = float(vs_ptr[(in_page + 0u) * p.num_kv_heads + kvh]);
                const float vs1 = float(vs_ptr[(in_page + 1u) * p.num_kv_heads + kvh]);
                const float vs2 = float(vs_ptr[(in_page + 2u) * p.num_kv_heads + kvh]);
                const float vs3 = float(vs_ptr[(in_page + 3u) * p.num_kv_heads + kvh]);

                float4 v0_0, v0_1, v1_0, v1_1, v2_0, v2_1, v3_0, v3_1;
                hq_load_v3_256(vb,                  vs0, lane, v3_centroids, v0_0, v0_1);
                hq_load_v3_256(vb + v_stride,       vs1, lane, v3_centroids, v1_0, v1_1);
                hq_load_v3_256(vb + 2ul * v_stride, vs2, lane, v3_centroids, v2_0, v2_1);
                hq_load_v3_256(vb + 3ul * v_stride, vs3, lane, v3_centroids, v3_0, v3_1);

                const float bmax = max(max(dots.x, dots.y), max(dots.z, dots.w));
                const float mn = max(running, bmax);
                const float factor = (running == -INFINITY) ? 0.0f : exp(running - mn);
                const float4 w = exp(dots - float4(mn));
                running = mn;
                denominator = fma(denominator, factor, (w.x + w.y) + (w.z + w.w));
                acc0 *= factor;
                acc1 *= factor;
                acc0 = fma(float4(w.x), v0_0, acc0);
                acc1 = fma(float4(w.x), v0_1, acc1);
                acc0 = fma(float4(w.y), v1_0, acc0);
                acc1 = fma(float4(w.y), v1_1, acc1);
                acc0 = fma(float4(w.z), v2_0, acc0);
                acc1 = fma(float4(w.z), v2_1, acc1);
                acc0 = fma(float4(w.w), v3_0, acc0);
                acc1 = fma(float4(w.w), v3_1, acc1);

                kb += 4ul * k_stride;
                vb += 4ul * v_stride;
            }
            for (; in_page < page_end; ++in_page) {
                const float ks = float(ks_ptr[in_page * p.num_kv_heads + kvh]);
                const float vs = float(vs_ptr[in_page * p.num_kv_heads + kvh]);
                float4 k0, k1, v0, v1;
                hq_load_k4_256(kb, ks, lane, k4_centroids, k0, k1);
                hq_load_v3_256(vb, vs, lane, v3_centroids, v0, v1);

                const float4 pr = fma(q0, k0, q1 * k1);
                const float score = simd_sum((pr.x + pr.y) + (pr.z + pr.w)) * p.scale;
                float weight;
                if (score > running) {
                    const float factor = (running == -INFINITY) ? 0.0f : exp(running - score);
                    running = score;
                    denominator = fma(denominator, factor, 1.0f);
                    acc0 *= factor;
                    acc1 *= factor;
                    weight = 1.0f;
                } else {
                    weight = exp(score - running);
                    denominator += weight;
                }
                acc0 = fma(float4(weight), v0, acc0);
                acc1 = fma(float4(weight), v1, acc1);
                kb += k_stride;
                vb += v_stride;
            }
        }

        // 2) Speculative tree suffix [p.offset .. p.offset + p.tokens), masked by `anc_masks[t]`
        for (uint s = 0u; s < p.tokens; ++s) {
            if (((mask >> s) & 1u) == 0u) {
                continue;
            }
            const uint abs_pos = p.offset + s;
            const uint phys = page_table[abs_pos / p.page_size];
            const uint in_page = abs_pos % p.page_size;
            const ulong slot_base = ulong(phys) * ulong(p.slot_bytes);
            const ulong h_slot = ulong(in_page) * ulong(p.num_kv_heads) + ulong(kvh);
            const float ks = float(*reinterpret_cast<device const half*>(pool + slot_base + ulong(p.k_scale_offset) + h_slot * 2ul));
            const float vs = float(*reinterpret_cast<device const half*>(pool + slot_base + ulong(p.v_scale_offset) + h_slot * 2ul));
            float4 k0, k1, v0, v1;
            hq_load_k4_256(pool + slot_base + ulong(p.k_data_offset) + h_slot * k_row_bytes, ks, lane, k4_centroids, k0, k1);
            hq_load_v3_256(pool + slot_base + ulong(p.v_data_offset) + h_slot * v_row_bytes, vs, lane, v3_centroids, v0, v1);

            const float4 pr = fma(q0, k0, q1 * k1);
            const float score = simd_sum((pr.x + pr.y) + (pr.z + pr.w)) * p.scale;
            float weight;
            if (score > running) {
                const float factor = (running == -INFINITY) ? 0.0f : exp(running - score);
                running = score;
                denominator = fma(denominator, factor, 1.0f);
                acc0 *= factor;
                acc1 *= factor;
                weight = 1.0f;
            } else {
                weight = exp(score - running);
                denominator += weight;
            }
            acc0 = fma(float4(weight), v0, acc0);
            acc1 = fma(float4(weight), v1, acc1);
        }

        const float inv_denom = (denominator > 0.0f) ? (1.0f / denominator) : 0.0f;
        reinterpret_cast<device float4*>(orow)[lane * 2u + 0u] = acc0 * inv_denom;
        reinterpret_cast<device float4*>(orow)[lane * 2u + 1u] = acc1 * inv_denom;
    } else {
        const float4 q0 = reinterpret_cast<device const float4*>(qrow)[lane];
        float4 acc0 = float4(0.0f);
        float running = -INFINITY;
        float denominator = 0.0f;

        const uint prefix_pages = (p.offset + p.page_size - 1u) / p.page_size;
        for (uint page_idx = 0u; page_idx < prefix_pages; ++page_idx) {
            const uint page_base = page_idx * p.page_size;
            const uint page_end = min(p.page_size, p.offset - page_base);
            const ulong slot_base = ulong(page_table[page_idx]) * ulong(p.slot_bytes);
            device const uchar* kb = pool + slot_base + ulong(p.k_data_offset) + k_head_off;
            device const uchar* vb = pool + slot_base + ulong(p.v_data_offset) + v_head_off;
            device const half* ks_ptr = reinterpret_cast<device const half*>(pool + slot_base + ulong(p.k_scale_offset));
            device const half* vs_ptr = reinterpret_cast<device const half*>(pool + slot_base + ulong(p.v_scale_offset));

            uint in_page = 0u;
            for (; in_page + 4u <= page_end; in_page += 4u) {
                const float ks0 = float(ks_ptr[(in_page + 0u) * p.num_kv_heads + kvh]);
                const float ks1 = float(ks_ptr[(in_page + 1u) * p.num_kv_heads + kvh]);
                const float ks2 = float(ks_ptr[(in_page + 2u) * p.num_kv_heads + kvh]);
                const float ks3 = float(ks_ptr[(in_page + 3u) * p.num_kv_heads + kvh]);

                const float4 k0 = hq_load_k4_128(kb,                  ks0, lane, k4_centroids);
                const float4 k1 = hq_load_k4_128(kb + k_stride,       ks1, lane, k4_centroids);
                const float4 k2 = hq_load_k4_128(kb + 2ul * k_stride, ks2, lane, k4_centroids);
                const float4 k3 = hq_load_k4_128(kb + 3ul * k_stride, ks3, lane, k4_centroids);

                float4 dots = float4(dot(q0, k0), dot(q0, k1), dot(q0, k2), dot(q0, k3));
                dots += simd_shuffle_xor(dots, ushort(1));
                dots += simd_shuffle_xor(dots, ushort(2));
                dots += simd_shuffle_xor(dots, ushort(4));
                dots += simd_shuffle_xor(dots, ushort(8));
                dots += simd_shuffle_xor(dots, ushort(16));
                dots *= p.scale;

                const float vs0 = float(vs_ptr[(in_page + 0u) * p.num_kv_heads + kvh]);
                const float vs1 = float(vs_ptr[(in_page + 1u) * p.num_kv_heads + kvh]);
                const float vs2 = float(vs_ptr[(in_page + 2u) * p.num_kv_heads + kvh]);
                const float vs3 = float(vs_ptr[(in_page + 3u) * p.num_kv_heads + kvh]);

                const float4 v0 = hq_load_v3_128(vb,                  vs0, lane, v3_centroids);
                const float4 v1 = hq_load_v3_128(vb + v_stride,       vs1, lane, v3_centroids);
                const float4 v2 = hq_load_v3_128(vb + 2ul * v_stride, vs2, lane, v3_centroids);
                const float4 v3 = hq_load_v3_128(vb + 3ul * v_stride, vs3, lane, v3_centroids);

                const float bmax = max(max(dots.x, dots.y), max(dots.z, dots.w));
                const float mn = max(running, bmax);
                const float factor = (running == -INFINITY) ? 0.0f : exp(running - mn);
                const float4 w = exp(dots - float4(mn));
                running = mn;
                denominator = fma(denominator, factor, (w.x + w.y) + (w.z + w.w));
                acc0 *= factor;
                acc0 = fma(float4(w.x), v0, acc0);
                acc0 = fma(float4(w.y), v1, acc0);
                acc0 = fma(float4(w.z), v2, acc0);
                acc0 = fma(float4(w.w), v3, acc0);

                kb += 4ul * k_stride;
                vb += 4ul * v_stride;
            }
            for (; in_page < page_end; ++in_page) {
                const float ks = float(ks_ptr[in_page * p.num_kv_heads + kvh]);
                const float vs = float(vs_ptr[in_page * p.num_kv_heads + kvh]);
                const float4 k0 = hq_load_k4_128(kb, ks, lane, k4_centroids);
                const float4 v0 = hq_load_v3_128(vb, vs, lane, v3_centroids);

                const float score = simd_sum(dot(q0, k0)) * p.scale;
                float weight;
                if (score > running) {
                    const float factor = (running == -INFINITY) ? 0.0f : exp(running - score);
                    running = score;
                    denominator = fma(denominator, factor, 1.0f);
                    acc0 *= factor;
                    weight = 1.0f;
                } else {
                    weight = exp(score - running);
                    denominator += weight;
                }
                acc0 = fma(float4(weight), v0, acc0);
                kb += k_stride;
                vb += v_stride;
            }
        }

        for (uint s = 0u; s < p.tokens; ++s) {
            if (((mask >> s) & 1u) == 0u) {
                continue;
            }
            const uint abs_pos = p.offset + s;
            const uint phys = page_table[abs_pos / p.page_size];
            const uint in_page = abs_pos % p.page_size;
            const ulong slot_base = ulong(phys) * ulong(p.slot_bytes);
            const ulong h_slot = ulong(in_page) * ulong(p.num_kv_heads) + ulong(kvh);
            const float ks = float(*reinterpret_cast<device const half*>(pool + slot_base + ulong(p.k_scale_offset) + h_slot * 2ul));
            const float vs = float(*reinterpret_cast<device const half*>(pool + slot_base + ulong(p.v_scale_offset) + h_slot * 2ul));
            const float4 k0 = hq_load_k4_128(pool + slot_base + ulong(p.k_data_offset) + h_slot * k_row_bytes, ks, lane, k4_centroids);
            const float4 v0 = hq_load_v3_128(pool + slot_base + ulong(p.v_data_offset) + h_slot * v_row_bytes, vs, lane, v3_centroids);

            const float score = simd_sum(dot(q0, k0)) * p.scale;
            float weight;
            if (score > running) {
                const float factor = (running == -INFINITY) ? 0.0f : exp(running - score);
                running = score;
                denominator = fma(denominator, factor, 1.0f);
                acc0 *= factor;
                weight = 1.0f;
            } else {
                weight = exp(score - running);
                denominator += weight;
            }
            acc0 = fma(float4(weight), v0, acc0);
        }

        const float inv_denom = (denominator > 0.0f) ? (1.0f / denominator) : 0.0f;
        reinterpret_cast<device float4*>(orow)[lane] = acc0 * inv_denom;
    }
}
