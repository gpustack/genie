// Paged KV cache kernels supporting FP32, BF16, and per-head symmetric INT8
// storage in a unified slot-major physical page pool.
//
// Physical layout of one slot (64-byte aligned, size = `slot_bytes`):
//   For each attention layer l:
//     K data   : [page_size, kheads, head_dim] in {float, bf16(ushort), char}
//     K scales : [page_size, kheads] float (only when format == KV_INT8)
//     V data   : [page_size, kheads, head_dim] in {float, bf16(ushort), char}
//     V scales : [page_size, kheads] float (only when format == KV_INT8)
//
// Logical token j resolves via `page_table[j / page_size]` to physical slot
// `phys` and intra-page row `in_page = j % page_size`. All byte offsets use
// 64-bit `ulong` arithmetic to support pools above 4 GiB without overflow.

#include <metal_stdlib>

using namespace metal;

constant constexpr uint KV_FMT_FP32 = 0u;
constant constexpr uint KV_FMT_BF16 = 1u;
constant constexpr uint KV_FMT_INT8 = 2u;

constant constexpr uint PAGED_LANES = 32u;
constant constexpr uint PAGED_MAX_PER_LANE = 16u; // supports head_dim up to 512

constant constexpr uint PAGED_GQA_HEAD_DIM = 256u;
constant constexpr uint PAGED_GQA_TILE_ROWS = 8u;
constant constexpr uint PAGED_GQA_ROW_VECTORS = PAGED_GQA_HEAD_DIM / 4u;

constant constexpr uint PAGED_SPLIT_DIMS_PER_LANE = 4u;
constant constexpr uint PAGED_SPLIT_CHUNK_DIMS = PAGED_LANES * PAGED_SPLIT_DIMS_PER_LANE;
constant constexpr uint PAGED_SPLIT_MAX_CHUNKS = 4u;

inline ushort kv_f32_to_bf16(float value) {
    uint bits = as_type<uint>(value);
    if ((bits & 0x7F800000u) == 0x7F800000u) {
        return ushort((bits >> 16) | ((bits & 0x007FFFFFu) != 0u ? 1u : 0u));
    }
    uint rounding = 0x7FFFu + ((bits >> 16) & 1u);
    return ushort((bits + rounding) >> 16);
}

inline float kv_bf16_to_f32(ushort bits) {
    return as_type<float>(uint(bits) << 16);
}

inline float kv_int8_scale(float amax) {
    return max(amax, 1e-8f) / 127.0f;
}

template <uint FMT>
inline ulong kv_head_bytes(uint head_dim) {
    if (FMT == KV_FMT_FP32) return ulong(head_dim) * 4ul;
    if (FMT == KV_FMT_BF16) return ulong(head_dim) * 2ul;
    return ulong(head_dim);
}

template <uint FMT>
inline float kv_load_elem(device const uchar* pool,
                          ulong row_byte,
                          float scale,
                          uint col) {
    if constexpr (FMT == KV_FMT_FP32) {
        return reinterpret_cast<device const float*>(pool + row_byte)[col];
    } else if constexpr (FMT == KV_FMT_BF16) {
        ushort bits = reinterpret_cast<device const ushort*>(pool + row_byte)[col];
        return kv_bf16_to_f32(bits);
    } else {
        char q = reinterpret_cast<device const char*>(pool + row_byte)[col];
        return float(q) * scale;
    }
}

template <uint FMT>
inline float4 kv_load_float4(device const uchar* pool,
                             ulong row_byte,
                             float scale,
                             uint vec_index) {
    if constexpr (FMT == KV_FMT_FP32) {
        return reinterpret_cast<device const float4*>(pool + row_byte)[vec_index];
    } else if constexpr (FMT == KV_FMT_BF16) {
        bfloat4 raw = reinterpret_cast<device const bfloat4*>(pool + row_byte)[vec_index];
        return float4(raw);
    } else {
        char4 q = reinterpret_cast<device const char4*>(pool + row_byte)[vec_index];
        return float4(q) * scale;
    }
}

template <uint FMT>
inline void kv_load_float8(device const uchar* pool,
                           ulong row_byte,
                           float scale,
                           uint pair_index,
                           thread float4& out0,
                           thread float4& out1) {
    if constexpr (FMT == KV_FMT_FP32) {
        device const float4* src = reinterpret_cast<device const float4*>(pool + row_byte) + pair_index * 2u;
        out0 = src[0];
        out1 = src[1];
    } else if constexpr (FMT == KV_FMT_BF16) {
        uint4 raw = reinterpret_cast<device const uint4*>(pool + row_byte)[pair_index];
        out0 = float4(as_type<bfloat4>(raw.xy));
        out1 = float4(as_type<bfloat4>(raw.zw));
    } else {
        uint2 raw = reinterpret_cast<device const uint2*>(pool + row_byte)[pair_index];
        out0 = float4(as_type<char4>(raw.x)) * scale;
        out1 = float4(as_type<char4>(raw.y)) * scale;
    }
}

template <uint FMT>
inline float kv_load_scale(device const uchar* pool,
                           ulong slot_bytes,
                           uint phys,
                           uint scale_offset,
                           uint in_page,
                           uint kheads,
                           uint kvh) {
    if constexpr (FMT != KV_FMT_INT8) {
        return 1.0f;
    } else {
        ulong byte_off = ulong(phys) * slot_bytes + ulong(scale_offset)
                       + ulong(in_page * kheads + kvh) * 4ul;
        return *reinterpret_cast<device const float*>(pool + byte_off);
    }
}

template <uint FMT>
inline float kv_load_scale_slot(device const uchar* pool,
                                ulong slot_base,
                                uint scale_offset,
                                uint in_page,
                                uint kheads,
                                uint kvh) {
    if constexpr (FMT != KV_FMT_INT8) {
        return 1.0f;
    } else {
        ulong byte_off = slot_base + ulong(scale_offset)
                       + ulong(in_page * kheads + kvh) * 4ul;
        return *reinterpret_cast<device const float*>(pool + byte_off);
    }
}

template <uint FMT>
inline half4 kv_load_raw_half4(device const uchar* pool,
                               ulong row_byte,
                               uint vec_index) {
    if constexpr (FMT == KV_FMT_FP32) {
        return half4(reinterpret_cast<device const float4*>(pool + row_byte)[vec_index]);
    } else if constexpr (FMT == KV_FMT_BF16) {
        ushort4 raw = reinterpret_cast<device const ushort4*>(pool + row_byte)[vec_index];
        return half4(float4(
            kv_bf16_to_f32(raw.x),
            kv_bf16_to_f32(raw.y),
            kv_bf16_to_f32(raw.z),
            kv_bf16_to_f32(raw.w)));
    } else {
        char4 q = reinterpret_cast<device const char4*>(pool + row_byte)[vec_index];
        return half4(q);
    }
}

template <uint FMT>
inline void kv_store_row(device uchar* pool,
                         ulong slot_bytes,
                         uint phys,
                         uint data_offset,
                         uint scale_offset,
                         uint in_page,
                         uint kheads,
                         uint head_dim,
                         uint kvh,
                         uint lane,
                         thread const float (&vals)[PAGED_MAX_PER_LANE],
                         float local_amax) {
    ulong row_byte = ulong(phys) * slot_bytes + ulong(data_offset)
                   + ulong(in_page * kheads + kvh) * kv_head_bytes<FMT>(head_dim);
    if (FMT == KV_FMT_FP32) {
        device float* dst = reinterpret_cast<device float*>(pool + row_byte);
        for (uint k = 0; k < PAGED_MAX_PER_LANE; ++k) {
            uint col = lane + k * PAGED_LANES;
            if (col < head_dim) {
                dst[col] = vals[k];
            }
        }
    } else if (FMT == KV_FMT_BF16) {
        device ushort* dst = reinterpret_cast<device ushort*>(pool + row_byte);
        for (uint k = 0; k < PAGED_MAX_PER_LANE; ++k) {
            uint col = lane + k * PAGED_LANES;
            if (col < head_dim) {
                dst[col] = kv_f32_to_bf16(vals[k]);
            }
        }
    } else {
        float amax = simd_max(local_amax);
        float scale = kv_int8_scale(amax);
        float inv_scale = 1.0f / scale;
        if (lane == 0u) {
            ulong scale_byte = ulong(phys) * slot_bytes + ulong(scale_offset)
                             + ulong(in_page * kheads + kvh) * 4ul;
            *reinterpret_cast<device float*>(pool + scale_byte) = scale;
        }
        device char* dst = reinterpret_cast<device char*>(pool + row_byte);
        for (uint k = 0; k < PAGED_MAX_PER_LANE; ++k) {
            uint col = lane + k * PAGED_LANES;
            if (col < head_dim) {
                dst[col] = char(clamp(rint(vals[k] * inv_scale), -127.0f, 127.0f));
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Paged K (scalar RoPE), K (M-RoPE), and V writes
// ---------------------------------------------------------------------------

struct PagedKvWriteParams {
    ulong slot_bytes;
    uint data_offset;
    uint scale_offset;
    uint page_size;
    uint kheads;
    uint head_dim;
    uint tokens;
    uint token_base;
    uint rotary_dim;
    uint rotary_angle;
    float theta_base;
};

template <uint FMT>
kernel void rope_k_paged(device const float* k [[buffer(0)]],
                         device uchar* pool [[buffer(1)]],
                         device const uint* page_table [[buffer(2)]],
                         constant PagedKvWriteParams& p [[buffer(3)]],
                         device const uint* abort_flag [[buffer(4)]],
                         uint2 group [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]]) {
    if (*abort_flag != 0u) {
        return;
    }
    uint t = group.x;
    uint h = group.y;
    if (t >= p.tokens || h >= p.kheads) {
        return;
    }
    device const float* src = k + (t * p.kheads + h) * p.head_dim;
    uint rot_half = p.rotary_dim / 2u;
    float pos = float(p.rotary_angle + t);
    float vals[PAGED_MAX_PER_LANE];
    float local_amax = 0.0f;

    for (uint idx = 0; idx < PAGED_MAX_PER_LANE; ++idx) {
        uint col = lane + idx * PAGED_LANES;
        float out_val = 0.0f;
        if (col < p.head_dim) {
            if (col < rot_half) {
                float freq = pos * pow(p.theta_base, -2.0f * float(col) / float(p.rotary_dim));
                float c = cos(freq);
                float s = sin(freq);
                out_val = src[col] * c - src[col + rot_half] * s;
            } else if (col < p.rotary_dim) {
                uint pair = col - rot_half;
                float freq = pos * pow(p.theta_base, -2.0f * float(pair) / float(p.rotary_dim));
                float c = cos(freq);
                float s = sin(freq);
                out_val = src[pair] * s + src[col] * c;
            } else {
                out_val = src[col];
            }
            local_amax = max(local_amax, fabs(out_val));
        }
        vals[idx] = out_val;
    }

    uint abs_pos = p.token_base + t;
    uint phys = page_table[abs_pos / p.page_size];
    uint in_page = abs_pos % p.page_size;
    kv_store_row<FMT>(
        pool, p.slot_bytes, phys, p.data_offset, p.scale_offset,
        in_page, p.kheads, p.head_dim, h, lane, vals, local_amax);
}

template <uint FMT>
kernel void mrope_k_paged(device const float* k [[buffer(0)]],
                          device const uint* positions [[buffer(1)]],
                          device const uchar* selector [[buffer(2)]],
                          device uchar* pool [[buffer(3)]],
                          device const uint* page_table [[buffer(4)]],
                          constant PagedKvWriteParams& p [[buffer(5)]],
                          uint2 group [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]]) {
    uint t = group.x;
    uint h = group.y;
    if (t >= p.tokens || h >= p.kheads) {
        return;
    }
    device const float* src = k + (t * p.kheads + h) * p.head_dim;
    uint rot_half = p.rotary_dim / 2u;
    uint abs_pos = p.token_base + t;
    float vals[PAGED_MAX_PER_LANE];
    float local_amax = 0.0f;

    for (uint idx = 0; idx < PAGED_MAX_PER_LANE; ++idx) {
        uint col = lane + idx * PAGED_LANES;
        float out_val = 0.0f;
        if (col < p.head_dim) {
            if (col < rot_half) {
                uint axis = uint(selector[col]);
                float coord = float(positions[abs_pos * 3u + axis]);
                float freq = coord * pow(p.theta_base, -2.0f * float(col) / float(p.rotary_dim));
                float c = cos(freq);
                float s = sin(freq);
                out_val = src[col] * c - src[col + rot_half] * s;
            } else if (col < p.rotary_dim) {
                uint pair = col - rot_half;
                uint axis = uint(selector[pair]);
                float coord = float(positions[abs_pos * 3u + axis]);
                float freq = coord * pow(p.theta_base, -2.0f * float(pair) / float(p.rotary_dim));
                float c = cos(freq);
                float s = sin(freq);
                out_val = src[pair] * s + src[col] * c;
            } else {
                out_val = src[col];
            }
            local_amax = max(local_amax, fabs(out_val));
        }
        vals[idx] = out_val;
    }

    uint phys = page_table[abs_pos / p.page_size];
    uint in_page = abs_pos % p.page_size;
    kv_store_row<FMT>(
        pool, p.slot_bytes, phys, p.data_offset, p.scale_offset,
        in_page, p.kheads, p.head_dim, h, lane, vals, local_amax);
}

template <uint FMT>
kernel void cache_write_v_paged(device const float* v [[buffer(0)]],
                                device uchar* pool [[buffer(1)]],
                                device const uint* page_table [[buffer(2)]],
                                constant PagedKvWriteParams& p [[buffer(3)]],
                                uint2 group [[threadgroup_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]]) {
    uint t = group.x;
    uint h = group.y;
    if (t >= p.tokens || h >= p.kheads) {
        return;
    }
    device const float* src = v + (t * p.kheads + h) * p.head_dim;
    float vals[PAGED_MAX_PER_LANE];
    float local_amax = 0.0f;

    for (uint idx = 0; idx < PAGED_MAX_PER_LANE; ++idx) {
        uint col = lane + idx * PAGED_LANES;
        float val = (col < p.head_dim) ? src[col] : 0.0f;
        local_amax = max(local_amax, fabs(val));
        vals[idx] = val;
    }

    uint abs_pos = p.token_base + t;
    uint phys = page_table[abs_pos / p.page_size];
    uint in_page = abs_pos % p.page_size;
    kv_store_row<FMT>(
        pool, p.slot_bytes, phys, p.data_offset, p.scale_offset,
        in_page, p.kheads, p.head_dim, h, lane, vals, local_amax);
}

struct PagedKvWriteStridedParams {
    ulong slot_bytes;
    uint data_offset;
    uint scale_offset;
    uint page_size;
    uint kheads;
    uint head_dim;
    uint tokens;
    uint token_base;
    uint src_row_stride;
    uint src_col_offset;
    uint reserved0;
    uint reserved1;
    uint reserved2;
};

template <uint FMT>
kernel void cache_write_v_paged_strided(device const float* v [[buffer(0)]],
                                        device uchar* pool [[buffer(1)]],
                                        device const uint* page_table [[buffer(2)]],
                                        constant PagedKvWriteStridedParams& p [[buffer(3)]],
                                        device const uint* abort_flag [[buffer(4)]],
                                        uint2 group [[threadgroup_position_in_grid]],
                                        uint lane [[thread_index_in_simdgroup]]) {
    if (*abort_flag != 0u) {
        return;
    }
    uint t = group.x;
    uint h = group.y;
    if (t >= p.tokens || h >= p.kheads) {
        return;
    }
    device const float* src = v
        + ulong(t) * ulong(p.src_row_stride)
        + ulong(p.src_col_offset)
        + ulong(h) * ulong(p.head_dim);
    float vals[PAGED_MAX_PER_LANE];
    float local_amax = 0.0f;

    for (uint idx = 0; idx < PAGED_MAX_PER_LANE; ++idx) {
        uint col = lane + idx * PAGED_LANES;
        float val = (col < p.head_dim) ? src[col] : 0.0f;
        local_amax = max(local_amax, fabs(val));
        vals[idx] = val;
    }

    uint abs_pos = p.token_base + t;
    uint phys = page_table[abs_pos / p.page_size];
    uint in_page = abs_pos % p.page_size;
    kv_store_row<FMT>(
        pool, p.slot_bytes, phys, p.data_offset, p.scale_offset,
        in_page, p.kheads, p.head_dim, h, lane, vals, local_amax);
}

// ---------------------------------------------------------------------------
// Paged causal attention (unsplit, GQA tiled prefill, split online)
// ---------------------------------------------------------------------------

struct PagedAttnParams {
    ulong slot_bytes;
    uint k_offset;
    uint k_scale_offset;
    uint v_offset;
    uint v_scale_offset;
    uint page_size;
    uint tokens;
    uint qheads;
    uint kheads;
    uint head_dim;
    uint offset;
    uint splits;
    uint chunk;
    float scale;
    uint _pad;
};

template <uint FMT>
kernel void attention_paged(device const float* q [[buffer(0)]],
                            device const uchar* pool [[buffer(1)]],
                            device const uint* page_table [[buffer(2)]],
                            device float* out [[buffer(3)]],
                            constant PagedAttnParams& p [[buffer(4)]],
                            uint2 group [[threadgroup_position_in_grid]],
                            uint2 lane_pos [[thread_position_in_threadgroup]]) {
    uint t = group.x;
    uint h = group.y;
    uint lane = lane_pos.x;
    if (t >= p.tokens || h >= p.qheads) {
        return;
    }
    uint repeat = p.qheads / p.kheads;
    uint kvh = h / repeat;
    uint visible = p.offset + t + 1u;
    ulong hbytes = kv_head_bytes<FMT>(p.head_dim);

    device const float* qrow = q + ulong(t * p.qheads + h) * ulong(p.head_dim);
    device float* orow = out + ulong(t * p.qheads + h) * ulong(p.head_dim);

    // Fast single-pass vectorized online-softmax path for 128- and 256-dim heads
    // (covers Qwen3.5/3.8 4B/9B/27B/35B). Uses 1 simdgroup per (token, qhead)
    // with zero threadgroup memory, zero barriers, and one page-table lookup per page.
    const bool aligned_io =
        ((reinterpret_cast<ulong>(qrow) | reinterpret_cast<ulong>(orow)) & 15ul) == 0ul;
    if (aligned_io && p.head_dim == 256u && visible > 0u) {
        const device float4* qvec = reinterpret_cast<const device float4*>(qrow);
        const float4 q0 = qvec[lane * 2u + 0u];
        const float4 q1 = qvec[lane * 2u + 1u];
        float4 acc0 = float4(0.0f);
        float4 acc1 = float4(0.0f);
        float running = -INFINITY;
        float denominator = 0.0f;

        const ulong stride = ulong(p.kheads) * hbytes;
        const ulong head_byte_off = ulong(kvh) * hbytes;
        const uint total_pages = (visible + p.page_size - 1u) / p.page_size;

        // Walk page by page so each physical page address is computed once and
        // inner 4-token blocks issue single 128-bit (`BF16`) / 64-bit (`INT8`)
        // coalesced loads per key across contiguous `[lane*8 .. lane*8+7]` slices.
        for (uint page_idx = 0u; page_idx < total_pages; ++page_idx) {
            const uint page_base = page_idx * p.page_size;
            const uint page_end = min(p.page_size, visible - page_base);
            const ulong slot_base = ulong(page_table[page_idx]) * p.slot_bytes;
            ulong kb0 = slot_base + ulong(p.k_offset) + head_byte_off;
            ulong vb0 = slot_base + ulong(p.v_offset) + head_byte_off;
            uint in_page = 0u;

            for (; in_page + 4u <= page_end; in_page += 4u) {
                const float ks0 = kv_load_scale_slot<FMT>(pool, slot_base, p.k_scale_offset, in_page + 0u, p.kheads, kvh);
                const float ks1 = kv_load_scale_slot<FMT>(pool, slot_base, p.k_scale_offset, in_page + 1u, p.kheads, kvh);
                const float ks2 = kv_load_scale_slot<FMT>(pool, slot_base, p.k_scale_offset, in_page + 2u, p.kheads, kvh);
                const float ks3 = kv_load_scale_slot<FMT>(pool, slot_base, p.k_scale_offset, in_page + 3u, p.kheads, kvh);

                float4 k0_0, k0_1, k1_0, k1_1, k2_0, k2_1, k3_0, k3_1;
                kv_load_float8<FMT>(pool, kb0,               ks0, lane, k0_0, k0_1);
                kv_load_float8<FMT>(pool, kb0 + stride,      ks1, lane, k1_0, k1_1);
                kv_load_float8<FMT>(pool, kb0 + 2ul * stride, ks2, lane, k2_0, k2_1);
                kv_load_float8<FMT>(pool, kb0 + 3ul * stride, ks3, lane, k3_0, k3_1);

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

                const float vs0 = kv_load_scale_slot<FMT>(pool, slot_base, p.v_scale_offset, in_page + 0u, p.kheads, kvh);
                const float vs1 = kv_load_scale_slot<FMT>(pool, slot_base, p.v_scale_offset, in_page + 1u, p.kheads, kvh);
                const float vs2 = kv_load_scale_slot<FMT>(pool, slot_base, p.v_scale_offset, in_page + 2u, p.kheads, kvh);
                const float vs3 = kv_load_scale_slot<FMT>(pool, slot_base, p.v_scale_offset, in_page + 3u, p.kheads, kvh);

                float4 v0_0, v0_1, v1_0, v1_1, v2_0, v2_1, v3_0, v3_1;
                kv_load_float8<FMT>(pool, vb0,               vs0, lane, v0_0, v0_1);
                kv_load_float8<FMT>(pool, vb0 + stride,      vs1, lane, v1_0, v1_1);
                kv_load_float8<FMT>(pool, vb0 + 2ul * stride, vs2, lane, v2_0, v2_1);
                kv_load_float8<FMT>(pool, vb0 + 3ul * stride, vs3, lane, v3_0, v3_1);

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

                kb0 += 4ul * stride;
                vb0 += 4ul * stride;
            }

            for (; in_page < page_end; ++in_page) {
                const float kscale = kv_load_scale_slot<FMT>(
                    pool, slot_base, p.k_scale_offset, in_page, p.kheads, kvh);
                const float vscale = kv_load_scale_slot<FMT>(
                    pool, slot_base, p.v_scale_offset, in_page, p.kheads, kvh);

                float4 k0, k1, v0, v1;
                kv_load_float8<FMT>(pool, kb0, kscale, lane, k0, k1);
                kv_load_float8<FMT>(pool, vb0, vscale, lane, v0, v1);

                float dot_part = 0.0f;
                dot_part = fma(q0.x, k0.x, dot_part);
                dot_part = fma(q0.y, k0.y, dot_part);
                dot_part = fma(q0.z, k0.z, dot_part);
                dot_part = fma(q0.w, k0.w, dot_part);
                dot_part = fma(q1.x, k1.x, dot_part);
                dot_part = fma(q1.y, k1.y, dot_part);
                dot_part = fma(q1.z, k1.z, dot_part);
                dot_part = fma(q1.w, k1.w, dot_part);

                const float score = simd_sum(dot_part) * p.scale;
                float weight;
                if (score > running) {
                    const float factor = exp(running - score);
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

                kb0 += stride;
                vb0 += stride;
            }
        }

        const float inverse = denominator > 0.0f ? 1.0f / denominator : 0.0f;
        device float4* ovec = reinterpret_cast<device float4*>(orow);
        ovec[lane * 2u + 0u] = acc0 * inverse;
        ovec[lane * 2u + 1u] = acc1 * inverse;
        return;
    }

    if (aligned_io && p.head_dim == 128u && visible > 0u) {
        const float4 q0 = reinterpret_cast<const device float4*>(qrow)[lane];
        float4 acc0 = float4(0.0f);
        float running = -INFINITY;
        float denominator = 0.0f;

        uint page_idx = 0u;
        uint in_page = 0u;
        uint phys = page_table[0];
        ulong slot_base = ulong(phys) * p.slot_bytes;

        for (uint j = 0u; j < visible; ++j) {
            const ulong row_elem = ulong(in_page * p.kheads + kvh) * hbytes;
            const ulong kbyte = slot_base + ulong(p.k_offset) + row_elem;
            const ulong vbyte = slot_base + ulong(p.v_offset) + row_elem;
            const float kscale = kv_load_scale<FMT>(
                pool, p.slot_bytes, phys, p.k_scale_offset, in_page, p.kheads, kvh);
            const float vscale = kv_load_scale<FMT>(
                pool, p.slot_bytes, phys, p.v_scale_offset, in_page, p.kheads, kvh);

            const float4 k0 = kv_load_float4<FMT>(pool, kbyte, kscale, lane);
            const float4 v0 = kv_load_float4<FMT>(pool, vbyte, vscale, lane);

            float dot_part = 0.0f;
            dot_part = fma(q0.x, k0.x, dot_part);
            dot_part = fma(q0.y, k0.y, dot_part);
            dot_part = fma(q0.z, k0.z, dot_part);
            dot_part = fma(q0.w, k0.w, dot_part);

            const float score = simd_sum(dot_part) * p.scale;
            float weight;
            if (score > running) {
                const float factor = exp(running - score);
                running = score;
                denominator = fma(denominator, factor, 1.0f);
                acc0 *= factor;
                weight = 1.0f;
            } else {
                weight = exp(score - running);
                denominator += weight;
            }
            acc0 = fma(float4(weight), v0, acc0);

            if (j + 1u < visible) {
                ++in_page;
                if (in_page == p.page_size) {
                    in_page = 0u;
                    ++page_idx;
                    phys = page_table[page_idx];
                    slot_base = ulong(phys) * p.slot_bytes;
                }
            }
        }

        const float inverse = denominator > 0.0f ? 1.0f / denominator : 0.0f;
        reinterpret_cast<device float4*>(orow)[lane] = acc0 * inverse;
        return;
    }

    float qv[PAGED_MAX_PER_LANE];
    for (uint idx = 0; idx < PAGED_MAX_PER_LANE; ++idx) {
        uint col = lane + idx * PAGED_LANES;
        qv[idx] = (col < p.head_dim) ? qrow[col] : 0.0f;
    }

    float running_max = -INFINITY;
    for (uint j = 0; j < visible; ++j) {
        uint phys = page_table[j / p.page_size];
        uint in_page = j % p.page_size;
        ulong kbyte = ulong(phys) * p.slot_bytes + ulong(p.k_offset)
                    + ulong(in_page * p.kheads + kvh) * hbytes;
        float kscale = kv_load_scale<FMT>(pool, p.slot_bytes, phys, p.k_scale_offset, in_page, p.kheads, kvh);
        float partial = 0.0f;
        for (uint idx = 0; idx < PAGED_MAX_PER_LANE; ++idx) {
            uint col = lane + idx * PAGED_LANES;
            if (col < p.head_dim) {
                partial = fma(qv[idx], kv_load_elem<FMT>(pool, kbyte, kscale, col), partial);
            }
        }
        float dot = simd_sum(partial);
        running_max = max(running_max, dot * p.scale);
    }

    float acc[PAGED_MAX_PER_LANE];
    for (uint idx = 0; idx < PAGED_MAX_PER_LANE; ++idx) {
        acc[idx] = 0.0f;
    }
    float denominator = 0.0f;
    for (uint j = 0; j < visible; ++j) {
        uint phys = page_table[j / p.page_size];
        uint in_page = j % p.page_size;
        ulong kbyte = ulong(phys) * p.slot_bytes + ulong(p.k_offset)
                    + ulong(in_page * p.kheads + kvh) * hbytes;
        float kscale = kv_load_scale<FMT>(pool, p.slot_bytes, phys, p.k_scale_offset, in_page, p.kheads, kvh);
        float partial = 0.0f;
        for (uint idx = 0; idx < PAGED_MAX_PER_LANE; ++idx) {
            uint col = lane + idx * PAGED_LANES;
            if (col < p.head_dim) {
                partial = fma(qv[idx], kv_load_elem<FMT>(pool, kbyte, kscale, col), partial);
            }
        }
        float dot = simd_sum(partial);
        float weight = exp(dot * p.scale - running_max);
        denominator += weight;

        ulong vbyte = ulong(phys) * p.slot_bytes + ulong(p.v_offset)
                    + ulong(in_page * p.kheads + kvh) * hbytes;
        float vscale = kv_load_scale<FMT>(pool, p.slot_bytes, phys, p.v_scale_offset, in_page, p.kheads, kvh);
        for (uint idx = 0; idx < PAGED_MAX_PER_LANE; ++idx) {
            uint col = lane + idx * PAGED_LANES;
            if (col < p.head_dim) {
                acc[idx] = fma(weight, kv_load_elem<FMT>(pool, vbyte, vscale, col), acc[idx]);
            }
        }
    }

    float inverse = denominator > 0.0f ? 1.0f / denominator : 0.0f;
    for (uint idx = 0; idx < PAGED_MAX_PER_LANE; ++idx) {
        uint col = lane + idx * PAGED_LANES;
        if (col < p.head_dim) {
            orow[col] = acc[idx] * inverse;
        }
    }
}

template <uint FMT>
kernel void attention_gqa_paged(device const float* q [[buffer(0)]],
                                device const uchar* pool [[buffer(1)]],
                                device const uint* page_table [[buffer(2)]],
                                device float* out [[buffer(3)]],
                                constant PagedAttnParams& p [[buffer(4)]],
                                uint2 group [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint simd [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
    const uint repeat = p.qheads / p.kheads;
    const uint GROUP_THREADS = repeat * PAGED_LANES;
    const uint t = group.x;
    const uint kvh = group.y;
    const uint h = kvh * repeat + simd;
    const uint visible = p.offset + t + 1u;
    const ulong hbytes = kv_head_bytes<FMT>(PAGED_GQA_HEAD_DIM);

    threadgroup float4 staged_k[PAGED_GQA_TILE_ROWS * PAGED_GQA_ROW_VECTORS];
    threadgroup float4 staged_v[PAGED_GQA_TILE_ROWS * PAGED_GQA_ROW_VECTORS];

    const device float4* qvec = reinterpret_cast<const device float4*>(q + (t * p.qheads + h) * PAGED_GQA_HEAD_DIM);
    const float4 q0 = qvec[lane * 2u + 0u];
    const float4 q1 = qvec[lane * 2u + 1u];

    float running_max = -INFINITY;
    for (uint base = 0; base < visible; base += PAGED_GQA_TILE_ROWS) {
        const uint loaded = min(PAGED_GQA_TILE_ROWS, visible - base);
        for (uint index = tid; index < loaded * PAGED_GQA_ROW_VECTORS; index += GROUP_THREADS) {
            const uint r = index / PAGED_GQA_ROW_VECTORS;
            const uint vec_i = index % PAGED_GQA_ROW_VECTORS;
            const uint j = base + r;
            const uint phys = page_table[j / p.page_size];
            const uint in_page = j % p.page_size;
            const ulong kbyte = ulong(phys) * p.slot_bytes + ulong(p.k_offset)
                              + ulong(in_page * p.kheads + kvh) * hbytes;
            const float kscale = kv_load_scale<FMT>(pool, p.slot_bytes, phys, p.k_scale_offset, in_page, p.kheads, kvh);
            staged_k[index] = kv_load_float4<FMT>(pool, kbyte, kscale, vec_i);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0; r < loaded; ++r) {
            const uint slot = r * PAGED_GQA_ROW_VECTORS + lane * 2u;
            const float4 k0 = staged_k[slot + 0u];
            const float4 k1 = staged_k[slot + 1u];
            float partial = 0.0f;
            partial = fma(q0.x, k0.x, partial);
            partial = fma(q0.y, k0.y, partial);
            partial = fma(q0.z, k0.z, partial);
            partial = fma(q0.w, k0.w, partial);
            partial = fma(q1.x, k1.x, partial);
            partial = fma(q1.y, k1.y, partial);
            partial = fma(q1.z, k1.z, partial);
            partial = fma(q1.w, k1.w, partial);
            float dot = simd_sum(partial);
            running_max = max(running_max, dot * p.scale);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);
    float denominator = 0.0f;
    for (uint base = 0; base < visible; base += PAGED_GQA_TILE_ROWS) {
        const uint loaded = min(PAGED_GQA_TILE_ROWS, visible - base);
        for (uint index = tid; index < loaded * PAGED_GQA_ROW_VECTORS; index += GROUP_THREADS) {
            const uint r = index / PAGED_GQA_ROW_VECTORS;
            const uint vec_i = index % PAGED_GQA_ROW_VECTORS;
            const uint j = base + r;
            const uint phys = page_table[j / p.page_size];
            const uint in_page = j % p.page_size;
            const ulong kbyte = ulong(phys) * p.slot_bytes + ulong(p.k_offset)
                              + ulong(in_page * p.kheads + kvh) * hbytes;
            const ulong vbyte = ulong(phys) * p.slot_bytes + ulong(p.v_offset)
                              + ulong(in_page * p.kheads + kvh) * hbytes;
            const float kscale = kv_load_scale<FMT>(pool, p.slot_bytes, phys, p.k_scale_offset, in_page, p.kheads, kvh);
            const float vscale = kv_load_scale<FMT>(pool, p.slot_bytes, phys, p.v_scale_offset, in_page, p.kheads, kvh);
            staged_k[index] = kv_load_float4<FMT>(pool, kbyte, kscale, vec_i);
            staged_v[index] = kv_load_float4<FMT>(pool, vbyte, vscale, vec_i);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0; r < loaded; ++r) {
            const uint slot = r * PAGED_GQA_ROW_VECTORS + lane * 2u;
            const float4 k0 = staged_k[slot + 0u];
            const float4 k1 = staged_k[slot + 1u];
            float partial = 0.0f;
            partial = fma(q0.x, k0.x, partial);
            partial = fma(q0.y, k0.y, partial);
            partial = fma(q0.z, k0.z, partial);
            partial = fma(q0.w, k0.w, partial);
            partial = fma(q1.x, k1.x, partial);
            partial = fma(q1.y, k1.y, partial);
            partial = fma(q1.z, k1.z, partial);
            partial = fma(q1.w, k1.w, partial);
            float dot = simd_sum(partial);
            float weight = exp(dot * p.scale - running_max);
            denominator += weight;
            acc0 = fma(float4(weight), staged_v[slot + 0u], acc0);
            acc1 = fma(float4(weight), staged_v[slot + 1u], acc1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float inverse = denominator > 0.0f ? 1.0f / denominator : 0.0f;
    device float4* ovec = reinterpret_cast<device float4*>(out + (t * p.qheads + h) * PAGED_GQA_HEAD_DIM);
    ovec[lane * 2u + 0u] = acc0 * inverse;
    ovec[lane * 2u + 1u] = acc1 * inverse;
}

template <uint FMT>
kernel void attention_split_online_paged(device const float* q [[buffer(0)]],
                                         device const uchar* pool [[buffer(1)]],
                                         device const uint* page_table [[buffer(2)]],
                                         device float* partial [[buffer(3)]],
                                         device float* meta [[buffer(4)]],
                                         constant PagedAttnParams& p [[buffer(5)]],
                                         uint2 group [[threadgroup_position_in_grid]],
                                         uint2 lane_pos [[thread_position_in_threadgroup]]) {
    uint split = group.x;
    uint index = group.y;
    uint lane = lane_pos.x;
    if (split >= p.splits || index >= p.tokens * p.qheads) {
        return;
    }

    uint t = index / p.qheads;
    uint h = index % p.qheads;
    uint repeat = p.qheads / p.kheads;
    uint kvh = h / repeat;

    device const float* qrow = q + (t * p.qheads + h) * p.head_dim;
    uint visible = p.offset + t + 1u;
    uint start = split * p.chunk;
    uint end = min(visible, start + p.chunk);
    uint chunks = p.head_dim / PAGED_SPLIT_CHUNK_DIMS;
    uint first = lane * PAGED_SPLIT_DIMS_PER_LANE;
    device float* acc = partial + (index * p.splits + split) * p.head_dim;

    if (start >= end) {
        for (uint c = 0u; c < chunks; ++c) {
            *reinterpret_cast<device float4*>(acc + c * PAGED_SPLIT_CHUNK_DIMS + first) = float4(0.0f);
        }
        if (lane == 0u) {
            device float* slot = meta + (index * p.splits + split) * 2u;
            slot[0] = -INFINITY;
            slot[1] = 0.0f;
        }
        return;
    }

    ulong hbytes = kv_head_bytes<FMT>(p.head_dim);
    uint page_idx = start / p.page_size;
    uint in_page = start % p.page_size;
    uint phys = page_table[page_idx];
    ulong slot_base = ulong(phys) * p.slot_bytes;

    if (chunks == 2u) {
        const float4 q0 = *reinterpret_cast<const device float4*>(qrow + first);
        const float4 q1 = *reinterpret_cast<const device float4*>(qrow + PAGED_SPLIT_CHUNK_DIMS + first);
        float4 acc0 = float4(0.0f);
        float4 acc1 = float4(0.0f);
        float running = -INFINITY;
        float denominator = 0.0f;

        uint j = start;
        while (j < end) {
            if (FMT != KV_FMT_FP32 && j + 4u <= end && in_page + 4u <= p.page_size) {
                const ulong stride = ulong(p.kheads) * hbytes;
                const ulong base_elem = ulong(in_page * p.kheads + kvh) * hbytes;
                const ulong kb0 = slot_base + ulong(p.k_offset) + base_elem;
                const ulong vb0 = slot_base + ulong(p.v_offset) + base_elem;

                const float ks0 = kv_load_scale_slot<FMT>(pool, slot_base, p.k_scale_offset, in_page + 0u, p.kheads, kvh);
                const float ks1 = kv_load_scale_slot<FMT>(pool, slot_base, p.k_scale_offset, in_page + 1u, p.kheads, kvh);
                const float ks2 = kv_load_scale_slot<FMT>(pool, slot_base, p.k_scale_offset, in_page + 2u, p.kheads, kvh);
                const float ks3 = kv_load_scale_slot<FMT>(pool, slot_base, p.k_scale_offset, in_page + 3u, p.kheads, kvh);

                const float4 k0_0 = kv_load_float4<FMT>(pool, kb0, ks0, lane);
                const float4 k0_1 = kv_load_float4<FMT>(pool, kb0, ks0, PAGED_LANES + lane);
                const float4 k1_0 = kv_load_float4<FMT>(pool, kb0 + stride, ks1, lane);
                const float4 k1_1 = kv_load_float4<FMT>(pool, kb0 + stride, ks1, PAGED_LANES + lane);
                const float4 k2_0 = kv_load_float4<FMT>(pool, kb0 + 2ul * stride, ks2, lane);
                const float4 k2_1 = kv_load_float4<FMT>(pool, kb0 + 2ul * stride, ks2, PAGED_LANES + lane);
                const float4 k3_0 = kv_load_float4<FMT>(pool, kb0 + 3ul * stride, ks3, lane);
                const float4 k3_1 = kv_load_float4<FMT>(pool, kb0 + 3ul * stride, ks3, PAGED_LANES + lane);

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

                const float vs0 = kv_load_scale_slot<FMT>(pool, slot_base, p.v_scale_offset, in_page + 0u, p.kheads, kvh);
                const float vs1 = kv_load_scale_slot<FMT>(pool, slot_base, p.v_scale_offset, in_page + 1u, p.kheads, kvh);
                const float vs2 = kv_load_scale_slot<FMT>(pool, slot_base, p.v_scale_offset, in_page + 2u, p.kheads, kvh);
                const float vs3 = kv_load_scale_slot<FMT>(pool, slot_base, p.v_scale_offset, in_page + 3u, p.kheads, kvh);

                const float4 v0_0 = kv_load_float4<FMT>(pool, vb0, vs0, lane);
                const float4 v0_1 = kv_load_float4<FMT>(pool, vb0, vs0, PAGED_LANES + lane);
                const float4 v1_0 = kv_load_float4<FMT>(pool, vb0 + stride, vs1, lane);
                const float4 v1_1 = kv_load_float4<FMT>(pool, vb0 + stride, vs1, PAGED_LANES + lane);
                const float4 v2_0 = kv_load_float4<FMT>(pool, vb0 + 2ul * stride, vs2, lane);
                const float4 v2_1 = kv_load_float4<FMT>(pool, vb0 + 2ul * stride, vs2, PAGED_LANES + lane);
                const float4 v3_0 = kv_load_float4<FMT>(pool, vb0 + 3ul * stride, vs3, lane);
                const float4 v3_1 = kv_load_float4<FMT>(pool, vb0 + 3ul * stride, vs3, PAGED_LANES + lane);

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
                if (j < end) {
                    in_page += 4u;
                    if (in_page == p.page_size) {
                        in_page = 0u;
                        ++page_idx;
                        phys = page_table[page_idx];
                        slot_base = ulong(phys) * p.slot_bytes;
                    }
                }
                continue;
            }

            const ulong row_elem = ulong(in_page * p.kheads + kvh) * hbytes;
            const ulong kbyte = slot_base + ulong(p.k_offset) + row_elem;
            const ulong vbyte = slot_base + ulong(p.v_offset) + row_elem;
            const float kscale = kv_load_scale_slot<FMT>(
                pool, slot_base, p.k_scale_offset, in_page, p.kheads, kvh);
            const float vscale = kv_load_scale_slot<FMT>(
                pool, slot_base, p.v_scale_offset, in_page, p.kheads, kvh);

            const float4 k0 = kv_load_float4<FMT>(pool, kbyte, kscale, lane);
            const float4 k1 = kv_load_float4<FMT>(pool, kbyte, kscale, PAGED_LANES + lane);
            const float4 v0 = kv_load_float4<FMT>(pool, vbyte, vscale, lane);
            const float4 v1 = kv_load_float4<FMT>(pool, vbyte, vscale, PAGED_LANES + lane);

            float dot_part = 0.0f;
            dot_part = fma(q0.x, k0.x, dot_part);
            dot_part = fma(q0.y, k0.y, dot_part);
            dot_part = fma(q0.z, k0.z, dot_part);
            dot_part = fma(q0.w, k0.w, dot_part);
            dot_part = fma(q1.x, k1.x, dot_part);
            dot_part = fma(q1.y, k1.y, dot_part);
            dot_part = fma(q1.z, k1.z, dot_part);
            dot_part = fma(q1.w, k1.w, dot_part);

            const float score = simd_sum(dot_part) * p.scale;
            float weight;
            if (score > running) {
                const float factor = exp(running - score);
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
            if (j < end) {
                ++in_page;
                if (in_page == p.page_size) {
                    in_page = 0u;
                    ++page_idx;
                    phys = page_table[page_idx];
                    slot_base = ulong(phys) * p.slot_bytes;
                }
            }
        }

        *reinterpret_cast<device float4*>(acc + first) = acc0;
        *reinterpret_cast<device float4*>(acc + PAGED_SPLIT_CHUNK_DIMS + first) = acc1;
        if (lane == 0u) {
            device float* slot = meta + (index * p.splits + split) * 2u;
            slot[0] = running;
            slot[1] = denominator;
        }
        return;
    }

    if (chunks == 1u) {
        const float4 q0 = *reinterpret_cast<const device float4*>(qrow + first);
        float4 acc0 = float4(0.0f);
        float running = -INFINITY;
        float denominator = 0.0f;

        uint j = start;
        while (j < end) {
            if (FMT != KV_FMT_FP32 && j + 4u <= end && in_page + 4u <= p.page_size) {
                const ulong stride = ulong(p.kheads) * hbytes;
                const ulong base_elem = ulong(in_page * p.kheads + kvh) * hbytes;
                const ulong kb0 = slot_base + ulong(p.k_offset) + base_elem;
                const ulong vb0 = slot_base + ulong(p.v_offset) + base_elem;

                const float ks0 = kv_load_scale_slot<FMT>(pool, slot_base, p.k_scale_offset, in_page + 0u, p.kheads, kvh);
                const float ks1 = kv_load_scale_slot<FMT>(pool, slot_base, p.k_scale_offset, in_page + 1u, p.kheads, kvh);
                const float ks2 = kv_load_scale_slot<FMT>(pool, slot_base, p.k_scale_offset, in_page + 2u, p.kheads, kvh);
                const float ks3 = kv_load_scale_slot<FMT>(pool, slot_base, p.k_scale_offset, in_page + 3u, p.kheads, kvh);

                const float4 k0_0 = kv_load_float4<FMT>(pool, kb0, ks0, lane);
                const float4 k1_0 = kv_load_float4<FMT>(pool, kb0 + stride, ks1, lane);
                const float4 k2_0 = kv_load_float4<FMT>(pool, kb0 + 2ul * stride, ks2, lane);
                const float4 k3_0 = kv_load_float4<FMT>(pool, kb0 + 3ul * stride, ks3, lane);

                const float4 p0 = q0 * k0_0;
                const float4 p1 = q0 * k1_0;
                const float4 p2 = q0 * k2_0;
                const float4 p3 = q0 * k3_0;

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

                const float vs0 = kv_load_scale_slot<FMT>(pool, slot_base, p.v_scale_offset, in_page + 0u, p.kheads, kvh);
                const float vs1 = kv_load_scale_slot<FMT>(pool, slot_base, p.v_scale_offset, in_page + 1u, p.kheads, kvh);
                const float vs2 = kv_load_scale_slot<FMT>(pool, slot_base, p.v_scale_offset, in_page + 2u, p.kheads, kvh);
                const float vs3 = kv_load_scale_slot<FMT>(pool, slot_base, p.v_scale_offset, in_page + 3u, p.kheads, kvh);

                const float4 v0_0 = kv_load_float4<FMT>(pool, vb0, vs0, lane);
                const float4 v1_0 = kv_load_float4<FMT>(pool, vb0 + stride, vs1, lane);
                const float4 v2_0 = kv_load_float4<FMT>(pool, vb0 + 2ul * stride, vs2, lane);
                const float4 v3_0 = kv_load_float4<FMT>(pool, vb0 + 3ul * stride, vs3, lane);

                const float bmax = max(max(dots.x, dots.y), max(dots.z, dots.w));
                const float mn = max(running, bmax);
                const float factor = (running == -INFINITY) ? 0.0f : exp(running - mn);
                const float4 w = exp(dots - float4(mn));
                running = mn;
                denominator = fma(denominator, factor, (w.x + w.y) + (w.z + w.w));
                acc0 *= factor;
                acc0 = fma(float4(w.x), v0_0, acc0);
                acc0 = fma(float4(w.y), v1_0, acc0);
                acc0 = fma(float4(w.z), v2_0, acc0);
                acc0 = fma(float4(w.w), v3_0, acc0);

                j += 4u;
                if (j < end) {
                    in_page += 4u;
                    if (in_page == p.page_size) {
                        in_page = 0u;
                        ++page_idx;
                        phys = page_table[page_idx];
                        slot_base = ulong(phys) * p.slot_bytes;
                    }
                }
                continue;
            }

            const ulong row_elem = ulong(in_page * p.kheads + kvh) * hbytes;
            const ulong kbyte = slot_base + ulong(p.k_offset) + row_elem;
            const ulong vbyte = slot_base + ulong(p.v_offset) + row_elem;
            const float kscale = kv_load_scale_slot<FMT>(
                pool, slot_base, p.k_scale_offset, in_page, p.kheads, kvh);
            const float vscale = kv_load_scale_slot<FMT>(
                pool, slot_base, p.v_scale_offset, in_page, p.kheads, kvh);
            const float4 k0 = kv_load_float4<FMT>(pool, kbyte, kscale, lane);
            const float4 v0 = kv_load_float4<FMT>(pool, vbyte, vscale, lane);
            float dot_part = 0.0f;
            dot_part = fma(q0.x, k0.x, dot_part);
            dot_part = fma(q0.y, k0.y, dot_part);
            dot_part = fma(q0.z, k0.z, dot_part);
            dot_part = fma(q0.w, k0.w, dot_part);
            const float score = simd_sum(dot_part) * p.scale;
            float weight;
            if (score > running) {
                const float factor = exp(running - score);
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
            if (j < end) {
                ++in_page;
                if (in_page == p.page_size) {
                    in_page = 0u;
                    ++page_idx;
                    phys = page_table[page_idx];
                    slot_base = ulong(phys) * p.slot_bytes;
                }
            }
        }

        *reinterpret_cast<device float4*>(acc + first) = acc0;
        if (lane == 0u) {
            device float* slot = meta + (index * p.splits + split) * 2u;
            slot[0] = running;
            slot[1] = denominator;
        }
        return;
    }

    float4 qv[PAGED_SPLIT_MAX_CHUNKS];
    float4 accumulated[PAGED_SPLIT_MAX_CHUNKS];
    for (uint c = 0; c < PAGED_SPLIT_MAX_CHUNKS; ++c) {
        qv[c] = float4(0.0f);
        accumulated[c] = float4(0.0f);
        if (c < chunks) {
            qv[c] = *reinterpret_cast<const device float4*>(qrow + c * PAGED_SPLIT_CHUNK_DIMS + first);
        }
    }

    float running = -INFINITY;
    float denominator = 0.0f;
    for (uint j = start; j < end; ++j) {
        const ulong row_elem = ulong(in_page * p.kheads + kvh) * hbytes;
        ulong kbyte = slot_base + ulong(p.k_offset) + row_elem;
        float kscale = kv_load_scale<FMT>(pool, p.slot_bytes, phys, p.k_scale_offset, in_page, p.kheads, kvh);

        float dot_part = 0.0f;
        for (uint c = 0; c < PAGED_SPLIT_MAX_CHUNKS; ++c) {
            if (c < chunks) {
                uint vec_i = c * PAGED_LANES + lane;
                float4 key = kv_load_float4<FMT>(pool, kbyte, kscale, vec_i);
                dot_part = fma(qv[c].x, key.x, dot_part);
                dot_part = fma(qv[c].y, key.y, dot_part);
                dot_part = fma(qv[c].z, key.z, dot_part);
                dot_part = fma(qv[c].w, key.w, dot_part);
            }
        }
        float score = simd_sum(dot_part) * p.scale;
        float weight;
        if (score > running) {
            float factor = exp(running - score);
            running = score;
            denominator = fma(denominator, factor, 1.0f);
            for (uint c = 0; c < PAGED_SPLIT_MAX_CHUNKS; ++c) {
                accumulated[c] *= factor;
            }
            weight = 1.0f;
        } else {
            weight = exp(score - running);
            denominator += weight;
        }

        ulong vbyte = slot_base + ulong(p.v_offset) + row_elem;
        float vscale = kv_load_scale<FMT>(pool, p.slot_bytes, phys, p.v_scale_offset, in_page, p.kheads, kvh);
        for (uint c = 0; c < PAGED_SPLIT_MAX_CHUNKS; ++c) {
            if (c < chunks) {
                uint vec_i = c * PAGED_LANES + lane;
                float4 value = kv_load_float4<FMT>(pool, vbyte, vscale, vec_i);
                accumulated[c] = fma(float4(weight), value, accumulated[c]);
            }
        }

        if (j + 1u < end) {
            ++in_page;
            if (in_page == p.page_size) {
                in_page = 0u;
                ++page_idx;
                phys = page_table[page_idx];
                slot_base = ulong(phys) * p.slot_bytes;
            }
        }
    }

    for (uint c = 0; c < PAGED_SPLIT_MAX_CHUNKS; ++c) {
        if (c < chunks) {
            *reinterpret_cast<device float4*>(acc + c * PAGED_SPLIT_CHUNK_DIMS + first) = accumulated[c];
        }
    }
    if (lane == 0u) {
        device float* slot = meta + (index * p.splits + split) * 2u;
        slot[0] = running;
        slot[1] = denominator;
    }
}

struct PagedMultirowAttnParams {
    ulong slot_bytes;
    uint k_offset;
    uint k_scale_offset;
    uint v_offset;
    uint v_scale_offset;
    uint page_size;
    uint qheads_qlen;
    uint kheads_headdim;
    uint offset;
    uint splits;
    uint chunk;
    uint rg_rowspadded;
    uint ds_nsg;
    float scale;
    uint _pad;
};

constant constexpr uint MULTIROW_MAX_SG = 16u;
constant constexpr uint MULTIROW_MAX_DT = 16u;
constant constexpr uint MULTIROW_MAX_HEAD_DIM = 256u;

template <uint FMT, uint DS, uint DT>
inline void attention_multirow_paged_half_fixed(device const float* q,
                                                device const uchar* pool,
                                                device const uint* page_table,
                                                device float* partial,
                                                device float* meta,
                                                device float* out,
                                                constant PagedMultirowAttnParams& p,
                                                threadgroup half* shared_kv,
                                                threadgroup float* sbuf,
                                                threadgroup float* kv_scales_sh,
                                                uint kvh,
                                                uint rg,
                                                uint split,
                                                uint tid) {
    constexpr uint HEAD_DIM = DS * DT * 8u;
    constexpr uint HD_PAD = HEAD_DIM + 8u;
    constexpr uint D_SLICE = DT * 8u;
    constexpr uint ROW_VECS = HEAD_DIM / 4u;
    constexpr uint TOTAL_VECS = 16u * ROW_VECS;

    const uint qheads = p.qheads_qlen >> 16u;
    const uint q_len = p.qheads_qlen & 0xFFFFu;
    const uint kheads = p.kheads_headdim >> 16u;
    const uint rows_padded = p.rg_rowspadded & 0xFFFFu;
    const uint nsg = p.ds_nsg & 0xFFFFu;

    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const uint per_tg = nsg / DS;
    const uint rt = rg * per_tg + (sg / DS);
    const uint dh = sg % DS;
    const uint d0 = dh * D_SLICE;

    const uint gqa = qheads / kheads;
    const uint R = gqa * q_len;

    const uint fm = ((lane >> 4u) << 2u) + ((lane >> 1u) & 3u);
    const uint fn = (((lane >> 3u) & 1u) << 2u) + ((lane & 1u) << 1u);
    const uint row = rt * 8u + fm;
    const uint g = (row < R) ? (row / q_len) : 0u;
    const uint qi = (row < R) ? (row % q_len) : 0u;
    const uint h = kvh * gqa + g;
    const uint kmax = p.offset + qi;

    simdgroup_half8x8 Qf[DT];
    simdgroup_matrix<float, 8, 8> Of[DT];
    #pragma unroll
    for (uint dt = 0u; dt < DT; ++dt) {
        Of[dt] = simdgroup_matrix<float, 8, 8>(0.0f);
        if (row < R) {
            device const float* qrow = q
                + (ulong(qi) * ulong(qheads) + ulong(h)) * ulong(HEAD_DIM)
                + d0 + dt * 8u;
            float2 qpair = *reinterpret_cast<device const float2*>(qrow + fn);
            reinterpret_cast<thread half2&>(Qf[dt].thread_elements()) = half2(qpair);
        } else {
            Qf[dt] = simdgroup_half8x8(0.0h);
        }
    }

    const uint total_threads = nsg * 32u;
    const ulong hbytes = kv_head_bytes<FMT>(HEAD_DIM);
    const ulong kv_row_stride = ulong(kheads) * hbytes;

    const uint total_visible = p.offset + q_len;
    const uint k0 = split * p.chunk;
    const uint k1 = min(total_visible, k0 + p.chunk);

    float m = -INFINITY;
    float l = 0.0f;

    for (uint kt = k0; kt < k1; kt += 16u) {
        const uint tile_len = min(16u, k1 - kt);
        const uint in_page0 = kt % p.page_size;
        const bool single_page = (tile_len == 16u) && (in_page0 + 16u <= p.page_size);
        const ulong page_slot = single_page
            ? (ulong(page_table[kt / p.page_size]) * p.slot_bytes)
            : 0ul;

        if constexpr (FMT == KV_FMT_INT8) {
            if (tid < 32u) {
                const uint sr = tid & 15u;
                const bool is_v = (tid >= 16u);
                float sc = 0.0f;
                if (sr < tile_len) {
                    const uint sc_off = is_v ? p.v_scale_offset : p.k_scale_offset;
                    const float mult = is_v ? 128.0f : p.scale;
                    if (single_page) {
                        sc = kv_load_scale_slot<FMT>(
                            pool, page_slot, sc_off, in_page0 + sr, kheads, kvh) * mult;
                    } else {
                        const uint j = kt + sr;
                        const uint phys = page_table[j / p.page_size];
                        const uint ip = j % p.page_size;
                        sc = kv_load_scale<FMT>(
                            pool, p.slot_bytes, phys, sc_off, ip, kheads, kvh) * mult;
                    }
                }
                kv_scales_sh[tid] = sc;
            }
            constexpr uint ROW_CHUNKS8 = HEAD_DIM / 8u;
            constexpr uint TOTAL_CHUNKS8 = 16u * ROW_CHUNKS8;
            if (single_page) {
                const ulong k_base = page_slot + ulong(p.k_offset) + ulong(in_page0 * kheads + kvh) * hbytes;
                for (uint idx = tid; idx < TOTAL_CHUNKS8; idx += total_threads) {
                    const uint r = idx / ROW_CHUNKS8;
                    const uint c8 = idx % ROW_CHUNKS8;
                    const uint2 raw = reinterpret_cast<device const uint2*>(k_base + ulong(r) * kv_row_stride + pool)[c8];
                    const char4 lo = as_type<char4>(raw.x);
                    const char4 hi = as_type<char4>(raw.y);
                    threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(&shared_kv[r * HD_PAD + c8 * 8u]);
                    dst[0] = half4(lo);
                    dst[1] = half4(hi);
                }
            } else {
                for (uint idx = tid; idx < TOTAL_CHUNKS8; idx += total_threads) {
                    const uint r = idx / ROW_CHUNKS8;
                    const uint c8 = idx % ROW_CHUNKS8;
                    half4 h0 = half4(0.0h);
                    half4 h1 = half4(0.0h);
                    if (r < tile_len) {
                        const uint j = kt + r;
                        const uint phys = page_table[j / p.page_size];
                        const uint in_page = j % p.page_size;
                        const ulong kbyte = ulong(phys) * p.slot_bytes + ulong(p.k_offset)
                                          + ulong(in_page * kheads + kvh) * hbytes;
                        const uint2 raw = reinterpret_cast<device const uint2*>(pool + kbyte)[c8];
                        h0 = half4(as_type<char4>(raw.x));
                        h1 = half4(as_type<char4>(raw.y));
                    }
                    threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(&shared_kv[r * HD_PAD + c8 * 8u]);
                    dst[0] = h0;
                    dst[1] = h1;
                }
            }
        } else if (single_page) {
            const ulong k_base = page_slot + ulong(p.k_offset) + ulong(in_page0 * kheads + kvh) * hbytes;
            for (uint idx = tid; idx < TOTAL_VECS; idx += total_threads) {
                const uint r = idx / ROW_VECS;
                const uint vec_i = idx % ROW_VECS;
                *reinterpret_cast<threadgroup half4*>(&shared_kv[r * HD_PAD + vec_i * 4u]) =
                    kv_load_raw_half4<FMT>(pool, k_base + ulong(r) * kv_row_stride, vec_i);
            }
        } else {
            for (uint idx = tid; idx < TOTAL_VECS; idx += total_threads) {
                const uint r = idx / ROW_VECS;
                const uint vec_i = idx % ROW_VECS;
                half4 val = half4(0.0h);
                if (r < tile_len) {
                    const uint j = kt + r;
                    const uint phys = page_table[j / p.page_size];
                    const uint in_page = j % p.page_size;
                    const ulong kbyte = ulong(phys) * p.slot_bytes + ulong(p.k_offset)
                                      + ulong(in_page * kheads + kvh) * hbytes;
                    val = kv_load_raw_half4<FMT>(pool, kbyte, vec_i);
                }
                *reinterpret_cast<threadgroup half4*>(&shared_kv[r * HD_PAD + vec_i * 4u]) = val;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_matrix<float, 8, 8> S0 = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> S1 = simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint dt = 0u; dt < DT; ++dt) {
            simdgroup_half8x8 K0, K1;
            simdgroup_load(K0, shared_kv + d0 + dt * 8u, HD_PAD, ulong2(0, 0), true);
            simdgroup_load(K1, shared_kv + 8u * HD_PAD + d0 + dt * 8u, HD_PAD, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(S0, Qf[dt], K0, S0);
            simdgroup_multiply_accumulate(S1, Qf[dt], K1, S1);
        }

        float s[4] = {
            S0.thread_elements()[0],
            S0.thread_elements()[1],
            S1.thread_elements()[0],
            S1.thread_elements()[1]
        };

        if constexpr (DS == 2u) {
            if (dh == 1u) {
                const uint s_pair = (sg >> 1u) * 128u + lane;
                sbuf[s_pair + 0u] = s[0];
                sbuf[s_pair + 32u] = s[1];
                sbuf[s_pair + 64u] = s[2];
                sbuf[s_pair + 96u] = s[3];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if constexpr (FMT == KV_FMT_INT8) {
            constexpr uint ROW_CHUNKS8 = HEAD_DIM / 8u;
            constexpr uint TOTAL_CHUNKS8 = 16u * ROW_CHUNKS8;
            if (single_page) {
                const ulong v_base = page_slot + ulong(p.v_offset) + ulong(in_page0 * kheads + kvh) * hbytes;
                for (uint idx = tid; idx < TOTAL_CHUNKS8; idx += total_threads) {
                    const uint r = idx / ROW_CHUNKS8;
                    const uint c8 = idx % ROW_CHUNKS8;
                    const half vs_h = half(kv_scales_sh[16u + r]) * half(0.0078125h);
                    const uint2 raw = reinterpret_cast<device const uint2*>(pool + v_base + ulong(r) * kv_row_stride)[c8];
                    const char4 lo = as_type<char4>(raw.x);
                    const char4 hi = as_type<char4>(raw.y);
                    threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(&shared_kv[r * HD_PAD + c8 * 8u]);
                    dst[0] = half4(lo) * vs_h;
                    dst[1] = half4(hi) * vs_h;
                }
            } else {
                for (uint idx = tid; idx < TOTAL_CHUNKS8; idx += total_threads) {
                    const uint r = idx / ROW_CHUNKS8;
                    const uint c8 = idx % ROW_CHUNKS8;
                    half4 h0 = half4(0.0h);
                    half4 h1 = half4(0.0h);
                    if (r < tile_len) {
                        const uint j = kt + r;
                        const uint phys = page_table[j / p.page_size];
                        const uint in_page = j % p.page_size;
                        const ulong vbyte = ulong(phys) * p.slot_bytes + ulong(p.v_offset)
                                          + ulong(in_page * kheads + kvh) * hbytes;
                        const half vs_h = half(kv_scales_sh[16u + r]) * half(0.0078125h);
                        const uint2 raw = reinterpret_cast<device const uint2*>(pool + vbyte)[c8];
                        h0 = half4(as_type<char4>(raw.x)) * vs_h;
                        h1 = half4(as_type<char4>(raw.y)) * vs_h;
                    }
                    threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(&shared_kv[r * HD_PAD + c8 * 8u]);
                    dst[0] = h0;
                    dst[1] = h1;
                }
            }
        } else if (single_page) {
            const ulong v_base = page_slot + ulong(p.v_offset) + ulong(in_page0 * kheads + kvh) * hbytes;
            for (uint idx = tid; idx < TOTAL_VECS; idx += total_threads) {
                const uint r = idx / ROW_VECS;
                const uint vec_i = idx % ROW_VECS;
                *reinterpret_cast<threadgroup half4*>(&shared_kv[r * HD_PAD + vec_i * 4u]) =
                    kv_load_raw_half4<FMT>(pool, v_base + ulong(r) * kv_row_stride, vec_i);
            }
        } else {
            for (uint idx = tid; idx < TOTAL_VECS; idx += total_threads) {
                const uint r = idx / ROW_VECS;
                const uint vec_i = idx % ROW_VECS;
                half4 val = half4(0.0h);
                if (r < tile_len) {
                    const uint j = kt + r;
                    const uint phys = page_table[j / p.page_size];
                    const uint in_page = j % p.page_size;
                    const ulong vbyte = ulong(phys) * p.slot_bytes + ulong(p.v_offset)
                                      + ulong(in_page * kheads + kvh) * hbytes;
                    val = kv_load_raw_half4<FMT>(pool, vbyte, vec_i);
                }
                *reinterpret_cast<threadgroup half4*>(&shared_kv[r * HD_PAD + vec_i * 4u]) = val;
            }
        }

        float f = 0.0f;
        half2 p0_h2 = half2(0.0h);
        half2 p1_h2 = half2(0.0h);
        if (DS == 1u || dh == 0u) {
            if constexpr (DS == 2u) {
                const uint s_pair = (sg >> 1u) * 128u + lane;
                s[0] += sbuf[s_pair + 0u];
                s[1] += sbuf[s_pair + 32u];
                s[2] += sbuf[s_pair + 64u];
                s[3] += sbuf[s_pair + 96u];
            }
            float mx_ = -INFINITY;
            if (kt + 15u <= p.offset && kt + 16u <= k1 && row < R) {
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    const uint kr = (j >> 1u) * 8u + fn + (j & 1u);
                    const float sc = (FMT == KV_FMT_INT8) ? kv_scales_sh[kr] : p.scale;
                    s[j] *= sc;
                    mx_ = max(mx_, s[j]);
                }
            } else {
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    const uint kr = (j >> 1u) * 8u + fn + (j & 1u);
                    const uint key = kt + kr;
                    const float sc = (FMT == KV_FMT_INT8) ? kv_scales_sh[kr] : p.scale;
                    s[j] = (row < R && key <= kmax && key < k1) ? (s[j] * sc) : -INFINITY;
                    mx_ = max(mx_, s[j]);
                }
            }
            mx_ = max(mx_, simd_shuffle_xor(mx_, 1));
            mx_ = max(mx_, simd_shuffle_xor(mx_, 8));

            const float mn = max(m, mx_);
            f = (m == -INFINITY || mn == -INFINITY) ? 0.0f : exp(m - mn);
            float ps = 0.0f;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                s[j] = (s[j] == -INFINITY || mn == -INFINITY) ? 0.0f : exp(s[j] - mn);
                ps += s[j];
            }
            ps += simd_shuffle_xor(ps, 1);
            ps += simd_shuffle_xor(ps, 8);
            l = l * f + ps;
            m = mn;
            p0_h2 = half2(half(s[0]), half(s[1]));
            p1_h2 = half2(half(s[2]), half(s[3]));
            if constexpr (DS == 2u) {
                const uint s_pair = (sg >> 1u) * 128u + lane;
                sbuf[s_pair + 0u] = f;
                sbuf[s_pair + 32u] = as_type<float>(p0_h2);
                sbuf[s_pair + 64u] = as_type<float>(p1_h2);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if constexpr (DS == 2u) {
            if (dh == 1u) {
                const uint s_pair = (sg >> 1u) * 128u + lane;
                f = sbuf[s_pair + 0u];
                p0_h2 = as_type<half2>(sbuf[s_pair + 32u]);
                p1_h2 = as_type<half2>(sbuf[s_pair + 64u]);
            }
        }

        simdgroup_half8x8 P0, P1;
        reinterpret_cast<thread half2&>(P0.thread_elements()) = p0_h2;
        reinterpret_cast<thread half2&>(P1.thread_elements()) = p1_h2;

        #pragma unroll
        for (uint dt = 0u; dt < DT; ++dt) {
            Of[dt].thread_elements()[0] *= f;
            Of[dt].thread_elements()[1] *= f;
            simdgroup_half8x8 V0, V1;
            simdgroup_load(V0, shared_kv + d0 + dt * 8u, HD_PAD, ulong2(0, 0), false);
            simdgroup_load(V1, shared_kv + 8u * HD_PAD + d0 + dt * 8u, HD_PAD, ulong2(0, 0), false);
            simdgroup_multiply_accumulate(Of[dt], P0, V0, Of[dt]);
            simdgroup_multiply_accumulate(Of[dt], P1, V1, Of[dt]);
        }
        if (kt + 16u < k1) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (row >= R) {
        return;
    }

    if (p.splits == 1u) {
        if constexpr (DS == 2u) {
            if (dh == 0u && fn == 0u) {
                sbuf[(sg >> 1u) * 128u + fm] = (l > 0.0f) ? (1.0f / l) : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const float inv_l = (DS == 2u && dh == 1u)
            ? sbuf[(sg >> 1u) * 128u + fm]
            : ((l > 0.0f) ? (1.0f / l) : 0.0f);
        device float* orow = out
            + (ulong(qi) * ulong(qheads) + ulong(h)) * ulong(HEAD_DIM)
            + d0;
        #pragma unroll
        for (uint dt = 0u; dt < DT; ++dt) {
            orow[dt * 8u + fn + 0u] = Of[dt].thread_elements()[0] * inv_l;
            orow[dt * 8u + fn + 1u] = Of[dt].thread_elements()[1] * inv_l;
        }
    } else {
        const ulong pbase = (ulong(kvh) * ulong(p.splits) + ulong(split)) * ulong(rows_padded);
        device float* op = partial + (pbase + ulong(row)) * ulong(HEAD_DIM) + d0;
        #pragma unroll
        for (uint dt = 0u; dt < DT; ++dt) {
            op[dt * 8u + fn + 0u] = Of[dt].thread_elements()[0];
            op[dt * 8u + fn + 1u] = Of[dt].thread_elements()[1];
        }
        if (fn == 0u && dh == 0u) {
            const ulong mbase = (pbase + ulong(row)) * 2ul;
            meta[mbase + 0ul] = m;
            meta[mbase + 1ul] = l;
        }
    }
}

template <uint FMT, uint DS, uint DT>
inline void attention_multirow_paged_fixed(device const float* q,
                                           device const uchar* pool,
                                           device const uint* page_table,
                                           device float* partial,
                                           device float* meta,
                                           device float* out,
                                           constant PagedMultirowAttnParams& p,
                                           threadgroup float* shared_kv,
                                           threadgroup float* sbuf,
                                           uint kvh,
                                           uint rg,
                                           uint split,
                                           uint tid) {
    constexpr uint HEAD_DIM = DS * DT * 8u;
    constexpr uint D_SLICE = DT * 8u;
    constexpr uint ROW_VECS = HEAD_DIM / 4u;
    constexpr uint TOTAL_VECS = 16u * ROW_VECS;

    const uint qheads = p.qheads_qlen >> 16u;
    const uint q_len = p.qheads_qlen & 0xFFFFu;
    const uint kheads = p.kheads_headdim >> 16u;
    const uint rows_padded = p.rg_rowspadded & 0xFFFFu;
    const uint nsg = p.ds_nsg & 0xFFFFu;

    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const uint per_tg = nsg / DS;
    const uint rt = rg * per_tg + (sg / DS);
    const uint dh = sg % DS;
    const uint d0 = dh * D_SLICE;

    const uint gqa = qheads / kheads;
    const uint R = gqa * q_len;

    const uint fm = ((lane >> 4u) << 2u) + ((lane >> 1u) & 3u);
    const uint fn = (((lane >> 3u) & 1u) << 2u) + ((lane & 1u) << 1u);
    const uint row = rt * 8u + fm;
    const uint g = (row < R) ? (row / q_len) : 0u;
    const uint qi = (row < R) ? (row % q_len) : 0u;
    const uint h = kvh * gqa + g;
    const uint kmax = p.offset + qi;

    simdgroup_matrix<float, 8, 8> Qf[DT];
    simdgroup_matrix<float, 8, 8> Of[DT];
    #pragma unroll
    for (uint dt = 0u; dt < DT; ++dt) {
        Of[dt] = simdgroup_matrix<float, 8, 8>(0.0f);
        if (row < R) {
            device const float* qrow = q
                + (ulong(qi) * ulong(qheads) + ulong(h)) * ulong(HEAD_DIM)
                + d0 + dt * 8u;
            Qf[dt].thread_elements()[0] = qrow[fn];
            Qf[dt].thread_elements()[1] = qrow[fn + 1u];
        } else {
            Qf[dt] = simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    threadgroup float4* shared_kv4 = reinterpret_cast<threadgroup float4*>(shared_kv);
    const uint total_threads = nsg * 32u;
    const ulong hbytes = kv_head_bytes<FMT>(HEAD_DIM);

    const uint total_visible = p.offset + q_len;
    const uint k0 = split * p.chunk;
    const uint k1 = min(total_visible, k0 + p.chunk);

    float m = -INFINITY;
    float l = 0.0f;

    for (uint kt = k0; kt < k1; kt += 16u) {
        const uint tile_len = min(16u, k1 - kt);

        // Step A: cooperatively load K tile [16, HEAD_DIM] into shared_kv.
        for (uint idx = tid; idx < TOTAL_VECS; idx += total_threads) {
            const uint r = idx / ROW_VECS;
            const uint vec_i = idx % ROW_VECS;
            float4 val = float4(0.0f);
            if (r < tile_len) {
                const uint j = kt + r;
                const uint phys = page_table[j / p.page_size];
                const uint in_page = j % p.page_size;
                const ulong kbyte = ulong(phys) * p.slot_bytes + ulong(p.k_offset)
                                  + ulong(in_page * kheads + kvh) * hbytes;
                const float kscale = kv_load_scale<FMT>(
                    pool, p.slot_bytes, phys, p.k_scale_offset, in_page, kheads, kvh);
                val = kv_load_float4<FMT>(pool, kbyte, kscale, vec_i);
            }
            shared_kv4[idx] = val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Step B: compute S = Q @ K^T on 8x8 MMA units with unrolled register-resident Qf.
        simdgroup_matrix<float, 8, 8> S0 = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> S1 = simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint dt = 0u; dt < DT; ++dt) {
            simdgroup_matrix<float, 8, 8> K0, K1;
            simdgroup_load(K0, shared_kv + d0 + dt * 8u, HEAD_DIM, ulong2(0, 0), true);
            simdgroup_load(K1, shared_kv + 8u * HEAD_DIM + d0 + dt * 8u, HEAD_DIM, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(S0, Qf[dt], K0, S0);
            simdgroup_multiply_accumulate(S1, Qf[dt], K1, S1);
        }

        float s[4] = {
            S0.thread_elements()[0],
            S0.thread_elements()[1],
            S1.thread_elements()[0],
            S1.thread_elements()[1]
        };

        if constexpr (DS == 2u) {
            const uint s_mine = sg * 128u + lane;
            sbuf[s_mine + 0u] = s[0];
            sbuf[s_mine + 32u] = s[1];
            sbuf[s_mine + 64u] = s[2];
            sbuf[s_mine + 96u] = s[3];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Step C: reduce partial scores across d-slices, load V tile, and update online softmax.
        if constexpr (DS == 2u) {
            const uint s_other = (sg ^ 1u) * 128u + lane;
            s[0] += sbuf[s_other + 0u];
            s[1] += sbuf[s_other + 32u];
            s[2] += sbuf[s_other + 64u];
            s[3] += sbuf[s_other + 96u];
        }

        for (uint idx = tid; idx < TOTAL_VECS; idx += total_threads) {
            const uint r = idx / ROW_VECS;
            const uint vec_i = idx % ROW_VECS;
            float4 val = float4(0.0f);
            if (r < tile_len) {
                const uint j = kt + r;
                const uint phys = page_table[j / p.page_size];
                const uint in_page = j % p.page_size;
                const ulong vbyte = ulong(phys) * p.slot_bytes + ulong(p.v_offset)
                                  + ulong(in_page * kheads + kvh) * hbytes;
                const float vscale = kv_load_scale<FMT>(
                    pool, p.slot_bytes, phys, p.v_scale_offset, in_page, kheads, kvh);
                val = kv_load_float4<FMT>(pool, vbyte, vscale, vec_i);
            }
            shared_kv4[idx] = val;
        }

        float mx_ = -INFINITY;
        if (kt + 15u <= p.offset && kt + 16u <= k1 && row < R) {
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                s[j] *= p.scale;
                mx_ = max(mx_, s[j]);
            }
        } else {
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const uint key = kt + (j >> 1u) * 8u + fn + (j & 1u);
                s[j] = (row < R && key <= kmax && key < k1) ? (s[j] * p.scale) : -INFINITY;
                mx_ = max(mx_, s[j]);
            }
        }
        mx_ = max(mx_, simd_shuffle_xor(mx_, 1));
        mx_ = max(mx_, simd_shuffle_xor(mx_, 8));

        const float mn = max(m, mx_);
        const float f = (m == -INFINITY || mn == -INFINITY) ? 0.0f : exp(m - mn);
        float ps = 0.0f;
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            s[j] = (s[j] == -INFINITY || mn == -INFINITY) ? 0.0f : exp(s[j] - mn);
            ps += s[j];
        }
        ps += simd_shuffle_xor(ps, 1);
        ps += simd_shuffle_xor(ps, 8);
        l = l * f + ps;
        m = mn;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Step D: accumulate P @ V into unrolled register-resident Of.
        simdgroup_matrix<float, 8, 8> P0, P1;
        P0.thread_elements()[0] = s[0];
        P0.thread_elements()[1] = s[1];
        P1.thread_elements()[0] = s[2];
        P1.thread_elements()[1] = s[3];

        #pragma unroll
        for (uint dt = 0u; dt < DT; ++dt) {
            Of[dt].thread_elements()[0] *= f;
            Of[dt].thread_elements()[1] *= f;
            simdgroup_matrix<float, 8, 8> V0, V1;
            simdgroup_load(V0, shared_kv + d0 + dt * 8u, HEAD_DIM, ulong2(0, 0), false);
            simdgroup_load(V1, shared_kv + 8u * HEAD_DIM + d0 + dt * 8u, HEAD_DIM, ulong2(0, 0), false);
            simdgroup_multiply_accumulate(Of[dt], P0, V0, Of[dt]);
            simdgroup_multiply_accumulate(Of[dt], P1, V1, Of[dt]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row >= R) {
        return;
    }

    if (p.splits == 1u) {
        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        device float* orow = out
            + (ulong(qi) * ulong(qheads) + ulong(h)) * ulong(HEAD_DIM)
            + d0;
        #pragma unroll
        for (uint dt = 0u; dt < DT; ++dt) {
            orow[dt * 8u + fn + 0u] = Of[dt].thread_elements()[0] * inv_l;
            orow[dt * 8u + fn + 1u] = Of[dt].thread_elements()[1] * inv_l;
        }
    } else {
        const ulong pbase = (ulong(kvh) * ulong(p.splits) + ulong(split)) * ulong(rows_padded);
        device float* op = partial + (pbase + ulong(row)) * ulong(HEAD_DIM) + d0;
        #pragma unroll
        for (uint dt = 0u; dt < DT; ++dt) {
            op[dt * 8u + fn + 0u] = Of[dt].thread_elements()[0];
            op[dt * 8u + fn + 1u] = Of[dt].thread_elements()[1];
        }
        if (fn == 0u && dh == 0u) {
            const ulong mbase = (pbase + ulong(row)) * 2ul;
            meta[mbase + 0ul] = m;
            meta[mbase + 1ul] = l;
        }
    }
}

template <uint FMT, uint DS>
kernel void attention_multirow_paged(device const float* q [[buffer(0)]],
                                     device const uchar* pool [[buffer(1)]],
                                     device const uint* page_table [[buffer(2)]],
                                     device float* partial [[buffer(3)]],
                                     device float* meta [[buffer(4)]],
                                     device float* out [[buffer(5)]],
                                     constant PagedMultirowAttnParams& p [[buffer(6)]],
                                     uint2 group [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]]) {
    const uint qheads = p.qheads_qlen >> 16u;
    const uint q_len = p.qheads_qlen & 0xFFFFu;
    const uint kheads = p.kheads_headdim >> 16u;
    const uint head_dim = p.kheads_headdim & 0xFFFFu;
    const uint row_groups = p.rg_rowspadded >> 16u;
    const uint rows_padded = p.rg_rowspadded & 0xFFFFu;
    const uint nsg = p.ds_nsg & 0xFFFFu;

    const uint kvh = group.x / row_groups;
    const uint rg = group.x % row_groups;
    const uint split = group.y;
    if (kvh >= kheads || split >= p.splits) {
        return;
    }

    constexpr uint SMEM_KV_BYTES = (FMT == KV_FMT_FP32)
        ? (16u * MULTIROW_MAX_HEAD_DIM * sizeof(float))
        : (16u * (MULTIROW_MAX_HEAD_DIM + 8u) * sizeof(half));
    constexpr uint SMEM_SBUF_FLOATS = (DS > 1u)
        ? ((FMT == KV_FMT_FP32) ? (MULTIROW_MAX_SG * 128u) : ((MULTIROW_MAX_SG / 2u) * 128u))
        : 1u;
    alignas(16) threadgroup uchar shared_kv_raw[SMEM_KV_BYTES];
    threadgroup float sbuf[SMEM_SBUF_FLOATS];
    threadgroup float kv_scales_sh[(FMT == KV_FMT_INT8) ? 32u : 1u];

    const uint d_slice = head_dim / DS;
    const uint dt_count = d_slice / 8u;
    if constexpr (FMT != KV_FMT_FP32) {
        threadgroup half* shared_kv_h = reinterpret_cast<threadgroup half*>(shared_kv_raw);
        if (dt_count == 16u) {
            attention_multirow_paged_half_fixed<FMT, DS, 16u>(
                q, pool, page_table, partial, meta, out, p, shared_kv_h, sbuf, kv_scales_sh, kvh, rg, split, tid);
            return;
        }
        if constexpr (DS == 1u) {
            if (dt_count == 8u) {
                attention_multirow_paged_half_fixed<FMT, DS, 8u>(
                    q, pool, page_table, partial, meta, out, p, shared_kv_h, sbuf, kv_scales_sh, kvh, rg, split, tid);
                return;
            }
            if (dt_count == 4u) {
                attention_multirow_paged_half_fixed<FMT, DS, 4u>(
                    q, pool, page_table, partial, meta, out, p, shared_kv_h, sbuf, kv_scales_sh, kvh, rg, split, tid);
                return;
            }
        }
    } else {
        threadgroup float* shared_kv = reinterpret_cast<threadgroup float*>(shared_kv_raw);
        if (dt_count == 16u) {
            attention_multirow_paged_fixed<FMT, DS, 16u>(
                q, pool, page_table, partial, meta, out, p, shared_kv, sbuf, kvh, rg, split, tid);
            return;
        }
        if constexpr (DS == 1u) {
            if (dt_count == 8u) {
                attention_multirow_paged_fixed<FMT, DS, 8u>(
                    q, pool, page_table, partial, meta, out, p, shared_kv, sbuf, kvh, rg, split, tid);
                return;
            }
            if (dt_count == 4u) {
                attention_multirow_paged_fixed<FMT, DS, 4u>(
                    q, pool, page_table, partial, meta, out, p, shared_kv, sbuf, kvh, rg, split, tid);
                return;
            }
        }
    }
    threadgroup float* shared_kv = reinterpret_cast<threadgroup float*>(shared_kv_raw);

    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const uint per_tg = nsg / DS;
    const uint rt = rg * per_tg + (sg / DS);
    const uint dh = sg % DS;
    const uint d0 = dh * d_slice;

    const uint gqa = qheads / kheads;
    const uint R = gqa * q_len;

    // Apple 8x8 simdgroup_matrix fragment coordinates for `lane`.
    const uint fm = ((lane >> 4u) << 2u) + ((lane >> 1u) & 3u);
    const uint fn = (((lane >> 3u) & 1u) << 2u) + ((lane & 1u) << 1u);
    const uint row = rt * 8u + fm;
    const uint g = (row < R) ? (row / q_len) : 0u;
    const uint qi = (row < R) ? (row % q_len) : 0u;
    const uint h = kvh * gqa + g;
    const uint kmax = p.offset + qi;

    simdgroup_matrix<float, 8, 8> Qf[MULTIROW_MAX_DT];
    simdgroup_matrix<float, 8, 8> Of[MULTIROW_MAX_DT];
    for (uint dt = 0u; dt < MULTIROW_MAX_DT; ++dt) {
        Of[dt] = simdgroup_matrix<float, 8, 8>(0.0f);
        if (dt < dt_count && row < R) {
            device const float* qrow = q
                + (ulong(qi) * ulong(qheads) + ulong(h)) * ulong(head_dim)
                + d0 + dt * 8u;
            Qf[dt].thread_elements()[0] = qrow[fn];
            Qf[dt].thread_elements()[1] = qrow[fn + 1u];
        } else {
            Qf[dt] = simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    threadgroup float4* shared_kv4 = reinterpret_cast<threadgroup float4*>(shared_kv);

    const uint row_vecs = head_dim / 4u;
    const uint total_vecs = 16u * row_vecs;
    const uint total_threads = nsg * 32u;
    const ulong hbytes = kv_head_bytes<FMT>(head_dim);

    const uint total_visible = p.offset + q_len;
    const uint k0 = split * p.chunk;
    const uint k1 = min(total_visible, k0 + p.chunk);

    float m = -INFINITY;
    float l = 0.0f;

    for (uint kt = k0; kt < k1; kt += 16u) {
        const uint tile_len = min(16u, k1 - kt);

        // Step A: cooperatively load K tile [16, head_dim] into shared_kv.
        for (uint idx = tid; idx < total_vecs; idx += total_threads) {
            const uint r = idx / row_vecs;
            const uint vec_i = idx % row_vecs;
            float4 val = float4(0.0f);
            if (r < tile_len) {
                const uint j = kt + r;
                const uint phys = page_table[j / p.page_size];
                const uint in_page = j % p.page_size;
                const ulong kbyte = ulong(phys) * p.slot_bytes + ulong(p.k_offset)
                                  + ulong(in_page * kheads + kvh) * hbytes;
                const float kscale = kv_load_scale<FMT>(
                    pool, p.slot_bytes, phys, p.k_scale_offset, in_page, kheads, kvh);
                val = kv_load_float4<FMT>(pool, kbyte, kscale, vec_i);
            }
            shared_kv4[idx] = val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Step B: compute S = Q @ K^T on 8x8 MMA units.
        simdgroup_matrix<float, 8, 8> S0 = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> S1 = simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint dt = 0u; dt < dt_count; ++dt) {
            simdgroup_matrix<float, 8, 8> K0, K1;
            simdgroup_load(K0, shared_kv + d0 + dt * 8u, head_dim, ulong2(0, 0), true);
            simdgroup_load(K1, shared_kv + 8u * head_dim + d0 + dt * 8u, head_dim, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(S0, Qf[dt], K0, S0);
            simdgroup_multiply_accumulate(S1, Qf[dt], K1, S1);
        }
        if (DS > 1u) {
            threadgroup float* mine = sbuf + sg * 128u;
            simdgroup_store(S0, mine, 8u, ulong2(0, 0), false);
            simdgroup_store(S1, mine + 64u, 8u, ulong2(0, 0), false);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Step C: reduce partial scores across d-slices, update online softmax,
        // and simultaneously load V tile [16, head_dim] into shared_kv.
        float s[4] = {
            S0.thread_elements()[0],
            S0.thread_elements()[1],
            S1.thread_elements()[0],
            S1.thread_elements()[1]
        };
        if (DS > 1u) {
            const uint partner_base = (sg / DS) * DS;
            for (uint o = 1u; o < DS; ++o) {
                const uint partner = partner_base + ((dh + o) % DS);
                threadgroup float* th = sbuf + partner * 128u;
                s[0] += th[fm * 8u + fn];
                s[1] += th[fm * 8u + fn + 1u];
                s[2] += th[64u + fm * 8u + fn];
                s[3] += th[64u + fm * 8u + fn + 1u];
            }
        }

        for (uint idx = tid; idx < total_vecs; idx += total_threads) {
            const uint r = idx / row_vecs;
            const uint vec_i = idx % row_vecs;
            float4 val = float4(0.0f);
            if (r < tile_len) {
                const uint j = kt + r;
                const uint phys = page_table[j / p.page_size];
                const uint in_page = j % p.page_size;
                const ulong vbyte = ulong(phys) * p.slot_bytes + ulong(p.v_offset)
                                  + ulong(in_page * kheads + kvh) * hbytes;
                const float vscale = kv_load_scale<FMT>(
                    pool, p.slot_bytes, phys, p.v_scale_offset, in_page, kheads, kvh);
                val = kv_load_float4<FMT>(pool, vbyte, vscale, vec_i);
            }
            shared_kv4[idx] = val;
        }

        float mx_ = -INFINITY;
        for (uint j = 0u; j < 4u; ++j) {
            const uint key = kt + (j >> 1u) * 8u + fn + (j & 1u);
            s[j] = (row < R && key <= kmax && key < k1) ? (s[j] * p.scale) : -INFINITY;
            mx_ = max(mx_, s[j]);
        }
        mx_ = max(mx_, simd_shuffle_xor(mx_, 1));
        mx_ = max(mx_, simd_shuffle_xor(mx_, 8));

        const float mn = max(m, mx_);
        const float f = (m == -INFINITY || mn == -INFINITY) ? 0.0f : exp(m - mn);
        float ps = 0.0f;
        for (uint j = 0u; j < 4u; ++j) {
            s[j] = (s[j] == -INFINITY || mn == -INFINITY) ? 0.0f : exp(s[j] - mn);
            ps += s[j];
        }
        ps += simd_shuffle_xor(ps, 1);
        ps += simd_shuffle_xor(ps, 8);
        l = l * f + ps;
        m = mn;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Step D: accumulate P @ V into Of.
        simdgroup_matrix<float, 8, 8> P0, P1;
        P0.thread_elements()[0] = s[0];
        P0.thread_elements()[1] = s[1];
        P1.thread_elements()[0] = s[2];
        P1.thread_elements()[1] = s[3];

        for (uint dt = 0u; dt < dt_count; ++dt) {
            Of[dt].thread_elements()[0] *= f;
            Of[dt].thread_elements()[1] *= f;
            simdgroup_matrix<float, 8, 8> V0, V1;
            simdgroup_load(V0, shared_kv + d0 + dt * 8u, head_dim, ulong2(0, 0), false);
            simdgroup_load(V1, shared_kv + 8u * head_dim + d0 + dt * 8u, head_dim, ulong2(0, 0), false);
            simdgroup_multiply_accumulate(Of[dt], P0, V0, Of[dt]);
            simdgroup_multiply_accumulate(Of[dt], P1, V1, Of[dt]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row >= R) {
        return;
    }

    if (p.splits == 1u) {
        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        device float* orow = out
            + (ulong(qi) * ulong(qheads) + ulong(h)) * ulong(head_dim)
            + d0;
        for (uint dt = 0u; dt < dt_count; ++dt) {
            orow[dt * 8u + fn + 0u] = Of[dt].thread_elements()[0] * inv_l;
            orow[dt * 8u + fn + 1u] = Of[dt].thread_elements()[1] * inv_l;
        }
    } else {
        const ulong pbase = (ulong(kvh) * ulong(p.splits) + ulong(split)) * ulong(rows_padded);
        device float* op = partial + (pbase + ulong(row)) * ulong(head_dim) + d0;
        for (uint dt = 0u; dt < dt_count; ++dt) {
            op[dt * 8u + fn + 0u] = Of[dt].thread_elements()[0];
            op[dt * 8u + fn + 1u] = Of[dt].thread_elements()[1];
        }
        if (fn == 0u && dh == 0u) {
            const ulong mbase = (pbase + ulong(row)) * 2ul;
            meta[mbase + 0ul] = m;
            meta[mbase + 1ul] = l;
        }
    }
}

kernel void attention_multirow_combine_paged(device const float* partial [[buffer(0)]],
                                             device const float* meta [[buffer(1)]],
                                             device float* out [[buffer(2)]],
                                             constant PagedMultirowAttnParams& p [[buffer(3)]],
                                             uint2 group [[threadgroup_position_in_grid]],
                                             uint tid [[thread_index_in_threadgroup]]) {
    const uint qheads = p.qheads_qlen >> 16u;
    const uint q_len = p.qheads_qlen & 0xFFFFu;
    const uint kheads = p.kheads_headdim >> 16u;
    const uint head_dim = p.kheads_headdim & 0xFFFFu;
    const uint rows_padded = p.rg_rowspadded & 0xFFFFu;

    const uint row = group.x;
    const uint kvh = group.y;
    const uint d = tid;
    const uint gqa = qheads / kheads;
    const uint R = gqa * q_len;
    if (row >= R || kvh >= kheads || d >= head_dim) {
        return;
    }

    const uint g = row / q_len;
    const uint qi = row % q_len;
    const uint h = kvh * gqa + g;

    const ulong base_row = ulong(kvh) * ulong(p.splits) * ulong(rows_padded) + ulong(row);
    const ulong row_stride = ulong(rows_padded);

    float M = -INFINITY;
    for (uint s = 0u; s < p.splits; ++s) {
        const ulong midx = (base_row + ulong(s) * row_stride) * 2ul;
        M = max(M, meta[midx]);
    }

    float den = 0.0f;
    float num = 0.0f;
    if (M > -INFINITY) {
        for (uint s = 0u; s < p.splits; ++s) {
            const ulong srow = base_row + ulong(s) * row_stride;
            const float ms = meta[srow * 2ul];
            const float ls = meta[srow * 2ul + 1ul];
            if (ms > -INFINITY && ls > 0.0f) {
                const float w = exp(ms - M);
                den += w * ls;
                num += w * partial[srow * ulong(head_dim) + ulong(d)];
            }
        }
    }

    out[(ulong(qi) * ulong(qheads) + ulong(h)) * ulong(head_dim) + ulong(d)] =
        (den > 0.0f) ? (num / den) : 0.0f;
}

// ---------------------------------------------------------------------------
// Single-pass tiled MMA causal paged prefill attention
// ---------------------------------------------------------------------------
//
// Each threadgroup computes PREFILL_MMA_BQ = 32 consecutive query tokens for
// one query head `h` (sharing KV head `kvh = h / (qheads / kheads)`), walking
// causal KV blocks of PREFILL_MMA_BK = 32 tokens with Apple 8x8 half-operand
// / float32-accumulator simdgroup_matrix MMA and single-pass online softmax.
//
// Supports head_dim == 128 (DS = 1, 4 simdgroups = 128 threads) and
// head_dim == 256 (DS = 2, 8 simdgroups = 256 threads). Both keep
// PREFILL_MMA_DT = 16 tiles per simdgroup (Qf[16] half8x8 + Of[16] float8x8)
// to stay well within the Apple Silicon register budget without spilling.

constant constexpr uint PREFILL_MMA_BQ = 32u;
constant constexpr uint PREFILL_MMA_BK = 32u;
constant constexpr uint PREFILL_MMA_STRIDE = 264u; // 256 + 8 halfs padding (bank-conflict-free)
constant constexpr uint PREFILL_MMA_DT = 16u;      // 128 / 8 (DS=2 for hd=256, DS=1 for hd=128)
constant constexpr uint PREFILL_MMA_KTILES = 4u;   // BK / 8 = 4
constant constexpr uint PREFILL_MMA_MAX_SG = 8u;

template <uint FMT>
inline half4 kv_load_half4(device const uchar* pool,
                           ulong row_byte,
                           float scale,
                           uint vec_index) {
    return half4(kv_load_float4<FMT>(pool, row_byte, scale, vec_index));
}

template <uint FMT>
kernel void attention_prefill_mma_paged(device const float* q [[buffer(0)]],
                                        device const uchar* pool [[buffer(1)]],
                                        device const uint* page_table [[buffer(2)]],
                                        device float* out [[buffer(3)]],
                                        constant PagedAttnParams& p [[buffer(4)]],
                                        uint2 group [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]],
                                        uint sg [[simdgroup_index_in_threadgroup]],
                                        uint lane [[thread_index_in_simdgroup]]) {
    const uint num_q_blocks = (p.tokens + PREFILL_MMA_BQ - 1u) / PREFILL_MMA_BQ;
    if (group.x >= p.qheads || group.y >= num_q_blocks) {
        return;
    }

    // Schedule longest causal query blocks first to minimize wave-tail stragglers.
    const uint q_start = (num_q_blocks - 1u - group.y) * PREFILL_MMA_BQ;
    const uint ds = (p.head_dim > 128u) ? 2u : 1u;
    const uint rt_local = (ds == 2u) ? (sg >> 1u) : sg;
    const uint d0 = ((ds == 2u) ? (sg & 1u) : 0u) * 128u;
    const uint hd_pad = p.head_dim + 8u;

    // Apple 8x8 simdgroup_matrix fragment coordinates for `lane`.
    const uint fm = ((lane >> 4u) << 2u) + ((lane >> 1u) & 3u);
    const uint fn = (((lane >> 3u) & 1u) << 2u) + ((lane & 1u) << 1u);

    const uint qi = q_start + rt_local * 8u + fm;
    const uint k_end = p.offset + min(q_start + PREFILL_MMA_BQ, p.tokens);

    // Stage Q slice [8, 128] into half8x8 registers once per threadgroup.
    simdgroup_half8x8 Qf[PREFILL_MMA_DT];
    simdgroup_matrix<float, 8, 8> Of[PREFILL_MMA_DT];
    if (qi < p.tokens) {
        device const float* qrow = q
            + (ulong(qi) * ulong(p.qheads) + ulong(group.x)) * ulong(p.head_dim)
            + d0;
        for (uint dt = 0u; dt < PREFILL_MMA_DT; ++dt) {
            Of[dt] = simdgroup_matrix<float, 8, 8>(0.0f);
            float2 qpair = *reinterpret_cast<device const float2*>(qrow + dt * 8u + fn);
            reinterpret_cast<thread half2&>(Qf[dt].thread_elements()) = half2(qpair);
        }
    } else {
        for (uint dt = 0u; dt < PREFILL_MMA_DT; ++dt) {
            Of[dt] = simdgroup_matrix<float, 8, 8>(0.0f);
            Qf[dt] = simdgroup_half8x8(0.0h);
        }
    }

    // Shared staging buffer for K or V tile: [32, 264] half (16.5 KiB).
    // Cross-simdgroup score reduction buffer for DS == 2: [8, 8, 32] float (8 KiB).
    // Total = 24.5 KiB (< 32 KiB Apple Silicon limit).
    threadgroup half shared_kv[PREFILL_MMA_BK * PREFILL_MMA_STRIDE];
    threadgroup float sbuf[PREFILL_MMA_MAX_SG * 8u * 32u];
    threadgroup float kv_scales_sh[(FMT == KV_FMT_INT8) ? (2u * PREFILL_MMA_BK) : 1u];

    const uint kvh = group.x / (p.qheads / p.kheads);
    const uint row_vecs = p.head_dim >> 2u; // 64 (hd=256) or 32 (hd=128)
    const uint r_base = tid / row_vecs;     // 0..3
    const uint vec_i = tid % row_vecs;
    const ulong hbytes = kv_head_bytes<FMT>(p.head_dim);
    const ulong kv_row_stride = ulong(p.kheads) * hbytes;

    float m = -INFINITY;
    float l = 0.0f;

    for (uint kt = 0u; kt < k_end; kt += PREFILL_MMA_BK) {
        const uint tile_len = min(PREFILL_MMA_BK, k_end - kt);
        const uint in_page0 = kt % p.page_size;
        const bool single_page = (tile_len == PREFILL_MMA_BK) && (in_page0 + PREFILL_MMA_BK <= p.page_size);
        const ulong page_slot = single_page
            ? (ulong(page_table[kt / p.page_size]) * p.slot_bytes)
            : 0ul;

        if constexpr (FMT == KV_FMT_INT8) {
            if (tid < PREFILL_MMA_BK) {
                if (tid < tile_len) {
                    if (single_page) {
                        const uint ip = in_page0 + tid;
                        kv_scales_sh[tid] = kv_load_scale_slot<FMT>(
                            pool, page_slot, p.k_scale_offset, ip, p.kheads, kvh) * p.scale;
                        kv_scales_sh[PREFILL_MMA_BK + tid] = kv_load_scale_slot<FMT>(
                            pool, page_slot, p.v_scale_offset, ip, p.kheads, kvh);
                    } else {
                        const uint j = kt + tid;
                        const uint phys = page_table[j / p.page_size];
                        const uint ip = j % p.page_size;
                        kv_scales_sh[tid] = kv_load_scale<FMT>(
                            pool, p.slot_bytes, phys, p.k_scale_offset, ip, p.kheads, kvh) * p.scale;
                        kv_scales_sh[PREFILL_MMA_BK + tid] = kv_load_scale<FMT>(
                            pool, p.slot_bytes, phys, p.v_scale_offset, ip, p.kheads, kvh);
                    }
                } else {
                    kv_scales_sh[tid] = 0.0f;
                    kv_scales_sh[PREFILL_MMA_BK + tid] = 0.0f;
                }
            }
        }

        // Step A: cooperatively load K tile [32, head_dim] as coalesced half4.
        if (single_page) {
            const ulong k_base = page_slot + ulong(p.k_offset) + ulong(in_page0 * p.kheads + kvh) * hbytes;
            for (uint r = r_base; r < PREFILL_MMA_BK; r += 4u) {
                *reinterpret_cast<threadgroup half4*>(&shared_kv[r * hd_pad + vec_i * 4u]) =
                    kv_load_raw_half4<FMT>(pool, k_base + ulong(r) * kv_row_stride, vec_i);
            }
        } else {
            for (uint r = r_base; r < PREFILL_MMA_BK; r += 4u) {
                half4 val = half4(0.0h);
                if (r < tile_len) {
                    const uint j = kt + r;
                    const uint phys = page_table[j / p.page_size];
                    const uint in_page = j % p.page_size;
                    const ulong kbyte = ulong(phys) * p.slot_bytes + ulong(p.k_offset)
                                      + ulong(in_page * p.kheads + kvh) * hbytes;
                    val = kv_load_raw_half4<FMT>(pool, kbyte, vec_i);
                }
                *reinterpret_cast<threadgroup half4*>(&shared_kv[r * hd_pad + vec_i * 4u]) = val;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Step B: compute S[0..3] = Qf @ K^T via direct-lane-load half8x8 MMA.
        simdgroup_matrix<float, 8, 8> S[PREFILL_MMA_KTILES];
        for (uint kb = 0u; kb < PREFILL_MMA_KTILES; ++kb) {
            S[kb] = simdgroup_matrix<float, 8, 8>(0.0f);
        }
        for (uint dt = 0u; dt < PREFILL_MMA_DT; ++dt) {
            const uint k_col = d0 + dt * 8u + fm;
            simdgroup_half8x8 K_frag[PREFILL_MMA_KTILES];
            simdgroup_barrier(mem_flags::mem_none);
            for (uint kb = 0u; kb < PREFILL_MMA_KTILES; ++kb) {
                const uint k_row = kb * 8u + fn;
                reinterpret_cast<thread half2&>(K_frag[kb].thread_elements()) = half2(
                    shared_kv[k_row * hd_pad + k_col],
                    shared_kv[(k_row + 1u) * hd_pad + k_col]);
            }
            simdgroup_barrier(mem_flags::mem_none);
            for (uint kb = 0u; kb < PREFILL_MMA_KTILES; ++kb) {
                simdgroup_multiply_accumulate(S[kb], Qf[dt], K_frag[kb], S[kb]);
            }
        }

        float s[8];
        for (uint kb = 0u; kb < PREFILL_MMA_KTILES; ++kb) {
            s[kb * 2u + 0u] = S[kb].thread_elements()[0];
            s[kb * 2u + 1u] = S[kb].thread_elements()[1];
        }

        if (p.head_dim > 128u) {
            const uint s_mine = sg * 8u * 32u + lane;
            for (uint k = 0u; k < 8u; ++k) {
                sbuf[s_mine + k * 32u] = s[k];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Step C: reduce partial scores across d-slices, load V tile into
        // shared_kv, and update online softmax in float32.
        if (p.head_dim > 128u) {
            const uint s_other = (sg ^ 1u) * 8u * 32u + lane;
            for (uint k = 0u; k < 8u; ++k) {
                s[k] += sbuf[s_other + k * 32u];
            }
        }

        if (single_page) {
            const ulong v_base = page_slot + ulong(p.v_offset) + ulong(in_page0 * p.kheads + kvh) * hbytes;
            for (uint r = r_base; r < PREFILL_MMA_BK; r += 4u) {
                const float vscale = (FMT == KV_FMT_INT8) ? kv_scales_sh[PREFILL_MMA_BK + r] : 1.0f;
                *reinterpret_cast<threadgroup half4*>(&shared_kv[r * hd_pad + vec_i * 4u]) =
                    kv_load_half4<FMT>(pool, v_base + ulong(r) * kv_row_stride, vscale, vec_i);
            }
        } else {
            for (uint r = r_base; r < PREFILL_MMA_BK; r += 4u) {
                half4 val = half4(0.0h);
                if (r < tile_len) {
                    const uint j = kt + r;
                    const uint phys = page_table[j / p.page_size];
                    const uint in_page = j % p.page_size;
                    const ulong vbyte = ulong(phys) * p.slot_bytes + ulong(p.v_offset)
                                      + ulong(in_page * p.kheads + kvh) * hbytes;
                    const float vscale = (FMT == KV_FMT_INT8) ? kv_scales_sh[PREFILL_MMA_BK + r] : 1.0f;
                    val = kv_load_half4<FMT>(pool, vbyte, vscale, vec_i);
                }
                *reinterpret_cast<threadgroup half4*>(&shared_kv[r * hd_pad + vec_i * 4u]) = val;
            }
        }

        float mx_ = -INFINITY;
        if (kt + PREFILL_MMA_BK - 1u <= p.offset + q_start) {
            for (uint j = 0u; j < 8u; ++j) {
                const uint kr = (j >> 1u) * 8u + fn + (j & 1u);
                const float sc = (FMT == KV_FMT_INT8) ? kv_scales_sh[kr] : p.scale;
                s[j] *= sc;
                mx_ = max(mx_, s[j]);
            }
        } else {
            const uint kmax = p.offset + qi;
            for (uint j = 0u; j < 8u; ++j) {
                const uint kr = (j >> 1u) * 8u + fn + (j & 1u);
                const uint key = kt + kr;
                const float sc = (FMT == KV_FMT_INT8) ? kv_scales_sh[kr] : p.scale;
                s[j] = (qi < p.tokens && key <= kmax && key < k_end) ? (s[j] * sc) : -INFINITY;
                mx_ = max(mx_, s[j]);
            }
        }
        mx_ = max(mx_, simd_shuffle_xor(mx_, 1));
        mx_ = max(mx_, simd_shuffle_xor(mx_, 8));

        const float mn = max(m, mx_);
        const float f = (m == -INFINITY || mn == -INFINITY) ? 0.0f : exp(m - mn);
        float ps = 0.0f;
        for (uint j = 0u; j < 8u; ++j) {
            s[j] = (s[j] == -INFINITY || mn == -INFINITY) ? 0.0f : exp(s[j] - mn);
            ps += s[j];
        }
        ps += simd_shuffle_xor(ps, 1);
        ps += simd_shuffle_xor(ps, 8);
        l = l * f + ps;
        m = mn;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Step D: rescale Of and accumulate P @ V.
        simdgroup_half8x8 P[PREFILL_MMA_KTILES];
        for (uint kb = 0u; kb < PREFILL_MMA_KTILES; ++kb) {
            reinterpret_cast<thread half2&>(P[kb].thread_elements()) =
                half2(half(s[kb * 2u + 0u]), half(s[kb * 2u + 1u]));
        }

        for (uint dt = 0u; dt < PREFILL_MMA_DT; ++dt) {
            Of[dt].thread_elements()[0] *= f;
            Of[dt].thread_elements()[1] *= f;
            const uint v_col = d0 + dt * 8u + fn;
            simdgroup_half8x8 V_frag[PREFILL_MMA_KTILES];
            simdgroup_barrier(mem_flags::mem_none);
            for (uint kb = 0u; kb < PREFILL_MMA_KTILES; ++kb) {
                const uint v_row = kb * 8u + fm;
                reinterpret_cast<thread half2&>(V_frag[kb].thread_elements()) =
                    *reinterpret_cast<const threadgroup half2*>(
                        &shared_kv[v_row * hd_pad + v_col]);
            }
            simdgroup_barrier(mem_flags::mem_none);
            for (uint kb = 0u; kb < PREFILL_MMA_KTILES; ++kb) {
                simdgroup_multiply_accumulate(Of[dt], P[kb], V_frag[kb], Of[dt]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (qi >= p.tokens) {
        return;
    }

    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    device float* orow = out + (ulong(qi) * ulong(p.qheads) + ulong(group.x)) * ulong(p.head_dim) + d0;
    for (uint dt = 0u; dt < PREFILL_MMA_DT; ++dt) {
        float2 res = float2(Of[dt].thread_elements()[0], Of[dt].thread_elements()[1]) * inv_l;
        *reinterpret_cast<device float2*>(orow + dt * 8u + fn) = res;
    }
}

// Explicit template instantiations for all three KV formats.
using RopeKPagedFn = void(device const float*, device uchar*, device const uint*,
                          constant PagedKvWriteParams&, device const uint*, uint2, uint);
using MropeKPagedFn = void(device const float*, device const uint*, device const uchar*,
                           device uchar*, device const uint*, constant PagedKvWriteParams&,
                           uint2, uint);
using CacheWriteVPagedFn = void(device const float*, device uchar*, device const uint*,
                                constant PagedKvWriteParams&, uint2, uint);
using CacheWriteVPagedStridedFn = void(device const float*, device uchar*, device const uint*,
                                       constant PagedKvWriteStridedParams&, device const uint*,
                                       uint2, uint);
using AttnPagedFn = void(device const float*, device const uchar*, device const uint*,
                         device float*, constant PagedAttnParams&, uint2, uint2);
using AttnGqaPagedFn = void(device const float*, device const uchar*, device const uint*,
                            device float*, constant PagedAttnParams&, uint2, uint, uint, uint);
using AttnSplitPagedFn = void(device const float*, device const uchar*, device const uint*,
                              device float*, device float*, constant PagedAttnParams&,
                              uint2, uint2);
using AttnMultirowPagedFn = void(device const float*, device const uchar*, device const uint*,
                                 device float*, device float*, device float*,
                                 constant PagedMultirowAttnParams&, uint2, uint);
using AttnPrefillMmaPagedFn = void(device const float*, device const uchar*, device const uint*,
                                   device float*, constant PagedAttnParams&,
                                   uint2, uint, uint, uint);

template [[host_name("rope_k_paged_fp32")]] kernel RopeKPagedFn rope_k_paged<KV_FMT_FP32>;
template [[host_name("rope_k_paged_bf16")]] kernel RopeKPagedFn rope_k_paged<KV_FMT_BF16>;
template [[host_name("rope_k_paged_int8")]] kernel RopeKPagedFn rope_k_paged<KV_FMT_INT8>;

template [[host_name("mrope_k_paged_fp32")]] kernel MropeKPagedFn mrope_k_paged<KV_FMT_FP32>;
template [[host_name("mrope_k_paged_bf16")]] kernel MropeKPagedFn mrope_k_paged<KV_FMT_BF16>;
template [[host_name("mrope_k_paged_int8")]] kernel MropeKPagedFn mrope_k_paged<KV_FMT_INT8>;

template [[host_name("cache_write_v_paged_fp32")]] kernel CacheWriteVPagedFn cache_write_v_paged<KV_FMT_FP32>;
template [[host_name("cache_write_v_paged_bf16")]] kernel CacheWriteVPagedFn cache_write_v_paged<KV_FMT_BF16>;
template [[host_name("cache_write_v_paged_int8")]] kernel CacheWriteVPagedFn cache_write_v_paged<KV_FMT_INT8>;

template [[host_name("cache_write_v_paged_strided_fp32")]] kernel CacheWriteVPagedStridedFn cache_write_v_paged_strided<KV_FMT_FP32>;
template [[host_name("cache_write_v_paged_strided_bf16")]] kernel CacheWriteVPagedStridedFn cache_write_v_paged_strided<KV_FMT_BF16>;
template [[host_name("cache_write_v_paged_strided_int8")]] kernel CacheWriteVPagedStridedFn cache_write_v_paged_strided<KV_FMT_INT8>;

template [[host_name("attention_paged_fp32")]] kernel AttnPagedFn attention_paged<KV_FMT_FP32>;
template [[host_name("attention_paged_bf16")]] kernel AttnPagedFn attention_paged<KV_FMT_BF16>;
template [[host_name("attention_paged_int8")]] kernel AttnPagedFn attention_paged<KV_FMT_INT8>;

template [[host_name("attention_gqa_paged_fp32")]] kernel AttnGqaPagedFn attention_gqa_paged<KV_FMT_FP32>;
template [[host_name("attention_gqa_paged_bf16")]] kernel AttnGqaPagedFn attention_gqa_paged<KV_FMT_BF16>;
template [[host_name("attention_gqa_paged_int8")]] kernel AttnGqaPagedFn attention_gqa_paged<KV_FMT_INT8>;

template [[host_name("attention_split_online_paged_fp32")]] kernel AttnSplitPagedFn attention_split_online_paged<KV_FMT_FP32>;
template [[host_name("attention_split_online_paged_bf16")]] kernel AttnSplitPagedFn attention_split_online_paged<KV_FMT_BF16>;
template [[host_name("attention_split_online_paged_int8")]] kernel AttnSplitPagedFn attention_split_online_paged<KV_FMT_INT8>;

template [[host_name("attention_multirow_paged_ds1_fp32")]] kernel AttnMultirowPagedFn attention_multirow_paged<KV_FMT_FP32, 1u>;
template [[host_name("attention_multirow_paged_ds1_bf16")]] kernel AttnMultirowPagedFn attention_multirow_paged<KV_FMT_BF16, 1u>;
template [[host_name("attention_multirow_paged_ds1_int8")]] kernel AttnMultirowPagedFn attention_multirow_paged<KV_FMT_INT8, 1u>;

template [[host_name("attention_multirow_paged_ds2_fp32")]] kernel AttnMultirowPagedFn attention_multirow_paged<KV_FMT_FP32, 2u>;
template [[host_name("attention_multirow_paged_ds2_bf16")]] kernel AttnMultirowPagedFn attention_multirow_paged<KV_FMT_BF16, 2u>;
template [[host_name("attention_multirow_paged_ds2_int8")]] kernel AttnMultirowPagedFn attention_multirow_paged<KV_FMT_INT8, 2u>;

template [[host_name("attention_prefill_mma_paged_fp32")]] kernel AttnPrefillMmaPagedFn attention_prefill_mma_paged<KV_FMT_FP32>;
template [[host_name("attention_prefill_mma_paged_bf16")]] kernel AttnPrefillMmaPagedFn attention_prefill_mma_paged<KV_FMT_BF16>;
template [[host_name("attention_prefill_mma_paged_int8")]] kernel AttnPrefillMmaPagedFn attention_prefill_mma_paged<KV_FMT_INT8>;

// ---------------------------------------------------------------------------
// Equal-width best-first tree verification paged KV & attention kernels
// ---------------------------------------------------------------------------

constant constexpr uint PAGED_TREE_MAX_WIDTH = 16u;

struct PagedTreeKvWriteParams {
    ulong slot_bytes;
    uint data_offset;
    uint scale_offset;
    uint page_size;
    uint kheads;
    uint head_dim;
    uint tokens;
    uint token_base;
    uint rotary_dim;
    uint rotary_angle;
    float theta_base;
    uint depths[PAGED_TREE_MAX_WIDTH];
};

template <uint FMT>
kernel void rope_k_paged_tree(device const float* k [[buffer(0)]],
                              device uchar* pool [[buffer(1)]],
                              device const uint* page_table [[buffer(2)]],
                              constant PagedTreeKvWriteParams& p [[buffer(3)]],
                              uint2 group [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]]) {
    uint t = group.x;
    uint h = group.y;
    if (p.tokens > PAGED_TREE_MAX_WIDTH || t >= p.tokens || h >= p.kheads) {
        return;
    }
    device const float* src = k + (t * p.kheads + h) * p.head_dim;
    uint rot_half = p.rotary_dim / 2u;
    float pos = float(p.rotary_angle + p.depths[t]);
    float vals[PAGED_MAX_PER_LANE];
    float local_amax = 0.0f;

    for (uint idx = 0; idx < PAGED_MAX_PER_LANE; ++idx) {
        uint col = lane + idx * PAGED_LANES;
        float out_val = 0.0f;
        if (col < p.head_dim) {
            if (col < rot_half) {
                float freq = pos * pow(p.theta_base, -2.0f * float(col) / float(p.rotary_dim));
                float c = cos(freq);
                float s = sin(freq);
                out_val = src[col] * c - src[col + rot_half] * s;
            } else if (col < p.rotary_dim) {
                uint pair = col - rot_half;
                float freq = pos * pow(p.theta_base, -2.0f * float(pair) / float(p.rotary_dim));
                float c = cos(freq);
                float s = sin(freq);
                out_val = src[pair] * s + src[col] * c;
            } else {
                out_val = src[col];
            }
            local_amax = max(local_amax, fabs(out_val));
        }
        vals[idx] = out_val;
    }

    uint abs_pos = p.token_base + t;
    uint phys = page_table[abs_pos / p.page_size];
    uint in_page = abs_pos % p.page_size;
    kv_store_row<FMT>(
        pool, p.slot_bytes, phys, p.data_offset, p.scale_offset,
        in_page, p.kheads, p.head_dim, h, lane, vals, local_amax);
}

struct PagedTreeAttnParams {
    ulong slot_bytes;
    uint k_offset;
    uint k_scale_offset;
    uint v_offset;
    uint v_scale_offset;
    uint page_size;
    uint tokens;
    uint qheads;
    uint kheads;
    uint head_dim;
    uint offset;
    uint splits;
    uint chunk;
    float scale;
    uint _pad;
    uint anc_masks[PAGED_TREE_MAX_WIDTH];
};

template <uint FMT>
kernel void attention_paged_tree(device const float* q [[buffer(0)]],
                                 device const uchar* pool [[buffer(1)]],
                                 device const uint* page_table [[buffer(2)]],
                                 device float* out [[buffer(3)]],
                                 constant PagedTreeAttnParams& p [[buffer(4)]],
                                 uint2 group [[threadgroup_position_in_grid]],
                                 uint2 lane_pos [[thread_position_in_threadgroup]]) {
    uint t = group.x;
    uint h = group.y;
    uint lane = lane_pos.x;
    if (p.tokens == 0u || p.tokens > PAGED_TREE_MAX_WIDTH || t >= p.tokens || h >= p.qheads) {
        return;
    }
    uint repeat = p.qheads / p.kheads;
    uint kvh = h / repeat;
    uint visible = p.offset + p.tokens;
    uint mask = p.anc_masks[t];
    ulong hbytes = kv_head_bytes<FMT>(p.head_dim);

    device const float* qrow = q + ulong(t * p.qheads + h) * ulong(p.head_dim);
    device float* orow = out + ulong(t * p.qheads + h) * ulong(p.head_dim);

    const bool aligned_io =
        ((reinterpret_cast<ulong>(qrow) | reinterpret_cast<ulong>(orow)) & 15ul) == 0ul;
    if (aligned_io && p.head_dim == 256u && visible > 0u) {
        const device float4* qvec = reinterpret_cast<const device float4*>(qrow);
        const float4 q0 = qvec[lane];
        const float4 q1 = qvec[PAGED_LANES + lane];
        float4 acc0 = float4(0.0f);
        float4 acc1 = float4(0.0f);
        float running = -INFINITY;
        float denominator = 0.0f;

        uint page_idx = 0u;
        uint in_page = 0u;
        uint phys = (p.offset > 0u) ? page_table[0] : 0u;
        ulong slot_base = ulong(phys) * p.slot_bytes;
        uint j = 0u;

        // Unroll 4 KV tokens at a time across the unconditionally visible
        // committed prefix `j + 4 <= p.offset`. Here `logical_j == j` and
        // `in_page == logical_j % p.page_size`, matching `attention_paged`
        // bit-for-bit at full 4-wide vector throughput.
        while (j + 4u <= p.offset) {
            if (in_page + 4u <= p.page_size) {
                const ulong stride = ulong(p.kheads) * hbytes;
                const ulong base_elem = ulong(in_page * p.kheads + kvh) * hbytes;
                const ulong kb0 = slot_base + ulong(p.k_offset) + base_elem;
                const ulong vb0 = slot_base + ulong(p.v_offset) + base_elem;

                const float ks0 = kv_load_scale_slot<FMT>(pool, slot_base, p.k_scale_offset, in_page + 0u, p.kheads, kvh);
                const float ks1 = kv_load_scale_slot<FMT>(pool, slot_base, p.k_scale_offset, in_page + 1u, p.kheads, kvh);
                const float ks2 = kv_load_scale_slot<FMT>(pool, slot_base, p.k_scale_offset, in_page + 2u, p.kheads, kvh);
                const float ks3 = kv_load_scale_slot<FMT>(pool, slot_base, p.k_scale_offset, in_page + 3u, p.kheads, kvh);

                const float4 k0_0 = kv_load_float4<FMT>(pool, kb0, ks0, lane);
                const float4 k0_1 = kv_load_float4<FMT>(pool, kb0, ks0, PAGED_LANES + lane);
                const float4 k1_0 = kv_load_float4<FMT>(pool, kb0 + stride, ks1, lane);
                const float4 k1_1 = kv_load_float4<FMT>(pool, kb0 + stride, ks1, PAGED_LANES + lane);
                const float4 k2_0 = kv_load_float4<FMT>(pool, kb0 + 2ul * stride, ks2, lane);
                const float4 k2_1 = kv_load_float4<FMT>(pool, kb0 + 2ul * stride, ks2, PAGED_LANES + lane);
                const float4 k3_0 = kv_load_float4<FMT>(pool, kb0 + 3ul * stride, ks3, lane);
                const float4 k3_1 = kv_load_float4<FMT>(pool, kb0 + 3ul * stride, ks3, PAGED_LANES + lane);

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

                const float vs0 = kv_load_scale_slot<FMT>(pool, slot_base, p.v_scale_offset, in_page + 0u, p.kheads, kvh);
                const float vs1 = kv_load_scale_slot<FMT>(pool, slot_base, p.v_scale_offset, in_page + 1u, p.kheads, kvh);
                const float vs2 = kv_load_scale_slot<FMT>(pool, slot_base, p.v_scale_offset, in_page + 2u, p.kheads, kvh);
                const float vs3 = kv_load_scale_slot<FMT>(pool, slot_base, p.v_scale_offset, in_page + 3u, p.kheads, kvh);

                const float4 v0_0 = kv_load_float4<FMT>(pool, vb0, vs0, lane);
                const float4 v0_1 = kv_load_float4<FMT>(pool, vb0, vs0, PAGED_LANES + lane);
                const float4 v1_0 = kv_load_float4<FMT>(pool, vb0 + stride, vs1, lane);
                const float4 v1_1 = kv_load_float4<FMT>(pool, vb0 + stride, vs1, PAGED_LANES + lane);
                const float4 v2_0 = kv_load_float4<FMT>(pool, vb0 + 2ul * stride, vs2, lane);
                const float4 v2_1 = kv_load_float4<FMT>(pool, vb0 + 2ul * stride, vs2, PAGED_LANES + lane);
                const float4 v3_0 = kv_load_float4<FMT>(pool, vb0 + 3ul * stride, vs3, lane);
                const float4 v3_1 = kv_load_float4<FMT>(pool, vb0 + 3ul * stride, vs3, PAGED_LANES + lane);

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
                if (in_page == p.page_size && j < p.offset) {
                    in_page = 0u;
                    ++page_idx;
                    phys = page_table[page_idx];
                    slot_base = ulong(phys) * p.slot_bytes;
                }
                continue;
            }

            const ulong row_elem = ulong(in_page * p.kheads + kvh) * hbytes;
            const ulong kbyte = slot_base + ulong(p.k_offset) + row_elem;
            const ulong vbyte = slot_base + ulong(p.v_offset) + row_elem;
            const float kscale = kv_load_scale_slot<FMT>(
                pool, slot_base, p.k_scale_offset, in_page, p.kheads, kvh);
            const float vscale = kv_load_scale_slot<FMT>(
                pool, slot_base, p.v_scale_offset, in_page, p.kheads, kvh);

            const float4 k0 = kv_load_float4<FMT>(pool, kbyte, kscale, lane);
            const float4 k1 = kv_load_float4<FMT>(pool, kbyte, kscale, PAGED_LANES + lane);
            const float4 v0 = kv_load_float4<FMT>(pool, vbyte, vscale, lane);
            const float4 v1 = kv_load_float4<FMT>(pool, vbyte, vscale, PAGED_LANES + lane);

            float dot_part = 0.0f;
            dot_part = fma(q0.x, k0.x, dot_part);
            dot_part = fma(q0.y, k0.y, dot_part);
            dot_part = fma(q0.z, k0.z, dot_part);
            dot_part = fma(q0.w, k0.w, dot_part);
            dot_part = fma(q1.x, k1.x, dot_part);
            dot_part = fma(q1.y, k1.y, dot_part);
            dot_part = fma(q1.z, k1.z, dot_part);
            dot_part = fma(q1.w, k1.w, dot_part);

            const float score = simd_sum(dot_part) * p.scale;
            float weight;
            if (score > running) {
                const float factor = exp(running - score);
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
            if (in_page == p.page_size && j < p.offset) {
                in_page = 0u;
                ++page_idx;
                phys = page_table[page_idx];
                slot_base = ulong(phys) * p.slot_bytes;
            }
        }

        // Remaining `<= 3` prefix keys plus `<= 8` active tree keys: walk active
        // keys in logical sequence order using the exact same 4-wide / 1-wide
        // grouping rule (`(logical_j % page_size) + 4 <= page_size`) as
        // sequential `attention_paged` so main-spine and side-branch rows match
        // single-token decode bit-for-bit.
        uint rem_pos[3u + PAGED_TREE_MAX_WIDTH];
        uint rem_n = 0u;
        uint logical_j = j;
        for (; j < p.offset; ++j) {
            rem_pos[rem_n++] = j;
        }
        for (uint c = 0u; c < p.tokens; ++c) {
            if (((mask >> c) & 1u) != 0u) {
                rem_pos[rem_n++] = p.offset + c;
            }
        }

        uint idx = 0u;
        while (idx < rem_n) {
            if (idx + 4u <= rem_n
                && ((logical_j % p.page_size) + 4u <= p.page_size)) {
                const uint pos0 = rem_pos[idx + 0u];
                const uint pos1 = rem_pos[idx + 1u];
                const uint pos2 = rem_pos[idx + 2u];
                const uint pos3 = rem_pos[idx + 3u];

                const uint ip0 = pos0 % p.page_size;
                const uint ip1 = pos1 % p.page_size;
                const uint ip2 = pos2 % p.page_size;
                const uint ip3 = pos3 % p.page_size;

                const ulong s0 = ulong(page_table[pos0 / p.page_size]) * p.slot_bytes;
                const ulong s1 = ulong(page_table[pos1 / p.page_size]) * p.slot_bytes;
                const ulong s2 = ulong(page_table[pos2 / p.page_size]) * p.slot_bytes;
                const ulong s3 = ulong(page_table[pos3 / p.page_size]) * p.slot_bytes;

                const ulong e0 = ulong(ip0 * p.kheads + kvh) * hbytes;
                const ulong e1 = ulong(ip1 * p.kheads + kvh) * hbytes;
                const ulong e2 = ulong(ip2 * p.kheads + kvh) * hbytes;
                const ulong e3 = ulong(ip3 * p.kheads + kvh) * hbytes;

                const float ks0 = kv_load_scale_slot<FMT>(pool, s0, p.k_scale_offset, ip0, p.kheads, kvh);
                const float ks1 = kv_load_scale_slot<FMT>(pool, s1, p.k_scale_offset, ip1, p.kheads, kvh);
                const float ks2 = kv_load_scale_slot<FMT>(pool, s2, p.k_scale_offset, ip2, p.kheads, kvh);
                const float ks3 = kv_load_scale_slot<FMT>(pool, s3, p.k_scale_offset, ip3, p.kheads, kvh);

                const float4 k0_0 = kv_load_float4<FMT>(pool, s0 + ulong(p.k_offset) + e0, ks0, lane);
                const float4 k0_1 = kv_load_float4<FMT>(pool, s0 + ulong(p.k_offset) + e0, ks0, PAGED_LANES + lane);
                const float4 k1_0 = kv_load_float4<FMT>(pool, s1 + ulong(p.k_offset) + e1, ks1, lane);
                const float4 k1_1 = kv_load_float4<FMT>(pool, s1 + ulong(p.k_offset) + e1, ks1, PAGED_LANES + lane);
                const float4 k2_0 = kv_load_float4<FMT>(pool, s2 + ulong(p.k_offset) + e2, ks2, lane);
                const float4 k2_1 = kv_load_float4<FMT>(pool, s2 + ulong(p.k_offset) + e2, ks2, PAGED_LANES + lane);
                const float4 k3_0 = kv_load_float4<FMT>(pool, s3 + ulong(p.k_offset) + e3, ks3, lane);
                const float4 k3_1 = kv_load_float4<FMT>(pool, s3 + ulong(p.k_offset) + e3, ks3, PAGED_LANES + lane);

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

                const float vs0 = kv_load_scale_slot<FMT>(pool, s0, p.v_scale_offset, ip0, p.kheads, kvh);
                const float vs1 = kv_load_scale_slot<FMT>(pool, s1, p.v_scale_offset, ip1, p.kheads, kvh);
                const float vs2 = kv_load_scale_slot<FMT>(pool, s2, p.v_scale_offset, ip2, p.kheads, kvh);
                const float vs3 = kv_load_scale_slot<FMT>(pool, s3, p.v_scale_offset, ip3, p.kheads, kvh);

                const float4 v0_0 = kv_load_float4<FMT>(pool, s0 + ulong(p.v_offset) + e0, vs0, lane);
                const float4 v0_1 = kv_load_float4<FMT>(pool, s0 + ulong(p.v_offset) + e0, vs0, PAGED_LANES + lane);
                const float4 v1_0 = kv_load_float4<FMT>(pool, s1 + ulong(p.v_offset) + e1, vs1, lane);
                const float4 v1_1 = kv_load_float4<FMT>(pool, s1 + ulong(p.v_offset) + e1, vs1, PAGED_LANES + lane);
                const float4 v2_0 = kv_load_float4<FMT>(pool, s2 + ulong(p.v_offset) + e2, vs2, lane);
                const float4 v2_1 = kv_load_float4<FMT>(pool, s2 + ulong(p.v_offset) + e2, vs2, PAGED_LANES + lane);
                const float4 v3_0 = kv_load_float4<FMT>(pool, s3 + ulong(p.v_offset) + e3, vs3, lane);
                const float4 v3_1 = kv_load_float4<FMT>(pool, s3 + ulong(p.v_offset) + e3, vs3, PAGED_LANES + lane);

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

                idx += 4u;
                logical_j += 4u;
                continue;
            }

            const uint pos = rem_pos[idx];
            const uint r_phys = page_table[pos / p.page_size];
            const uint r_in = pos % p.page_size;
            const ulong r_slot = ulong(r_phys) * p.slot_bytes;
            const ulong row_elem = ulong(r_in * p.kheads + kvh) * hbytes;
            const ulong kbyte = r_slot + ulong(p.k_offset) + row_elem;
            const ulong vbyte = r_slot + ulong(p.v_offset) + row_elem;
            const float kscale = kv_load_scale<FMT>(
                pool, p.slot_bytes, r_phys, p.k_scale_offset, r_in, p.kheads, kvh);
            const float vscale = kv_load_scale<FMT>(
                pool, p.slot_bytes, r_phys, p.v_scale_offset, r_in, p.kheads, kvh);

            const float4 k0 = kv_load_float4<FMT>(pool, kbyte, kscale, lane);
            const float4 k1 = kv_load_float4<FMT>(pool, kbyte, kscale, PAGED_LANES + lane);
            const float4 v0 = kv_load_float4<FMT>(pool, vbyte, vscale, lane);
            const float4 v1 = kv_load_float4<FMT>(pool, vbyte, vscale, PAGED_LANES + lane);

            float dot_part = 0.0f;
            dot_part = fma(q0.x, k0.x, dot_part);
            dot_part = fma(q0.y, k0.y, dot_part);
            dot_part = fma(q0.z, k0.z, dot_part);
            dot_part = fma(q0.w, k0.w, dot_part);
            dot_part = fma(q1.x, k1.x, dot_part);
            dot_part = fma(q1.y, k1.y, dot_part);
            dot_part = fma(q1.z, k1.z, dot_part);
            dot_part = fma(q1.w, k1.w, dot_part);

            const float score = simd_sum(dot_part) * p.scale;
            float weight;
            if (score > running) {
                const float factor = exp(running - score);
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

            ++idx;
            ++logical_j;
        }

        const float inverse = denominator > 0.0f ? 1.0f / denominator : 0.0f;
        device float4* ovec = reinterpret_cast<device float4*>(orow);
        ovec[lane] = acc0 * inverse;
        ovec[PAGED_LANES + lane] = acc1 * inverse;
        return;
    }

    if (aligned_io && p.head_dim == 128u && visible > 0u) {
        const float4 q0 = reinterpret_cast<const device float4*>(qrow)[lane];
        float4 acc0 = float4(0.0f);
        float running = -INFINITY;
        float denominator = 0.0f;

        uint page_idx = 0u;
        uint in_page = 0u;
        uint phys = page_table[0];
        ulong slot_base = ulong(phys) * p.slot_bytes;

        for (uint j = 0u; j < visible; ++j) {
            const bool allowed = (j < p.offset) || (((mask >> (j - p.offset)) & 1u) != 0u);
            if (allowed) {
                const ulong row_elem = ulong(in_page * p.kheads + kvh) * hbytes;
                const ulong kbyte = slot_base + ulong(p.k_offset) + row_elem;
                const ulong vbyte = slot_base + ulong(p.v_offset) + row_elem;
                const float kscale = kv_load_scale<FMT>(
                    pool, p.slot_bytes, phys, p.k_scale_offset, in_page, p.kheads, kvh);
                const float vscale = kv_load_scale<FMT>(
                    pool, p.slot_bytes, phys, p.v_scale_offset, in_page, p.kheads, kvh);

                const float4 k0 = kv_load_float4<FMT>(pool, kbyte, kscale, lane);
                const float4 v0 = kv_load_float4<FMT>(pool, vbyte, vscale, lane);

                float dot_part = 0.0f;
                dot_part = fma(q0.x, k0.x, dot_part);
                dot_part = fma(q0.y, k0.y, dot_part);
                dot_part = fma(q0.z, k0.z, dot_part);
                dot_part = fma(q0.w, k0.w, dot_part);

                const float score = simd_sum(dot_part) * p.scale;
                float weight;
                if (score > running) {
                    const float factor = exp(running - score);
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

            if (j + 1u < visible) {
                ++in_page;
                if (in_page == p.page_size) {
                    in_page = 0u;
                    ++page_idx;
                    phys = page_table[page_idx];
                    slot_base = ulong(phys) * p.slot_bytes;
                }
            }
        }

        const float inverse = denominator > 0.0f ? 1.0f / denominator : 0.0f;
        reinterpret_cast<device float4*>(orow)[lane] = acc0 * inverse;
        return;
    }

    float qv[PAGED_MAX_PER_LANE];
    for (uint idx = 0; idx < PAGED_MAX_PER_LANE; ++idx) {
        uint col = lane + idx * PAGED_LANES;
        qv[idx] = (col < p.head_dim) ? qrow[col] : 0.0f;
    }

    float running_max = -INFINITY;
    for (uint j = 0; j < visible; ++j) {
        if (j >= p.offset && (((mask >> (j - p.offset)) & 1u) == 0u)) {
            continue;
        }
        uint phys = page_table[j / p.page_size];
        uint in_page = j % p.page_size;
        ulong kbyte = ulong(phys) * p.slot_bytes + ulong(p.k_offset)
                    + ulong(in_page * p.kheads + kvh) * hbytes;
        float kscale = kv_load_scale<FMT>(pool, p.slot_bytes, phys, p.k_scale_offset, in_page, p.kheads, kvh);
        float partial = 0.0f;
        for (uint idx = 0; idx < PAGED_MAX_PER_LANE; ++idx) {
            uint col = lane + idx * PAGED_LANES;
            if (col < p.head_dim) {
                partial = fma(qv[idx], kv_load_elem<FMT>(pool, kbyte, kscale, col), partial);
            }
        }
        float dot = simd_sum(partial);
        running_max = max(running_max, dot * p.scale);
    }

    float acc[PAGED_MAX_PER_LANE];
    for (uint idx = 0; idx < PAGED_MAX_PER_LANE; ++idx) {
        acc[idx] = 0.0f;
    }
    float denominator = 0.0f;
    for (uint j = 0; j < visible; ++j) {
        if (j >= p.offset && (((mask >> (j - p.offset)) & 1u) == 0u)) {
            continue;
        }
        uint phys = page_table[j / p.page_size];
        uint in_page = j % p.page_size;
        ulong kbyte = ulong(phys) * p.slot_bytes + ulong(p.k_offset)
                    + ulong(in_page * p.kheads + kvh) * hbytes;
        float kscale = kv_load_scale<FMT>(pool, p.slot_bytes, phys, p.k_scale_offset, in_page, p.kheads, kvh);
        float partial = 0.0f;
        for (uint idx = 0; idx < PAGED_MAX_PER_LANE; ++idx) {
            uint col = lane + idx * PAGED_LANES;
            if (col < p.head_dim) {
                partial = fma(qv[idx], kv_load_elem<FMT>(pool, kbyte, kscale, col), partial);
            }
        }
        float dot = simd_sum(partial);
        float weight = exp(dot * p.scale - running_max);
        denominator += weight;

        ulong vbyte = ulong(phys) * p.slot_bytes + ulong(p.v_offset)
                    + ulong(in_page * p.kheads + kvh) * hbytes;
        float vscale = kv_load_scale<FMT>(pool, p.slot_bytes, phys, p.v_scale_offset, in_page, p.kheads, kvh);
        for (uint idx = 0; idx < PAGED_MAX_PER_LANE; ++idx) {
            uint col = lane + idx * PAGED_LANES;
            if (col < p.head_dim) {
                acc[idx] = fma(weight, kv_load_elem<FMT>(pool, vbyte, vscale, col), acc[idx]);
            }
        }
    }

    float inverse = denominator > 0.0f ? 1.0f / denominator : 0.0f;
    for (uint idx = 0; idx < PAGED_MAX_PER_LANE; ++idx) {
        uint col = lane + idx * PAGED_LANES;
        if (col < p.head_dim) {
            orow[col] = acc[idx] * inverse;
        }
    }
}

struct PagedTreeMultirowAttnParams {
    ulong slot_bytes;
    uint k_offset;
    uint k_scale_offset;
    uint v_offset;
    uint v_scale_offset;
    uint page_size;
    uint qheads_qlen;
    uint kheads_headdim;
    uint offset;
    uint splits;
    uint chunk;
    uint rg_rowspadded;
    uint ds_nsg;
    float scale;
    uint _pad;
    uint anc_masks[PAGED_TREE_MAX_WIDTH];
};

template <uint FMT, uint DS, uint DT>
inline void attention_multirow_paged_tree_half_fixed(device const float* q,
                                                     device const uchar* pool,
                                                     device const uint* page_table,
                                                     device float* partial,
                                                     device float* meta,
                                                     device float* out,
                                                     const PagedTreeMultirowAttnParams p,
                                                     threadgroup half* shared_kv,
                                                     threadgroup float* sbuf,
                                                     threadgroup float* kv_scales_sh,
                                                     uint kvh,
                                                     uint rg,
                                                     uint split,
                                                     uint tid) {
    constexpr uint HEAD_DIM = DS * DT * 8u;
    constexpr uint HD_PAD = HEAD_DIM + 8u;
    constexpr uint D_SLICE = DT * 8u;
    constexpr uint ROW_VECS = HEAD_DIM / 4u;
    constexpr uint TOTAL_VECS = 16u * ROW_VECS;

    const uint qheads = p.qheads_qlen >> 16u;
    const uint q_len = p.qheads_qlen & 0xFFFFu;
    const uint kheads = p.kheads_headdim >> 16u;
    const uint rows_padded = p.rg_rowspadded & 0xFFFFu;
    const uint nsg = p.ds_nsg & 0xFFFFu;

    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const uint per_tg = nsg / DS;
    const uint rt = rg * per_tg + (sg / DS);
    const uint dh = sg % DS;
    const uint d0 = dh * D_SLICE;

    const uint gqa = qheads / kheads;
    const uint R = gqa * q_len;

    const uint fm = ((lane >> 4u) << 2u) + ((lane >> 1u) & 3u);
    const uint fn = (((lane >> 3u) & 1u) << 2u) + ((lane & 1u) << 1u);
    const uint row = rt * 8u + fm;
    const uint g = (row < R) ? (row / q_len) : 0u;
    const uint qi = (row < R) ? (row % q_len) : 0u;
    const uint h = kvh * gqa + g;
    const uint row_mask = (row < R) ? p.anc_masks[qi] : 0u;

    simdgroup_half8x8 Qf[DT];
    simdgroup_matrix<float, 8, 8> Of[DT];
    #pragma unroll
    for (uint dt = 0u; dt < DT; ++dt) {
        Of[dt] = simdgroup_matrix<float, 8, 8>(0.0f);
        if (row < R) {
            device const float* qrow = q
                + (ulong(qi) * ulong(qheads) + ulong(h)) * ulong(HEAD_DIM)
                + d0 + dt * 8u;
            float2 qpair = *reinterpret_cast<device const float2*>(qrow + fn);
            reinterpret_cast<thread half2&>(Qf[dt].thread_elements()) = half2(qpair);
        } else {
            Qf[dt] = simdgroup_half8x8(0.0h);
        }
    }

    const uint total_threads = nsg * 32u;
    const ulong hbytes = kv_head_bytes<FMT>(HEAD_DIM);
    const ulong kv_row_stride = ulong(kheads) * hbytes;

    const uint total_visible = p.offset + q_len;
    const uint k0 = split * p.chunk;
    const uint k1 = min(total_visible, k0 + p.chunk);

    float m = -INFINITY;
    float l = 0.0f;

    for (uint kt = k0; kt < k1; kt += 16u) {
        const uint tile_len = min(16u, k1 - kt);
        const uint in_page0 = kt % p.page_size;
        const bool single_page = (tile_len == 16u) && (in_page0 + 16u <= p.page_size);
        const ulong page_slot = single_page
            ? (ulong(page_table[kt / p.page_size]) * p.slot_bytes)
            : 0ul;

        if constexpr (FMT == KV_FMT_INT8) {
            if (tid < 32u) {
                const uint sr = tid & 15u;
                const bool is_v = (tid >= 16u);
                float sc = 0.0f;
                if (sr < tile_len) {
                    const uint sc_off = is_v ? p.v_scale_offset : p.k_scale_offset;
                    const float mult = is_v ? 128.0f : p.scale;
                    if (single_page) {
                        sc = kv_load_scale_slot<FMT>(
                            pool, page_slot, sc_off, in_page0 + sr, kheads, kvh) * mult;
                    } else {
                        const uint j = kt + sr;
                        const uint phys = page_table[j / p.page_size];
                        const uint ip = j % p.page_size;
                        sc = kv_load_scale<FMT>(
                            pool, p.slot_bytes, phys, sc_off, ip, kheads, kvh) * mult;
                    }
                }
                kv_scales_sh[tid] = sc;
            }
            constexpr uint ROW_CHUNKS8 = HEAD_DIM / 8u;
            constexpr uint TOTAL_CHUNKS8 = 16u * ROW_CHUNKS8;
            if (single_page) {
                const ulong k_base = page_slot + ulong(p.k_offset) + ulong(in_page0 * kheads + kvh) * hbytes;
                for (uint idx = tid; idx < TOTAL_CHUNKS8; idx += total_threads) {
                    const uint r = idx / ROW_CHUNKS8;
                    const uint c8 = idx % ROW_CHUNKS8;
                    const uint2 raw = reinterpret_cast<device const uint2*>(k_base + ulong(r) * kv_row_stride + pool)[c8];
                    const char4 lo = as_type<char4>(raw.x);
                    const char4 hi = as_type<char4>(raw.y);
                    threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(&shared_kv[r * HD_PAD + c8 * 8u]);
                    dst[0] = half4(lo);
                    dst[1] = half4(hi);
                }
            } else {
                for (uint idx = tid; idx < TOTAL_CHUNKS8; idx += total_threads) {
                    const uint r = idx / ROW_CHUNKS8;
                    const uint c8 = idx % ROW_CHUNKS8;
                    half4 h0 = half4(0.0h);
                    half4 h1 = half4(0.0h);
                    if (r < tile_len) {
                        const uint j = kt + r;
                        const uint phys = page_table[j / p.page_size];
                        const uint in_page = j % p.page_size;
                        const ulong kbyte = ulong(phys) * p.slot_bytes + ulong(p.k_offset)
                                          + ulong(in_page * kheads + kvh) * hbytes;
                        const uint2 raw = reinterpret_cast<device const uint2*>(pool + kbyte)[c8];
                        h0 = half4(as_type<char4>(raw.x));
                        h1 = half4(as_type<char4>(raw.y));
                    }
                    threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(&shared_kv[r * HD_PAD + c8 * 8u]);
                    dst[0] = h0;
                    dst[1] = h1;
                }
            }
        } else if (single_page) {
            const ulong k_base = page_slot + ulong(p.k_offset) + ulong(in_page0 * kheads + kvh) * hbytes;
            for (uint idx = tid; idx < TOTAL_VECS; idx += total_threads) {
                const uint r = idx / ROW_VECS;
                const uint vec_i = idx % ROW_VECS;
                *reinterpret_cast<threadgroup half4*>(&shared_kv[r * HD_PAD + vec_i * 4u]) =
                    kv_load_raw_half4<FMT>(pool, k_base + ulong(r) * kv_row_stride, vec_i);
            }
        } else {
            for (uint idx = tid; idx < TOTAL_VECS; idx += total_threads) {
                const uint r = idx / ROW_VECS;
                const uint vec_i = idx % ROW_VECS;
                half4 val = half4(0.0h);
                if (r < tile_len) {
                    const uint j = kt + r;
                    const uint phys = page_table[j / p.page_size];
                    const uint in_page = j % p.page_size;
                    const ulong kbyte = ulong(phys) * p.slot_bytes + ulong(p.k_offset)
                                      + ulong(in_page * kheads + kvh) * hbytes;
                    val = kv_load_raw_half4<FMT>(pool, kbyte, vec_i);
                }
                *reinterpret_cast<threadgroup half4*>(&shared_kv[r * HD_PAD + vec_i * 4u]) = val;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_matrix<float, 8, 8> S0 = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> S1 = simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint dt = 0u; dt < DT; ++dt) {
            simdgroup_half8x8 K0, K1;
            simdgroup_load(K0, shared_kv + d0 + dt * 8u, HD_PAD, ulong2(0, 0), true);
            simdgroup_load(K1, shared_kv + 8u * HD_PAD + d0 + dt * 8u, HD_PAD, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(S0, Qf[dt], K0, S0);
            simdgroup_multiply_accumulate(S1, Qf[dt], K1, S1);
        }

        float s[4] = {
            S0.thread_elements()[0],
            S0.thread_elements()[1],
            S1.thread_elements()[0],
            S1.thread_elements()[1]
        };

        if constexpr (DS == 2u) {
            if (dh == 1u) {
                const uint s_pair = (sg >> 1u) * 128u + lane;
                sbuf[s_pair + 0u] = s[0];
                sbuf[s_pair + 32u] = s[1];
                sbuf[s_pair + 64u] = s[2];
                sbuf[s_pair + 96u] = s[3];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if constexpr (FMT == KV_FMT_INT8) {
            constexpr uint ROW_CHUNKS8 = HEAD_DIM / 8u;
            constexpr uint TOTAL_CHUNKS8 = 16u * ROW_CHUNKS8;
            if (single_page) {
                const ulong v_base = page_slot + ulong(p.v_offset) + ulong(in_page0 * kheads + kvh) * hbytes;
                for (uint idx = tid; idx < TOTAL_CHUNKS8; idx += total_threads) {
                    const uint r = idx / ROW_CHUNKS8;
                    const uint c8 = idx % ROW_CHUNKS8;
                    const half vs_h = half(kv_scales_sh[16u + r]) * half(0.0078125h);
                    const uint2 raw = reinterpret_cast<device const uint2*>(pool + v_base + ulong(r) * kv_row_stride)[c8];
                    const char4 lo = as_type<char4>(raw.x);
                    const char4 hi = as_type<char4>(raw.y);
                    threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(&shared_kv[r * HD_PAD + c8 * 8u]);
                    dst[0] = half4(lo) * vs_h;
                    dst[1] = half4(hi) * vs_h;
                }
            } else {
                for (uint idx = tid; idx < TOTAL_CHUNKS8; idx += total_threads) {
                    const uint r = idx / ROW_CHUNKS8;
                    const uint c8 = idx % ROW_CHUNKS8;
                    half4 h0 = half4(0.0h);
                    half4 h1 = half4(0.0h);
                    if (r < tile_len) {
                        const uint j = kt + r;
                        const uint phys = page_table[j / p.page_size];
                        const uint in_page = j % p.page_size;
                        const ulong vbyte = ulong(phys) * p.slot_bytes + ulong(p.v_offset)
                                          + ulong(in_page * kheads + kvh) * hbytes;
                        const half vs_h = half(kv_scales_sh[16u + r]) * half(0.0078125h);
                        const uint2 raw = reinterpret_cast<device const uint2*>(pool + vbyte)[c8];
                        h0 = half4(as_type<char4>(raw.x)) * vs_h;
                        h1 = half4(as_type<char4>(raw.y)) * vs_h;
                    }
                    threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(&shared_kv[r * HD_PAD + c8 * 8u]);
                    dst[0] = h0;
                    dst[1] = h1;
                }
            }
        } else if (single_page) {
            const ulong v_base = page_slot + ulong(p.v_offset) + ulong(in_page0 * kheads + kvh) * hbytes;
            for (uint idx = tid; idx < TOTAL_VECS; idx += total_threads) {
                const uint r = idx / ROW_VECS;
                const uint vec_i = idx % ROW_VECS;
                *reinterpret_cast<threadgroup half4*>(&shared_kv[r * HD_PAD + vec_i * 4u]) =
                    kv_load_raw_half4<FMT>(pool, v_base + ulong(r) * kv_row_stride, vec_i);
            }
        } else {
            for (uint idx = tid; idx < TOTAL_VECS; idx += total_threads) {
                const uint r = idx / ROW_VECS;
                const uint vec_i = idx % ROW_VECS;
                half4 val = half4(0.0h);
                if (r < tile_len) {
                    const uint j = kt + r;
                    const uint phys = page_table[j / p.page_size];
                    const uint in_page = j % p.page_size;
                    const ulong vbyte = ulong(phys) * p.slot_bytes + ulong(p.v_offset)
                                      + ulong(in_page * kheads + kvh) * hbytes;
                    val = kv_load_raw_half4<FMT>(pool, vbyte, vec_i);
                }
                *reinterpret_cast<threadgroup half4*>(&shared_kv[r * HD_PAD + vec_i * 4u]) = val;
            }
        }

        float f = 0.0f;
        half2 p0_h2 = half2(0.0h);
        half2 p1_h2 = half2(0.0h);
        if (DS == 1u || dh == 0u) {
            if constexpr (DS == 2u) {
                const uint s_pair = (sg >> 1u) * 128u + lane;
                s[0] += sbuf[s_pair + 0u];
                s[1] += sbuf[s_pair + 32u];
                s[2] += sbuf[s_pair + 64u];
                s[3] += sbuf[s_pair + 96u];
            }
            float mx_ = -INFINITY;
            if (kt + 16u <= p.offset && kt + 16u <= k1 && row < R) {
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    const uint kr = (j >> 1u) * 8u + fn + (j & 1u);
                    const float sc = (FMT == KV_FMT_INT8) ? kv_scales_sh[kr] : p.scale;
                    s[j] *= sc;
                    mx_ = max(mx_, s[j]);
                }
            } else {
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    const uint kr = (j >> 1u) * 8u + fn + (j & 1u);
                    const uint key = kt + kr;
                    const bool allowed = (row < R) && (key < k1) && (
                        (key < p.offset) || (((row_mask >> (key - p.offset)) & 1u) != 0u)
                    );
                    const float sc = (FMT == KV_FMT_INT8) ? kv_scales_sh[kr] : p.scale;
                    s[j] = allowed ? (s[j] * sc) : -INFINITY;
                    mx_ = max(mx_, s[j]);
                }
            }
            mx_ = max(mx_, simd_shuffle_xor(mx_, 1));
            mx_ = max(mx_, simd_shuffle_xor(mx_, 8));

            const float mn = max(m, mx_);
            f = (m == -INFINITY || mn == -INFINITY) ? 0.0f : exp(m - mn);
            float ps = 0.0f;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                s[j] = (s[j] == -INFINITY || mn == -INFINITY) ? 0.0f : exp(s[j] - mn);
                ps += s[j];
            }
            ps += simd_shuffle_xor(ps, 1);
            ps += simd_shuffle_xor(ps, 8);
            l = l * f + ps;
            m = mn;
            p0_h2 = half2(half(s[0]), half(s[1]));
            p1_h2 = half2(half(s[2]), half(s[3]));
            if constexpr (DS == 2u) {
                const uint s_pair = (sg >> 1u) * 128u + lane;
                sbuf[s_pair + 0u] = f;
                sbuf[s_pair + 32u] = as_type<float>(p0_h2);
                sbuf[s_pair + 64u] = as_type<float>(p1_h2);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if constexpr (DS == 2u) {
            if (dh == 1u) {
                const uint s_pair = (sg >> 1u) * 128u + lane;
                f = sbuf[s_pair + 0u];
                p0_h2 = as_type<half2>(sbuf[s_pair + 32u]);
                p1_h2 = as_type<half2>(sbuf[s_pair + 64u]);
            }
        }

        simdgroup_half8x8 P0, P1;
        reinterpret_cast<thread half2&>(P0.thread_elements()) = p0_h2;
        reinterpret_cast<thread half2&>(P1.thread_elements()) = p1_h2;

        #pragma unroll
        for (uint dt = 0u; dt < DT; ++dt) {
            Of[dt].thread_elements()[0] *= f;
            Of[dt].thread_elements()[1] *= f;
            simdgroup_half8x8 V0, V1;
            simdgroup_load(V0, shared_kv + d0 + dt * 8u, HD_PAD, ulong2(0, 0), false);
            simdgroup_load(V1, shared_kv + 8u * HD_PAD + d0 + dt * 8u, HD_PAD, ulong2(0, 0), false);
            simdgroup_multiply_accumulate(Of[dt], P0, V0, Of[dt]);
            simdgroup_multiply_accumulate(Of[dt], P1, V1, Of[dt]);
        }
        if (kt + 16u < k1) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (row >= R) {
        return;
    }

    if (p.splits == 1u) {
        if constexpr (DS == 2u) {
            if (dh == 0u && fn == 0u) {
                sbuf[(sg >> 1u) * 128u + fm] = (l > 0.0f) ? (1.0f / l) : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const float inv_l = (DS == 2u && dh == 1u)
            ? sbuf[(sg >> 1u) * 128u + fm]
            : ((l > 0.0f) ? (1.0f / l) : 0.0f);
        device float* orow = out
            + (ulong(qi) * ulong(qheads) + ulong(h)) * ulong(HEAD_DIM)
            + d0;
        #pragma unroll
        for (uint dt = 0u; dt < DT; ++dt) {
            orow[dt * 8u + fn + 0u] = Of[dt].thread_elements()[0] * inv_l;
            orow[dt * 8u + fn + 1u] = Of[dt].thread_elements()[1] * inv_l;
        }
    } else {
        const ulong pbase = (ulong(kvh) * ulong(p.splits) + ulong(split)) * ulong(rows_padded);
        device float* op = partial + (pbase + ulong(row)) * ulong(HEAD_DIM) + d0;
        #pragma unroll
        for (uint dt = 0u; dt < DT; ++dt) {
            op[dt * 8u + fn + 0u] = Of[dt].thread_elements()[0];
            op[dt * 8u + fn + 1u] = Of[dt].thread_elements()[1];
        }
        if (fn == 0u && dh == 0u) {
            const ulong mbase = (pbase + ulong(row)) * 2ul;
            meta[mbase + 0ul] = m;
            meta[mbase + 1ul] = l;
        }
    }
}

template <uint FMT, uint DS, uint DT>
inline void attention_multirow_paged_tree_fixed(device const float* q,
                                                device const uchar* pool,
                                                device const uint* page_table,
                                                device float* partial,
                                                device float* meta,
                                                device float* out,
                                                const PagedTreeMultirowAttnParams p,
                                                threadgroup float* shared_kv,
                                                threadgroup float* sbuf,
                                                uint kvh,
                                                uint rg,
                                                uint split,
                                                uint tid) {
    constexpr uint HEAD_DIM = DS * DT * 8u;
    constexpr uint D_SLICE = DT * 8u;
    constexpr uint ROW_VECS = HEAD_DIM / 4u;
    constexpr uint TOTAL_VECS = 16u * ROW_VECS;

    const uint qheads = p.qheads_qlen >> 16u;
    const uint q_len = p.qheads_qlen & 0xFFFFu;
    const uint kheads = p.kheads_headdim >> 16u;
    const uint rows_padded = p.rg_rowspadded & 0xFFFFu;
    const uint nsg = p.ds_nsg & 0xFFFFu;

    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const uint per_tg = nsg / DS;
    const uint rt = rg * per_tg + (sg / DS);
    const uint dh = sg % DS;
    const uint d0 = dh * D_SLICE;

    const uint gqa = qheads / kheads;
    const uint R = gqa * q_len;

    const uint fm = ((lane >> 4u) << 2u) + ((lane >> 1u) & 3u);
    const uint fn = (((lane >> 3u) & 1u) << 2u) + ((lane & 1u) << 1u);
    const uint row = rt * 8u + fm;
    const uint g = (row < R) ? (row / q_len) : 0u;
    const uint qi = (row < R) ? (row % q_len) : 0u;
    const uint h = kvh * gqa + g;
    const uint row_mask = (row < R) ? p.anc_masks[qi] : 0u;

    simdgroup_matrix<float, 8, 8> Qf[DT];
    simdgroup_matrix<float, 8, 8> Of[DT];
    #pragma unroll
    for (uint dt = 0u; dt < DT; ++dt) {
        Of[dt] = simdgroup_matrix<float, 8, 8>(0.0f);
        if (row < R) {
            device const float* qrow = q
                + (ulong(qi) * ulong(qheads) + ulong(h)) * ulong(HEAD_DIM)
                + d0 + dt * 8u;
            Qf[dt].thread_elements()[0] = qrow[fn];
            Qf[dt].thread_elements()[1] = qrow[fn + 1u];
        } else {
            Qf[dt] = simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    threadgroup float4* shared_kv4 = reinterpret_cast<threadgroup float4*>(shared_kv);
    const uint total_threads = nsg * 32u;
    const ulong hbytes = kv_head_bytes<FMT>(HEAD_DIM);

    const uint total_visible = p.offset + q_len;
    const uint k0 = split * p.chunk;
    const uint k1 = min(total_visible, k0 + p.chunk);

    float m = -INFINITY;
    float l = 0.0f;

    for (uint kt = k0; kt < k1; kt += 16u) {
        const uint tile_len = min(16u, k1 - kt);

        for (uint idx = tid; idx < TOTAL_VECS; idx += total_threads) {
            const uint r = idx / ROW_VECS;
            const uint vec_i = idx % ROW_VECS;
            float4 val = float4(0.0f);
            if (r < tile_len) {
                const uint j = kt + r;
                const uint phys = page_table[j / p.page_size];
                const uint in_page = j % p.page_size;
                const ulong kbyte = ulong(phys) * p.slot_bytes + ulong(p.k_offset)
                                  + ulong(in_page * kheads + kvh) * hbytes;
                const float kscale = kv_load_scale<FMT>(
                    pool, p.slot_bytes, phys, p.k_scale_offset, in_page, kheads, kvh);
                val = kv_load_float4<FMT>(pool, kbyte, kscale, vec_i);
            }
            shared_kv4[idx] = val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_matrix<float, 8, 8> S0 = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> S1 = simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint dt = 0u; dt < DT; ++dt) {
            simdgroup_matrix<float, 8, 8> K0, K1;
            simdgroup_load(K0, shared_kv + d0 + dt * 8u, HEAD_DIM, ulong2(0, 0), true);
            simdgroup_load(K1, shared_kv + 8u * HEAD_DIM + d0 + dt * 8u, HEAD_DIM, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(S0, Qf[dt], K0, S0);
            simdgroup_multiply_accumulate(S1, Qf[dt], K1, S1);
        }

        float s[4] = {
            S0.thread_elements()[0],
            S0.thread_elements()[1],
            S1.thread_elements()[0],
            S1.thread_elements()[1]
        };

        if constexpr (DS == 2u) {
            const uint s_mine = sg * 128u + lane;
            sbuf[s_mine + 0u] = s[0];
            sbuf[s_mine + 32u] = s[1];
            sbuf[s_mine + 64u] = s[2];
            sbuf[s_mine + 96u] = s[3];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if constexpr (DS == 2u) {
            const uint s_other = (sg ^ 1u) * 128u + lane;
            s[0] += sbuf[s_other + 0u];
            s[1] += sbuf[s_other + 32u];
            s[2] += sbuf[s_other + 64u];
            s[3] += sbuf[s_other + 96u];
        }

        for (uint idx = tid; idx < TOTAL_VECS; idx += total_threads) {
            const uint r = idx / ROW_VECS;
            const uint vec_i = idx % ROW_VECS;
            float4 val = float4(0.0f);
            if (r < tile_len) {
                const uint j = kt + r;
                const uint phys = page_table[j / p.page_size];
                const uint in_page = j % p.page_size;
                const ulong vbyte = ulong(phys) * p.slot_bytes + ulong(p.v_offset)
                                  + ulong(in_page * kheads + kvh) * hbytes;
                const float vscale = kv_load_scale<FMT>(
                    pool, p.slot_bytes, phys, p.v_scale_offset, in_page, kheads, kvh);
                val = kv_load_float4<FMT>(pool, vbyte, vscale, vec_i);
            }
            shared_kv4[idx] = val;
        }

        float mx_ = -INFINITY;
        if (kt + 16u <= p.offset && kt + 16u <= k1 && row < R) {
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                s[j] *= p.scale;
                mx_ = max(mx_, s[j]);
            }
        } else {
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const uint key = kt + (j >> 1u) * 8u + fn + (j & 1u);
                const bool allowed = (row < R) && (key < k1) && (
                    (key < p.offset) || (((row_mask >> (key - p.offset)) & 1u) != 0u)
                );
                s[j] = allowed ? (s[j] * p.scale) : -INFINITY;
                mx_ = max(mx_, s[j]);
            }
        }
        mx_ = max(mx_, simd_shuffle_xor(mx_, 1));
        mx_ = max(mx_, simd_shuffle_xor(mx_, 8));

        const float mn = max(m, mx_);
        const float f = (m == -INFINITY || mn == -INFINITY) ? 0.0f : exp(m - mn);
        float ps = 0.0f;
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            s[j] = (s[j] == -INFINITY || mn == -INFINITY) ? 0.0f : exp(s[j] - mn);
            ps += s[j];
        }
        ps += simd_shuffle_xor(ps, 1);
        ps += simd_shuffle_xor(ps, 8);
        l = l * f + ps;
        m = mn;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_matrix<float, 8, 8> P0, P1;
        P0.thread_elements()[0] = s[0];
        P0.thread_elements()[1] = s[1];
        P1.thread_elements()[0] = s[2];
        P1.thread_elements()[1] = s[3];

        #pragma unroll
        for (uint dt = 0u; dt < DT; ++dt) {
            Of[dt].thread_elements()[0] *= f;
            Of[dt].thread_elements()[1] *= f;
            simdgroup_matrix<float, 8, 8> V0, V1;
            simdgroup_load(V0, shared_kv + d0 + dt * 8u, HEAD_DIM, ulong2(0, 0), false);
            simdgroup_load(V1, shared_kv + 8u * HEAD_DIM + d0 + dt * 8u, HEAD_DIM, ulong2(0, 0), false);
            simdgroup_multiply_accumulate(Of[dt], P0, V0, Of[dt]);
            simdgroup_multiply_accumulate(Of[dt], P1, V1, Of[dt]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row >= R) {
        return;
    }

    if (p.splits == 1u) {
        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        device float* orow = out
            + (ulong(qi) * ulong(qheads) + ulong(h)) * ulong(HEAD_DIM)
            + d0;
        #pragma unroll
        for (uint dt = 0u; dt < DT; ++dt) {
            orow[dt * 8u + fn + 0u] = Of[dt].thread_elements()[0] * inv_l;
            orow[dt * 8u + fn + 1u] = Of[dt].thread_elements()[1] * inv_l;
        }
    } else {
        const ulong pbase = (ulong(kvh) * ulong(p.splits) + ulong(split)) * ulong(rows_padded);
        device float* op = partial + (pbase + ulong(row)) * ulong(HEAD_DIM) + d0;
        #pragma unroll
        for (uint dt = 0u; dt < DT; ++dt) {
            op[dt * 8u + fn + 0u] = Of[dt].thread_elements()[0];
            op[dt * 8u + fn + 1u] = Of[dt].thread_elements()[1];
        }
        if (fn == 0u && dh == 0u) {
            const ulong mbase = (pbase + ulong(row)) * 2ul;
            meta[mbase + 0ul] = m;
            meta[mbase + 1ul] = l;
        }
    }
}

template <uint FMT, uint DS>
kernel void attention_multirow_paged_tree(device const float* q [[buffer(0)]],
                                          device const uchar* pool [[buffer(1)]],
                                          device const uint* page_table [[buffer(2)]],
                                          device float* partial [[buffer(3)]],
                                          device float* meta [[buffer(4)]],
                                          device float* out [[buffer(5)]],
                                          constant PagedTreeMultirowAttnParams& p [[buffer(6)]],
                                          uint2 group [[threadgroup_position_in_grid]],
                                          uint tid [[thread_index_in_threadgroup]]) {
    const uint qheads = p.qheads_qlen >> 16u;
    const uint q_len = p.qheads_qlen & 0xFFFFu;
    const uint kheads = p.kheads_headdim >> 16u;
    const uint head_dim = p.kheads_headdim & 0xFFFFu;
    const uint row_groups = p.rg_rowspadded >> 16u;
    const uint rows_padded = p.rg_rowspadded & 0xFFFFu;
    const uint nsg = p.ds_nsg & 0xFFFFu;

    const uint kvh = group.x / row_groups;
    const uint rg = group.x % row_groups;
    const uint split = group.y;
    if (q_len == 0u || q_len > PAGED_TREE_MAX_WIDTH || kvh >= kheads || split >= p.splits) {
        return;
    }

    constexpr uint SMEM_KV_BYTES = (FMT == KV_FMT_FP32)
        ? (16u * MULTIROW_MAX_HEAD_DIM * sizeof(float))
        : (16u * (MULTIROW_MAX_HEAD_DIM + 8u) * sizeof(half));
    constexpr uint SMEM_SBUF_FLOATS = (DS > 1u)
        ? ((FMT == KV_FMT_FP32) ? (MULTIROW_MAX_SG * 128u) : ((MULTIROW_MAX_SG / 2u) * 128u))
        : 1u;
    alignas(16) threadgroup uchar shared_kv_raw[SMEM_KV_BYTES];
    threadgroup float sbuf[SMEM_SBUF_FLOATS];
    threadgroup float kv_scales_sh[(FMT == KV_FMT_INT8) ? 32u : 1u];

    const uint d_slice = head_dim / DS;
    const uint dt_count = d_slice / 8u;
    if constexpr (FMT != KV_FMT_FP32) {
        threadgroup half* shared_kv_h = reinterpret_cast<threadgroup half*>(shared_kv_raw);
        if (dt_count == 16u) {
            attention_multirow_paged_tree_half_fixed<FMT, DS, 16u>(
                q, pool, page_table, partial, meta, out, p, shared_kv_h, sbuf, kv_scales_sh, kvh, rg, split, tid);
            return;
        }
        if constexpr (DS == 1u) {
            if (dt_count == 8u) {
                attention_multirow_paged_tree_half_fixed<FMT, DS, 8u>(
                    q, pool, page_table, partial, meta, out, p, shared_kv_h, sbuf, kv_scales_sh, kvh, rg, split, tid);
                return;
            }
            if (dt_count == 4u) {
                attention_multirow_paged_tree_half_fixed<FMT, DS, 4u>(
                    q, pool, page_table, partial, meta, out, p, shared_kv_h, sbuf, kv_scales_sh, kvh, rg, split, tid);
                return;
            }
        }
    } else {
        threadgroup float* shared_kv = reinterpret_cast<threadgroup float*>(shared_kv_raw);
        if (dt_count == 16u) {
            attention_multirow_paged_tree_fixed<FMT, DS, 16u>(
                q, pool, page_table, partial, meta, out, p, shared_kv, sbuf, kvh, rg, split, tid);
            return;
        }
        if constexpr (DS == 1u) {
            if (dt_count == 8u) {
                attention_multirow_paged_tree_fixed<FMT, DS, 8u>(
                    q, pool, page_table, partial, meta, out, p, shared_kv, sbuf, kvh, rg, split, tid);
                return;
            }
            if (dt_count == 4u) {
                attention_multirow_paged_tree_fixed<FMT, DS, 4u>(
                    q, pool, page_table, partial, meta, out, p, shared_kv, sbuf, kvh, rg, split, tid);
                return;
            }
        }
    }
    threadgroup float* shared_kv = reinterpret_cast<threadgroup float*>(shared_kv_raw);

    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const uint per_tg = nsg / DS;
    const uint rt = rg * per_tg + (sg / DS);
    const uint dh = sg % DS;
    const uint d0 = dh * d_slice;

    const uint gqa = qheads / kheads;
    const uint R = gqa * q_len;

    const uint fm = ((lane >> 4u) << 2u) + ((lane >> 1u) & 3u);
    const uint fn = (((lane >> 3u) & 1u) << 2u) + ((lane & 1u) << 1u);
    const uint row = rt * 8u + fm;
    const uint g = (row < R) ? (row / q_len) : 0u;
    const uint qi = (row < R) ? (row % q_len) : 0u;
    const uint h = kvh * gqa + g;
    const uint row_mask = (row < R) ? p.anc_masks[qi] : 0u;

    simdgroup_matrix<float, 8, 8> Qf[MULTIROW_MAX_DT];
    simdgroup_matrix<float, 8, 8> Of[MULTIROW_MAX_DT];
    for (uint dt = 0u; dt < MULTIROW_MAX_DT; ++dt) {
        Of[dt] = simdgroup_matrix<float, 8, 8>(0.0f);
        if (dt < dt_count && row < R) {
            device const float* qrow = q
                + (ulong(qi) * ulong(qheads) + ulong(h)) * ulong(head_dim)
                + d0 + dt * 8u;
            Qf[dt].thread_elements()[0] = qrow[fn];
            Qf[dt].thread_elements()[1] = qrow[fn + 1u];
        } else {
            Qf[dt] = simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    threadgroup float4* shared_kv4 = reinterpret_cast<threadgroup float4*>(shared_kv);

    const uint row_vecs = head_dim / 4u;
    const uint total_vecs = 16u * row_vecs;
    const uint total_threads = nsg * 32u;
    const ulong hbytes = kv_head_bytes<FMT>(head_dim);

    const uint total_visible = p.offset + q_len;
    const uint k0 = split * p.chunk;
    const uint k1 = min(total_visible, k0 + p.chunk);

    float m = -INFINITY;
    float l = 0.0f;

    for (uint kt = k0; kt < k1; kt += 16u) {
        const uint tile_len = min(16u, k1 - kt);

        for (uint idx = tid; idx < total_vecs; idx += total_threads) {
            const uint r = idx / row_vecs;
            const uint vec_i = idx % row_vecs;
            float4 val = float4(0.0f);
            if (r < tile_len) {
                const uint j = kt + r;
                const uint phys = page_table[j / p.page_size];
                const uint in_page = j % p.page_size;
                const ulong kbyte = ulong(phys) * p.slot_bytes + ulong(p.k_offset)
                                  + ulong(in_page * kheads + kvh) * hbytes;
                const float kscale = kv_load_scale<FMT>(
                    pool, p.slot_bytes, phys, p.k_scale_offset, in_page, kheads, kvh);
                val = kv_load_float4<FMT>(pool, kbyte, kscale, vec_i);
            }
            shared_kv4[idx] = val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_matrix<float, 8, 8> S0 = simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> S1 = simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint dt = 0u; dt < dt_count; ++dt) {
            simdgroup_matrix<float, 8, 8> K0, K1;
            simdgroup_load(K0, shared_kv + d0 + dt * 8u, head_dim, ulong2(0, 0), true);
            simdgroup_load(K1, shared_kv + 8u * head_dim + d0 + dt * 8u, head_dim, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(S0, Qf[dt], K0, S0);
            simdgroup_multiply_accumulate(S1, Qf[dt], K1, S1);
        }
        if (DS > 1u) {
            threadgroup float* mine = sbuf + sg * 128u;
            simdgroup_store(S0, mine, 8u, ulong2(0, 0), false);
            simdgroup_store(S1, mine + 64u, 8u, ulong2(0, 0), false);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float s[4] = {
            S0.thread_elements()[0],
            S0.thread_elements()[1],
            S1.thread_elements()[0],
            S1.thread_elements()[1]
        };
        if (DS > 1u) {
            const uint partner_base = (sg / DS) * DS;
            for (uint o = 1u; o < DS; ++o) {
                const uint partner = partner_base + ((dh + o) % DS);
                threadgroup float* th = sbuf + partner * 128u;
                s[0] += th[fm * 8u + fn];
                s[1] += th[fm * 8u + fn + 1u];
                s[2] += th[64u + fm * 8u + fn];
                s[3] += th[64u + fm * 8u + fn + 1u];
            }
        }

        for (uint idx = tid; idx < total_vecs; idx += total_threads) {
            const uint r = idx / row_vecs;
            const uint vec_i = idx % row_vecs;
            float4 val = float4(0.0f);
            if (r < tile_len) {
                const uint j = kt + r;
                const uint phys = page_table[j / p.page_size];
                const uint in_page = j % p.page_size;
                const ulong vbyte = ulong(phys) * p.slot_bytes + ulong(p.v_offset)
                                  + ulong(in_page * kheads + kvh) * hbytes;
                const float vscale = kv_load_scale<FMT>(
                    pool, p.slot_bytes, phys, p.v_scale_offset, in_page, kheads, kvh);
                val = kv_load_float4<FMT>(pool, vbyte, vscale, vec_i);
            }
            shared_kv4[idx] = val;
        }

        float mx_ = -INFINITY;
        for (uint j = 0u; j < 4u; ++j) {
            const uint key = kt + (j >> 1u) * 8u + fn + (j & 1u);
            const bool allowed = (row < R) && (key < k1) && (
                (key < p.offset) || (((row_mask >> (key - p.offset)) & 1u) != 0u)
            );
            s[j] = allowed ? (s[j] * p.scale) : -INFINITY;
            mx_ = max(mx_, s[j]);
        }
        mx_ = max(mx_, simd_shuffle_xor(mx_, 1));
        mx_ = max(mx_, simd_shuffle_xor(mx_, 8));

        const float mn = max(m, mx_);
        const float f = (m == -INFINITY || mn == -INFINITY) ? 0.0f : exp(m - mn);
        float ps = 0.0f;
        for (uint j = 0u; j < 4u; ++j) {
            s[j] = (s[j] == -INFINITY || mn == -INFINITY) ? 0.0f : exp(s[j] - mn);
            ps += s[j];
        }
        ps += simd_shuffle_xor(ps, 1);
        ps += simd_shuffle_xor(ps, 8);
        l = l * f + ps;
        m = mn;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_matrix<float, 8, 8> P0, P1;
        P0.thread_elements()[0] = s[0];
        P0.thread_elements()[1] = s[1];
        P1.thread_elements()[0] = s[2];
        P1.thread_elements()[1] = s[3];

        for (uint dt = 0u; dt < dt_count; ++dt) {
            Of[dt].thread_elements()[0] *= f;
            Of[dt].thread_elements()[1] *= f;
            simdgroup_matrix<float, 8, 8> V0, V1;
            simdgroup_load(V0, shared_kv + d0 + dt * 8u, head_dim, ulong2(0, 0), false);
            simdgroup_load(V1, shared_kv + 8u * head_dim + d0 + dt * 8u, head_dim, ulong2(0, 0), false);
            simdgroup_multiply_accumulate(Of[dt], P0, V0, Of[dt]);
            simdgroup_multiply_accumulate(Of[dt], P1, V1, Of[dt]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row >= R) {
        return;
    }

    if (p.splits == 1u) {
        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        device float* orow = out
            + (ulong(qi) * ulong(qheads) + ulong(h)) * ulong(head_dim)
            + d0;
        for (uint dt = 0u; dt < dt_count; ++dt) {
            orow[dt * 8u + fn + 0u] = Of[dt].thread_elements()[0] * inv_l;
            orow[dt * 8u + fn + 1u] = Of[dt].thread_elements()[1] * inv_l;
        }
    } else {
        const ulong pbase = (ulong(kvh) * ulong(p.splits) + ulong(split)) * ulong(rows_padded);
        device float* op = partial + (pbase + ulong(row)) * ulong(head_dim) + d0;
        for (uint dt = 0u; dt < dt_count; ++dt) {
            op[dt * 8u + fn + 0u] = Of[dt].thread_elements()[0];
            op[dt * 8u + fn + 1u] = Of[dt].thread_elements()[1];
        }
        if (fn == 0u && dh == 0u) {
            const ulong mbase = (pbase + ulong(row)) * 2ul;
            meta[mbase + 0ul] = m;
            meta[mbase + 1ul] = l;
        }
    }
}

constant uint PAGED_TREE_KV_COMPACT_MAX_WIDTH = 32u;

struct PagedTreeKvCompactParams {
    ulong slot_bytes;
    uint layer_stride;
    uint k_offset0;
    uint k_scale_offset0;
    uint v_offset0;
    uint v_scale_offset0;
    uint page_size;
    uint num_layers;
    uint kheads;
    uint head_dim;
    uint base_pos;
    uint accepted_count;
    uint _pad;
    uchar accepted_rows[PAGED_TREE_KV_COMPACT_MAX_WIDTH];
};

template <uint FMT>
inline void kv_copy_stored_row(device uchar* pool,
                               ulong src_byte,
                               ulong dst_byte,
                               uint head_dim,
                               uint lane) {
    if (FMT == KV_FMT_FP32) {
        device const float* src = reinterpret_cast<device const float*>(pool + src_byte);
        device float* dst = reinterpret_cast<device float*>(pool + dst_byte);
        for (uint col = lane; col < head_dim; col += PAGED_LANES) {
            dst[col] = src[col];
        }
    } else if (FMT == KV_FMT_BF16) {
        device const ushort* src = reinterpret_cast<device const ushort*>(pool + src_byte);
        device ushort* dst = reinterpret_cast<device ushort*>(pool + dst_byte);
        for (uint col = lane; col < head_dim; col += PAGED_LANES) {
            dst[col] = src[col];
        }
    } else {
        device const char* src = reinterpret_cast<device const char*>(pool + src_byte);
        device char* dst = reinterpret_cast<device char*>(pool + dst_byte);
        for (uint col = lane; col < head_dim; col += PAGED_LANES) {
            dst[col] = src[col];
        }
    }
}

// Compact accepted tree KV rows `base_pos + accepted_rows[i]` into sequential
// positions `base_pos + i` (`i = 1..accepted_count`) across all full-attention
// layers in a single 2D `(kheads, num_layers)` dispatch.
template <uint FMT>
kernel void kv_compact_tree_paged(device uchar* pool [[buffer(0)]],
                                  device const uint* page_table [[buffer(1)]],
                                  constant PagedTreeKvCompactParams& p [[buffer(2)]],
                                  uint2 group [[threadgroup_position_in_grid]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    const uint kvh = group.x;
    const uint attn_layer = group.y;
    if (kvh >= p.kheads
        || attn_layer >= p.num_layers
        || p.accepted_count <= 1u
        || p.accepted_count > PAGED_TREE_KV_COMPACT_MAX_WIDTH) {
        return;
    }

    const ulong layer_off = ulong(attn_layer) * ulong(p.layer_stride);
    const ulong k_off = ulong(p.k_offset0) + layer_off;
    const ulong v_off = ulong(p.v_offset0) + layer_off;
    const ulong ks_off = ulong(p.k_scale_offset0) + layer_off;
    const ulong vs_off = ulong(p.v_scale_offset0) + layer_off;
    const ulong hbytes = kv_head_bytes<FMT>(p.head_dim);

    for (uint i = 1u; i < p.accepted_count; ++i) {
        const uint src_row = uint(p.accepted_rows[i]);
        if (src_row <= i) {
            continue;
        }
        const uint src_pos = p.base_pos + src_row;
        const uint dst_pos = p.base_pos + i;
        const uint src_phys = page_table[src_pos / p.page_size];
        const uint src_in = src_pos % p.page_size;
        const uint dst_phys = page_table[dst_pos / p.page_size];
        const uint dst_in = dst_pos % p.page_size;

        const ulong src_elem = ulong(src_in * p.kheads + kvh) * hbytes;
        const ulong dst_elem = ulong(dst_in * p.kheads + kvh) * hbytes;
        const ulong src_slot = ulong(src_phys) * p.slot_bytes;
        const ulong dst_slot = ulong(dst_phys) * p.slot_bytes;

        kv_copy_stored_row<FMT>(
            pool, src_slot + k_off + src_elem, dst_slot + k_off + dst_elem, p.head_dim, lane);
        kv_copy_stored_row<FMT>(
            pool, src_slot + v_off + src_elem, dst_slot + v_off + dst_elem, p.head_dim, lane);

        if (FMT == KV_FMT_INT8 && lane == 0u) {
            const ulong src_s = ulong(src_in * p.kheads + kvh) * 4ul;
            const ulong dst_s = ulong(dst_in * p.kheads + kvh) * 4ul;
            *reinterpret_cast<device float*>(pool + dst_slot + ks_off + dst_s) =
                *reinterpret_cast<device const float*>(pool + src_slot + ks_off + src_s);
            *reinterpret_cast<device float*>(pool + dst_slot + vs_off + dst_s) =
                *reinterpret_cast<device const float*>(pool + src_slot + vs_off + src_s);
        }
    }
}

using RopeKPagedTreeFn = void(device const float*, device uchar*, device const uint*,
                              constant PagedTreeKvWriteParams&, uint2, uint);
using AttnPagedTreeFn = void(device const float*, device const uchar*, device const uint*,
                             device float*, constant PagedTreeAttnParams&, uint2, uint2);
using AttnMultirowPagedTreeFn = void(device const float*, device const uchar*, device const uint*,
                                     device float*, device float*, device float*,
                                     constant PagedTreeMultirowAttnParams&, uint2, uint);
using KvCompactTreePagedFn = void(device uchar*, device const uint*,
                                  constant PagedTreeKvCompactParams&, uint2, uint);

template [[host_name("rope_k_paged_tree_fp32")]] kernel RopeKPagedTreeFn rope_k_paged_tree<KV_FMT_FP32>;
template [[host_name("rope_k_paged_tree_bf16")]] kernel RopeKPagedTreeFn rope_k_paged_tree<KV_FMT_BF16>;
template [[host_name("rope_k_paged_tree_int8")]] kernel RopeKPagedTreeFn rope_k_paged_tree<KV_FMT_INT8>;

template [[host_name("attention_paged_tree_fp32")]] kernel AttnPagedTreeFn attention_paged_tree<KV_FMT_FP32>;
template [[host_name("attention_paged_tree_bf16")]] kernel AttnPagedTreeFn attention_paged_tree<KV_FMT_BF16>;
template [[host_name("attention_paged_tree_int8")]] kernel AttnPagedTreeFn attention_paged_tree<KV_FMT_INT8>;

template [[host_name("attention_multirow_paged_tree_ds1_fp32")]] kernel AttnMultirowPagedTreeFn attention_multirow_paged_tree<KV_FMT_FP32, 1u>;
template [[host_name("attention_multirow_paged_tree_ds1_bf16")]] kernel AttnMultirowPagedTreeFn attention_multirow_paged_tree<KV_FMT_BF16, 1u>;
template [[host_name("attention_multirow_paged_tree_ds1_int8")]] kernel AttnMultirowPagedTreeFn attention_multirow_paged_tree<KV_FMT_INT8, 1u>;

template [[host_name("attention_multirow_paged_tree_ds2_fp32")]] kernel AttnMultirowPagedTreeFn attention_multirow_paged_tree<KV_FMT_FP32, 2u>;
template [[host_name("attention_multirow_paged_tree_ds2_bf16")]] kernel AttnMultirowPagedTreeFn attention_multirow_paged_tree<KV_FMT_BF16, 2u>;
template [[host_name("attention_multirow_paged_tree_ds2_int8")]] kernel AttnMultirowPagedTreeFn attention_multirow_paged_tree<KV_FMT_INT8, 2u>;

template [[host_name("kv_compact_tree_paged_fp32")]] kernel KvCompactTreePagedFn kv_compact_tree_paged<KV_FMT_FP32>;
template [[host_name("kv_compact_tree_paged_bf16")]] kernel KvCompactTreePagedFn kv_compact_tree_paged<KV_FMT_BF16>;
template [[host_name("kv_compact_tree_paged_int8")]] kernel KvCompactTreePagedFn kv_compact_tree_paged<KV_FMT_INT8>;

// ---------------------------------------------------------------------------
// Batched multi-lane speculative paged QKV RoPE/write & multi-row tree attention
// ---------------------------------------------------------------------------

struct PagedBatchLaneDesc {
    uint row_offset;
    uint rows;
    uint token_base;
    uint rotary_angle;
    uint splits;
    uint chunk;
    uint partial_offset; // float offset into shared `partial`
    uint meta_offset;    // float offset into shared `meta`
    uint depths[PAGED_TREE_MAX_WIDTH];
    uint ancestor_masks[PAGED_TREE_MAX_WIDTH];
};

struct PagedBatchQkvWriteParams {
    ulong slot_bytes;
    uint k_offset;
    uint k_scale_offset;
    uint v_offset;
    uint v_scale_offset;
    uint page_size;
    uint page_table_stride;
    uint num_lanes;
    uint max_rows;
    uint qheads;
    uint kheads;
    uint head_dim;
    uint rotary_dim;
    float theta_base;
    uint _pad;
};

struct PagedBatchMultirowAttnParams {
    ulong slot_bytes;
    uint k_offset;
    uint k_scale_offset;
    uint v_offset;
    uint v_scale_offset;
    uint page_size;
    uint page_table_stride;
    uint num_lanes;
    uint max_splits;
    uint qheads;
    uint kheads;
    uint head_dim;
    uint row_groups;
    uint rows_padded;
    uint ds_nsg;
    float scale;
    uint _pad;
};

// Single-launch batched Q RoPE + paged K RoPE/write + paged V write across all
// speculative verify lanes (`grid.x = lane_idx * max_rows + t`, `grid.y = 0 .. qheads + 2 * kheads`,
// `32` threads per threadgroup = 1 simdgroup).
template <uint FMT>
kernel void rope_qkv_paged_batch_tree(device const float* q_in [[buffer(0)]],
                                      device float* q_out [[buffer(1)]],
                                      device const float* k_in [[buffer(2)]],
                                      device const float* v_in [[buffer(3)]],
                                      device uchar* pool [[buffer(4)]],
                                      device const uint* page_tables [[buffer(5)]],
                                      device const PagedBatchLaneDesc* lanes [[buffer(6)]],
                                      constant PagedBatchQkvWriteParams& p [[buffer(7)]],
                                      uint2 group [[threadgroup_position_in_grid]],
                                      uint lane [[thread_index_in_simdgroup]]) {
    const uint lane_idx = group.x / p.max_rows;
    const uint t = group.x % p.max_rows;
    if (lane_idx >= p.num_lanes) {
        return;
    }
    const PagedBatchLaneDesc desc = lanes[lane_idx];
    if (t >= desc.rows || desc.rows > PAGED_TREE_MAX_WIDTH) {
        return;
    }
    const uint global_row = desc.row_offset + t;
    const uint y = group.y;
    const uint rot_half = p.rotary_dim / 2u;

    if (y < p.qheads) {
        const ulong base = (ulong(global_row) * ulong(p.qheads) + ulong(y)) * ulong(p.head_dim);
        device const float* src = q_in + base;
        device float* dst = q_out + base;
        const float pos = float(desc.rotary_angle + desc.depths[t]);
        for (uint col = lane; col < p.head_dim; col += PAGED_LANES) {
            if (col >= p.rotary_dim) {
                dst[col] = src[col];
            } else if (col < rot_half) {
                const float freq = pos * pow(p.theta_base, -2.0f * float(col) / float(p.rotary_dim));
                const float c = cos(freq);
                const float s = sin(freq);
                const float x0 = src[col];
                const float x1 = src[col + rot_half];
                dst[col] = x0 * c - x1 * s;
                dst[col + rot_half] = x0 * s + x1 * c;
            }
        }
        return;
    }

    device const uint* page_table = page_tables + ulong(lane_idx) * ulong(p.page_table_stride);
    const uint abs_pos = desc.token_base + t;
    const uint phys = page_table[abs_pos / p.page_size];
    const uint in_page = abs_pos % p.page_size;

    if (y < p.qheads + p.kheads) {
        const uint h = y - p.qheads;
        device const float* src = k_in + (ulong(global_row) * ulong(p.kheads) + ulong(h)) * ulong(p.head_dim);
        const float pos = float(desc.rotary_angle + desc.depths[t]);
        float vals[PAGED_MAX_PER_LANE];
        float local_amax = 0.0f;
        for (uint idx = 0u; idx < PAGED_MAX_PER_LANE; ++idx) {
            const uint col = lane + idx * PAGED_LANES;
            float out_val = 0.0f;
            if (col < p.head_dim) {
                if (col < rot_half) {
                    const float freq = pos * pow(p.theta_base, -2.0f * float(col) / float(p.rotary_dim));
                    const float c = cos(freq);
                    const float s = sin(freq);
                    out_val = src[col] * c - src[col + rot_half] * s;
                } else if (col < p.rotary_dim) {
                    const uint pair = col - rot_half;
                    const float freq = pos * pow(p.theta_base, -2.0f * float(pair) / float(p.rotary_dim));
                    const float c = cos(freq);
                    const float s = sin(freq);
                    out_val = src[pair] * s + src[col] * c;
                } else {
                    out_val = src[col];
                }
                local_amax = max(local_amax, fabs(out_val));
            }
            vals[idx] = out_val;
        }
        kv_store_row<FMT>(
            pool, p.slot_bytes, phys, p.k_offset, p.k_scale_offset,
            in_page, p.kheads, p.head_dim, h, lane, vals, local_amax);
        return;
    }

    const uint h = y - p.qheads - p.kheads;
    if (h >= p.kheads) {
        return;
    }
    device const float* src = v_in + (ulong(global_row) * ulong(p.kheads) + ulong(h)) * ulong(p.head_dim);
    float vals[PAGED_MAX_PER_LANE];
    float local_amax = 0.0f;
    for (uint idx = 0u; idx < PAGED_MAX_PER_LANE; ++idx) {
        const uint col = lane + idx * PAGED_LANES;
        float out_val = 0.0f;
        if (col < p.head_dim) {
            out_val = src[col];
            local_amax = max(local_amax, fabs(out_val));
        }
        vals[idx] = out_val;
    }
    kv_store_row<FMT>(
        pool, p.slot_bytes, phys, p.v_offset, p.v_scale_offset,
        in_page, p.kheads, p.head_dim, h, lane, vals, local_amax);
}

template <uint FMT, uint DS>
kernel void attention_multirow_paged_batch_tree(device const float* q [[buffer(0)]],
                                                device const uchar* pool [[buffer(1)]],
                                                device const uint* page_tables [[buffer(2)]],
                                                device float* partial [[buffer(3)]],
                                                device float* meta [[buffer(4)]],
                                                device float* out [[buffer(5)]],
                                                device const PagedBatchLaneDesc* lanes [[buffer(6)]],
                                                constant PagedBatchMultirowAttnParams& bp [[buffer(7)]],
                                                uint2 group [[threadgroup_position_in_grid]],
                                                uint tid [[thread_index_in_threadgroup]]) {
    const uint lane_idx = group.y / bp.max_splits;
    const uint split = group.y % bp.max_splits;
    if (lane_idx >= bp.num_lanes) {
        return;
    }
    const PagedBatchLaneDesc desc = lanes[lane_idx];
    if (split >= desc.splits || desc.rows < 2u || desc.rows > PAGED_TREE_MAX_WIDTH) {
        return;
    }
    const uint qheads = bp.qheads;
    const uint kheads = bp.kheads;
    const uint head_dim = bp.head_dim;
    const uint q_len = desc.rows;
    const uint row_groups = bp.row_groups;
    const uint rows_padded = bp.rows_padded;
    const uint nsg = bp.ds_nsg & 0xFFFFu;

    const uint kvh = group.x / row_groups;
    const uint rg = group.x % row_groups;
    if (kvh >= kheads || rg >= row_groups) {
        return;
    }

    PagedTreeMultirowAttnParams p;
    p.slot_bytes = bp.slot_bytes;
    p.k_offset = bp.k_offset;
    p.k_scale_offset = bp.k_scale_offset;
    p.v_offset = bp.v_offset;
    p.v_scale_offset = bp.v_scale_offset;
    p.page_size = bp.page_size;
    p.qheads_qlen = (qheads << 16u) | q_len;
    p.kheads_headdim = (kheads << 16u) | head_dim;
    p.offset = desc.token_base;
    p.splits = desc.splits;
    p.chunk = desc.chunk;
    p.rg_rowspadded = (row_groups << 16u) | rows_padded;
    p.ds_nsg = bp.ds_nsg;
    p.scale = bp.scale;
    p._pad = 0u;
    #pragma unroll
    for (uint i = 0u; i < PAGED_TREE_MAX_WIDTH; ++i) {
        p.anc_masks[i] = desc.ancestor_masks[i];
    }

    const ulong q_off = ulong(desc.row_offset) * ulong(qheads) * ulong(head_dim);
    device const float* lane_q = q + q_off;
    device float* lane_out = out + q_off;
    device const uint* page_table = page_tables + ulong(lane_idx) * ulong(bp.page_table_stride);
    device float* lane_partial = partial + ulong(desc.partial_offset);
    device float* lane_meta = meta + ulong(desc.meta_offset);

    constexpr uint SMEM_KV_BYTES = (FMT == KV_FMT_FP32)
        ? (16u * MULTIROW_MAX_HEAD_DIM * sizeof(float))
        : (16u * (MULTIROW_MAX_HEAD_DIM + 8u) * sizeof(half));
    constexpr uint SMEM_SBUF_FLOATS = (DS > 1u)
        ? ((FMT == KV_FMT_FP32) ? (MULTIROW_MAX_SG * 128u) : ((MULTIROW_MAX_SG / 2u) * 128u))
        : 1u;
    alignas(16) threadgroup uchar shared_kv_raw[SMEM_KV_BYTES];
    threadgroup float sbuf[SMEM_SBUF_FLOATS];
    threadgroup float kv_scales_sh[(FMT == KV_FMT_INT8) ? 32u : 1u];

    const uint d_slice = head_dim / DS;
    const uint dt_count = d_slice / 8u;
    if constexpr (FMT != KV_FMT_FP32) {
        threadgroup half* shared_kv_h = reinterpret_cast<threadgroup half*>(shared_kv_raw);
        if (dt_count == 16u) {
            attention_multirow_paged_tree_half_fixed<FMT, DS, 16u>(
                lane_q, pool, page_table, lane_partial, lane_meta, lane_out, p,
                shared_kv_h, sbuf, kv_scales_sh, kvh, rg, split, tid);
            return;
        }
        if constexpr (DS == 1u) {
            if (dt_count == 8u) {
                attention_multirow_paged_tree_half_fixed<FMT, DS, 8u>(
                    lane_q, pool, page_table, lane_partial, lane_meta, lane_out, p,
                    shared_kv_h, sbuf, kv_scales_sh, kvh, rg, split, tid);
                return;
            }
            if (dt_count == 4u) {
                attention_multirow_paged_tree_half_fixed<FMT, DS, 4u>(
                    lane_q, pool, page_table, lane_partial, lane_meta, lane_out, p,
                    shared_kv_h, sbuf, kv_scales_sh, kvh, rg, split, tid);
                return;
            }
        }
    } else {
        threadgroup float* shared_kv = reinterpret_cast<threadgroup float*>(shared_kv_raw);
        if (dt_count == 16u) {
            attention_multirow_paged_tree_fixed<FMT, DS, 16u>(
                lane_q, pool, page_table, lane_partial, lane_meta, lane_out, p,
                shared_kv, sbuf, kvh, rg, split, tid);
            return;
        }
        if constexpr (DS == 1u) {
            if (dt_count == 8u) {
                attention_multirow_paged_tree_fixed<FMT, DS, 8u>(
                    lane_q, pool, page_table, lane_partial, lane_meta, lane_out, p,
                    shared_kv, sbuf, kvh, rg, split, tid);
                return;
            }
            if (dt_count == 4u) {
                attention_multirow_paged_tree_fixed<FMT, DS, 4u>(
                    lane_q, pool, page_table, lane_partial, lane_meta, lane_out, p,
                    shared_kv, sbuf, kvh, rg, split, tid);
                return;
            }
        }
    }
    (void)nsg;
}

kernel void attention_multirow_combine_batch_paged(device const float* partial [[buffer(0)]],
                                                   device const float* meta [[buffer(1)]],
                                                   device float* out [[buffer(2)]],
                                                   device const PagedBatchLaneDesc* lanes [[buffer(3)]],
                                                   constant PagedBatchMultirowAttnParams& bp [[buffer(4)]],
                                                   uint2 group [[threadgroup_position_in_grid]],
                                                   uint tid [[thread_index_in_threadgroup]]) {
    const uint lane_idx = group.y / bp.kheads;
    const uint kvh = group.y % bp.kheads;
    if (lane_idx >= bp.num_lanes || tid >= bp.head_dim) {
        return;
    }
    const PagedBatchLaneDesc desc = lanes[lane_idx];
    if (desc.splits <= 1u) {
        return;
    }
    const uint gqa = bp.qheads / bp.kheads;
    const uint q_len = desc.rows;
    const uint R = gqa * q_len;
    const uint row = group.x;
    if (row >= R) {
        return;
    }
    const uint g = row / q_len;
    const uint qi = row % q_len;
    const uint h = kvh * gqa + g;
    const uint rows_padded = bp.rows_padded;
    const uint head_dim = bp.head_dim;

    device const float* lane_partial = partial + ulong(desc.partial_offset);
    device const float* lane_meta = meta + ulong(desc.meta_offset);
    device float* lane_out = out + ulong(desc.row_offset) * ulong(bp.qheads) * ulong(head_dim);

    const ulong base_row = ulong(kvh) * ulong(desc.splits) * ulong(rows_padded) + ulong(row);
    const ulong row_stride = ulong(rows_padded);

    float M = -INFINITY;
    for (uint s = 0u; s < desc.splits; ++s) {
        M = max(M, lane_meta[(base_row + ulong(s) * row_stride) * 2ul]);
    }
    float den = 0.0f;
    float num = 0.0f;
    if (M > -INFINITY) {
        for (uint s = 0u; s < desc.splits; ++s) {
            const ulong srow = base_row + ulong(s) * row_stride;
            const float ms = lane_meta[srow * 2ul];
            const float ls = lane_meta[srow * 2ul + 1ul];
            if (ms > -INFINITY && ls > 0.0f) {
                const float w = exp(ms - M);
                den += w * ls;
                num += w * lane_partial[srow * ulong(head_dim) + ulong(tid)];
            }
        }
    }
    lane_out[(ulong(qi) * ulong(bp.qheads) + ulong(h)) * ulong(head_dim) + ulong(tid)] =
        (den > 0.0f) ? (num / den) : 0.0f;
}

using RopeQkvPagedBatchTreeFn = void(device const float*, device float*, device const float*, device const float*,
                                     device uchar*, device const uint*, device const PagedBatchLaneDesc*,
                                     constant PagedBatchQkvWriteParams&, uint2, uint);
using AttnMultirowPagedBatchTreeFn = void(device const float*, device const uchar*, device const uint*,
                                          device float*, device float*, device float*,
                                          device const PagedBatchLaneDesc*,
                                          constant PagedBatchMultirowAttnParams&, uint2, uint);

template [[host_name("rope_qkv_paged_batch_tree_fp32")]] kernel RopeQkvPagedBatchTreeFn rope_qkv_paged_batch_tree<KV_FMT_FP32>;
template [[host_name("rope_qkv_paged_batch_tree_bf16")]] kernel RopeQkvPagedBatchTreeFn rope_qkv_paged_batch_tree<KV_FMT_BF16>;
template [[host_name("rope_qkv_paged_batch_tree_int8")]] kernel RopeQkvPagedBatchTreeFn rope_qkv_paged_batch_tree<KV_FMT_INT8>;

template [[host_name("attention_multirow_paged_batch_tree_ds1_fp32")]] kernel AttnMultirowPagedBatchTreeFn attention_multirow_paged_batch_tree<KV_FMT_FP32, 1u>;
template [[host_name("attention_multirow_paged_batch_tree_ds1_bf16")]] kernel AttnMultirowPagedBatchTreeFn attention_multirow_paged_batch_tree<KV_FMT_BF16, 1u>;
template [[host_name("attention_multirow_paged_batch_tree_ds1_int8")]] kernel AttnMultirowPagedBatchTreeFn attention_multirow_paged_batch_tree<KV_FMT_INT8, 1u>;

template [[host_name("attention_multirow_paged_batch_tree_ds2_fp32")]] kernel AttnMultirowPagedBatchTreeFn attention_multirow_paged_batch_tree<KV_FMT_FP32, 2u>;
template [[host_name("attention_multirow_paged_batch_tree_ds2_bf16")]] kernel AttnMultirowPagedBatchTreeFn attention_multirow_paged_batch_tree<KV_FMT_BF16, 2u>;
template [[host_name("attention_multirow_paged_batch_tree_ds2_int8")]] kernel AttnMultirowPagedBatchTreeFn attention_multirow_paged_batch_tree<KV_FMT_INT8, 2u>;

// ---------------------------------------------------------------------------
// Batched multi-lane single-token paged causal decode attention.
//
// Dispatched as `(qheads, num_lanes, 32)` so all active decode lanes share one
// launch per layer and reuse the `PagedBatchLaneDesc` buffer already populated
// for `rope_qkv_paged_batch_tree`. Uses 4-token per-page unrolled vectorized
// online softmax for `head_dim == 128` and `head_dim == 256`.
// ---------------------------------------------------------------------------
struct PagedBatchDecodeAttnParams {
    ulong slot_bytes;
    uint k_offset;
    uint k_scale_offset;
    uint v_offset;
    uint v_scale_offset;
    uint page_size;
    uint page_table_stride;
    uint num_lanes;
    uint qheads;
    uint kheads;
    uint head_dim;
    float scale;
    uint has_gate;
    uint _pad1;
    uint _pad2;
};

// Fused Q/gate split + Q RoPE + paged K RoPE/write + paged V write across
// `num_lanes` in one launch (computing `cos/sin` once per rotary pair).
template <uint FMT>
kernel void rope_qgate_kv_paged_batch(device const float* qg_in [[buffer(0)]],
                                      device float* q_out [[buffer(1)]],
                                      device float* gate_out [[buffer(2)]],
                                      device const float* k_in [[buffer(3)]],
                                      device const float* v_in [[buffer(4)]],
                                      device uchar* pool [[buffer(5)]],
                                      device const uint* page_tables [[buffer(6)]],
                                      device const PagedBatchLaneDesc* lanes [[buffer(7)]],
                                      constant PagedBatchQkvWriteParams& p [[buffer(8)]],
                                      uint2 group [[threadgroup_position_in_grid]],
                                      uint lane [[thread_index_in_simdgroup]]) {
    const uint lane_idx = group.x / p.max_rows;
    const uint t = group.x % p.max_rows;
    const uint y = group.y;
    if (lane_idx >= p.num_lanes) {
        return;
    }
    const PagedBatchLaneDesc desc = lanes[lane_idx];
    if (t >= desc.rows) {
        return;
    }
    const uint global_row = desc.row_offset + t;
    const uint rot_half = p.rotary_dim / 2u;

    if (y < p.qheads) {
        const ulong base_out = (ulong(global_row) * ulong(p.qheads) + ulong(y)) * ulong(p.head_dim);
        device const float* src_q = qg_in + base_out * 2ul;
        device const float* src_g = src_q + ulong(p.head_dim);
        device float* dst_q = q_out + base_out;
        device float* dst_g = gate_out + base_out;
        const float pos = float(desc.rotary_angle + desc.depths[t]);

        if (p.head_dim == 128u) {
            reinterpret_cast<device float4*>(dst_g)[lane] =
                reinterpret_cast<device const float4*>(src_g)[lane];
        } else {
            for (uint col = lane; col < p.head_dim; col += PAGED_LANES) {
                dst_g[col] = src_g[col];
            }
        }

        for (uint i = lane; i < rot_half; i += PAGED_LANES) {
            const float freq = pos * pow(p.theta_base, -2.0f * float(i) / float(p.rotary_dim));
            const float c = cos(freq);
            const float s = sin(freq);
            const float q0 = src_q[i];
            const float q1 = src_q[i + rot_half];
            dst_q[i] = fma(q0, c, -q1 * s);
            dst_q[i + rot_half] = fma(q0, s, q1 * c);
        }
        for (uint col = p.rotary_dim + lane; col < p.head_dim; col += PAGED_LANES) {
            dst_q[col] = src_q[col];
        }
        return;
    }

    device const uint* page_table = page_tables + ulong(lane_idx) * ulong(p.page_table_stride);
    const uint abs_pos = desc.token_base + t;
    const uint phys = page_table[abs_pos / p.page_size];
    const uint in_page = abs_pos % p.page_size;

    if (y < p.qheads + p.kheads) {
        const uint h = y - p.qheads;
        device const float* src = k_in + (ulong(global_row) * ulong(p.kheads) + ulong(h)) * ulong(p.head_dim);
        const float pos = float(desc.rotary_angle + desc.depths[t]);
        float vals[PAGED_MAX_PER_LANE];
        float local_amax = 0.0f;
        if (p.head_dim == 128u && p.rotary_dim == 128u) {
            const float f0 = pos * pow(p.theta_base, -2.0f * float(lane) / 128.0f);
            const float c0 = cos(f0);
            const float s0 = sin(f0);
            const float a0 = src[lane];
            const float b0 = src[lane + 64u];
            vals[0] = fma(a0, c0, -b0 * s0);
            vals[2] = fma(a0, s0, b0 * c0);

            const float f1 = pos * pow(p.theta_base, -2.0f * float(lane + 32u) / 128.0f);
            const float c1 = cos(f1);
            const float s1 = sin(f1);
            const float a1 = src[lane + 32u];
            const float b1 = src[lane + 96u];
            vals[1] = fma(a1, c1, -b1 * s1);
            vals[3] = fma(a1, s1, b1 * c1);
            local_amax = max(max(fabs(vals[0]), fabs(vals[1])), max(fabs(vals[2]), fabs(vals[3])));
        } else {
            for (uint idx = 0u; idx < PAGED_MAX_PER_LANE; ++idx) {
                const uint col = lane + idx * PAGED_LANES;
                float out_val = 0.0f;
                if (col < p.head_dim) {
                    if (col < rot_half) {
                        const float freq = pos * pow(p.theta_base, -2.0f * float(col) / float(p.rotary_dim));
                        out_val = src[col] * cos(freq) - src[col + rot_half] * sin(freq);
                    } else if (col < p.rotary_dim) {
                        const uint pair = col - rot_half;
                        const float freq = pos * pow(p.theta_base, -2.0f * float(pair) / float(p.rotary_dim));
                        out_val = src[pair] * sin(freq) + src[col] * cos(freq);
                    } else {
                        out_val = src[col];
                    }
                    local_amax = max(local_amax, fabs(out_val));
                }
                vals[idx] = out_val;
            }
        }
        kv_store_row<FMT>(
            pool, p.slot_bytes, phys, p.k_offset, p.k_scale_offset,
            in_page, p.kheads, p.head_dim, h, lane, vals, local_amax);
        return;
    }

    const uint h = y - p.qheads - p.kheads;
    if (h >= p.kheads) {
        return;
    }
    device const float* src = v_in + (ulong(global_row) * ulong(p.kheads) + ulong(h)) * ulong(p.head_dim);
    float vals[PAGED_MAX_PER_LANE];
    float local_amax = 0.0f;
    for (uint idx = 0u; idx < PAGED_MAX_PER_LANE; ++idx) {
        const uint col = lane + idx * PAGED_LANES;
        float out_val = 0.0f;
        if (col < p.head_dim) {
            out_val = src[col];
            local_amax = max(local_amax, fabs(out_val));
        }
        vals[idx] = out_val;
    }
    kv_store_row<FMT>(
        pool, p.slot_bytes, phys, p.v_offset, p.v_scale_offset,
        in_page, p.kheads, p.head_dim, h, lane, vals, local_amax);
}

template <uint FMT>
kernel void attention_paged_batch_decode(device const float* q [[buffer(0)]],
                                         device const uchar* pool [[buffer(1)]],
                                         device const uint* page_tables [[buffer(2)]],
                                         device float* out [[buffer(3)]],
                                         device const PagedBatchLaneDesc* lanes [[buffer(4)]],
                                         constant PagedBatchDecodeAttnParams& p [[buffer(5)]],
                                         device const float* gate [[buffer(6)]],
                                         uint2 group [[threadgroup_position_in_grid]],
                                         uint lane [[thread_index_in_simdgroup]]) {
    const uint h = group.x;
    const uint lane_idx = group.y;
    if (h >= p.qheads || lane_idx >= p.num_lanes) {
        return;
    }
    const PagedBatchLaneDesc desc = lanes[lane_idx];
    if (desc.rows != 1u) {
        return;
    }
    const uint repeat = p.qheads / p.kheads;
    const uint kvh = h / repeat;
    const uint visible = desc.token_base + 1u;
    const ulong hbytes = kv_head_bytes<FMT>(p.head_dim);

    const ulong q_off = (ulong(desc.row_offset) * ulong(p.qheads) + ulong(h)) * ulong(p.head_dim);
    device const float* qrow = q + q_off;
    device float* orow = out + q_off;
    device const uint* page_table = page_tables + ulong(lane_idx) * ulong(p.page_table_stride);

    const bool aligned_io =
        ((reinterpret_cast<ulong>(qrow) | reinterpret_cast<ulong>(orow)) & 15ul) == 0ul;

    if (aligned_io && p.head_dim == 128u && visible > 0u) {
        const float4 q0 = reinterpret_cast<device const float4*>(qrow)[lane];
        float4 acc0 = float4(0.0f);
        float running = -INFINITY;
        float denominator = 0.0f;

        const ulong stride = ulong(p.kheads) * hbytes;
        const ulong head_byte_off = ulong(kvh) * hbytes;
        const uint total_pages = (visible + p.page_size - 1u) / p.page_size;

        for (uint page_idx = 0u; page_idx < total_pages; ++page_idx) {
            const uint page_base = page_idx * p.page_size;
            const uint page_end = min(p.page_size, visible - page_base);
            const ulong slot_base = ulong(page_table[page_idx]) * p.slot_bytes;
            ulong kb0 = slot_base + ulong(p.k_offset) + head_byte_off;
            ulong vb0 = slot_base + ulong(p.v_offset) + head_byte_off;
            uint in_page = 0u;

            for (; in_page + 4u <= page_end; in_page += 4u) {
                const float ks0 = kv_load_scale_slot<FMT>(pool, slot_base, p.k_scale_offset, in_page + 0u, p.kheads, kvh);
                const float ks1 = kv_load_scale_slot<FMT>(pool, slot_base, p.k_scale_offset, in_page + 1u, p.kheads, kvh);
                const float ks2 = kv_load_scale_slot<FMT>(pool, slot_base, p.k_scale_offset, in_page + 2u, p.kheads, kvh);
                const float ks3 = kv_load_scale_slot<FMT>(pool, slot_base, p.k_scale_offset, in_page + 3u, p.kheads, kvh);

                const float4 k0 = kv_load_float4<FMT>(pool, kb0,                ks0, lane);
                const float4 k1 = kv_load_float4<FMT>(pool, kb0 + stride,       ks1, lane);
                const float4 k2 = kv_load_float4<FMT>(pool, kb0 + 2ul * stride, ks2, lane);
                const float4 k3 = kv_load_float4<FMT>(pool, kb0 + 3ul * stride, ks3, lane);

                const float4 p0 = q0 * k0;
                const float4 p1 = q0 * k1;
                const float4 p2 = q0 * k2;
                const float4 p3 = q0 * k3;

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

                const float vs0 = kv_load_scale_slot<FMT>(pool, slot_base, p.v_scale_offset, in_page + 0u, p.kheads, kvh);
                const float vs1 = kv_load_scale_slot<FMT>(pool, slot_base, p.v_scale_offset, in_page + 1u, p.kheads, kvh);
                const float vs2 = kv_load_scale_slot<FMT>(pool, slot_base, p.v_scale_offset, in_page + 2u, p.kheads, kvh);
                const float vs3 = kv_load_scale_slot<FMT>(pool, slot_base, p.v_scale_offset, in_page + 3u, p.kheads, kvh);

                const float4 v0 = kv_load_float4<FMT>(pool, vb0,                vs0, lane);
                const float4 v1 = kv_load_float4<FMT>(pool, vb0 + stride,       vs1, lane);
                const float4 v2 = kv_load_float4<FMT>(pool, vb0 + 2ul * stride, vs2, lane);
                const float4 v3 = kv_load_float4<FMT>(pool, vb0 + 3ul * stride, vs3, lane);

                const float block_max = max(max(dots.x, dots.y), max(dots.z, dots.w));
                const float new_max = max(running, block_max);
                const float rescale = (running > -INFINITY) ? exp(running - new_max) : 0.0f;
                const float4 w = exp(dots - float4(new_max));
                denominator = fma(denominator, rescale, (w.x + w.y) + (w.z + w.w));
                const float4 vsum = fma(
                    float4(w.x), v0,
                    fma(float4(w.y), v1, fma(float4(w.z), v2, float4(w.w) * v3))
                );
                acc0 = fma(acc0, float4(rescale), vsum);
                running = new_max;

                kb0 += 4ul * stride;
                vb0 += 4ul * stride;
            }

            for (; in_page < page_end; ++in_page) {
                const float ks = kv_load_scale_slot<FMT>(pool, slot_base, p.k_scale_offset, in_page, p.kheads, kvh);
                const float vs = kv_load_scale_slot<FMT>(pool, slot_base, p.v_scale_offset, in_page, p.kheads, kvh);
                const float4 k0 = kv_load_float4<FMT>(pool, kb0, ks, lane);
                const float4 v0 = kv_load_float4<FMT>(pool, vb0, vs, lane);
                const float4 prod = q0 * k0;
                const float score = simd_sum((prod.x + prod.y) + (prod.z + prod.w)) * p.scale;
                float weight;
                if (score > running) {
                    const float factor = (running > -INFINITY) ? exp(running - score) : 0.0f;
                    running = score;
                    denominator = fma(denominator, factor, 1.0f);
                    acc0 *= factor;
                    weight = 1.0f;
                } else {
                    weight = exp(score - running);
                    denominator += weight;
                }
                acc0 = fma(float4(weight), v0, acc0);
                kb0 += stride;
                vb0 += stride;
            }
        }

        const float inverse = denominator > 0.0f ? 1.0f / denominator : 0.0f;
        float4 res = acc0 * inverse;
        if (p.has_gate != 0u) {
            const float4 g0 = reinterpret_cast<device const float4*>(gate + q_off)[lane];
            res *= float4(1.0f) / (float4(1.0f) + exp(-g0));
        }
        reinterpret_cast<device float4*>(orow)[lane] = res;
        return;
    }

    if (aligned_io && p.head_dim == 256u && visible > 0u) {
        const device float4* qvec = reinterpret_cast<const device float4*>(qrow);
        const float4 q0 = qvec[lane * 2u + 0u];
        const float4 q1 = qvec[lane * 2u + 1u];
        float4 acc0 = float4(0.0f);
        float4 acc1 = float4(0.0f);
        float running = -INFINITY;
        float denominator = 0.0f;

        const ulong stride = ulong(p.kheads) * hbytes;
        const ulong head_byte_off = ulong(kvh) * hbytes;
        const uint total_pages = (visible + p.page_size - 1u) / p.page_size;

        for (uint page_idx = 0u; page_idx < total_pages; ++page_idx) {
            const uint page_base = page_idx * p.page_size;
            const uint page_end = min(p.page_size, visible - page_base);
            const ulong slot_base = ulong(page_table[page_idx]) * p.slot_bytes;
            ulong kb0 = slot_base + ulong(p.k_offset) + head_byte_off;
            ulong vb0 = slot_base + ulong(p.v_offset) + head_byte_off;
            uint in_page = 0u;

            for (; in_page + 4u <= page_end; in_page += 4u) {
                const float ks0 = kv_load_scale_slot<FMT>(pool, slot_base, p.k_scale_offset, in_page + 0u, p.kheads, kvh);
                const float ks1 = kv_load_scale_slot<FMT>(pool, slot_base, p.k_scale_offset, in_page + 1u, p.kheads, kvh);
                const float ks2 = kv_load_scale_slot<FMT>(pool, slot_base, p.k_scale_offset, in_page + 2u, p.kheads, kvh);
                const float ks3 = kv_load_scale_slot<FMT>(pool, slot_base, p.k_scale_offset, in_page + 3u, p.kheads, kvh);

                float4 k0_0, k0_1, k1_0, k1_1, k2_0, k2_1, k3_0, k3_1;
                kv_load_float8<FMT>(pool, kb0,                ks0, lane, k0_0, k0_1);
                kv_load_float8<FMT>(pool, kb0 + stride,       ks1, lane, k1_0, k1_1);
                kv_load_float8<FMT>(pool, kb0 + 2ul * stride, ks2, lane, k2_0, k2_1);
                kv_load_float8<FMT>(pool, kb0 + 3ul * stride, ks3, lane, k3_0, k3_1);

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

                const float vs0 = kv_load_scale_slot<FMT>(pool, slot_base, p.v_scale_offset, in_page + 0u, p.kheads, kvh);
                const float vs1 = kv_load_scale_slot<FMT>(pool, slot_base, p.v_scale_offset, in_page + 1u, p.kheads, kvh);
                const float vs2 = kv_load_scale_slot<FMT>(pool, slot_base, p.v_scale_offset, in_page + 2u, p.kheads, kvh);
                const float vs3 = kv_load_scale_slot<FMT>(pool, slot_base, p.v_scale_offset, in_page + 3u, p.kheads, kvh);

                float4 v0_0, v0_1, v1_0, v1_1, v2_0, v2_1, v3_0, v3_1;
                kv_load_float8<FMT>(pool, vb0,                vs0, lane, v0_0, v0_1);
                kv_load_float8<FMT>(pool, vb0 + stride,       vs1, lane, v1_0, v1_1);
                kv_load_float8<FMT>(pool, vb0 + 2ul * stride, vs2, lane, v2_0, v2_1);
                kv_load_float8<FMT>(pool, vb0 + 3ul * stride, vs3, lane, v3_0, v3_1);

                const float block_max = max(max(dots.x, dots.y), max(dots.z, dots.w));
                const float new_max = max(running, block_max);
                const float rescale = (running > -INFINITY) ? exp(running - new_max) : 0.0f;
                const float4 w = exp(dots - float4(new_max));
                denominator = fma(denominator, rescale, (w.x + w.y) + (w.z + w.w));
                acc0 = fma(acc0, float4(rescale),
                    fma(float4(w.x), v0_0, fma(float4(w.y), v1_0, fma(float4(w.z), v2_0, float4(w.w) * v3_0))));
                acc1 = fma(acc1, float4(rescale),
                    fma(float4(w.x), v0_1, fma(float4(w.y), v1_1, fma(float4(w.z), v2_1, float4(w.w) * v3_1))));
                running = new_max;

                kb0 += 4ul * stride;
                vb0 += 4ul * stride;
            }

            for (; in_page < page_end; ++in_page) {
                const float ks = kv_load_scale_slot<FMT>(pool, slot_base, p.k_scale_offset, in_page, p.kheads, kvh);
                const float vs = kv_load_scale_slot<FMT>(pool, slot_base, p.v_scale_offset, in_page, p.kheads, kvh);
                float4 k0, k1, v0, v1;
                kv_load_float8<FMT>(pool, kb0, ks, lane, k0, k1);
                kv_load_float8<FMT>(pool, vb0, vs, lane, v0, v1);
                const float4 prod = fma(q0, k0, q1 * k1);
                const float score = simd_sum((prod.x + prod.y) + (prod.z + prod.w)) * p.scale;
                float weight;
                if (score > running) {
                    const float factor = (running > -INFINITY) ? exp(running - score) : 0.0f;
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
                kb0 += stride;
                vb0 += stride;
            }
        }

        const float inverse = denominator > 0.0f ? 1.0f / denominator : 0.0f;
        float4 r0 = acc0 * inverse;
        float4 r1 = acc1 * inverse;
        if (p.has_gate != 0u) {
            const device float4* gvec = reinterpret_cast<device const float4*>(gate + q_off);
            const float4 g0 = gvec[lane * 2u + 0u];
            const float4 g1 = gvec[lane * 2u + 1u];
            r0 *= float4(1.0f) / (float4(1.0f) + exp(-g0));
            r1 *= float4(1.0f) / (float4(1.0f) + exp(-g1));
        }
        device float4* ovec = reinterpret_cast<device float4*>(orow);
        ovec[lane * 2u + 0u] = r0;
        ovec[lane * 2u + 1u] = r1;
        return;
    }

    // Generic fallback for any other `head_dim`.
    float qv[PAGED_MAX_PER_LANE];
    float acc[PAGED_MAX_PER_LANE];
    for (uint idx = 0u; idx < PAGED_MAX_PER_LANE; ++idx) {
        const uint col = lane + idx * PAGED_LANES;
        qv[idx] = (col < p.head_dim) ? qrow[col] : 0.0f;
        acc[idx] = 0.0f;
    }
    float running = -INFINITY;
    float denominator = 0.0f;
    for (uint j = 0u; j < visible; ++j) {
        const uint phys = page_table[j / p.page_size];
        const uint in_page = j % p.page_size;
        const ulong row_elem = ulong(in_page * p.kheads + kvh) * hbytes;
        const ulong kbyte = ulong(phys) * p.slot_bytes + ulong(p.k_offset) + row_elem;
        const ulong vbyte = ulong(phys) * p.slot_bytes + ulong(p.v_offset) + row_elem;
        const float kscale = kv_load_scale<FMT>(pool, p.slot_bytes, phys, p.k_scale_offset, in_page, p.kheads, kvh);
        const float vscale = kv_load_scale<FMT>(pool, p.slot_bytes, phys, p.v_scale_offset, in_page, p.kheads, kvh);
        float partial = 0.0f;
        for (uint idx = 0u; idx < PAGED_MAX_PER_LANE; ++idx) {
            const uint col = lane + idx * PAGED_LANES;
            if (col < p.head_dim) {
                partial = fma(qv[idx], kv_load_elem<FMT>(pool, kbyte, kscale, col), partial);
            }
        }
        const float score = simd_sum(partial) * p.scale;
        float weight;
        if (score > running) {
            const float factor = (running > -INFINITY) ? exp(running - score) : 0.0f;
            running = score;
            denominator = fma(denominator, factor, 1.0f);
            for (uint idx = 0u; idx < PAGED_MAX_PER_LANE; ++idx) {
                acc[idx] *= factor;
            }
            weight = 1.0f;
        } else {
            weight = exp(score - running);
            denominator += weight;
        }
        for (uint idx = 0u; idx < PAGED_MAX_PER_LANE; ++idx) {
            const uint col = lane + idx * PAGED_LANES;
            if (col < p.head_dim) {
                acc[idx] = fma(weight, kv_load_elem<FMT>(pool, vbyte, vscale, col), acc[idx]);
            }
        }
    }
    const float inverse = denominator > 0.0f ? 1.0f / denominator : 0.0f;
    for (uint idx = 0u; idx < PAGED_MAX_PER_LANE; ++idx) {
        const uint col = lane + idx * PAGED_LANES;
        if (col < p.head_dim) {
            float v = acc[idx] * inverse;
            if (p.has_gate != 0u) {
                v *= 1.0f / (1.0f + exp(-gate[q_off + ulong(col)]));
            }
            orow[col] = v;
        }
    }
}

using RopeQgateKvPagedBatchFn = void(device const float*, device float*, device float*,
                                     device const float*, device const float*,
                                     device uchar*, device const uint*,
                                     device const PagedBatchLaneDesc*,
                                     constant PagedBatchQkvWriteParams&, uint2, uint);
using AttnPagedBatchDecodeFn = void(device const float*, device const uchar*, device const uint*,
                                    device float*, device const PagedBatchLaneDesc*,
                                    constant PagedBatchDecodeAttnParams&, device const float*,
                                    uint2, uint);

template [[host_name("rope_qgate_kv_paged_batch_fp32")]] kernel RopeQgateKvPagedBatchFn rope_qgate_kv_paged_batch<KV_FMT_FP32>;
template [[host_name("rope_qgate_kv_paged_batch_bf16")]] kernel RopeQgateKvPagedBatchFn rope_qgate_kv_paged_batch<KV_FMT_BF16>;
template [[host_name("rope_qgate_kv_paged_batch_int8")]] kernel RopeQgateKvPagedBatchFn rope_qgate_kv_paged_batch<KV_FMT_INT8>;

template [[host_name("attention_paged_batch_decode_fp32")]] kernel AttnPagedBatchDecodeFn attention_paged_batch_decode<KV_FMT_FP32>;
template [[host_name("attention_paged_batch_decode_bf16")]] kernel AttnPagedBatchDecodeFn attention_paged_batch_decode<KV_FMT_BF16>;
template [[host_name("attention_paged_batch_decode_int8")]] kernel AttnPagedBatchDecodeFn attention_paged_batch_decode<KV_FMT_INT8>;

// ---------------------------------------------------------------------------
// Page-table-aware NoPE Sparse MQA (`head_dim = 256`, `kheads = 1`, top-k DSA)
// ---------------------------------------------------------------------------
// Supports decode (`M = 1`), small-batch/verify (`M = 2..=16`), and prefill (`M > 16`)
// directly over `KvPagePool` (`KV_FMT_BF16` and `KV_FMT_INT8`).
// Grid: `(qheads, tokens)`, `256` threads (`8` simdgroups, each lane owns `2 x float4 = 8` dims).

struct DsaMqaPagedParams {
    ulong slot_bytes;
    uint k_offset;
    uint v_offset;
    uint k_scale_offset;
    uint v_scale_offset;
    uint page_size;
    uint qheads;
    uint tokens;
    uint q_stride;
    uint out_stride;
    uint p0;
    uint topk;
    uint use_indices;
    float scale;
    uint pad0;
};

template <uint FMT>
kernel void dsa_mqa_paged_hd256(device const float* q [[buffer(0)]],
                                device const uchar* pool [[buffer(1)]],
                                device const uint* page_table [[buffer(2)]],
                                device const int* topk_indices [[buffer(3)]],
                                device const uint* key_counts [[buffer(4)]],
                                device float* out [[buffer(5)]],
                                constant DsaMqaPagedParams& p [[buffer(6)]],
                                uint2 group [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]]) {
    uint head = group.x;
    uint tok = group.y;
    if (head >= p.qheads || tok >= p.tokens) {
        return;
    }
    uint seq_len = p.p0 + tok + 1u;
    bool sparse = (p.use_indices != 0u) && (seq_len > p.topk);
    uint attend_len = sparse ? min(p.topk, key_counts[tok]) : seq_len;

    device const float4* q4 = reinterpret_cast<device const float4*>(
        q + ulong(tok) * ulong(p.q_stride) + ulong(head) * 256ul);
    float4 qa = q4[lane];
    float4 qb = q4[lane + 32u];

    const ulong hbytes = kv_head_bytes<FMT>(256u);
    float m_val = -INFINITY;
    float l_val = 0.0f;
    float4 acc_a = float4(0.0f);
    float4 acc_b = float4(0.0f);

    for (uint j = sg; j < attend_len; j += 8u) {
        int raw_pos = sparse ? topk_indices[ulong(tok) * ulong(p.topk) + ulong(j)] : int(j);
        if (raw_pos < 0) {
            continue;
        }
        uint pos = uint(raw_pos);
        uint phys = page_table[pos / p.page_size];
        uint in_page = pos % p.page_size;
        ulong slot_base = ulong(phys) * p.slot_bytes;
        ulong row_elem = ulong(in_page) * hbytes;
        ulong kbyte = slot_base + ulong(p.k_offset) + row_elem;
        ulong vbyte = slot_base + ulong(p.v_offset) + row_elem;
        float kscale = kv_load_scale_slot<FMT>(pool, slot_base, p.k_scale_offset, in_page, 1u, 0u);
        float vscale = kv_load_scale_slot<FMT>(pool, slot_base, p.v_scale_offset, in_page, 1u, 0u);

        float4 ka = kv_load_float4<FMT>(pool, kbyte, kscale, lane);
        float4 kb = kv_load_float4<FMT>(pool, kbyte, kscale, lane + 32u);
        float score = simd_sum(dot(qa, ka) + dot(qb, kb)) * p.scale;

        float4 va = kv_load_float4<FMT>(pool, vbyte, vscale, lane);
        float4 vb = kv_load_float4<FMT>(pool, vbyte, vscale, lane + 32u);

        if (score > m_val) {
            float factor = (l_val > 0.0f) ? exp(m_val - score) : 0.0f;
            m_val = score;
            l_val = fma(l_val, factor, 1.0f);
            acc_a = fma(acc_a, float4(factor), va);
            acc_b = fma(acc_b, float4(factor), vb);
        } else {
            float w = exp(score - m_val);
            l_val += w;
            acc_a = fma(float4(w), va, acc_a);
            acc_b = fma(float4(w), vb, acc_b);
        }
    }

    // Merge 8 simdgroups in TG SRAM (`8.1 KiB`, zero WAR race).
    threadgroup float4 sm_a[8][32];
    threadgroup float4 sm_b[8][32];
    threadgroup float sm_m[8];
    threadgroup float sm_l[8];

    sm_a[sg][lane] = acc_a;
    sm_b[sg][lane] = acc_b;
    if (lane == 0u) {
        sm_m[sg] = m_val;
        sm_l[sg] = l_val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float gmax = -INFINITY;
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) {
            if (sm_l[s] > 0.0f) {
                gmax = max(gmax, sm_m[s]);
            }
        }
        float gden = 0.0f;
        float4 ga = float4(0.0f);
        float4 gb = float4(0.0f);
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) {
            if (sm_l[s] > 0.0f) {
                float w = exp(sm_m[s] - gmax);
                gden = fma(sm_l[s], w, gden);
                ga = fma(sm_a[s][lane], float4(w), ga);
                gb = fma(sm_b[s][lane], float4(w), gb);
            }
        }
        float inv = (gden > 0.0f) ? (1.0f / gden) : 0.0f;
        device float4* o4 = reinterpret_cast<device float4*>(
            out + ulong(tok) * ulong(p.out_stride) + ulong(head) * 256ul);
        o4[lane] = ga * inv;
        o4[lane + 32u] = gb * inv;
    }
    (void)tid;
}

using DsaMqaPagedHd256Fn = void(device const float*, device const uchar*, device const uint*,
                                device const int*, device const uint*, device float*,
                                constant DsaMqaPagedParams&, uint2, uint, uint, uint);

template [[host_name("dsa_mqa_paged_hd256_bf16")]] kernel DsaMqaPagedHd256Fn dsa_mqa_paged_hd256<KV_FMT_BF16>;
template [[host_name("dsa_mqa_paged_hd256_int8")]] kernel DsaMqaPagedHd256Fn dsa_mqa_paged_hd256<KV_FMT_INT8>;
