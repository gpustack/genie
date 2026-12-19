// Metal 4.0 Apple10+ TensorOps mask-aware and ragged bidirectional FlashAttention-2
// for `head_dim in {96, 128, 160}` (`M = 32`, `N_FULL = 64`, `N_HALF = 32`,
// `execution_simdgroups<4>`, 128 threads/TG).
//
// Exploits exact 16-element Neural Accelerator divisibility of 96, 128, and 160
// with zero DQ channel padding. Static TG SRAM stays strictly below the
// 32,768 B AGXMetalG17X ceiling:
//   - D = 96:  18,704 B (18.27 KiB)
//   - D = 128: 20,752 B (20.27 KiB)
//   - D = 160: 24,848 B (24.27 KiB)
//
// All cooperative_tensor element loops use compile-time literal index macros
// (`BIDIR_FOR_CT`) rather than `get_capacity()` loops to avoid `!llvm.loop`
// branches and VGPR spills on Metal 4.0.

#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

constant uint BIDIR_ATTN_FLAG_HAS_VALID_LEN = 1u << 0;
constant uint BIDIR_ATTN_FLAG_RAGGED = 1u << 1;

constexpr constant float BIDIR_TENSOR_LOG2E = 1.44269504088896340736f;

struct BidirAttnParams {
    uint batch_size;
    uint seq_len;
    uint num_q_heads;
    uint num_kv_heads;
    uint head_dim;
    float scale;
    uint flags;
    uint max_seq_len;
};

#define BIDIR_CT8(M, B) \
    M((B) + 0) M((B) + 1) M((B) + 2) M((B) + 3) \
    M((B) + 4) M((B) + 5) M((B) + 6) M((B) + 7)
#define BIDIR_CT24(M) BIDIR_CT8(M, 0) BIDIR_CT8(M, 8) BIDIR_CT8(M, 16)
#define BIDIR_CT32(M) BIDIR_CT24(M) BIDIR_CT8(M, 24)
#define BIDIR_CT40(M) BIDIR_CT32(M) BIDIR_CT8(M, 32)
#define BIDIR_FOR_CT(D, M)         \
    if constexpr ((D) == 96u) {    \
        BIDIR_CT24(M)              \
    } else if constexpr ((D) == 128u) { \
        BIDIR_CT32(M)              \
    } else {                       \
        BIDIR_CT40(M)              \
    }

template <typename IoT>
struct BidirStageType {
    using type = bfloat;
    using vec4_type = bfloat4;
};

template <>
struct BidirStageType<float> {
    using type = half;
    using vec4_type = half4;
};

template <ushort D, typename StageT>
union BidirTensorStage {
    alignas(16) float score_storage[32u * 64u]; // 8,192 B
    alignas(16) StageT kv_stage[32u * uint(D)]; // 6,144 / 8,192 / 10,240 B
};

template <ushort D, typename IoT>
kernel void bidir_attn_tensor_impl(device const IoT* q [[buffer(0)]],
                                   device const IoT* k [[buffer(1)]],
                                   device const IoT* v [[buffer(2)]],
                                   device const uint* valid_lens [[buffer(3)]],
                                   device const uint* cu_seqlens [[buffer(4)]],
                                   device IoT* out [[buffer(5)]],
                                   constant BidirAttnParams& p [[buffer(6)]],
                                   uint3 group [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
    using StageT = typename BidirStageType<IoT>::type;
    using Stage4T = typename BidirStageType<IoT>::vec4_type;

    constexpr ushort M = 32u;
    constexpr ushort N_FULL = 64u;
    constexpr ushort N_HALF = 32u;
    constexpr ushort SIMDG = 4u;
    constexpr ushort LANES_PER_ROW = 4u;
    constexpr uint D4 = uint(D) >> 2u;
    const uint stage_row0 = tid >> 5u;
    const uint stage_c4_0 = tid & 31u;

    const uint q_head = group.x;
    const uint q_start = group.y * uint(M);
    const uint b = group.z;
    if (b >= p.batch_size || q_head >= p.num_q_heads || p.num_kv_heads == 0u
        || (p.num_q_heads % p.num_kv_heads) != 0u) {
        return;
    }

    const bool ragged = (p.flags & BIDIR_ATTN_FLAG_RAGGED) != 0u;
    uint seg_start = 0u;
    uint seg_cap = 0u;
    if (ragged) {
        const uint lo = cu_seqlens[b];
        const uint hi = cu_seqlens[b + 1u];
        if (hi < lo || hi > p.seq_len) {
            return;
        }
        seg_start = lo;
        seg_cap = hi - lo;
    } else {
        seg_start = b * p.seq_len;
        seg_cap = p.seq_len;
    }
    if (q_start >= seg_cap) {
        return;
    }

    const uint valid_len = ((p.flags & BIDIR_ATTN_FLAG_HAS_VALID_LEN) != 0u)
        ? min(valid_lens[b], seg_cap)
        : seg_cap;
    const uint q_row_stride = p.num_q_heads * uint(D);
    const uint kv_row_stride = p.num_kv_heads * uint(D);
    const uint q_group_size = p.num_q_heads / p.num_kv_heads;
    const uint kv_head = q_head / q_group_size;

    // Out-of-range query blocks write exact zero and never read Q/K/V.
    if (q_start >= valid_len) {
        const uint q_rows_out = min(uint(M), seg_cap - q_start);
        const uint total_elems = q_rows_out * uint(D);
        for (uint idx = tid; idx < total_elems; idx += 128u) {
            const uint r = idx / uint(D);
            const uint d = idx % uint(D);
            const ulong out_row = ulong(seg_start) + ulong(q_start + r);
            out[out_row * ulong(q_row_stride) + ulong(q_head) * ulong(D) + ulong(d)] = IoT(0.0f);
        }
        return;
    }

    alignas(16) threadgroup StageT q_stage[uint(M) * uint(D)];
    threadgroup BidirTensorStage<D, StageT> stage;
    alignas(16) threadgroup StageT probs[uint(M) * uint(N_FULL)];
    threadgroup float row_sum[M];
    threadgroup float prev_scale[M];
    threadgroup uint any_rescale;

    // Stage Q [32, D] into threadgroup SRAM once (zero-filling tail rows, division-free vec4).
    const uint q_valid_rows = min(uint(M), valid_len - q_start);
    for (uint r = stage_row0; r < uint(M); r += 4u) {
        threadgroup Stage4T* dst4 = reinterpret_cast<threadgroup Stage4T*>(q_stage + r * uint(D));
        if (r < q_valid_rows) {
            const ulong row_off = (ulong(seg_start) + ulong(q_start + r)) * ulong(q_row_stride)
                + ulong(q_head) * ulong(D);
            if constexpr (is_same_v<IoT, float>) {
                device const float4* src4 = reinterpret_cast<device const float4*>(q + row_off);
                for (uint c4 = stage_c4_0; c4 < D4; c4 += 32u) {
                    dst4[c4] = Stage4T(clamp(src4[c4], -65504.0f, 65504.0f));
                }
            } else {
                device const bfloat4* src4 = reinterpret_cast<device const bfloat4*>(q + row_off);
                for (uint c4 = stage_c4_0; c4 < D4; c4 += 32u) {
                    dst4[c4] = src4[c4];
                }
            }
        } else {
            for (uint c4 = stage_c4_0; c4 < D4; c4 += 32u) {
                dst4[c4] = Stage4T(StageT(0.0f));
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto qt = tensor(q_stage, dextents<int32_t, 2>(int(D), int(M)), array<int, 2>({1, int(D)}));
    auto q0 = qt.template slice<D, M>(0, 0);

    auto pt64 = tensor(probs, dextents<int32_t, 2>(int(N_FULL), int(M)), array<int, 2>({1, int(N_FULL)}));
    auto p_lo = pt64.template slice<N_HALF, M>(0, 0);
    auto p_hi = pt64.template slice<N_HALF, M>(int(N_HALF), 0);

    auto pt32 = tensor(probs, dextents<int32_t, 2>(int(N_HALF), int(M)), array<int, 2>({1, int(N_HALF)}));
    auto p32_0 = pt32.template slice<N_HALF, M>(0, 0);

    auto kv_smem_t = tensor(stage.kv_stage, dextents<int32_t, 2>(int(D), int(N_HALF)), array<int, 2>({1, int(D)}));
    auto kv_smem0 = kv_smem_t.template slice<D, N_HALF>(0, 0);

    auto st64 = tensor(stage.score_storage, dextents<int32_t, 2>(int(N_FULL), int(M)), array<int, 2>({1, int(N_FULL)}));
    auto s64 = st64.template slice<N_FULL, M>(0, 0);

    auto st32 = tensor(stage.score_storage, dextents<int32_t, 2>(int(N_HALF), int(M)), array<int, 2>({1, int(N_HALF)}));
    auto s32 = st32.template slice<N_HALF, M>(0, 0);

    constexpr auto qk32_desc = matmul2d_descriptor(M, N_HALF, D, false, true, false);
    matmul2d<qk32_desc, execution_simdgroups<SIMDG>> qk32;
    auto sc32 = qk32.template get_destination_cooperative_tensor<decltype(q0), decltype(kv_smem0), float>();

    constexpr auto pv_desc = matmul2d_descriptor(
        M, D, N_HALF, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroups<SIMDG>> pv32;
    auto acc = pv32.template get_destination_cooperative_tensor<decltype(p32_0), decltype(kv_smem0), float>();

    #define BIDIR_ZERO_ACC(I) \
        if (acc.is_valid_element(I)) { acc[I] = 0.0f; }
    BIDIR_FOR_CT(D, BIDIR_ZERO_ACC)
    #undef BIDIR_ZERO_ACC

    const ushort row = ushort(tid / LANES_PER_ROW);
    const ushort part = ushort(tid % LANES_PER_ROW);
    const float scale_log2 = p.scale * BIDIR_TENSOR_LOG2E;
    float running_max = -INFINITY;
    float running_sum = 0.0f;

    uint kt = 0u;

    // Hybrid BF16 interior fast path: direct device DMA 64-key tiles.
    if constexpr (is_same_v<IoT, bfloat>) {
        constexpr auto qk64_desc = matmul2d_descriptor(M, N_FULL, D, false, true, false);
        matmul2d<qk64_desc, execution_simdgroups<SIMDG>> qk64;
        threadgroup const float4* row_scores64 =
            reinterpret_cast<threadgroup const float4*>(stage.score_storage + uint(row) * uint(N_FULL));
        threadgroup bfloat4* row_probs64 =
            reinterpret_cast<threadgroup bfloat4*>(probs + uint(row) * uint(N_FULL));

        for (; kt + uint(N_FULL) <= valid_len; kt += uint(N_FULL)) {
            device bfloat* tile_k = const_cast<device bfloat*>(k)
                + (ulong(seg_start) + ulong(kt)) * ulong(kv_row_stride)
                + ulong(kv_head) * ulong(D);
            auto kt_dev = tensor(
                tile_k,
                dextents<int32_t, 2>(int(D), int(N_FULL)),
                array<int, 2>({1, int(kv_row_stride)}));
            auto k64 = kt_dev.template slice<D, N_FULL>(0, 0);
            auto sc64 = qk64.template get_destination_cooperative_tensor<decltype(q0), decltype(k64), float>();
            qk64.run(q0, k64, sc64);
            sc64.store(s64);
            if (tid == 0u) {
                any_rescale = 0u;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float logits[16];
            float tile_max = -INFINITY;
            #pragma unroll
            for (ushort r = 0u; r < 4u; ++r) {
                const float4 sc = row_scores64[r * LANES_PER_ROW + part] * scale_log2;
                logits[r * 4u + 0u] = sc.x;
                logits[r * 4u + 1u] = sc.y;
                logits[r * 4u + 2u] = sc.z;
                logits[r * 4u + 3u] = sc.w;
                tile_max = max(tile_max, max(max(sc.x, sc.y), max(sc.z, sc.w)));
            }
            tile_max = max(tile_max, simd_shuffle_xor(tile_max, 1));
            tile_max = max(tile_max, simd_shuffle_xor(tile_max, 2));

            const bool is_first = (kt == 0u);
            const float next_max = max(running_max, tile_max);
            const float safe_max = isfinite(next_max) ? next_max : 0.0f;
            const bool row_rescaled = (!is_first) && (next_max > running_max);
            const float rescale = is_first
                ? 0.0f
                : (row_rescaled ? (isfinite(running_max) ? fast::exp2(running_max - safe_max) : 0.0f) : 1.0f);

            float tile_sum = 0.0f;
            #pragma unroll
            for (ushort r = 0u; r < 4u; ++r) {
                float4 exps;
                exps.x = fast::exp2(logits[r * 4u + 0u] - safe_max);
                exps.y = fast::exp2(logits[r * 4u + 1u] - safe_max);
                exps.z = fast::exp2(logits[r * 4u + 2u] - safe_max);
                exps.w = fast::exp2(logits[r * 4u + 3u] - safe_max);
                tile_sum += (exps.x + exps.y) + (exps.z + exps.w);
                row_probs64[r * LANES_PER_ROW + part] = bfloat4(exps);
            }
            tile_sum += simd_shuffle_xor(tile_sum, 1);
            tile_sum += simd_shuffle_xor(tile_sum, 2);
            running_sum = running_sum * rescale + tile_sum;
            running_max = next_max;
            if (part == 0u) {
                prev_scale[row] = rescale;
                row_sum[row] = running_sum;
                if (row_rescaled) {
                    any_rescale = 1u;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (any_rescale != 0u) {
                #define BIDIR_RESCALE_64(I) \
                    if (acc.is_valid_element(I)) { \
                        auto idx = acc.get_multidimensional_index(I); \
                        acc[I] *= prev_scale[idx[1]]; \
                    }
                BIDIR_FOR_CT(D, BIDIR_RESCALE_64)
                #undef BIDIR_RESCALE_64
            }

            device bfloat* tile_v = const_cast<device bfloat*>(v)
                + (ulong(seg_start) + ulong(kt)) * ulong(kv_row_stride)
                + ulong(kv_head) * ulong(D);
            auto vt_dev = tensor(
                tile_v,
                dextents<int32_t, 2>(int(D), int(N_FULL)),
                array<int, 2>({1, int(kv_row_stride)}));
            auto v_lo = vt_dev.template slice<D, N_HALF>(0, 0);
            auto v_hi = vt_dev.template slice<D, N_HALF>(0, int(N_HALF));
            pv32.run(p_lo, v_lo, acc);
            pv32.run(p_hi, v_hi, acc);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Staged 32-key loop (handles boundary keys for BF16 and all tiles for F32 in 10-bit half).
    threadgroup const float4* row_scores32 =
        reinterpret_cast<threadgroup const float4*>(stage.score_storage + uint(row) * uint(N_HALF));
    threadgroup Stage4T* row_probs32 =
        reinterpret_cast<threadgroup Stage4T*>(probs + uint(row) * uint(N_HALF));

    for (; kt < valid_len; kt += uint(N_HALF)) {
        const uint tile_len = min(uint(N_HALF), valid_len - kt);

        // Cooperatively stage K [32, D], zero-filling r >= tile_len (division-free vec4).
        for (uint r = stage_row0; r < uint(N_HALF); r += 4u) {
            threadgroup Stage4T* dst4 =
                reinterpret_cast<threadgroup Stage4T*>(stage.kv_stage + r * uint(D));
            if (r < tile_len) {
                const ulong row_off = (ulong(seg_start) + ulong(kt + r)) * ulong(kv_row_stride)
                    + ulong(kv_head) * ulong(D);
                if constexpr (is_same_v<IoT, float>) {
                    device const float4* src4 = reinterpret_cast<device const float4*>(k + row_off);
                    for (uint c4 = stage_c4_0; c4 < D4; c4 += 32u) {
                        dst4[c4] = Stage4T(clamp(src4[c4], -65504.0f, 65504.0f));
                    }
                } else {
                    device const bfloat4* src4 = reinterpret_cast<device const bfloat4*>(k + row_off);
                    for (uint c4 = stage_c4_0; c4 < D4; c4 += 32u) {
                        dst4[c4] = src4[c4];
                    }
                }
            } else {
                for (uint c4 = stage_c4_0; c4 < D4; c4 += 32u) {
                    dst4[c4] = Stage4T(StageT(0.0f));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        qk32.run(q0, kv_smem0, sc32);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sc32.store(s32);
        if (tid == 0u) {
            any_rescale = 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float4 sc0 = row_scores32[part] * scale_log2;
        const float4 sc1 = row_scores32[LANES_PER_ROW + part] * scale_log2;
        const uint k0_lo = kt + uint(part) * 4u;
        const uint k0_hi = kt + uint(LANES_PER_ROW + part) * 4u;
        const float4 l0 = float4(
            (k0_lo + 0u < valid_len) ? sc0.x : -INFINITY,
            (k0_lo + 1u < valid_len) ? sc0.y : -INFINITY,
            (k0_lo + 2u < valid_len) ? sc0.z : -INFINITY,
            (k0_lo + 3u < valid_len) ? sc0.w : -INFINITY);
        const float4 l1 = float4(
            (k0_hi + 0u < valid_len) ? sc1.x : -INFINITY,
            (k0_hi + 1u < valid_len) ? sc1.y : -INFINITY,
            (k0_hi + 2u < valid_len) ? sc1.z : -INFINITY,
            (k0_hi + 3u < valid_len) ? sc1.w : -INFINITY);
        float tile_max = max(max(max(l0.x, l0.y), max(l0.z, l0.w)),
                             max(max(l1.x, l1.y), max(l1.z, l1.w)));
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, 1));
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, 2));

        const bool is_first = (kt == 0u);
        const float next_max = max(running_max, tile_max);
        const float safe_max = isfinite(next_max) ? next_max : 0.0f;
        const bool row_rescaled = (!is_first) && (next_max > running_max);
        const float rescale = is_first
            ? 0.0f
            : (row_rescaled ? (isfinite(running_max) ? fast::exp2(running_max - safe_max) : 0.0f) : 1.0f);

        const float4 exps0 = float4(
            (l0.x == -INFINITY) ? 0.0f : fast::exp2(l0.x - safe_max),
            (l0.y == -INFINITY) ? 0.0f : fast::exp2(l0.y - safe_max),
            (l0.z == -INFINITY) ? 0.0f : fast::exp2(l0.z - safe_max),
            (l0.w == -INFINITY) ? 0.0f : fast::exp2(l0.w - safe_max));
        const float4 exps1 = float4(
            (l1.x == -INFINITY) ? 0.0f : fast::exp2(l1.x - safe_max),
            (l1.y == -INFINITY) ? 0.0f : fast::exp2(l1.y - safe_max),
            (l1.z == -INFINITY) ? 0.0f : fast::exp2(l1.z - safe_max),
            (l1.w == -INFINITY) ? 0.0f : fast::exp2(l1.w - safe_max));
        row_probs32[part] = Stage4T(exps0);
        row_probs32[LANES_PER_ROW + part] = Stage4T(exps1);
        float tile_sum = ((exps0.x + exps0.y) + (exps0.z + exps0.w))
                       + ((exps1.x + exps1.y) + (exps1.z + exps1.w));
        tile_sum += simd_shuffle_xor(tile_sum, 1);
        tile_sum += simd_shuffle_xor(tile_sum, 2);
        running_sum = running_sum * rescale + tile_sum;
        running_max = next_max;
        if (part == 0u) {
            prev_scale[row] = rescale;
            row_sum[row] = running_sum;
            if (row_rescaled) {
                any_rescale = 1u;
            }
        }
        // Separate reading `stage.score_storage` from writing `stage.kv_stage`.
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Cooperatively stage V [32, D], zero-filling r >= tile_len (division-free vec4).
        for (uint r = stage_row0; r < uint(N_HALF); r += 4u) {
            threadgroup Stage4T* dst4 =
                reinterpret_cast<threadgroup Stage4T*>(stage.kv_stage + r * uint(D));
            if (r < tile_len) {
                const ulong row_off = (ulong(seg_start) + ulong(kt + r)) * ulong(kv_row_stride)
                    + ulong(kv_head) * ulong(D);
                if constexpr (is_same_v<IoT, float>) {
                    device const float4* src4 = reinterpret_cast<device const float4*>(v + row_off);
                    for (uint c4 = stage_c4_0; c4 < D4; c4 += 32u) {
                        dst4[c4] = Stage4T(clamp(src4[c4], -65504.0f, 65504.0f));
                    }
                } else {
                    device const bfloat4* src4 = reinterpret_cast<device const bfloat4*>(v + row_off);
                    for (uint c4 = stage_c4_0; c4 < D4; c4 += 32u) {
                        dst4[c4] = src4[c4];
                    }
                }
            } else {
                for (uint c4 = stage_c4_0; c4 < D4; c4 += 32u) {
                    dst4[c4] = Stage4T(StageT(0.0f));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (any_rescale != 0u) {
            #define BIDIR_RESCALE_32(I) \
                if (acc.is_valid_element(I)) { \
                    auto idx = acc.get_multidimensional_index(I); \
                    acc[I] *= prev_scale[idx[1]]; \
                }
            BIDIR_FOR_CT(D, BIDIR_RESCALE_32)
            #undef BIDIR_RESCALE_32
        }

        pv32.run(p32_0, kv_smem0, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Bounds-checked epilogue store (writes exact 0 for tail rows valid_len <= q_local < seg_cap).
    #define BIDIR_STORE_ELEM(I)                                                                    \
        if (acc.is_valid_element(I)) {                                                             \
            auto idx = acc.get_multidimensional_index(I);                                          \
            const uint q_local = q_start + uint(idx[1]);                                           \
            if (q_local < seg_cap) {                                                               \
                const ulong out_off = (ulong(seg_start) + ulong(q_local)) * ulong(q_row_stride)    \
                                      + ulong(q_head) * ulong(D) + ulong(idx[0]);                  \
                if (q_local < valid_len) {                                                         \
                    const float denom = row_sum[idx[1]];                                           \
                    out[out_off] = (denom > 0.0f && isfinite(denom)) ? IoT(acc[I] / denom)         \
                                                                     : IoT(0.0f);                  \
                } else {                                                                           \
                    out[out_off] = IoT(0.0f);                                                      \
                }                                                                                  \
            }                                                                                      \
        }
    BIDIR_FOR_CT(D, BIDIR_STORE_ELEM)
    #undef BIDIR_STORE_ELEM
}

using BidirAttnTensorBf16Fn = void(device const bfloat*,
                                   device const bfloat*,
                                   device const bfloat*,
                                   device const uint*,
                                   device const uint*,
                                   device bfloat*,
                                   constant BidirAttnParams&,
                                   uint3,
                                   uint);
using BidirAttnTensorF32Fn = void(device const float*,
                                  device const float*,
                                  device const float*,
                                  device const uint*,
                                  device const uint*,
                                  device float*,
                                  constant BidirAttnParams&,
                                  uint3,
                                  uint);

template [[host_name("bidir_attn_tensor_d96_bf16")]] kernel BidirAttnTensorBf16Fn bidir_attn_tensor_impl<96u, bfloat>;
template [[host_name("bidir_attn_tensor_d128_bf16")]] kernel BidirAttnTensorBf16Fn bidir_attn_tensor_impl<128u, bfloat>;
template [[host_name("bidir_attn_tensor_d160_bf16")]] kernel BidirAttnTensorBf16Fn bidir_attn_tensor_impl<160u, bfloat>;
template [[host_name("bidir_attn_tensor_d96_f32")]] kernel BidirAttnTensorF32Fn bidir_attn_tensor_impl<96u, float>;
template [[host_name("bidir_attn_tensor_d128_f32")]] kernel BidirAttnTensorF32Fn bidir_attn_tensor_impl<128u, float>;
template [[host_name("bidir_attn_tensor_d160_f32")]] kernel BidirAttnTensorF32Fn bidir_attn_tensor_impl<160u, float>;
