// Metal 4 TensorOps vision kernels (Apple10+):
//
// 1. Dense BF16 linear projections with static `BM=64, BN=128, BK=128` tiles on
//    4 simdgroups (`128` threads) and fused bias / GELU_tanh / GELU_erf /
//    FP32-residual epilogues. Every 128-aligned vision projection (including
//    padded MLP intermediates `4352 = 34 * 128`) stays on the static-extent
//    `BK=128, BN=128` fast path with zero `dynamic_extent` bounds checks.
// 2. Fast bidirectional `cu_seqlens` FlashAttention-2 (`M=32, N=128, DQ=80/64`)
//    with branchless full-tile softmax and inline `cu_seqlens` binding.

#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

inline float vision_tensor_erf(float value) {
    const float a1 = 0.254829592f;
    const float a2 = -0.284496736f;
    const float a3 = 1.421413741f;
    const float a4 = -1.453152027f;
    const float a5 = 1.061405429f;
    const float p = 0.3275911f;
    float sign = value < 0.0f ? -1.0f : 1.0f;
    float x = fabs(value);
    float t = 1.0f / (1.0f + p * x);
    float poly = ((((a5 * t) + a4) * t) + a3) * t;
    poly = (poly + a2) * t;
    poly = (poly + a1) * t;
    return sign * (1.0f - poly * exp(-x * x));
}

// Epilogue codes:
//   0 = Bias only
//   1 = Bias + GELU_tanh (block MLP fc1)
//   2 = Bias + GELU_erf  (merger fc1)
//   3 = Bias + Residual add (out += acc + bias, OutT == float)
template <uint Epilogue, typename OutT, uint BM, uint BN>
inline void vision_bf16_matmul_tensor_impl(device const bfloat* x,
                                           device const bfloat* weight,
                                           device const float* bias,
                                           device OutT* out,
                                           constant uint4& dims,
                                           uint3 grid) {
    constexpr uint SWIZZLE_M = 8u;
    const uint rows = dims.x;
    const uint out_features = dims.y;
    const uint in_features = dims.z;
    const uint out_stride = (dims.w != 0u) ? dims.w : out_features;
    const uint grid_cols = (out_features + BN - 1u) / BN;
    const uint grid_rows = (rows + BM - 1u) / BM;
    if (grid.x >= grid_cols || grid.y >= grid_rows) {
        return;
    }
    const uint row_group_base = (grid.y / SWIZZLE_M) * SWIZZLE_M;
    const uint group_m = min(SWIZZLE_M, grid_rows - row_group_base);
    const uint local_id = (grid.y - row_group_base) * grid_cols + grid.x;
    const uint col_base = (local_id / group_m) * BN;
    const uint row_base = (row_group_base + (local_id % group_m)) * BM;
    if (row_base >= rows || col_base >= out_features) {
        return;
    }

    const uint tile_rows = min(BM, rows - row_base);
    const uint tile_cols = min(BN, out_features - col_base);
    const uint padded_rows = ((rows + BM - 1u) / BM) * BM;
    device bfloat* x_tile = const_cast<device bfloat*>(x) + ulong(row_base) * ulong(in_features);
    device bfloat* w_tile = const_cast<device bfloat*>(weight) + ulong(col_base) * ulong(in_features);

    if ((in_features & 127u) == 0u && tile_cols == BN) {
        constexpr uint BK = 128u;
        constexpr auto desc_set = matmul2d_descriptor(
            static_cast<int>(BM),
            static_cast<int>(BN),
            static_cast<int>(BK),
            false,
            true,
            false,
            matmul2d_descriptor::mode::multiply);
        constexpr auto desc_acc = matmul2d_descriptor(
            static_cast<int>(BM),
            static_cast<int>(BN),
            static_cast<int>(BK),
            false,
            true,
            false,
            matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc_set, execution_simdgroups<4>> op_set;
        matmul2d<desc_acc, execution_simdgroups<4>> op_acc;
        auto a_full = tensor(x_tile,
                             dextents<int32_t, 2>((int)in_features, (int)BM),
                             array<int, 2>({1, (int)in_features}));
        auto b_full = tensor(w_tile,
                             dextents<int32_t, 2>((int)in_features, (int)BN),
                             array<int, 2>({1, (int)in_features}));
        auto a0 = a_full.template slice<BK, BM>(0, 0);
        auto b0 = b_full.template slice<BK, BN>(0, 0);
        auto acc = op_acc.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
        op_set.run(a0, b0, acc);
        for (uint chunk = BK; chunk < in_features; chunk += BK) {
            auto a_slice = a_full.template slice<BK, BM>((int)chunk, 0);
            auto b_slice = b_full.template slice<BK, BN>((int)chunk, 0);
            op_acc.run(a_slice, b_slice, acc);
        }
        if (row_base + BM <= rows) {
            device OutT* out_ptr = out + ulong(row_base) * ulong(out_stride) + ulong(col_base);
            auto out_tile = tensor(out_ptr,
                                   dextents<int32_t, 2>((int)BN, (int)BM),
                                   array<int, 2>({1, (int)out_stride}));
            auto out_ct = op_acc.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), OutT>();
            if constexpr (Epilogue == 3u) {
                out_ct.load(out_tile);
                #pragma unroll
                for (ushort i = 0; i < acc.get_capacity(); ++i) {
                    if (!acc.is_valid_element(i)) {
                        continue;
                    }
                    auto idx = acc.get_multidimensional_index(i);
                    const float v = acc[i] + bias[col_base + uint(idx[0])];
                    out_ct[i] = out_ct[i] + v;
                }
                out_ct.store(out_tile);
            } else {
                #pragma unroll
                for (ushort i = 0; i < acc.get_capacity(); ++i) {
                    if (!acc.is_valid_element(i)) {
                        continue;
                    }
                    auto idx = acc.get_multidimensional_index(i);
                    float v = acc[i] + bias[col_base + uint(idx[0])];
                    if constexpr (Epilogue == 1u) {
                        float z = clamp(0.7978845608028654f * (v + 0.044715f * v * v * v), -9.0f, 9.0f);
                        v = 0.5f * v * (1.0f + tanh(z));
                    } else if constexpr (Epilogue == 2u) {
                        v = 0.5f * v * (1.0f + vision_tensor_erf(v * 0.7071067811865476f));
                    }
                    out_ct[i] = OutT(v);
                }
                out_ct.store(out_tile);
            }
            return;
        }
        #pragma unroll
        for (ushort i = 0; i < acc.get_capacity(); ++i) {
            if (!acc.is_valid_element(i)) {
                continue;
            }
            auto idx = acc.get_multidimensional_index(i);
            const uint r = row_base + idx[1];
            const uint c = col_base + idx[0];
            if (r >= rows) {
                if constexpr (is_same_v<OutT, bfloat>) {
                    if (r < padded_rows) {
                        out[ulong(r) * ulong(out_stride) + ulong(c)] = bfloat(0.0f);
                    }
                }
                continue;
            }
            float v = acc[i] + bias[c];
            if constexpr (Epilogue == 1u) {
                float z = clamp(0.7978845608028654f * (v + 0.044715f * v * v * v), -9.0f, 9.0f);
                v = 0.5f * v * (1.0f + tanh(z));
            } else if constexpr (Epilogue == 2u) {
                v = 0.5f * v * (1.0f + vision_tensor_erf(v * 0.7071067811865476f));
            }
            device OutT* dst = out + ulong(r) * ulong(out_stride) + ulong(c);
            if constexpr (Epilogue == 3u) {
                *dst = *dst + v;
            } else {
                *dst = OutT(v);
            }
        }
        return;
    }

    constexpr auto desc = matmul2d_descriptor(
        static_cast<int>(BM),
        static_cast<int>(BN),
        static_cast<int>(dynamic_extent),
        false,
        true,
        false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto lop = tensor(x_tile,
                      dextents<int32_t, 2>((int)in_features, (int)tile_rows),
                      array<int, 2>({1, (int)in_features}));
    auto rop = tensor(w_tile,
                      dextents<int32_t, 2>((int)in_features, (int)tile_cols),
                      array<int, 2>({1, (int)in_features}));
    auto acc = op.template get_destination_cooperative_tensor<decltype(lop), decltype(rop), float>();
    op.run(lop, rop, acc);
    #pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) {
            continue;
        }
        auto idx = acc.get_multidimensional_index(i);
        const uint r = row_base + idx[1];
        const uint c = col_base + idx[0];
        if (c >= out_features) {
            continue;
        }
        if (r >= rows) {
            if constexpr (is_same_v<OutT, bfloat>) {
                if (r < padded_rows) {
                    out[ulong(r) * ulong(out_stride) + ulong(c)] = bfloat(0.0f);
                }
            }
            continue;
        }
        float v = acc[i] + bias[c];
        if constexpr (Epilogue == 1u) {
            float z = clamp(0.7978845608028654f * (v + 0.044715f * v * v * v), -9.0f, 9.0f);
            v = 0.5f * v * (1.0f + tanh(z));
        } else if constexpr (Epilogue == 2u) {
            v = 0.5f * v * (1.0f + vision_tensor_erf(v * 0.7071067811865476f));
        }
        device OutT* dst = out + ulong(r) * ulong(out_stride) + ulong(c);
        if constexpr (Epilogue == 3u) {
            *dst = *dst + v;
        } else {
            *dst = OutT(v);
        }
    }
}

kernel void vision_bf16_matmul_tensor_bias_bf16(device const bfloat* x [[buffer(0)]],
                                                device const bfloat* weight [[buffer(1)]],
                                                device const float* bias [[buffer(2)]],
                                                device bfloat* out [[buffer(3)]],
                                                constant uint4& dims [[buffer(4)]],
                                                uint3 grid [[threadgroup_position_in_grid]]) {
    vision_bf16_matmul_tensor_impl<0u, bfloat, 64u, 128u>(x, weight, bias, out, dims, grid);
}

kernel void vision_bf16_matmul_tensor_bias_f32(device const bfloat* x [[buffer(0)]],
                                               device const bfloat* weight [[buffer(1)]],
                                               device const float* bias [[buffer(2)]],
                                               device float* out [[buffer(3)]],
                                               constant uint4& dims [[buffer(4)]],
                                               uint3 grid [[threadgroup_position_in_grid]]) {
    vision_bf16_matmul_tensor_impl<0u, float, 64u, 128u>(x, weight, bias, out, dims, grid);
}

kernel void vision_bf16_matmul_tensor_bias_residual_f32(device const bfloat* x [[buffer(0)]],
                                                        device const bfloat* weight [[buffer(1)]],
                                                        device const float* bias [[buffer(2)]],
                                                        device float* out [[buffer(3)]],
                                                        constant uint4& dims [[buffer(4)]],
                                                        uint3 grid [[threadgroup_position_in_grid]]) {
    vision_bf16_matmul_tensor_impl<3u, float, 64u, 128u>(x, weight, bias, out, dims, grid);
}

kernel void vision_bf16_matmul_tensor_bias_gelu_tanh_bf16(device const bfloat* x [[buffer(0)]],
                                                          device const bfloat* weight [[buffer(1)]],
                                                          device const float* bias [[buffer(2)]],
                                                          device bfloat* out [[buffer(3)]],
                                                          constant uint4& dims [[buffer(4)]],
                                                          uint3 grid [[threadgroup_position_in_grid]]) {
    vision_bf16_matmul_tensor_impl<1u, bfloat, 64u, 128u>(x, weight, bias, out, dims, grid);
}

kernel void vision_bf16_matmul_tensor_bias_gelu_erf_bf16(device const bfloat* x [[buffer(0)]],
                                                         device const bfloat* weight [[buffer(1)]],
                                                         device const float* bias [[buffer(2)]],
                                                         device bfloat* out [[buffer(3)]],
                                                         constant uint4& dims [[buffer(4)]],
                                                         uint3 grid [[threadgroup_position_in_grid]]) {
    vision_bf16_matmul_tensor_impl<2u, bfloat, 64u, 128u>(x, weight, bias, out, dims, grid);
}

// Fast Metal 4 `mpp::tensor_ops::matmul2d` bidirectional `cu_seqlens` FlashAttention-2.
//
// `M=32, N=128, DQ=ceil(D/16)*16`, 4 simdgroups (128 threads, 24.25 KiB TG SRAM).
// Halves tile iterations/barriers vs `M=64, N=64` on 4096-patch ViT blocks and
// uses branchless `fast::exp`.
template <ushort D, ushort DQ>
kernel void vision_seg_attention_tensor_fast(device const bfloat* q_planes [[buffer(0)]],
                                             device const bfloat* k_planes [[buffer(1)]],
                                             device const bfloat* v_planes [[buffer(2)]],
                                             device const uint* cu_seqlens [[buffer(3)]],
                                             device bfloat* out [[buffer(4)]],
                                             constant uint4& shape [[buffer(5)]], // (rows, padded_rows, heads, segments)
                                             uint2 group [[threadgroup_position_in_grid]],
                                             uint tid [[thread_index_in_threadgroup]]) {
    constexpr ushort M = 32u;
    constexpr ushort N = 128u;
    constexpr ushort Simdgroups = 4u;
    constexpr ushort LanesPerRow = 4u;
    constexpr ushort Runs = N / (LanesPerRow * 4u);

    const uint rows = shape.x;
    const uint padded_rows = shape.y;
    const uint heads = shape.z;
    const uint segments = shape.w;
    const uint query_start = group.x * M;
    const uint head = group.y;
    if (head >= heads || query_start >= rows || segments == 0u || cu_seqlens[0] != 0u) {
        return;
    }

    const ushort row = ushort(tid / LanesPerRow);
    const ushort part = ushort(tid % LanesPerRow);
    const uint qi = query_start + uint(row);
    const uint q_hi = min(query_start + uint(M), rows);

    uint tg_k_start = 0xFFFFFFFFu;
    uint tg_k_end = 0u;
    uint touched = 0u;
    uint my_start = 0u;
    uint my_end = 0u;
    bool my_found = false;
    for (uint seg = 0u; seg < segments; ++seg) {
        const uint low = cu_seqlens[seg];
        const uint high = cu_seqlens[seg + 1u];
        if (high < low) {
            return;
        }
        if (high > query_start && low < q_hi) {
            tg_k_start = min(tg_k_start, low);
            tg_k_end = max(tg_k_end, high);
            touched += 1u;
        }
        if (qi < rows && qi >= low && qi < high) {
            my_start = low;
            my_end = high;
            my_found = true;
        }
    }
    if (touched == 0u || tg_k_end > rows) {
        return;
    }
    const bool tg_single_seg = (touched == 1u) && (query_start >= tg_k_start) && (q_hi <= tg_k_end);

    alignas(16) threadgroup float score_storage[M * N];
    alignas(16) threadgroup bfloat probabilities[M * N];
    threadgroup float row_sum[M];
    threadgroup float previous_scale[M];
    threadgroup uint any_rescale;

    device bfloat* q = const_cast<device bfloat*>(q_planes)
        + (ulong(head) * ulong(padded_rows) + ulong(query_start)) * ulong(DQ);
    device bfloat* k_base = const_cast<device bfloat*>(k_planes)
        + ulong(head) * ulong(padded_rows) * ulong(DQ);
    device bfloat* v_base = const_cast<device bfloat*>(v_planes)
        + ulong(head) * ulong(padded_rows) * ulong(D);

    auto qt = tensor(q, dextents<int32_t, 2>((int)DQ, (int)M), array<int, 2>({1, (int)DQ}));
    constexpr auto qk_desc = matmul2d_descriptor(M, N, DQ, false, true, false);
    matmul2d<qk_desc, execution_simdgroups<Simdgroups>> qk;
    auto q0 = qt.template slice<DQ, M>(0, 0);
    auto first_kt = tensor(k_base, dextents<int32_t, 2>((int)DQ, (int)N), array<int, 2>({1, (int)DQ}));
    auto first_k0 = first_kt.template slice<DQ, N>(0, 0);
    auto scores = qk.template get_destination_cooperative_tensor<decltype(q0), decltype(first_k0), float>();

    auto pt = tensor(probabilities, dextents<int32_t, 2>((int)N, (int)M), array<int, 2>({1, (int)N}));
    auto p0 = pt.template slice<N, M>(0, 0);
    auto st = tensor(score_storage, dextents<int32_t, 2>((int)N, (int)M), array<int, 2>({1, (int)N}));
    auto s0 = st.template slice<N, M>(0, 0);
    auto first_v = tensor(v_base, dextents<int32_t, 2>((int)D, (int)N), array<int, 2>({1, (int)D}));
    auto first_v0 = first_v.template slice<D, N>(0, 0);

    constexpr auto pv_desc = matmul2d_descriptor(
        M, D, N, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroups<Simdgroups>> pv;
    auto running = pv.template get_destination_cooperative_tensor<decltype(p0), decltype(first_v0), float>();
    #pragma unroll
    for (ushort i = 0; i < running.get_capacity(); ++i) {
        if (running.is_valid_element(i)) {
            running[i] = 0.0f;
        }
    }

    const float scale_log2 = rsqrt(float(D)) * 1.4426950408889634f;
    float running_max = -INFINITY;
    float running_sum = 0.0f;
    threadgroup const float4* row_scores =
        reinterpret_cast<threadgroup const float4*>(score_storage + uint(row) * uint(N));
    threadgroup bfloat4* row_probs =
        reinterpret_cast<threadgroup bfloat4*>(probabilities + uint(row) * uint(N));

    const uint first_tile = tg_k_start / uint(N);
    const uint end_tile = (tg_k_end + uint(N) - 1u) / uint(N);
    for (uint tile = first_tile; tile < end_tile; ++tile) {
        const uint tile_k_base = tile * uint(N);
        device bfloat* tile_k = k_base + ulong(tile_k_base) * ulong(DQ);
        auto kt = tensor(tile_k, dextents<int32_t, 2>((int)DQ, (int)N), array<int, 2>({1, (int)DQ}));
        auto k0 = kt.template slice<DQ, N>(0, 0);
        qk.run(q0, k0, scores);
        scores.store(s0);
        if (tid == 0u) {
            any_rescale = 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float logits[Runs * 4u];
        float tile_max = -INFINITY;
        if (tg_single_seg && (tile_k_base >= tg_k_start) && (tile_k_base + uint(N) <= tg_k_end)) {
            #pragma unroll
            for (ushort r = 0; r < Runs; ++r) {
                const float4 sc = row_scores[r * LanesPerRow + part] * scale_log2;
                logits[r * 4u + 0u] = sc.x;
                logits[r * 4u + 1u] = sc.y;
                logits[r * 4u + 2u] = sc.z;
                logits[r * 4u + 3u] = sc.w;
                tile_max = max(tile_max, max(max(sc.x, sc.y), max(sc.z, sc.w)));
            }
        } else {
            const bool fast_bounds = tg_single_seg && (tile_k_base >= tg_k_start);
            const int limit = int(tg_k_end) - int(tile_k_base);
            #pragma unroll
            for (ushort r = 0; r < Runs; ++r) {
                const ushort run = r * LanesPerRow + part;
                const float4 sc = row_scores[run] * scale_log2;
                const uint k0_idx = tile_k_base + uint(run) * 4u;
                #pragma unroll
                for (ushort j = 0; j < 4u; ++j) {
                    const bool valid = fast_bounds
                        ? (int(uint(run) * 4u + uint(j)) < limit)
                        : (my_found && (k0_idx + uint(j)) >= my_start && (k0_idx + uint(j)) < my_end);
                    const float val = valid ? sc[j] : -INFINITY;
                    logits[r * 4u + j] = val;
                    tile_max = max(tile_max, val);
                }
            }
        }
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, 1));
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, 2));

        const float next_max = max(running_max, tile_max);
        const float safe_max = isfinite(next_max) ? next_max : 0.0f;
        const bool row_rescaled = (tile > first_tile) && (next_max > running_max);
        const float rescale = (tile == first_tile)
            ? 0.0f
            : (row_rescaled ? (isfinite(running_max) ? fast::exp2(running_max - safe_max) : 0.0f) : 1.0f);
        float tile_sum = 0.0f;
        #pragma unroll
        for (ushort r = 0; r < Runs; ++r) {
            float4 exps;
            exps.x = fast::exp2(logits[r * 4u + 0u] - safe_max);
            exps.y = fast::exp2(logits[r * 4u + 1u] - safe_max);
            exps.z = fast::exp2(logits[r * 4u + 2u] - safe_max);
            exps.w = fast::exp2(logits[r * 4u + 3u] - safe_max);
            tile_sum += (exps.x + exps.y) + (exps.z + exps.w);
            row_probs[r * LanesPerRow + part] = bfloat4(exps);
        }
        tile_sum += simd_shuffle_xor(tile_sum, 1);
        tile_sum += simd_shuffle_xor(tile_sum, 2);
        running_sum = running_sum * rescale + tile_sum;
        running_max = next_max;
        if (part == 0u) {
            previous_scale[row] = rescale;
            row_sum[row] = running_sum;
            if (row_rescaled) {
                any_rescale = 1u;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (any_rescale != 0u) {
            #pragma unroll
            for (ushort i = 0; i < running.get_capacity(); ++i) {
                if (!running.is_valid_element(i)) {
                    continue;
                }
                auto idx = running.get_multidimensional_index(i);
                running[i] *= previous_scale[idx[1]];
            }
        }
        device bfloat* tile_v = v_base + ulong(tile_k_base) * ulong(D);
        auto vt = tensor(tile_v, dextents<int32_t, 2>((int)D, (int)N), array<int, 2>({1, (int)D}));
        auto v0 = vt.template slice<D, N>(0, 0);
        pv.run(p0, v0, running);
    }

    const uint hidden = heads * uint(D);
    const uint out_rows = min(uint(M), rows - query_start);
    const uint padded_out_rows = ((rows + 63u) / 64u) * 64u;
    const uint store_rows = min(uint(M), padded_out_rows - query_start);
    auto converted = pv.template get_destination_cooperative_tensor<decltype(p0), decltype(first_v0), bfloat>();
    #pragma unroll
    for (ushort i = 0; i < running.get_capacity(); ++i) {
        if (!running.is_valid_element(i)) {
            continue;
        }
        auto idx = running.get_multidimensional_index(i);
        const uint r = query_start + uint(idx[1]);
        const float denom = row_sum[idx[1]];
        if (r < rows && denom > 0.0f && isfinite(denom)) {
            converted[i] = bfloat(running[i] / denom);
        } else {
            converted[i] = bfloat(0.0f);
        }
    }
    device bfloat* out_tile = out + ulong(query_start) * ulong(hidden) + ulong(head) * ulong(D);
    auto ot = tensor(out_tile,
                     dextents<int32_t, 2>((int)D, (int)max(out_rows, store_rows)),
                     array<int, 2>({1, (int)hidden}));
    converted.store(ot);
}

using VisionSegAttnTensorFastFn = void(device const bfloat*, device const bfloat*, device const bfloat*,
                                       device const uint*, device bfloat*, constant uint4&,
                                       uint2, uint);
template [[host_name("vision_seg_attention_tensor_fast_d72")]] kernel VisionSegAttnTensorFastFn vision_seg_attention_tensor_fast<72u, 80u>;
template [[host_name("vision_seg_attention_tensor_fast_d64")]] kernel VisionSegAttnTensorFastFn vision_seg_attention_tensor_fast<64u, 64u>;
