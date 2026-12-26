// Elementwise and reduction kernels shared by every layer type.
//
// Correctness first: each kernel but one is a simple map with one lane per
// output element, so a host-side reference can reproduce it exactly. No
// fusion, no function constants.
//
// The exception is `rmsnorm`, which folds a row with a threadgroup because one
// lane per row cannot fold a row of five thousand and twenty floats in
// reasonable time. Its reduction is a tree rather than a chain, so a host
// reference reproduces it to a tolerance rather than exactly.

#include <metal_stdlib>

using namespace metal;

// Embedding gather. `table` is [V, H] row-major, `tokens` is [T].
kernel void embed(device const float* table [[buffer(0)]],
                  device const uint* tokens [[buffer(1)]],
                  device float* out [[buffer(2)]],
                  constant uint2& dims [[buffer(3)]],  // (vocab, hidden)
                  uint index [[thread_position_in_grid]]) {
    uint hidden = dims.y;
    if (index >= dims.x * hidden) {
        return;
    }
    uint t = index / hidden;
    uint h = index % hidden;
    out[index] = table[tokens[t] * hidden + h];
}

// Plain add of two same-shaped buffers.
kernel void add(device const float* lhs [[buffer(0)]],
                device const float* rhs [[buffer(1)]],
                device float* out [[buffer(2)]],
                uint index [[thread_position_in_grid]]) {
    out[index] = lhs[index] + rhs[index];
}

// Vectorized 4-wide FP32 add (bit-exact IEEE-754 identical to `add`).
kernel void add_vec4(device const float4* lhs [[buffer(0)]],
                     device const float4* rhs [[buffer(1)]],
                     device float4* out [[buffer(2)]],
                     uint index [[thread_position_in_grid]]) {
    out[index] = lhs[index] + rhs[index];
}

// Fused reduction of 4 split-K partial slices `[4, count]` added onto `x` in FP32.
kernel void add_splitk4(device float* x [[buffer(0)]],
                        device const float* partials [[buffer(1)]],
                        constant uint& count [[buffer(2)]],
                        uint index [[thread_position_in_grid]]) {
#pragma clang fp reassociate(off)
    if (index >= count) {
        return;
    }
    const ulong s = ulong(count);
    const ulong i = ulong(index);
    const float s01 = partials[i] + partials[i + s];
    const float s23 = partials[i + 2ul * s] + partials[i + 3ul * s];
    x[i] = x[i] + (s01 + s23);
}

// SiLU(gate) * linear, the gated feed-forward combine.
kernel void swiglu_mul(device const float* gate [[buffer(0)]],
                       device const float* linear [[buffer(1)]],
                       device float* out [[buffer(2)]],
                       uint index [[thread_position_in_grid]]) {
    float g = gate[index];
    out[index] = (g / (1.0f + exp(-g))) * linear[index];
}

// Fused FP32 SwiGLU directly into a padded FP16 activation buffer.
//
// Eliminates writing/reading `scratch.act` and the subsequent `f32_to_f16` pass
// on Metal 4 tensor paths where `q4_matmul_tensor` outputs FP32 directly with
// zero register overhead.
kernel void swiglu_f32_to_f16(device const float* gate [[buffer(0)]],
                              device const float* linear [[buffer(1)]],
                              device half* out [[buffer(2)]],
                              constant uint3& dims [[buffer(3)]],  // (rows, cols, padded_rows)
                              uint3 grid [[threadgroup_position_in_grid]],
                              uint3 tid [[thread_position_in_threadgroup]]) {
    const uint row = grid.y;
    const uint col = (grid.x * 64u + tid.x) * 4u;
    if (row >= dims.z || col >= dims.y) {
        return;
    }
    const ulong base = ulong(row) * ulong(dims.y) + ulong(col);
    if (col + 3u < dims.y) {
        if (row >= dims.x) {
            *(device half4*)(out + base) = half4(0.0h);
            return;
        }
        const float4 g = *(const device float4*)(gate + base);
        const float4 u = *(const device float4*)(linear + base);
        const float4 v = (g / (1.0f + exp(-g))) * u;
        *(device half4*)(out + base) = half4(clamp(v, float4(-65504.0f), float4(65504.0f)));
        return;
    }
    for (uint i = 0u; i < 4u && col + i < dims.y; ++i) {
        if (row >= dims.x) {
            out[base + i] = half(0.0h);
        } else {
            const float g = gate[base + i];
            const float v = (g / (1.0f + exp(-g))) * linear[base + i];
            out[base + i] = half(clamp(v, -65504.0f, 65504.0f));
        }
    }
}

// Fused BF16 SwiGLU directly into a padded FP16 activation buffer.
//
// Reads BF16 `gate` and `linear` (`[rows, cols]`), computes `SiLU(gate) * linear`
// in FP32, clamps to finite FP16 range to prevent Inf/NaN overflow, and writes
// `[padded_rows, cols]` half values (with zero-padded tail rows for tensor tiles).
kernel void swiglu_bf16_to_f16(device const ushort* gate [[buffer(0)]],
                               device const ushort* linear [[buffer(1)]],
                               device half* out [[buffer(2)]],
                               constant uint3& dims [[buffer(3)]],  // (rows, cols, padded_rows)
                               uint3 grid [[threadgroup_position_in_grid]],
                               uint3 tid [[thread_position_in_threadgroup]]) {
    const uint row = grid.y;
    const uint col = (grid.x * 64u + tid.x) * 4u;
    if (row >= dims.z || col >= dims.y) {
        return;
    }
    const ulong base = ulong(row) * ulong(dims.y) + ulong(col);
    if (col + 3u < dims.y) {
        if (row >= dims.x) {
            *(device half4*)(out + base) = half4(0.0h);
            return;
        }
        const ushort4 gb = *(const device ushort4*)(gate + base);
        const ushort4 ub = *(const device ushort4*)(linear + base);
        const float4 g = as_type<float4>(uint4(gb) << 16u);
        const float4 u = as_type<float4>(uint4(ub) << 16u);
        const float4 v = (g / (1.0f + exp(-g))) * u;
        *(device half4*)(out + base) = half4(clamp(v, float4(-65504.0f), float4(65504.0f)));
        return;
    }
    for (uint i = 0u; i < 4u && col + i < dims.y; ++i) {
        if (row >= dims.x) {
            out[base + i] = half(0.0h);
        } else {
            const float g = as_type<float>(uint(gate[base + i]) << 16u);
            const float u = as_type<float>(uint(linear[base + i]) << 16u);
            const float v = (g / (1.0f + exp(-g))) * u;
            out[base + i] = half(clamp(v, -65504.0f, 65504.0f));
        }
    }
}

// plain * sigmoid(gate), the attention output gate.
kernel void mul_sigmoid(device const float* plain [[buffer(0)]],
                        device const float* gate [[buffer(1)]],
                        device float* out [[buffer(2)]],
                        uint index [[thread_position_in_grid]]) {
    out[index] = plain[index] / (1.0f + exp(-gate[index]));
}

// Fused `plain * sigmoid(gate)` directly into a tile-padded FP16 activation buffer
// `[padded_rows, cols]` (zero-padding tail rows `[rows .. padded_rows)`).
// Eliminates writing/reading FP32 `scratch.attn_out` and the trailing `f32_to_f16` pass.
kernel void mul_sigmoid_to_f16(device const float* plain [[buffer(0)]],
                               device const float* gate [[buffer(1)]],
                               device half* out [[buffer(2)]],
                               constant uint3& dims [[buffer(3)]], // (rows, cols, padded_rows)
                               uint3 grid [[threadgroup_position_in_grid]],
                               uint3 tid [[thread_position_in_threadgroup]]) {
    const uint row = grid.y;
    const uint col = (grid.x * 64u + tid.x) * 4u;
    if (row >= dims.z || col >= dims.y) {
        return;
    }
    const ulong base = ulong(row) * ulong(dims.y) + ulong(col);
    if (col + 3u < dims.y) {
        if (row >= dims.x) {
            *reinterpret_cast<device half4*>(out + base) = half4(0.0h);
            return;
        }
        const float4 p = *reinterpret_cast<const device float4*>(plain + base);
        const float4 g = *reinterpret_cast<const device float4*>(gate + base);
        const float4 v = p / (1.0f + exp(-g));
        *reinterpret_cast<device half4*>(out + base) =
            half4(clamp(v, float4(-65504.0f), float4(65504.0f)));
        return;
    }
    for (uint i = 0u; i < 4u && col + i < dims.y; ++i) {
        if (row >= dims.x) {
            out[base + i] = half(0.0h);
        } else {
            const float v = plain[base + i] / (1.0f + exp(-gate[base + i]));
            out[base + i] = half(clamp(v, -65504.0f, 65504.0f));
        }
    }
}

// Fused `plain * sigmoid(gate)` writing padded FP16 activations `[padded_rows, cols]`
// plus per-64-element FP32 group row sums `[cols / 64, 16]` for `q4_matmul_skinny_f16`.
kernel void mul_sigmoid_to_f16_rowsums(device const float* plain [[buffer(0)]],
                                       device const float* gate [[buffer(1)]],
                                       device half* out_half [[buffer(2)]],
                                       device float* row_sums [[buffer(3)]],
                                       constant uint3& dims [[buffer(4)]], // (rows, cols, padded_rows)
                                       uint2 tgpig [[threadgroup_position_in_grid]],
                                       uint lane [[thread_index_in_threadgroup]]) {
    const uint rows = dims.x;
    const uint cols = dims.y;
    const uint padded_rows = dims.z;
    const uint row = tgpig.y;
    const uint groups = cols >> 6u;
    const uint g = tgpig.x * 4u + (lane >> 4u);
    const uint sub = lane & 15u;
    if (row >= padded_rows || (cols & 63u) != 0u) {
        return;
    }

    float4 v = float4(0.0f);
    if (row < rows && g < groups) {
        const ulong base = ulong(row) * ulong(cols) + ulong(g * 64u + sub * 4u);
        const float4 p = *reinterpret_cast<const device float4*>(plain + base);
        const float4 gt = *reinterpret_cast<const device float4*>(gate + base);
        v = p / (1.0f + exp(-gt));
    }
    float gsum = (v.x + v.y) + (v.z + v.w);
    gsum += simd_shuffle_xor(gsum, ushort(1));
    gsum += simd_shuffle_xor(gsum, ushort(2));
    gsum += simd_shuffle_xor(gsum, ushort(4));
    gsum += simd_shuffle_xor(gsum, ushort(8));

    if (g < groups) {
        const ulong hbase = ulong(row) * ulong(cols) + ulong(g * 64u + sub * 4u);
        *reinterpret_cast<device half4*>(out_half + hbase) =
            (row < rows) ? half4(clamp(v, float4(-65504.0f), float4(65504.0f))) : half4(0.0h);
        if (sub == 0u) {
            row_sums[g * 16u + row] = (row < rows) ? gsum : 0.0f;
        }
    }
}

// The simdgroups one threadgroup may hold.
//
// The simdgroups' partials are staged in threadgroup memory, and the array is
// sized by the most simdgroups a threadgroup can hold, so the kernel is safe
// at any threadgroup width the device allows.
constant uint RMSNORM_MAX_SIMDGROUPS = 32;

// RMSNorm over the last dimension. The threadgroup folds one row.
//
// `shape` is (width, rows) and `eps` is the norm epsilon.
//
// # The threadgroup owns one row
//
// The row a threadgroup owns is `width` wide, and the threadgroup's `threads`
// threads split the row between them: thread `t` takes the elements `t`,
// `t + threads`, `t + 2 * threads`, and so on. The threadgroup's load
// therefore reads consecutive floats, and a row's traffic is the row's.
//
// # The threadgroup is wider than a simdgroup
//
// This kernel gave one simdgroup to each row before, so a decode's single row
// of five thousand and twenty floats was folded by thirty-two lanes while the
// device's other cores had nothing to do. Each lane's fold was a chain of
// `ceil(width / 32)` steps, and each step waits on its own load, so the row's
// cost was the chain's latency: the machine had the lanes to fold the row in
// parallel the whole time.
//
// The threadgroup folds the row now, so the chain is `ceil(width / threads)`
// steps long and the device's cores carry the rest of the row beside it.
// The measurement that asked for this put the decode's norm at fifty-four and
// a half microseconds on a five thousand and twenty wide row, and the wide
// fold at six and a half.
//
// # The reduction is a tree, and the tree is the point
//
// Each lane folds its own elements in order, `simd_sum` folds the simdgroup
// around it, and the simdgroups' partials are added in order. The sum is a
// tree rather than a chain. The order of the sum changes, so the result
// differs from the old kernel's in the last bits: the two agree to a
// tolerance rather than bit for bit, which is what the user's ruling D-12
// states.
//
// The two passes are the old kernel's two passes: the sum, then the scale.
// The row is read twice, and the second read hits the cache.
kernel void rmsnorm(device const float* x [[buffer(0)]],
                    device const float* weight [[buffer(1)]],
                    device float* out [[buffer(2)]],
                    constant uint2& shape [[buffer(3)]],
                    constant float& eps [[buffer(4)]],
                    uint row [[threadgroup_position_in_grid]],
                    uint lane [[thread_position_in_threadgroup]],
                    uint threads [[threads_per_threadgroup]]) {
    uint width = shape.x;
    if (row >= shape.y) {
        return;
    }
    device const float* src = x + row * width;
    device float* dst = out + row * width;
    threadgroup float simd_totals[RMSNORM_MAX_SIMDGROUPS];
    const uint num_sg = threads >> 5u;

    const bool aligned_vec4 = ((width & 3u) == 0u)
        && (((reinterpret_cast<ulong>(src)
            | reinterpret_cast<ulong>(weight)
            | reinterpret_cast<ulong>(dst)) & 15ul) == 0ul);

    if (aligned_vec4) {
        const uint vec_width = width >> 2u;
        device const float4* src4 = reinterpret_cast<device const float4*>(src);
        device const float4* weight4 = reinterpret_cast<device const float4*>(weight);
        device float4* dst4 = reinterpret_cast<device float4*>(dst);

        if (vec_width <= 3u * threads) {
            const float4 v0 = (lane < vec_width) ? src4[lane] : float4(0.0f);
            const float4 v1 = (lane + threads < vec_width) ? src4[lane + threads] : float4(0.0f);
            const float4 v2 = (lane + 2u * threads < vec_width) ? src4[lane + 2u * threads] : float4(0.0f);
            const float4 sq = fma(v0, v0, fma(v1, v1, v2 * v2));
            const float total = simd_sum((sq.x + sq.y) + (sq.z + sq.w));

            float sum = total;
            if (num_sg > 1u) {
                if ((lane & 31u) == 0u) {
                    simd_totals[lane >> 5u] = total;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint sg_lane = lane & 31u;
                sum = simd_sum(sg_lane < num_sg ? simd_totals[sg_lane] : 0.0f);
            }

            const float scale = rsqrt(sum / float(width) + eps);
            if (lane < vec_width) {
                dst4[lane] = v0 * scale * weight4[lane];
            }
            if (lane + threads < vec_width) {
                const uint idx1 = lane + threads;
                dst4[idx1] = v1 * scale * weight4[idx1];
            }
            if (lane + 2u * threads < vec_width) {
                const uint idx2 = lane + 2u * threads;
                dst4[idx2] = v2 * scale * weight4[idx2];
            }
            return;
        }

        float4 sq = float4(0.0f);
        for (uint i = lane; i < vec_width; i += threads) {
            const float4 v = src4[i];
            sq = fma(v, v, sq);
        }
        const float total = simd_sum((sq.x + sq.y) + (sq.z + sq.w));
        float sum = total;
        if (num_sg > 1u) {
            if ((lane & 31u) == 0u) {
                simd_totals[lane >> 5u] = total;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint sg_lane = lane & 31u;
            sum = simd_sum(sg_lane < num_sg ? simd_totals[sg_lane] : 0.0f);
        }

        const float scale = rsqrt(sum / float(width) + eps);
        for (uint i = lane; i < vec_width; i += threads) {
            dst4[i] = src4[i] * scale * weight4[i];
        }
        return;
    }

    float total = 0.0f;
    for (uint i = lane; i < width; i += threads) {
        float v = src[i];
        total = fma(v, v, total);
    }
    total = simd_sum(total);

    float sum = total;
    if (num_sg > 1u) {
        if ((lane & 31u) == 0u) {
            simd_totals[lane >> 5u] = total;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint sg_lane = lane & 31u;
        sum = simd_sum(sg_lane < num_sg ? simd_totals[sg_lane] : 0.0f);
    }

    float scale = rsqrt(sum / float(width) + eps);
    for (uint i = lane; i < width; i += threads) {
        dst[i] = src[i] * scale * weight[i];
    }
}

// Fused RMSNorm directly into a tile-padded FP16 activation buffer `[padded_rows, width]`
// (zero-padding rows `[rows .. padded_rows)`). Eliminates `scratch.normed` FP32 traffic
// and the subsequent `f32_to_f16` pass on Metal 4 BF16/FP16 prefill & verify paths.
kernel void rmsnorm_to_f16(device const float* x [[buffer(0)]],
                           device const float* weight [[buffer(1)]],
                           device half* out [[buffer(2)]],
                           constant uint3& shape [[buffer(3)]], // (width, rows, padded_rows)
                           constant float& eps [[buffer(4)]],
                           uint row [[threadgroup_position_in_grid]],
                           uint lane [[thread_position_in_threadgroup]],
                           uint threads [[threads_per_threadgroup]]) {
    const uint width = shape.x;
    const uint rows = shape.y;
    const uint padded_rows = shape.z;
    if (row >= padded_rows) {
        return;
    }
    device half* dst = out + ulong(row) * ulong(width);
    const bool aligned_vec4 = ((width & 3u) == 0u)
        && ((reinterpret_cast<ulong>(dst) & 7ul) == 0ul);
    if (row >= rows) {
        if (aligned_vec4) {
            const uint vec_width = width >> 2u;
            device half4* dst4 = reinterpret_cast<device half4*>(dst);
            for (uint i = lane; i < vec_width; i += threads) {
                dst4[i] = half4(0.0h);
            }
        } else {
            for (uint i = lane; i < width; i += threads) {
                dst[i] = half(0.0h);
            }
        }
        return;
    }

    device const float* src = x + ulong(row) * ulong(width);
    threadgroup float simd_totals[RMSNORM_MAX_SIMDGROUPS];
    const uint num_sg = threads >> 5u;

    const bool full_vec4 = aligned_vec4
        && (((reinterpret_cast<ulong>(src) | reinterpret_cast<ulong>(weight)) & 15ul) == 0ul);
    if (full_vec4) {
        const uint vec_width = width >> 2u;
        device const float4* src4 = reinterpret_cast<device const float4*>(src);
        device const float4* weight4 = reinterpret_cast<device const float4*>(weight);
        device half4* dst4 = reinterpret_cast<device half4*>(dst);

        if (vec_width <= 3u * threads) {
            const float4 v0 = (lane < vec_width) ? src4[lane] : float4(0.0f);
            const float4 v1 = (lane + threads < vec_width) ? src4[lane + threads] : float4(0.0f);
            const float4 v2 = (lane + 2u * threads < vec_width) ? src4[lane + 2u * threads] : float4(0.0f);
            const float4 sq = fma(v0, v0, fma(v1, v1, v2 * v2));
            const float total = simd_sum((sq.x + sq.y) + (sq.z + sq.w));
            float sum = total;
            if (num_sg > 1u) {
                if ((lane & 31u) == 0u) {
                    simd_totals[lane >> 5u] = total;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint sg_lane = lane & 31u;
                sum = simd_sum(sg_lane < num_sg ? simd_totals[sg_lane] : 0.0f);
            }
            const float scale = rsqrt(sum / float(width) + eps);
            if (lane < vec_width) {
                dst4[lane] = half4(clamp(v0 * scale * weight4[lane], float4(-65504.0f), float4(65504.0f)));
            }
            if (lane + threads < vec_width) {
                const uint idx1 = lane + threads;
                dst4[idx1] = half4(clamp(v1 * scale * weight4[idx1], float4(-65504.0f), float4(65504.0f)));
            }
            if (lane + 2u * threads < vec_width) {
                const uint idx2 = lane + 2u * threads;
                dst4[idx2] = half4(clamp(v2 * scale * weight4[idx2], float4(-65504.0f), float4(65504.0f)));
            }
            return;
        }

        float4 sq = float4(0.0f);
        for (uint i = lane; i < vec_width; i += threads) {
            const float4 v = src4[i];
            sq = fma(v, v, sq);
        }
        const float total = simd_sum((sq.x + sq.y) + (sq.z + sq.w));
        float sum = total;
        if (num_sg > 1u) {
            if ((lane & 31u) == 0u) {
                simd_totals[lane >> 5u] = total;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint sg_lane = lane & 31u;
            sum = simd_sum(sg_lane < num_sg ? simd_totals[sg_lane] : 0.0f);
        }
        const float scale = rsqrt(sum / float(width) + eps);
        for (uint i = lane; i < vec_width; i += threads) {
            dst4[i] = half4(clamp(src4[i] * scale * weight4[i], float4(-65504.0f), float4(65504.0f)));
        }
        return;
    }

    float partial = 0.0f;
    for (uint i = lane; i < width; i += threads) {
        const float v = src[i];
        partial = fma(v, v, partial);
    }
    const float total = simd_sum(partial);
    float sum = total;
    if (num_sg > 1u) {
        if ((lane & 31u) == 0u) {
            simd_totals[lane >> 5u] = total;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint sg_lane = lane & 31u;
        sum = simd_sum(sg_lane < num_sg ? simd_totals[sg_lane] : 0.0f);
    }
    const float scale = rsqrt(sum / float(width) + eps);
    for (uint i = lane; i < width; i += threads) {
        dst[i] = half(clamp(src[i] * scale * weight[i], -65504.0f, 65504.0f));
    }
}

template <bool SPLITK4>
inline float4 add_residual_vec4(float4 xv,
                                device const float4* res4,
                                uint idx,
                                ulong s4) {
#pragma clang fp reassociate(off)
    if constexpr (SPLITK4) {
        const ulong u = ulong(idx);
        const float4 s01 = res4[u] + res4[u + s4];
        const float4 s23 = res4[u + 2ul * s4] + res4[u + 3ul * s4];
        return xv + (s01 + s23);
    } else {
        return xv + res4[idx];
    }
}

template <bool FUSE_ADD, bool SPLITK4 = false>
inline void rmsnorm_to_f16_rowsums_impl(device float* x_rw,
                                        device const float* x_ro,
                                        device const float* residual,
                                        device const float* weight,
                                        device half* out_half,
                                        device float* row_sums,
                                        constant uint3& shape, // (width, rows, padded_rows)
                                        constant float& eps,
                                        threadgroup float* simd_totals,
                                        uint row,
                                        uint lane,
                                        uint threads) {
    const uint width = shape.x;
    const uint rows = shape.y;
    const uint padded_rows = shape.z;
    if (row >= padded_rows || width == 0u || (width & 63u) != 0u) {
        return;
    }

    const uint vec_width = width >> 2u;
    const uint groups = width >> 6u;
    const uint sub = lane & 15u;
    device half4* dst_half4 = reinterpret_cast<device half4*>(out_half + ulong(row) * ulong(width));

    if (row >= rows) {
        for (uint i = lane; i < vec_width; i += threads) {
            dst_half4[i] = half4(0.0h);
            if (sub == 0u) {
                row_sums[(i >> 4u) * 16u + row] = 0.0f;
            }
        }
        return;
    }

    const uint num_sg = threads >> 5u;
    device const float4* weight4 = reinterpret_cast<device const float4*>(weight);

    if constexpr (FUSE_ADD) {
        device float4* x4 = reinterpret_cast<device float4*>(x_rw + ulong(row) * ulong(width));
        device const float4* res4 =
            reinterpret_cast<device const float4*>(residual + ulong(row) * ulong(width));
        const ulong s4 = ulong(rows) * ulong(vec_width);

        if (vec_width <= 3u * threads) {
            float4 v0 = float4(0.0f);
            float4 v1 = float4(0.0f);
            float4 v2 = float4(0.0f);
            if (lane < vec_width) {
                v0 = add_residual_vec4<SPLITK4>(x4[lane], res4, lane, s4);
                x4[lane] = v0;
            }
            if (lane + threads < vec_width) {
                const uint idx1 = lane + threads;
                v1 = add_residual_vec4<SPLITK4>(x4[idx1], res4, idx1, s4);
                x4[idx1] = v1;
            }
            if (lane + 2u * threads < vec_width) {
                const uint idx2 = lane + 2u * threads;
                v2 = add_residual_vec4<SPLITK4>(x4[idx2], res4, idx2, s4);
                x4[idx2] = v2;
            }
            const float4 sq = fma(v0, v0, fma(v1, v1, v2 * v2));
            const float total = simd_sum((sq.x + sq.y) + (sq.z + sq.w));
            float sum = total;
            if (num_sg > 1u) {
                if ((lane & 31u) == 0u) {
                    simd_totals[lane >> 5u] = total;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint sg_lane = lane & 31u;
                sum = simd_sum(sg_lane < num_sg ? simd_totals[sg_lane] : 0.0f);
            }
            const float scale = rsqrt(sum / float(width) + eps);

            const float4 o0 = (lane < vec_width) ? (v0 * scale * weight4[lane]) : float4(0.0f);
            float gs0 = (o0.x + o0.y) + (o0.z + o0.w);
            gs0 += simd_shuffle_xor(gs0, ushort(1));
            gs0 += simd_shuffle_xor(gs0, ushort(2));
            gs0 += simd_shuffle_xor(gs0, ushort(4));
            gs0 += simd_shuffle_xor(gs0, ushort(8));
            if (lane < vec_width) {
                dst_half4[lane] = half4(clamp(o0, float4(-65504.0f), float4(65504.0f)));
                if (sub == 0u) {
                    row_sums[(lane >> 4u) * 16u + row] = gs0;
                }
            }

            if (threads < vec_width) {
                const uint idx1 = lane + threads;
                const float4 o1 = (idx1 < vec_width) ? (v1 * scale * weight4[idx1]) : float4(0.0f);
                float gs1 = (o1.x + o1.y) + (o1.z + o1.w);
                gs1 += simd_shuffle_xor(gs1, ushort(1));
                gs1 += simd_shuffle_xor(gs1, ushort(2));
                gs1 += simd_shuffle_xor(gs1, ushort(4));
                gs1 += simd_shuffle_xor(gs1, ushort(8));
                if (idx1 < vec_width) {
                    dst_half4[idx1] = half4(clamp(o1, float4(-65504.0f), float4(65504.0f)));
                    if (sub == 0u) {
                        row_sums[(idx1 >> 4u) * 16u + row] = gs1;
                    }
                }
            }

            if (2u * threads < vec_width) {
                const uint idx2 = lane + 2u * threads;
                const float4 o2 = (idx2 < vec_width) ? (v2 * scale * weight4[idx2]) : float4(0.0f);
                float gs2 = (o2.x + o2.y) + (o2.z + o2.w);
                gs2 += simd_shuffle_xor(gs2, ushort(1));
                gs2 += simd_shuffle_xor(gs2, ushort(2));
                gs2 += simd_shuffle_xor(gs2, ushort(4));
                gs2 += simd_shuffle_xor(gs2, ushort(8));
                if (idx2 < vec_width) {
                    dst_half4[idx2] = half4(clamp(o2, float4(-65504.0f), float4(65504.0f)));
                    if (sub == 0u) {
                        row_sums[(idx2 >> 4u) * 16u + row] = gs2;
                    }
                }
            }
            return;
        }

        float4 sq = float4(0.0f);
        for (uint i = lane; i < vec_width; i += threads) {
            const float4 v = add_residual_vec4<SPLITK4>(x4[i], res4, i, s4);
            x4[i] = v;
            sq = fma(v, v, sq);
        }
        const float total = simd_sum((sq.x + sq.y) + (sq.z + sq.w));
        float sum = total;
        if (num_sg > 1u) {
            if ((lane & 31u) == 0u) {
                simd_totals[lane >> 5u] = total;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint sg_lane = lane & 31u;
            sum = simd_sum(sg_lane < num_sg ? simd_totals[sg_lane] : 0.0f);
        }
        const float scale = rsqrt(sum / float(width) + eps);
        for (uint base = 0u; base < vec_width; base += threads) {
            const uint i = base + lane;
            const float4 o = (i < vec_width) ? (x4[i] * scale * weight4[i]) : float4(0.0f);
            float gs = (o.x + o.y) + (o.z + o.w);
            gs += simd_shuffle_xor(gs, ushort(1));
            gs += simd_shuffle_xor(gs, ushort(2));
            gs += simd_shuffle_xor(gs, ushort(4));
            gs += simd_shuffle_xor(gs, ushort(8));
            if (i < vec_width) {
                dst_half4[i] = half4(clamp(o, float4(-65504.0f), float4(65504.0f)));
                if (sub == 0u && (i >> 4u) < groups) {
                    row_sums[(i >> 4u) * 16u + row] = gs;
                }
            }
        }
        return;
    }

    device const float4* src4 =
        reinterpret_cast<device const float4*>(x_ro + ulong(row) * ulong(width));
    if (vec_width <= 3u * threads) {
        const float4 v0 = (lane < vec_width) ? src4[lane] : float4(0.0f);
        const float4 v1 = (lane + threads < vec_width) ? src4[lane + threads] : float4(0.0f);
        const float4 v2 = (lane + 2u * threads < vec_width) ? src4[lane + 2u * threads] : float4(0.0f);
        const float4 sq = fma(v0, v0, fma(v1, v1, v2 * v2));
        const float total = simd_sum((sq.x + sq.y) + (sq.z + sq.w));
        float sum = total;
        if (num_sg > 1u) {
            if ((lane & 31u) == 0u) {
                simd_totals[lane >> 5u] = total;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint sg_lane = lane & 31u;
            sum = simd_sum(sg_lane < num_sg ? simd_totals[sg_lane] : 0.0f);
        }
        const float scale = rsqrt(sum / float(width) + eps);

        const float4 o0 = (lane < vec_width) ? (v0 * scale * weight4[lane]) : float4(0.0f);
        float gs0 = (o0.x + o0.y) + (o0.z + o0.w);
        gs0 += simd_shuffle_xor(gs0, ushort(1));
        gs0 += simd_shuffle_xor(gs0, ushort(2));
        gs0 += simd_shuffle_xor(gs0, ushort(4));
        gs0 += simd_shuffle_xor(gs0, ushort(8));
        if (lane < vec_width) {
            dst_half4[lane] = half4(clamp(o0, float4(-65504.0f), float4(65504.0f)));
            if (sub == 0u) {
                row_sums[(lane >> 4u) * 16u + row] = gs0;
            }
        }

        if (threads < vec_width) {
            const uint idx1 = lane + threads;
            const float4 o1 = (idx1 < vec_width) ? (v1 * scale * weight4[idx1]) : float4(0.0f);
            float gs1 = (o1.x + o1.y) + (o1.z + o1.w);
            gs1 += simd_shuffle_xor(gs1, ushort(1));
            gs1 += simd_shuffle_xor(gs1, ushort(2));
            gs1 += simd_shuffle_xor(gs1, ushort(4));
            gs1 += simd_shuffle_xor(gs1, ushort(8));
            if (idx1 < vec_width) {
                dst_half4[idx1] = half4(clamp(o1, float4(-65504.0f), float4(65504.0f)));
                if (sub == 0u) {
                    row_sums[(idx1 >> 4u) * 16u + row] = gs1;
                }
            }
        }

        if (2u * threads < vec_width) {
            const uint idx2 = lane + 2u * threads;
            const float4 o2 = (idx2 < vec_width) ? (v2 * scale * weight4[idx2]) : float4(0.0f);
            float gs2 = (o2.x + o2.y) + (o2.z + o2.w);
            gs2 += simd_shuffle_xor(gs2, ushort(1));
            gs2 += simd_shuffle_xor(gs2, ushort(2));
            gs2 += simd_shuffle_xor(gs2, ushort(4));
            gs2 += simd_shuffle_xor(gs2, ushort(8));
            if (idx2 < vec_width) {
                dst_half4[idx2] = half4(clamp(o2, float4(-65504.0f), float4(65504.0f)));
                if (sub == 0u) {
                    row_sums[(idx2 >> 4u) * 16u + row] = gs2;
                }
            }
        }
        return;
    }

    float4 sq = float4(0.0f);
    for (uint i = lane; i < vec_width; i += threads) {
        const float4 v = src4[i];
        sq = fma(v, v, sq);
    }
    const float total = simd_sum((sq.x + sq.y) + (sq.z + sq.w));
    float sum = total;
    if (num_sg > 1u) {
        if ((lane & 31u) == 0u) {
            simd_totals[lane >> 5u] = total;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint sg_lane = lane & 31u;
        sum = simd_sum(sg_lane < num_sg ? simd_totals[sg_lane] : 0.0f);
    }
    const float scale = rsqrt(sum / float(width) + eps);
    for (uint base = 0u; base < vec_width; base += threads) {
        const uint i = base + lane;
        const float4 o = (i < vec_width) ? (src4[i] * scale * weight4[i]) : float4(0.0f);
        float gs = (o.x + o.y) + (o.z + o.w);
        gs += simd_shuffle_xor(gs, ushort(1));
        gs += simd_shuffle_xor(gs, ushort(2));
        gs += simd_shuffle_xor(gs, ushort(4));
        gs += simd_shuffle_xor(gs, ushort(8));
        if (i < vec_width) {
            dst_half4[i] = half4(clamp(o, float4(-65504.0f), float4(65504.0f)));
            if (sub == 0u && (i >> 4u) < groups) {
                row_sums[(i >> 4u) * 16u + row] = gs;
            }
        }
    }
}

kernel void rmsnorm_to_f16_rowsums(device const float* x [[buffer(0)]],
                                   device const float* weight [[buffer(1)]],
                                   device half* out_half [[buffer(2)]],
                                   device float* row_sums [[buffer(3)]],
                                   constant uint3& shape [[buffer(4)]],
                                   constant float& eps [[buffer(5)]],
                                   uint row [[threadgroup_position_in_grid]],
                                   uint lane [[thread_position_in_threadgroup]],
                                   uint threads [[threads_per_threadgroup]]) {
    threadgroup float simd_totals[RMSNORM_MAX_SIMDGROUPS];
    rmsnorm_to_f16_rowsums_impl<false>(
        nullptr, x, nullptr, weight, out_half, row_sums, shape, eps, simd_totals, row, lane, threads
    );
}

kernel void add_rmsnorm_to_f16_rowsums(device float* x [[buffer(0)]],
                                       device const float* residual [[buffer(1)]],
                                       device const float* weight [[buffer(2)]],
                                       device half* out_half [[buffer(3)]],
                                       device float* row_sums [[buffer(4)]],
                                       constant uint3& shape [[buffer(5)]],
                                       constant float& eps [[buffer(6)]],
                                       uint row [[threadgroup_position_in_grid]],
                                       uint lane [[thread_position_in_threadgroup]],
                                       uint threads [[threads_per_threadgroup]]) {
    threadgroup float simd_totals[RMSNORM_MAX_SIMDGROUPS];
    rmsnorm_to_f16_rowsums_impl<true, false>(
        x, nullptr, residual, weight, out_half, row_sums, shape, eps, simd_totals, row, lane, threads
    );
}

kernel void add_rmsnorm_splitk4_to_f16_rowsums(device float* x [[buffer(0)]],
                                               device const float* partials [[buffer(1)]],
                                               device const float* weight [[buffer(2)]],
                                               device half* out_half [[buffer(3)]],
                                               device float* row_sums [[buffer(4)]],
                                               constant uint3& shape [[buffer(5)]],
                                               constant float& eps [[buffer(6)]],
                                               uint row [[threadgroup_position_in_grid]],
                                               uint lane [[thread_position_in_threadgroup]],
                                               uint threads [[threads_per_threadgroup]]) {
    threadgroup float simd_totals[RMSNORM_MAX_SIMDGROUPS];
    rmsnorm_to_f16_rowsums_impl<true, true>(
        x, nullptr, partials, weight, out_half, row_sums, shape, eps, simd_totals, row, lane, threads
    );
}

// First pass of argmax: coalesced strided scan per lane with exact smallest-index
// tie-breaking, writing (value, index) pairs.
kernel void argmax_partial(device const float* x [[buffer(0)]],
                           device float* partial_value [[buffer(1)]],
                           device uint* partial_index [[buffer(2)]],
                           constant uint2& shape_threads [[buffer(3)]],  // (count, threads)
                           uint lane [[thread_position_in_grid]]) {
    uint count = shape_threads.x;
    uint threads = shape_threads.y;
    if (lane >= threads) {
        return;
    }
    float best = -INFINITY;
    uint best_index = 0;
    uint i = lane;
    const uint step4 = threads * 4u;
    for (; i + threads * 3u < count; i += step4) {
        uint i0 = i;
        uint i1 = i + threads;
        uint i2 = i + threads * 2u;
        uint i3 = i + threads * 3u;
        float v0 = x[i0];
        float v1 = x[i1];
        float v2 = x[i2];
        float v3 = x[i3];
        if (v0 > best || (v0 == best && i0 < best_index)) {
            best = v0;
            best_index = i0;
        }
        if (v1 > best || (v1 == best && i1 < best_index)) {
            best = v1;
            best_index = i1;
        }
        if (v2 > best || (v2 == best && i2 < best_index)) {
            best = v2;
            best_index = i2;
        }
        if (v3 > best || (v3 == best && i3 < best_index)) {
            best = v3;
            best_index = i3;
        }
    }
    for (; i < count; i += threads) {
        float v = x[i];
        if (v > best || (v == best && i < best_index)) {
            best = v;
            best_index = i;
        }
    }
    partial_value[lane] = best;
    partial_index[lane] = best_index;
}

// Second pass of argmax: a single lane reduces the partials with exact
// smallest-index tie-breaking.
kernel void argmax_final(device const float* partial_value [[buffer(0)]],
                         device const uint* partial_index [[buffer(1)]],
                         device uint* out_index [[buffer(2)]],
                         device float* out_value [[buffer(3)]],
                         constant uint& partial_count [[buffer(4)]],
                         uint lane [[thread_position_in_grid]]) {
    if (lane != 0) {
        return;
    }
    float best = -INFINITY;
    uint best_index = 0;
    for (uint i = 0; i < partial_count; ++i) {
        float v = partial_value[i];
        uint idx = partial_index[i];
        if (v > best || (v == best && idx < best_index)) {
            best = v;
            best_index = idx;
        }
    }
    out_index[0] = best_index;
    out_value[0] = best;
}

struct RopeQTreeParams {
    uint heads;
    uint head_dim;
    uint tokens;
    uint rotary_dim;
    uint rotary_angle;
    float theta_base;
    uint depths[16];
};

// Per-row scalar RoPE on queries `[tokens, heads, head_dim]` for speculative
// draft trees (`tokens <= 16`), where row `t` rotates at `rotary_angle + depths[t]`.
kernel void rope_q_tree(device const float* qg [[buffer(0)]],
                        device float* out [[buffer(1)]],
                        constant RopeQTreeParams& p [[buffer(2)]],
                        uint index [[thread_position_in_grid]]) {
    uint tokens = p.tokens;
    uint rotary_dim = p.rotary_dim;
    uint span = p.head_dim;
    if (tokens > 16u || index >= tokens * p.heads * span) {
        return;
    }
    uint i = index % span;
    uint rest = index / span;
    uint t = rest / p.heads;
    uint base = rest * span + i;

    uint rot_half = rotary_dim / 2u;
    if (i >= rotary_dim) {
        out[base] = qg[base];
        return;
    }
    if (i >= rot_half) {
        return;
    }
    float pos = float(p.rotary_angle + p.depths[t]);
    float freq = pos * pow(p.theta_base, -2.0f * float(i) / float(rotary_dim));
    float c = cos(freq);
    float s = sin(freq);
    float x0 = qg[base];
    float x1 = qg[base + rot_half];
    out[base] = x0 * c - x1 * s;
    out[base + rot_half] = x0 * s + x1 * c;
}

// Minimal 1-thread GPU residency keep-alive touch.
// Paired with `use_resources(..., Read)` on live resident weight/KV buffers so
// macOS AGX keeps large allocations wired across idle gaps between requests.
kernel void gpu_keepalive_touch(device uint* counter [[buffer(0)]]) {
    counter[0] += 1u;
}

// Bounded 1-thread GPU awake-spin for mid-graph host steps (`HostStepGpuMode::Awake`).
// Polls a host-written atomic status word (`0 = PENDING`, `1 = READY`, `2 = ABORT`)
// with `memory_order_relaxed`, strictly bounded by `max_spin_iters` so the GPU can
// never deadlock even if never signaled.
kernel void host_step_awake_spin(
    device atomic_uint* status [[buffer(0)]],
    device uint* observed [[buffer(1)]],
    constant uint& max_spin_iters [[buffer(2)]]) {
    for (uint iter = 0; iter < max_spin_iters; ++iter) {
        uint val = atomic_load_explicit(status, memory_order_relaxed);
        if (val != 0u) {
            observed[0] = val;
            observed[1] = iter;
            observed[2] = 0u;
            return;
        }
    }
    observed[0] = 0u;
    observed[1] = max_spin_iters;
    observed[2] = 1u;
}

// Concatenate two row-major `[rows, width]` float32 tensors along the last
// dimension into `[rows, 2 * width]`:
//   out[row, 0..width]         = a[row, 0..width]
//   out[row, width..2 * width] = b[row, 0..width]
kernel void concat2_f32(device const float* a [[buffer(0)]],
                        device const float* b [[buffer(1)]],
                        device float* out [[buffer(2)]],
                        constant uint2& dims [[buffer(3)]],
                        uint index [[thread_position_in_grid]]) {
    const uint rows = dims.x;
    const uint width = dims.y;
    const uint total = rows * width;
    if (index >= total) {
        return;
    }
    const uint row = index / width;
    const uint col = index - row * width;
    const uint dst_base = row * (width * 2u) + col;
    out[dst_base] = a[index];
    out[dst_base + width] = b[index];
}

struct ClampedSquaredReluParams {
    uint len;
    float clamp_scale;
    uint pad0;
    uint pad1;
};

// In-place FP32 Clamped Squared ReLU: `(clamp_scale * tanh(max(x, 0) / clamp_scale))^2`.
// Matches `mxfp4_clamped_sq_relu` bit-for-bit across all regimes (zero for x <= 0,
// 5th-order Taylor for r < 0.0625, exact saturation for r >= 15.0, NaN-preserving).
kernel void clamped_squared_relu_f32(device float* data [[buffer(0)]],
                                     constant ClampedSquaredReluParams& params [[buffer(1)]],
                                     uint index [[thread_position_in_grid]]) {
    if (index >= params.len) {
        return;
    }
    const float x = data[index];
    if (isnan(x)) {
        return;
    }
    if (x <= 0.0f) {
        data[index] = 0.0f;
        return;
    }
    const float c = params.clamp_scale;
    const float r = x / c;
    float t;
    if (r < 0.0625f) {
        const float r2 = r * r;
        t = fma(r * r2, fma(r2, 2.0f / 15.0f, -1.0f / 3.0f), r);
    } else if (r >= 15.0f) {
        t = 1.0f;
    } else {
        t = precise::tanh(r);
    }
    const float v = c * t;
    data[index] = v * v;
}

// ---------------------------------------------------------------------------
// Single-CB MTP GPU Bridge: Embed Gather + Copy Hidden State (`_r1_f32`)
// ---------------------------------------------------------------------------

struct EmbedGatherCopyHiddenParams {
    uint vocab_size;
    uint hidden_size;
    uint groups_per_row;
    uint src_tok_idx;
    uint src_h_row;
    uint dst_h_row;
    uint draft_step_idx;
    uint write_draft_tok;
};

inline float core_bf16_to_f32(ushort bits) {
    return as_type<float>(uint(bits) << 16u);
}

inline uint core_resolve_and_record_tok(device const uint* sampled_tok_buf,
                                        device uint* draft_tokens_out,
                                        constant EmbedGatherCopyHiddenParams& p,
                                        uint gid) {
    uint tok = sampled_tok_buf[p.src_tok_idx];
    if (tok >= p.vocab_size) {
        tok = 0u;
    }
    if (p.write_draft_tok != 0u && gid == 0u) {
        draft_tokens_out[p.draft_step_idx] = tok;
    }
    return tok;
}

inline void core_copy_hidden_row(device const float* h_src,
                                 device float* h_dst,
                                 constant EmbedGatherCopyHiddenParams& p,
                                 uint gid) {
    if (h_src == h_dst && p.src_h_row == p.dst_h_row) {
        return;
    }
    ulong src_idx = ulong(p.src_h_row) * ulong(p.hidden_size) + ulong(gid);
    ulong dst_idx = ulong(p.dst_h_row) * ulong(p.hidden_size) + ulong(gid);
    h_dst[dst_idx] = h_src[src_idx];
}

kernel void embed_gather_copy_hidden_q8_r1_f32(device const uint* packed [[buffer(0)]],
                                               device const ushort* scales [[buffer(1)]],
                                               device const ushort* biases [[buffer(2)]],
                                               device const uint* sampled_tok_buf [[buffer(3)]],
                                               device float* emb_out [[buffer(4)]],
                                               device const float* h_src [[buffer(5)]],
                                               device float* h_dst [[buffer(6)]],
                                               device uint* draft_tokens_out [[buffer(7)]],
                                               constant EmbedGatherCopyHiddenParams& p [[buffer(8)]],
                                               uint gid [[thread_position_in_grid]]) {
    if (gid >= p.hidden_size) {
        return;
    }
    uint tok = core_resolve_and_record_tok(sampled_tok_buf, draft_tokens_out, p, gid);
    device const uchar* rbytes =
        reinterpret_cast<device const uchar*>(packed) + ulong(tok) * ulong(p.hidden_size);
    uint q = uint(rbytes[gid]);
    ulong slot = ulong(tok) * ulong(p.groups_per_row) + ulong(gid / 64u);
    float scale = core_bf16_to_f32(scales[slot]);
    float bias = core_bf16_to_f32(biases[slot]);
    emb_out[gid] = float(q) * scale + bias;
    core_copy_hidden_row(h_src, h_dst, p, gid);
}

kernel void embed_gather_copy_hidden_q6_r1_f32(device const uint* packed [[buffer(0)]],
                                               device const ushort* scales [[buffer(1)]],
                                               device const ushort* biases [[buffer(2)]],
                                               device const uint* sampled_tok_buf [[buffer(3)]],
                                               device float* emb_out [[buffer(4)]],
                                               device const float* h_src [[buffer(5)]],
                                               device float* h_dst [[buffer(6)]],
                                               device uint* draft_tokens_out [[buffer(7)]],
                                               constant EmbedGatherCopyHiddenParams& p [[buffer(8)]],
                                               uint gid [[thread_position_in_grid]]) {
    if (gid >= p.hidden_size) {
        return;
    }
    uint tok = core_resolve_and_record_tok(sampled_tok_buf, draft_tokens_out, p, gid);
    ulong row_bytes = ulong(p.groups_per_row) * 48ul;
    device const uchar* rbytes =
        reinterpret_cast<device const uchar*>(packed) + ulong(tok) * row_bytes;
    ulong tri = ulong(gid >> 2u) * 3ul;
    uint b0 = uint(rbytes[tri + 0ul]);
    uint b1 = uint(rbytes[tri + 1ul]);
    uint b2 = uint(rbytes[tri + 2ul]);
    uint sel = gid & 3u;
    uint q = 0u;
    if (sel == 0u) {
        q = b0 & 0x3Fu;
    } else if (sel == 1u) {
        q = (b0 >> 6u) | ((b1 & 0x0Fu) << 2u);
    } else if (sel == 2u) {
        q = (b1 >> 4u) | ((b2 & 0x03u) << 4u);
    } else {
        q = b2 >> 2u;
    }
    ulong slot = ulong(tok) * ulong(p.groups_per_row) + ulong(gid / 64u);
    float scale = core_bf16_to_f32(scales[slot]);
    float bias = core_bf16_to_f32(biases[slot]);
    emb_out[gid] = float(q) * scale + bias;
    core_copy_hidden_row(h_src, h_dst, p, gid);
}

kernel void embed_gather_copy_hidden_q5_r1_f32(device const uint* packed [[buffer(0)]],
                                               device const ushort* scales [[buffer(1)]],
                                               device const ushort* biases [[buffer(2)]],
                                               device const uint* sampled_tok_buf [[buffer(3)]],
                                               device float* emb_out [[buffer(4)]],
                                               device const float* h_src [[buffer(5)]],
                                               device float* h_dst [[buffer(6)]],
                                               device uint* draft_tokens_out [[buffer(7)]],
                                               constant EmbedGatherCopyHiddenParams& p [[buffer(8)]],
                                               uint gid [[thread_position_in_grid]]) {
    if (gid >= p.hidden_size) {
        return;
    }
    uint tok = core_resolve_and_record_tok(sampled_tok_buf, draft_tokens_out, p, gid);
    ulong row_bytes = ulong(p.groups_per_row) * 40ul;
    device const uchar* rbytes =
        reinterpret_cast<device const uchar*>(packed) + ulong(tok) * row_bytes;
    ulong blk = ulong(gid >> 3u) * 5ul;
    uint b0 = uint(rbytes[blk + 0ul]);
    uint b1 = uint(rbytes[blk + 1ul]);
    uint b2 = uint(rbytes[blk + 2ul]);
    uint b3 = uint(rbytes[blk + 3ul]);
    uint b4 = uint(rbytes[blk + 4ul]);
    uint sel = gid & 7u;
    uint q = 0u;
    if (sel == 0u) {
        q = b0 & 0x1Fu;
    } else if (sel == 1u) {
        q = ((b0 >> 5u) & 0x07u) | ((b1 & 0x03u) << 3u);
    } else if (sel == 2u) {
        q = (b1 >> 2u) & 0x1Fu;
    } else if (sel == 3u) {
        q = ((b1 >> 7u) & 0x01u) | ((b2 & 0x0Fu) << 1u);
    } else if (sel == 4u) {
        q = ((b2 >> 4u) & 0x0Fu) | ((b3 & 0x01u) << 4u);
    } else if (sel == 5u) {
        q = (b3 >> 1u) & 0x1Fu;
    } else if (sel == 6u) {
        q = ((b3 >> 6u) & 0x03u) | ((b4 & 0x07u) << 2u);
    } else {
        q = (b4 >> 3u) & 0x1Fu;
    }
    ulong slot = ulong(tok) * ulong(p.groups_per_row) + ulong(gid / 64u);
    float scale = core_bf16_to_f32(scales[slot]);
    float bias = core_bf16_to_f32(biases[slot]);
    emb_out[gid] = float(q) * scale + bias;
    core_copy_hidden_row(h_src, h_dst, p, gid);
}

kernel void embed_gather_copy_hidden_q4_r1_f32(device const uint* packed [[buffer(0)]],
                                               device const ushort* scales [[buffer(1)]],
                                               device const ushort* biases [[buffer(2)]],
                                               device const uint* sampled_tok_buf [[buffer(3)]],
                                               device float* emb_out [[buffer(4)]],
                                               device const float* h_src [[buffer(5)]],
                                               device float* h_dst [[buffer(6)]],
                                               device uint* draft_tokens_out [[buffer(7)]],
                                               constant EmbedGatherCopyHiddenParams& p [[buffer(8)]],
                                               uint gid [[thread_position_in_grid]]) {
    if (gid >= p.hidden_size) {
        return;
    }
    uint tok = core_resolve_and_record_tok(sampled_tok_buf, draft_tokens_out, p, gid);
    ulong words_per_row = ulong(p.hidden_size >> 3u);
    uint word = packed[ulong(tok) * words_per_row + ulong(gid >> 3u)];
    uint nibble = (word >> ((gid & 7u) * 4u)) & 0xFu;
    ulong slot = ulong(tok) * ulong(p.groups_per_row) + ulong(gid / 64u);
    float scale = core_bf16_to_f32(scales[slot]);
    float bias = core_bf16_to_f32(biases[slot]);
    emb_out[gid] = float(nibble) * scale + bias;
    core_copy_hidden_row(h_src, h_dst, p, gid);
}

kernel void embed_gather_copy_hidden_bf16_r1_f32(device const ushort* table [[buffer(0)]],
                                                 device const uint* sampled_tok_buf [[buffer(1)]],
                                                 device float* emb_out [[buffer(2)]],
                                                 device const float* h_src [[buffer(3)]],
                                                 device float* h_dst [[buffer(4)]],
                                                 device uint* draft_tokens_out [[buffer(5)]],
                                                 constant EmbedGatherCopyHiddenParams& p [[buffer(6)]],
                                                 uint gid [[thread_position_in_grid]]) {
    if (gid >= p.hidden_size) {
        return;
    }
    uint tok = core_resolve_and_record_tok(sampled_tok_buf, draft_tokens_out, p, gid);
    emb_out[gid] = core_bf16_to_f32(table[ulong(tok) * ulong(p.hidden_size) + ulong(gid)]);
    core_copy_hidden_row(h_src, h_dst, p, gid);
}

kernel void embed_gather_copy_hidden_f32_r1_f32(device const float* table [[buffer(0)]],
                                                device const uint* sampled_tok_buf [[buffer(1)]],
                                                device float* emb_out [[buffer(2)]],
                                                device const float* h_src [[buffer(3)]],
                                                device float* h_dst [[buffer(4)]],
                                                device uint* draft_tokens_out [[buffer(5)]],
                                                constant EmbedGatherCopyHiddenParams& p [[buffer(6)]],
                                                uint gid [[thread_position_in_grid]]) {
    if (gid >= p.hidden_size) {
        return;
    }
    uint tok = core_resolve_and_record_tok(sampled_tok_buf, draft_tokens_out, p, gid);
    emb_out[gid] = table[ulong(tok) * ulong(p.hidden_size) + ulong(gid)];
    core_copy_hidden_row(h_src, h_dst, p, gid);
}
