// Register-only Block-32 Random Walsh-Hadamard Transform (FWHT32) kernels for
// online two-sided incoherence processing (e.g. uzu checkpoints).
//
// Each 32-element block maps 1:1 to one 32-lane Apple Silicon SIMD group and
// executes 5 `simd_shuffle_xor(1, 2, 4, 8, 16)` butterfly stages strictly in
// registers: 0 bytes threadgroup SRAM, 0 threadgroup barriers.
//
// Sign convention (verified against uzu):
// - Compact bit-packed `uint` sign words: 1 bit per element (`(word >> lane) & 1u`).
//   Bit 0 => +1.0f, bit 1 => -1.0f.
// - Input RHT:  H_32 * (input_signs  ⊙ x)
// - Output RHT: output_signs ⊙ (H_32 * y)
// - H_32[i, j] = (-1)^popcount(i & j) / sqrt(32)

#include <metal_stdlib>

using namespace metal;

constant float FWHT32_INV_SQRT32 = 0.17677669529663687f; // 1.0f / sqrt(32.0f)
constant uint FWHT32_SG_PER_TG = 4u; // 128 threads / 32 lanes

inline float fwht32_bf16_to_f32(ushort bits) {
    return as_type<float>(uint(bits) << 16u);
}

inline float fwht32_apply_sign(float v, uint sign_word, ushort lane) {
    return v * (((sign_word >> lane) & 1u) ? -1.0f : 1.0f);
}

inline float fwht32_lane(float v, ushort lane) {
    #pragma unroll
    for (ushort stride = 1u; stride < 32u; stride <<= 1u) {
        const float partner = simd_shuffle_xor(v, stride);
        v = fma(v, (lane & stride) ? -1.0f : 1.0f, partner);
    }
    return v * FWHT32_INV_SQRT32;
}

inline float fwht32_silu(float x) {
    return x / (1.0f + exp(-x));
}

inline float fwht32_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

/// Quantize 64 transformed elements `(x0, x1)` owned by 32 lanes of one SIMD
/// group into Genie's pre-deinterleaved W4A8 `int8` `codes` and `float2(s_x, sum_x)` `scales`.
///
/// Exact match to `nn_w4a8_quantize_group64` in `nn_linear_tensor.metal`:
/// - `codes` packs each 8-element chunk as `[even 4 bytes, odd 4 bytes]`.
/// - `scales[g * storage_rows + row] = float2(m / 127.0f, sum_x)` (or `NaN` on non-finite).
inline void fwht32_w4a8_quantize_group64(float x0,
                                         float x1,
                                         uint row,
                                         uint cols,
                                         uint storage_rows,
                                         uint g,
                                         ushort lane,
                                         device char* codes,
                                         device float2* scales) {
#pragma clang fp reassociate(off)
    uint non_finite = (((as_type<uint>(x0) & 0x7f800000u) == 0x7f800000u) ||
                       ((as_type<uint>(x1) & 0x7f800000u) == 0x7f800000u))
                          ? 1u
                          : 0u;
    float m = max(fabs(x0), fabs(x1));
    float sum_x = x0 + x1;

    #pragma unroll
    for (ushort mask = 1u; mask <= 16u; mask <<= 1u) {
        m = max(m, simd_shuffle_xor(m, mask));
        sum_x += simd_shuffle_xor(sum_x, mask);
        non_finite |= simd_shuffle_xor(non_finite, mask);
    }

    const bool coded = (m > 0x1p-100f) && (non_finite == 0u);
    const float inv = coded ? (127.0f / m) : 0.0f;
    const int q0 = int(clamp(rint(x0 * inv), -127.0f, 127.0f));
    const int q1 = int(clamp(rint(x1 * inv), -127.0f, 127.0f));
    const uint q0_byte = uint(uchar(char(q0)));
    const uint q1_byte = uint(uchar(char(q1)));

    // Pre-deinterleave unconditionally across all 32 lanes before storing from lanes 0..15.
    const ushort s_idx = lane & 7u;
    const ushort src_base = ushort(((s_idx >> 1u) << 3u) | (s_idx & 1u));
    const uint p0 = simd_shuffle(q0_byte, ushort(src_base + 0u))
                  | (simd_shuffle(q0_byte, ushort(src_base + 2u)) << 8u)
                  | (simd_shuffle(q0_byte, ushort(src_base + 4u)) << 16u)
                  | (simd_shuffle(q0_byte, ushort(src_base + 6u)) << 24u);
    const uint p1 = simd_shuffle(q1_byte, ushort(src_base + 0u))
                  | (simd_shuffle(q1_byte, ushort(src_base + 2u)) << 8u)
                  | (simd_shuffle(q1_byte, ushort(src_base + 4u)) << 16u)
                  | (simd_shuffle(q1_byte, ushort(src_base + 6u)) << 24u);

    if (lane < 16u) {
        const ulong base = ulong(row) * ulong(cols) + ulong(g * 64u + uint(lane) * 4u);
        *reinterpret_cast<device uint*>(codes + base) = (lane < 8u) ? p0 : p1;
    }

    if (lane == 0u) {
        const float s_x = coded ? (m * (1.0f / 127.0f)) : 0.0f;
        device uint2* dst = reinterpret_cast<device uint2*>(scales);
        dst[ulong(g) * ulong(storage_rows) + ulong(row)] =
            (non_finite == 0u)
                ? uint2(as_type<uint>(s_x), as_type<uint>(sum_x))
                : uint2(0x7fc00000u, 0x7fc00000u);
    }
}

/// Standalone input RHT: `out = H_32 * (input_signs ⊙ x)` (`[rows, cols]`, `cols % 32 == 0`).
/// Safe for both out-of-place and in-place (`x == out`).
kernel void fwht32_in_f32(device const float* x [[buffer(0)]],
                          device const uint* signs [[buffer(1)]],
                          device float* out [[buffer(2)]],
                          constant uint2& dims [[buffer(3)]], // (rows, cols)
                          uint2 tgpig [[threadgroup_position_in_grid]],
                          ushort sg [[simdgroup_index_in_threadgroup]],
                          ushort lane [[thread_index_in_simdgroup]]) {
    const uint rows = dims.x;
    const uint cols = dims.y;
    const uint row = tgpig.y;
    const uint block = tgpig.x * FWHT32_SG_PER_TG + uint(sg);
    if (row >= rows || block >= (cols >> 5u)) {
        return;
    }
    const ulong idx = ulong(row) * ulong(cols) + ulong(block * 32u + uint(lane));
    float v = fwht32_apply_sign(x[idx], signs[block], lane);
    v = fwht32_lane(v, lane);
    out[idx] = v;
}

/// Standalone output RHT: `out = output_signs ⊙ (H_32 * x)` (`[rows, cols]`, `cols % 32 == 0`).
/// Safe for both out-of-place and in-place (`x == out`).
kernel void fwht32_out_f32(device const float* x [[buffer(0)]],
                           device const uint* signs [[buffer(1)]],
                           device float* out [[buffer(2)]],
                           constant uint2& dims [[buffer(3)]], // (rows, cols)
                           uint2 tgpig [[threadgroup_position_in_grid]],
                           ushort sg [[simdgroup_index_in_threadgroup]],
                           ushort lane [[thread_index_in_simdgroup]]) {
    const uint rows = dims.x;
    const uint cols = dims.y;
    const uint row = tgpig.y;
    const uint block = tgpig.x * FWHT32_SG_PER_TG + uint(sg);
    if (row >= rows || block >= (cols >> 5u)) {
        return;
    }
    const ulong idx = ulong(row) * ulong(cols) + ulong(block * 32u + uint(lane));
    float v = fwht32_lane(x[idx], lane);
    v = fwht32_apply_sign(v, signs[block], lane);
    out[idx] = v;
}

/// Fused output RHT + residual add: `residual += output_signs ⊙ (H_32 * projected)`.
kernel void fwht32_out_add_f32(device const float* projected [[buffer(0)]],
                               device const uint* signs [[buffer(1)]],
                               device float* residual [[buffer(2)]],
                               constant uint2& dims [[buffer(3)]], // (rows, cols)
                               uint2 tgpig [[threadgroup_position_in_grid]],
                               ushort sg [[simdgroup_index_in_threadgroup]],
                               ushort lane [[thread_index_in_simdgroup]]) {
    const uint rows = dims.x;
    const uint cols = dims.y;
    const uint row = tgpig.y;
    const uint block = tgpig.x * FWHT32_SG_PER_TG + uint(sg);
    if (row >= rows || block >= (cols >> 5u)) {
        return;
    }
    const ulong idx = ulong(row) * ulong(cols) + ulong(block * 32u + uint(lane));
    float v = fwht32_lane(projected[idx], lane);
    v = fwht32_apply_sign(v, signs[block], lane);
    residual[idx] += v;
}

/// Fused DeltaNet `in_proj_ba` output RHT + split (`[rows, 2 * v_heads]` -> `gate_b`, `gate_a`).
///
/// In uzu DeltaNet, `beta` (first `v_heads` cols) and `a` (second `v_heads` cols)
/// are packed contiguously (`2 * v_heads = 96 = 3 * 32`), so a 32-element Hadamard
/// block straddles the `beta`/`a` boundary when `v_heads` is not a multiple of 32.
kernel void fwht32_out_split_ba_f32(device const float* ba [[buffer(0)]],
                                    device const uint* signs [[buffer(1)]],
                                    device float* gate_b [[buffer(2)]],
                                    device float* gate_a [[buffer(3)]],
                                    constant uint2& dims [[buffer(4)]], // (rows, v_heads)
                                    uint2 tgpig [[threadgroup_position_in_grid]],
                                    ushort sg [[simdgroup_index_in_threadgroup]],
                                    ushort lane [[thread_index_in_simdgroup]]) {
    const uint rows = dims.x;
    const uint v_heads = dims.y;
    const uint total_cols = v_heads * 2u;
    const uint row = tgpig.y;
    const uint block = tgpig.x * FWHT32_SG_PER_TG + uint(sg);
    if (row >= rows || block >= (total_cols >> 5u)) {
        return;
    }
    const uint col = block * 32u + uint(lane);
    const ulong src_idx = ulong(row) * ulong(total_cols) + ulong(col);
    float v = fwht32_lane(ba[src_idx], lane);
    v = fwht32_apply_sign(v, signs[block], lane);
    if (col < v_heads) {
        gate_b[ulong(row) * ulong(v_heads) + ulong(col)] = v;
    } else {
        gate_a[ulong(row) * ulong(v_heads) + ulong(col - v_heads)] = v;
    }
}

/// Fused input RHT -> zero-padded FP16 `[padded_rows, cols]` for TensorOps / wide HMMA prefill.
kernel void fwht32_in_to_f16(device const float* x [[buffer(0)]],
                             device const uint* signs [[buffer(1)]],
                             device half* out_half [[buffer(2)]],
                             constant uint3& dims [[buffer(3)]], // (rows, cols, padded_rows)
                             uint2 tgpig [[threadgroup_position_in_grid]],
                             ushort sg [[simdgroup_index_in_threadgroup]],
                             ushort lane [[thread_index_in_simdgroup]]) {
    const uint rows = dims.x;
    const uint cols = dims.y;
    const uint padded_rows = dims.z;
    const uint row = tgpig.y;
    const uint block = tgpig.x * FWHT32_SG_PER_TG + uint(sg);
    if (row >= padded_rows || block >= (cols >> 5u)) {
        return;
    }
    const ulong idx = ulong(row) * ulong(cols) + ulong(block * 32u + uint(lane));
    if (row >= rows) {
        out_half[idx] = half(0.0h);
        return;
    }
    float v = fwht32_apply_sign(x[idx], signs[block], lane);
    v = fwht32_lane(v, lane);
    out_half[idx] = half(v);
}

/// Fused input RHT -> padded FP16 `[padded_rows, cols]` + per-64-group FP32 `row_sums`
/// (`[cols / 64, 16]`) for skinny QMM (`M = 2..16`).
kernel void fwht32_in_to_f16_rowsums(device const float* x [[buffer(0)]],
                                     device const uint* signs [[buffer(1)]],
                                     device half* out_half [[buffer(2)]],
                                     device float* row_sums [[buffer(3)]],
                                     constant uint3& dims [[buffer(4)]], // (rows, cols, padded_rows)
                                     uint2 tgpig [[threadgroup_position_in_grid]],
                                     ushort sg [[simdgroup_index_in_threadgroup]],
                                     ushort lane [[thread_index_in_simdgroup]]) {
    const uint rows = dims.x;
    const uint cols = dims.y;
    const uint padded_rows = dims.z;
    const uint row = tgpig.y;
    const uint g = tgpig.x * FWHT32_SG_PER_TG + uint(sg);
    if (row >= padded_rows || g >= (cols >> 6u)) {
        return;
    }
    const ulong base = ulong(row) * ulong(cols) + ulong(g * 64u);
    if (row >= rows) {
        out_half[base + ulong(lane)] = half(0.0h);
        out_half[base + 32ul + ulong(lane)] = half(0.0h);
        if (lane == 0u) {
            row_sums[g * 16u + row] = 0.0f;
        }
        return;
    }
    float v0 = fwht32_lane(fwht32_apply_sign(x[base + ulong(lane)], signs[g * 2u], lane), lane);
    float v1 = fwht32_lane(fwht32_apply_sign(x[base + 32ul + ulong(lane)], signs[g * 2u + 1u], lane), lane);
    float gsum = simd_sum(v0 + v1);
    out_half[base + ulong(lane)] = half(clamp(v0, -65504.0f, 65504.0f));
    out_half[base + 32ul + ulong(lane)] = half(clamp(v1, -65504.0f, 65504.0f));
    if (lane == 0u) {
        row_sums[g * 16u + row] = gsum;
    }
}

/// Fused input RHT -> pre-deinterleaved per-64-group INT8 `codes` + `float2(s_x, sum_x)` `scales`
/// for Apple10 Metal 4 W4A8 prefill.
kernel void fwht32_in_to_i8_g64(device const float* x [[buffer(0)]],
                                device const uint* signs [[buffer(1)]],
                                device char* codes [[buffer(2)]],
                                device float2* scales [[buffer(3)]],
                                constant uint3& dims [[buffer(4)]], // (rows, cols, storage_rows)
                                uint2 tgpig [[threadgroup_position_in_grid]],
                                ushort sg [[simdgroup_index_in_threadgroup]],
                                ushort lane [[thread_index_in_simdgroup]]) {
    const uint rows = dims.x;
    const uint cols = dims.y;
    const uint storage_rows = dims.z;
    const uint row = tgpig.y;
    const uint g = tgpig.x * FWHT32_SG_PER_TG + uint(sg);
    if (row >= rows || g >= (cols >> 6u)) {
        return;
    }
    const ulong base = ulong(row) * ulong(cols) + ulong(g * 64u);
    const float x0 = fwht32_lane(fwht32_apply_sign(x[base + ulong(lane)], signs[g * 2u], lane), lane);
    const float x1 = fwht32_lane(fwht32_apply_sign(x[base + 32ul + ulong(lane)], signs[g * 2u + 1u], lane), lane);
    fwht32_w4a8_quantize_group64(x0, x1, row, cols, storage_rows, g, lane, codes, scales);
}

/// Fused MLP bridge (FP32): `fwht32_in(SiLU(fwht32_out(gate)) * fwht32_out(up))` -> FP32 `act`.
/// Eliminates all intermediate DRAM round-trips between gate/up output RHT, SwiGLU, and down input RHT.
kernel void fwht32_swiglu_fwht32_f32(device const float* gate [[buffer(0)]],
                                     device const float* up [[buffer(1)]],
                                     device const uint* gate_out_signs [[buffer(2)]],
                                     device const uint* up_out_signs [[buffer(3)]],
                                     device const uint* down_in_signs [[buffer(4)]],
                                     device float* out [[buffer(5)]],
                                     constant uint2& dims [[buffer(6)]], // (rows, cols)
                                     uint2 tgpig [[threadgroup_position_in_grid]],
                                     ushort sg [[simdgroup_index_in_threadgroup]],
                                     ushort lane [[thread_index_in_simdgroup]]) {
    const uint rows = dims.x;
    const uint cols = dims.y;
    const uint row = tgpig.y;
    const uint block = tgpig.x * FWHT32_SG_PER_TG + uint(sg);
    if (row >= rows || block >= (cols >> 5u)) {
        return;
    }
    const ulong idx = ulong(row) * ulong(cols) + ulong(block * 32u + uint(lane));
    const float g_val = fwht32_apply_sign(fwht32_lane(gate[idx], lane), gate_out_signs[block], lane);
    const float u_val = fwht32_apply_sign(fwht32_lane(up[idx], lane), up_out_signs[block], lane);
    const float act = fwht32_silu(g_val) * u_val;
    out[idx] = fwht32_lane(fwht32_apply_sign(act, down_in_signs[block], lane), lane);
}

/// Fused MLP bridge (FP32 -> padded FP16): `fwht32_in(SiLU(fwht32_out(gate)) * fwht32_out(up))` -> FP16.
kernel void fwht32_swiglu_fwht32_to_f16(device const float* gate [[buffer(0)]],
                                        device const float* up [[buffer(1)]],
                                        device const uint* gate_out_signs [[buffer(2)]],
                                        device const uint* up_out_signs [[buffer(3)]],
                                        device const uint* down_in_signs [[buffer(4)]],
                                        device half* out_half [[buffer(5)]],
                                        constant uint3& dims [[buffer(6)]], // (rows, cols, padded_rows)
                                        uint2 tgpig [[threadgroup_position_in_grid]],
                                        ushort sg [[simdgroup_index_in_threadgroup]],
                                        ushort lane [[thread_index_in_simdgroup]]) {
    const uint rows = dims.x;
    const uint cols = dims.y;
    const uint padded_rows = dims.z;
    const uint row = tgpig.y;
    const uint block = tgpig.x * FWHT32_SG_PER_TG + uint(sg);
    if (row >= padded_rows || block >= (cols >> 5u)) {
        return;
    }
    const ulong idx = ulong(row) * ulong(cols) + ulong(block * 32u + uint(lane));
    if (row >= rows) {
        out_half[idx] = half(0.0h);
        return;
    }
    const float g_val = fwht32_apply_sign(fwht32_lane(gate[idx], lane), gate_out_signs[block], lane);
    const float u_val = fwht32_apply_sign(fwht32_lane(up[idx], lane), up_out_signs[block], lane);
    const float act = fwht32_silu(g_val) * u_val;
    const float rot = fwht32_lane(fwht32_apply_sign(act, down_in_signs[block], lane), lane);
    out_half[idx] = half(rot);
}

/// Fused MLP bridge (FP32 -> padded FP16 + per-64-group FP32 `row_sums`) for skinny QMM.
kernel void fwht32_swiglu_fwht32_to_f16_rowsums(device const float* gate [[buffer(0)]],
                                                device const float* up [[buffer(1)]],
                                                device const uint* gate_out_signs [[buffer(2)]],
                                                device const uint* up_out_signs [[buffer(3)]],
                                                device const uint* down_in_signs [[buffer(4)]],
                                                device half* out_half [[buffer(5)]],
                                                device float* row_sums [[buffer(6)]],
                                                constant uint3& dims [[buffer(7)]], // (rows, cols, padded_rows)
                                                uint2 tgpig [[threadgroup_position_in_grid]],
                                                ushort sg [[simdgroup_index_in_threadgroup]],
                                                ushort lane [[thread_index_in_simdgroup]]) {
    const uint rows = dims.x;
    const uint cols = dims.y;
    const uint padded_rows = dims.z;
    const uint row = tgpig.y;
    const uint g = tgpig.x * FWHT32_SG_PER_TG + uint(sg);
    if (row >= padded_rows || g >= (cols >> 6u)) {
        return;
    }
    const ulong base = ulong(row) * ulong(cols) + ulong(g * 64u);
    if (row >= rows) {
        out_half[base + ulong(lane)] = half(0.0h);
        out_half[base + 32ul + ulong(lane)] = half(0.0h);
        if (lane == 0u) {
            row_sums[g * 16u + row] = 0.0f;
        }
        return;
    }
    const uint b0 = g * 2u;
    const uint b1 = b0 + 1u;
    const float g0 = fwht32_apply_sign(fwht32_lane(gate[base + ulong(lane)], lane), gate_out_signs[b0], lane);
    const float u0 = fwht32_apply_sign(fwht32_lane(up[base + ulong(lane)], lane), up_out_signs[b0], lane);
    const float r0 = fwht32_lane(fwht32_apply_sign(fwht32_silu(g0) * u0, down_in_signs[b0], lane), lane);

    const float g1 = fwht32_apply_sign(fwht32_lane(gate[base + 32ul + ulong(lane)], lane), gate_out_signs[b1], lane);
    const float u1 = fwht32_apply_sign(fwht32_lane(up[base + 32ul + ulong(lane)], lane), up_out_signs[b1], lane);
    const float r1 = fwht32_lane(fwht32_apply_sign(fwht32_silu(g1) * u1, down_in_signs[b1], lane), lane);

    const float gsum = simd_sum(r0 + r1);
    out_half[base + ulong(lane)] = half(clamp(r0, -65504.0f, 65504.0f));
    out_half[base + 32ul + ulong(lane)] = half(clamp(r1, -65504.0f, 65504.0f));
    if (lane == 0u) {
        row_sums[g * 16u + row] = gsum;
    }
}

/// Fused MLP bridge (BF16 gate/up -> W4A8 INT8 `codes` + `scales`) for Apple10 W4A8 prefill.
kernel void fwht32_bf16_swiglu_fwht32_to_i8_g64(device const ushort* gate [[buffer(0)]],
                                                device const ushort* up [[buffer(1)]],
                                                device const uint* gate_out_signs [[buffer(2)]],
                                                device const uint* up_out_signs [[buffer(3)]],
                                                device const uint* down_in_signs [[buffer(4)]],
                                                device char* codes [[buffer(5)]],
                                                device float2* scales [[buffer(6)]],
                                                constant uint3& dims [[buffer(7)]], // (rows, cols, storage_rows)
                                                uint2 tgpig [[threadgroup_position_in_grid]],
                                                ushort sg [[simdgroup_index_in_threadgroup]],
                                                ushort lane [[thread_index_in_simdgroup]]) {
    const uint rows = dims.x;
    const uint cols = dims.y;
    const uint storage_rows = dims.z;
    const uint row = tgpig.y;
    const uint g = tgpig.x * FWHT32_SG_PER_TG + uint(sg);
    if (row >= rows || g >= (cols >> 6u)) {
        return;
    }
    const ulong base = ulong(row) * ulong(cols) + ulong(g * 64u);
    const uint b0 = g * 2u;
    const uint b1 = b0 + 1u;

    const float g0 = fwht32_apply_sign(
        fwht32_lane(fwht32_bf16_to_f32(gate[base + ulong(lane)]), lane),
        gate_out_signs[b0],
        lane);
    const float u0 = fwht32_apply_sign(
        fwht32_lane(fwht32_bf16_to_f32(up[base + ulong(lane)]), lane),
        up_out_signs[b0],
        lane);
    const float r0 = fwht32_lane(fwht32_apply_sign(fwht32_silu(g0) * u0, down_in_signs[b0], lane), lane);

    const float g1 = fwht32_apply_sign(
        fwht32_lane(fwht32_bf16_to_f32(gate[base + 32ul + ulong(lane)]), lane),
        gate_out_signs[b1],
        lane);
    const float u1 = fwht32_apply_sign(
        fwht32_lane(fwht32_bf16_to_f32(up[base + 32ul + ulong(lane)]), lane),
        up_out_signs[b1],
        lane);
    const float r1 = fwht32_lane(fwht32_apply_sign(fwht32_silu(g1) * u1, down_in_signs[b1], lane), lane);

    fwht32_w4a8_quantize_group64(r0, r1, row, cols, storage_rows, g, lane, codes, scales);
}

/// Fused `attn_out * sigmoid(gate)` + input RHT -> padded FP16 + `row_sums` for skinny QMM.
kernel void mul_sigmoid_fwht32_in_to_f16_rowsums(device const float* attn_out [[buffer(0)]],
                                                 device const float* output_gate [[buffer(1)]],
                                                 device const uint* signs [[buffer(2)]],
                                                 device half* out_half [[buffer(3)]],
                                                 device float* row_sums [[buffer(4)]],
                                                 constant uint3& dims [[buffer(5)]], // (rows, cols, padded_rows)
                                                 uint2 tgpig [[threadgroup_position_in_grid]],
                                                 ushort sg [[simdgroup_index_in_threadgroup]],
                                                 ushort lane [[thread_index_in_simdgroup]]) {
    const uint rows = dims.x;
    const uint cols = dims.y;
    const uint padded_rows = dims.z;
    const uint row = tgpig.y;
    const uint g = tgpig.x * FWHT32_SG_PER_TG + uint(sg);
    if (row >= padded_rows || g >= (cols >> 6u)) {
        return;
    }
    const ulong base = ulong(row) * ulong(cols) + ulong(g * 64u);
    if (row >= rows) {
        out_half[base + ulong(lane)] = half(0.0h);
        out_half[base + 32ul + ulong(lane)] = half(0.0h);
        if (lane == 0u) {
            row_sums[g * 16u + row] = 0.0f;
        }
        return;
    }
    const float a0 = attn_out[base + ulong(lane)] * fwht32_sigmoid(output_gate[base + ulong(lane)]);
    const float a1 = attn_out[base + 32ul + ulong(lane)] * fwht32_sigmoid(output_gate[base + 32ul + ulong(lane)]);
    const float v0 = fwht32_lane(fwht32_apply_sign(a0, signs[g * 2u], lane), lane);
    const float v1 = fwht32_lane(fwht32_apply_sign(a1, signs[g * 2u + 1u], lane), lane);
    const float gsum = simd_sum(v0 + v1);
    out_half[base + ulong(lane)] = half(clamp(v0, -65504.0f, 65504.0f));
    out_half[base + 32ul + ulong(lane)] = half(clamp(v1, -65504.0f, 65504.0f));
    if (lane == 0u) {
        row_sums[g * 16u + row] = gsum;
    }
}

/// Fused `attn_out * sigmoid(gate)` + input RHT -> W4A8 INT8 `codes` + `scales`.
kernel void mul_sigmoid_fwht32_in_to_i8_g64(device const float* attn_out [[buffer(0)]],
                                            device const float* output_gate [[buffer(1)]],
                                            device const uint* signs [[buffer(2)]],
                                            device char* codes [[buffer(3)]],
                                            device float2* scales [[buffer(4)]],
                                            constant uint3& dims [[buffer(5)]], // (rows, cols, storage_rows)
                                            uint2 tgpig [[threadgroup_position_in_grid]],
                                            ushort sg [[simdgroup_index_in_threadgroup]],
                                            ushort lane [[thread_index_in_simdgroup]]) {
    const uint rows = dims.x;
    const uint cols = dims.y;
    const uint storage_rows = dims.z;
    const uint row = tgpig.y;
    const uint g = tgpig.x * FWHT32_SG_PER_TG + uint(sg);
    if (row >= rows || g >= (cols >> 6u)) {
        return;
    }
    const ulong base = ulong(row) * ulong(cols) + ulong(g * 64u);
    const float a0 = attn_out[base + ulong(lane)] * fwht32_sigmoid(output_gate[base + ulong(lane)]);
    const float a1 = attn_out[base + 32ul + ulong(lane)] * fwht32_sigmoid(output_gate[base + 32ul + ulong(lane)]);
    const float x0 = fwht32_lane(fwht32_apply_sign(a0, signs[g * 2u], lane), lane);
    const float x1 = fwht32_lane(fwht32_apply_sign(a1, signs[g * 2u + 1u], lane), lane);
    fwht32_w4a8_quantize_group64(x0, x1, row, cols, storage_rows, g, lane, codes, scales);
}

// ---------------------------------------------------------------------------
// Extended fused FWHT32 norm / residual / split / gating bridges
// ---------------------------------------------------------------------------

constant uint FWHT32_NORM_SG = 8u; // 256 threads / 32 lanes

/// Fused `attn_out * sigmoid(gate)` + input RHT -> FP32 (`M = 1` decode).
kernel void mul_sigmoid_fwht32_in_f32(device const float* attn_out [[buffer(0)]],
                                      device const float* output_gate [[buffer(1)]],
                                      device const uint* signs [[buffer(2)]],
                                      device float* out [[buffer(3)]],
                                      constant uint2& dims [[buffer(4)]], // (rows, cols)
                                      uint2 tgpig [[threadgroup_position_in_grid]],
                                      ushort sg [[simdgroup_index_in_threadgroup]],
                                      ushort lane [[thread_index_in_simdgroup]]) {
    const uint rows = dims.x;
    const uint cols = dims.y;
    const uint row = tgpig.y;
    const uint block = tgpig.x * FWHT32_SG_PER_TG + uint(sg);
    if (row >= rows || block >= (cols >> 5u)) {
        return;
    }
    const ulong idx = ulong(row) * ulong(cols) + ulong(block * 32u + uint(lane));
    const float a = attn_out[idx] * fwht32_sigmoid(output_gate[idx]);
    out[idx] = fwht32_lane(fwht32_apply_sign(a, signs[block], lane), lane);
}

/// Fused `attn_out * sigmoid(gate)` + input RHT -> zero-padded FP16 `[padded_rows, cols]`.
kernel void mul_sigmoid_fwht32_in_to_f16(device const float* attn_out [[buffer(0)]],
                                         device const float* output_gate [[buffer(1)]],
                                         device const uint* signs [[buffer(2)]],
                                         device half* out_half [[buffer(3)]],
                                         constant uint3& dims [[buffer(4)]], // (rows, cols, padded_rows)
                                         uint2 tgpig [[threadgroup_position_in_grid]],
                                         ushort sg [[simdgroup_index_in_threadgroup]],
                                         ushort lane [[thread_index_in_simdgroup]]) {
    const uint rows = dims.x;
    const uint cols = dims.y;
    const uint padded_rows = dims.z;
    const uint row = tgpig.y;
    const uint block = tgpig.x * FWHT32_SG_PER_TG + uint(sg);
    if (row >= padded_rows || block >= (cols >> 5u)) {
        return;
    }
    const ulong idx = ulong(row) * ulong(cols) + ulong(block * 32u + uint(lane));
    if (row >= rows) {
        out_half[idx] = half(0.0h);
        return;
    }
    const float a = attn_out[idx] * fwht32_sigmoid(output_gate[idx]);
    const float rot = fwht32_lane(fwht32_apply_sign(a, signs[block], lane), lane);
    out_half[idx] = half(clamp(rot, -65504.0f, 65504.0f));
}

/// Fused DeltaNet `gdn_norm_gate` (`RMSNorm(delta, norm_w) * SiLU(z)` per head) + input RHT -> FP32.
/// Dispatched as `(v_heads, rows)` threadgroups of `32` threads (`1` simdgroup per `(row, head)`).
kernel void gdn_norm_gate_fwht32_in_f32(device const float* delta [[buffer(0)]],
                                        device const float* z [[buffer(1)]],
                                        device const float* norm_w [[buffer(2)]],
                                        device const uint* signs [[buffer(3)]],
                                        device float* out [[buffer(4)]],
                                        constant uint3& cfg [[buffer(5)]], // (rows, v_heads, head_dim)
                                        constant float& eps [[buffer(6)]],
                                        uint2 tgpig [[threadgroup_position_in_grid]],
                                        ushort lane [[thread_index_in_simdgroup]]) {
    const uint rows = cfg.x;
    const uint v_heads = cfg.y;
    const uint head_dim = cfg.z;
    const uint head = tgpig.x;
    const uint row = tgpig.y;
    if (row >= rows || head >= v_heads || (head_dim & 31u) != 0u) {
        return;
    }
    const uint cols = v_heads * head_dim;
    const ulong hbase = ulong(row) * ulong(cols) + ulong(head * head_dim);
    float sq = 0.0f;
    for (uint off = uint(lane); off < head_dim; off += 32u) {
        const float d = delta[hbase + ulong(off)];
        sq = fma(d, d, sq);
    }
    const float rrms = rsqrt(simd_sum(sq) / float(head_dim) + eps);
    const uint head_block0 = (head * head_dim) >> 5u;
    for (uint b = 0u; b < (head_dim >> 5u); ++b) {
        const uint off = b * 32u + uint(lane);
        const float y = (delta[hbase + ulong(off)] * rrms * norm_w[off])
            * fwht32_silu(z[hbase + ulong(off)]);
        out[hbase + ulong(off)] = fwht32_lane(fwht32_apply_sign(y, signs[head_block0 + b], lane), lane);
    }
}

/// Fused DeltaNet `gdn_norm_gate` + input RHT -> zero-padded FP16 `[padded_rows, cols]`.
kernel void gdn_norm_gate_fwht32_in_to_f16(device const float* delta [[buffer(0)]],
                                           device const float* z [[buffer(1)]],
                                           device const float* norm_w [[buffer(2)]],
                                           device const uint* signs [[buffer(3)]],
                                           device half* out_half [[buffer(4)]],
                                           constant uint4& cfg [[buffer(5)]], // (rows, v_heads, head_dim, padded_rows)
                                           constant float& eps [[buffer(6)]],
                                           uint2 tgpig [[threadgroup_position_in_grid]],
                                           ushort lane [[thread_index_in_simdgroup]]) {
    const uint rows = cfg.x;
    const uint v_heads = cfg.y;
    const uint head_dim = cfg.z;
    const uint padded_rows = cfg.w;
    const uint head = tgpig.x;
    const uint row = tgpig.y;
    if (row >= padded_rows || head >= v_heads || (head_dim & 31u) != 0u) {
        return;
    }
    const uint cols = v_heads * head_dim;
    const ulong hbase = ulong(row) * ulong(cols) + ulong(head * head_dim);
    if (row >= rows) {
        for (uint off = uint(lane); off < head_dim; off += 32u) {
            out_half[hbase + ulong(off)] = half(0.0h);
        }
        return;
    }
    float sq = 0.0f;
    for (uint off = uint(lane); off < head_dim; off += 32u) {
        const float d = delta[hbase + ulong(off)];
        sq = fma(d, d, sq);
    }
    const float rrms = rsqrt(simd_sum(sq) / float(head_dim) + eps);
    const uint head_block0 = (head * head_dim) >> 5u;
    for (uint b = 0u; b < (head_dim >> 5u); ++b) {
        const uint off = b * 32u + uint(lane);
        const float y = (delta[hbase + ulong(off)] * rrms * norm_w[off])
            * fwht32_silu(z[hbase + ulong(off)]);
        const float rot = fwht32_lane(fwht32_apply_sign(y, signs[head_block0 + b], lane), lane);
        out_half[hbase + ulong(off)] = half(clamp(rot, -65504.0f, 65504.0f));
    }
}

/// Fused DeltaNet `gdn_norm_gate` + input RHT -> padded FP16 + `row_sums` (`M = 2..16`).
kernel void gdn_norm_gate_fwht32_in_to_f16_rowsums(device const float* delta [[buffer(0)]],
                                                   device const float* z [[buffer(1)]],
                                                   device const float* norm_w [[buffer(2)]],
                                                   device const uint* signs [[buffer(3)]],
                                                   device half* out_half [[buffer(4)]],
                                                   device float* row_sums [[buffer(5)]],
                                                   constant uint4& cfg [[buffer(6)]], // (rows, v_heads, head_dim, padded_rows)
                                                   constant float& eps [[buffer(7)]],
                                                   uint2 tgpig [[threadgroup_position_in_grid]],
                                                   ushort lane [[thread_index_in_simdgroup]]) {
    const uint rows = cfg.x;
    const uint v_heads = cfg.y;
    const uint head_dim = cfg.z;
    const uint padded_rows = cfg.w;
    const uint head = tgpig.x;
    const uint row = tgpig.y;
    if (row >= padded_rows || head >= v_heads || (head_dim & 63u) != 0u) {
        return;
    }
    const uint cols = v_heads * head_dim;
    const ulong hbase = ulong(row) * ulong(cols) + ulong(head * head_dim);
    const uint g0 = (head * head_dim) >> 6u;
    if (row >= rows) {
        for (uint g_local = 0u; g_local < (head_dim >> 6u); ++g_local) {
            const uint off = g_local * 64u;
            out_half[hbase + ulong(off + uint(lane))] = half(0.0h);
            out_half[hbase + ulong(off + 32u + uint(lane))] = half(0.0h);
            if (lane == 0u) {
                row_sums[(g0 + g_local) * 16u + row] = 0.0f;
            }
        }
        return;
    }
    float sq = 0.0f;
    for (uint off = uint(lane); off < head_dim; off += 32u) {
        const float d = delta[hbase + ulong(off)];
        sq = fma(d, d, sq);
    }
    const float rrms = rsqrt(simd_sum(sq) / float(head_dim) + eps);
    for (uint g_local = 0u; g_local < (head_dim >> 6u); ++g_local) {
        const uint g = g0 + g_local;
        const uint off0 = g_local * 64u + uint(lane);
        const uint off1 = off0 + 32u;
        const float y0 = (delta[hbase + ulong(off0)] * rrms * norm_w[off0]) * fwht32_silu(z[hbase + ulong(off0)]);
        const float y1 = (delta[hbase + ulong(off1)] * rrms * norm_w[off1]) * fwht32_silu(z[hbase + ulong(off1)]);
        const float r0 = fwht32_lane(fwht32_apply_sign(y0, signs[g * 2u], lane), lane);
        const float r1 = fwht32_lane(fwht32_apply_sign(y1, signs[g * 2u + 1u], lane), lane);
        const float gsum = simd_sum(r0 + r1);
        out_half[hbase + ulong(off0)] = half(clamp(r0, -65504.0f, 65504.0f));
        out_half[hbase + ulong(off1)] = half(clamp(r1, -65504.0f, 65504.0f));
        if (lane == 0u) {
            row_sums[g * 16u + row] = gsum;
        }
    }
}

/// Fused DeltaNet `gdn_norm_gate` + input RHT -> W4A8 INT8 `codes` + `scales`.
kernel void gdn_norm_gate_fwht32_in_to_i8_g64(device const float* delta [[buffer(0)]],
                                              device const float* z [[buffer(1)]],
                                              device const float* norm_w [[buffer(2)]],
                                              device const uint* signs [[buffer(3)]],
                                              device char* codes [[buffer(4)]],
                                              device float2* scales [[buffer(5)]],
                                              constant uint4& cfg [[buffer(6)]], // (rows, v_heads, head_dim, storage_rows)
                                              constant float& eps [[buffer(7)]],
                                              uint2 tgpig [[threadgroup_position_in_grid]],
                                              ushort lane [[thread_index_in_simdgroup]]) {
    const uint rows = cfg.x;
    const uint v_heads = cfg.y;
    const uint head_dim = cfg.z;
    const uint storage_rows = cfg.w;
    const uint head = tgpig.x;
    const uint row = tgpig.y;
    if (row >= rows || head >= v_heads || (head_dim & 63u) != 0u) {
        return;
    }
    const uint cols = v_heads * head_dim;
    const ulong hbase = ulong(row) * ulong(cols) + ulong(head * head_dim);
    float sq = 0.0f;
    for (uint off = uint(lane); off < head_dim; off += 32u) {
        const float d = delta[hbase + ulong(off)];
        sq = fma(d, d, sq);
    }
    const float rrms = rsqrt(simd_sum(sq) / float(head_dim) + eps);
    const uint g0 = (head * head_dim) >> 6u;
    for (uint g_local = 0u; g_local < (head_dim >> 6u); ++g_local) {
        const uint g = g0 + g_local;
        const uint off0 = g_local * 64u + uint(lane);
        const uint off1 = off0 + 32u;
        const float y0 = (delta[hbase + ulong(off0)] * rrms * norm_w[off0]) * fwht32_silu(z[hbase + ulong(off0)]);
        const float y1 = (delta[hbase + ulong(off1)] * rrms * norm_w[off1]) * fwht32_silu(z[hbase + ulong(off1)]);
        const float r0 = fwht32_lane(fwht32_apply_sign(y0, signs[g * 2u], lane), lane);
        const float r1 = fwht32_lane(fwht32_apply_sign(y1, signs[g * 2u + 1u], lane), lane);
        fwht32_w4a8_quantize_group64(r0, r1, row, cols, storage_rows, g, lane, codes, scales);
    }
}

/// Helper: reduce `sq` across `FWHT32_NORM_SG` (8) simdgroups of one 256-thread row threadgroup.
inline float fwht32_reduce_row_rrms(float sq,
                                    uint cols,
                                    float eps,
                                    ushort sg,
                                    ushort lane,
                                    threadgroup float* sg_sq) {
    const float sg_sum = simd_sum(sq);
    if (lane == 0u) {
        sg_sq[sg] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float total_sq = simd_sum((lane < FWHT32_NORM_SG) ? sg_sq[lane] : 0.0f);
    return rsqrt(total_sq / float(cols) + eps);
}

/// Fused `rmsnorm(x, norm_w, eps)` + `fwht32_in(..., signs)` -> FP32 (`[rows, cols]`).
/// Dispatched as `rows` threadgroups of `256` threads (`8` simdgroups).
kernel void rmsnorm_fwht32_in_f32(device const float* x [[buffer(0)]],
                                  device const float* norm_w [[buffer(1)]],
                                  device const uint* signs [[buffer(2)]],
                                  device float* out [[buffer(3)]],
                                  constant uint2& dims [[buffer(4)]], // (rows, cols)
                                  constant float& eps [[buffer(5)]],
                                  uint row [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  ushort sg [[simdgroup_index_in_threadgroup]],
                                  ushort lane [[thread_index_in_simdgroup]]) {
    const uint rows = dims.x;
    const uint cols = dims.y;
    if (row >= rows || cols == 0u || (cols & 31u) != 0u) {
        return;
    }
    threadgroup float sg_sq[FWHT32_NORM_SG];
    device const float* x_row = x + ulong(row) * ulong(cols);
    device float* out_row = out + ulong(row) * ulong(cols);
    const uint vec_cols = cols >> 2u;
    device const float4* x4 = reinterpret_cast<device const float4*>(x_row);
    float4 sq4 = float4(0.0f);
    for (uint i = tid; i < vec_cols; i += FWHT32_NORM_SG * 32u) {
        const float4 v = x4[i];
        sq4 = fma(v, v, sq4);
    }
    const float rrms = fwht32_reduce_row_rrms((sq4.x + sq4.y) + (sq4.z + sq4.w), cols, eps, sg, lane, sg_sq);
    const uint blocks = cols >> 5u;
    for (uint b = uint(sg); b < blocks; b += FWHT32_NORM_SG) {
        const uint col = b * 32u + uint(lane);
        const float normed = x_row[col] * rrms * norm_w[col];
        out_row[col] = fwht32_lane(fwht32_apply_sign(normed, signs[b], lane), lane);
    }
}

/// Fused `rmsnorm` + `fwht32_in` -> zero-padded FP16 `[padded_rows, cols]`.
kernel void rmsnorm_fwht32_in_to_f16(device const float* x [[buffer(0)]],
                                     device const float* norm_w [[buffer(1)]],
                                     device const uint* signs [[buffer(2)]],
                                     device half* out_half [[buffer(3)]],
                                     constant uint3& dims [[buffer(4)]], // (rows, cols, padded_rows)
                                     constant float& eps [[buffer(5)]],
                                     uint row [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]],
                                     ushort sg [[simdgroup_index_in_threadgroup]],
                                     ushort lane [[thread_index_in_simdgroup]]) {
    const uint rows = dims.x;
    const uint cols = dims.y;
    const uint padded_rows = dims.z;
    if (row >= padded_rows || cols == 0u || (cols & 31u) != 0u) {
        return;
    }
    device half* dst_row = out_half + ulong(row) * ulong(cols);
    if (row >= rows) {
        device half4* dst4 = reinterpret_cast<device half4*>(dst_row);
        for (uint i = tid; i < (cols >> 2u); i += FWHT32_NORM_SG * 32u) {
            dst4[i] = half4(0.0h);
        }
        return;
    }
    threadgroup float sg_sq[FWHT32_NORM_SG];
    device const float* x_row = x + ulong(row) * ulong(cols);
    device const float4* x4 = reinterpret_cast<device const float4*>(x_row);
    float4 sq4 = float4(0.0f);
    for (uint i = tid; i < (cols >> 2u); i += FWHT32_NORM_SG * 32u) {
        const float4 v = x4[i];
        sq4 = fma(v, v, sq4);
    }
    const float rrms = fwht32_reduce_row_rrms((sq4.x + sq4.y) + (sq4.z + sq4.w), cols, eps, sg, lane, sg_sq);
    const uint blocks = cols >> 5u;
    for (uint b = uint(sg); b < blocks; b += FWHT32_NORM_SG) {
        const uint col = b * 32u + uint(lane);
        const float normed = x_row[col] * rrms * norm_w[col];
        const float rot = fwht32_lane(fwht32_apply_sign(normed, signs[b], lane), lane);
        dst_row[col] = half(clamp(rot, -65504.0f, 65504.0f));
    }
}

/// Fused `rmsnorm` + `fwht32_in` -> padded FP16 + `row_sums` (`M = 2..16`).
kernel void rmsnorm_fwht32_in_to_f16_rowsums(device const float* x [[buffer(0)]],
                                             device const float* norm_w [[buffer(1)]],
                                             device const uint* signs [[buffer(2)]],
                                             device half* out_half [[buffer(3)]],
                                             device float* row_sums [[buffer(4)]],
                                             constant uint3& dims [[buffer(5)]], // (rows, cols, padded_rows)
                                             constant float& eps [[buffer(6)]],
                                             uint row [[threadgroup_position_in_grid]],
                                             uint tid [[thread_index_in_threadgroup]],
                                             ushort sg [[simdgroup_index_in_threadgroup]],
                                             ushort lane [[thread_index_in_simdgroup]]) {
    const uint rows = dims.x;
    const uint cols = dims.y;
    const uint padded_rows = dims.z;
    if (row >= padded_rows || cols == 0u || (cols & 63u) != 0u) {
        return;
    }
    device half* dst_row = out_half + ulong(row) * ulong(cols);
    const uint groups = cols >> 6u;
    if (row >= rows) {
        for (uint g = uint(sg); g < groups; g += FWHT32_NORM_SG) {
            dst_row[g * 64u + uint(lane)] = half(0.0h);
            dst_row[g * 64u + 32u + uint(lane)] = half(0.0h);
            if (lane == 0u) {
                row_sums[g * 16u + row] = 0.0f;
            }
        }
        return;
    }
    threadgroup float sg_sq[FWHT32_NORM_SG];
    device const float* x_row = x + ulong(row) * ulong(cols);
    device const float4* x4 = reinterpret_cast<device const float4*>(x_row);
    float4 sq4 = float4(0.0f);
    for (uint i = tid; i < (cols >> 2u); i += FWHT32_NORM_SG * 32u) {
        const float4 v = x4[i];
        sq4 = fma(v, v, sq4);
    }
    const float rrms = fwht32_reduce_row_rrms((sq4.x + sq4.y) + (sq4.z + sq4.w), cols, eps, sg, lane, sg_sq);
    for (uint g = uint(sg); g < groups; g += FWHT32_NORM_SG) {
        const uint c0 = g * 64u + uint(lane);
        const uint c1 = c0 + 32u;
        const float r0 = fwht32_lane(fwht32_apply_sign(x_row[c0] * rrms * norm_w[c0], signs[g * 2u], lane), lane);
        const float r1 = fwht32_lane(fwht32_apply_sign(x_row[c1] * rrms * norm_w[c1], signs[g * 2u + 1u], lane), lane);
        const float gsum = simd_sum(r0 + r1);
        dst_row[c0] = half(clamp(r0, -65504.0f, 65504.0f));
        dst_row[c1] = half(clamp(r1, -65504.0f, 65504.0f));
        if (lane == 0u) {
            row_sums[g * 16u + row] = gsum;
        }
    }
}

/// Fused `rmsnorm` + `fwht32_in` -> W4A8 INT8 `codes` + `scales` AND optional zero-padded
/// FP16 `out_half` (`dims.w > 0` gives `padded_rows` for `out_half`, e.g. shared narrow FP16 `in_proj_ba`!).
kernel void rmsnorm_fwht32_in_to_i8_g64(device const float* x [[buffer(0)]],
                                        device const float* norm_w [[buffer(1)]],
                                        device const uint* signs [[buffer(2)]],
                                        device char* codes [[buffer(3)]],
                                        device float2* scales [[buffer(4)]],
                                        device half* out_half [[buffer(5)]],
                                        constant uint4& dims [[buffer(6)]], // (rows, cols, storage_rows, f16_padded_rows)
                                        constant float& eps [[buffer(7)]],
                                        uint row [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]],
                                        ushort sg [[simdgroup_index_in_threadgroup]],
                                        ushort lane [[thread_index_in_simdgroup]]) {
    const uint rows = dims.x;
    const uint cols = dims.y;
    const uint storage_rows = dims.z;
    const uint f16_padded_rows = dims.w;
    const uint max_rows = max(rows, f16_padded_rows);
    if (row >= max_rows || cols == 0u || (cols & 63u) != 0u) {
        return;
    }
    if (row >= rows) {
        if (f16_padded_rows > 0u) {
            device half4* dst4 = reinterpret_cast<device half4*>(out_half + ulong(row) * ulong(cols));
            for (uint i = tid; i < (cols >> 2u); i += FWHT32_NORM_SG * 32u) {
                dst4[i] = half4(0.0h);
            }
        }
        return;
    }
    threadgroup float sg_sq[FWHT32_NORM_SG];
    device const float* x_row = x + ulong(row) * ulong(cols);
    device const float4* x4 = reinterpret_cast<device const float4*>(x_row);
    float4 sq4 = float4(0.0f);
    for (uint i = tid; i < (cols >> 2u); i += FWHT32_NORM_SG * 32u) {
        const float4 v = x4[i];
        sq4 = fma(v, v, sq4);
    }
    const float rrms = fwht32_reduce_row_rrms((sq4.x + sq4.y) + (sq4.z + sq4.w), cols, eps, sg, lane, sg_sq);
    const uint groups = cols >> 6u;
    device half* dst_half = (f16_padded_rows > 0u) ? (out_half + ulong(row) * ulong(cols)) : nullptr;
    for (uint g = uint(sg); g < groups; g += FWHT32_NORM_SG) {
        const uint c0 = g * 64u + uint(lane);
        const uint c1 = c0 + 32u;
        const float r0 = fwht32_lane(fwht32_apply_sign(x_row[c0] * rrms * norm_w[c0], signs[g * 2u], lane), lane);
        const float r1 = fwht32_lane(fwht32_apply_sign(x_row[c1] * rrms * norm_w[c1], signs[g * 2u + 1u], lane), lane);
        fwht32_w4a8_quantize_group64(r0, r1, row, cols, storage_rows, g, lane, codes, scales);
        if (dst_half != nullptr) {
            dst_half[c0] = half(clamp(r0, -65504.0f, 65504.0f));
            dst_half[c1] = half(clamp(r1, -65504.0f, 65504.0f));
        }
    }
}

/// Fused `x += fwht32_out(projected, proj_out_signs)` + `rmsnorm(x, norm_w, eps)` +
/// `fwht32_in(..., next_in_signs)` -> FP32 (`M = 1` decode & fallback).
kernel void fwht32_out_add_rmsnorm_fwht32_in_f32(device const float* projected [[buffer(0)]],
                                                 device const uint* proj_out_signs [[buffer(1)]],
                                                 device float* x [[buffer(2)]],
                                                 device const float* norm_w [[buffer(3)]],
                                                 device const uint* next_in_signs [[buffer(4)]],
                                                 device float* out [[buffer(5)]],
                                                 constant uint2& dims [[buffer(6)]], // (rows, cols)
                                                 constant float& eps [[buffer(7)]],
                                                 uint row [[threadgroup_position_in_grid]],
                                                 ushort sg [[simdgroup_index_in_threadgroup]],
                                                 ushort lane [[thread_index_in_simdgroup]]) {
    const uint rows = dims.x;
    const uint cols = dims.y;
    if (row >= rows || cols == 0u || (cols & 31u) != 0u) {
        return;
    }
    threadgroup float sg_sq[FWHT32_NORM_SG];
    const ulong row_off = ulong(row) * ulong(cols);
    device const float* p_row = projected + row_off;
    device float* x_row = x + row_off;
    device float* out_row = out + row_off;
    const uint blocks = cols >> 5u;
    float sq = 0.0f;
    for (uint b = uint(sg); b < blocks; b += FWHT32_NORM_SG) {
        const uint col = b * 32u + uint(lane);
        const float p = fwht32_apply_sign(fwht32_lane(p_row[col], lane), proj_out_signs[b], lane);
        const float nx = x_row[col] + p;
        x_row[col] = nx;
        sq = fma(nx, nx, sq);
    }
    const float rrms = fwht32_reduce_row_rrms(sq, cols, eps, sg, lane, sg_sq);
    for (uint b = uint(sg); b < blocks; b += FWHT32_NORM_SG) {
        const uint col = b * 32u + uint(lane);
        const float normed = x_row[col] * rrms * norm_w[col];
        out_row[col] = fwht32_lane(fwht32_apply_sign(normed, next_in_signs[b], lane), lane);
    }
}

/// Fused `x += fwht32_out(projected)` + `rmsnorm` + `fwht32_in` -> zero-padded FP16.
kernel void fwht32_out_add_rmsnorm_fwht32_in_to_f16(device const float* projected [[buffer(0)]],
                                                    device const uint* proj_out_signs [[buffer(1)]],
                                                    device float* x [[buffer(2)]],
                                                    device const float* norm_w [[buffer(3)]],
                                                    device const uint* next_in_signs [[buffer(4)]],
                                                    device half* out_half [[buffer(5)]],
                                                    constant uint3& dims [[buffer(6)]], // (rows, cols, padded_rows)
                                                    constant float& eps [[buffer(7)]],
                                                    uint row [[threadgroup_position_in_grid]],
                                                    uint tid [[thread_index_in_threadgroup]],
                                                    ushort sg [[simdgroup_index_in_threadgroup]],
                                                    ushort lane [[thread_index_in_simdgroup]]) {
    const uint rows = dims.x;
    const uint cols = dims.y;
    const uint padded_rows = dims.z;
    if (row >= padded_rows || cols == 0u || (cols & 31u) != 0u) {
        return;
    }
    device half* dst_row = out_half + ulong(row) * ulong(cols);
    if (row >= rows) {
        device half4* dst4 = reinterpret_cast<device half4*>(dst_row);
        for (uint i = tid; i < (cols >> 2u); i += FWHT32_NORM_SG * 32u) {
            dst4[i] = half4(0.0h);
        }
        return;
    }
    threadgroup float sg_sq[FWHT32_NORM_SG];
    const ulong row_off = ulong(row) * ulong(cols);
    device const float* p_row = projected + row_off;
    device float* x_row = x + row_off;
    const uint blocks = cols >> 5u;
    float sq = 0.0f;
    for (uint b = uint(sg); b < blocks; b += FWHT32_NORM_SG) {
        const uint col = b * 32u + uint(lane);
        const float p = fwht32_apply_sign(fwht32_lane(p_row[col], lane), proj_out_signs[b], lane);
        const float nx = x_row[col] + p;
        x_row[col] = nx;
        sq = fma(nx, nx, sq);
    }
    const float rrms = fwht32_reduce_row_rrms(sq, cols, eps, sg, lane, sg_sq);
    for (uint b = uint(sg); b < blocks; b += FWHT32_NORM_SG) {
        const uint col = b * 32u + uint(lane);
        const float normed = x_row[col] * rrms * norm_w[col];
        const float rot = fwht32_lane(fwht32_apply_sign(normed, next_in_signs[b], lane), lane);
        dst_row[col] = half(clamp(rot, -65504.0f, 65504.0f));
    }
}

/// Fused `x += fwht32_out(projected)` + `rmsnorm` + `fwht32_in` -> padded FP16 + `row_sums`.
kernel void fwht32_out_add_rmsnorm_fwht32_in_to_f16_rowsums(device const float* projected [[buffer(0)]],
                                                            device const uint* proj_out_signs [[buffer(1)]],
                                                            device float* x [[buffer(2)]],
                                                            device const float* norm_w [[buffer(3)]],
                                                            device const uint* next_in_signs [[buffer(4)]],
                                                            device half* out_half [[buffer(5)]],
                                                            device float* row_sums [[buffer(6)]],
                                                            constant uint3& dims [[buffer(7)]], // (rows, cols, padded_rows)
                                                            constant float& eps [[buffer(8)]],
                                                            uint row [[threadgroup_position_in_grid]],
                                                            ushort sg [[simdgroup_index_in_threadgroup]],
                                                            ushort lane [[thread_index_in_simdgroup]]) {
    const uint rows = dims.x;
    const uint cols = dims.y;
    const uint padded_rows = dims.z;
    if (row >= padded_rows || cols == 0u || (cols & 63u) != 0u) {
        return;
    }
    device half* dst_row = out_half + ulong(row) * ulong(cols);
    const uint groups = cols >> 6u;
    if (row >= rows) {
        for (uint g = uint(sg); g < groups; g += FWHT32_NORM_SG) {
            dst_row[g * 64u + uint(lane)] = half(0.0h);
            dst_row[g * 64u + 32u + uint(lane)] = half(0.0h);
            if (lane == 0u) {
                row_sums[g * 16u + row] = 0.0f;
            }
        }
        return;
    }
    threadgroup float sg_sq[FWHT32_NORM_SG];
    const ulong row_off = ulong(row) * ulong(cols);
    device const float* p_row = projected + row_off;
    device float* x_row = x + row_off;
    const uint blocks = cols >> 5u;
    float sq = 0.0f;
    for (uint b = uint(sg); b < blocks; b += FWHT32_NORM_SG) {
        const uint col = b * 32u + uint(lane);
        const float p = fwht32_apply_sign(fwht32_lane(p_row[col], lane), proj_out_signs[b], lane);
        const float nx = x_row[col] + p;
        x_row[col] = nx;
        sq = fma(nx, nx, sq);
    }
    const float rrms = fwht32_reduce_row_rrms(sq, cols, eps, sg, lane, sg_sq);
    for (uint g = uint(sg); g < groups; g += FWHT32_NORM_SG) {
        const uint c0 = g * 64u + uint(lane);
        const uint c1 = c0 + 32u;
        const float r0 = fwht32_lane(fwht32_apply_sign(x_row[c0] * rrms * norm_w[c0], next_in_signs[g * 2u], lane), lane);
        const float r1 = fwht32_lane(fwht32_apply_sign(x_row[c1] * rrms * norm_w[c1], next_in_signs[g * 2u + 1u], lane), lane);
        const float gsum = simd_sum(r0 + r1);
        dst_row[c0] = half(clamp(r0, -65504.0f, 65504.0f));
        dst_row[c1] = half(clamp(r1, -65504.0f, 65504.0f));
        if (lane == 0u) {
            row_sums[g * 16u + row] = gsum;
        }
    }
}

/// Fused `x += fwht32_out(projected)` + `rmsnorm` + `fwht32_in` -> W4A8 INT8 `codes` + `scales`
/// (plus optional FP16 `out_half` when `dims.w > 0`).
kernel void fwht32_out_add_rmsnorm_fwht32_in_to_i8_g64(device const float* projected [[buffer(0)]],
                                                       device const uint* proj_out_signs [[buffer(1)]],
                                                       device float* x [[buffer(2)]],
                                                       device const float* norm_w [[buffer(3)]],
                                                       device const uint* next_in_signs [[buffer(4)]],
                                                       device char* codes [[buffer(5)]],
                                                       device float2* scales [[buffer(6)]],
                                                       device half* out_half [[buffer(7)]],
                                                       constant uint4& dims [[buffer(8)]], // (rows, cols, storage_rows, f16_padded_rows)
                                                       constant float& eps [[buffer(9)]],
                                                       uint row [[threadgroup_position_in_grid]],
                                                       uint tid [[thread_index_in_threadgroup]],
                                                       ushort sg [[simdgroup_index_in_threadgroup]],
                                                       ushort lane [[thread_index_in_simdgroup]]) {
    const uint rows = dims.x;
    const uint cols = dims.y;
    const uint storage_rows = dims.z;
    const uint f16_padded_rows = dims.w;
    const uint max_rows = max(rows, f16_padded_rows);
    if (row >= max_rows || cols == 0u || (cols & 63u) != 0u) {
        return;
    }
    if (row >= rows) {
        if (f16_padded_rows > 0u) {
            device half4* dst4 = reinterpret_cast<device half4*>(out_half + ulong(row) * ulong(cols));
            for (uint i = tid; i < (cols >> 2u); i += FWHT32_NORM_SG * 32u) {
                dst4[i] = half4(0.0h);
            }
        }
        return;
    }
    threadgroup float sg_sq[FWHT32_NORM_SG];
    const ulong row_off = ulong(row) * ulong(cols);
    device const float* p_row = projected + row_off;
    device float* x_row = x + row_off;
    const uint blocks = cols >> 5u;
    float sq = 0.0f;
    for (uint b = uint(sg); b < blocks; b += FWHT32_NORM_SG) {
        const uint col = b * 32u + uint(lane);
        const float p = fwht32_apply_sign(fwht32_lane(p_row[col], lane), proj_out_signs[b], lane);
        const float nx = x_row[col] + p;
        x_row[col] = nx;
        sq = fma(nx, nx, sq);
    }
    const float rrms = fwht32_reduce_row_rrms(sq, cols, eps, sg, lane, sg_sq);
    const uint groups = cols >> 6u;
    device half* dst_half = (f16_padded_rows > 0u) ? (out_half + row_off) : nullptr;
    for (uint g = uint(sg); g < groups; g += FWHT32_NORM_SG) {
        const uint c0 = g * 64u + uint(lane);
        const uint c1 = c0 + 32u;
        const float r0 = fwht32_lane(fwht32_apply_sign(x_row[c0] * rrms * norm_w[c0], next_in_signs[g * 2u], lane), lane);
        const float r1 = fwht32_lane(fwht32_apply_sign(x_row[c1] * rrms * norm_w[c1], next_in_signs[g * 2u + 1u], lane), lane);
        fwht32_w4a8_quantize_group64(r0, r1, row, cols, storage_rows, g, lane, codes, scales);
        if (dst_half != nullptr) {
            dst_half[c0] = half(clamp(r0, -65504.0f, 65504.0f));
            dst_half[c1] = half(clamp(r1, -65504.0f, 65504.0f));
        }
    }
}

/// Fused output RHT + 2-way split (`[rows, c0 + c1]` -> `out0 [rows, c0]`, `out1 [rows, c1]`).
kernel void fwht32_out_split2_f32(device const float* src [[buffer(0)]],
                                  device const uint* signs [[buffer(1)]],
                                  device float* out0 [[buffer(2)]],
                                  device float* out1 [[buffer(3)]],
                                  constant uint3& dims [[buffer(4)]], // (rows, c0, c1)
                                  uint2 tgpig [[threadgroup_position_in_grid]],
                                  ushort sg [[simdgroup_index_in_threadgroup]],
                                  ushort lane [[thread_index_in_simdgroup]]) {
    const uint rows = dims.x;
    const uint c0 = dims.y;
    const uint c1 = dims.z;
    const uint total_cols = c0 + c1;
    const uint row = tgpig.y;
    const uint block = tgpig.x * FWHT32_SG_PER_TG + uint(sg);
    if (row >= rows || block >= (total_cols >> 5u)) {
        return;
    }
    const uint col = block * 32u + uint(lane);
    float v = fwht32_lane(src[ulong(row) * ulong(total_cols) + ulong(col)], lane);
    v = fwht32_apply_sign(v, signs[block], lane);
    if (col < c0) {
        out0[ulong(row) * ulong(c0) + ulong(col)] = v;
    } else {
        out1[ulong(row) * ulong(c1) + ulong(col - c0)] = v;
    }
}

/// Fused output RHT + 3-way split (`[rows, c0 + c1 + c2]` -> `out0`, `out1`, `out2`).
kernel void fwht32_out_split3_f32(device const float* src [[buffer(0)]],
                                  device const uint* signs [[buffer(1)]],
                                  device float* out0 [[buffer(2)]],
                                  device float* out1 [[buffer(3)]],
                                  device float* out2 [[buffer(4)]],
                                  constant uint4& dims [[buffer(5)]], // (rows, c0, c1, c2)
                                  uint2 tgpig [[threadgroup_position_in_grid]],
                                  ushort sg [[simdgroup_index_in_threadgroup]],
                                  ushort lane [[thread_index_in_simdgroup]]) {
    const uint rows = dims.x;
    const uint c0 = dims.y;
    const uint c1 = dims.z;
    const uint c2 = dims.w;
    const uint total_cols = c0 + c1 + c2;
    const uint row = tgpig.y;
    const uint block = tgpig.x * FWHT32_SG_PER_TG + uint(sg);
    if (row >= rows || block >= (total_cols >> 5u)) {
        return;
    }
    const uint col = block * 32u + uint(lane);
    float v = fwht32_lane(src[ulong(row) * ulong(total_cols) + ulong(col)], lane);
    v = fwht32_apply_sign(v, signs[block], lane);
    if (col < c0) {
        out0[ulong(row) * ulong(c0) + ulong(col)] = v;
    } else if (col < c0 + c1) {
        out1[ulong(row) * ulong(c1) + ulong(col - c0)] = v;
    } else {
        out2[ulong(row) * ulong(c2) + ulong(col - c0 - c1)] = v;
    }
}

/// Fused in-place output RHT across three separate buffers (`qg`, `k`, `v` at `M = 1..8`).
kernel void fwht32_out_qkv3_f32(device float* out0 [[buffer(0)]],
                                device float* out1 [[buffer(1)]],
                                device float* out2 [[buffer(2)]],
                                device const uint* signs0 [[buffer(3)]],
                                device const uint* signs1 [[buffer(4)]],
                                device const uint* signs2 [[buffer(5)]],
                                constant uint4& dims [[buffer(6)]], // (rows, c0, c1, c2)
                                uint2 tgpig [[threadgroup_position_in_grid]],
                                ushort sg [[simdgroup_index_in_threadgroup]],
                                ushort lane [[thread_index_in_simdgroup]]) {
    const uint rows = dims.x;
    const uint c0 = dims.y;
    const uint c1 = dims.z;
    const uint c2 = dims.w;
    const uint b0 = c0 >> 5u;
    const uint b1 = c1 >> 5u;
    const uint b2 = c2 >> 5u;
    const uint row = tgpig.y;
    const uint block = tgpig.x * FWHT32_SG_PER_TG + uint(sg);
    if (row >= rows || block >= (b0 + b1 + b2)) {
        return;
    }
    if (block < b0) {
        const ulong idx = ulong(row) * ulong(c0) + ulong(block * 32u + uint(lane));
        out0[idx] = fwht32_apply_sign(fwht32_lane(out0[idx], lane), signs0[block], lane);
    } else if (block < b0 + b1) {
        const uint lb = block - b0;
        const ulong idx = ulong(row) * ulong(c1) + ulong(lb * 32u + uint(lane));
        out1[idx] = fwht32_apply_sign(fwht32_lane(out1[idx], lane), signs1[lb], lane);
    } else {
        const uint lb = block - b0 - b1;
        const ulong idx = ulong(row) * ulong(c2) + ulong(lb * 32u + uint(lane));
        out2[idx] = fwht32_apply_sign(fwht32_lane(out2[idx], lane), signs2[lb], lane);
    }
}

/// Fused MLP bridge from concatenated BF16 `[rows, 2 * cols]` (`[gate, up]`) -> W4A8 INT8 `codes` + `scales`.
kernel void fwht32_bf16_concat_swiglu_fwht32_to_i8_g64(device const ushort* gate_up [[buffer(0)]],
                                                       device const uint* gate_out_signs [[buffer(1)]],
                                                       device const uint* up_out_signs [[buffer(2)]],
                                                       device const uint* down_in_signs [[buffer(3)]],
                                                       device char* codes [[buffer(4)]],
                                                       device float2* scales [[buffer(5)]],
                                                       constant uint3& dims [[buffer(6)]], // (rows, cols, storage_rows)
                                                       uint2 tgpig [[threadgroup_position_in_grid]],
                                                       ushort sg [[simdgroup_index_in_threadgroup]],
                                                       ushort lane [[thread_index_in_simdgroup]]) {
    const uint rows = dims.x;
    const uint cols = dims.y;
    const uint storage_rows = dims.z;
    const uint row = tgpig.y;
    const uint g = tgpig.x * FWHT32_SG_PER_TG + uint(sg);
    if (row >= rows || g >= (cols >> 6u)) {
        return;
    }
    const ulong row_base = ulong(row) * ulong(cols * 2u);
    const ulong g_base = row_base + ulong(g * 64u);
    const ulong u_base = g_base + ulong(cols);
    const uint b0 = g * 2u;
    const uint b1 = b0 + 1u;

    const float g0 = fwht32_apply_sign(
        fwht32_lane(fwht32_bf16_to_f32(gate_up[g_base + ulong(lane)]), lane),
        gate_out_signs[b0],
        lane);
    const float u0 = fwht32_apply_sign(
        fwht32_lane(fwht32_bf16_to_f32(gate_up[u_base + ulong(lane)]), lane),
        up_out_signs[b0],
        lane);
    const float r0 = fwht32_lane(fwht32_apply_sign(fwht32_silu(g0) * u0, down_in_signs[b0], lane), lane);

    const float g1 = fwht32_apply_sign(
        fwht32_lane(fwht32_bf16_to_f32(gate_up[g_base + 32ul + ulong(lane)]), lane),
        gate_out_signs[b1],
        lane);
    const float u1 = fwht32_apply_sign(
        fwht32_lane(fwht32_bf16_to_f32(gate_up[u_base + 32ul + ulong(lane)]), lane),
        up_out_signs[b1],
        lane);
    const float r1 = fwht32_lane(fwht32_apply_sign(fwht32_silu(g1) * u1, down_in_signs[b1], lane), lane);

    fwht32_w4a8_quantize_group64(r0, r1, row, cols, storage_rows, g, lane, codes, scales);
}

/// Fused MLP bridge from concatenated BF16 `[rows, 2 * cols]` (`[gate, up]`) -> zero-padded FP16.
kernel void fwht32_bf16_concat_swiglu_fwht32_to_f16(device const ushort* gate_up [[buffer(0)]],
                                                    device const uint* gate_out_signs [[buffer(1)]],
                                                    device const uint* up_out_signs [[buffer(2)]],
                                                    device const uint* down_in_signs [[buffer(3)]],
                                                    device half* out_half [[buffer(4)]],
                                                    constant uint3& dims [[buffer(5)]], // (rows, cols, padded_rows)
                                                    uint2 tgpig [[threadgroup_position_in_grid]],
                                                    ushort sg [[simdgroup_index_in_threadgroup]],
                                                    ushort lane [[thread_index_in_simdgroup]]) {
    const uint rows = dims.x;
    const uint cols = dims.y;
    const uint padded_rows = dims.z;
    const uint row = tgpig.y;
    const uint block = tgpig.x * FWHT32_SG_PER_TG + uint(sg);
    if (row >= padded_rows || block >= (cols >> 5u)) {
        return;
    }
    const uint col = block * 32u + uint(lane);
    const ulong dst_idx = ulong(row) * ulong(cols) + ulong(col);
    if (row >= rows) {
        out_half[dst_idx] = half(0.0h);
        return;
    }
    const ulong row_base = ulong(row) * ulong(cols * 2u);
    const float g_val = fwht32_apply_sign(
        fwht32_lane(fwht32_bf16_to_f32(gate_up[row_base + ulong(col)]), lane),
        gate_out_signs[block],
        lane);
    const float u_val = fwht32_apply_sign(
        fwht32_lane(fwht32_bf16_to_f32(gate_up[row_base + ulong(cols + col)]), lane),
        up_out_signs[block],
        lane);
    const float rot = fwht32_lane(fwht32_apply_sign(fwht32_silu(g_val) * u_val, down_in_signs[block], lane), lane);
    out_half[dst_idx] = half(clamp(rot, -65504.0f, 65504.0f));
}
