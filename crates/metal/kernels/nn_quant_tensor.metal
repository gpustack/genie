// ---------------------------------------------------------------------------
// Apple10+ Metal 4 MXU-Repacked W4A8 (`Q4G64` & `Q4G32`) Tensor Kernels
// ---------------------------------------------------------------------------
//
// Generic, model-agnostic operator primitives for Apple10+ (`metal4`) matrix
// execution units (`mpp::tensor_ops::matmul2d` `16x32x16` `int8 x int8 -> int32`):
//
// 1. Load-time weight & metadata repacking (`q4_repack_w4a8_mxu_g64`,
//    `q4_repack_w4a8_mxu_g32`):
//    Reorders 32-output-row blocks into simdgroup-lane-contiguous `uint4` words
//    (`[n_blocks, k_groups, ... , 32]`) and packs `(scale_bf16, bias_bf16)` into
//    sequential `uint32` metadata (`[n_blocks, k_groups, 32]`), turning scattered
//    row-strided 8-byte loads and cross-lane shuffles into 100% coalesced 512-byte
//    vector loads with zero `simd_shuffle` instructions in the inner K-loop.
//
// 2. Fused activation quantizers (`rmsnorm_to_i8_g64`, `add_rmsnorm_to_i8_g64`,
//    `swiglu_concat_bf16_to_i8_g64`, `swiglu_concat_bf16_fwht32_in_to_i8_g64`,
//    `gdn_norm_gate_to_i8_g64`, and `Q4G32` variants):
//    Eliminate intermediate FP32/BF16 DRAM round-trips before W4A8 projections.
//
// 3. Regime-specialized MXU W4A8 schedules & register-only `fwht32` epilogues:
//    - Prefill / wide blocks (`m128n64`, `m64n64`, `m64n128`)
//    - Small-M speculative verify (`m32` intra-TG `SK=2`, `m16` intra-TG `SK=4`,
//      single 16-row accumulator per simdgroup, zero global split-K reduce pass)
//    - Single-row decode (`q4_gemv_mxu_g64`, `q4_gemv_mxu_g32`, `SK=8` intra-TG)
//    - In-register 32-point Walsh-Hadamard (`fwht32_out`) + optional residual/bias
//      epilogues (`EPI = 0..5`) with zero threadgroup SRAM overhead.

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#include <metal_tensor>
#ifndef __MetalTensorOpsAvailability__
#define __MetalTensorOpsAvailability__
#define __TENSOR_OPS_SUPPORT_DEPLOYMENT_TARGET_26_2 1
#define __TENSOR_OPS_SUPPORT_DEPLOYMENT_TARGET_27_0 ((__ENVIRONMENT_OS_VERSION_MIN_REQUIRED__) >= 270000)
#define __TENSOR_OPS_SUPPORT_DEPLOYMENT_TARGET_27_3 ((__ENVIRONMENT_OS_VERSION_MIN_REQUIRED__) >= 270300)
#endif
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

constant uint GDN_TILED_KV_FLAG = 0x80000000u;
constant uint GDN_KEY_HEADS_MASK = 0x7FFFFFFFu;

namespace {

constant int MXU_FRAG_M = 16;
constant int MXU_FRAG_N = 32;
constant int MXU_FRAG_K = 16;
constant int MXU_ELEMS = 16;
constant float MXU_INV_SQRT32 = 0.17677669529663687f;

static inline void mxu_unpack_scales8_zp(uint4 sc4, thread float (&sw)[8]) {
    sw[0] = as_type<float>(sc4.x << 16u);
    sw[1] = as_type<float>(sc4.y << 16u);
    sw[2] = as_type<float>(sc4.z << 16u);
    sw[3] = as_type<float>(sc4.w << 16u);
    sw[4] = as_type<float>(sc4.x & 0xffff0000u);
    sw[5] = as_type<float>(sc4.y & 0xffff0000u);
    sw[6] = as_type<float>(sc4.z & 0xffff0000u);
    sw[7] = as_type<float>(sc4.w & 0xffff0000u);
}

// Epilogue specialization modes:
//   0: F32 store (`out[m, n] = val`)
//   1: BF16 store (`out[m, n] = bfloat(val)`)
//   2: F32 residual add (`out[m, n] += val`)
//   3: FWHT32 + F32 store
//   4: FWHT32 + BF16 store
//   5: FWHT32 + F32 residual add
constant uint EPI_BF16 = 1u;
constant uint EPI_ADD_F32 = 2u;
constant uint EPI_FWHT32_F32 = 3u;
constant uint EPI_FWHT32_BF16 = 4u;
constant uint EPI_FWHT32_ADD_F32 = 5u;

static inline float mxu_bf16_to_f32(ushort bits) {
    return as_type<float>(uint(bits) << 16u);
}

static inline float mxu_silu(float x) {
    return x / (1.0f + exp(-x));
}

/// Lane `(x, y)` coordinate inside Apple10's `16x32x16` `int8` `matmul2d` fragment.
/// `cx = coord.x >> 2` is `(bit3(lane) << 1) | bit0(lane)` in `0..3`.
/// `cy = coord.y`      is `(bit4(lane) << 2) | ((lane >> 1) & 3)` in `0..7`.
static inline short2 mxu_coord(ushort lane) {
    const short qid = short(lane >> 2u);
    return short2(((qid & 2) | short(lane & 1u)) * 4, (qid & 4) | short((lane >> 1u) & 3u));
}

/// Map linear tile index `at` onto `(col_tile, row_tile)` in vertical strips of
/// `walk` row tiles so weight columns stay hot in GPU L2 / SLC.
static inline uint2 mxu_walk_2d(uint at, uint col_tiles, uint row_tiles, uint walk) {
    const uint strip = at / (walk * col_tiles);
    const uint rem = at - strip * (walk * col_tiles);
    const uint strip_h = min(walk, row_tiles - strip * walk);
    return uint2(rem / strip_h, strip * walk + (rem % strip_h));
}

/// 1-lane-per-element Block-32 Walsh-Hadamard butterfly across all 32 lanes of a SIMD group.
static inline float mxu_fwht32_lane(float v, ushort lane) {
    #pragma unroll
    for (ushort stride = 1u; stride < 32u; stride <<= 1u) {
        const float partner = simd_shuffle_xor(v, stride);
        v = fma(v, (lane & stride) ? -1.0f : 1.0f, partner);
    }
    return v * MXU_INV_SQRT32;
}

static inline void mxu_store_quad(uint epi,
                                  float4 val,
                                  uint m,
                                  uint n0,
                                  uint out_features,
                                  uint out_stride,
                                  bool has_bias,
                                  device const ushort* out_bias,
                                  device void* out_raw) {
    if (has_bias) {
        if (n0 + 3u < out_features) {
            const ushort4 bb = *reinterpret_cast<device const ushort4*>(out_bias + n0);
            val += as_type<float4>(uint4(bb) << 16u);
        } else {
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                if (n0 + j < out_features) {
                    val[j] += mxu_bf16_to_f32(out_bias[n0 + j]);
                }
            }
        }
    }

    const bool aligned_vec = ((out_stride & 3u) == 0u) && (n0 + 3u < out_features);
    if (epi == EPI_BF16 || epi == EPI_FWHT32_BF16) {
        device bfloat* out = static_cast<device bfloat*>(out_raw);
        device bfloat* dst = out + ulong(m) * ulong(out_stride) + ulong(n0);
        if (aligned_vec) {
            *reinterpret_cast<device bfloat4*>(dst) =
                bfloat4(bfloat(val.x), bfloat(val.y), bfloat(val.z), bfloat(val.w));
        } else {
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                if (n0 + j < out_features) {
                    dst[j] = bfloat(val[j]);
                }
            }
        }
    } else if (epi == EPI_ADD_F32 || epi == EPI_FWHT32_ADD_F32) {
        device float* out = static_cast<device float*>(out_raw);
        device float* dst = out + ulong(m) * ulong(out_stride) + ulong(n0);
        if (aligned_vec) {
            *reinterpret_cast<device float4*>(dst) += val;
        } else {
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                if (n0 + j < out_features) {
                    dst[j] += val[j];
                }
            }
        }
    } else {
        device float* out = static_cast<device float*>(out_raw);
        device float* dst = out + ulong(m) * ulong(out_stride) + ulong(n0);
        if (aligned_vec) {
            *reinterpret_cast<device float4*>(dst) = val;
        } else {
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                if (n0 + j < out_features) {
                    dst[j] = val[j];
                }
            }
        }
    }
}

/// Apply an 8-lane `float4` natural-order 32-element Walsh-Hadamard transform in registers
/// (`4` independent rows per 32-lane SIMDgroup pass: `l_row = lane >> 3` in `0..3`,
/// `l_col = (lane & 7) * 4` in `{0, 4, ..., 28}`).
static inline float4 mxu_fwht32_vec4(float4 v, ushort lane, float4 sign4) {
    const float a0 = v.x + v.y;
    const float a1 = v.x - v.y;
    const float a2 = v.z + v.w;
    const float a3 = v.z - v.w;
    v = float4(a0 + a2, a1 + a3, a0 - a2, a1 - a3);
    #pragma unroll
    for (ushort st = 1u; st <= 4u; st <<= 1u) {
        const float4 p = simd_shuffle_xor(v, st);
        v = ((lane & st) != 0u) ? (p - v) : (p + v);
    }
    return v * sign4;
}

static inline float4 mxu_sign4_from_word(uint sign_word, ushort l_col) {
    const uint sbits = (sign_word >> l_col) & 0xfu;
    return float4(
        (sbits & 1u) ? -MXU_INV_SQRT32 : MXU_INV_SQRT32,
        (sbits & 2u) ? -MXU_INV_SQRT32 : MXU_INV_SQRT32,
        (sbits & 4u) ? -MXU_INV_SQRT32 : MXU_INV_SQRT32,
        (sbits & 8u) ? -MXU_INV_SQRT32 : MXU_INV_SQRT32);
}

/// In-register 32-element natural-order Walsh-Hadamard transform directly on an Apple10 MXU
/// `16x32x16` fragment row pair `(lo, hi)` (`lo` = cols `cx*4 .. cx*4+3`, `hi` = cols `16 + cx*4 .. 19 + cx*4`).
///
/// Because `mxu_coord(lane)` maps `cy = (bit4 << 2) | (bit2 << 1) | bit1` and
/// `cx = (bit3 << 1) | bit0`, all 4 lanes holding row `cy` share identical `(bit4, bit2, bit1)`
/// and differ strictly by `lane ^ 1u` (`cx ^ 1`, stride 4) and `lane ^ 8u` (`cx ^ 2`, stride 8),
/// while `lo` and `hi` hold the two 16-column halves inside the same lane (`stride 16`, 0 shuffles).
/// Executes exact FP32 `H_32` + output sign flip in 4 `simd_shuffle_xor`s with `0 B` SRAM and `0` barriers.
static inline void mxu_fwht32_frag_pair(thread float4& lo,
                                        thread float4& hi,
                                        ushort lane,
                                        float4 sign_lo,
                                        float4 sign_hi) {
    {
        const float a0 = lo.x + lo.y, a1 = lo.x - lo.y;
        const float a2 = lo.z + lo.w, a3 = lo.z - lo.w;
        lo = float4(a0 + a2, a1 + a3, a0 - a2, a1 - a3);
    }
    {
        const float b0 = hi.x + hi.y, b1 = hi.x - hi.y;
        const float b2 = hi.z + hi.w, b3 = hi.z - hi.w;
        hi = float4(b0 + b2, b1 + b3, b0 - b2, b1 - b3);
    }
    {
        const float4 p_lo = simd_shuffle_xor(lo, 1u);
        const float4 p_hi = simd_shuffle_xor(hi, 1u);
        const bool odd1 = (lane & 1u) != 0u;
        lo = odd1 ? (p_lo - lo) : (p_lo + lo);
        hi = odd1 ? (p_hi - hi) : (p_hi + hi);
    }
    {
        const float4 p_lo = simd_shuffle_xor(lo, 8u);
        const float4 p_hi = simd_shuffle_xor(hi, 8u);
        const bool odd8 = (lane & 8u) != 0u;
        lo = odd8 ? (p_lo - lo) : (p_lo + lo);
        hi = odd8 ? (p_hi - hi) : (p_hi + hi);
    }
    const float4 sum16 = lo + hi;
    const float4 diff16 = lo - hi;
    lo = sum16 * sign_lo;
    hi = diff16 * sign_hi;
}

/// Zero-SRAM (`0 B`), zero-barrier (`0`), single-write epilogue for all `EPI = 0..5` modes.
template <uint EPI>
static inline void mxu_write_frag16_reg(const thread float* cf,
                                        uint row_base,
                                        uint col_base,
                                        uint rows,
                                        uint out_features,
                                        uint out_stride,
                                        uint flags,
                                        uint cx,
                                        uint cy,
                                        ushort lane,
                                        device const uint* out_signs,
                                        device const ushort* out_bias,
                                        device void* out_raw) {
    constexpr bool DO_FWHT = (EPI == EPI_FWHT32_F32 || EPI == EPI_FWHT32_BF16 || EPI == EPI_FWHT32_ADD_F32);
    const bool has_bias = (flags & 1u) != 0u;
    float4 sign_lo = float4(0.0f);
    float4 sign_hi = float4(0.0f);
    if constexpr (DO_FWHT) {
        const uint sw = out_signs[col_base >> 5u];
        sign_lo = mxu_sign4_from_word(sw, ushort(cx * 4u));
        sign_hi = mxu_sign4_from_word(sw, ushort(16u + cx * 4u));
    }
    #pragma unroll
    for (uint r = 0u; r < 2u; ++r) {
        if (row_base + r * 8u >= rows) {
            break;
        }
        const uint e_lo = r * 4u;
        const uint e_hi = 8u + r * 4u;
        float4 lo = float4(cf[e_lo + 0u], cf[e_lo + 1u], cf[e_lo + 2u], cf[e_lo + 3u]);
        float4 hi = float4(cf[e_hi + 0u], cf[e_hi + 1u], cf[e_hi + 2u], cf[e_hi + 3u]);
        if constexpr (DO_FWHT) {
            mxu_fwht32_frag_pair(lo, hi, lane, sign_lo, sign_hi);
        }
        const uint m = row_base + r * 8u + cy;
        if (m < rows) {
            mxu_store_quad(EPI, lo, m, col_base + cx * 4u, out_features, out_stride, has_bias, out_bias, out_raw);
            mxu_store_quad(EPI, hi, m, col_base + 16u + cx * 4u, out_features, out_stride, has_bias, out_bias, out_raw);
        }
    }
}

template <uint EPI>
static inline void mxu_write_frag16_smem(const thread float* cf,
                                         threadgroup float* sg_smem,
                                         uint row_base,
                                         uint col_base,
                                         uint rows,
                                         uint out_features,
                                         uint out_stride,
                                         uint flags,
                                         uint cx,
                                         uint cy,
                                         ushort lane,
                                         device const uint* out_signs,
                                         device const ushort* out_bias,
                                         device void* out_raw) {
    (void)sg_smem;
    mxu_write_frag16_reg<EPI>(
        cf, row_base, col_base, rows, out_features, out_stride, flags,
        cx, cy, lane, out_signs, out_bias, out_raw);
}

template <uint EPI>
static inline void mxu_write_frag16_dma(const thread float* cf,
                                        threadgroup float* sg_smem8,
                                        uint row_base,
                                        uint col_base,
                                        uint rows,
                                        uint out_features,
                                        uint out_stride,
                                        uint flags,
                                        uint cx,
                                        uint cy,
                                        ushort lane,
                                        device const uint* out_signs,
                                        device const ushort* out_bias,
                                        device void* out_raw) {
    (void)sg_smem8;
    mxu_write_frag16_reg<EPI>(
        cf, row_base, col_base, rows, out_features, out_stride, flags,
        cx, cy, lane, out_signs, out_bias, out_raw);
}

template <uint EPI>
static inline void mxu_write_frag16_smem4(const thread float* cf,
                                          threadgroup float* sg_smem,
                                          uint row_base,
                                          uint col_base,
                                          uint rows,
                                          uint out_features,
                                          uint out_stride,
                                          uint flags,
                                          uint cx,
                                          uint cy,
                                          ushort lane,
                                          device const uint* out_signs,
                                          device const ushort* out_bias,
                                          device void* out_raw) {
    (void)sg_smem;
    mxu_write_frag16_reg<EPI>(
        cf, row_base, col_base, rows, out_features, out_stride, flags,
        cx, cy, lane, out_signs, out_bias, out_raw);
}

/// Quantize 4 contiguous floats owned by `sub` (`0..15`) within a 64-element group
/// into pre-deinterleaved `int8_t` codes + `float2(s_x, sum_x)` metadata.
static inline void mxu_quantize_g64_sub16(float4 xv,
                                          uint row,
                                          uint cols,
                                          uint storage_rows,
                                          uint g,
                                          ushort sub,
                                          device char* codes,
                                          device float2* scales) {
#pragma clang fp reassociate(off)
    uint non_finite = any((as_type<uint4>(xv) & 0x7f800000u) == 0x7f800000u) ? 1u : 0u;
    float m = max(max(fabs(xv.x), fabs(xv.y)), max(fabs(xv.z), fabs(xv.w)));
    float sum_x = (xv.x + xv.y) + (xv.z + xv.w);

    #pragma unroll
    for (ushort mask = 1u; mask <= 8u; mask <<= 1u) {
        m = max(m, simd_shuffle_xor(m, mask));
        sum_x += simd_shuffle_xor(sum_x, mask);
        non_finite |= simd_shuffle_xor(non_finite, mask);
    }

    const bool coded = (m > 0x1p-100f) && (non_finite == 0u);
    const float inv = coded ? (127.0f / m) : 0.0f;
    const int4 q = int4(clamp(rint(xv * inv), float4(-127.0f), float4(127.0f)));
    const uint ev = uint(uchar(char(q.x))) | (uint(uchar(char(q.z))) << 8u);
    const uint od = uint(uchar(char(q.y))) | (uint(uchar(char(q.w))) << 8u);
    const uint send = ((sub & 1u) == 0u) ? od : ev;
    const uint peer = simd_shuffle_xor(send, 1u);
    const uint packed_q = ((sub & 1u) == 0u) ? (ev | (peer << 16u)) : (peer | (od << 16u));
    const ulong base = ulong(row) * ulong(cols) + ulong(g * 64u + uint(sub) * 4u);
    *reinterpret_cast<device uint*>(codes + base) = packed_q;

    if (sub == 0u) {
        const float s_x = coded ? (m * (1.0f / 127.0f)) : 0.0f;
        device uint2* dst = reinterpret_cast<device uint2*>(scales);
        dst[ulong(g) * ulong(storage_rows) + ulong(row)] =
            (non_finite == 0u)
                ? uint2(as_type<uint>(s_x), as_type<uint>(sum_x))
                : uint2(0x7fc00000u, 0x7fc00000u);
    }
}

/// Quantize 32 floats `x` owned across 32 lanes of one SIMD group into natural-order
/// `int8_t` codes + `float2(s_x, sum_x)` metadata (`[cols / 32, storage_rows]`).
static inline void mxu_quantize_g32_lane32(float x,
                                           uint row,
                                           uint cols,
                                           uint storage_rows,
                                           uint g32,
                                           ushort lane,
                                           device char* codes,
                                           device float2* scales) {
#pragma clang fp reassociate(off)
    uint non_finite = ((as_type<uint>(x) & 0x7f800000u) == 0x7f800000u) ? 1u : 0u;
    float m = fabs(x);
    float sum_x = x;

    #pragma unroll
    for (ushort mask = 1u; mask <= 16u; mask <<= 1u) {
        m = max(m, simd_shuffle_xor(m, mask));
        sum_x += simd_shuffle_xor(sum_x, mask);
        non_finite |= simd_shuffle_xor(non_finite, mask);
    }

    const bool coded = (m > 0x1p-100f) && (non_finite == 0u);
    const float inv = coded ? (127.0f / m) : 0.0f;
    const uint q_byte = uint(uchar(char(int(clamp(rint(x * inv), -127.0f, 127.0f)))));
    const ushort base_lane = ushort((lane & 7u) * 4u);
    const uint packed = simd_shuffle(q_byte, ushort(base_lane + 0u))
                      | (simd_shuffle(q_byte, ushort(base_lane + 1u)) << 8u)
                      | (simd_shuffle(q_byte, ushort(base_lane + 2u)) << 16u)
                      | (simd_shuffle(q_byte, ushort(base_lane + 3u)) << 24u);
    if (lane < 8u) {
        const ulong base = ulong(row) * ulong(cols) + ulong(g32 * 32u + uint(lane) * 4u);
        *reinterpret_cast<device uint*>(codes + base) = packed;
    }
    if (lane == 0u) {
        const float s_x = coded ? (m * (1.0f / 127.0f)) : 0.0f;
        device uint2* dst = reinterpret_cast<device uint2*>(scales);
        dst[ulong(g32) * ulong(storage_rows) + ulong(row)] =
            (non_finite == 0u)
                ? uint2(as_type<uint>(s_x), as_type<uint>(sum_x))
                : uint2(0x7fc00000u, 0x7fc00000u);
    }
}

/// Quantize 4 contiguous floats owned by `sub8` (`0..7`) within a 32-element group
/// into natural-order `int8_t` codes + `float2(s_x, sum_x)` metadata (`[cols / 32, storage_rows]`).
static inline void mxu_quantize_g32_sub8(float4 xv,
                                         uint row,
                                         uint cols,
                                         uint storage_rows,
                                         uint g32,
                                         ushort sub8,
                                         device char* codes,
                                         device float2* scales) {
#pragma clang fp reassociate(off)
    uint non_finite = any((as_type<uint4>(xv) & 0x7f800000u) == 0x7f800000u) ? 1u : 0u;
    float m = max(max(fabs(xv.x), fabs(xv.y)), max(fabs(xv.z), fabs(xv.w)));
    float sum_x = (xv.x + xv.y) + (xv.z + xv.w);

    #pragma unroll
    for (ushort mask = 1u; mask <= 4u; mask <<= 1u) {
        m = max(m, simd_shuffle_xor(m, mask));
        sum_x += simd_shuffle_xor(sum_x, mask);
        non_finite |= simd_shuffle_xor(non_finite, mask);
    }

    const bool coded = (m > 0x1p-100f) && (non_finite == 0u);
    const float inv = coded ? (127.0f / m) : 0.0f;
    const int4 q = int4(clamp(rint(xv * inv), float4(-127.0f), float4(127.0f)));
    const uint packed = uint(uchar(char(q.x)))
                      | (uint(uchar(char(q.y))) << 8u)
                      | (uint(uchar(char(q.z))) << 16u)
                      | (uint(uchar(char(q.w))) << 24u);
    const ulong base = ulong(row) * ulong(cols) + ulong(g32 * 32u + uint(sub8) * 4u);
    *reinterpret_cast<device uint*>(codes + base) = packed;

    if (sub8 == 0u) {
        const float s_x = coded ? (m * (1.0f / 127.0f)) : 0.0f;
        device uint2* dst = reinterpret_cast<device uint2*>(scales);
        dst[ulong(g32) * ulong(storage_rows) + ulong(row)] =
            (non_finite == 0u)
                ? uint2(as_type<uint>(s_x), as_type<uint>(sum_x))
                : uint2(0x7fc00000u, 0x7fc00000u);
    }
}

// ---------------------------------------------------------------------------
// Core Q4G64 MXU Simdgroup Loops
// ---------------------------------------------------------------------------

/// Single-loop accumulation of `32` rows x `32` cols for one simdgroup over `Q4G64`
/// MXU-tiled weights (`[n_blocks, k_groups_total, 2, 32]`) using four interleaved
/// `16x32x16` register-cooperative `matmul2d` ops per 64-group (`ct_a` = 2 VGPRs,
/// `ct_b` = 4 VGPRs, `acc0 + acc1` = 32 VGPRs), `volatile` zero-point byte loads,
/// post-MMA metadata folding, and single-path `2 KiB` SRAM `FWHT32` epilogues.
template <bool ZP, uint EPI>
static inline void mxu_q4g64_sg_32x32(device const char* codes,
                                      device const float2* x_scales,
                                      device const uint4* w_packed,
                                      device const uint4* w_meta,
                                      device void* out_raw,
                                      device const uint* out_signs,
                                      device const ushort* out_bias,
                                      threadgroup float* sg_smem,
                                      uint rows,
                                      uint out_features,
                                      uint in_features,
                                      uint storage_rows,
                                      uint out_stride,
                                      uint k_groups_total,
                                      uint flags,
                                      uint row_base,
                                      uint n_block,
                                      ushort lane) {
    const uint col_base = n_block * 32u;
    if (row_base >= rows || col_base >= out_features) {
        return;
    }
    const uint k_groups = in_features >> 6u;
    const short2 coord = mxu_coord(lane);
    const uint cx = uint(coord.x >> 2);
    const uint cy = uint(coord.y);

    constexpr auto desc_acc = matmul2d_descriptor(
        MXU_FRAG_M, MXU_FRAG_N, MXU_FRAG_K, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_set = matmul2d_descriptor(
        MXU_FRAG_M, MXU_FRAG_N, MXU_FRAG_K, false, true, true,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc_acc, execution_simdgroup> op;
    matmul2d<desc_set, execution_simdgroup> op_set;

    using ct_a_t = decltype(op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>());
    using ct_b_t = decltype(op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>());
    auto ct_a = op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto ct_b = op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto acc0 = op.template get_destination_cooperative_tensor<ct_a_t, ct_b_t, int32_t>();
    auto acc1 = op.template get_destination_cooperative_tensor<ct_a_t, ct_b_t, int32_t>();

    float cf[32];
    #pragma unroll
    for (int e = 0; e < 32; ++e) {
        cf[e] = 0.0f;
    }

    const uint m00 = min(row_base + cy, rows - 1u);
    const uint m01 = min(row_base + cy + 8u, rows - 1u);
    const uint m10 = min(row_base + 16u + cy, rows - 1u);
    const uint m11 = min(row_base + 24u + cy, rows - 1u);
    const uint w_stride = in_features >> 2u;
    const uint off01 = (m01 - m00) * w_stride;
    const uint off10 = (m10 - m00) * w_stride;
    const uint off11 = (m11 - m00) * w_stride;
    const ushort sd01 = ushort(m01 - m00);
    const ushort sd10 = ushort(m10 - m00);
    const ushort sd11 = ushort(m11 - m00);

    device const uint* a_ptr = reinterpret_cast<device const uint*>(
        codes + ulong(m00) * ulong(in_features) + ulong(cx * 4u));
    device const float2* s_ptr = x_scales + ulong(m00);
    device const uint4* w_ptr = w_packed + ulong(n_block) * ulong(k_groups_total) * 64ul + ulong(lane);
    device const uint* m_ptr = reinterpret_cast<device const uint*>(w_meta)
        + ulong(n_block) * ulong(k_groups_total) * 32ul;

    #pragma clang loop unroll(disable)
    for (uint g = 0u; g < k_groups; ++g) {
        const uint4 w_lo = w_ptr[0];
        const uint4 w_hi = w_ptr[32];
        w_ptr += 64;

        #pragma unroll
        for (uint t = 0u; t < 4u; ++t) {
            const uint4 wv = (t < 2u) ? w_lo : w_hi;
            const uint sh = 4u * (t & 1u);
            const char4 b0 = as_type<char4>((wv.x >> sh) & 0x0f0f0f0fu);
            const char4 b1 = as_type<char4>((wv.y >> sh) & 0x0f0f0f0fu);
            const char4 b2 = as_type<char4>((wv.z >> sh) & 0x0f0f0f0fu);
            const char4 b3 = as_type<char4>((wv.w >> sh) & 0x0f0f0f0fu);
            ct_b[0]  = b0.x; ct_b[1]  = b0.y; ct_b[2]  = b0.z; ct_b[3]  = b0.w;
            ct_b[4]  = b1.x; ct_b[5]  = b1.y; ct_b[6]  = b1.z; ct_b[7]  = b1.w;
            ct_b[8]  = b2.x; ct_b[9]  = b2.y; ct_b[10] = b2.z; ct_b[11] = b2.w;
            ct_b[12] = b3.x; ct_b[13] = b3.y; ct_b[14] = b3.z; ct_b[15] = b3.w;

            const uint t_off = t * 4u;
            const char4 c00 = as_type<char4>(a_ptr[t_off]);
            const char4 c01 = as_type<char4>(a_ptr[off01 + t_off]);
            ct_a[0] = c00.x; ct_a[1] = c00.y; ct_a[2] = c00.z; ct_a[3] = c00.w;
            ct_a[4] = c01.x; ct_a[5] = c01.y; ct_a[6] = c01.z; ct_a[7] = c01.w;
            if (t == 0u) {
                op_set.run(ct_a, ct_b, acc0);
            } else {
                op.run(ct_a, ct_b, acc0);
            }

            const char4 c10 = as_type<char4>(a_ptr[off10 + t_off]);
            const char4 c11 = as_type<char4>(a_ptr[off11 + t_off]);
            ct_a[0] = c10.x; ct_a[1] = c10.y; ct_a[2] = c10.z; ct_a[3] = c10.w;
            ct_a[4] = c11.x; ct_a[5] = c11.y; ct_a[6] = c11.z; ct_a[7] = c11.w;
            if (t == 0u) {
                op_set.run(ct_a, ct_b, acc1);
            } else {
                op.run(ct_a, ct_b, acc1);
            }
        }
        a_ptr += 16;

        device const uint4* m_v4 = reinterpret_cast<device const uint4*>(m_ptr);
        const float2 sa00 = s_ptr[0u];
        const float2 sa01 = s_ptr[sd01];
        const float2 sa10 = s_ptr[sd10];
        const float2 sa11 = s_ptr[sd11];
        s_ptr += storage_rows;
        float sw[8];
        if constexpr (ZP) {
            const uint4 sc4 = m_v4[cx];
            const uint2 zp2 = reinterpret_cast<device const uint2*>(m_ptr + 24u)[cx];
            m_ptr += 32;
            const uchar4 zp_lo = as_type<uchar4>(zp2.x);
            const uchar4 zp_hi = as_type<uchar4>(zp2.y);
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                sw[c]     = as_type<float>(sc4[c] << 16u);
                sw[4 + c] = as_type<float>(sc4[c] & 0xffff0000u);
                const float bw_lo = -sw[c] * float(zp_lo[c]);
                const float bw_hi = -sw[4 + c] * float(zp_hi[c]);
                cf[c]      = fma(bw_lo, sa00.y, cf[c]);
                cf[4 + c]  = fma(bw_lo, sa01.y, cf[4 + c]);
                cf[16 + c] = fma(bw_lo, sa10.y, cf[16 + c]);
                cf[20 + c] = fma(bw_lo, sa11.y, cf[20 + c]);
                cf[8 + c]  = fma(bw_hi, sa00.y, cf[8 + c]);
                cf[12 + c] = fma(bw_hi, sa01.y, cf[12 + c]);
                cf[24 + c] = fma(bw_hi, sa10.y, cf[24 + c]);
                cf[28 + c] = fma(bw_hi, sa11.y, cf[28 + c]);
            }
        } else {
            const uint4 sb0 = m_v4[cx];
            const uint4 sb1 = m_v4[cx + 4u];
            m_ptr += 32;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                sw[c]     = as_type<float>(sb0[c] << 16u);
                sw[4 + c] = as_type<float>(sb1[c] << 16u);
                const float bw_lo = as_type<float>(sb0[c] & 0xffff0000u);
                const float bw_hi = as_type<float>(sb1[c] & 0xffff0000u);
                cf[c]      = fma(bw_lo, sa00.y, cf[c]);
                cf[4 + c]  = fma(bw_lo, sa01.y, cf[4 + c]);
                cf[16 + c] = fma(bw_lo, sa10.y, cf[16 + c]);
                cf[20 + c] = fma(bw_lo, sa11.y, cf[20 + c]);
                cf[8 + c]  = fma(bw_hi, sa00.y, cf[8 + c]);
                cf[12 + c] = fma(bw_hi, sa01.y, cf[12 + c]);
                cf[24 + c] = fma(bw_hi, sa10.y, cf[24 + c]);
                cf[28 + c] = fma(bw_hi, sa11.y, cf[28 + c]);
            }
        }
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            cf[c]      = fma(sa00.x * sw[c],     float(acc0[c]),      cf[c]);
            cf[4 + c]  = fma(sa01.x * sw[c],     float(acc0[4 + c]),  cf[4 + c]);
            cf[8 + c]  = fma(sa00.x * sw[4 + c], float(acc0[8 + c]),  cf[8 + c]);
            cf[12 + c] = fma(sa01.x * sw[4 + c], float(acc0[12 + c]), cf[12 + c]);
        }
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            cf[16 + c] = fma(sa10.x * sw[c],     float(acc1[c]),      cf[16 + c]);
            cf[20 + c] = fma(sa11.x * sw[c],     float(acc1[4 + c]),  cf[20 + c]);
            cf[24 + c] = fma(sa10.x * sw[4 + c], float(acc1[8 + c]),  cf[24 + c]);
            cf[28 + c] = fma(sa11.x * sw[4 + c], float(acc1[12 + c]), cf[28 + c]);
        }
    }

    mxu_write_frag16_smem4<EPI>(
        cf, sg_smem, row_base, col_base, rows, out_features, out_stride, flags,
        cx, cy, lane, out_signs, out_bias, out_raw);
    if (row_base + 16u < rows) {
        mxu_write_frag16_smem4<EPI>(
            cf + 16, sg_smem, row_base + 16u, col_base, rows, out_features, out_stride, flags,
            cx, cy, lane, out_signs, out_bias, out_raw);
    }
}

/// Hardware `32x32x32` two-step `left_tensor` DMA schedule (`ct_b` = 8 VGPRs, `wv` = 4 VGPRs)
/// with centered `int8_t` `ZP` (`0` `sum_x` loads, `32` FP32 FMAs/group) so `DO_FWHT` epilogues
/// stay well below Apple10's `104`-VGPR `24`-warp occupancy cliff.
template <bool ZP, uint EPI>
__attribute__((always_inline)) static inline void mxu_q4g64_sg_32x32_dma(device const char* codes,
                                          device const float2* x_scales,
                                          device const uint4* w_packed,
                                          device const uint4* w_meta,
                                          device void* out_raw,
                                          device const uint* out_signs,
                                          device const ushort* out_bias,
                                          threadgroup float* sg_smem,
                                          uint rows,
                                          uint out_features,
                                          uint in_features,
                                          uint storage_rows,
                                          uint out_stride,
                                          uint k_groups_total,
                                          uint flags,
                                          uint row_base,
                                          uint n_block,
                                          ushort lane) {
    const uint col_base = n_block * 32u;
    if (row_base >= rows || col_base >= out_features) {
        return;
    }
    const uint k_groups = in_features >> 6u;
    const short2 coord = mxu_coord(lane);
    const uint cx = uint(coord.x >> 2);
    const uint cy = uint(coord.y);

    constexpr auto desc_set = matmul2d_descriptor(
        32, 32, 32, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_acc = matmul2d_descriptor(
        32, 32, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_set, execution_simdgroup> op_set;
    matmul2d<desc_acc, execution_simdgroup> op_acc;

    device int8_t* a_ptr = reinterpret_cast<device int8_t*>(
        const_cast<device char*>(codes + ulong(row_base) * ulong(in_features)));
    auto dummy_a = tensor(
        a_ptr,
        extents<int, 32, 32>{},
        array<int, 2>{1, int(in_features)});
    using lt_t = decltype(dummy_a);
    using rb_t = decltype(op_set.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>());
    auto ct_b = op_set.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto ct_c = op_set.template get_destination_cooperative_tensor<lt_t, rb_t, int32_t>();

    float cf[32];
    #pragma unroll
    for (int e = 0; e < 32; ++e) {
        cf[e] = 0.0f;
    }

    const uint m00 = min(row_base + cy, rows - 1u);
    const ushort sd01 = ushort(min(row_base + cy + 8u, rows - 1u) - m00);
    const ushort sd10 = ushort(min(row_base + 16u + cy, rows - 1u) - m00);
    const ushort sd11 = ushort(min(row_base + 24u + cy, rows - 1u) - m00);
    device const float2* s_ptr = x_scales + ulong(m00);
    device const uint4* w_ptr = w_packed + ulong(n_block) * ulong(k_groups_total) * 64ul + ulong(lane);
    device const uint* m_ptr = reinterpret_cast<device const uint*>(w_meta)
        + ulong(n_block) * ulong(k_groups_total) * 32ul;

    #pragma clang loop unroll_count(2)
    for (uint g = 0u; g < k_groups; ++g) {
        uchar4 zb = uchar4(0u);
        if constexpr (ZP) {
            device const volatile uint* zp_v = m_ptr + 16u + cy;
            zb = as_type<uchar4>(*zp_v);
        }
        #pragma unroll
        for (uint hk = 0u; hk < 2u; ++hk) {
            const uint4 wv = w_ptr[hk * 32u];
            if constexpr (ZP) {
                #pragma unroll
                for (uint t = 0u; t < 2u; ++t) {
                    const uint sh = 4u * t;
                    const uint base = t * 16u;
                    const char4 b0 = as_type<char4>((((wv.x >> sh) & 0x0f0f0f0fu) + as_type<uint>(uchar4(zb.x))) ^ 0x80808080u);
                    const char4 b1 = as_type<char4>((((wv.y >> sh) & 0x0f0f0f0fu) + as_type<uint>(uchar4(zb.y))) ^ 0x80808080u);
                    const char4 b2 = as_type<char4>((((wv.z >> sh) & 0x0f0f0f0fu) + as_type<uint>(uchar4(zb.z))) ^ 0x80808080u);
                    const char4 b3 = as_type<char4>((((wv.w >> sh) & 0x0f0f0f0fu) + as_type<uint>(uchar4(zb.w))) ^ 0x80808080u);
                    ct_b[base + 0u]  = b0.x; ct_b[base + 1u]  = b0.y; ct_b[base + 2u]  = b0.z; ct_b[base + 3u]  = b0.w;
                    ct_b[base + 4u]  = b1.x; ct_b[base + 5u]  = b1.y; ct_b[base + 6u]  = b1.z; ct_b[base + 7u]  = b1.w;
                    ct_b[base + 8u]  = b2.x; ct_b[base + 9u]  = b2.y; ct_b[base + 10u] = b2.z; ct_b[base + 11u] = b2.w;
                    ct_b[base + 12u] = b3.x; ct_b[base + 13u] = b3.y; ct_b[base + 14u] = b3.z; ct_b[base + 15u] = b3.w;
                }
            } else {
                #pragma unroll
                for (uint t = 0u; t < 2u; ++t) {
                    const uint sh = 4u * t;
                    const uint base = t * 16u;
                    const char4 b0 = as_type<char4>((wv.x >> sh) & 0x0f0f0f0fu);
                    const char4 b1 = as_type<char4>((wv.y >> sh) & 0x0f0f0f0fu);
                    const char4 b2 = as_type<char4>((wv.z >> sh) & 0x0f0f0f0fu);
                    const char4 b3 = as_type<char4>((wv.w >> sh) & 0x0f0f0f0fu);
                    ct_b[base + 0u]  = b0.x; ct_b[base + 1u]  = b0.y; ct_b[base + 2u]  = b0.z; ct_b[base + 3u]  = b0.w;
                    ct_b[base + 4u]  = b1.x; ct_b[base + 5u]  = b1.y; ct_b[base + 6u]  = b1.z; ct_b[base + 7u]  = b1.w;
                    ct_b[base + 8u]  = b2.x; ct_b[base + 9u]  = b2.y; ct_b[base + 10u] = b2.z; ct_b[base + 11u] = b2.w;
                    ct_b[base + 12u] = b3.x; ct_b[base + 13u] = b3.y; ct_b[base + 14u] = b3.z; ct_b[base + 15u] = b3.w;
                }
            }
            auto left_t = tensor(a_ptr + hk * 32u, extents<int, 32, 32>{}, array<int, 2>{1, int(in_features)});
            if (hk == 0u) {
                op_set.run(left_t, ct_b, ct_c);
            } else {
                op_acc.run(left_t, ct_b, ct_c);
            }
        }
        w_ptr += 64;
        a_ptr += 64;

        device const uint4* m_v4 = reinterpret_cast<device const uint4*>(m_ptr);
        m_ptr += 32;
        if constexpr (ZP) {
            const uint4 sc4 = m_v4[cx];
            const float sa00 = s_ptr[0u].x;
            const float sa01 = s_ptr[sd01].x;
            const float sa10 = s_ptr[sd10].x;
            const float sa11 = s_ptr[sd11].x;
            s_ptr += storage_rows;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint sc_word = sc4[c];
                const float sw_lo = as_type<float>(sc_word << 16u);
                const float sw_hi = as_type<float>(sc_word & 0xffff0000u);
                cf[c]      = fma(sa00 * sw_lo, float(ct_c[c]),      cf[c]);
                cf[4 + c]  = fma(sa01 * sw_lo, float(ct_c[4 + c]),  cf[4 + c]);
                cf[8 + c]  = fma(sa00 * sw_hi, float(ct_c[8 + c]),  cf[8 + c]);
                cf[12 + c] = fma(sa01 * sw_hi, float(ct_c[12 + c]), cf[12 + c]);
                cf[16 + c] = fma(sa10 * sw_lo, float(ct_c[16 + c]), cf[16 + c]);
                cf[20 + c] = fma(sa11 * sw_lo, float(ct_c[20 + c]), cf[20 + c]);
                cf[24 + c] = fma(sa10 * sw_hi, float(ct_c[24 + c]), cf[24 + c]);
                cf[28 + c] = fma(sa11 * sw_hi, float(ct_c[28 + c]), cf[28 + c]);
            }
        } else {
            const uint4 sb0 = m_v4[cx];
            const uint4 sb1 = m_v4[cx + 4u];
            const float2 sa00 = s_ptr[0u];
            const float2 sa01 = s_ptr[sd01];
            const float2 sa10 = s_ptr[sd10];
            const float2 sa11 = s_ptr[sd11];
            s_ptr += storage_rows;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float sw_lo = as_type<float>(sb0[c] << 16u);
                const float sw_hi = as_type<float>(sb1[c] << 16u);
                const float bw_lo = as_type<float>(sb0[c] & 0xffff0000u);
                const float bw_hi = as_type<float>(sb1[c] & 0xffff0000u);
                cf[c]      += fma(sa00.x * sw_lo, float(ct_c[c]),      bw_lo * sa00.y);
                cf[4 + c]  += fma(sa01.x * sw_lo, float(ct_c[4 + c]),  bw_lo * sa01.y);
                cf[8 + c]  += fma(sa00.x * sw_hi, float(ct_c[8 + c]),  bw_hi * sa00.y);
                cf[12 + c] += fma(sa01.x * sw_hi, float(ct_c[12 + c]), bw_hi * sa01.y);
                cf[16 + c] += fma(sa10.x * sw_lo, float(ct_c[16 + c]), bw_lo * sa10.y);
                cf[20 + c] += fma(sa11.x * sw_lo, float(ct_c[20 + c]), bw_lo * sa11.y);
                cf[24 + c] += fma(sa10.x * sw_hi, float(ct_c[24 + c]), bw_hi * sa10.y);
                cf[28 + c] += fma(sa11.x * sw_hi, float(ct_c[28 + c]), bw_hi * sa11.y);
            }
        }
    }

    mxu_write_frag16_dma<EPI>(
        cf, sg_smem, row_base, col_base, rows, out_features, out_stride, flags,
        cx, cy, lane, out_signs, out_bias, out_raw);
    if (row_base + 16u < rows) {
        mxu_write_frag16_dma<EPI>(
            cf + 16, sg_smem, row_base + 16u, col_base, rows, out_features, out_stride, flags,
            cx, cy, lane, out_signs, out_bias, out_raw);
    }
}

/// Accumulate `1` M-fragment (`16` rows) x `1` N-block (`32` cols) with `SK`-way
/// contiguous intra-threadgroup split-K (`k_sg` in `0..SK`) over `Q4G64` MXU-tiled weights
/// using `16x32x32` hardware `left_tensor` DMA (`2` steps/group, `0` manual `ct_a` loads).
///
/// When `spread_k` is true, each `n_block` starts its split-K span at a golden-ratio-staggered
/// K-group offset and wraps cleanly via a branch-free 2-run loop so concurrent cores hit
/// different activation groups in L2/SLC instead of colliding on `g_start`.
template <uint SK, bool ZP>
static inline void mxu_q4g64_sg_16x32_splitk(device const char* codes,
                                             device const float2* x_scales,
                                             device const uint4* w_packed,
                                             device const uint4* w_meta,
                                             uint rows,
                                             uint in_features,
                                             uint storage_rows,
                                             uint k_groups_total,
                                             uint row_base,
                                             uint n_block,
                                             uint k_sg,
                                             bool spread_k,
                                             ushort lane,
                                             thread float* cf0) {
    const uint k_groups = in_features >> 6u;
    const short2 coord = mxu_coord(lane);
    const uint cx = uint(coord.x >> 2);
    const uint cy = uint(coord.y);

    constexpr auto desc_set = matmul2d_descriptor(
        16, 32, 32, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_acc = matmul2d_descriptor(
        16, 32, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_set, execution_simdgroup> op_set;
    matmul2d<desc_acc, execution_simdgroup> op_acc;

    device int8_t* a_base_ptr = reinterpret_cast<device int8_t*>(
        const_cast<device char*>(codes + ulong(row_base) * ulong(in_features)));
    auto dummy_a = tensor(a_base_ptr, extents<int, 32, 16>{}, array<int, 2>{1, int(in_features)});
    using lt_t = decltype(dummy_a);
    using rb_t = decltype(op_set.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>());
    auto ct_b = op_set.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto acc0 = op_set.template get_destination_cooperative_tensor<lt_t, rb_t, int32_t>();

    #pragma unroll
    for (int e = 0; e < MXU_ELEMS; ++e) {
        cf0[e] = 0.0f;
    }

    const uint m00 = min(row_base + cy, rows - 1u);
    const uint m01 = min(row_base + cy + 8u, rows - 1u);
    device const uint4* w_blk = w_packed + ulong(n_block) * ulong(k_groups_total) * 64ul + ulong(lane);
    device const uint4* m_blk = w_meta + ulong(n_block) * ulong(k_groups_total) * 8ul + ulong(cx);
    device const uint* m_zp = reinterpret_cast<device const uint*>(w_meta)
        + ulong(n_block) * ulong(k_groups_total) * 32ul + 16ul + ulong(cy);

    const uint g_per_sg = (k_groups + SK - 1u) / SK;
    const uint g_start = min(k_sg * g_per_sg, k_groups);
    const uint g_end = min(g_start + g_per_sg, k_groups);
    const uint span = g_end - g_start;
    const uint g_off = (spread_k && span > 1u)
        ? (((n_block * 40503u) & 0xffffu) % span)
        : 0u;
    const uint g_first = g_start + g_off;

    for (uint pass = 0u; pass < 2u; ++pass) {
        const uint p_start = (pass == 0u) ? g_first : g_start;
        const uint p_end = (pass == 0u) ? g_end : g_first;
        #pragma clang loop unroll_count(2)
        for (uint g = p_start; g < p_end; ++g) {
            device int8_t* a_g = a_base_ptr + ulong(g) * 64ul;
            device const uint4* w_g = w_blk + ulong(g) * 64ul;
            uchar4 zb = uchar4(0u);
            if constexpr (ZP) {
                device const volatile uint* zp_v = m_zp + ulong(g) * 32ul;
                zb = as_type<uchar4>(*zp_v);
            }
            #pragma unroll
            for (uint hk = 0u; hk < 2u; ++hk) {
                const uint4 wv = w_g[hk * 32u];
                if constexpr (ZP) {
                    #pragma unroll
                    for (uint t = 0u; t < 2u; ++t) {
                        const uint sh = 4u * t;
                        const uint base = t * 16u;
                        const char4 b0 = as_type<char4>((((wv.x >> sh) & 0x0f0f0f0fu) + uint(zb.x) * 0x01010101u) ^ 0x80808080u);
                        const char4 b1 = as_type<char4>((((wv.y >> sh) & 0x0f0f0f0fu) + uint(zb.y) * 0x01010101u) ^ 0x80808080u);
                        const char4 b2 = as_type<char4>((((wv.z >> sh) & 0x0f0f0f0fu) + uint(zb.z) * 0x01010101u) ^ 0x80808080u);
                        const char4 b3 = as_type<char4>((((wv.w >> sh) & 0x0f0f0f0fu) + uint(zb.w) * 0x01010101u) ^ 0x80808080u);
                        ct_b[base + 0u]  = b0.x; ct_b[base + 1u]  = b0.y; ct_b[base + 2u]  = b0.z; ct_b[base + 3u]  = b0.w;
                        ct_b[base + 4u]  = b1.x; ct_b[base + 5u]  = b1.y; ct_b[base + 6u]  = b1.z; ct_b[base + 7u]  = b1.w;
                        ct_b[base + 8u]  = b2.x; ct_b[base + 9u]  = b2.y; ct_b[base + 10u] = b2.z; ct_b[base + 11u] = b2.w;
                        ct_b[base + 12u] = b3.x; ct_b[base + 13u] = b3.y; ct_b[base + 14u] = b3.z; ct_b[base + 15u] = b3.w;
                    }
                } else {
                    #pragma unroll
                    for (uint t = 0u; t < 2u; ++t) {
                        const uint sh = 4u * t;
                        const uint base = t * 16u;
                        const char4 b0 = as_type<char4>((wv.x >> sh) & 0x0f0f0f0fu);
                        const char4 b1 = as_type<char4>((wv.y >> sh) & 0x0f0f0f0fu);
                        const char4 b2 = as_type<char4>((wv.z >> sh) & 0x0f0f0f0fu);
                        const char4 b3 = as_type<char4>((wv.w >> sh) & 0x0f0f0f0fu);
                        ct_b[base + 0u]  = b0.x; ct_b[base + 1u]  = b0.y; ct_b[base + 2u]  = b0.z; ct_b[base + 3u]  = b0.w;
                        ct_b[base + 4u]  = b1.x; ct_b[base + 5u]  = b1.y; ct_b[base + 6u]  = b1.z; ct_b[base + 7u]  = b1.w;
                        ct_b[base + 8u]  = b2.x; ct_b[base + 9u]  = b2.y; ct_b[base + 10u] = b2.z; ct_b[base + 11u] = b2.w;
                        ct_b[base + 12u] = b3.x; ct_b[base + 13u] = b3.y; ct_b[base + 14u] = b3.z; ct_b[base + 15u] = b3.w;
                    }
                }
                auto left_t = tensor(a_g + hk * 32u, extents<int, 32, 16>{}, array<int, 2>{1, int(in_features)});
                if (hk == 0u) {
                    op_set.run(left_t, ct_b, acc0);
                } else {
                    op_acc.run(left_t, ct_b, acc0);
                }
            }

            const ulong sc_base = ulong(g) * ulong(storage_rows);
            if constexpr (ZP) {
                const uint4 sc4 = m_blk[ulong(g) * 8ul];
                const float sa00 = x_scales[sc_base + ulong(m00)].x;
                const float sa01 = x_scales[sc_base + ulong(m01)].x;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const uint sc_w = sc4[c];
                    const float sw_lo = as_type<float>(sc_w << 16u);
                    const float sw_hi = as_type<float>(sc_w & 0xffff0000u);
                    cf0[c]      = fma(sa00 * sw_lo, float(acc0[c]),      cf0[c]);
                    cf0[4 + c]  = fma(sa01 * sw_lo, float(acc0[4 + c]),  cf0[4 + c]);
                    cf0[8 + c]  = fma(sa00 * sw_hi, float(acc0[8 + c]),  cf0[8 + c]);
                    cf0[12 + c] = fma(sa01 * sw_hi, float(acc0[12 + c]), cf0[12 + c]);
                }
            } else {
                const uint4 sb0 = m_blk[ulong(g) * 8ul];
                const uint4 sb1 = m_blk[ulong(g) * 8ul + 4ul];
                const float2 sa00 = x_scales[sc_base + ulong(m00)];
                const float2 sa01 = x_scales[sc_base + ulong(m01)];
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const uint w_lo_m = sb0[c];
                    const float sw_lo = as_type<float>(w_lo_m << 16u);
                    const float bw_lo = as_type<float>(w_lo_m & 0xffff0000u);
                    cf0[c]      = fma(sa00.x * sw_lo, float(acc0[c]),      fma(bw_lo, sa00.y, cf0[c]));
                    cf0[4 + c]  = fma(sa01.x * sw_lo, float(acc0[4 + c]),  fma(bw_lo, sa01.y, cf0[4 + c]));

                    const uint w_hi_m = sb1[c];
                    const float sw_hi = as_type<float>(w_hi_m << 16u);
                    const float bw_hi = as_type<float>(w_hi_m & 0xffff0000u);
                    cf0[8 + c]  = fma(sa00.x * sw_hi, float(acc0[8 + c]),  fma(bw_hi, sa00.y, cf0[8 + c]));
                    cf0[12 + c] = fma(sa01.x * sw_hi, float(acc0[12 + c]), fma(bw_hi, sa01.y, cf0[12 + c]));
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Core Q4G32 MXU Simdgroup Loops
// ---------------------------------------------------------------------------

template <uint SK, bool ZP>
static inline void mxu_q4g32_sg_16x32_splitk(device const char* codes,
                                             device const float2* x_scales,
                                             device const uint4* w_packed,
                                             device const uint4* w_meta,
                                             uint rows,
                                             uint in_features,
                                             uint storage_rows,
                                             uint k_groups_total,
                                             uint row_base,
                                             uint n_block,
                                             uint k_sg,
                                             ushort lane,
                                             thread float* cf0) {
    const uint k_groups32 = in_features >> 5u;
    const short2 coord = mxu_coord(lane);
    const uint cx = uint(coord.x >> 2);
    const uint cy = uint(coord.y);

    constexpr auto desc_acc = matmul2d_descriptor(
        MXU_FRAG_M, MXU_FRAG_N, MXU_FRAG_K, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_set = matmul2d_descriptor(
        MXU_FRAG_M, MXU_FRAG_N, MXU_FRAG_K, false, true, true,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc_acc, execution_simdgroup> op;
    matmul2d<desc_set, execution_simdgroup> op_set;

    using ct_a_t = decltype(op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>());
    using ct_b_t = decltype(op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>());
    auto ct_a = op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto ct_b = op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto acc0 = op.template get_destination_cooperative_tensor<ct_a_t, ct_b_t, int32_t>();

    #pragma unroll
    for (int e = 0; e < MXU_ELEMS; ++e) {
        cf0[e] = 0.0f;
    }

    const uint m00 = min(row_base + cy, rows - 1u);
    const uint m01 = min(row_base + cy + 8u, rows - 1u);
    device const uint* a_ptr00 = reinterpret_cast<device const uint*>(
        codes + ulong(m00) * ulong(in_features) + ulong(cx * 4u));
    device const uint* a_ptr01 = reinterpret_cast<device const uint*>(
        codes + ulong(m01) * ulong(in_features) + ulong(cx * 4u));

    device const uint4* w_blk = w_packed + ulong(n_block) * ulong(k_groups_total) * 32ul + ulong(lane);
    device const uint4* m_blk = w_meta + ulong(n_block) * ulong(k_groups_total) * 8ul + ulong(cx);
    device const uint* m_zp = reinterpret_cast<device const uint*>(w_meta)
        + ulong(n_block) * ulong(k_groups_total) * 32ul + 16ul + ulong(cy);

    const uint g_per_sg = (k_groups32 + SK - 1u) / SK;
    const uint g_start = min(k_sg * g_per_sg, k_groups32);
    const uint g_end = min(g_start + g_per_sg, k_groups32);

    #pragma clang loop unroll_count(2)
    for (uint g = g_start; g < g_end; ++g) {
        const uint4 wv = w_blk[ulong(g) * 32ul];
        const uchar4 zp4 = ZP ? as_type<uchar4>(m_zp[ulong(g) * 32ul]) : uchar4(0u);
        const ulong a_base = ulong(g) * 8ul;

        #pragma unroll
        for (uint t = 0u; t < 2u; ++t) {
            const uint sh = 4u * t;
            char4 b0;
            char4 b1;
            char4 b2;
            char4 b3;
            if constexpr (ZP) {
                b0 = as_type<char4>((((wv.x >> sh) & 0x0f0f0f0fu) + uint(zp4.x) * 0x01010101u) ^ 0x80808080u);
                b1 = as_type<char4>((((wv.y >> sh) & 0x0f0f0f0fu) + uint(zp4.y) * 0x01010101u) ^ 0x80808080u);
                b2 = as_type<char4>((((wv.z >> sh) & 0x0f0f0f0fu) + uint(zp4.z) * 0x01010101u) ^ 0x80808080u);
                b3 = as_type<char4>((((wv.w >> sh) & 0x0f0f0f0fu) + uint(zp4.w) * 0x01010101u) ^ 0x80808080u);
            } else {
                b0 = as_type<char4>((wv.x >> sh) & 0x0f0f0f0fu);
                b1 = as_type<char4>((wv.y >> sh) & 0x0f0f0f0fu);
                b2 = as_type<char4>((wv.z >> sh) & 0x0f0f0f0fu);
                b3 = as_type<char4>((wv.w >> sh) & 0x0f0f0f0fu);
            }
            ct_b[0]  = b0.x; ct_b[1]  = b0.y; ct_b[2]  = b0.z; ct_b[3]  = b0.w;
            ct_b[4]  = b1.x; ct_b[5]  = b1.y; ct_b[6]  = b1.z; ct_b[7]  = b1.w;
            ct_b[8]  = b2.x; ct_b[9]  = b2.y; ct_b[10] = b2.z; ct_b[11] = b2.w;
            ct_b[12] = b3.x; ct_b[13] = b3.y; ct_b[14] = b3.z; ct_b[15] = b3.w;

            const char4 c0 = as_type<char4>(a_ptr00[a_base + ulong(t * 4u)]);
            const char4 c1 = as_type<char4>(a_ptr01[a_base + ulong(t * 4u)]);
            ct_a[0] = c0.x; ct_a[1] = c0.y; ct_a[2] = c0.z; ct_a[3] = c0.w;
            ct_a[4] = c1.x; ct_a[5] = c1.y; ct_a[6] = c1.z; ct_a[7] = c1.w;
            if (t == 0u) {
                op_set.run(ct_a, ct_b, acc0);
            } else {
                op.run(ct_a, ct_b, acc0);
            }
        }

        const ulong sc_base = ulong(g) * ulong(storage_rows);
        if constexpr (ZP) {
            float sw[8];
            mxu_unpack_scales8_zp(m_blk[ulong(g) * 8ul], sw);
            const float sa00 = x_scales[sc_base + ulong(m00)].x;
            const float sa01 = x_scales[sc_base + ulong(m01)].x;
            #pragma unroll
            for (int e = 0; e < MXU_ELEMS; ++e) {
                const float sa = (((e & 7) >> 2) == 0) ? sa00 : sa01;
                const int c_idx = (e & 3) + ((e >> 3) << 2);
                cf0[e] = fma(sa * sw[c_idx], float(acc0[e]), cf0[e]);
            }
        } else {
            const uint4 sb0 = m_blk[ulong(g) * 8ul];
            const uint4 sb1 = m_blk[ulong(g) * 8ul + 4ul];
            const float2 sa00 = x_scales[sc_base + ulong(m00)];
            const float2 sa01 = x_scales[sc_base + ulong(m01)];
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint w_lo_m = sb0[c];
                const float sw_lo = as_type<float>(w_lo_m << 16u);
                const float bw_lo = as_type<float>(w_lo_m & 0xffff0000u);
                cf0[c]      = fma(sa00.x * sw_lo, float(acc0[c]),      fma(bw_lo, sa00.y, cf0[c]));
                cf0[4 + c]  = fma(sa01.x * sw_lo, float(acc0[4 + c]),  fma(bw_lo, sa01.y, cf0[4 + c]));

                const uint w_hi_m = sb1[c];
                const float sw_hi = as_type<float>(w_hi_m << 16u);
                const float bw_hi = as_type<float>(w_hi_m & 0xffff0000u);
                cf0[8 + c]  = fma(sa00.x * sw_hi, float(acc0[8 + c]),  fma(bw_hi, sa00.y, cf0[8 + c]));
                cf0[12 + c] = fma(sa01.x * sw_hi, float(acc0[12 + c]), fma(bw_hi, sa01.y, cf0[12 + c]));
            }
        }
    }
}

template <bool ZP, uint EPI>
static inline void mxu_q4g32_sg_32x32(device const char* codes,
                                      device const float2* x_scales,
                                      device const uint4* w_packed,
                                      device const uint4* w_meta,
                                      device void* out_raw,
                                      device const uint* out_signs,
                                      device const ushort* out_bias,
                                      threadgroup float* sg_smem,
                                      uint rows,
                                      uint out_features,
                                      uint in_features,
                                      uint storage_rows,
                                      uint out_stride,
                                      uint k_groups_total,
                                      uint flags,
                                      uint row_base,
                                      uint n_block,
                                      ushort lane) {
    const uint col_base = n_block * 32u;
    if (row_base >= rows || col_base >= out_features) {
        return;
    }
    const uint k_groups32 = in_features >> 5u;
    const short2 coord = mxu_coord(lane);
    const uint cx = uint(coord.x >> 2);
    const uint cy = uint(coord.y);

    constexpr auto desc_set = matmul2d_descriptor(
        32, 32, 32, false, true, true, matmul2d_descriptor::mode::multiply);
    matmul2d<desc_set, execution_simdgroup> op_set;

    device int8_t* a_ptr = reinterpret_cast<device int8_t*>(
        const_cast<device char*>(codes + ulong(row_base) * ulong(in_features)));
    auto dummy_a = tensor(
        a_ptr,
        extents<int, 32, 32>{},
        array<int, 2>{1, int(in_features)});
    using lt_t = decltype(dummy_a);
    using rb_t = decltype(op_set.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>());
    auto ct_b = op_set.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto ct_c = op_set.template get_destination_cooperative_tensor<lt_t, rb_t, int32_t>();

    float cf[32];
    #pragma unroll
    for (int e = 0; e < 32; ++e) {
        cf[e] = 0.0f;
    }

    const uint m00 = min(row_base + cy, rows - 1u);
    const ushort d01 = ushort(min(row_base + cy + 8u, rows - 1u) - m00);
    const ushort d10 = ushort(min(row_base + 16u + cy, rows - 1u) - m00);
    const ushort d11 = ushort(min(row_base + 24u + cy, rows - 1u) - m00);
    device const float2* s_ptr = x_scales + ulong(m00);

    device const uint4* w_ptr = w_packed + ulong(n_block) * ulong(k_groups_total) * 32ul + ulong(lane);
    device const uint* m_ptr = reinterpret_cast<device const uint*>(w_meta)
        + ulong(n_block) * ulong(k_groups_total) * 32ul;

    #pragma clang loop unroll(disable)
    for (uint g = 0u; g < k_groups32; ++g) {
        const uint4 wv = w_ptr[0];
        w_ptr += 32;
        if constexpr (ZP) {
            device const volatile uint* zp_v = m_ptr + 16u + cy;
            const uchar4 zb = as_type<uchar4>(*zp_v);
            #pragma unroll
            for (uint t = 0u; t < 2u; ++t) {
                const uint sh = 4u * t;
                const uint base = t * 16u;
                const char4 b0 = as_type<char4>((((wv.x >> sh) & 0x0f0f0f0fu) + uint(zb.x) * 0x01010101u) ^ 0x80808080u);
                const char4 b1 = as_type<char4>((((wv.y >> sh) & 0x0f0f0f0fu) + uint(zb.y) * 0x01010101u) ^ 0x80808080u);
                const char4 b2 = as_type<char4>((((wv.z >> sh) & 0x0f0f0f0fu) + uint(zb.z) * 0x01010101u) ^ 0x80808080u);
                const char4 b3 = as_type<char4>((((wv.w >> sh) & 0x0f0f0f0fu) + uint(zb.w) * 0x01010101u) ^ 0x80808080u);
                ct_b[base + 0u]  = b0.x; ct_b[base + 1u]  = b0.y; ct_b[base + 2u]  = b0.z; ct_b[base + 3u]  = b0.w;
                ct_b[base + 4u]  = b1.x; ct_b[base + 5u]  = b1.y; ct_b[base + 6u]  = b1.z; ct_b[base + 7u]  = b1.w;
                ct_b[base + 8u]  = b2.x; ct_b[base + 9u]  = b2.y; ct_b[base + 10u] = b2.z; ct_b[base + 11u] = b2.w;
                ct_b[base + 12u] = b3.x; ct_b[base + 13u] = b3.y; ct_b[base + 14u] = b3.z; ct_b[base + 15u] = b3.w;
            }
        } else {
            #pragma unroll
            for (uint t = 0u; t < 2u; ++t) {
                const uint sh = 4u * t;
                const uint base = t * 16u;
                const char4 b0 = as_type<char4>((wv.x >> sh) & 0x0f0f0f0fu);
                const char4 b1 = as_type<char4>((wv.y >> sh) & 0x0f0f0f0fu);
                const char4 b2 = as_type<char4>((wv.z >> sh) & 0x0f0f0f0fu);
                const char4 b3 = as_type<char4>((wv.w >> sh) & 0x0f0f0f0fu);
                ct_b[base + 0u]  = b0.x; ct_b[base + 1u]  = b0.y; ct_b[base + 2u]  = b0.z; ct_b[base + 3u]  = b0.w;
                ct_b[base + 4u]  = b1.x; ct_b[base + 5u]  = b1.y; ct_b[base + 6u]  = b1.z; ct_b[base + 7u]  = b1.w;
                ct_b[base + 8u]  = b2.x; ct_b[base + 9u]  = b2.y; ct_b[base + 10u] = b2.z; ct_b[base + 11u] = b2.w;
                ct_b[base + 12u] = b3.x; ct_b[base + 13u] = b3.y; ct_b[base + 14u] = b3.z; ct_b[base + 15u] = b3.w;
            }
        }

        auto left_t = tensor(a_ptr, extents<int, 32, 32>{}, array<int, 2>{1, int(in_features)});
        a_ptr += 32;
        op_set.run(left_t, ct_b, ct_c);

        device const uint4* m_v4 = reinterpret_cast<device const uint4*>(m_ptr);
        m_ptr += 32;
        if constexpr (ZP) {
            const uint4 sc4 = m_v4[cx];
            const float sa00 = s_ptr[0u].x;
            const float sa01 = s_ptr[d01].x;
            const float sa10 = s_ptr[d10].x;
            const float sa11 = s_ptr[d11].x;
            s_ptr += storage_rows;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint sc_word = sc4[c];
                const float sw_lo = as_type<float>(sc_word << 16u);
                const float sw_hi = as_type<float>(sc_word & 0xffff0000u);
                cf[c]       = fma(sa00 * sw_lo, float(ct_c[c]),       cf[c]);
                cf[4 + c]   = fma(sa01 * sw_lo, float(ct_c[4 + c]),   cf[4 + c]);
                cf[8 + c]   = fma(sa00 * sw_hi, float(ct_c[8 + c]),   cf[8 + c]);
                cf[12 + c]  = fma(sa01 * sw_hi, float(ct_c[12 + c]),  cf[12 + c]);
                cf[16 + c]  = fma(sa10 * sw_lo, float(ct_c[16 + c]),  cf[16 + c]);
                cf[20 + c]  = fma(sa11 * sw_lo, float(ct_c[20 + c]),  cf[20 + c]);
                cf[24 + c]  = fma(sa10 * sw_hi, float(ct_c[24 + c]),  cf[24 + c]);
                cf[28 + c]  = fma(sa11 * sw_hi, float(ct_c[28 + c]),  cf[28 + c]);
            }
        } else {
            const uint4 sb0 = m_v4[cx];
            const uint4 sb1 = m_v4[cx + 4u];
            const float2 sa00 = s_ptr[0u];
            const float2 sa01 = s_ptr[d01];
            const float2 sa10 = s_ptr[d10];
            const float2 sa11 = s_ptr[d11];
            s_ptr += storage_rows;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint w_lo = sb0[c];
                const float sw_lo = as_type<float>(w_lo << 16u);
                const float bw_lo = as_type<float>(w_lo & 0xffff0000u);
                cf[c]      = fma(sa00.x * sw_lo, float(ct_c[c]),      fma(bw_lo, sa00.y, cf[c]));
                cf[4 + c]  = fma(sa01.x * sw_lo, float(ct_c[4 + c]),  fma(bw_lo, sa01.y, cf[4 + c]));
                cf[16 + c] = fma(sa10.x * sw_lo, float(ct_c[16 + c]), fma(bw_lo, sa10.y, cf[16 + c]));
                cf[20 + c] = fma(sa11.x * sw_lo, float(ct_c[20 + c]), fma(bw_lo, sa11.y, cf[20 + c]));

                const uint w_hi = sb1[c];
                const float sw_hi = as_type<float>(w_hi << 16u);
                const float bw_hi = as_type<float>(w_hi & 0xffff0000u);
                cf[8 + c]  = fma(sa00.x * sw_hi, float(ct_c[8 + c]),  fma(bw_hi, sa00.y, cf[8 + c]));
                cf[12 + c] = fma(sa01.x * sw_hi, float(ct_c[12 + c]), fma(bw_hi, sa01.y, cf[12 + c]));
                cf[24 + c] = fma(sa10.x * sw_hi, float(ct_c[24 + c]), fma(bw_hi, sa10.y, cf[24 + c]));
                cf[28 + c] = fma(sa11.x * sw_hi, float(ct_c[28 + c]), fma(bw_hi, sa11.y, cf[28 + c]));
            }
        }
    }

    mxu_write_frag16_smem4<EPI>(
        cf, sg_smem, row_base, col_base, rows, out_features, out_stride, flags,
        cx, cy, lane, out_signs, out_bias, out_raw);
    if (row_base + 16u < rows) {
        mxu_write_frag16_smem4<EPI>(
            cf + 16, sg_smem, row_base + 16u, col_base, rows, out_features, out_stride, flags,
            cx, cy, lane, out_signs, out_bias, out_raw);
    }
}

} // namespace

// ---------------------------------------------------------------------------
// 1. Load-Time Weight & Metadata Repacking Kernels
// ---------------------------------------------------------------------------

/// Repack affine `Q4G64` `[out_features, in_features / 8]` + BF16 `(scales, biases)`
/// `[out_features, in_features / 64]` into MXU-tiled `(dst_packed, dst_meta)` at
/// `dst_n_block_offset` (`dims = (out_features, in_features, dst_n_block_offset)`).
///
/// Dispatched as `(k_groups, ceil_div(out_features, 32), 64)` (`2` simdgroups/TG).
kernel void q4_repack_w4a8_mxu_g64(device const uint* src_packed [[buffer(0)]],
                                   device const ushort* src_scales [[buffer(1)]],
                                   device const ushort* src_biases [[buffer(2)]],
                                   device uint4* dst_packed [[buffer(3)]],
                                   device uint* dst_meta [[buffer(4)]],
                                   constant uint4& dims [[buffer(5)]], // (out_f, in_f, dst_blk_off, k_groups_dst)
                                   uint2 tgpig [[threadgroup_position_in_grid]],
                                   ushort sg [[simdgroup_index_in_threadgroup]],
                                   ushort lane [[thread_index_in_simdgroup]]) {
    const uint out_features = dims.x;
    const uint in_features = dims.y;
    const uint dst_blk_off = dims.z;
    const uint k_groups = in_features >> 6u;
    const uint k_groups_dst = (dims.w != 0u) ? dims.w : k_groups;
    const uint g = tgpig.x;
    const uint src_blk = tgpig.y;
    if (g >= k_groups || src_blk * 32u >= out_features) {
        return;
    }

    const uint dst_blk = dst_blk_off + src_blk;
    const uint words_per_row = in_features >> 3u;
    const short2 coord = mxu_coord(lane);
    const uint cx = uint(coord.x >> 2);
    const uint cy = uint(coord.y);
    const uint half_k = uint(sg); // 0 or 1

    const uint odd_shift = (cx & 1u) * 4u;
    const uint pair_off = cx >> 1u;
    uint4 packed_out = uint4(0u);
    #pragma unroll
    for (uint q = 0u; q < 4u; ++q) {
        const uint row = src_blk * 32u + cy + 8u * q;
        if (row < out_features) {
            device const uint* rp = src_packed + ulong(row) * ulong(words_per_row) + ulong(g * 8u);
            const uint s0 = (rp[(half_k * 2u + 0u) * 2u + pair_off] >> odd_shift) & 0x0f0f0f0fu;
            const uint s1 = (rp[(half_k * 2u + 1u) * 2u + pair_off] >> odd_shift) & 0x0f0f0f0fu;
            packed_out[q] = s0 | (s1 << 4u);
        }
    }
    const ulong dst_w_idx = ((ulong(dst_blk) * ulong(k_groups_dst) + ulong(g)) * 2ul + ulong(half_k)) * 32ul + ulong(lane);
    dst_packed[dst_w_idx] = packed_out;

    if (sg == 0u) {
        const uint row = src_blk * 32u + uint(lane);
        uint sb = 0u;
        if (row < out_features) {
            const ulong off = ulong(row) * ulong(k_groups) + ulong(g);
            sb = uint(src_scales[off]) | (uint(src_biases[off]) << 16u);
        }
        dst_meta[(ulong(dst_blk) * ulong(k_groups_dst) + ulong(g)) * 32ul + ulong(lane)] = sb;
    }
}

/// Repack affine `Q4G32` `[out_features, in_features / 8]` + BF16 `(scales, biases)`
/// `[out_features, in_features / 32]` into MXU-tiled `(dst_packed, dst_meta)` at
/// `dst_n_block_offset` (`dims = (out_features, in_features, dst_blk_off, k_groups32_dst)`).
///
/// Dispatched as `(k_groups32, ceil_div(out_features, 32), 32)` (`1` simdgroup/TG).
kernel void q4_repack_w4a8_mxu_g32(device const uint* src_packed [[buffer(0)]],
                                   device const ushort* src_scales [[buffer(1)]],
                                   device const ushort* src_biases [[buffer(2)]],
                                   device uint4* dst_packed [[buffer(3)]],
                                   device uint* dst_meta [[buffer(4)]],
                                   constant uint4& dims [[buffer(5)]],
                                   uint2 tgpig [[threadgroup_position_in_grid]],
                                   ushort lane [[thread_index_in_simdgroup]]) {
    const uint out_features = dims.x;
    const uint in_features = dims.y;
    const uint dst_blk_off = dims.z;
    const uint k_groups32 = in_features >> 5u;
    const uint k_groups_dst = (dims.w != 0u) ? dims.w : k_groups32;
    const uint g = tgpig.x;
    const uint src_blk = tgpig.y;
    if (g >= k_groups32 || src_blk * 32u >= out_features) {
        return;
    }

    const uint dst_blk = dst_blk_off + src_blk;
    const uint words_per_row = in_features >> 3u;
    const short2 coord = mxu_coord(lane);
    const uint cx = uint(coord.x >> 2);
    const uint cy = uint(coord.y);
    const uint w_sub0 = cx >> 1u;
    const uint w_sub1 = 2u + (cx >> 1u);
    const uint half_shift = (cx & 1u) * 16u;

    uint4 packed_out = uint4(0u);
    #pragma unroll
    for (uint q = 0u; q < 4u; ++q) {
        const uint row = src_blk * 32u + cy + 8u * q;
        if (row < out_features) {
            device const uint* r_ptr = src_packed + ulong(row) * ulong(words_per_row) + ulong(g * 4u);
            const uint nib_t0 = (r_ptr[w_sub0] >> half_shift) & 0xffffu;
            const uint nib_t1 = (r_ptr[w_sub1] >> half_shift) & 0xffffu;
            const uint b0 = ((nib_t0 >>  0u) & 0xfu) | (((nib_t1 >>  0u) & 0xfu) << 4u);
            const uint b1 = ((nib_t0 >>  4u) & 0xfu) | (((nib_t1 >>  4u) & 0xfu) << 4u);
            const uint b2 = ((nib_t0 >>  8u) & 0xfu) | (((nib_t1 >>  8u) & 0xfu) << 4u);
            const uint b3 = ((nib_t0 >> 12u) & 0xfu) | (((nib_t1 >> 12u) & 0xfu) << 4u);
            packed_out[q] = b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
        }
    }
    dst_packed[(ulong(dst_blk) * ulong(k_groups_dst) + ulong(g)) * 32ul + ulong(lane)] = packed_out;

    const uint row = src_blk * 32u + uint(lane);
    uint sb = 0u;
    if (row < out_features) {
        const ulong off = ulong(row) * ulong(k_groups32) + ulong(g);
        sb = uint(src_scales[off]) | (uint(src_biases[off]) << 16u);
    }
    dst_meta[(ulong(dst_blk) * ulong(k_groups_dst) + ulong(g)) * 32ul + ulong(lane)] = sb;
}

/// Repack zero-point `Q4G64` `[out_features, in_features / 8]` + BF16 `scales`
/// `[out_features, in_features / 64]` + U8 `zero_points` (`0..=15`) into MXU-tiled
/// `(dst_packed, dst_meta)` for `ZP = true` centered `int8_t` MXU execution.
///
/// Metadata layout per `(dst_blk, g)` (`32` `uint32` words = `128` bytes):
/// - Words `0..15`: `(scale_bf16[col], scale_bf16[col + 16])` for `col = 0..15`.
/// - Words `16..23`: packed `uchar4` of `(128 - zp[cy + 8*q])` (`q = 0..3`, `cy = 0..7`).
/// - Words `24..31`: `0`.
kernel void q4_repack_w4a8_mxu_zp_g64(device const uint* src_packed [[buffer(0)]],
                                      device const ushort* src_scales [[buffer(1)]],
                                      device const uchar* src_zp [[buffer(2)]],
                                      device uint4* dst_packed [[buffer(3)]],
                                      device uint* dst_meta [[buffer(4)]],
                                      constant uint4& dims [[buffer(5)]],
                                      uint2 tgpig [[threadgroup_position_in_grid]],
                                      ushort sg [[simdgroup_index_in_threadgroup]],
                                      ushort lane [[thread_index_in_simdgroup]]) {
    const uint out_features = dims.x;
    const uint in_features = dims.y;
    const uint dst_blk_off = dims.z;
    const uint k_groups = in_features >> 6u;
    const uint k_groups_dst = (dims.w != 0u) ? dims.w : k_groups;
    const uint g = tgpig.x;
    const uint src_blk = tgpig.y;
    if (g >= k_groups || src_blk * 32u >= out_features) {
        return;
    }

    const uint dst_blk = dst_blk_off + src_blk;
    const uint words_per_row = in_features >> 3u;
    const short2 coord = mxu_coord(lane);
    const uint cx = uint(coord.x >> 2);
    const uint cy = uint(coord.y);
    const uint half_k = uint(sg);

    const uint odd_shift = (cx & 1u) * 4u;
    const uint pair_off = cx >> 1u;
    uint4 packed_out = uint4(0u);
    #pragma unroll
    for (uint q = 0u; q < 4u; ++q) {
        const uint row = src_blk * 32u + cy + 8u * q;
        if (row < out_features) {
            device const uint* rp = src_packed + ulong(row) * ulong(words_per_row) + ulong(g * 8u);
            const uint s0 = (rp[(half_k * 2u + 0u) * 2u + pair_off] >> odd_shift) & 0x0f0f0f0fu;
            const uint s1 = (rp[(half_k * 2u + 1u) * 2u + pair_off] >> odd_shift) & 0x0f0f0f0fu;
            packed_out[q] = s0 | (s1 << 4u);
        }
    }
    const ulong dst_w_idx = ((ulong(dst_blk) * ulong(k_groups_dst) + ulong(g)) * 2ul + ulong(half_k)) * 32ul + ulong(lane);
    dst_packed[dst_w_idx] = packed_out;

    if (sg == 0u) {
        const ulong meta_base = (ulong(dst_blk) * ulong(k_groups_dst) + ulong(g)) * 32ul;
        uint word = 0u;
        if (lane < 16u) {
            const uint r_lo = src_blk * 32u + uint(lane);
            const uint r_hi = r_lo + 16u;
            const ushort s_lo = (r_lo < out_features)
                ? src_scales[ulong(r_lo) * ulong(k_groups) + ulong(g)]
                : ushort(0);
            const ushort s_hi = (r_hi < out_features)
                ? src_scales[ulong(r_hi) * ulong(k_groups) + ulong(g)]
                : ushort(0);
            word = uint(s_lo) | (uint(s_hi) << 16u);
        } else if (lane < 24u) {
            const uint cy_w = uint(lane) - 16u;
            #pragma unroll
            for (uint q = 0u; q < 4u; ++q) {
                const uint r_q = src_blk * 32u + cy_w + 8u * q;
                const uint zp_q = (r_q < out_features)
                    ? uint(src_zp[ulong(r_q) * ulong(k_groups) + ulong(g)] & 0x0fu)
                    : 0u;
                word |= ((128u - zp_q) & 0xffu) << (8u * q);
            }
        } else {
            const uint u = uint(lane) - 24u;
            const uint cx_w = u >> 1u;
            const uint half_col = u & 1u;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const uint r_j = src_blk * 32u + half_col * 16u + cx_w * 4u + j;
                const uint zp_j = (r_j < out_features)
                    ? uint(src_zp[ulong(r_j) * ulong(k_groups) + ulong(g)] & 0x0fu)
                    : 0u;
                word |= zp_j << (8u * j);
            }
        }
        dst_meta[meta_base + ulong(lane)] = word;
    }
}

/// Repack zero-point `Q4G32` `[out_features, in_features / 8]` + BF16 `scales`
/// `[out_features, in_features / 32]` + U8 `zero_points` (`0..=15`) into MXU-tiled
/// `(dst_packed, dst_meta)` for `ZP = true` centered `int8_t` MXU execution.
kernel void q4_repack_w4a8_mxu_zp_g32(device const uint* src_packed [[buffer(0)]],
                                      device const ushort* src_scales [[buffer(1)]],
                                      device const uchar* src_zp [[buffer(2)]],
                                      device uint4* dst_packed [[buffer(3)]],
                                      device uint* dst_meta [[buffer(4)]],
                                      constant uint4& dims [[buffer(5)]],
                                      uint2 tgpig [[threadgroup_position_in_grid]],
                                      ushort lane [[thread_index_in_simdgroup]]) {
    const uint out_features = dims.x;
    const uint in_features = dims.y;
    const uint dst_blk_off = dims.z;
    const uint k_groups32 = in_features >> 5u;
    const uint k_groups_dst = (dims.w != 0u) ? dims.w : k_groups32;
    const uint g = tgpig.x;
    const uint src_blk = tgpig.y;
    if (g >= k_groups32 || src_blk * 32u >= out_features) {
        return;
    }

    const uint dst_blk = dst_blk_off + src_blk;
    const uint words_per_row = in_features >> 3u;
    const short2 coord = mxu_coord(lane);
    const uint cx = uint(coord.x >> 2);
    const uint cy = uint(coord.y);
    const uint w_sub0 = cx >> 1u;
    const uint w_sub1 = 2u + (cx >> 1u);
    const uint half_shift = (cx & 1u) * 16u;

    uint4 packed_out = uint4(0u);
    #pragma unroll
    for (uint q = 0u; q < 4u; ++q) {
        const uint row = src_blk * 32u + cy + 8u * q;
        if (row < out_features) {
            device const uint* r_ptr = src_packed + ulong(row) * ulong(words_per_row) + ulong(g * 4u);
            const uint nib_t0 = (r_ptr[w_sub0] >> half_shift) & 0xffffu;
            const uint nib_t1 = (r_ptr[w_sub1] >> half_shift) & 0xffffu;
            const uint b0 = ((nib_t0 >>  0u) & 0xfu) | (((nib_t1 >>  0u) & 0xfu) << 4u);
            const uint b1 = ((nib_t0 >>  4u) & 0xfu) | (((nib_t1 >>  4u) & 0xfu) << 4u);
            const uint b2 = ((nib_t0 >>  8u) & 0xfu) | (((nib_t1 >>  8u) & 0xfu) << 4u);
            const uint b3 = ((nib_t0 >> 12u) & 0xfu) | (((nib_t1 >> 12u) & 0xfu) << 4u);
            packed_out[q] = b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
        }
    }
    dst_packed[(ulong(dst_blk) * ulong(k_groups_dst) + ulong(g)) * 32ul + ulong(lane)] = packed_out;

    const ulong meta_base = (ulong(dst_blk) * ulong(k_groups_dst) + ulong(g)) * 32ul;
    uint word = 0u;
    if (lane < 16u) {
        const uint r_lo = src_blk * 32u + uint(lane);
        const uint r_hi = r_lo + 16u;
        const ushort s_lo = (r_lo < out_features)
            ? src_scales[ulong(r_lo) * ulong(k_groups32) + ulong(g)]
            : ushort(0);
        const ushort s_hi = (r_hi < out_features)
            ? src_scales[ulong(r_hi) * ulong(k_groups32) + ulong(g)]
            : ushort(0);
        word = uint(s_lo) | (uint(s_hi) << 16u);
    } else if (lane < 24u) {
        const uint cy_w = uint(lane) - 16u;
        #pragma unroll
        for (uint q = 0u; q < 4u; ++q) {
            const uint r_q = src_blk * 32u + cy_w + 8u * q;
            const uint zp_q = (r_q < out_features)
                ? uint(src_zp[ulong(r_q) * ulong(k_groups32) + ulong(g)] & 0x0fu)
                : 0u;
            word |= ((128u - zp_q) & 0xffu) << (8u * q);
        }
    }
    dst_meta[meta_base + ulong(lane)] = word;
}

// ---------------------------------------------------------------------------
// 2. Fused Activation Quantizers (`Q4G64` & `Q4G32`)
// ---------------------------------------------------------------------------

/// Fused RMSNorm (`x * rsqrt(mean(x^2) + eps) * weight`) -> per-64-group INT8 (`codes` + `scales`).
/// Caches `x` in registers (`cols <= 6144`, `<= 24` VGPRs) to avoid re-reading `x` from DRAM after `inv_rms`.
/// Optionally also writes FP32 `normed_out` when `flags & 1u != 0` (e.g. when shared with narrow FP16 gates).
/// Dispatched as `(1, rows, 256)` (`8` simdgroups per row).
kernel void rmsnorm_to_i8_g64(device const float* x [[buffer(0)]],
                              device const float* weight [[buffer(1)]],
                              device char* codes [[buffer(2)]],
                              device float2* scales [[buffer(3)]],
                              device float* normed_out [[buffer(4)]],
                              constant uint4& dims [[buffer(5)]], // (rows, cols, storage_rows, flags)
                              constant float& eps [[buffer(6)]],
                              uint2 tgpig [[threadgroup_position_in_grid]],
                              ushort sg [[simdgroup_index_in_threadgroup]],
                              ushort lane [[thread_index_in_simdgroup]],
                              uint tid [[thread_index_in_threadgroup]]) {
    const uint rows = dims.x;
    const uint cols = dims.y;
    const uint storage_rows = dims.z;
    const bool write_normed = (dims.w & 1u) != 0u;
    const uint row = tgpig.y;
    if (row >= rows) {
        return;
    }

    threadgroup float sq_part[8];
    device const float* x_row = x + ulong(row) * ulong(cols);
    const uint sub_group = tid >> 4u; // 0..15
    const ushort sub = ushort(tid & 15u);
    const uint k_groups = cols >> 6u;

    if (cols <= 6144u) {
        float4 reg_x[6];
        float sq = 0.0f;
        #pragma unroll
        for (uint p = 0u; p < 6u; ++p) {
            const uint g = sub_group + p * 16u;
            if (g < k_groups) {
                const uint col = g * 64u + uint(sub) * 4u;
                const float4 v = *reinterpret_cast<device const float4*>(x_row + col);
                reg_x[p] = v;
                sq = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, sq))));
            }
        }
        sq = simd_sum(sq);
        if (lane == 0u) {
            sq_part[sg] = sq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const float v = (lane < 8u) ? sq_part[lane] : 0.0f;
            const float total = simd_sum(v);
            if (lane == 0u) {
                sq_part[0] = rsqrt(total / float(cols) + eps);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_rms = sq_part[0];

        #pragma unroll
        for (uint p = 0u; p < 6u; ++p) {
            const uint g = sub_group + p * 16u;
            if (g < k_groups) {
                const uint col = g * 64u + uint(sub) * 4u;
                const float4 wv = *reinterpret_cast<device const float4*>(weight + col);
                const float4 nv = (reg_x[p] * inv_rms) * wv;
                if (write_normed) {
                    *reinterpret_cast<device float4*>(normed_out + ulong(row) * ulong(cols) + col) = nv;
                }
                mxu_quantize_g64_sub16(nv, row, cols, storage_rows, g, sub, codes, scales);
            }
        }
        return;
    }

    float sq = 0.0f;
    for (uint c = tid * 4u; c < cols; c += 1024u) {
        const float4 v = *reinterpret_cast<device const float4*>(x_row + c);
        sq = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, sq))));
    }
    sq = simd_sum(sq);
    if (lane == 0u) {
        sq_part[sg] = sq;
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float v = (lane < 8u) ? sq_part[lane] : 0.0f;
        const float total = simd_sum(v);
        if (lane == 0u) {
            sq_part[0] = rsqrt(total / float(cols) + eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = sq_part[0];

    for (uint g = sub_group; g < k_groups; g += 16u) {
        const uint col = g * 64u + uint(sub) * 4u;
        const float4 xv = *reinterpret_cast<device const float4*>(x_row + col);
        const float4 wv = *reinterpret_cast<device const float4*>(weight + col);
        const float4 nv = (xv * inv_rms) * wv;
        if (write_normed) {
            *reinterpret_cast<device float4*>(normed_out + ulong(row) * ulong(cols) + col) = nv;
        }
        mxu_quantize_g64_sub16(nv, row, cols, storage_rows, g, sub, codes, scales);
    }
}

/// Fused Residual Add (`x += projected`) + RMSNorm -> per-64-group INT8 (`codes` + `scales`),
/// with optional FP32 `normed_out` write (`flags & 1u != 0`).
kernel void add_rmsnorm_to_i8_g64(device float* x [[buffer(0)]],
                                  device const float* projected [[buffer(1)]],
                                  device const float* weight [[buffer(2)]],
                                  device char* codes [[buffer(3)]],
                                  device float2* scales [[buffer(4)]],
                                  device float* normed_out [[buffer(5)]],
                                  constant uint4& dims [[buffer(6)]], // (rows, cols, storage_rows, flags)
                                  constant float& eps [[buffer(7)]],
                                  uint2 tgpig [[threadgroup_position_in_grid]],
                                  ushort sg [[simdgroup_index_in_threadgroup]],
                                  ushort lane [[thread_index_in_simdgroup]],
                                  uint tid [[thread_index_in_threadgroup]]) {
    const uint rows = dims.x;
    const uint cols = dims.y;
    const uint storage_rows = dims.z;
    const bool write_normed = (dims.w & 1u) != 0u;
    const uint row = tgpig.y;
    if (row >= rows) {
        return;
    }

    threadgroup float sq_part[8];
    device float* x_row = x + ulong(row) * ulong(cols);
    device const float* p_row = projected + ulong(row) * ulong(cols);
    const uint sub_group = tid >> 4u;
    const ushort sub = ushort(tid & 15u);
    const uint k_groups = cols >> 6u;

    if (cols <= 6144u) {
        float4 reg_s[6];
        float sq = 0.0f;
        #pragma unroll
        for (uint p = 0u; p < 6u; ++p) {
            const uint g = sub_group + p * 16u;
            if (g < k_groups) {
                const uint col = g * 64u + uint(sub) * 4u;
                const float4 s = *reinterpret_cast<device const float4*>(x_row + col)
                               + *reinterpret_cast<device const float4*>(p_row + col);
                *reinterpret_cast<device float4*>(x_row + col) = s;
                reg_s[p] = s;
                sq = fma(s.x, s.x, fma(s.y, s.y, fma(s.z, s.z, fma(s.w, s.w, sq))));
            }
        }
        sq = simd_sum(sq);
        if (lane == 0u) {
            sq_part[sg] = sq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const float v = (lane < 8u) ? sq_part[lane] : 0.0f;
            const float total = simd_sum(v);
            if (lane == 0u) {
                sq_part[0] = rsqrt(total / float(cols) + eps);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_rms = sq_part[0];

        #pragma unroll
        for (uint p = 0u; p < 6u; ++p) {
            const uint g = sub_group + p * 16u;
            if (g < k_groups) {
                const uint col = g * 64u + uint(sub) * 4u;
                const float4 wv = *reinterpret_cast<device const float4*>(weight + col);
                const float4 nv = (reg_s[p] * inv_rms) * wv;
                if (write_normed) {
                    *reinterpret_cast<device float4*>(normed_out + ulong(row) * ulong(cols) + col) = nv;
                }
                mxu_quantize_g64_sub16(nv, row, cols, storage_rows, g, sub, codes, scales);
            }
        }
        return;
    }

    float sq = 0.0f;
    for (uint c = tid * 4u; c < cols; c += 1024u) {
        const float4 s = *reinterpret_cast<device const float4*>(x_row + c)
                       + *reinterpret_cast<device const float4*>(p_row + c);
        *reinterpret_cast<device float4*>(x_row + c) = s;
        sq = fma(s.x, s.x, fma(s.y, s.y, fma(s.z, s.z, fma(s.w, s.w, sq))));
    }
    sq = simd_sum(sq);
    if (lane == 0u) {
        sq_part[sg] = sq;
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float v = (lane < 8u) ? sq_part[lane] : 0.0f;
        const float total = simd_sum(v);
        if (lane == 0u) {
            sq_part[0] = rsqrt(total / float(cols) + eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = sq_part[0];

    for (uint g = sub_group; g < k_groups; g += 16u) {
        const uint col = g * 64u + uint(sub) * 4u;
        const float4 xv = *reinterpret_cast<device const float4*>(x_row + col);
        const float4 wv = *reinterpret_cast<device const float4*>(weight + col);
        const float4 nv = (xv * inv_rms) * wv;
        if (write_normed) {
            *reinterpret_cast<device float4*>(normed_out + ulong(row) * ulong(cols) + col) = nv;
        }
        mxu_quantize_g64_sub16(nv, row, cols, storage_rows, g, sub, codes, scales);
    }
}

/// Fused BF16 Residual Add (`x += float(proj_bf16)`) + RMSNorm -> per-64-group INT8 (`codes` + `scales`).
/// Halves projection write traffic (`BF16` instead of `FP32` RMW) and caches `x` in registers (`0` re-read).
/// Dispatched as `(1, rows, 256)`.
kernel void bf16_add_rmsnorm_to_i8_g64(device float* x [[buffer(0)]],
                                       device const ushort* projected_bf16 [[buffer(1)]],
                                       device const float* weight [[buffer(2)]],
                                       device char* codes [[buffer(3)]],
                                       device float2* scales [[buffer(4)]],
                                       constant uint3& dims [[buffer(5)]], // (rows, cols, storage_rows)
                                       constant float& eps [[buffer(6)]],
                                       uint2 tgpig [[threadgroup_position_in_grid]],
                                       ushort sg [[simdgroup_index_in_threadgroup]],
                                       ushort lane [[thread_index_in_simdgroup]],
                                       uint tid [[thread_index_in_threadgroup]]) {
    const uint rows = dims.x;
    const uint cols = dims.y;
    const uint storage_rows = dims.z;
    const uint row = tgpig.y;
    if (row >= rows) {
        return;
    }

    threadgroup float sq_part[8];
    device float* x_row = x + ulong(row) * ulong(cols);
    device const ushort* p_row = projected_bf16 + ulong(row) * ulong(cols);
    const uint sub_group = tid >> 4u;
    const ushort sub = ushort(tid & 15u);
    const uint k_groups = cols >> 6u;

    if (cols <= 6144u) {
        float4 reg_s[6];
        float sq = 0.0f;
        #pragma unroll
        for (uint p = 0u; p < 6u; ++p) {
            const uint g = sub_group + p * 16u;
            if (g < k_groups) {
                const uint col = g * 64u + uint(sub) * 4u;
                const ushort4 pb = *reinterpret_cast<device const ushort4*>(p_row + col);
                const float4 s = *reinterpret_cast<device const float4*>(x_row + col)
                               + as_type<float4>(uint4(pb) << 16u);
                *reinterpret_cast<device float4*>(x_row + col) = s;
                reg_s[p] = s;
                sq = fma(s.x, s.x, fma(s.y, s.y, fma(s.z, s.z, fma(s.w, s.w, sq))));
            }
        }
        sq = simd_sum(sq);
        if (lane == 0u) {
            sq_part[sg] = sq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const float v = (lane < 8u) ? sq_part[lane] : 0.0f;
            const float total = simd_sum(v);
            if (lane == 0u) {
                sq_part[0] = rsqrt(total / float(cols) + eps);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_rms = sq_part[0];

        #pragma unroll
        for (uint p = 0u; p < 6u; ++p) {
            const uint g = sub_group + p * 16u;
            if (g < k_groups) {
                const uint col = g * 64u + uint(sub) * 4u;
                const float4 wv = *reinterpret_cast<device const float4*>(weight + col);
                const float4 nv = (reg_s[p] * inv_rms) * wv;
                mxu_quantize_g64_sub16(nv, row, cols, storage_rows, g, sub, codes, scales);
            }
        }
        return;
    }

    float sq = 0.0f;
    for (uint c = tid * 4u; c < cols; c += 1024u) {
        const ushort4 pb = *reinterpret_cast<device const ushort4*>(p_row + c);
        const float4 s = *reinterpret_cast<device const float4*>(x_row + c)
                       + as_type<float4>(uint4(pb) << 16u);
        *reinterpret_cast<device float4*>(x_row + c) = s;
        sq = fma(s.x, s.x, fma(s.y, s.y, fma(s.z, s.z, fma(s.w, s.w, sq))));
    }
    sq = simd_sum(sq);
    if (lane == 0u) {
        sq_part[sg] = sq;
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float v = (lane < 8u) ? sq_part[lane] : 0.0f;
        const float total = simd_sum(v);
        if (lane == 0u) {
            sq_part[0] = rsqrt(total / float(cols) + eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = sq_part[0];

    for (uint g = sub_group; g < k_groups; g += 16u) {
        const uint col = g * 64u + uint(sub) * 4u;
        const float4 xv = *reinterpret_cast<device const float4*>(x_row + col);
        const float4 wv = *reinterpret_cast<device const float4*>(weight + col);
        const float4 nv = (xv * inv_rms) * wv;
        mxu_quantize_g64_sub16(nv, row, cols, storage_rows, g, sub, codes, scales);
    }
}

/// Register-cached single-pass `RMSNorm(x, weight, eps)` + `fwht32_in` -> per-64-group INT8 (`codes` + `scales`).
/// Eliminates the second DRAM read of `x` via `float4 reg_x[6]` (`cols <= 6144`) and runs vectorized
/// 3-shuffle `mxu_fwht32_vec4` (`4` 32-col blocks per SIMDgroup pass).
/// Dispatched as `(1, rows, 256)`.
kernel void rmsnorm_fwht32_in_to_i8_g64_reg(device const float* x [[buffer(0)]],
                                            device const float* weight [[buffer(1)]],
                                            device const uint* in_signs [[buffer(2)]],
                                            device char* codes [[buffer(3)]],
                                            device float2* scales [[buffer(4)]],
                                            constant uint3& dims [[buffer(5)]], // (rows, cols, storage_rows)
                                            constant float& eps [[buffer(6)]],
                                            uint2 tgpig [[threadgroup_position_in_grid]],
                                            ushort sg [[simdgroup_index_in_threadgroup]],
                                            ushort lane [[thread_index_in_simdgroup]]) {
    const uint rows = dims.x;
    const uint cols = dims.y;
    const uint storage_rows = dims.z;
    const uint row = tgpig.y;
    if (row >= rows) {
        return;
    }

    threadgroup float sq_part[8];
    device const float* x_row = x + ulong(row) * ulong(cols);
    const uint sub_group = uint(sg) * 2u + uint(lane >> 4u); // 0..15
    const ushort sub16 = lane & 15u;
    const ushort l_col = (sub16 & 7u) * 4u;
    const uint k_groups = cols >> 6u;

    if (cols <= 6144u) {
        float4 reg_x[6];
        float sq = 0.0f;
        #pragma unroll
        for (uint p = 0u; p < 6u; ++p) {
            const uint g = sub_group + p * 16u;
            if (g < k_groups) {
                const uint col = g * 64u + uint(sub16) * 4u;
                const float4 v = *reinterpret_cast<device const float4*>(x_row + col);
                reg_x[p] = v;
                sq = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, sq))));
            }
        }
        sq = simd_sum(sq);
        if (lane == 0u) {
            sq_part[sg] = sq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const float v = (lane < 8u) ? sq_part[lane] : 0.0f;
            const float total = simd_sum(v);
            if (lane == 0u) {
                sq_part[0] = rsqrt(total / float(cols) + eps);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_rms = sq_part[0];

        #pragma unroll
        for (uint p = 0u; p < 6u; ++p) {
            const uint g = sub_group + p * 16u;
            const bool active = (g < k_groups);
            float4 xv = float4(0.0f);
            if (active) {
                const uint col = g * 64u + uint(sub16) * 4u;
                const float4 wv = *reinterpret_cast<device const float4*>(weight + col);
                const uint sbits = (in_signs[g * 2u + uint(sub16 >> 3u)] >> l_col) & 0xfu;
                const float4 sgn = float4(
                    (sbits & 1u) ? -1.0f : 1.0f,
                    (sbits & 2u) ? -1.0f : 1.0f,
                    (sbits & 4u) ? -1.0f : 1.0f,
                    (sbits & 8u) ? -1.0f : 1.0f);
                xv = (reg_x[p] * inv_rms) * wv * sgn;
            }
            xv = mxu_fwht32_vec4(xv, lane, float4(MXU_INV_SQRT32));
            if (active) {
                mxu_quantize_g64_sub16(xv, row, cols, storage_rows, g, sub16, codes, scales);
            }
        }
        return;
    }

    float sq = 0.0f;
    for (uint g = sub_group; g < k_groups; g += 16u) {
        const uint col = g * 64u + uint(sub16) * 4u;
        const float4 v = *reinterpret_cast<device const float4*>(x_row + col);
        sq = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, sq))));
    }
    sq = simd_sum(sq);
    if (lane == 0u) {
        sq_part[sg] = sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float v = (lane < 8u) ? sq_part[lane] : 0.0f;
        const float total = simd_sum(v);
        if (lane == 0u) {
            sq_part[0] = rsqrt(total / float(cols) + eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = sq_part[0];

    for (uint g0 = 0u; g0 < k_groups; g0 += 16u) {
        const uint g = g0 + sub_group;
        const bool active = (g < k_groups);
        float4 xv = float4(0.0f);
        if (active) {
            const uint col = g * 64u + uint(sub16) * 4u;
            const float4 v = *reinterpret_cast<device const float4*>(x_row + col);
            const float4 wv = *reinterpret_cast<device const float4*>(weight + col);
            const uint sbits = (in_signs[g * 2u + uint(sub16 >> 3u)] >> l_col) & 0xfu;
            const float4 sgn = float4(
                (sbits & 1u) ? -1.0f : 1.0f,
                (sbits & 2u) ? -1.0f : 1.0f,
                (sbits & 4u) ? -1.0f : 1.0f,
                (sbits & 8u) ? -1.0f : 1.0f);
            xv = (v * inv_rms) * wv * sgn;
        }
        xv = mxu_fwht32_vec4(xv, lane, float4(MXU_INV_SQRT32));
        if (active) {
            mxu_quantize_g64_sub16(xv, row, cols, storage_rows, g, sub16, codes, scales);
        }
    }
}

/// Fused BF16 Residual Add (`x += float(proj_bf16)`) + `RMSNorm` + `fwht32_in` -> per-64-group INT8 (`codes` + `scales`).
/// Pairs with output-rotated `EPI_FWHT32_BF16` projections (`attn.o` / `gdn.out_proj`) to cut matmul
/// write traffic `4x` (`10 MB` BF16 vs `40 MB` FP32 RMW) and eliminate the second `x` DRAM read.
/// Dispatched as `(1, rows, 256)`.
kernel void bf16_add_rmsnorm_fwht32_in_to_i8_g64(device float* x [[buffer(0)]],
                                                 device const ushort* projected_bf16 [[buffer(1)]],
                                                 device const float* weight [[buffer(2)]],
                                                 device const uint* in_signs [[buffer(3)]],
                                                 device char* codes [[buffer(4)]],
                                                 device float2* scales [[buffer(5)]],
                                                 constant uint3& dims [[buffer(6)]], // (rows, cols, storage_rows)
                                                 constant float& eps [[buffer(7)]],
                                                 uint2 tgpig [[threadgroup_position_in_grid]],
                                                 ushort sg [[simdgroup_index_in_threadgroup]],
                                                 ushort lane [[thread_index_in_simdgroup]]) {
    const uint rows = dims.x;
    const uint cols = dims.y;
    const uint storage_rows = dims.z;
    const uint row = tgpig.y;
    if (row >= rows) {
        return;
    }

    threadgroup float sq_part[8];
    device float* x_row = x + ulong(row) * ulong(cols);
    device const ushort* p_row = projected_bf16 + ulong(row) * ulong(cols);
    const uint sub_group = uint(sg) * 2u + uint(lane >> 4u);
    const ushort sub16 = lane & 15u;
    const ushort l_col = (sub16 & 7u) * 4u;
    const uint k_groups = cols >> 6u;

    if (cols <= 6144u) {
        float4 reg_s[6];
        float sq = 0.0f;
        #pragma unroll
        for (uint p = 0u; p < 6u; ++p) {
            const uint g = sub_group + p * 16u;
            if (g < k_groups) {
                const uint col = g * 64u + uint(sub16) * 4u;
                const ushort4 pb = *reinterpret_cast<device const ushort4*>(p_row + col);
                const float4 s = *reinterpret_cast<device const float4*>(x_row + col)
                               + as_type<float4>(uint4(pb) << 16u);
                *reinterpret_cast<device float4*>(x_row + col) = s;
                reg_s[p] = s;
                sq = fma(s.x, s.x, fma(s.y, s.y, fma(s.z, s.z, fma(s.w, s.w, sq))));
            }
        }
        sq = simd_sum(sq);
        if (lane == 0u) {
            sq_part[sg] = sq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const float v = (lane < 8u) ? sq_part[lane] : 0.0f;
            const float total = simd_sum(v);
            if (lane == 0u) {
                sq_part[0] = rsqrt(total / float(cols) + eps);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_rms = sq_part[0];

        #pragma unroll
        for (uint p = 0u; p < 6u; ++p) {
            const uint g = sub_group + p * 16u;
            const bool active = (g < k_groups);
            float4 xv = float4(0.0f);
            if (active) {
                const uint col = g * 64u + uint(sub16) * 4u;
                const float4 wv = *reinterpret_cast<device const float4*>(weight + col);
                const uint sbits = (in_signs[g * 2u + uint(sub16 >> 3u)] >> l_col) & 0xfu;
                const float4 sgn = float4(
                    (sbits & 1u) ? -1.0f : 1.0f,
                    (sbits & 2u) ? -1.0f : 1.0f,
                    (sbits & 4u) ? -1.0f : 1.0f,
                    (sbits & 8u) ? -1.0f : 1.0f);
                xv = (reg_s[p] * inv_rms) * wv * sgn;
            }
            xv = mxu_fwht32_vec4(xv, lane, float4(MXU_INV_SQRT32));
            if (active) {
                mxu_quantize_g64_sub16(xv, row, cols, storage_rows, g, sub16, codes, scales);
            }
        }
        return;
    }

    float sq = 0.0f;
    for (uint g = sub_group; g < k_groups; g += 16u) {
        const uint col = g * 64u + uint(sub16) * 4u;
        const ushort4 pb = *reinterpret_cast<device const ushort4*>(p_row + col);
        const float4 s = *reinterpret_cast<device const float4*>(x_row + col)
                       + as_type<float4>(uint4(pb) << 16u);
        *reinterpret_cast<device float4*>(x_row + col) = s;
        sq = fma(s.x, s.x, fma(s.y, s.y, fma(s.z, s.z, fma(s.w, s.w, sq))));
    }
    sq = simd_sum(sq);
    if (lane == 0u) {
        sq_part[sg] = sq;
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float v = (lane < 8u) ? sq_part[lane] : 0.0f;
        const float total = simd_sum(v);
        if (lane == 0u) {
            sq_part[0] = rsqrt(total / float(cols) + eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = sq_part[0];

    for (uint g0 = 0u; g0 < k_groups; g0 += 16u) {
        const uint g = g0 + sub_group;
        const bool active = (g < k_groups);
        float4 xv = float4(0.0f);
        if (active) {
            const uint col = g * 64u + uint(sub16) * 4u;
            const float4 v = *reinterpret_cast<device const float4*>(x_row + col);
            const float4 wv = *reinterpret_cast<device const float4*>(weight + col);
            const uint sbits = (in_signs[g * 2u + uint(sub16 >> 3u)] >> l_col) & 0xfu;
            const float4 sgn = float4(
                (sbits & 1u) ? -1.0f : 1.0f,
                (sbits & 2u) ? -1.0f : 1.0f,
                (sbits & 4u) ? -1.0f : 1.0f,
                (sbits & 8u) ? -1.0f : 1.0f);
            xv = (v * inv_rms) * wv * sgn;
        }
        xv = mxu_fwht32_vec4(xv, lane, float4(MXU_INV_SQRT32));
        if (active) {
            mxu_quantize_g64_sub16(xv, row, cols, storage_rows, g, sub16, codes, scales);
        }
    }
}

/// Fused concatenated BF16 `[gate | up]` (`[rows, 2 * cols]`) SwiGLU -> per-64-group INT8.
kernel void swiglu_concat_bf16_to_i8_g64(device const ushort* gate_up [[buffer(0)]],
                                         device char* codes [[buffer(1)]],
                                         device float2* scales [[buffer(2)]],
                                         constant uint3& dims [[buffer(3)]], // (rows, cols, storage_rows)
                                         uint2 tgpig [[threadgroup_position_in_grid]],
                                         uint lane [[thread_index_in_threadgroup]]) {
    const uint rows = dims.x;
    const uint cols = dims.y;
    const uint storage_rows = dims.z;
    const uint g = tgpig.x * 8u + (lane >> 4u);
    const ushort sub = ushort(lane & 15u);
    if (g >= (cols >> 6u)) {
        return;
    }
    const uint r0 = tgpig.y * 4u;
    const ulong col_off = ulong(g * 64u + uint(sub) * 4u);
    const ulong stride2 = ulong(cols) * 2ul;
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        const uint row = r0 + r;
        if (row >= rows) {
            break;
        }
        const ulong row_base = ulong(row) * stride2;
        const ushort4 gb = *reinterpret_cast<device const ushort4*>(gate_up + row_base + col_off);
        const ushort4 ub = *reinterpret_cast<device const ushort4*>(gate_up + row_base + ulong(cols) + col_off);
        const float4 gv = as_type<float4>(uint4(gb) << 16u);
        const float4 uv = as_type<float4>(uint4(ub) << 16u);
        const float4 xv = (gv / (1.0f + fast::exp(-gv))) * uv;
        mxu_quantize_g64_sub16(xv, row, cols, storage_rows, g, sub, codes, scales);
    }
}

/// Fused concatenated BF16 `[gate | up]` (`[rows, 2 * cols]`, ALREADY output-unrotated!)
/// SwiGLU + `fwht32_in` -> per-64-group INT8 (`codes` + `scales`).
/// Vectorized `ushort4` BF16 loads + `mxu_fwht32_vec4` + `mxu_quantize_g64_sub16` (`4` rows/TG),
/// amortizing `in_signs` decode `4x` across `rows`.
/// Dispatched as `(ceil_div(cols / 64, 8), ceil_div(rows, 4), 128)`.
kernel void swiglu_concat_bf16_fwht32_in_to_i8_g64(device const ushort* gate_up [[buffer(0)]],
                                                   device const uint* in_signs [[buffer(1)]],
                                                   device char* codes [[buffer(2)]],
                                                   device float2* scales [[buffer(3)]],
                                                   constant uint3& dims [[buffer(4)]], // (rows, cols, storage_rows)
                                                   uint2 tgpig [[threadgroup_position_in_grid]],
                                                   ushort sg [[simdgroup_index_in_threadgroup]],
                                                   ushort lane [[thread_index_in_simdgroup]]) {
    const uint rows = dims.x;
    const uint cols = dims.y;
    const uint storage_rows = dims.z;
    const uint r0 = tgpig.y * 4u;
    if (r0 >= rows) {
        return;
    }
    const ushort sub16 = lane & 15u;
    const uint g = tgpig.x * 8u + uint(sg) * 2u + uint(lane >> 4u);
    const bool active = (g < (cols >> 6u));
    const ulong col_off = ulong(g * 64u + uint(sub16) * 4u);
    const ulong stride2 = ulong(cols) * 2ul;
    float4 sgn = float4(0.0f);
    if (active) {
        const uint sw = in_signs[g * 2u + uint(sub16 >> 3u)];
        const ushort l_col = (sub16 & 7u) * 4u;
        const uint sbits = (sw >> l_col) & 0xfu;
        sgn = float4(
            (sbits & 1u) ? -1.0f : 1.0f,
            (sbits & 2u) ? -1.0f : 1.0f,
            (sbits & 4u) ? -1.0f : 1.0f,
            (sbits & 8u) ? -1.0f : 1.0f);
    }
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        const uint row = r0 + r;
        if (row >= rows) {
            break;
        }
        float4 xv = float4(0.0f);
        if (active) {
            const ulong row_base = ulong(row) * stride2;
            const ushort4 gb = *reinterpret_cast<device const ushort4*>(gate_up + row_base + col_off);
            const ushort4 ub = *reinterpret_cast<device const ushort4*>(gate_up + row_base + ulong(cols) + col_off);
            const float4 gv = as_type<float4>(uint4(gb) << 16u);
            const float4 uv = as_type<float4>(uint4(ub) << 16u);
            xv = (gv / (1.0f + fast::exp(-gv))) * uv * sgn;
        }
        xv = mxu_fwht32_vec4(xv, lane, float4(MXU_INV_SQRT32));
        if (active) {
            mxu_quantize_g64_sub16(xv, row, cols, storage_rows, g, sub16, codes, scales);
        }
    }
}

/// Fused GDN per-head gated RMSNorm (`RMSNorm(delta_out, norm_w, eps) * SiLU(z)`)
/// -> per-64-group INT8 (`codes` + `scales`) for `head_dim = 128` (`1` SIMDgroup = `32` lanes
/// × `float4` = `128` dims per head, `0 B` SRAM, `0` barriers, `4` heads/TG).
/// Dispatched as `(ceil_div(heads, 4), rows, 128)`.
kernel void gdn_norm_gate_to_i8_g64(device const float* delta_out [[buffer(0)]],
                                    device const float* z [[buffer(1)]],
                                    device const float* norm_weight [[buffer(2)]],
                                    device char* codes [[buffer(3)]],
                                    device float2* scales [[buffer(4)]],
                                    constant uint4& dims [[buffer(5)]], // (rows, heads, head_dim, storage_rows)
                                    constant float& eps [[buffer(6)]],
                                    constant uint2& z_bf16_cfg [[buffer(7)]], // (z_col_offset, z_row_stride; 0 = dense f32)
                                    uint2 tgpig [[threadgroup_position_in_grid]],
                                    ushort sg [[simdgroup_index_in_threadgroup]],
                                    ushort lane [[thread_index_in_simdgroup]]) {
    const uint rows = dims.x;
    const uint heads = dims.y;
    const uint head_dim = dims.z;
    const uint storage_rows = dims.w;
    const uint head = tgpig.x * 4u + uint(sg);
    const uint row = tgpig.y;
    if (row >= rows || head >= heads || head_dim != 128u) {
        return;
    }

    const uint cols = heads * 128u;
    const ulong base = ulong(row) * ulong(cols) + ulong(head * 128u);
    const uint off = uint(lane) * 4u;
    const bool delta_bf16 = (z_bf16_cfg.x & 0x80000000u) != 0u;
    const bool sigmoid_gate = (z_bf16_cfg.x & 0x40000000u) != 0u;
    const uint z_col_off = z_bf16_cfg.x & 0x3fffffffu;
    const float4 d4 = delta_bf16
        ? as_type<float4>(uint4(*reinterpret_cast<device const ushort4*>(
              reinterpret_cast<device const ushort*>(delta_out) + base + off)) << 16u)
        : *reinterpret_cast<device const float4*>(delta_out + base + off);
    float4 z4;
    if (z_bf16_cfg.y != 0u) {
        device const ushort* z_u16 = reinterpret_cast<device const ushort*>(z)
            + ulong(row) * ulong(z_bf16_cfg.y)
            + ulong(z_col_off + head * 128u + off);
        z4 = as_type<float4>(uint4(*reinterpret_cast<device const ushort4*>(z_u16)) << 16u);
    } else {
        z4 = *reinterpret_cast<device const float4*>(z + base + off);
    }
    const float4 w4 = *reinterpret_cast<device const float4*>(norm_weight + off);
    const float sq = fma(d4.x, d4.x, fma(d4.y, d4.y, fma(d4.z, d4.z, d4.w * d4.w)));
    const float inv_rms = rsqrt(simd_sum(sq) * (1.0f / 128.0f) + eps);
    const float4 gate_z = sigmoid_gate
        ? (1.0f / (1.0f + fast::exp(-z4)))
        : (z4 / (1.0f + fast::exp(-z4)));
    const float4 out4 = (d4 * inv_rms) * w4 * gate_z;
    const uint g = head * 2u + uint(lane >> 4u);
    mxu_quantize_g64_sub16(out4, row, cols, storage_rows, g, lane & 15u, codes, scales);
}

/// Fused GDN per-head gated RMSNorm + `fwht32_in` -> per-64-group INT8 (`codes` + `scales`)
/// for `head_dim = 128` (`1` SIMDgroup per head, `4` heads/TG, `0 B` SRAM, `0` barriers).
/// Dispatched as `(ceil_div(heads, 4), rows, 128)`.
kernel void gdn_norm_gate_fwht32_in_to_i8_g64_vec4(device const float* delta_out [[buffer(0)]],
                                                   device const float* z [[buffer(1)]],
                                                   device const float* norm_weight [[buffer(2)]],
                                                   device const uint* in_signs [[buffer(3)]],
                                                   device char* codes [[buffer(4)]],
                                                   device float2* scales [[buffer(5)]],
                                                   constant uint4& dims [[buffer(6)]], // (rows, heads, head_dim, storage_rows)
                                                   constant float& eps [[buffer(7)]],
                                                   constant uint2& z_bf16_cfg [[buffer(8)]], // (z_col_offset, z_row_stride; 0 = dense f32)
                                                   uint2 tgpig [[threadgroup_position_in_grid]],
                                                   ushort sg [[simdgroup_index_in_threadgroup]],
                                                   ushort lane [[thread_index_in_simdgroup]]) {
    const uint rows = dims.x;
    const uint heads = dims.y;
    const uint head_dim = dims.z;
    const uint storage_rows = dims.w;
    const uint head = tgpig.x * 4u + uint(sg);
    const uint row = tgpig.y;
    if (row >= rows || head >= heads || head_dim != 128u) {
        return;
    }

    const uint cols = heads * 128u;
    const ulong base = ulong(row) * ulong(cols) + ulong(head * 128u);
    const uint off = uint(lane) * 4u;
    const ushort sub16 = lane & 15u;
    const uint g = head * 2u + uint(lane >> 4u);
    const ushort l_col = (sub16 & 7u) * 4u;
    const uint sbits = (in_signs[g * 2u + uint(sub16 >> 3u)] >> l_col) & 0xfu;
    const float4 sgn = float4(
        (sbits & 1u) ? -1.0f : 1.0f,
        (sbits & 2u) ? -1.0f : 1.0f,
        (sbits & 4u) ? -1.0f : 1.0f,
        (sbits & 8u) ? -1.0f : 1.0f);

    const bool delta_bf16 = (z_bf16_cfg.x & 0x80000000u) != 0u;
    const uint z_col_off = z_bf16_cfg.x & 0x7fffffffu;
    const float4 d4 = delta_bf16
        ? as_type<float4>(uint4(*reinterpret_cast<device const ushort4*>(
              reinterpret_cast<device const ushort*>(delta_out) + base + off)) << 16u)
        : *reinterpret_cast<device const float4*>(delta_out + base + off);
    float4 z4;
    if (z_bf16_cfg.y != 0u) {
        device const ushort* z_u16 = reinterpret_cast<device const ushort*>(z)
            + ulong(row) * ulong(z_bf16_cfg.y)
            + ulong(z_col_off + head * 128u + off);
        z4 = as_type<float4>(uint4(*reinterpret_cast<device const ushort4*>(z_u16)) << 16u);
    } else {
        z4 = *reinterpret_cast<device const float4*>(z + base + off);
    }
    const float4 w4 = *reinterpret_cast<device const float4*>(norm_weight + off);
    const float sq = fma(d4.x, d4.x, fma(d4.y, d4.y, fma(d4.z, d4.z, d4.w * d4.w)));
    const float inv_rms = rsqrt(simd_sum(sq) * (1.0f / 128.0f) + eps);
    const float4 silu_z = z4 / (1.0f + fast::exp(-z4));
    float4 xv = (d4 * inv_rms) * w4 * silu_z * sgn;
    xv = mxu_fwht32_vec4(xv, lane, float4(MXU_INV_SQRT32));
    mxu_quantize_g64_sub16(xv, row, cols, storage_rows, g, sub16, codes, scales);
}

/// Fused `attn_out * sigmoid(output_gate)` + `fwht32_in` -> per-64-group INT8 (`codes` + `scales`)
/// (`8` 64-element groups = `512` cols per `128`-thread TG, `0 B` SRAM, `0` barriers).
/// Dispatched as `(ceil_div(cols / 64, 8), rows, 128)`.
kernel void mul_sigmoid_fwht32_in_to_i8_g64_vec4(device const float* attn_out [[buffer(0)]],
                                                 device const float* output_gate [[buffer(1)]],
                                                 device const uint* in_signs [[buffer(2)]],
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
    if (row >= rows) {
        return;
    }
    const ushort sub16 = lane & 15u;
    const uint g = tgpig.x * 8u + uint(sg) * 2u + uint(lane >> 4u);
    const bool active = g < (cols >> 6u);
    float4 xv = float4(0.0f);
    if (active) {
        const ushort l_col = (sub16 & 7u) * 4u;
        const uint sbits = (in_signs[g * 2u + uint(sub16 >> 3u)] >> l_col) & 0xfu;
        const float4 sgn = float4(
            (sbits & 1u) ? -1.0f : 1.0f,
            (sbits & 2u) ? -1.0f : 1.0f,
            (sbits & 4u) ? -1.0f : 1.0f,
            (sbits & 8u) ? -1.0f : 1.0f);
        const ulong off = ulong(row) * ulong(cols) + ulong(g * 64u + uint(sub16) * 4u);
        const float4 a4 = *reinterpret_cast<device const float4*>(attn_out + off);
        const float4 g4 = *reinterpret_cast<device const float4*>(output_gate + off);
        xv = (a4 / (1.0f + fast::exp(-g4))) * sgn;
    }
    xv = mxu_fwht32_vec4(xv, lane, float4(MXU_INV_SQRT32));
    if (active) {
        mxu_quantize_g64_sub16(xv, row, cols, storage_rows, g, sub16, codes, scales);
    }
}

/// Dynamic per-32-group FP32 -> natural INT8 (`codes` + `scales`) via `float4` loads (`8` groups/TG).
/// Dispatched as `(ceil_div(cols / 32, 8), rows, 64)`.
kernel void f32_to_i8_g32(device const float* x [[buffer(0)]],
                          device char* codes [[buffer(1)]],
                          device float2* scales [[buffer(2)]],
                          constant uint3& dims [[buffer(3)]], // (rows, cols, storage_rows)
                          uint2 tgpig [[threadgroup_position_in_grid]],
                          ushort sg [[simdgroup_index_in_threadgroup]],
                          ushort lane [[thread_index_in_simdgroup]]) {
    const uint rows = dims.x;
    const uint cols = dims.y;
    const uint storage_rows = dims.z;
    const uint row = tgpig.y;
    if (row >= rows) {
        return;
    }
    const ushort sub8 = lane & 7u;
    const uint g32 = tgpig.x * 8u + uint(sg) * 4u + uint(lane >> 3u);
    if (g32 >= (cols >> 5u)) {
        return;
    }
    const ulong off = ulong(row) * ulong(cols) + ulong(g32 * 32u + uint(sub8) * 4u);
    const float4 xv = *reinterpret_cast<device const float4*>(x + off);
    mxu_quantize_g32_sub8(xv, row, cols, storage_rows, g32, sub8, codes, scales);
}

/// Fused `fwht32_in` (`H_32 * (in_signs * x)`) -> per-32-group natural INT8 (`codes` + `scales`)
/// via `float4` + 3-shuffle `mxu_fwht32_vec4` (`8` groups = `256` cols per `64`-thread TG).
/// Dispatched as `(ceil_div(cols / 32, 8), rows, 64)`.
kernel void fwht32_in_to_i8_g32(device const float* x [[buffer(0)]],
                                device const uint* in_signs [[buffer(1)]],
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
    if (row >= rows) {
        return;
    }
    const ushort sub8 = lane & 7u;
    const ushort l_col = sub8 * 4u;
    const uint g32 = tgpig.x * 8u + uint(sg) * 4u + uint(lane >> 3u);
    const bool active = g32 < (cols >> 5u);
    float4 xv = float4(0.0f);
    if (active) {
        const uint sbits = (in_signs[g32] >> l_col) & 0xfu;
        const float4 sgn = float4(
            (sbits & 1u) ? -1.0f : 1.0f,
            (sbits & 2u) ? -1.0f : 1.0f,
            (sbits & 4u) ? -1.0f : 1.0f,
            (sbits & 8u) ? -1.0f : 1.0f);
        const ulong off = ulong(row) * ulong(cols) + ulong(g32 * 32u + uint(l_col));
        xv = (*reinterpret_cast<device const float4*>(x + off)) * sgn;
    }
    xv = mxu_fwht32_vec4(xv, lane, float4(MXU_INV_SQRT32));
    if (active) {
        mxu_quantize_g32_sub8(xv, row, cols, storage_rows, g32, sub8, codes, scales);
    }
}

/// Fused concatenated BF16 `[gate | up]` (`[rows, 2 * cols]`, ALREADY output-unrotated!)
/// SwiGLU + `fwht32_in` -> per-32-group natural INT8 (`codes` + `scales`) via `float4` (`8` groups/TG).
/// Dispatched as `(ceil_div(cols / 32, 8), rows, 64)`.
kernel void swiglu_concat_bf16_fwht32_in_to_i8_g32(device const ushort* gate_up [[buffer(0)]],
                                                   device const uint* in_signs [[buffer(1)]],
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
    if (row >= rows) {
        return;
    }
    const ushort sub8 = lane & 7u;
    const ushort l_col = sub8 * 4u;
    const uint g32 = tgpig.x * 8u + uint(sg) * 4u + uint(lane >> 3u);
    const bool active = g32 < (cols >> 5u);
    float4 xv = float4(0.0f);
    if (active) {
        const uint sbits = (in_signs[g32] >> l_col) & 0xfu;
        const float4 sgn = float4(
            (sbits & 1u) ? -1.0f : 1.0f,
            (sbits & 2u) ? -1.0f : 1.0f,
            (sbits & 4u) ? -1.0f : 1.0f,
            (sbits & 8u) ? -1.0f : 1.0f);
        const ulong row_base = ulong(row) * ulong(cols) * 2ul;
        const uint col_off = g32 * 32u + uint(l_col);
        const ushort4 gb = *reinterpret_cast<device const ushort4*>(gate_up + row_base + col_off);
        const ushort4 ub = *reinterpret_cast<device const ushort4*>(gate_up + row_base + ulong(cols) + col_off);
        const float4 gv = as_type<float4>(uint4(gb) << 16u);
        const float4 uv = as_type<float4>(uint4(ub) << 16u);
        xv = (gv / (1.0f + fast::exp(-gv))) * uv * sgn;
    }
    xv = mxu_fwht32_vec4(xv, lane, float4(MXU_INV_SQRT32));
    if (active) {
        mxu_quantize_g32_sub8(xv, row, cols, storage_rows, g32, sub8, codes, scales);
    }
}

/// Fused shortcut (`None` / `Copy` / `Add`) + affine RMSNorm (`weight` + optional `bias`)
/// + optional `fwht32_in` -> per-32-group natural INT8 (`codes` + `scales`), with optional
/// FP32 `normed_out` writeback (`flags & 16u`).
///
/// `flags`:
///   bits 0..1 (`shortcut`): `0` = None (`v = x`), `1` = Copy (`residual = x`), `2` = Add (`residual += x`)
///   bit 2 (`has_bias`):     add `bias[col]` after `inv_rms * weight[col]`
///   bit 3 (`has_fwht32`):   apply `in_signs` + 32-lane Walsh-Hadamard before quantizing
///   bit 4 (`write_normed`): write pre-RHT normalized FP32 `nv` to `normed_out`
/// Dispatched as `(1, rows, 128)` when `cols <= 2048` or `(1, rows, 256)` otherwise.
kernel void rmsnorm_affine_to_i8_g32(device const float* x [[buffer(0)]],
                                     device float* residual [[buffer(1)]],
                                     device const float* weight [[buffer(2)]],
                                     device const float* bias [[buffer(3)]],
                                     device const uint* in_signs [[buffer(4)]],
                                     device char* codes [[buffer(5)]],
                                     device float2* scales [[buffer(6)]],
                                     device float* normed_out [[buffer(7)]],
                                     constant uint4& dims [[buffer(8)]], // (rows, cols, storage_rows, flags)
                                     constant float& eps [[buffer(9)]],
                                     uint2 tgpig [[threadgroup_position_in_grid]],
                                     ushort sg [[simdgroup_index_in_threadgroup]],
                                     ushort lane [[thread_index_in_simdgroup]],
                                     uint tid [[thread_index_in_threadgroup]],
                                     uint2 tptg [[threads_per_threadgroup]]) {
    const uint rows = dims.x;
    const uint cols = dims.y;
    const uint storage_rows = dims.z;
    const uint flags = dims.w;
    const uint shortcut = flags & 3u;
    const bool has_bias = (flags & 4u) != 0u;
    const bool has_fwht32 = (flags & 8u) != 0u;
    const bool write_normed = (flags & 16u) != 0u;
    const uint row = tgpig.y;
    if (row >= rows || cols == 0u) {
        return;
    }

    const uint tg_threads = tptg.x;
    const uint num_sg = tg_threads >> 5u;
    threadgroup float sq_part[8];
    device const float* x_row = x + ulong(row) * ulong(cols);
    device float* res_row = residual + ulong(row) * ulong(cols);
    const uint k_groups32 = cols >> 5u;

    if (cols <= tg_threads * 24u && (cols & 31u) == 0u) {
        const uint groups_per_pass = num_sg * 4u;
        const uint g_local = uint(sg) * 4u + uint(lane >> 3u);
        const ushort sub8 = lane & 7u;
        const ushort l_col = sub8 * 4u;
        float4 reg_v[6];
        float sq = 0.0f;

        #pragma unroll
        for (uint p = 0u; p < 6u; ++p) {
            const uint g32 = p * groups_per_pass + g_local;
            if (g32 < k_groups32) {
                const uint c = g32 * 32u + uint(l_col);
                float4 v = *reinterpret_cast<device const float4*>(x_row + c);
                if (shortcut == 2u) {
                    v += *reinterpret_cast<device const float4*>(res_row + c);
                    *reinterpret_cast<device float4*>(res_row + c) = v;
                } else if (shortcut == 1u) {
                    *reinterpret_cast<device float4*>(res_row + c) = v;
                }
                reg_v[p] = v;
                sq = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, sq))));
            }
        }
        sq = simd_sum(sq);
        if (lane == 0u) {
            sq_part[sg] = sq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const float v = (uint(lane) < num_sg) ? sq_part[lane] : 0.0f;
            const float total = simd_sum(v);
            if (lane == 0u) {
                sq_part[0] = rsqrt(total / float(cols) + eps);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_rms = sq_part[0];

        #pragma unroll
        for (uint p = 0u; p < 6u; ++p) {
            const uint g32 = p * groups_per_pass + g_local;
            const bool active = (g32 < k_groups32);
            float4 nv = float4(0.0f);
            if (active) {
                const uint c = g32 * 32u + uint(l_col);
                nv = (reg_v[p] * inv_rms) * (*reinterpret_cast<device const float4*>(weight + c));
                if (has_bias) {
                    nv += *reinterpret_cast<device const float4*>(bias + c);
                }
                if (write_normed) {
                    *reinterpret_cast<device float4*>(normed_out + ulong(row) * ulong(cols) + ulong(c)) = nv;
                }
                if (has_fwht32) {
                    const uint sbits = (in_signs[g32] >> l_col) & 0xfu;
                    nv *= float4(
                        (sbits & 1u) ? -1.0f : 1.0f,
                        (sbits & 2u) ? -1.0f : 1.0f,
                        (sbits & 4u) ? -1.0f : 1.0f,
                        (sbits & 8u) ? -1.0f : 1.0f);
                }
            }
            if (has_fwht32) {
                nv = mxu_fwht32_vec4(nv, lane, float4(MXU_INV_SQRT32));
            }
            if (active) {
                mxu_quantize_g32_sub8(nv, row, cols, storage_rows, g32, sub8, codes, scales);
            }
        }
        return;
    }

    float sq = 0.0f;
    for (uint c = tid * 4u; c < cols; c += tg_threads * 4u) {
        float4 v = *reinterpret_cast<device const float4*>(x_row + c);
        if (shortcut == 2u) {
            v += *reinterpret_cast<device const float4*>(res_row + c);
            *reinterpret_cast<device float4*>(res_row + c) = v;
        } else if (shortcut == 1u) {
            *reinterpret_cast<device float4*>(res_row + c) = v;
        }
        sq = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, sq))));
    }
    sq = simd_sum(sq);
    if (lane == 0u) {
        sq_part[sg] = sq;
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float v = (uint(lane) < num_sg) ? sq_part[lane] : 0.0f;
        const float total = simd_sum(v);
        if (lane == 0u) {
            sq_part[0] = rsqrt(total / float(cols) + eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = sq_part[0];

    device const float* src_row = (shortcut == 0u) ? x_row : res_row;
    for (uint g32 = uint(sg); g32 < k_groups32; g32 += num_sg) {
        const uint col = g32 * 32u + uint(lane);
        float nv = (src_row[col] * inv_rms) * weight[col];
        if (has_bias) {
            nv += bias[col];
        }
        if (write_normed) {
            normed_out[ulong(row) * ulong(cols) + ulong(col)] = nv;
        }
        if (has_fwht32) {
            nv *= ((in_signs[g32] >> lane) & 1u) ? -1.0f : 1.0f;
            nv = mxu_fwht32_lane(nv, lane);
        }
        mxu_quantize_g32_lane32(nv, row, cols, storage_rows, g32, lane, codes, scales);
    }
}

/// Fused output RHT + 4-way column split (`[rows, c0 + c1 + c2 + c3]` -> `dst0, dst1, dst2, dst3`).
/// Uses vectorized `float4` (`16` 32-col blocks = `512` cols/TG) when all split widths are
/// multiples of `4`, falling back to per-lane scalar (`4` blocks/TG) otherwise.
kernel void fwht32_out_split4_f32(device const float* src [[buffer(0)]],
                                  device const uint* out_signs [[buffer(1)]],
                                  device float* dst0 [[buffer(2)]],
                                  device float* dst1 [[buffer(3)]],
                                  device float* dst2 [[buffer(4)]],
                                  device float* dst3 [[buffer(5)]],
                                  constant uint4& dims [[buffer(6)]], // (rows, c0, c1, c2)
                                  constant uint& c3 [[buffer(7)]],
                                  uint2 tgpig [[threadgroup_position_in_grid]],
                                  ushort sg [[simdgroup_index_in_threadgroup]],
                                  ushort lane [[thread_index_in_simdgroup]]) {
    const uint rows = dims.x;
    const uint c0 = dims.y;
    const uint c1 = dims.z;
    const uint c2 = dims.w;
    const uint total_cols = c0 + c1 + c2 + c3;
    const uint row = tgpig.y;
    if (row >= rows) {
        return;
    }
    if (((c0 | c1 | c2 | c3) & 3u) == 0u) {
        const uint blk = tgpig.x * 16u + uint(sg) * 4u + uint(lane >> 3u);
        const ushort l_col = (lane & 7u) * 4u;
        const bool active = blk < (total_cols >> 5u);
        float4 v = float4(0.0f);
        float4 sign4 = float4(0.0f);
        if (active) {
            const uint col = blk * 32u + uint(l_col);
            v = *reinterpret_cast<device const float4*>(src + ulong(row) * ulong(total_cols) + ulong(col));
            sign4 = mxu_sign4_from_word(out_signs[blk], l_col);
        }
        v = mxu_fwht32_vec4(v, lane, sign4);
        if (active) {
            const uint col = blk * 32u + uint(l_col);
            if (col < c0) {
                *reinterpret_cast<device float4*>(dst0 + ulong(row) * ulong(c0) + ulong(col)) = v;
            } else if (col < c0 + c1) {
                *reinterpret_cast<device float4*>(dst1 + ulong(row) * ulong(c1) + ulong(col - c0)) = v;
            } else if (col < c0 + c1 + c2) {
                *reinterpret_cast<device float4*>(dst2 + ulong(row) * ulong(c2) + ulong(col - c0 - c1)) = v;
            } else {
                *reinterpret_cast<device float4*>(dst3 + ulong(row) * ulong(c3) + ulong(col - c0 - c1 - c2)) = v;
            }
        }
        return;
    }
    const uint blk = tgpig.x * 4u + uint(sg);
    if (blk >= (total_cols >> 5u)) {
        return;
    }
    const uint col = blk * 32u + uint(lane);
    float v = mxu_fwht32_lane(src[ulong(row) * ulong(total_cols) + ulong(col)], lane);
    if ((out_signs[blk] >> lane) & 1u) {
        v = -v;
    }
    if (col < c0) {
        dst0[ulong(row) * ulong(c0) + ulong(col)] = v;
    } else if (col < c0 + c1) {
        dst1[ulong(row) * ulong(c1) + ulong(col - c0)] = v;
    } else if (col < c0 + c1 + c2) {
        dst2[ulong(row) * ulong(c2) + ulong(col - c0 - c1)] = v;
    } else {
        dst3[ulong(row) * ulong(c3) + ulong(col - c0 - c1 - c2)] = v;
    }
}

/// Split concatenated BF16 `[rows, c0 + c1 + c2]` into three FP32 buffers `(dst0, dst1, dst2)`.
kernel void split3_bf16_to_f32(device const ushort* src [[buffer(0)]],
                               device float* dst0 [[buffer(1)]],
                               device float* dst1 [[buffer(2)]],
                               device float* dst2 [[buffer(3)]],
                               constant uint4& dims [[buffer(4)]], // (rows, c0, c1, c2)
                               uint2 tgpig [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
    const uint rows = dims.x;
    const uint c0 = dims.y;
    const uint c1 = dims.z;
    const uint c2 = dims.w;
    const uint total_cols = c0 + c1 + c2;
    const uint row = tgpig.y;
    if (row >= rows) {
        return;
    }
    if (((c0 | c1 | c2) & 3u) == 0u) {
        const uint col = (tgpig.x * 128u + tid) * 4u;
        if (col >= total_cols) {
            return;
        }
        const ushort4 b4 = *reinterpret_cast<device const ushort4*>(
            src + ulong(row) * ulong(total_cols) + ulong(col));
        const float4 v = as_type<float4>(uint4(b4) << 16u);
        if (col < c0) {
            *reinterpret_cast<device float4*>(dst0 + ulong(row) * ulong(c0) + ulong(col)) = v;
        } else if (col < c0 + c1) {
            *reinterpret_cast<device float4*>(dst1 + ulong(row) * ulong(c1) + ulong(col - c0)) = v;
        } else {
            *reinterpret_cast<device float4*>(dst2 + ulong(row) * ulong(c2) + ulong(col - c0 - c1)) = v;
        }
        return;
    }
    const uint col = tgpig.x * 128u + tid;
    if (col >= total_cols) {
        return;
    }
    const float v = mxu_bf16_to_f32(src[ulong(row) * ulong(total_cols) + ulong(col)]);
    if (col < c0) {
        dst0[ulong(row) * ulong(c0) + ulong(col)] = v;
    } else if (col < c0 + c1) {
        dst1[ulong(row) * ulong(c1) + ulong(col - c0)] = v;
    } else {
        dst2[ulong(row) * ulong(c2) + ulong(col - c0 - c1)] = v;
    }
}

/// Split concatenated BF16 `[rows, c0 + c1 + c2 + c3]` into four FP32 buffers `(dst0..dst3)`.
kernel void split4_bf16_to_f32(device const ushort* src [[buffer(0)]],
                               device float* dst0 [[buffer(1)]],
                               device float* dst1 [[buffer(2)]],
                               device float* dst2 [[buffer(3)]],
                               device float* dst3 [[buffer(4)]],
                               constant uint4& dims [[buffer(5)]], // (rows, c0, c1, c2)
                               constant uint& c3 [[buffer(6)]],
                               uint2 tgpig [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
    const uint rows = dims.x;
    const uint c0 = dims.y;
    const uint c1 = dims.z;
    const uint c2 = dims.w;
    const uint total_cols = c0 + c1 + c2 + c3;
    const uint row = tgpig.y;
    if (row >= rows) {
        return;
    }
    if (((c0 | c1 | c2 | c3) & 3u) == 0u) {
        const uint col = (tgpig.x * 128u + tid) * 4u;
        if (col >= total_cols) {
            return;
        }
        const ushort4 b4 = *reinterpret_cast<device const ushort4*>(
            src + ulong(row) * ulong(total_cols) + ulong(col));
        const float4 v = as_type<float4>(uint4(b4) << 16u);
        if (col < c0) {
            *reinterpret_cast<device float4*>(dst0 + ulong(row) * ulong(c0) + ulong(col)) = v;
        } else if (col < c0 + c1) {
            *reinterpret_cast<device float4*>(dst1 + ulong(row) * ulong(c1) + ulong(col - c0)) = v;
        } else if (col < c0 + c1 + c2) {
            *reinterpret_cast<device float4*>(dst2 + ulong(row) * ulong(c2) + ulong(col - c0 - c1)) = v;
        } else {
            *reinterpret_cast<device float4*>(dst3 + ulong(row) * ulong(c3) + ulong(col - c0 - c1 - c2)) = v;
        }
        return;
    }
    const uint col = tgpig.x * 128u + tid;
    if (col >= total_cols) {
        return;
    }
    const float v = mxu_bf16_to_f32(src[ulong(row) * ulong(total_cols) + ulong(col)]);
    if (col < c0) {
        dst0[ulong(row) * ulong(c0) + ulong(col)] = v;
    } else if (col < c0 + c1) {
        dst1[ulong(row) * ulong(c1) + ulong(col - c0)] = v;
    } else if (col < c0 + c1 + c2) {
        dst2[ulong(row) * ulong(c2) + ulong(col - c0 - c1)] = v;
    } else {
        dst3[ulong(row) * ulong(c3) + ulong(col - c0 - c1 - c2)] = v;
    }
}

// ---------------------------------------------------------------------------
// 3. Q4G64 MXU W4A8 GEMM & GEMV Kernels
// ---------------------------------------------------------------------------

/// Wide tile `BM = 64, BN = 64` (`2x2` simdgroups = `128` threads) over `Q4G64` MXU weights.
template <bool ZP, uint EPI>
kernel void q4_matmul_w4a8_mxu_m64_impl(device const char* codes [[buffer(0)]],
                                        device const float2* x_scales [[buffer(1)]],
                                        device const uint4* w_packed [[buffer(2)]],
                                        device const uint4* w_meta [[buffer(3)]],
                                        device void* out_raw [[buffer(4)]],
                                        device const uint* out_signs [[buffer(5)]],
                                        device const ushort* out_bias [[buffer(6)]],
                                        constant uint4& dims [[buffer(7)]],
                                        constant uint4& opts [[buffer(8)]],
                                        uint2 tgpig [[threadgroup_position_in_grid]],
                                        ushort sg [[simdgroup_index_in_threadgroup]],
                                        ushort lane [[thread_index_in_simdgroup]]) {
    const uint rows = dims.x;
    const uint out_features = dims.y;
    const uint in_features = dims.z;
    const uint storage_rows = dims.w;
    const uint out_stride = opts.x;
    const uint k_groups_total = opts.y;
    const uint flags = opts.z;
    const uint col_blk_off = opts.w;

    const bool bm32_bn128 = (flags & 4u) != 0u;
    const uint col_tiles = bm32_bn128 ? ((out_features + 127u) >> 7u) : ((out_features + 63u) >> 6u);
    const uint row_tiles = bm32_bn128 ? ((rows + 31u) >> 5u) : ((rows + 63u) >> 6u);
    const uint walk = (flags >> 8u) & 0xffu;
    uint2 tile;
    if (walk == 0u) {
        tile = tgpig;
        if (tile.x >= col_tiles || tile.y >= row_tiles) {
            return;
        }
    } else {
        const uint at = tgpig.y * walk + tgpig.x;
        if (at >= col_tiles * row_tiles) {
            return;
        }
        tile = mxu_walk_2d(at, col_tiles, row_tiles, walk);
    }
    const uint row_base = bm32_bn128 ? (tile.y * 32u) : (tile.y * 64u + (uint(sg >> 1u) * 32u));
    const uint n_block = bm32_bn128 ? (col_blk_off + tile.x * 4u + uint(sg)) : (col_blk_off + tile.x * 2u + uint(sg & 1u));

    mxu_q4g64_sg_32x32<ZP, EPI>(
        codes, x_scales, w_packed, w_meta, out_raw, out_signs, out_bias, nullptr,
        rows, out_features, in_features, storage_rows, out_stride, k_groups_total, flags,
        row_base, n_block, lane);
}

/// High-reuse prefill tile `BM = 128, BN = 32` (`4x1` simdgroups = `128` threads) over `Q4G64` MXU weights.
/// All 4 simdgroups share the exact same 32-column `n_block` in L1 cache (`4x` intra-TG weight reuse).
template <bool ZP, uint EPI>
kernel void q4_matmul_w4a8_mxu_m128_impl(device const char* codes [[buffer(0)]],
                                         device const float2* x_scales [[buffer(1)]],
                                         device const uint4* w_packed [[buffer(2)]],
                                         device const uint4* w_meta [[buffer(3)]],
                                         device void* out_raw [[buffer(4)]],
                                         device const uint* out_signs [[buffer(5)]],
                                         device const ushort* out_bias [[buffer(6)]],
                                         constant uint4& dims [[buffer(7)]],
                                         constant uint4& opts [[buffer(8)]],
                                         uint2 tgpig [[threadgroup_position_in_grid]],
                                         ushort sg [[simdgroup_index_in_threadgroup]],
                                         ushort lane [[thread_index_in_simdgroup]]) {
    const uint rows = dims.x;
    const uint out_features = dims.y;
    const uint in_features = dims.z;
    const uint storage_rows = dims.w;
    const uint out_stride = opts.x;
    const uint k_groups_total = opts.y;
    const uint flags = opts.z;
    const uint col_blk_off = opts.w;

    const uint col_tiles = (out_features + 31u) >> 5u;
    const uint row_tiles = (rows + 127u) >> 7u;
    const uint walk = (flags >> 8u) & 0xffu;
    uint2 tile;
    if (walk == 0u) {
        tile = tgpig;
        if (tile.x >= col_tiles || tile.y >= row_tiles) {
            return;
        }
    } else {
        const uint at = tgpig.y * walk + tgpig.x;
        if (at >= col_tiles * row_tiles) {
            return;
        }
        tile = mxu_walk_2d(at, col_tiles, row_tiles, walk);
    }
    const uint row_base = tile.y * 128u + uint(sg) * 32u;
    const uint n_block = col_blk_off + tile.x;

    mxu_q4g64_sg_32x32_dma<ZP, EPI>(
        codes, x_scales, w_packed, w_meta, out_raw, out_signs, out_bias, nullptr,
        rows, out_features, in_features, storage_rows, out_stride, k_groups_total, flags,
        row_base, n_block, lane);
}

/// Wide DMA tile `BM = 64, BN = 64` (`2x2` simdgroups = `128` threads, `32x32x32` hardware
/// `left_tensor` DMA, `0 B` SRAM -> full 24-warp occupancy) over `Q4G64` MXU weights.
template <bool ZP, uint EPI>
kernel void q4_matmul_w4a8_mxu_m64n128_impl(device const char* codes [[buffer(0)]],
                                            device const float2* x_scales [[buffer(1)]],
                                            device const uint4* w_packed [[buffer(2)]],
                                            device const uint4* w_meta [[buffer(3)]],
                                            device void* out_raw [[buffer(4)]],
                                            device const uint* out_signs [[buffer(5)]],
                                            device const ushort* out_bias [[buffer(6)]],
                                            constant uint4& dims [[buffer(7)]],
                                            constant uint4& opts [[buffer(8)]],
                                            uint2 tgpig [[threadgroup_position_in_grid]],
                                            ushort sg [[simdgroup_index_in_threadgroup]],
                                            ushort lane [[thread_index_in_simdgroup]]) {
    const uint rows = dims.x;
    const uint out_features = dims.y;
    const uint in_features = dims.z;
    const uint storage_rows = dims.w;
    const uint out_stride = opts.x;
    const uint k_groups_total = opts.y;
    const uint flags = opts.z;
    const uint col_blk_off = opts.w;

    const bool bm32_bn128 = (flags & 4u) != 0u;
    const uint col_tiles = bm32_bn128 ? ((out_features + 127u) >> 7u) : ((out_features + 63u) >> 6u);
    const uint row_tiles = bm32_bn128 ? ((rows + 31u) >> 5u) : ((rows + 63u) >> 6u);
    const uint walk = (flags >> 8u) & 0xffu;
    uint2 tile;
    if (walk == 0u) {
        tile = tgpig;
        if (tile.x >= col_tiles || tile.y >= row_tiles) {
            return;
        }
    } else {
        const uint at = tgpig.y * walk + tgpig.x;
        if (at >= col_tiles * row_tiles) {
            return;
        }
        tile = mxu_walk_2d(at, col_tiles, row_tiles, walk);
    }
    const uint row_base = bm32_bn128 ? (tile.y * 32u) : (tile.y * 64u + (uint(sg >> 1u) * 32u));
    const uint n_block = bm32_bn128 ? (col_blk_off + tile.x * 4u + uint(sg)) : (col_blk_off + tile.x * 2u + uint(sg & 1u));

    mxu_q4g64_sg_32x32_dma<ZP, EPI>(
        codes, x_scales, w_packed, w_meta, out_raw, out_signs, out_bias, nullptr,
        rows, out_features, in_features, storage_rows, out_stride, k_groups_total, flags,
        row_base, n_block, lane);
}

/// Low-VGPR (`cf[16]`, `0 B` SRAM) DMA tile `BM = 32, BN = 64` (`2x2` simdgroups of `16x32`
/// = `128` threads) over `Q4G64` MXU weights, doubling grid parallelism on narrow-N / deep-K
/// shapes (`5120x17408`) and halving row-tail padding on unaligned `rows % 64 in 1..=32`.
template <bool ZP, uint EPI>
kernel void q4_matmul_w4a8_mxu_m32n64_impl(device const char* codes [[buffer(0)]],
                                           device const float2* x_scales [[buffer(1)]],
                                           device const uint4* w_packed [[buffer(2)]],
                                           device const uint4* w_meta [[buffer(3)]],
                                           device void* out_raw [[buffer(4)]],
                                           device const uint* out_signs [[buffer(5)]],
                                           device const ushort* out_bias [[buffer(6)]],
                                           constant uint4& dims [[buffer(7)]],
                                           constant uint4& opts [[buffer(8)]],
                                           uint2 tgpig [[threadgroup_position_in_grid]],
                                           ushort sg [[simdgroup_index_in_threadgroup]],
                                           ushort lane [[thread_index_in_simdgroup]]) {
    const uint rows = dims.x;
    const uint out_features = dims.y;
    const uint in_features = dims.z;
    const uint storage_rows = dims.w;
    const uint out_stride = opts.x;
    const uint k_groups_total = opts.y;
    const uint flags = opts.z;
    const uint col_blk_off = opts.w;

    const uint col_tiles = (out_features + 63u) >> 6u;
    const uint row_tiles = (rows + 31u) >> 5u;
    const uint walk = (flags >> 8u) & 0xffu;
    uint2 tile;
    if (walk == 0u) {
        tile = tgpig;
        if (tile.x >= col_tiles || tile.y >= row_tiles) {
            return;
        }
    } else {
        const uint at = tgpig.y * walk + tgpig.x;
        if (at >= col_tiles * row_tiles) {
            return;
        }
        tile = mxu_walk_2d(at, col_tiles, row_tiles, walk);
    }
    const uint row_base = tile.y * 32u + (uint(sg >> 1u) * 16u);
    const uint n_block = col_blk_off + tile.x * 2u + uint(sg & 1u);
    const uint col_base = n_block * 32u;
    if (row_base >= rows || col_base >= out_features) {
        return;
    }

    float cf0[MXU_ELEMS];
    mxu_q4g64_sg_16x32_splitk<1u, ZP>(
        codes, x_scales, w_packed, w_meta,
        rows, in_features, storage_rows, k_groups_total,
        row_base, n_block, 0u, (flags & 8u) != 0u, lane, cf0);

    const short2 coord = mxu_coord(lane);
    mxu_write_frag16_reg<EPI>(
        cf0, row_base, col_base, rows, out_features, out_stride, flags,
        uint(coord.x >> 2), uint(coord.y), lane, out_signs, out_bias, out_raw);
}

/// Small-M verify tile `BM = 32, BN = 32, SK = 2` (`2x1x2` simdgroups = `128` threads,
/// single 16-row fragment per simdgroup, intra-threadgroup 2-way split-K).
/// Dispatched as `(ceil_div(out_features, 32), ceil_div(rows, 32), 128)`.
template <bool ZP, uint EPI>
kernel void q4_matmul_w4a8_mxu_m32_impl(device const char* codes [[buffer(0)]],
                                        device const float2* x_scales [[buffer(1)]],
                                        device const uint4* w_packed [[buffer(2)]],
                                        device const uint4* w_meta [[buffer(3)]],
                                        device void* out_raw [[buffer(4)]],
                                        device const uint* out_signs [[buffer(5)]],
                                        device const ushort* out_bias [[buffer(6)]],
                                        constant uint4& dims [[buffer(7)]],
                                        constant uint4& opts [[buffer(8)]],
                                        uint2 tgpig [[threadgroup_position_in_grid]],
                                        ushort sg [[simdgroup_index_in_threadgroup]],
                                        ushort lane [[thread_index_in_simdgroup]]) {
    const uint rows = dims.x;
    const uint out_features = dims.y;
    const uint in_features = dims.z;
    const uint storage_rows = dims.w;
    const uint out_stride = opts.x;
    const uint k_groups_total = opts.y;
    const uint flags = opts.z;
    const uint n_block = opts.w + tgpig.x;
    const uint col_base = n_block * 32u;
    const uint m_sg = uint(sg >> 1u); // 0..1
    const uint k_sg = uint(sg & 1u);  // 0..1
    const uint row_base = tgpig.y * 32u + m_sg * 16u;
    if (tgpig.y * 32u >= rows || col_base >= out_features) {
        return;
    }

    threadgroup float4 shared_cf[2 * 4 * 32]; // 4 KiB -> full 24-warp occupancy
    float cf0[MXU_ELEMS];
    if (row_base < rows) {
        mxu_q4g64_sg_16x32_splitk<2u, ZP>(
            codes, x_scales, w_packed, w_meta,
            rows, in_features, storage_rows, k_groups_total,
            row_base, n_block, k_sg, (flags & 8u) != 0u, lane, cf0);
    } else {
        #pragma unroll
        for (int e = 0; e < MXU_ELEMS; ++e) {
            cf0[e] = 0.0f;
        }
    }

    if (k_sg == 1u) {
        const uint base = m_sg * 128u + uint(lane);
        shared_cf[base +  0u] = float4(cf0[0],  cf0[1],  cf0[2],  cf0[3]);
        shared_cf[base + 32u] = float4(cf0[4],  cf0[5],  cf0[6],  cf0[7]);
        shared_cf[base + 64u] = float4(cf0[8],  cf0[9],  cf0[10], cf0[11]);
        shared_cf[base + 96u] = float4(cf0[12], cf0[13], cf0[14], cf0[15]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (k_sg == 0u && row_base < rows) {
        const uint base = m_sg * 128u + uint(lane);
        const float4 p0 = shared_cf[base +  0u];
        const float4 p1 = shared_cf[base + 32u];
        const float4 p2 = shared_cf[base + 64u];
        const float4 p3 = shared_cf[base + 96u];
        cf0[0]  += p0.x; cf0[1]  += p0.y; cf0[2]  += p0.z; cf0[3]  += p0.w;
        cf0[4]  += p1.x; cf0[5]  += p1.y; cf0[6]  += p1.z; cf0[7]  += p1.w;
        cf0[8]  += p2.x; cf0[9]  += p2.y; cf0[10] += p2.z; cf0[11] += p2.w;
        cf0[12] += p3.x; cf0[13] += p3.y; cf0[14] += p3.z; cf0[15] += p3.w;

        const short2 coord = mxu_coord(lane);
        mxu_write_frag16_reg<EPI>(
            cf0, row_base, col_base, rows, out_features, out_stride, flags,
            uint(coord.x >> 2), uint(coord.y), lane, out_signs, out_bias, out_raw);
    }
}

/// Single-barrier, 4-warp parallel coalesced Split-K reduction (`threadgroup float4 shared_tile[4][128]`,
/// `8.0 KiB` SRAM, bank-conflict-free `c ^ (r & 7)` swizzle) for `BM = 16, BN = 32, SK = 4`:
/// - `cf0[0..15]` dies BEFORE the single barrier (zero live accumulator VGPRs across the barrier).
/// - All `128` threads (`16` rows × `8` `float4` cols) reduce in parallel, run 3-shuffle
///   `mxu_fwht32_vec4`, and write 128-byte coalesced cache lines per row.
template <uint EPI>
static inline void mxu_reduce_write_m16_sk4(const thread float* cf0,
                                            threadgroup float4 (*shared_tile)[128],
                                            uint row_base,
                                            uint col_base,
                                            uint rows,
                                            uint out_features,
                                            uint out_stride,
                                            uint flags,
                                            ushort sg,
                                            ushort lane,
                                            device const uint* out_signs,
                                            device const ushort* out_bias,
                                            device void* out_raw) {
    constexpr bool DO_FWHT = (EPI == EPI_FWHT32_F32 || EPI == EPI_FWHT32_BF16 || EPI == EPI_FWHT32_ADD_F32);
    const bool has_bias = (flags & 1u) != 0u;
    const short2 coord = mxu_coord(lane);
    const uint cx = uint(coord.x >> 2);
    const uint cy = uint(coord.y);

    shared_tile[sg][cy * 8u + (cx ^ cy)]              = float4(cf0[0],  cf0[1],  cf0[2],  cf0[3]);
    shared_tile[sg][cy * 8u + ((4u + cx) ^ cy)]       = float4(cf0[8],  cf0[9],  cf0[10], cf0[11]);
    shared_tile[sg][(8u + cy) * 8u + (cx ^ cy)]       = float4(cf0[4],  cf0[5],  cf0[6],  cf0[7]);
    shared_tile[sg][(8u + cy) * 8u + ((4u + cx) ^ cy)] = float4(cf0[12], cf0[13], cf0[14], cf0[15]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint r = uint(sg) * 4u + uint(lane >> 3u);
    const uint l_col4 = uint(lane & 7u);
    const uint idx = r * 8u + (l_col4 ^ (r & 7u));
    float4 sum = (shared_tile[0][idx] + shared_tile[1][idx])
               + (shared_tile[2][idx] + shared_tile[3][idx]);
    if constexpr (DO_FWHT) {
        const uint sw = out_signs[col_base >> 5u];
        sum = mxu_fwht32_vec4(sum, lane, mxu_sign4_from_word(sw, ushort(l_col4 * 4u)));
    }
    const uint m = row_base + r;
    if (m < rows) {
        mxu_store_quad(EPI, sum, m, col_base + l_col4 * 4u, out_features, out_stride, has_bias, out_bias, out_raw);
    }
}

/// High-occupancy (`8.0 KiB` SRAM -> `3..4` TGs/core = `24` warps/core = 100% Apple10 occupancy!)
/// coalesced Split-K reduction for `BM = 16, BN = 32, SK = 8` (`256` threads):
/// - `1` single barrier when `rows <= 8` (e.g. Weaver `rows = 4`!), `3` barriers when `rows > 8`.
/// - `64` threads (`8` contiguous `float4` lanes/row) emit 128-byte coalesced row stores.
template <uint EPI>
static inline void mxu_reduce_write_m16_sk8(const thread float* cf0,
                                            threadgroup float4 (*shared_half)[64],
                                            uint row_base,
                                            uint col_base,
                                            uint rows,
                                            uint out_features,
                                            uint out_stride,
                                            uint flags,
                                            ushort sg,
                                            ushort lane,
                                            device const uint* out_signs,
                                            device const ushort* out_bias,
                                            device void* out_raw) {
    constexpr bool DO_FWHT = (EPI == EPI_FWHT32_F32 || EPI == EPI_FWHT32_BF16 || EPI == EPI_FWHT32_ADD_F32);
    const bool has_bias = (flags & 1u) != 0u;
    const short2 coord = mxu_coord(lane);
    const uint cx = uint(coord.x >> 2);
    const uint cy = uint(coord.y);
    const uint r = uint(sg) * 4u + uint(lane >> 3u);
    const uint l_col4 = uint(lane & 7u);
    float4 sign4 = float4(0.0f);
    if constexpr (DO_FWHT) {
        if (sg < 2u) {
            sign4 = mxu_sign4_from_word(out_signs[col_base >> 5u], ushort(l_col4 * 4u));
        }
    }

    shared_half[sg][cy * 8u + (cx ^ cy)]        = float4(cf0[0], cf0[1], cf0[2], cf0[3]);
    shared_half[sg][cy * 8u + ((4u + cx) ^ cy)] = float4(cf0[8], cf0[9], cf0[10], cf0[11]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < 2u) {
        const uint idx = r * 8u + (l_col4 ^ r);
        float4 sum = ((shared_half[0][idx] + shared_half[1][idx])
                    + (shared_half[2][idx] + shared_half[3][idx]))
                   + ((shared_half[4][idx] + shared_half[5][idx])
                    + (shared_half[6][idx] + shared_half[7][idx]));
        if constexpr (DO_FWHT) {
            sum = mxu_fwht32_vec4(sum, lane, sign4);
        }
        const uint m0 = row_base + r;
        if (m0 < rows) {
            mxu_store_quad(EPI, sum, m0, col_base + l_col4 * 4u, out_features, out_stride, has_bias, out_bias, out_raw);
        }
    }

    if (row_base + 8u < rows) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        shared_half[sg][cy * 8u + (cx ^ cy)]        = float4(cf0[4],  cf0[5],  cf0[6],  cf0[7]);
        shared_half[sg][cy * 8u + ((4u + cx) ^ cy)] = float4(cf0[12], cf0[13], cf0[14], cf0[15]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg < 2u) {
            const uint idx = r * 8u + (l_col4 ^ r);
            float4 sum = ((shared_half[0][idx] + shared_half[1][idx])
                        + (shared_half[2][idx] + shared_half[3][idx]))
                       + ((shared_half[4][idx] + shared_half[5][idx])
                        + (shared_half[6][idx] + shared_half[7][idx]));
            if constexpr (DO_FWHT) {
                sum = mxu_fwht32_vec4(sum, lane, sign4);
            }
            const uint m1 = row_base + 8u + r;
            if (m1 < rows) {
                mxu_store_quad(EPI, sum, m1, col_base + l_col4 * 4u, out_features, out_stride, has_bias, out_bias, out_raw);
            }
        }
    }
}

/// Skinny/Verify tile `BM = 16, BN = 32, SK = 4` (`1x1x4` simdgroups = `128` threads,
/// `8.0 KiB` SRAM, 1-barrier 4-warp coalesced reduction).
/// Dispatched as `(ceil_div(out_features, 32), ceil_div(rows, 16), 128)`.
template <bool ZP, uint EPI>
kernel void q4_matmul_w4a8_mxu_m16_impl(device const char* codes [[buffer(0)]],
                                        device const float2* x_scales [[buffer(1)]],
                                        device const uint4* w_packed [[buffer(2)]],
                                        device const uint4* w_meta [[buffer(3)]],
                                        device void* out_raw [[buffer(4)]],
                                        device const uint* out_signs [[buffer(5)]],
                                        device const ushort* out_bias [[buffer(6)]],
                                        constant uint4& dims [[buffer(7)]],
                                        constant uint4& opts [[buffer(8)]],
                                        uint2 tgpig [[threadgroup_position_in_grid]],
                                        ushort sg [[simdgroup_index_in_threadgroup]],
                                        ushort lane [[thread_index_in_simdgroup]]) {
    const uint rows = dims.x;
    const uint out_features = dims.y;
    const uint in_features = dims.z;
    const uint storage_rows = dims.w;
    const uint out_stride = opts.x;
    const uint k_groups_total = opts.y;
    const uint flags = opts.z;
    const uint n_block = opts.w + tgpig.x;
    const uint col_base = n_block * 32u;
    const uint row_base = tgpig.y * 16u;
    if (row_base >= rows || col_base >= out_features) {
        return;
    }

    threadgroup float4 shared_tile[4][128];
    float cf0[MXU_ELEMS];
    mxu_q4g64_sg_16x32_splitk<4u, ZP>(
        codes, x_scales, w_packed, w_meta,
        rows, in_features, storage_rows, k_groups_total,
        row_base, n_block, uint(sg), (flags & 8u) != 0u, lane, cf0);

    mxu_reduce_write_m16_sk4<EPI>(
        cf0, shared_tile, row_base, col_base, rows, out_features, out_stride, flags,
        sg, lane, out_signs, out_bias, out_raw);
}

/// Deep-K / high-MLP verify tile `BM = 16, BN = 32, SK = 8` (`1x1x8` simdgroups = `256` threads,
/// `8.0 KiB` SRAM -> `3` TGs/core = `24` warps/core), doubling memory-level parallelism at `rows <= 16`.
/// Dispatched as `(ceil_div(out_features, 32), ceil_div(rows, 16), 256)`.
template <bool ZP, uint EPI>
kernel void q4_matmul_w4a8_mxu_m16_sk8_impl(device const char* codes [[buffer(0)]],
                                            device const float2* x_scales [[buffer(1)]],
                                            device const uint4* w_packed [[buffer(2)]],
                                            device const uint4* w_meta [[buffer(3)]],
                                            device void* out_raw [[buffer(4)]],
                                            device const uint* out_signs [[buffer(5)]],
                                            device const ushort* out_bias [[buffer(6)]],
                                            constant uint4& dims [[buffer(7)]],
                                            constant uint4& opts [[buffer(8)]],
                                            uint2 tgpig [[threadgroup_position_in_grid]],
                                            ushort sg [[simdgroup_index_in_threadgroup]],
                                            ushort lane [[thread_index_in_simdgroup]]) {
    const uint rows = dims.x;
    const uint out_features = dims.y;
    const uint in_features = dims.z;
    const uint storage_rows = dims.w;
    const uint out_stride = opts.x;
    const uint k_groups_total = opts.y;
    const uint flags = opts.z;
    const uint n_block = opts.w + tgpig.x;
    const uint col_base = n_block * 32u;
    const uint row_base = tgpig.y * 16u;
    if (row_base >= rows || col_base >= out_features) {
        return;
    }

    threadgroup float4 shared_half[8][64];
    float cf0[MXU_ELEMS];
    mxu_q4g64_sg_16x32_splitk<8u, ZP>(
        codes, x_scales, w_packed, w_meta,
        rows, in_features, storage_rows, k_groups_total,
        row_base, n_block, uint(sg), (flags & 8u) != 0u, lane, cf0);

    mxu_reduce_write_m16_sk8<EPI>(
        cf0, shared_half, row_base, col_base, rows, out_features, out_stride, flags,
        sg, lane, out_signs, out_bias, out_raw);
}

/// Fused 1-pass `Q4G64` MXU W4A8 `gate + up + SwiGLU -> i8_g64` verify kernel (`BM = 16, BN = 64`,
/// `SK = 4`, `128` threads = `4` warps/TG, `8.0 KiB` TG SRAM -> `4` TGs/core = `160` TGs/wave).
///
/// Each threadgroup owns one exact `64`-column quantization group (`g_out = tgpig.x`, covering
/// `gate` blocks `[2*g_out, 2*g_out + 1]` and `up` blocks `[inter_blocks + 2*g_out, + 1]` in the
/// concatenated `gate_up` MXU weight), computes `silu(gate) * up` in FP32 directly from reduced
/// split-K accumulators, and quantizes directly into `(out_codes, out_scales)` via
/// `mxu_quantize_g64_sub16` — eliminating the intermediate `BF16` `gate_up` round-trip and the
/// separate `swiglu_concat_bf16_to_i8_g64` launch (`64` fewer dispatches/barriers per verify step).
///
/// Dispatched as `(intermediate / 64, ceil_div(rows, 16), 128)`.
kernel void q4_matmul_w4a8_mxu_gate_up_swiglu_i8_m16_sk4(
    device const char* codes [[buffer(0)]],
    device const float2* x_scales [[buffer(1)]],
    device const uint4* w_packed [[buffer(2)]],
    device const uint4* w_meta [[buffer(3)]],
    device char* out_codes [[buffer(4)]],
    device float2* out_scales [[buffer(5)]],
    constant uint4& dims [[buffer(6)]], // (rows, intermediate, in_features, storage_rows)
    constant uint4& opts [[buffer(7)]], // (k_groups_total, flags, 0, 0)
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
    const uint rows = dims.x;
    const uint intermediate = dims.y;
    const uint in_features = dims.z;
    const uint storage_rows = dims.w;
    const uint k_groups_total = opts.x;
    const uint flags = opts.y;
    const bool spread_k = (flags & 8u) != 0u;

    const uint g_out = tgpig.x;
    const uint row_base = tgpig.y * 16u;
    if (row_base >= rows || g_out * 64u >= intermediate) {
        return;
    }

    const uint inter_blocks = intermediate >> 5u;
    const short2 coord = mxu_coord(lane);
    const uint cx = uint(coord.x >> 2);
    const uint cy = uint(coord.y);

    threadgroup float4 shared_tile[4][128]; // 8.0 KiB, reused across 4 sub-passes
    float4 swiglu_lo[2];
    float4 swiglu_hi[2];
    const uint out_r0 = uint(sg) * 4u + uint(lane >> 4u);
    const uint out_r1 = out_r0 + 2u;
    const uint sub16 = uint(lane & 15u);
    const uint half_c = sub16 & 7u;

    #pragma unroll
    for (uint h = 0u; h < 2u; ++h) {
        const uint gate_blk = g_out * 2u + h;
        const uint up_blk = inter_blocks + gate_blk;

        float cf_g[MXU_ELEMS];
        mxu_q4g64_sg_16x32_splitk<4u, false>(
            codes, x_scales, w_packed, w_meta,
            rows, in_features, storage_rows, k_groups_total,
            row_base, gate_blk, uint(sg), spread_k, lane, cf_g);

        shared_tile[sg][cy * 8u + (cx ^ cy)]              = float4(cf_g[0],  cf_g[1],  cf_g[2],  cf_g[3]);
        shared_tile[sg][cy * 8u + ((4u + cx) ^ cy)]       = float4(cf_g[8],  cf_g[9],  cf_g[10], cf_g[11]);
        shared_tile[sg][(8u + cy) * 8u + (cx ^ cy)]       = float4(cf_g[4],  cf_g[5],  cf_g[6],  cf_g[7]);
        shared_tile[sg][(8u + cy) * 8u + ((4u + cx) ^ cy)] = float4(cf_g[12], cf_g[13], cf_g[14], cf_g[15]);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float4 g0 = float4(0.0f);
        float4 g1 = float4(0.0f);
        if ((sub16 >> 3u) == h) {
            const uint idx0 = out_r0 * 8u + (half_c ^ (out_r0 & 7u));
            const uint idx1 = out_r1 * 8u + (half_c ^ (out_r1 & 7u));
            g0 = (shared_tile[0][idx0] + shared_tile[1][idx0])
               + (shared_tile[2][idx0] + shared_tile[3][idx0]);
            g1 = (shared_tile[0][idx1] + shared_tile[1][idx1])
               + (shared_tile[2][idx1] + shared_tile[3][idx1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float cf_u[MXU_ELEMS];
        mxu_q4g64_sg_16x32_splitk<4u, false>(
            codes, x_scales, w_packed, w_meta,
            rows, in_features, storage_rows, k_groups_total,
            row_base, up_blk, uint(sg), spread_k, lane, cf_u);

        shared_tile[sg][cy * 8u + (cx ^ cy)]              = float4(cf_u[0],  cf_u[1],  cf_u[2],  cf_u[3]);
        shared_tile[sg][cy * 8u + ((4u + cx) ^ cy)]       = float4(cf_u[8],  cf_u[9],  cf_u[10], cf_u[11]);
        shared_tile[sg][(8u + cy) * 8u + (cx ^ cy)]       = float4(cf_u[4],  cf_u[5],  cf_u[6],  cf_u[7]);
        shared_tile[sg][(8u + cy) * 8u + ((4u + cx) ^ cy)] = float4(cf_u[12], cf_u[13], cf_u[14], cf_u[15]);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if ((sub16 >> 3u) == h) {
            const uint idx0 = out_r0 * 8u + (half_c ^ (out_r0 & 7u));
            const uint idx1 = out_r1 * 8u + (half_c ^ (out_r1 & 7u));
            const float4 u0 = (shared_tile[0][idx0] + shared_tile[1][idx0])
                            + (shared_tile[2][idx0] + shared_tile[3][idx0]);
            const float4 u1 = (shared_tile[0][idx1] + shared_tile[1][idx1])
                            + (shared_tile[2][idx1] + shared_tile[3][idx1]);
            swiglu_lo[h] = (g0 / (1.0f + fast::exp(-g0))) * u0;
            swiglu_hi[h] = (g1 / (1.0f + fast::exp(-g1))) * u1;
        }
        if (h == 0u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const float4 xv0 = (sub16 < 8u) ? swiglu_lo[0] : swiglu_lo[1];
    const float4 xv1 = (sub16 < 8u) ? swiglu_hi[0] : swiglu_hi[1];
    const uint m0 = row_base + out_r0;
    if (m0 < rows) {
        mxu_quantize_g64_sub16(xv0, m0, intermediate, storage_rows, g_out, sub16, out_codes, out_scales);
    }
    const uint m1 = row_base + out_r1;
    if (m1 < rows) {
        mxu_quantize_g64_sub16(xv1, m1, intermediate, storage_rows, g_out, sub16, out_codes, out_scales);
    }
}

/// Single-row (`M = 1` or small `rows` loop) `Q4G64` GEMV over MXU-repacked weights
/// (`8` simdgroups = `256` threads per `32`-output-row block, intra-TG `SK = 8`).
/// Supports both `ScaleBias` (`(flags & 2u) == 0u`) and `ZeroPoint` (`(flags & 2u) != 0u`).
/// Dispatched as `(ceil_div(out_features, 32), rows, 256)`.
template <uint EPI>
kernel void q4_gemv_mxu_hw_g64_impl(device const float* x [[buffer(0)]],
                                    device const uint4* w_packed [[buffer(1)]],
                                    device const uint* w_meta [[buffer(2)]],
                                    device void* out_raw [[buffer(3)]],
                                    device const uint* out_signs [[buffer(4)]],
                                    device const ushort* out_bias [[buffer(5)]],
                                    constant uint4& dims [[buffer(6)]], // (rows, out_features, in_features, out_stride)
                                    constant uint4& opts [[buffer(7)]], // (k_groups_total, flags, col_blk_off, 0)
                                    device const uint* in_signs [[buffer(8)]],
                                    uint2 tgpig [[threadgroup_position_in_grid]],
                                    ushort sg [[simdgroup_index_in_threadgroup]],
                                    ushort lane [[thread_index_in_simdgroup]]) {
    (void)out_signs;
    (void)in_signs;
    const uint rows = dims.x;
    const uint out_features = dims.y;
    const uint in_features = dims.z;
    const uint out_stride = (dims.w != 0u) ? dims.w : out_features;
    const uint k_groups = in_features >> 6u;
    const uint k_groups_total = (opts.x != 0u) ? opts.x : k_groups;
    const uint flags = opts.y;
    const bool zero_point = (flags & 2u) != 0u;

    const uint n_block = opts.z + (tgpig.x >> 1u);
    const uint sub_half = tgpig.x & 1u;
    const uint row = tgpig.y;
    const uint min_col = n_block * 32u + sub_half * 4u;
    if (row >= rows || min_col >= out_features) {
        return;
    }
    const uint half_id = uint(lane >> 4u);
    const ushort w_lane = ushort(sub_half * 16u + uint(lane & 15u));
    const short2 coord = mxu_coord(w_lane);
    const uint cx = uint(coord.x >> 2);
    const uint cy = uint(coord.y);
    const uint cy_local = cy & 3u;
    const bool is_odd = (cx & 1u) != 0u;

    device const float* x_row = x + ulong(row) * ulong(in_features);
    device const uint4* w_blk = w_packed + ulong(n_block) * ulong(k_groups_total) * 64ul + ulong(w_lane);
    device const uint* m_blk = w_meta + ulong(n_block) * ulong(k_groups_total) * 32ul;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (uint g = uint(sg) * 2u + half_id; g < k_groups; g += 16u) {
        const uint4 w_lo = w_blk[ulong(g) * 64ul];
        const uint4 w_hi = w_blk[ulong(g) * 64ul + 32ul];
        device const float* xp = x_row + ulong(g * 64u + (cx >> 1u) * 8u);
        const float4 v00 = *reinterpret_cast<device const float4*>(xp + 0u);
        const float4 v01 = *reinterpret_cast<device const float4*>(xp + 4u);
        const float4 v10 = *reinterpret_cast<device const float4*>(xp + 16u);
        const float4 v11 = *reinterpret_cast<device const float4*>(xp + 20u);
        const float4 v20 = *reinterpret_cast<device const float4*>(xp + 32u);
        const float4 v21 = *reinterpret_cast<device const float4*>(xp + 36u);
        const float4 v30 = *reinterpret_cast<device const float4*>(xp + 48u);
        const float4 v31 = *reinterpret_cast<device const float4*>(xp + 52u);
        const float4 xe0 = is_odd ? float4(v00.y, v00.w, v01.y, v01.w) : float4(v00.x, v00.z, v01.x, v01.z);
        const float4 xo0 = is_odd ? float4(v10.y, v10.w, v11.y, v11.w) : float4(v10.x, v10.z, v11.x, v11.z);
        const float4 xe1 = is_odd ? float4(v20.y, v20.w, v21.y, v21.w) : float4(v20.x, v20.z, v21.x, v21.z);
        const float4 xo1 = is_odd ? float4(v30.y, v30.w, v31.y, v31.w) : float4(v30.x, v30.z, v31.x, v31.z);
        const float4 sx4 = (xe0 + xo0) + (xe1 + xo1);
        const float x_sum = (sx4.x + sx4.y) + (sx4.z + sx4.w);

        device const uint* m_g = m_blk + ulong(g) * 32ul;
        const float d0 = dot(float4(as_type<uchar4>(w_lo.x & 0x0f0f0f0fu)), xe0)
                       + dot(float4(as_type<uchar4>((w_lo.x >> 4u) & 0x0f0f0f0fu)), xo0)
                       + dot(float4(as_type<uchar4>(w_hi.x & 0x0f0f0f0fu)), xe1)
                       + dot(float4(as_type<uchar4>((w_hi.x >> 4u) & 0x0f0f0f0fu)), xo1);
        const float d1 = dot(float4(as_type<uchar4>(w_lo.y & 0x0f0f0f0fu)), xe0)
                       + dot(float4(as_type<uchar4>((w_lo.y >> 4u) & 0x0f0f0f0fu)), xo0)
                       + dot(float4(as_type<uchar4>(w_hi.y & 0x0f0f0f0fu)), xe1)
                       + dot(float4(as_type<uchar4>((w_hi.y >> 4u) & 0x0f0f0f0fu)), xo1);
        const float d2 = dot(float4(as_type<uchar4>(w_lo.z & 0x0f0f0f0fu)), xe0)
                       + dot(float4(as_type<uchar4>((w_lo.z >> 4u) & 0x0f0f0f0fu)), xo0)
                       + dot(float4(as_type<uchar4>(w_hi.z & 0x0f0f0f0fu)), xe1)
                       + dot(float4(as_type<uchar4>((w_hi.z >> 4u) & 0x0f0f0f0fu)), xo1);
        const float d3 = dot(float4(as_type<uchar4>(w_lo.w & 0x0f0f0f0fu)), xe0)
                       + dot(float4(as_type<uchar4>((w_lo.w >> 4u) & 0x0f0f0f0fu)), xo0)
                       + dot(float4(as_type<uchar4>(w_hi.w & 0x0f0f0f0fu)), xe1)
                       + dot(float4(as_type<uchar4>((w_hi.w >> 4u) & 0x0f0f0f0fu)), xo1);
        if (zero_point) {
            const uint sc_lo = m_g[cy];
            const uint sc_hi = m_g[cy + 8u];
            const uchar4 zp4 = as_type<uchar4>(m_g[16u + cy]);
            acc0 = fma(as_type<float>(sc_lo << 16u), d0 - float(128u - uint(zp4.x)) * x_sum, acc0);
            acc1 = fma(as_type<float>(sc_hi << 16u), d1 - float(128u - uint(zp4.y)) * x_sum, acc1);
            acc2 = fma(as_type<float>(sc_lo & 0xffff0000u), d2 - float(128u - uint(zp4.z)) * x_sum, acc2);
            acc3 = fma(as_type<float>(sc_hi & 0xffff0000u), d3 - float(128u - uint(zp4.w)) * x_sum, acc3);
        } else {
            const uint sb0 = m_g[cy], sb1 = m_g[cy + 8u], sb2 = m_g[cy + 16u], sb3 = m_g[cy + 24u];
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
        if (col < out_features) {
            float val = ((shared_sum[0u * 16u + lane] + shared_sum[1u * 16u + lane])
                       + (shared_sum[2u * 16u + lane] + shared_sum[3u * 16u + lane]))
                      + ((shared_sum[4u * 16u + lane] + shared_sum[5u * 16u + lane])
                       + (shared_sum[6u * 16u + lane] + shared_sum[7u * 16u + lane]));
            if ((flags & 1u) != 0u) {
                val += mxu_bf16_to_f32(out_bias[col]);
            }
            const ulong dst_idx = ulong(row) * ulong(out_stride) + ulong(col);
            if constexpr (EPI == EPI_BF16) {
                static_cast<device bfloat*>(out_raw)[dst_idx] = bfloat(val);
            } else if constexpr (EPI == EPI_ADD_F32) {
                static_cast<device float*>(out_raw)[dst_idx] += val;
            } else {
                static_cast<device float*>(out_raw)[dst_idx] = val;
            }
        }
    }
}

template <uint EPI>
kernel void q4_gemv_mxu_g64_impl(device const float* x [[buffer(0)]],
                                 device const uint4* w_packed [[buffer(1)]],
                                 device const uint* w_meta [[buffer(2)]],
                                 device void* out_raw [[buffer(3)]],
                                 device const uint* out_signs [[buffer(4)]],
                                 device const ushort* out_bias [[buffer(5)]],
                                 constant uint4& dims [[buffer(6)]], // (rows, out_features, in_features, out_stride)
                                 constant uint4& opts [[buffer(7)]], // (k_groups_total, flags, col_blk_off, 0)
                                 device const uint* in_signs [[buffer(8)]],
                                 uint2 tgpig [[threadgroup_position_in_grid]],
                                 ushort sg [[simdgroup_index_in_threadgroup]],
                                 ushort lane [[thread_index_in_simdgroup]]) {
    (void)in_signs;
    const uint rows = dims.x;
    const uint out_features = dims.y;
    const uint in_features = dims.z;
    const uint out_stride = (dims.w != 0u) ? dims.w : out_features;
    const uint k_groups = in_features >> 6u;
    const uint k_groups_total = (opts.x != 0u) ? opts.x : k_groups;
    const uint flags = opts.y;
    const bool zero_point = (flags & 2u) != 0u;
    constexpr bool DO_FWHT = (EPI == EPI_FWHT32_F32 || EPI == EPI_FWHT32_BF16 || EPI == EPI_FWHT32_ADD_F32);
    threadgroup float shared_sum[8 * 32];

    const uint n_block = opts.z + tgpig.x;
    const uint row = tgpig.y;
    const uint col_base = n_block * 32u;
    if (row >= rows || col_base >= out_features) {
        return;
    }

    const short2 coord = mxu_coord(lane);
    const uint cx = uint(coord.x >> 2);
    const uint cy = uint(coord.y);

    device const float* x_row = x + ulong(row) * ulong(in_features);
    device const uint4* w_blk = w_packed + ulong(n_block) * ulong(k_groups_total) * 64ul + ulong(lane);
    device const uint* m_blk = w_meta + ulong(n_block) * ulong(k_groups_total) * 32ul;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint g = uint(sg); g < k_groups; g += 8u) {
        const uint4 w_lo = w_blk[ulong(g) * 64ul];
        const uint4 w_hi = w_blk[ulong(g) * 64ul + 32ul];
        const ulong base_t = ulong(g * 64u + (cx >> 1u) * 8u);
        const bool is_odd = (cx & 1u) != 0u;
        float4 xt[4];
        #pragma unroll
        for (uint t = 0u; t < 4u; ++t) {
            device const float* xp = x_row + base_t + ulong(t * 16u);
            const float4 v0 = *reinterpret_cast<device const float4*>(xp + 0u);
            const float4 v1 = *reinterpret_cast<device const float4*>(xp + 4u);
            xt[t] = is_odd ? float4(v0.y, v0.w, v1.y, v1.w) : float4(v0.x, v0.z, v1.x, v1.z);
        }
        const float x_sum = ((xt[0].x + xt[0].y) + (xt[0].z + xt[0].w))
                          + ((xt[1].x + xt[1].y) + (xt[1].z + xt[1].w))
                          + ((xt[2].x + xt[2].y) + (xt[2].z + xt[2].w))
                          + ((xt[3].x + xt[3].y) + (xt[3].z + xt[3].w));

        const float4 xe0 = xt[0];
        const float4 xo0 = xt[1];
        const float4 xe1 = xt[2];
        const float4 xo1 = xt[3];

        device const uint* m_g = m_blk + ulong(g) * 32ul;
        if (zero_point) {
            const uint sc_lo = m_g[cy];
            const uint sc_hi = m_g[cy + 8u];
            const uchar4 zp4 = as_type<uchar4>(m_g[16u + cy]);
            #pragma unroll
            for (uint q = 0u; q < 4u; ++q) {
                const uint wl = w_lo[q];
                const uint wh = w_hi[q];
                const uchar4 le = as_type<uchar4>(wl & 0x0f0f0f0fu);
                const uchar4 lo = as_type<uchar4>((wl >> 4u) & 0x0f0f0f0fu);
                const uchar4 he = as_type<uchar4>(wh & 0x0f0f0f0fu);
                const uchar4 ho = as_type<uchar4>((wh >> 4u) & 0x0f0f0f0fu);
                const float dot_q = dot(float4(le), xe0) + dot(float4(lo), xo0)
                                  + dot(float4(he), xe1) + dot(float4(ho), xo1);
                const uint sc_w = (q & 1u) ? sc_hi : sc_lo;
                const float sw = (q < 2u)
                    ? as_type<float>(sc_w << 16u)
                    : as_type<float>(sc_w & 0xffff0000u);
                const float zp_f = float(128u - uint(zp4[q]));
                acc[q] = fma(sw, dot_q - zp_f * x_sum, acc[q]);
            }
        } else {
            #pragma unroll
            for (uint q = 0u; q < 4u; ++q) {
                const uint wl = w_lo[q];
                const uint wh = w_hi[q];
                const uchar4 le = as_type<uchar4>(wl & 0x0f0f0f0fu);
                const uchar4 lo = as_type<uchar4>((wl >> 4u) & 0x0f0f0f0fu);
                const uchar4 he = as_type<uchar4>(wh & 0x0f0f0f0fu);
                const uchar4 ho = as_type<uchar4>((wh >> 4u) & 0x0f0f0f0fu);
                const float dot_q = dot(float4(le), xe0) + dot(float4(lo), xo0)
                                  + dot(float4(he), xe1) + dot(float4(ho), xo1);
                const uint sb = m_g[cy + 8u * q];
                const float sw = as_type<float>(sb << 16u);
                const float bw = as_type<float>(sb & 0xffff0000u);
                acc[q] = fma(sw, dot_q, fma(bw, x_sum, acc[q]));
            }
        }
    }

    #pragma unroll
    for (uint q = 0u; q < 4u; ++q) {
        acc[q] += simd_shuffle_xor(acc[q], ushort(1));
        acc[q] += simd_shuffle_xor(acc[q], ushort(8));
        if ((lane & 9u) == 0u) {
            shared_sum[uint(sg) * 32u + cy + 8u * q] = acc[q];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float val = (shared_sum[0u * 32u + lane] + shared_sum[1u * 32u + lane])
                  + (shared_sum[2u * 32u + lane] + shared_sum[3u * 32u + lane])
                  + (shared_sum[4u * 32u + lane] + shared_sum[5u * 32u + lane])
                  + (shared_sum[6u * 32u + lane] + shared_sum[7u * 32u + lane]);
        if constexpr (DO_FWHT) {
            val = mxu_fwht32_lane(val, lane);
            const uint sw = out_signs[col_base >> 5u];
            if ((sw >> lane) & 1u) {
                val = -val;
            }
        }
        const uint col = col_base + uint(lane);
        if (col < out_features) {
            if ((flags & 1u) != 0u) {
                val += mxu_bf16_to_f32(out_bias[col]);
            }
            const ulong dst_idx = ulong(row) * ulong(out_stride) + ulong(col);
            if constexpr (EPI == EPI_BF16 || EPI == EPI_FWHT32_BF16) {
                static_cast<device bfloat*>(out_raw)[dst_idx] = bfloat(val);
            } else if constexpr (EPI == EPI_ADD_F32 || EPI == EPI_FWHT32_ADD_F32) {
                static_cast<device float*>(out_raw)[dst_idx] += val;
            } else {
                static_cast<device float*>(out_raw)[dst_idx] = val;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Q4G32 MXU W4A8 GEMM & GEMV Kernels
// ---------------------------------------------------------------------------

template <bool ZP, uint EPI>
kernel void q4_matmul_w4a8_mxu_g32_m64_impl(device const char* codes [[buffer(0)]],
                                            device const float2* x_scales [[buffer(1)]],
                                            device const uint4* w_packed [[buffer(2)]],
                                            device const uint4* w_meta [[buffer(3)]],
                                            device void* out_raw [[buffer(4)]],
                                            device const uint* out_signs [[buffer(5)]],
                                            device const ushort* out_bias [[buffer(6)]],
                                            constant uint4& dims [[buffer(7)]],
                                            constant uint4& opts [[buffer(8)]],
                                            uint2 tgpig [[threadgroup_position_in_grid]],
                                            ushort sg [[simdgroup_index_in_threadgroup]],
                                            ushort lane [[thread_index_in_simdgroup]]) {
    const uint rows = dims.x;
    const uint out_features = dims.y;
    const uint in_features = dims.z;
    const uint storage_rows = dims.w;
    const uint out_stride = opts.x;
    const uint k_groups_total = opts.y;
    const uint flags = opts.z;
    const uint col_blk_off = opts.w;

    const bool bm32_bn128 = (flags & 4u) != 0u;
    const uint col_tiles = bm32_bn128 ? ((out_features + 127u) >> 7u) : ((out_features + 63u) >> 6u);
    const uint row_tiles = bm32_bn128 ? ((rows + 31u) >> 5u) : ((rows + 63u) >> 6u);
    const uint walk = (flags >> 8u) & 0xffu;
    uint2 tile;
    if (walk == 0u) {
        tile = tgpig;
        if (tile.x >= col_tiles || tile.y >= row_tiles) {
            return;
        }
    } else {
        const uint at = tgpig.y * walk + tgpig.x;
        if (at >= col_tiles * row_tiles) {
            return;
        }
        tile = mxu_walk_2d(at, col_tiles, row_tiles, walk);
    }
    const uint row_base = bm32_bn128 ? (tile.y * 32u) : (tile.y * 64u + (uint(sg >> 1u) * 32u));
    const uint n_block = bm32_bn128 ? (col_blk_off + tile.x * 4u + uint(sg)) : (col_blk_off + tile.x * 2u + uint(sg & 1u));

    mxu_q4g32_sg_32x32<ZP, EPI>(
        codes, x_scales, w_packed, w_meta, out_raw, out_signs, out_bias, nullptr,
        rows, out_features, in_features, storage_rows, out_stride, k_groups_total, flags,
        row_base, n_block, lane);
}

template <bool ZP, uint EPI>
kernel void q4_matmul_w4a8_mxu_g32_m32_impl(device const char* codes [[buffer(0)]],
                                            device const float2* x_scales [[buffer(1)]],
                                            device const uint4* w_packed [[buffer(2)]],
                                            device const uint4* w_meta [[buffer(3)]],
                                            device void* out_raw [[buffer(4)]],
                                            device const uint* out_signs [[buffer(5)]],
                                            device const ushort* out_bias [[buffer(6)]],
                                            constant uint4& dims [[buffer(7)]],
                                            constant uint4& opts [[buffer(8)]],
                                            uint2 tgpig [[threadgroup_position_in_grid]],
                                            ushort sg [[simdgroup_index_in_threadgroup]],
                                            ushort lane [[thread_index_in_simdgroup]]) {
    const uint rows = dims.x;
    const uint out_features = dims.y;
    const uint in_features = dims.z;
    const uint storage_rows = dims.w;
    const uint out_stride = opts.x;
    const uint k_groups_total = opts.y;
    const uint flags = opts.z;
    const uint n_block = opts.w + tgpig.x;
    const uint col_base = n_block * 32u;
    const uint m_sg = uint(sg >> 1u);
    const uint k_sg = uint(sg & 1u);
    const uint row_base = tgpig.y * 32u + m_sg * 16u;
    if (tgpig.y * 32u >= rows || col_base >= out_features) {
        return;
    }

    threadgroup float4 shared_cf[2 * 4 * 32];
    float cf0[MXU_ELEMS];
    if (row_base < rows) {
        mxu_q4g32_sg_16x32_splitk<2u, ZP>(
            codes, x_scales, w_packed, w_meta,
            rows, in_features, storage_rows, k_groups_total,
            row_base, n_block, k_sg, lane, cf0);
    } else {
        #pragma unroll
        for (int e = 0; e < MXU_ELEMS; ++e) {
            cf0[e] = 0.0f;
        }
    }

    if (k_sg == 1u) {
        const uint base = m_sg * 128u + uint(lane);
        shared_cf[base +  0u] = float4(cf0[0],  cf0[1],  cf0[2],  cf0[3]);
        shared_cf[base + 32u] = float4(cf0[4],  cf0[5],  cf0[6],  cf0[7]);
        shared_cf[base + 64u] = float4(cf0[8],  cf0[9],  cf0[10], cf0[11]);
        shared_cf[base + 96u] = float4(cf0[12], cf0[13], cf0[14], cf0[15]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (k_sg == 0u && row_base < rows) {
        const uint base = m_sg * 128u + uint(lane);
        const float4 p0 = shared_cf[base +  0u];
        const float4 p1 = shared_cf[base + 32u];
        const float4 p2 = shared_cf[base + 64u];
        const float4 p3 = shared_cf[base + 96u];
        cf0[0]  += p0.x; cf0[1]  += p0.y; cf0[2]  += p0.z; cf0[3]  += p0.w;
        cf0[4]  += p1.x; cf0[5]  += p1.y; cf0[6]  += p1.z; cf0[7]  += p1.w;
        cf0[8]  += p2.x; cf0[9]  += p2.y; cf0[10] += p2.z; cf0[11] += p2.w;
        cf0[12] += p3.x; cf0[13] += p3.y; cf0[14] += p3.z; cf0[15] += p3.w;

        const short2 coord = mxu_coord(lane);
        mxu_write_frag16_reg<EPI>(
            cf0, row_base, col_base, rows, out_features, out_stride, flags,
            uint(coord.x >> 2), uint(coord.y), lane, out_signs, out_bias, out_raw);
    }
}

template <bool ZP, uint EPI>
kernel void q4_matmul_w4a8_mxu_g32_m16_impl(device const char* codes [[buffer(0)]],
                                            device const float2* x_scales [[buffer(1)]],
                                            device const uint4* w_packed [[buffer(2)]],
                                            device const uint4* w_meta [[buffer(3)]],
                                            device void* out_raw [[buffer(4)]],
                                            device const uint* out_signs [[buffer(5)]],
                                            device const ushort* out_bias [[buffer(6)]],
                                            constant uint4& dims [[buffer(7)]],
                                            constant uint4& opts [[buffer(8)]],
                                            uint2 tgpig [[threadgroup_position_in_grid]],
                                            ushort sg [[simdgroup_index_in_threadgroup]],
                                            ushort lane [[thread_index_in_simdgroup]]) {
    const uint rows = dims.x;
    const uint out_features = dims.y;
    const uint in_features = dims.z;
    const uint storage_rows = dims.w;
    const uint out_stride = opts.x;
    const uint k_groups_total = opts.y;
    const uint flags = opts.z;
    const uint n_block = opts.w + tgpig.x;
    const uint col_base = n_block * 32u;
    const uint row_base = tgpig.y * 16u;
    if (row_base >= rows || col_base >= out_features) {
        return;
    }

    threadgroup float4 shared_tile[4][128];
    float cf0[MXU_ELEMS];
    mxu_q4g32_sg_16x32_splitk<4u, ZP>(
        codes, x_scales, w_packed, w_meta,
        rows, in_features, storage_rows, k_groups_total,
        row_base, n_block, uint(sg), lane, cf0);

    mxu_reduce_write_m16_sk4<EPI>(
        cf0, shared_tile, row_base, col_base, rows, out_features, out_stride, flags,
        sg, lane, out_signs, out_bias, out_raw);
}

template <bool ZP, uint EPI>
kernel void q4_matmul_w4a8_mxu_g32_m16_sk8_impl(device const char* codes [[buffer(0)]],
                                                device const float2* x_scales [[buffer(1)]],
                                                device const uint4* w_packed [[buffer(2)]],
                                                device const uint4* w_meta [[buffer(3)]],
                                                device void* out_raw [[buffer(4)]],
                                                device const uint* out_signs [[buffer(5)]],
                                                device const ushort* out_bias [[buffer(6)]],
                                                constant uint4& dims [[buffer(7)]],
                                                constant uint4& opts [[buffer(8)]],
                                                uint2 tgpig [[threadgroup_position_in_grid]],
                                                ushort sg [[simdgroup_index_in_threadgroup]],
                                                ushort lane [[thread_index_in_simdgroup]]) {
    const uint rows = dims.x;
    const uint out_features = dims.y;
    const uint in_features = dims.z;
    const uint storage_rows = dims.w;
    const uint out_stride = opts.x;
    const uint k_groups_total = opts.y;
    const uint flags = opts.z;
    const uint n_block = opts.w + tgpig.x;
    const uint col_base = n_block * 32u;
    const uint row_base = tgpig.y * 16u;
    if (row_base >= rows || col_base >= out_features) {
        return;
    }

    threadgroup float4 shared_half[8][64];
    float cf0[MXU_ELEMS];
    mxu_q4g32_sg_16x32_splitk<8u, ZP>(
        codes, x_scales, w_packed, w_meta,
        rows, in_features, storage_rows, k_groups_total,
        row_base, n_block, uint(sg), lane, cf0);

    mxu_reduce_write_m16_sk8<EPI>(
        cf0, shared_half, row_base, col_base, rows, out_features, out_stride, flags,
        sg, lane, out_signs, out_bias, out_raw);
}

template <uint EPI>
kernel void q4_gemv_mxu_g32_impl(device const float* x [[buffer(0)]],
                                 device const uint4* w_packed [[buffer(1)]],
                                 device const uint* w_meta [[buffer(2)]],
                                 device void* out_raw [[buffer(3)]],
                                 device const uint* out_signs [[buffer(4)]],
                                 device const ushort* out_bias [[buffer(5)]],
                                 constant uint4& dims [[buffer(6)]],
                                 constant uint4& opts [[buffer(7)]],
                                 device const uint* in_signs [[buffer(8)]],
                                 uint2 tgpig [[threadgroup_position_in_grid]],
                                 ushort sg [[simdgroup_index_in_threadgroup]],
                                 ushort lane [[thread_index_in_simdgroup]]) {
    const uint rows = dims.x;
    const uint out_features = dims.y;
    const uint in_features = dims.z;
    const uint out_stride = (dims.w != 0u) ? dims.w : out_features;
    const uint k_groups32 = in_features >> 5u;
    const uint k_groups_total = (opts.x != 0u) ? opts.x : k_groups32;
    const uint flags = opts.y;
    const bool zero_point = (flags & 2u) != 0u;
    const bool has_in_fwht32 = (flags & 4u) != 0u;
    const bool swiglu_concat_bf16 = (flags & 8u) != 0u;
    const bool tile_r4 = (flags & 16u) != 0u;
    const uint n_block = opts.z + tgpig.x;
    const uint col_base = n_block * 32u;
    const uint row_base = tile_r4 ? (tgpig.y * 4u) : tgpig.y;
    if (row_base >= rows || col_base >= out_features) {
        return;
    }

    const short2 coord = mxu_coord(lane);
    const uint cx = uint(coord.x >> 2);
    const uint cy = uint(coord.y);

    device const uint4* w_blk = w_packed + ulong(n_block) * ulong(k_groups_total) * 32ul + ulong(lane);
    device const uint* m_blk = w_meta + ulong(n_block) * ulong(k_groups_total) * 32ul;

    if (tile_r4) {
        const uint n_rows = min(4u, rows - row_base);
        float acc4[4][4] = {
            {0.0f, 0.0f, 0.0f, 0.0f},
            {0.0f, 0.0f, 0.0f, 0.0f},
            {0.0f, 0.0f, 0.0f, 0.0f},
            {0.0f, 0.0f, 0.0f, 0.0f}};
        const ushort c0 = ushort(cx * 4u);

        for (uint g = uint(sg); g < k_groups32; g += 8u) {
            const uint4 wv = w_blk[ulong(g) * 32ul];
            const uchar4 ql0 = as_type<uchar4>(wv.x & 0x0f0f0f0fu);
            const uchar4 qh0 = as_type<uchar4>((wv.x >> 4u) & 0x0f0f0f0fu);
            const uchar4 ql1 = as_type<uchar4>(wv.y & 0x0f0f0f0fu);
            const uchar4 qh1 = as_type<uchar4>((wv.y >> 4u) & 0x0f0f0f0fu);
            const uchar4 ql2 = as_type<uchar4>(wv.z & 0x0f0f0f0fu);
            const uchar4 qh2 = as_type<uchar4>((wv.z >> 4u) & 0x0f0f0f0fu);
            const uchar4 ql3 = as_type<uchar4>(wv.w & 0x0f0f0f0fu);
            const uchar4 qh3 = as_type<uchar4>((wv.w >> 4u) & 0x0f0f0f0fu);
            const float4 fl0 = float4(ql0), fh0 = float4(qh0);
            const float4 fl1 = float4(ql1), fh1 = float4(qh1);
            const float4 fl2 = float4(ql2), fh2 = float4(qh2);
            const float4 fl3 = float4(ql3), fh3 = float4(qh3);

            device const uint* m_g = m_blk + ulong(g) * 32ul;
            float4 sw4;
            float4 bw_or_zp4;
            if (zero_point) {
                const uint sc_lo = m_g[cy];
                const uint sc_hi = m_g[cy + 8u];
                const uchar4 zp4 = as_type<uchar4>(m_g[16u + cy]);
                sw4 = float4(
                    as_type<float>(sc_lo << 16u),
                    as_type<float>(sc_hi << 16u),
                    as_type<float>(sc_lo & 0xffff0000u),
                    as_type<float>(sc_hi & 0xffff0000u));
                bw_or_zp4 = float4(
                    float(128u - uint(zp4.x)),
                    float(128u - uint(zp4.y)),
                    float(128u - uint(zp4.z)),
                    float(128u - uint(zp4.w)));
            } else {
                const uint sb0 = m_g[cy + 0u];
                const uint sb1 = m_g[cy + 8u];
                const uint sb2 = m_g[cy + 16u];
                const uint sb3 = m_g[cy + 24u];
                sw4 = float4(
                    as_type<float>(sb0 << 16u),
                    as_type<float>(sb1 << 16u),
                    as_type<float>(sb2 << 16u),
                    as_type<float>(sb3 << 16u));
                bw_or_zp4 = float4(
                    as_type<float>(sb0 & 0xffff0000u),
                    as_type<float>(sb1 & 0xffff0000u),
                    as_type<float>(sb2 & 0xffff0000u),
                    as_type<float>(sb3 & 0xffff0000u));
            }

            const float in_sgn = (has_in_fwht32 && (((in_signs[g] >> lane) & 1u) != 0u)) ? -1.0f : 1.0f;
            for (uint r = 0u; r < n_rows; ++r) {
                const uint cur_row = row_base + r;
                float4 x0;
                float4 x1;
                if (has_in_fwht32 || swiglu_concat_bf16) {
                    const uint c = g * 32u + uint(lane);
                    float xv;
                    if (swiglu_concat_bf16) {
                        device const ushort* gu_r =
                            reinterpret_cast<device const ushort*>(x) + ulong(cur_row) * ulong(in_features) * 2ul;
                        xv = mxu_silu(mxu_bf16_to_f32(gu_r[c])) * mxu_bf16_to_f32(gu_r[in_features + c]);
                    } else {
                        xv = x[ulong(cur_row) * ulong(in_features) + ulong(c)];
                    }
                    if (has_in_fwht32) {
                        xv = mxu_fwht32_lane(xv * in_sgn, lane);
                    }
                    x0 = float4(
                        simd_shuffle(xv, ushort(c0 + 0u)),
                        simd_shuffle(xv, ushort(c0 + 1u)),
                        simd_shuffle(xv, ushort(c0 + 2u)),
                        simd_shuffle(xv, ushort(c0 + 3u)));
                    x1 = float4(
                        simd_shuffle(xv, ushort(c0 + 16u)),
                        simd_shuffle(xv, ushort(c0 + 17u)),
                        simd_shuffle(xv, ushort(c0 + 18u)),
                        simd_shuffle(xv, ushort(c0 + 19u)));
                } else {
                    device const float* xr = x + ulong(cur_row) * ulong(in_features) + ulong(g * 32u + cx * 4u);
                    x0 = *reinterpret_cast<device const float4*>(xr);
                    x1 = *reinterpret_cast<device const float4*>(xr + 16u);
                }
                const float x_sum = ((x0.x + x0.y) + (x0.z + x0.w))
                                  + ((x1.x + x1.y) + (x1.z + x1.w));
                const float d0 = dot(fl0, x0) + dot(fh0, x1);
                const float d1 = dot(fl1, x0) + dot(fh1, x1);
                const float d2 = dot(fl2, x0) + dot(fh2, x1);
                const float d3 = dot(fl3, x0) + dot(fh3, x1);
                if (zero_point) {
                    acc4[r][0] = fma(sw4.x, d0 - bw_or_zp4.x * x_sum, acc4[r][0]);
                    acc4[r][1] = fma(sw4.y, d1 - bw_or_zp4.y * x_sum, acc4[r][1]);
                    acc4[r][2] = fma(sw4.z, d2 - bw_or_zp4.z * x_sum, acc4[r][2]);
                    acc4[r][3] = fma(sw4.w, d3 - bw_or_zp4.w * x_sum, acc4[r][3]);
                } else {
                    acc4[r][0] = fma(sw4.x, d0, fma(bw_or_zp4.x, x_sum, acc4[r][0]));
                    acc4[r][1] = fma(sw4.y, d1, fma(bw_or_zp4.y, x_sum, acc4[r][1]));
                    acc4[r][2] = fma(sw4.z, d2, fma(bw_or_zp4.z, x_sum, acc4[r][2]));
                    acc4[r][3] = fma(sw4.w, d3, fma(bw_or_zp4.w, x_sum, acc4[r][3]));
                }
            }
        }

        threadgroup float shared_sum4[4][8 * 32];
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            #pragma unroll
            for (uint q = 0u; q < 4u; ++q) {
                float v = acc4[r][q];
                v += simd_shuffle_xor(v, ushort(1));
                v += simd_shuffle_xor(v, ushort(8));
                if ((lane & 9u) == 0u) {
                    shared_sum4[r][uint(sg) * 32u + cy + 8u * q] = v;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (uint(sg) < n_rows) {
            const uint r = uint(sg);
            float val = (shared_sum4[r][0u * 32u + lane] + shared_sum4[r][1u * 32u + lane])
                      + (shared_sum4[r][2u * 32u + lane] + shared_sum4[r][3u * 32u + lane])
                      + (shared_sum4[r][4u * 32u + lane] + shared_sum4[r][5u * 32u + lane])
                      + (shared_sum4[r][6u * 32u + lane] + shared_sum4[r][7u * 32u + lane]);
            constexpr bool DO_FWHT = (EPI == EPI_FWHT32_F32 || EPI == EPI_FWHT32_BF16 || EPI == EPI_FWHT32_ADD_F32);
            if constexpr (DO_FWHT) {
                val = mxu_fwht32_lane(val, lane);
                const uint sw = out_signs[col_base >> 5u];
                if ((sw >> lane) & 1u) {
                    val = -val;
                }
            }
            const uint col = col_base + uint(lane);
            if (col < out_features) {
                if ((flags & 1u) != 0u) {
                    val += mxu_bf16_to_f32(out_bias[col]);
                }
                const ulong dst_idx = ulong(row_base + r) * ulong(out_stride) + ulong(col);
                if constexpr (EPI == EPI_BF16 || EPI == EPI_FWHT32_BF16) {
                    static_cast<device bfloat*>(out_raw)[dst_idx] = bfloat(val);
                } else if constexpr (EPI == EPI_ADD_F32 || EPI == EPI_FWHT32_ADD_F32) {
                    static_cast<device float*>(out_raw)[dst_idx] += val;
                } else {
                    static_cast<device float*>(out_raw)[dst_idx] = val;
                }
            }
        }
        return;
    }

    const uint row = row_base;
    device const float* x_row = x + ulong(row) * ulong(in_features);
    device const ushort* gu_row = reinterpret_cast<device const ushort*>(x) + ulong(row) * ulong(in_features) * 2ul;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint g = uint(sg); g < k_groups32; g += 8u) {
        const uint4 wv = w_blk[ulong(g) * 32ul];
        float4 x0;
        float4 x1;
        if (has_in_fwht32 || swiglu_concat_bf16) {
            const uint c = g * 32u + uint(lane);
            float xv = swiglu_concat_bf16
                ? (mxu_silu(mxu_bf16_to_f32(gu_row[c])) * mxu_bf16_to_f32(gu_row[in_features + c]))
                : x_row[c];
            if (has_in_fwht32) {
                if ((in_signs[g] >> lane) & 1u) {
                    xv = -xv;
                }
                xv = mxu_fwht32_lane(xv, lane);
            }
            const ushort c0 = ushort(cx * 4u);
            x0 = float4(
                simd_shuffle(xv, ushort(c0 + 0u)),
                simd_shuffle(xv, ushort(c0 + 1u)),
                simd_shuffle(xv, ushort(c0 + 2u)),
                simd_shuffle(xv, ushort(c0 + 3u)));
            x1 = float4(
                simd_shuffle(xv, ushort(c0 + 16u)),
                simd_shuffle(xv, ushort(c0 + 17u)),
                simd_shuffle(xv, ushort(c0 + 18u)),
                simd_shuffle(xv, ushort(c0 + 19u)));
        } else {
            const ulong x_off = ulong(g * 32u + cx * 4u);
            x0 = *reinterpret_cast<device const float4*>(x_row + x_off);
            x1 = *reinterpret_cast<device const float4*>(x_row + x_off + 16u);
        }
        const float x_sum = ((x0.x + x0.y) + (x0.z + x0.w))
                          + ((x1.x + x1.y) + (x1.z + x1.w));

        device const uint* m_g = m_blk + ulong(g) * 32ul;
        if (zero_point) {
            const uint sc_lo = m_g[cy];
            const uint sc_hi = m_g[cy + 8u];
            const uchar4 zp4 = as_type<uchar4>(m_g[16u + cy]);
            #pragma unroll
            for (uint q = 0u; q < 4u; ++q) {
                const uint w = wv[q];
                const uchar4 ql = as_type<uchar4>(w & 0x0f0f0f0fu);
                const uchar4 qh = as_type<uchar4>((w >> 4u) & 0x0f0f0f0fu);
                const float dot_q = dot(float4(ql), x0) + dot(float4(qh), x1);
                const uint sc_w = (q & 1u) ? sc_hi : sc_lo;
                const float sw = (q < 2u)
                    ? as_type<float>(sc_w << 16u)
                    : as_type<float>(sc_w & 0xffff0000u);
                const float zp_f = float(128u - uint(zp4[q]));
                acc[q] = fma(sw, dot_q - zp_f * x_sum, acc[q]);
            }
        } else {
            #pragma unroll
            for (uint q = 0u; q < 4u; ++q) {
                const uint w = wv[q];
                const uchar4 ql = as_type<uchar4>(w & 0x0f0f0f0fu);
                const uchar4 qh = as_type<uchar4>((w >> 4u) & 0x0f0f0f0fu);
                const float dot_q = dot(float4(ql), x0) + dot(float4(qh), x1);
                const uint sb = m_g[cy + 8u * q];
                const float sw = as_type<float>(sb << 16u);
                const float bw = as_type<float>(sb & 0xffff0000u);
                acc[q] = fma(sw, dot_q, fma(bw, x_sum, acc[q]));
            }
        }
    }

    threadgroup float shared_sum[8 * 32];
    #pragma unroll
    for (uint q = 0u; q < 4u; ++q) {
        acc[q] += simd_shuffle_xor(acc[q], ushort(1));
        acc[q] += simd_shuffle_xor(acc[q], ushort(8));
        if ((lane & 9u) == 0u) {
            shared_sum[uint(sg) * 32u + cy + 8u * q] = acc[q];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float val = (shared_sum[0u * 32u + lane] + shared_sum[1u * 32u + lane])
                  + (shared_sum[2u * 32u + lane] + shared_sum[3u * 32u + lane])
                  + (shared_sum[4u * 32u + lane] + shared_sum[5u * 32u + lane])
                  + (shared_sum[6u * 32u + lane] + shared_sum[7u * 32u + lane]);
        constexpr bool DO_FWHT = (EPI == EPI_FWHT32_F32 || EPI == EPI_FWHT32_BF16 || EPI == EPI_FWHT32_ADD_F32);
        if constexpr (DO_FWHT) {
            val = mxu_fwht32_lane(val, lane);
            const uint sw = out_signs[col_base >> 5u];
            if ((sw >> lane) & 1u) {
                val = -val;
            }
        }
        const uint col = col_base + uint(lane);
        if (col < out_features) {
            if ((flags & 1u) != 0u) {
                val += mxu_bf16_to_f32(out_bias[col]);
            }
            const ulong dst_idx = ulong(row) * ulong(out_stride) + ulong(col);
            if constexpr (EPI == EPI_BF16 || EPI == EPI_FWHT32_BF16) {
                static_cast<device bfloat*>(out_raw)[dst_idx] = bfloat(val);
            } else if constexpr (EPI == EPI_ADD_F32 || EPI == EPI_FWHT32_ADD_F32) {
                static_cast<device float*>(out_raw)[dst_idx] += val;
            } else {
                static_cast<device float*>(out_raw)[dst_idx] = val;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Explicit Host Entrypoint Instantiations
// ---------------------------------------------------------------------------

#define INST_MXU_MATMUL_ZP(FN, ZP, BASE) \
    template [[host_name(BASE)]]                kernel void FN<ZP, 0u>(device const char*, device const float2*, device const uint4*, device const uint4*, device void*, device const uint*, device const ushort*, constant uint4&, constant uint4&, uint2, ushort, ushort); \
    template [[host_name(BASE "_bf16")]]        kernel void FN<ZP, 1u>(device const char*, device const float2*, device const uint4*, device const uint4*, device void*, device const uint*, device const ushort*, constant uint4&, constant uint4&, uint2, ushort, ushort); \
    template [[host_name(BASE "_add")]]         kernel void FN<ZP, 2u>(device const char*, device const float2*, device const uint4*, device const uint4*, device void*, device const uint*, device const ushort*, constant uint4&, constant uint4&, uint2, ushort, ushort); \
    template [[host_name(BASE "_fwht32")]]      kernel void FN<ZP, 3u>(device const char*, device const float2*, device const uint4*, device const uint4*, device void*, device const uint*, device const ushort*, constant uint4&, constant uint4&, uint2, ushort, ushort); \
    template [[host_name(BASE "_fwht32_bf16")]] kernel void FN<ZP, 4u>(device const char*, device const float2*, device const uint4*, device const uint4*, device void*, device const uint*, device const ushort*, constant uint4&, constant uint4&, uint2, ushort, ushort); \
    template [[host_name(BASE "_fwht32_add")]]  kernel void FN<ZP, 5u>(device const char*, device const float2*, device const uint4*, device const uint4*, device void*, device const uint*, device const ushort*, constant uint4&, constant uint4&, uint2, ushort, ushort);

#define INST_MXU_GEMV(FN, BASE) \
    template [[host_name(BASE)]]                kernel void FN<0u>(device const float*, device const uint4*, device const uint*, device void*, device const uint*, device const ushort*, constant uint4&, constant uint4&, device const uint*, uint2, ushort, ushort); \
    template [[host_name(BASE "_bf16")]]        kernel void FN<1u>(device const float*, device const uint4*, device const uint*, device void*, device const uint*, device const ushort*, constant uint4&, constant uint4&, device const uint*, uint2, ushort, ushort); \
    template [[host_name(BASE "_add")]]         kernel void FN<2u>(device const float*, device const uint4*, device const uint*, device void*, device const uint*, device const ushort*, constant uint4&, constant uint4&, device const uint*, uint2, ushort, ushort); \
    template [[host_name(BASE "_fwht32")]]      kernel void FN<3u>(device const float*, device const uint4*, device const uint*, device void*, device const uint*, device const ushort*, constant uint4&, constant uint4&, device const uint*, uint2, ushort, ushort); \
    template [[host_name(BASE "_fwht32_bf16")]] kernel void FN<4u>(device const float*, device const uint4*, device const uint*, device void*, device const uint*, device const ushort*, constant uint4&, constant uint4&, device const uint*, uint2, ushort, ushort); \
    template [[host_name(BASE "_fwht32_add")]]  kernel void FN<5u>(device const float*, device const uint4*, device const uint*, device void*, device const uint*, device const ushort*, constant uint4&, constant uint4&, device const uint*, uint2, ushort, ushort);

INST_MXU_MATMUL_ZP(q4_matmul_w4a8_mxu_m128_impl,    false, "q4_matmul_w4a8_mxu_m128")
INST_MXU_MATMUL_ZP(q4_matmul_w4a8_mxu_m64_impl,     false, "q4_matmul_w4a8_mxu_m64")
INST_MXU_MATMUL_ZP(q4_matmul_w4a8_mxu_m64n128_impl, false, "q4_matmul_w4a8_mxu_m64n128")
INST_MXU_MATMUL_ZP(q4_matmul_w4a8_mxu_m32n64_impl,  false, "q4_matmul_w4a8_mxu_m32n64")
INST_MXU_MATMUL_ZP(q4_matmul_w4a8_mxu_m32_impl,     false, "q4_matmul_w4a8_mxu_m32")
INST_MXU_MATMUL_ZP(q4_matmul_w4a8_mxu_m16_impl,     false, "q4_matmul_w4a8_mxu_m16")
INST_MXU_MATMUL_ZP(q4_matmul_w4a8_mxu_m16_sk8_impl, false, "q4_matmul_w4a8_mxu_m16_sk8")

INST_MXU_MATMUL_ZP(q4_matmul_w4a8_mxu_m128_impl,    true,  "q4_matmul_w4a8_mxu_zp_m128")
INST_MXU_MATMUL_ZP(q4_matmul_w4a8_mxu_m64_impl,     true,  "q4_matmul_w4a8_mxu_zp_m64")
INST_MXU_MATMUL_ZP(q4_matmul_w4a8_mxu_m64n128_impl, true,  "q4_matmul_w4a8_mxu_zp_m64n128")
INST_MXU_MATMUL_ZP(q4_matmul_w4a8_mxu_m32n64_impl,  true,  "q4_matmul_w4a8_mxu_zp_m32n64")
INST_MXU_MATMUL_ZP(q4_matmul_w4a8_mxu_m32_impl,     true,  "q4_matmul_w4a8_mxu_zp_m32")
INST_MXU_MATMUL_ZP(q4_matmul_w4a8_mxu_m16_impl,     true,  "q4_matmul_w4a8_mxu_zp_m16")
INST_MXU_MATMUL_ZP(q4_matmul_w4a8_mxu_m16_sk8_impl, true,  "q4_matmul_w4a8_mxu_zp_m16_sk8")

INST_MXU_GEMV(q4_gemv_mxu_g64_impl, "q4_gemv_mxu_g64")
template [[host_name("q4_gemv_mxu_hw_g64")]]      kernel void q4_gemv_mxu_hw_g64_impl<0u>(device const float*, device const uint4*, device const uint*, device void*, device const uint*, device const ushort*, constant uint4&, constant uint4&, device const uint*, uint2, ushort, ushort);
template [[host_name("q4_gemv_mxu_hw_g64_bf16")]] kernel void q4_gemv_mxu_hw_g64_impl<1u>(device const float*, device const uint4*, device const uint*, device void*, device const uint*, device const ushort*, constant uint4&, constant uint4&, device const uint*, uint2, ushort, ushort);
template [[host_name("q4_gemv_mxu_hw_g64_add")]]  kernel void q4_gemv_mxu_hw_g64_impl<2u>(device const float*, device const uint4*, device const uint*, device void*, device const uint*, device const ushort*, constant uint4&, constant uint4&, device const uint*, uint2, ushort, ushort);

INST_MXU_MATMUL_ZP(q4_matmul_w4a8_mxu_g32_m64_impl,     false, "q4_matmul_w4a8_mxu_g32_m64")
INST_MXU_MATMUL_ZP(q4_matmul_w4a8_mxu_g32_m32_impl,     false, "q4_matmul_w4a8_mxu_g32_m32")
INST_MXU_MATMUL_ZP(q4_matmul_w4a8_mxu_g32_m16_impl,     false, "q4_matmul_w4a8_mxu_g32_m16")
INST_MXU_MATMUL_ZP(q4_matmul_w4a8_mxu_g32_m16_sk8_impl, false, "q4_matmul_w4a8_mxu_g32_m16_sk8")

INST_MXU_MATMUL_ZP(q4_matmul_w4a8_mxu_g32_m64_impl,     true,  "q4_matmul_w4a8_mxu_g32_zp_m64")
INST_MXU_MATMUL_ZP(q4_matmul_w4a8_mxu_g32_m32_impl,     true,  "q4_matmul_w4a8_mxu_g32_zp_m32")
INST_MXU_MATMUL_ZP(q4_matmul_w4a8_mxu_g32_m16_impl,     true,  "q4_matmul_w4a8_mxu_g32_zp_m16")
INST_MXU_MATMUL_ZP(q4_matmul_w4a8_mxu_g32_m16_sk8_impl, true,  "q4_matmul_w4a8_mxu_g32_zp_m16_sk8")

INST_MXU_GEMV(q4_gemv_mxu_g32_impl, "q4_gemv_mxu_g32")

#undef INST_MXU_MATMUL_ZP
#undef INST_MXU_GEMV

// ---------------------------------------------------------------------------
// 4b. Apple10+ Metal 4 `W4A16` MXU-Repacked Small-Batch Verify Kernels
// ---------------------------------------------------------------------------
//
// Exact FP16-activation (`half x half -> float`) `matmul2d` over the same
// load-time-repacked `MxuQ4Weight` (`Q4G64`, `ZP = false`) tiles used by
// W4A8 prefill, eliminating INT8 activation quantization noise during
// `M <= 32` speculative verification with zero extra weight memory.

/// Store exact FP16 activations (`half4(xv)`) for one 16-lane sub-group (`64`
/// contiguous columns) in per-16-tile even/odd de-interleaved layout (`[even0..7, odd0..7]`
/// per 16-element K-tile, matching `q4_repack_w4a8_mxu_g64` so `W4A16` matmul loads one
/// contiguous `half4` per row with zero de-interleave selects) and record the exact FP32
/// sum of the stored `half` elements in `scales[g * storage_rows + row].y` (`scale.x = 1.0f`).
static inline void mxu_store_f16_g64_sub16(float4 xv,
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
    #pragma unroll
    for (ushort delta = 8u; delta > 0u; delta >>= 1u) {
        s += simd_shuffle_xor(s, delta);
    }
    if (sub == 0u) {
        scales[ulong(g) * ulong(storage_rows) + ulong(row)] = float2(1.0f, s);
    }
}

/// FP32 -> FP16 + per-64-group exact FP32 sum (`scales[g * storage_rows + row].y`).
/// Dispatched as `(ceil_div(cols / 64, 8), ceil_div(rows, 4), 128)`.
kernel void f32_to_f16_g64(device const float* x [[buffer(0)]],
                           device half* x_half [[buffer(1)]],
                           device float2* scales [[buffer(2)]],
                           constant uint3& dims [[buffer(3)]], // (rows, cols, storage_rows)
                           uint2 tgpig [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
    const uint rows = dims.x;
    const uint cols = dims.y;
    const uint storage_rows = dims.z;
    const uint g = tgpig.x * 8u + (tid >> 4u);
    const ushort sub = ushort(tid & 15u);
    if (g >= (cols >> 6u)) {
        return;
    }
    const uint r0 = tgpig.y * 4u;
    const ulong col_off = ulong(g * 64u + uint(sub) * 4u);
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        const uint row = r0 + r;
        if (row >= rows) {
            break;
        }
        const float4 xv = *reinterpret_cast<device const float4*>(x + ulong(row) * ulong(cols) + col_off);
        mxu_store_f16_g64_sub16(xv, row, cols, storage_rows, g, sub, x_half, scales);
    }
}

/// Fused RMSNorm -> FP16 + per-64-group exact FP32 sum.
/// Optionally also writes FP32 `normed_out` when `dims.w & 1u != 0`.
/// Dispatched as `(1, rows, 256)`.
kernel void rmsnorm_to_f16_g64(device const float* x [[buffer(0)]],
                               device const float* weight [[buffer(1)]],
                               device half* x_half [[buffer(2)]],
                               device float2* scales [[buffer(3)]],
                               device float* normed_out [[buffer(4)]],
                               constant uint4& dims [[buffer(5)]], // (rows, cols, storage_rows, flags)
                               constant float& eps [[buffer(6)]],
                               uint2 tgpig [[threadgroup_position_in_grid]],
                               ushort sg [[simdgroup_index_in_threadgroup]],
                               ushort lane [[thread_index_in_simdgroup]],
                               uint tid [[thread_index_in_threadgroup]]) {
    const uint rows = dims.x;
    const uint cols = dims.y;
    const uint storage_rows = dims.z;
    const bool write_normed = (dims.w & 1u) != 0u;
    const uint row = tgpig.y;
    if (row >= rows) {
        return;
    }

    threadgroup float sq_part[8];
    device const float* x_row = x + ulong(row) * ulong(cols);
    const uint sub_group = tid >> 4u;
    const ushort sub = ushort(tid & 15u);
    const uint k_groups = cols >> 6u;

    if (cols <= 6144u) {
        float4 reg_x[6];
        float sq = 0.0f;
        #pragma unroll
        for (uint p = 0u; p < 6u; ++p) {
            const uint g = sub_group + p * 16u;
            if (g < k_groups) {
                const uint col = g * 64u + uint(sub) * 4u;
                const float4 v = *reinterpret_cast<device const float4*>(x_row + col);
                reg_x[p] = v;
                sq = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, sq))));
            }
        }
        sq = simd_sum(sq);
        if (lane == 0u) {
            sq_part[sg] = sq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const float v = (lane < 8u) ? sq_part[lane] : 0.0f;
            const float total = simd_sum(v);
            if (lane == 0u) {
                sq_part[0] = rsqrt(total / float(cols) + eps);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_rms = sq_part[0];

        #pragma unroll
        for (uint p = 0u; p < 6u; ++p) {
            const uint g = sub_group + p * 16u;
            if (g < k_groups) {
                const uint col = g * 64u + uint(sub) * 4u;
                const float4 wv = *reinterpret_cast<device const float4*>(weight + col);
                const float4 nv = (reg_x[p] * inv_rms) * wv;
                if (write_normed) {
                    *reinterpret_cast<device float4*>(normed_out + ulong(row) * ulong(cols) + col) = nv;
                }
                mxu_store_f16_g64_sub16(nv, row, cols, storage_rows, g, sub, x_half, scales);
            }
        }
        return;
    }

    float sq = 0.0f;
    for (uint c = tid * 4u; c < cols; c += 1024u) {
        const float4 v = *reinterpret_cast<device const float4*>(x_row + c);
        sq = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, sq))));
    }
    sq = simd_sum(sq);
    if (lane == 0u) {
        sq_part[sg] = sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float v = (lane < 8u) ? sq_part[lane] : 0.0f;
        const float total = simd_sum(v);
        if (lane == 0u) {
            sq_part[0] = rsqrt(total / float(cols) + eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = sq_part[0];

    for (uint g = sub_group; g < k_groups; g += 16u) {
        const uint col = g * 64u + uint(sub) * 4u;
        const float4 v = *reinterpret_cast<device const float4*>(x_row + col);
        const float4 wv = *reinterpret_cast<device const float4*>(weight + col);
        const float4 nv = (v * inv_rms) * wv;
        if (write_normed) {
            *reinterpret_cast<device float4*>(normed_out + ulong(row) * ulong(cols) + col) = nv;
        }
        mxu_store_f16_g64_sub16(nv, row, cols, storage_rows, g, sub, x_half, scales);
    }
}

/// Fused BF16 Residual Add + RMSNorm -> FP16 + per-64-group exact FP32 sum.
/// Dispatched as `(1, rows, 256)`.
kernel void bf16_add_rmsnorm_to_f16_g64(device float* x [[buffer(0)]],
                                        device const ushort* projected_bf16 [[buffer(1)]],
                                        device const float* weight [[buffer(2)]],
                                        device half* x_half [[buffer(3)]],
                                        device float2* scales [[buffer(4)]],
                                        constant uint3& dims [[buffer(5)]], // (rows, cols, storage_rows)
                                        constant float& eps [[buffer(6)]],
                                        uint2 tgpig [[threadgroup_position_in_grid]],
                                        ushort sg [[simdgroup_index_in_threadgroup]],
                                        ushort lane [[thread_index_in_simdgroup]],
                                        uint tid [[thread_index_in_threadgroup]]) {
    const uint rows = dims.x;
    const uint cols = dims.y;
    const uint storage_rows = dims.z;
    const uint row = tgpig.y;
    if (row >= rows) {
        return;
    }

    threadgroup float sq_part[8];
    device float* x_row = x + ulong(row) * ulong(cols);
    device const ushort* p_row = projected_bf16 + ulong(row) * ulong(cols);
    const uint sub_group = tid >> 4u;
    const ushort sub = ushort(tid & 15u);
    const uint k_groups = cols >> 6u;

    if (cols <= 6144u) {
        float4 reg_s[6];
        float sq = 0.0f;
        #pragma unroll
        for (uint p = 0u; p < 6u; ++p) {
            const uint g = sub_group + p * 16u;
            if (g < k_groups) {
                const uint col = g * 64u + uint(sub) * 4u;
                const ushort4 pb = *reinterpret_cast<device const ushort4*>(p_row + col);
                const float4 s = *reinterpret_cast<device const float4*>(x_row + col)
                               + as_type<float4>(uint4(pb) << 16u);
                *reinterpret_cast<device float4*>(x_row + col) = s;
                reg_s[p] = s;
                sq = fma(s.x, s.x, fma(s.y, s.y, fma(s.z, s.z, fma(s.w, s.w, sq))));
            }
        }
        sq = simd_sum(sq);
        if (lane == 0u) {
            sq_part[sg] = sq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const float v = (lane < 8u) ? sq_part[lane] : 0.0f;
            const float total = simd_sum(v);
            if (lane == 0u) {
                sq_part[0] = rsqrt(total / float(cols) + eps);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_rms = sq_part[0];

        #pragma unroll
        for (uint p = 0u; p < 6u; ++p) {
            const uint g = sub_group + p * 16u;
            if (g < k_groups) {
                const uint col = g * 64u + uint(sub) * 4u;
                const float4 wv = *reinterpret_cast<device const float4*>(weight + col);
                const float4 nv = (reg_s[p] * inv_rms) * wv;
                mxu_store_f16_g64_sub16(nv, row, cols, storage_rows, g, sub, x_half, scales);
            }
        }
        return;
    }

    float sq = 0.0f;
    for (uint c = tid * 4u; c < cols; c += 1024u) {
        const ushort4 pb = *reinterpret_cast<device const ushort4*>(p_row + c);
        const float4 s = *reinterpret_cast<device const float4*>(x_row + c)
                       + as_type<float4>(uint4(pb) << 16u);
        *reinterpret_cast<device float4*>(x_row + c) = s;
        sq = fma(s.x, s.x, fma(s.y, s.y, fma(s.z, s.z, fma(s.w, s.w, sq))));
    }
    sq = simd_sum(sq);
    if (lane == 0u) {
        sq_part[sg] = sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float v = (lane < 8u) ? sq_part[lane] : 0.0f;
        const float total = simd_sum(v);
        if (lane == 0u) {
            sq_part[0] = rsqrt(total / float(cols) + eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = sq_part[0];

    for (uint g = sub_group; g < k_groups; g += 16u) {
        const uint col = g * 64u + uint(sub) * 4u;
        const float4 s = *reinterpret_cast<device const float4*>(x_row + col);
        const float4 wv = *reinterpret_cast<device const float4*>(weight + col);
        const float4 nv = (s * inv_rms) * wv;
        mxu_store_f16_g64_sub16(nv, row, cols, storage_rows, g, sub, x_half, scales);
    }
}

/// Fused concatenated BF16 `[gate | up]` SwiGLU -> FP16 + per-64-group exact FP32 sum.
/// Dispatched as `(ceil_div(cols / 64, 8), ceil_div(rows, 4), 128)`.
kernel void swiglu_concat_bf16_to_f16_g64(device const ushort* gate_up [[buffer(0)]],
                                          device half* x_half [[buffer(1)]],
                                          device float2* scales [[buffer(2)]],
                                          constant uint3& dims [[buffer(3)]], // (rows, cols, storage_rows)
                                          uint2 tgpig [[threadgroup_position_in_grid]],
                                          uint lane [[thread_index_in_threadgroup]]) {
    const uint rows = dims.x;
    const uint cols = dims.y;
    const uint storage_rows = dims.z;
    const uint g = tgpig.x * 8u + (lane >> 4u);
    const ushort sub = ushort(lane & 15u);
    if (g >= (cols >> 6u)) {
        return;
    }
    const uint r0 = tgpig.y * 4u;
    const ulong col_off = ulong(g * 64u + uint(sub) * 4u);
    const ulong stride2 = ulong(cols) * 2ul;
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        const uint row = r0 + r;
        if (row >= rows) {
            break;
        }
        const ulong row_base = ulong(row) * stride2;
        const ushort4 gb = *reinterpret_cast<device const ushort4*>(gate_up + row_base + col_off);
        const ushort4 ub = *reinterpret_cast<device const ushort4*>(gate_up + row_base + ulong(cols) + col_off);
        const float4 gv = as_type<float4>(uint4(gb) << 16u);
        const float4 uv = as_type<float4>(uint4(ub) << 16u);
        const float4 xv = (gv / (1.0f + fast::exp(-gv))) * uv;
        mxu_store_f16_g64_sub16(xv, row, cols, storage_rows, g, sub, x_half, scales);
    }
}

/// Fused concatenated BF16 `[gate | up]` SwiGLU * per-row `sigmoid(row_gate_logits[row])`
/// -> FP16 + per-64-group exact FP32 sum.
/// Dispatched as `(ceil_div(cols / 64, 8), ceil_div(rows, 4), 128)`.
kernel void swiglu_concat_bf16_gated_to_f16_g64(device const ushort* gate_up [[buffer(0)]],
                                                device half* x_half [[buffer(1)]],
                                                device float2* scales [[buffer(2)]],
                                                device const float* row_gate_logits [[buffer(3)]],
                                                constant uint3& dims [[buffer(4)]], // (rows, cols, storage_rows)
                                                uint2 tgpig [[threadgroup_position_in_grid]],
                                                uint lane [[thread_index_in_threadgroup]]) {
    const uint rows = dims.x;
    const uint cols = dims.y;
    const uint storage_rows = dims.z;
    const uint g = tgpig.x * 8u + (lane >> 4u);
    const ushort sub = ushort(lane & 15u);
    if (g >= (cols >> 6u)) {
        return;
    }
    const uint r0 = tgpig.y * 4u;
    const ulong col_off = ulong(g * 64u + uint(sub) * 4u);
    const ulong stride2 = ulong(cols) * 2ul;
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        const uint row = r0 + r;
        if (row >= rows) {
            break;
        }
        const float row_scale = 1.0f / (1.0f + exp(-row_gate_logits[row]));
        const ulong row_base = ulong(row) * stride2;
        const ushort4 gb = *reinterpret_cast<device const ushort4*>(gate_up + row_base + col_off);
        const ushort4 ub = *reinterpret_cast<device const ushort4*>(gate_up + row_base + ulong(cols) + col_off);
        const float4 gv = as_type<float4>(uint4(gb) << 16u);
        const float4 uv = as_type<float4>(uint4(ub) << 16u);
        const float4 xv = ((gv / (1.0f + fast::exp(-gv))) * uv) * row_scale;
        mxu_store_f16_g64_sub16(xv, row, cols, storage_rows, g, sub, x_half, scales);
    }
}

/// Fused separate BF16 `gate` + `up` SwiGLU -> FP16 + per-64-group exact FP32 sum.
/// Dispatched as `(ceil_div(cols / 64, 8), ceil_div(rows, 4), 128)`.
kernel void swiglu_bf16_to_f16_g64(device const ushort* gate [[buffer(0)]],
                                   device const ushort* up [[buffer(1)]],
                                   device half* x_half [[buffer(2)]],
                                   device float2* scales [[buffer(3)]],
                                   constant uint3& dims [[buffer(4)]], // (rows, cols, storage_rows)
                                   uint2 tgpig [[threadgroup_position_in_grid]],
                                   uint lane [[thread_index_in_threadgroup]]) {
    const uint rows = dims.x;
    const uint cols = dims.y;
    const uint storage_rows = dims.z;
    const uint g = tgpig.x * 8u + (lane >> 4u);
    const ushort sub = ushort(lane & 15u);
    if (g >= (cols >> 6u)) {
        return;
    }
    const uint r0 = tgpig.y * 4u;
    const ulong col_off = ulong(g * 64u + uint(sub) * 4u);
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        const uint row = r0 + r;
        if (row >= rows) {
            break;
        }
        const ulong row_base = ulong(row) * ulong(cols);
        const ushort4 gb = *reinterpret_cast<device const ushort4*>(gate + row_base + col_off);
        const ushort4 ub = *reinterpret_cast<device const ushort4*>(up + row_base + col_off);
        const float4 gv = as_type<float4>(uint4(gb) << 16u);
        const float4 uv = as_type<float4>(uint4(ub) << 16u);
        const float4 xv = (gv / (1.0f + fast::exp(-gv))) * uv;
        mxu_store_f16_g64_sub16(xv, row, cols, storage_rows, g, sub, x_half, scales);
    }
}

/// Fused GDN per-head gated RMSNorm -> FP16 + per-64-group exact FP32 sum (`head_dim = 128`).
/// Dispatched as `(ceil_div(heads, 4), rows, 128)`.
kernel void gdn_norm_gate_to_f16_g64(device const float* delta_out [[buffer(0)]],
                                     device const float* z [[buffer(1)]],
                                     device const float* norm_weight [[buffer(2)]],
                                     device half* x_half [[buffer(3)]],
                                     device float2* scales [[buffer(4)]],
                                     constant uint4& dims [[buffer(5)]], // (rows, heads, head_dim, storage_rows)
                                     constant float& eps [[buffer(6)]],
                                     constant uint2& z_bf16_cfg [[buffer(7)]],
                                     uint2 tgpig [[threadgroup_position_in_grid]],
                                     ushort sg [[simdgroup_index_in_threadgroup]],
                                     ushort lane [[thread_index_in_simdgroup]]) {
    const uint rows = dims.x;
    const uint heads = dims.y;
    const uint head_dim = dims.z;
    const uint storage_rows = dims.w;
    const uint head = tgpig.x * 4u + uint(sg);
    const uint row = tgpig.y;
    if (row >= rows || head >= heads || head_dim != 128u) {
        return;
    }

    const uint cols = heads * 128u;
    const ulong base = ulong(row) * ulong(cols) + ulong(head * 128u);
    const uint off = uint(lane) * 4u;
    const bool delta_bf16 = (z_bf16_cfg.x & 0x80000000u) != 0u;
    const bool sigmoid_gate = (z_bf16_cfg.x & 0x40000000u) != 0u;
    const uint z_col_off = z_bf16_cfg.x & 0x3fffffffu;
    const float4 d4 = delta_bf16
        ? as_type<float4>(uint4(*reinterpret_cast<device const ushort4*>(
              reinterpret_cast<device const ushort*>(delta_out) + base + off)) << 16u)
        : *reinterpret_cast<device const float4*>(delta_out + base + off);
    float4 z4;
    if (z_bf16_cfg.y != 0u) {
        device const ushort* z_u16 = reinterpret_cast<device const ushort*>(z)
            + ulong(row) * ulong(z_bf16_cfg.y)
            + ulong(z_col_off + head * 128u + off);
        z4 = as_type<float4>(uint4(*reinterpret_cast<device const ushort4*>(z_u16)) << 16u);
    } else {
        z4 = *reinterpret_cast<device const float4*>(z + base + off);
    }
    const float4 w4 = *reinterpret_cast<device const float4*>(norm_weight + off);
    const float sq = fma(d4.x, d4.x, fma(d4.y, d4.y, fma(d4.z, d4.z, d4.w * d4.w)));
    const float inv_rms = rsqrt(simd_sum(sq) * (1.0f / 128.0f) + eps);
    const float4 gate_z = sigmoid_gate
        ? (1.0f / (1.0f + fast::exp(-z4)))
        : (z4 / (1.0f + fast::exp(-z4)));
    const float4 out4 = (d4 * inv_rms) * w4 * gate_z;
    const uint g = head * 2u + uint(lane >> 4u);
    mxu_store_f16_g64_sub16(out4, row, cols, storage_rows, g, lane & 15u, x_half, scales);
}

/// Fused `plain * sigmoid(gate)` -> FP16 + per-64-group exact FP32 sum.
/// Dispatched as `(ceil_div(cols / 64, 8), ceil_div(rows, 4), 128)`.
kernel void mul_sigmoid_to_f16_g64(device const float* plain [[buffer(0)]],
                                   device const float* gate [[buffer(1)]],
                                   device half* x_half [[buffer(2)]],
                                   device float2* scales [[buffer(3)]],
                                   constant uint3& dims [[buffer(4)]], // (rows, cols, storage_rows)
                                   uint2 tgpig [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
    const uint rows = dims.x;
    const uint cols = dims.y;
    const uint storage_rows = dims.z;
    const uint g = tgpig.x * 8u + (tid >> 4u);
    const ushort sub = ushort(tid & 15u);
    if (g >= (cols >> 6u)) {
        return;
    }
    const uint r0 = tgpig.y * 4u;
    const ulong col_off = ulong(g * 64u + uint(sub) * 4u);
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        const uint row = r0 + r;
        if (row >= rows) {
            break;
        }
        const ulong row_base = ulong(row) * ulong(cols);
        const float4 pv = *reinterpret_cast<device const float4*>(plain + row_base + col_off);
        const float4 gv = *reinterpret_cast<device const float4*>(gate + row_base + col_off);
        const float4 xv = pv / (1.0f + fast::exp(-gv));
        mxu_store_f16_g64_sub16(xv, row, cols, storage_rows, g, sub, x_half, scales);
    }
}

/// Core exact-FP16 (`W4A16`) `16x32` simdgroup split-K accumulator over `Q4G64`
/// `MxuQ4Weight` (`ZP = false`) tiles. Matches `q4_repack_w4a8_mxu_g64`'s
/// even/odd nibble interleave via permutation-invariant `half4` loads on `A`.
template <uint SK>
static inline void mxu_q4g64_f16_sg_16x32_splitk(device const half* x_half,
                                                 device const float2* x_scales,
                                                 device const uint4* w_packed,
                                                 device const uint4* w_meta,
                                                 uint rows,
                                                 uint in_features,
                                                 uint storage_rows,
                                                 uint k_groups_total,
                                                 uint row_base,
                                                 uint n_block,
                                                 uint k_sg,
                                                 bool spread_k,
                                                 ushort lane,
                                                 thread float* cf0) {
    const uint k_groups = in_features >> 6u;
    const short2 coord = mxu_coord(lane);
    const uint cx = uint(coord.x >> 2);
    const uint cy = uint(coord.y);
    const uint pair_off = cx >> 1u;
    const bool odd = (cx & 1u) != 0u;

    constexpr auto desc_set = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_acc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_set, execution_simdgroup> op_set;
    matmul2d<desc_acc, execution_simdgroup> op_acc;

    using ct_a_t = decltype(op_set.template get_left_input_cooperative_tensor<half, half, float>());
    using ct_b_t = decltype(op_set.template get_right_input_cooperative_tensor<half, half, float>());
    auto ct_a = op_set.template get_left_input_cooperative_tensor<half, half, float>();
    auto ct_b = op_set.template get_right_input_cooperative_tensor<half, half, float>();
    auto acc0 = op_set.template get_destination_cooperative_tensor<ct_a_t, ct_b_t, float>();

    #pragma unroll
    for (int e = 0; e < MXU_ELEMS; ++e) {
        cf0[e] = 0.0f;
    }

    const uint m00 = min(row_base + cy, rows - 1u);
    const uint m01 = min(row_base + cy + 8u, rows - 1u);
    const uint lane_a_off = (odd ? 8u : 0u) + pair_off * 4u;
    device const half* a_row0 = x_half + ulong(m00) * ulong(in_features) + ulong(lane_a_off);
    device const half* a_row1 = x_half + ulong(m01) * ulong(in_features) + ulong(lane_a_off);
    device const uint4* w_blk = w_packed + ulong(n_block) * ulong(k_groups_total) * 64ul + ulong(lane);
    device const uint4* m_blk = w_meta + ulong(n_block) * ulong(k_groups_total) * 8ul + ulong(cx);

    const uint g_per_sg = (k_groups + SK - 1u) / SK;
    const uint g_start = min(k_sg * g_per_sg, k_groups);
    const uint g_end = min(g_start + g_per_sg, k_groups);
    const uint span = g_end - g_start;
    const uint g_off = (spread_k && span > 1u)
        ? (((n_block * 40503u) & 0xffffu) % span)
        : 0u;
    const uint g_first = g_start + g_off;

    for (uint pass = 0u; pass < 2u; ++pass) {
        const uint p_start = (pass == 0u) ? g_first : g_start;
        const uint p_end = (pass == 0u) ? g_end : g_first;
        #pragma clang loop unroll_count(2)
        for (uint g = p_start; g < p_end; ++g) {
            device const uint4* w_g = w_blk + ulong(g) * 64ul;
            const ulong a_g = ulong(g) * 64ul;
            #pragma unroll
            for (uint hk = 0u; hk < 2u; ++hk) {
                const uint4 wv = w_g[hk * 32u];
                #pragma unroll
                for (uint t = 0u; t < 2u; ++t) {
                    const uint sh = 4u * t;
                    const half4 h0 = half4(as_type<uchar4>((wv.x >> sh) & 0x0f0f0f0fu));
                    const half4 h1 = half4(as_type<uchar4>((wv.y >> sh) & 0x0f0f0f0fu));
                    const half4 h2 = half4(as_type<uchar4>((wv.z >> sh) & 0x0f0f0f0fu));
                    const half4 h3 = half4(as_type<uchar4>((wv.w >> sh) & 0x0f0f0f0fu));
                    ct_b[0]  = h0.x; ct_b[1]  = h0.y; ct_b[2]  = h0.z; ct_b[3]  = h0.w;
                    ct_b[4]  = h1.x; ct_b[5]  = h1.y; ct_b[6]  = h1.z; ct_b[7]  = h1.w;
                    ct_b[8]  = h2.x; ct_b[9]  = h2.y; ct_b[10] = h2.z; ct_b[11] = h2.w;
                    ct_b[12] = h3.x; ct_b[13] = h3.y; ct_b[14] = h3.z; ct_b[15] = h3.w;

                    const ulong a_off = a_g + ulong(hk * 32u + t * 16u);
                    const half4 a0 = *reinterpret_cast<device const half4*>(a_row0 + a_off);
                    const half4 a1 = *reinterpret_cast<device const half4*>(a_row1 + a_off);
                    ct_a[0] = a0.x; ct_a[1] = a0.y; ct_a[2] = a0.z; ct_a[3] = a0.w;
                    ct_a[4] = a1.x; ct_a[5] = a1.y; ct_a[6] = a1.z; ct_a[7] = a1.w;

                    if (hk == 0u && t == 0u) {
                        op_set.run(ct_a, ct_b, acc0);
                    } else {
                        op_acc.run(ct_a, ct_b, acc0);
                    }
                }
            }

            const ulong sc_base = ulong(g) * ulong(storage_rows);
            const uint4 sb0 = m_blk[ulong(g) * 8ul];
            const uint4 sb1 = m_blk[ulong(g) * 8ul + 4ul];
            const float sum00 = x_scales[sc_base + ulong(m00)].y;
            const float sum01 = x_scales[sc_base + ulong(m01)].y;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint w_lo_m = sb0[c];
                const float sw_lo = as_type<float>(w_lo_m << 16u);
                const float bw_lo = as_type<float>(w_lo_m & 0xffff0000u);
                cf0[c]      = fma(sw_lo, acc0[c],      fma(bw_lo, sum00, cf0[c]));
                cf0[4 + c]  = fma(sw_lo, acc0[4 + c],  fma(bw_lo, sum01, cf0[4 + c]));

                const uint w_hi_m = sb1[c];
                const float sw_hi = as_type<float>(w_hi_m << 16u);
                const float bw_hi = as_type<float>(w_hi_m & 0xffff0000u);
                cf0[8 + c]  = fma(sw_hi, acc0[8 + c],  fma(bw_hi, sum00, cf0[8 + c]));
                cf0[12 + c] = fma(sw_hi, acc0[12 + c], fma(bw_hi, sum01, cf0[12 + c]));
            }
        }
    }
}

template <uint EPI>
kernel void q4_matmul_w4a16_mxu_m16_impl(device const half* x_half [[buffer(0)]],
                                         device const float2* x_scales [[buffer(1)]],
                                         device const uint4* w_packed [[buffer(2)]],
                                         device const uint4* w_meta [[buffer(3)]],
                                         device void* out_raw [[buffer(4)]],
                                         device const uint* out_signs [[buffer(5)]],
                                         device const ushort* out_bias [[buffer(6)]],
                                         constant uint4& dims [[buffer(7)]],
                                         constant uint4& opts [[buffer(8)]],
                                         uint2 tgpig [[threadgroup_position_in_grid]],
                                         ushort sg [[simdgroup_index_in_threadgroup]],
                                         ushort lane [[thread_index_in_simdgroup]]) {
    const uint rows = dims.x;
    const uint out_features = dims.y;
    const uint in_features = dims.z;
    const uint storage_rows = dims.w;
    const uint out_stride = opts.x;
    const uint k_groups_total = opts.y;
    const uint flags = opts.z;
    const uint n_block = opts.w + tgpig.x;
    const uint col_base = n_block * 32u;
    const uint row_base = tgpig.y * 16u;
    if (row_base >= rows || col_base >= out_features) {
        return;
    }

    threadgroup float4 shared_tile[4][128];
    float cf0[MXU_ELEMS];
    mxu_q4g64_f16_sg_16x32_splitk<4u>(
        x_half, x_scales, w_packed, w_meta,
        rows, in_features, storage_rows, k_groups_total,
        row_base, n_block, uint(sg), (flags & 8u) != 0u, lane, cf0);

    mxu_reduce_write_m16_sk4<EPI>(
        cf0, shared_tile, row_base, col_base, rows, out_features, out_stride, flags,
        sg, lane, out_signs, out_bias, out_raw);
}

template <uint EPI>
kernel void q4_matmul_w4a16_mxu_m16_sk8_impl(device const half* x_half [[buffer(0)]],
                                             device const float2* x_scales [[buffer(1)]],
                                             device const uint4* w_packed [[buffer(2)]],
                                             device const uint4* w_meta [[buffer(3)]],
                                             device void* out_raw [[buffer(4)]],
                                             device const uint* out_signs [[buffer(5)]],
                                             device const ushort* out_bias [[buffer(6)]],
                                             constant uint4& dims [[buffer(7)]],
                                             constant uint4& opts [[buffer(8)]],
                                             uint2 tgpig [[threadgroup_position_in_grid]],
                                             ushort sg [[simdgroup_index_in_threadgroup]],
                                             ushort lane [[thread_index_in_simdgroup]]) {
    const uint rows = dims.x;
    const uint out_features = dims.y;
    const uint in_features = dims.z;
    const uint storage_rows = dims.w;
    const uint out_stride = opts.x;
    const uint k_groups_total = opts.y;
    const uint flags = opts.z;
    const uint n_block = opts.w + tgpig.x;
    const uint col_base = n_block * 32u;
    const uint row_base = tgpig.y * 16u;
    if (row_base >= rows || col_base >= out_features) {
        return;
    }

    threadgroup float4 shared_half[8][64];
    float cf0[MXU_ELEMS];
    mxu_q4g64_f16_sg_16x32_splitk<8u>(
        x_half, x_scales, w_packed, w_meta,
        rows, in_features, storage_rows, k_groups_total,
        row_base, n_block, uint(sg), (flags & 8u) != 0u, lane, cf0);

    mxu_reduce_write_m16_sk8<EPI>(
        cf0, shared_half, row_base, col_base, rows, out_features, out_stride, flags,
        sg, lane, out_signs, out_bias, out_raw);
}

// Cross-threadgroup 8-way Split-K (`grid = (ceil_div(out_features, 32), 8, 1)`, `TG = 128`)
// exact-FP16 (`W4A16`) `BM = 16, BN = 32` partial matmul (`rows <= 16`) for narrow projections
// (`ceil_div(out_features, 32) <= 16`) that would starve a 40-core GPU under single-Y-tile
// in-TG Split-K. Each of the 8 Y-slabs uses 4 simdgroups (`32` total K-slices) and writes
// `[8, rows, out_stride]` FP32 partials into `part_out`.
kernel void q4_matmul_w4a16_mxu_m16_sk8_part(device const half* x_half [[buffer(0)]],
                                             device const float2* x_scales [[buffer(1)]],
                                             device const uint4* w_packed [[buffer(2)]],
                                             device const uint4* w_meta [[buffer(3)]],
                                             device float* part_out [[buffer(4)]],
                                             constant uint4& dims [[buffer(5)]],
                                             constant uint4& opts [[buffer(6)]],
                                             uint2 tgpig [[threadgroup_position_in_grid]],
                                             ushort sg [[simdgroup_index_in_threadgroup]],
                                             ushort lane [[thread_index_in_simdgroup]]) {
    const uint rows = dims.x;
    const uint out_features = dims.y;
    const uint in_features = dims.z;
    const uint storage_rows = dims.w;
    const uint out_stride = opts.x;
    const uint k_groups_total = opts.y;
    const uint n_block = opts.w + tgpig.x;
    const uint ks = tgpig.y;
    const uint col_base = n_block * 32u;
    if (rows == 0u || rows > 16u || ks >= 8u || col_base >= out_features) {
        return;
    }

    threadgroup float4 shared_tile[4][128];
    float cf0[MXU_ELEMS];
    mxu_q4g64_f16_sg_16x32_splitk<32u>(
        x_half, x_scales, w_packed, w_meta,
        rows, in_features, storage_rows, k_groups_total,
        0u, n_block, ks * 4u + uint(sg), false, lane, cf0);

    device void* slab_out = part_out + ulong(ks) * ulong(rows) * ulong(out_stride);
    mxu_reduce_write_m16_sk4<0u>(
        cf0, shared_tile, 0u, col_base, rows, out_features, out_stride, 0u,
        sg, lane, nullptr, nullptr, slab_out);
}

// Fused multi-row (`BM = 16`, `num_streams == 4`, `hidden_size % 64 == 0`) exact-FP16 (`W4A16`)
// `Q4G64` `hc_up` projection + 4-stream sigmoid-gated mix (`mixed_out` FP32 + optional
// `(mixed_half, mixed_scales)` FP16+sum64 for the downstream sublayer's W4A16 projection).
// Grid: `(hidden_size / 64, ceil_div(rows, 16), 1)`, Threadgroup: `(256, 1, 1)` (`8` simdgroups:
// `sg = stream * 2 + sub_block`, 1 single barrier, zero intermediate `up_raw` DRAM round-trip).
kernel void hc_up_gated_mix_w4a16_mxu_m16(device const half* down_half [[buffer(0)]],
                                          device const float2* down_scales [[buffer(1)]],
                                          device const uint4* w_packed [[buffer(2)]],
                                          device const uint4* w_meta [[buffer(3)]],
                                          device const float4* normed [[buffer(4)]],
                                          device float4* mixed_out [[buffer(5)]],
                                          device half* mixed_half [[buffer(6)]],
                                          device float2* mixed_scales [[buffer(7)]],
                                          constant uint4& dims [[buffer(8)]], // (rows, hidden_size, lowrank, down_storage_rows)
                                          constant uint4& opts [[buffer(9)]], // (k_groups_total, mixed_storage_rows, flags, inv_num_streams_bits)
                                          uint2 tgpig [[threadgroup_position_in_grid]],
                                          ushort sg [[simdgroup_index_in_threadgroup]],
                                          ushort lane [[thread_index_in_simdgroup]]) {
    const uint rows = dims.x;
    const uint hidden_size = dims.y;
    const uint lowrank = dims.z;
    const uint down_storage_rows = dims.w;
    const uint k_groups_total = opts.x;
    const uint mixed_storage_rows = opts.y;
    const uint flags = opts.z;
    const float inv_num_streams = as_type<float>(opts.w);

    const uint g64 = tgpig.x;
    const uint row_base = tgpig.y * 16u;
    const uint hidden_groups64 = hidden_size >> 6u;
    if (row_base >= rows || g64 >= hidden_groups64) {
        return;
    }

    const uint s = uint(sg) >> 1u;
    const uint sub_b = uint(sg) & 1u;
    const uint hidden_blocks32 = hidden_size >> 5u;
    const uint n_block = s * hidden_blocks32 + g64 * 2u + sub_b;

    float cf0[MXU_ELEMS];
    mxu_q4g64_f16_sg_16x32_splitk<1u>(
        down_half, down_scales, w_packed, w_meta,
        rows, lowrank, down_storage_rows, k_groups_total,
        row_base, n_block, 0u, false, lane, cf0);

    threadgroup float4 shared_gated[4][256];
    const short2 coord = mxu_coord(lane);
    const uint cx = uint(coord.x >> 2);
    const uint cy = uint(coord.y);
    const uint quads = hidden_size >> 2u;
    const uint q_sub = g64 * 16u + sub_b * 8u;
    const uint c_swz0 = (sub_b * 8u + cx) ^ cy;
    const uint c_swz1 = (sub_b * 8u + 4u + cx) ^ cy;

    const uint r0 = row_base + cy;
    if (r0 < rows) {
        const ulong n_base0 = (ulong(r0) * 4ul + ulong(s)) * ulong(quads);
        const float4 up00 = float4(cf0[0], cf0[1], cf0[2], cf0[3]);
        const float4 up01 = float4(cf0[8], cf0[9], cf0[10], cf0[11]);
        shared_gated[s][cy * 16u + c_swz0] = (1.0f / (1.0f + exp(-up00))) * normed[n_base0 + ulong(q_sub + cx)];
        shared_gated[s][cy * 16u + c_swz1] = (1.0f / (1.0f + exp(-up01))) * normed[n_base0 + ulong(q_sub + 4u + cx)];
    }
    const uint r1 = row_base + 8u + cy;
    if (r1 < rows) {
        const ulong n_base1 = (ulong(r1) * 4ul + ulong(s)) * ulong(quads);
        const float4 up10 = float4(cf0[4], cf0[5], cf0[6], cf0[7]);
        const float4 up11 = float4(cf0[12], cf0[13], cf0[14], cf0[15]);
        shared_gated[s][(8u + cy) * 16u + c_swz0] = (1.0f / (1.0f + exp(-up10))) * normed[n_base1 + ulong(q_sub + cx)];
        shared_gated[s][(8u + cy) * 16u + c_swz1] = (1.0f / (1.0f + exp(-up11))) * normed[n_base1 + ulong(q_sub + 4u + cx)];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint tid = uint(sg) * 32u + uint(lane);
    const uint r_local = tid >> 4u;
    const ushort sub = ushort(tid & 15u);
    const uint row = row_base + r_local;
    if (row < rows) {
        const uint swz = r_local * 16u + (uint(sub) ^ (r_local & 7u));
        const float4 mixed4 = (((shared_gated[0][swz] + shared_gated[1][swz])
                              + shared_gated[2][swz]) + shared_gated[3][swz]) * inv_num_streams;
        mixed_out[ulong(row) * ulong(quads) + ulong(g64 * 16u + uint(sub))] = mixed4;
        if ((flags & 2u) != 0u) {
            mxu_store_f16_g64_sub16(
                mixed4, row, hidden_size, mixed_storage_rows, g64, sub, mixed_half, mixed_scales);
        }
    }
}

// Low-SRAM (`8 KiB` vs `16 KiB`) specialization of `hc_up_gated_mix_w4a16_mxu_m16`
// for `rows <= 8`: halves threadgroup SRAM to double GPU core occupancy on speculative
// verify steps (`W <= 8`) and eliminates dead `row >= 8` epilogue work.
kernel void hc_up_gated_mix_w4a16_mxu_m16_r8(device const half* down_half [[buffer(0)]],
                                             device const float2* down_scales [[buffer(1)]],
                                             device const uint4* w_packed [[buffer(2)]],
                                             device const uint4* w_meta [[buffer(3)]],
                                             device const float4* normed [[buffer(4)]],
                                             device float4* mixed_out [[buffer(5)]],
                                             device half* mixed_half [[buffer(6)]],
                                             device float2* mixed_scales [[buffer(7)]],
                                             constant uint4& dims [[buffer(8)]],
                                             constant uint4& opts [[buffer(9)]],
                                             uint2 tgpig [[threadgroup_position_in_grid]],
                                             ushort sg [[simdgroup_index_in_threadgroup]],
                                             ushort lane [[thread_index_in_simdgroup]]) {
    const uint rows = dims.x;
    const uint hidden_size = dims.y;
    const uint lowrank = dims.z;
    const uint down_storage_rows = dims.w;
    const uint k_groups_total = opts.x;
    const uint mixed_storage_rows = opts.y;
    const uint flags = opts.z;
    const float inv_num_streams = as_type<float>(opts.w);

    const uint g64 = tgpig.x;
    const uint hidden_groups64 = hidden_size >> 6u;
    if (rows == 0u || rows > 8u || g64 >= hidden_groups64) {
        return;
    }

    const uint s = uint(sg) >> 1u;
    const uint sub_b = uint(sg) & 1u;
    const uint hidden_blocks32 = hidden_size >> 5u;
    const uint n_block = s * hidden_blocks32 + g64 * 2u + sub_b;

    float cf0[MXU_ELEMS];
    mxu_q4g64_f16_sg_16x32_splitk<1u>(
        down_half, down_scales, w_packed, w_meta,
        rows, lowrank, down_storage_rows, k_groups_total,
        0u, n_block, 0u, false, lane, cf0);

    threadgroup float4 shared_gated[4][128];
    const short2 coord = mxu_coord(lane);
    const uint cx = uint(coord.x >> 2);
    const uint cy = uint(coord.y);
    const uint quads = hidden_size >> 2u;
    const uint q_sub = g64 * 16u + sub_b * 8u;
    const uint c_swz0 = (sub_b * 8u + cx) ^ cy;
    const uint c_swz1 = (sub_b * 8u + 4u + cx) ^ cy;

    if (cy < rows) {
        const ulong n_base0 = (ulong(cy) * 4ul + ulong(s)) * ulong(quads);
        const float4 up00 = float4(cf0[0], cf0[1], cf0[2], cf0[3]);
        const float4 up01 = float4(cf0[8], cf0[9], cf0[10], cf0[11]);
        shared_gated[s][cy * 16u + c_swz0] = (1.0f / (1.0f + exp(-up00))) * normed[n_base0 + ulong(q_sub + cx)];
        shared_gated[s][cy * 16u + c_swz1] = (1.0f / (1.0f + exp(-up01))) * normed[n_base0 + ulong(q_sub + 4u + cx)];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint tid = uint(sg) * 32u + uint(lane);
    const uint row = tid >> 4u;
    if (row < rows) {
        const ushort sub = ushort(tid & 15u);
        const uint swz = row * 16u + (uint(sub) ^ (row & 7u));
        const float4 mixed4 = (((shared_gated[0][swz] + shared_gated[1][swz])
                              + shared_gated[2][swz]) + shared_gated[3][swz]) * inv_num_streams;
        mixed_out[ulong(row) * ulong(quads) + ulong(g64 * 16u + uint(sub))] = mixed4;
        if ((flags & 2u) != 0u) {
            mxu_store_f16_g64_sub16(
                mixed4, row, hidden_size, mixed_storage_rows, g64, sub, mixed_half, mixed_scales);
        }
    }
}

template <uint EPI>
kernel void q4_matmul_w4a16_mxu_m32_impl(device const half* x_half [[buffer(0)]],
                                         device const float2* x_scales [[buffer(1)]],
                                         device const uint4* w_packed [[buffer(2)]],
                                         device const uint4* w_meta [[buffer(3)]],
                                         device void* out_raw [[buffer(4)]],
                                         device const uint* out_signs [[buffer(5)]],
                                         device const ushort* out_bias [[buffer(6)]],
                                         constant uint4& dims [[buffer(7)]],
                                         constant uint4& opts [[buffer(8)]],
                                         uint2 tgpig [[threadgroup_position_in_grid]],
                                         ushort sg [[simdgroup_index_in_threadgroup]],
                                         ushort lane [[thread_index_in_simdgroup]]) {
    const uint rows = dims.x;
    const uint out_features = dims.y;
    const uint in_features = dims.z;
    const uint storage_rows = dims.w;
    const uint out_stride = opts.x;
    const uint k_groups_total = opts.y;
    const uint flags = opts.z;
    const uint n_block = opts.w + tgpig.x;
    const uint col_base = n_block * 32u;
    const uint m_sg = uint(sg >> 1u);
    const uint k_sg = uint(sg & 1u);
    const uint row_base = tgpig.y * 32u + m_sg * 16u;
    if (tgpig.y * 32u >= rows || col_base >= out_features) {
        return;
    }

    threadgroup float4 shared_cf[2 * 4 * 32];
    float cf0[MXU_ELEMS];
    if (row_base < rows) {
        mxu_q4g64_f16_sg_16x32_splitk<2u>(
            x_half, x_scales, w_packed, w_meta,
            rows, in_features, storage_rows, k_groups_total,
            row_base, n_block, k_sg, (flags & 8u) != 0u, lane, cf0);
    } else {
        #pragma unroll
        for (int e = 0; e < MXU_ELEMS; ++e) {
            cf0[e] = 0.0f;
        }
    }

    if (k_sg == 1u) {
        const uint base = m_sg * 128u + uint(lane);
        shared_cf[base +  0u] = float4(cf0[0],  cf0[1],  cf0[2],  cf0[3]);
        shared_cf[base + 32u] = float4(cf0[4],  cf0[5],  cf0[6],  cf0[7]);
        shared_cf[base + 64u] = float4(cf0[8],  cf0[9],  cf0[10], cf0[11]);
        shared_cf[base + 96u] = float4(cf0[12], cf0[13], cf0[14], cf0[15]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (k_sg == 0u && row_base < rows) {
        const uint base = m_sg * 128u + uint(lane);
        const float4 p0 = shared_cf[base +  0u];
        const float4 p1 = shared_cf[base + 32u];
        const float4 p2 = shared_cf[base + 64u];
        const float4 p3 = shared_cf[base + 96u];
        cf0[0]  += p0.x; cf0[1]  += p0.y; cf0[2]  += p0.z; cf0[3]  += p0.w;
        cf0[4]  += p1.x; cf0[5]  += p1.y; cf0[6]  += p1.z; cf0[7]  += p1.w;
        cf0[8]  += p2.x; cf0[9]  += p2.y; cf0[10] += p2.z; cf0[11] += p2.w;
        cf0[12] += p3.x; cf0[13] += p3.y; cf0[14] += p3.z; cf0[15] += p3.w;

        const short2 coord = mxu_coord(lane);
        mxu_write_frag16_reg<EPI>(
            cf0, row_base, col_base, rows, out_features, out_stride, flags,
            uint(coord.x >> 2), uint(coord.y), lane, out_signs, out_bias, out_raw);
    }
}

/// High-reuse exact-FP16 (`W4A16`) `32x32` simdgroup accumulator over `Q4G64`
/// `MxuQ4Weight` (`ZP = false`) tiles (`0 B` TG SRAM). Loads `ct_a` with the
/// permutation-invariant `lane_a_off` stride matching `q4_repack_w4a8_mxu_g64`'s
/// even/odd nibble interleave, and clamps tail rows cleanly for arbitrary `rows`.
template <uint EPI>
__attribute__((always_inline)) static inline void mxu_q4g64_f16_sg_32x32_dma(
    device const half* x_half,
    device const float2* x_scales,
    device const uint4* w_packed,
    device const uint4* w_meta,
    device void* out_raw,
    device const uint* out_signs,
    device const ushort* out_bias,
    uint rows,
    uint out_features,
    uint in_features,
    uint storage_rows,
    uint out_stride,
    uint k_groups_total,
    uint flags,
    uint row_base,
    uint n_block,
    ushort lane
) {
    const uint col_base = n_block * 32u;
    if (row_base >= rows || col_base >= out_features) {
        return;
    }
    const short2 coord = mxu_coord(lane);
    const uint cx = uint(coord.x >> 2);
    const uint cy = uint(coord.y);
    const uint pair_off = cx >> 1u;
    const bool odd = (cx & 1u) != 0u;
    const uint lane_a_off = (odd ? 8u : 0u) + pair_off * 4u;

    const uint k_groups = in_features >> 6u;
    constexpr auto desc_set = matmul2d_descriptor(
        32, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_acc = matmul2d_descriptor(
        32, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_set, execution_simdgroup> op_set;
    matmul2d<desc_acc, execution_simdgroup> op_acc;

    using ct_a_t = decltype(op_set.template get_left_input_cooperative_tensor<half, half, float>());
    using ct_b_t = decltype(op_set.template get_right_input_cooperative_tensor<half, half, float>());
    auto ct_a = op_set.template get_left_input_cooperative_tensor<half, half, float>();
    auto ct_b = op_set.template get_right_input_cooperative_tensor<half, half, float>();
    auto ct_c = op_set.template get_destination_cooperative_tensor<ct_a_t, ct_b_t, float>();

    float cf[32];
    #pragma unroll
    for (int e = 0; e < 32; ++e) {
        cf[e] = 0.0f;
    }

    const uint m00 = min(row_base + cy, rows - 1u);
    const uint m01 = min(row_base + cy + 8u, rows - 1u);
    const uint m10 = min(row_base + cy + 16u, rows - 1u);
    const uint m11 = min(row_base + cy + 24u, rows - 1u);
    const ushort sd01 = ushort(m01 - m00);
    const ushort sd10 = ushort(m10 - m00);
    const ushort sd11 = ushort(m11 - m00);

    device const half* a_row0 = x_half + ulong(m00) * ulong(in_features) + ulong(lane_a_off);
    device const half* a_row1 = x_half + ulong(m01) * ulong(in_features) + ulong(lane_a_off);
    device const half* a_row2 = x_half + ulong(m10) * ulong(in_features) + ulong(lane_a_off);
    device const half* a_row3 = x_half + ulong(m11) * ulong(in_features) + ulong(lane_a_off);
    device const float2* s_ptr = x_scales + ulong(m00);
    device const uint4* w_ptr = w_packed + ulong(n_block) * ulong(k_groups_total) * 64ul + ulong(lane);
    device const uint4* m_ptr = w_meta + ulong(n_block) * ulong(k_groups_total) * 8ul + ulong(cx);

    #pragma clang loop unroll_count(2)
    for (uint g = 0u; g < k_groups; ++g) {
        #pragma unroll
        for (uint hk = 0u; hk < 2u; ++hk) {
            const uint4 wv = w_ptr[hk * 32u];
            #pragma unroll
            for (uint t = 0u; t < 2u; ++t) {
                const uint sh = 4u * t;
                const half4 h0 = half4(as_type<uchar4>((wv.x >> sh) & 0x0f0f0f0fu));
                const half4 h1 = half4(as_type<uchar4>((wv.y >> sh) & 0x0f0f0f0fu));
                const half4 h2 = half4(as_type<uchar4>((wv.z >> sh) & 0x0f0f0f0fu));
                const half4 h3 = half4(as_type<uchar4>((wv.w >> sh) & 0x0f0f0f0fu));
                ct_b[0]  = h0.x; ct_b[1]  = h0.y; ct_b[2]  = h0.z; ct_b[3]  = h0.w;
                ct_b[4]  = h1.x; ct_b[5]  = h1.y; ct_b[6]  = h1.z; ct_b[7]  = h1.w;
                ct_b[8]  = h2.x; ct_b[9]  = h2.y; ct_b[10] = h2.z; ct_b[11] = h2.w;
                ct_b[12] = h3.x; ct_b[13] = h3.y; ct_b[14] = h3.z; ct_b[15] = h3.w;

                const uint a_off = hk * 32u + t * 16u;
                const half4 a0 = *reinterpret_cast<device const half4*>(a_row0 + a_off);
                const half4 a1 = *reinterpret_cast<device const half4*>(a_row1 + a_off);
                const half4 a2 = *reinterpret_cast<device const half4*>(a_row2 + a_off);
                const half4 a3 = *reinterpret_cast<device const half4*>(a_row3 + a_off);
                ct_a[0]  = a0.x; ct_a[1]  = a0.y; ct_a[2]  = a0.z; ct_a[3]  = a0.w;
                ct_a[4]  = a1.x; ct_a[5]  = a1.y; ct_a[6]  = a1.z; ct_a[7]  = a1.w;
                ct_a[8]  = a2.x; ct_a[9]  = a2.y; ct_a[10] = a2.z; ct_a[11] = a2.w;
                ct_a[12] = a3.x; ct_a[13] = a3.y; ct_a[14] = a3.z; ct_a[15] = a3.w;

                if (hk == 0u && t == 0u) {
                    op_set.run(ct_a, ct_b, ct_c);
                } else {
                    op_acc.run(ct_a, ct_b, ct_c);
                }
            }
        }
        w_ptr += 64;
        a_row0 += 64;
        a_row1 += 64;
        a_row2 += 64;
        a_row3 += 64;

        const uint4 sb0 = m_ptr[0];
        const uint4 sb1 = m_ptr[4];
        m_ptr += 8;
        const float sum00 = s_ptr[0u].y;
        const float sum01 = s_ptr[sd01].y;
        const float sum10 = s_ptr[sd10].y;
        const float sum11 = s_ptr[sd11].y;
        s_ptr += storage_rows;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float sw_lo = as_type<float>(sb0[c] << 16u);
            const float bw_lo = as_type<float>(sb0[c] & 0xffff0000u);
            cf[c]      = fma(sw_lo, ct_c[c],      fma(bw_lo, sum00, cf[c]));
            cf[4 + c]  = fma(sw_lo, ct_c[4 + c],  fma(bw_lo, sum01, cf[4 + c]));
            cf[16 + c] = fma(sw_lo, ct_c[16 + c], fma(bw_lo, sum10, cf[16 + c]));
            cf[20 + c] = fma(sw_lo, ct_c[20 + c], fma(bw_lo, sum11, cf[20 + c]));

            const float sw_hi = as_type<float>(sb1[c] << 16u);
            const float bw_hi = as_type<float>(sb1[c] & 0xffff0000u);
            cf[8 + c]  = fma(sw_hi, ct_c[8 + c],  fma(bw_hi, sum00, cf[8 + c]));
            cf[12 + c] = fma(sw_hi, ct_c[12 + c], fma(bw_hi, sum01, cf[12 + c]));
            cf[24 + c] = fma(sw_hi, ct_c[24 + c], fma(bw_hi, sum10, cf[24 + c]));
            cf[28 + c] = fma(sw_hi, ct_c[28 + c], fma(bw_hi, sum11, cf[28 + c]));
        }
    }

    mxu_write_frag16_reg<EPI>(
        cf, row_base, col_base, rows, out_features, out_stride, flags,
        cx, cy, lane, out_signs, out_bias, out_raw);
    if (row_base + 16u < rows) {
        mxu_write_frag16_reg<EPI>(
            cf + 16, row_base + 16u, col_base, rows, out_features, out_stride, flags,
            cx, cy, lane, out_signs, out_bias, out_raw);
    }
}

/// High-reuse prefill tile `BM = 128, BN = 32` (`4x1` simdgroups = `128` threads, `0 B` SRAM)
/// over exact-FP16 (`W4A16`) `Q4G64` MXU weights.
template <uint EPI>
kernel void q4_matmul_w4a16_mxu_m128_impl(device const half* x_half [[buffer(0)]],
                                          device const float2* x_scales [[buffer(1)]],
                                          device const uint4* w_packed [[buffer(2)]],
                                          device const uint4* w_meta [[buffer(3)]],
                                          device void* out_raw [[buffer(4)]],
                                          device const uint* out_signs [[buffer(5)]],
                                          device const ushort* out_bias [[buffer(6)]],
                                          constant uint4& dims [[buffer(7)]],
                                          constant uint4& opts [[buffer(8)]],
                                          uint2 tgpig [[threadgroup_position_in_grid]],
                                          ushort sg [[simdgroup_index_in_threadgroup]],
                                          ushort lane [[thread_index_in_simdgroup]]) {
    const uint rows = dims.x;
    const uint out_features = dims.y;
    const uint in_features = dims.z;
    const uint storage_rows = dims.w;
    const uint out_stride = opts.x;
    const uint k_groups_total = opts.y;
    const uint flags = opts.z;
    const uint col_blk_off = opts.w;

    const uint col_tiles = (out_features + 31u) >> 5u;
    const uint row_tiles = (rows + 127u) >> 7u;
    const uint walk = (flags >> 8u) & 0xffu;
    uint2 tile;
    if (walk == 0u) {
        tile = tgpig;
        if (tile.x >= col_tiles || tile.y >= row_tiles) {
            return;
        }
    } else {
        const uint at = tgpig.y * walk + tgpig.x;
        if (at >= col_tiles * row_tiles) {
            return;
        }
        tile = mxu_walk_2d(at, col_tiles, row_tiles, walk);
    }
    const uint row_base = tile.y * 128u + uint(sg) * 32u;
    const uint n_block = col_blk_off + tile.x;

    mxu_q4g64_f16_sg_32x32_dma<EPI>(
        x_half, x_scales, w_packed, w_meta, out_raw, out_signs, out_bias,
        rows, out_features, in_features, storage_rows, out_stride, k_groups_total, flags,
        row_base, n_block, lane);
}

/// Fused 1-pass `Q4G64` MXU W4A16 `gate + up + SwiGLU -> f16_g64` verify kernel
/// (`BM = 16, BN = 64, SK = 4`, `128` threads = `4` warps/TG, `8.0 KiB` TG SRAM).
kernel void q4_matmul_w4a16_mxu_gate_up_swiglu_f16_m16_sk4(
    device const half* x_half [[buffer(0)]],
    device const float2* x_scales [[buffer(1)]],
    device const uint4* w_packed [[buffer(2)]],
    device const uint4* w_meta [[buffer(3)]],
    device half* out_half [[buffer(4)]],
    device float2* out_scales [[buffer(5)]],
    constant uint4& dims [[buffer(6)]], // (rows, intermediate, in_features, storage_rows)
    constant uint4& opts [[buffer(7)]], // (k_groups_total, flags, 0, 0)
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
    const uint rows = dims.x;
    const uint intermediate = dims.y;
    const uint in_features = dims.z;
    const uint storage_rows = dims.w;
    const uint k_groups_total = opts.x;
    const uint flags = opts.y;
    const bool spread_k = (flags & 8u) != 0u;

    const uint g_out = tgpig.x;
    const uint row_base = tgpig.y * 16u;
    if (row_base >= rows || g_out * 64u >= intermediate) {
        return;
    }

    const uint inter_blocks = intermediate >> 5u;
    const short2 coord = mxu_coord(lane);
    const uint cx = uint(coord.x >> 2);
    const uint cy = uint(coord.y);

    threadgroup float4 shared_tile[4][128];
    float4 swiglu_lo[2];
    float4 swiglu_hi[2];
    const uint out_r0 = uint(sg) * 4u + uint(lane >> 4u);
    const uint out_r1 = out_r0 + 2u;
    const uint sub16 = uint(lane & 15u);
    const uint half_c = sub16 & 7u;

    #pragma unroll
    for (uint h = 0u; h < 2u; ++h) {
        const uint gate_blk = g_out * 2u + h;
        const uint up_blk = inter_blocks + gate_blk;

        float cf_g[MXU_ELEMS];
        mxu_q4g64_f16_sg_16x32_splitk<4u>(
            x_half, x_scales, w_packed, w_meta,
            rows, in_features, storage_rows, k_groups_total,
            row_base, gate_blk, uint(sg), spread_k, lane, cf_g);

        shared_tile[sg][cy * 8u + (cx ^ cy)]              = float4(cf_g[0],  cf_g[1],  cf_g[2],  cf_g[3]);
        shared_tile[sg][cy * 8u + ((4u + cx) ^ cy)]       = float4(cf_g[8],  cf_g[9],  cf_g[10], cf_g[11]);
        shared_tile[sg][(8u + cy) * 8u + (cx ^ cy)]       = float4(cf_g[4],  cf_g[5],  cf_g[6],  cf_g[7]);
        shared_tile[sg][(8u + cy) * 8u + ((4u + cx) ^ cy)] = float4(cf_g[12], cf_g[13], cf_g[14], cf_g[15]);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float4 g0 = float4(0.0f);
        float4 g1 = float4(0.0f);
        if ((sub16 >> 3u) == h) {
            const uint idx0 = out_r0 * 8u + (half_c ^ (out_r0 & 7u));
            const uint idx1 = out_r1 * 8u + (half_c ^ (out_r1 & 7u));
            g0 = (shared_tile[0][idx0] + shared_tile[1][idx0])
               + (shared_tile[2][idx0] + shared_tile[3][idx0]);
            g1 = (shared_tile[0][idx1] + shared_tile[1][idx1])
               + (shared_tile[2][idx1] + shared_tile[3][idx1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float cf_u[MXU_ELEMS];
        mxu_q4g64_f16_sg_16x32_splitk<4u>(
            x_half, x_scales, w_packed, w_meta,
            rows, in_features, storage_rows, k_groups_total,
            row_base, up_blk, uint(sg), spread_k, lane, cf_u);

        shared_tile[sg][cy * 8u + (cx ^ cy)]              = float4(cf_u[0],  cf_u[1],  cf_u[2],  cf_u[3]);
        shared_tile[sg][cy * 8u + ((4u + cx) ^ cy)]       = float4(cf_u[8],  cf_u[9],  cf_u[10], cf_u[11]);
        shared_tile[sg][(8u + cy) * 8u + (cx ^ cy)]       = float4(cf_u[4],  cf_u[5],  cf_u[6],  cf_u[7]);
        shared_tile[sg][(8u + cy) * 8u + ((4u + cx) ^ cy)] = float4(cf_u[12], cf_u[13], cf_u[14], cf_u[15]);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if ((sub16 >> 3u) == h) {
            const uint idx0 = out_r0 * 8u + (half_c ^ (out_r0 & 7u));
            const uint idx1 = out_r1 * 8u + (half_c ^ (out_r1 & 7u));
            const float4 u0 = (shared_tile[0][idx0] + shared_tile[1][idx0])
                            + (shared_tile[2][idx0] + shared_tile[3][idx0]);
            const float4 u1 = (shared_tile[0][idx1] + shared_tile[1][idx1])
                            + (shared_tile[2][idx1] + shared_tile[3][idx1]);
            swiglu_lo[h] = (g0 / (1.0f + fast::exp(-g0))) * u0;
            swiglu_hi[h] = (g1 / (1.0f + fast::exp(-g1))) * u1;
        }
        if (h == 0u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const float4 xv0 = (sub16 < 8u) ? swiglu_lo[0] : swiglu_lo[1];
    const float4 xv1 = (sub16 < 8u) ? swiglu_hi[0] : swiglu_hi[1];
    const uint m0 = row_base + out_r0;
    if (m0 < rows) {
        mxu_store_f16_g64_sub16(xv0, m0, intermediate, storage_rows, g_out, ushort(sub16), out_half, out_scales);
    }
    const uint m1 = row_base + out_r1;
    if (m1 < rows) {
        mxu_store_f16_g64_sub16(xv1, m1, intermediate, storage_rows, g_out, ushort(sub16), out_half, out_scales);
    }
}

#define INST_MXU_W4A16(FN, BASE) \
    template [[host_name(BASE)]]         kernel void FN<0u>(device const half*, device const float2*, device const uint4*, device const uint4*, device void*, device const uint*, device const ushort*, constant uint4&, constant uint4&, uint2, ushort, ushort); \
    template [[host_name(BASE "_bf16")]] kernel void FN<1u>(device const half*, device const float2*, device const uint4*, device const uint4*, device void*, device const uint*, device const ushort*, constant uint4&, constant uint4&, uint2, ushort, ushort); \
    template [[host_name(BASE "_add")]]  kernel void FN<2u>(device const half*, device const float2*, device const uint4*, device const uint4*, device void*, device const uint*, device const ushort*, constant uint4&, constant uint4&, uint2, ushort, ushort);

INST_MXU_W4A16(q4_matmul_w4a16_mxu_m16_impl,     "q4_matmul_w4a16_mxu_m16")
INST_MXU_W4A16(q4_matmul_w4a16_mxu_m16_sk8_impl, "q4_matmul_w4a16_mxu_m16_sk8")
INST_MXU_W4A16(q4_matmul_w4a16_mxu_m32_impl,     "q4_matmul_w4a16_mxu_m32")
INST_MXU_W4A16(q4_matmul_w4a16_mxu_m128_impl,    "q4_matmul_w4a16_mxu_m128")

#undef INST_MXU_W4A16

// ---------------------------------------------------------------------------
// 5. Apple10+ Metal 4 `matmul2d` Paged Causal Prefill FlashAttention
// ---------------------------------------------------------------------------
//
// Generic paged causal GQA prefill FlashAttention (`head_dim` in `{128, 256}`,
// `KvFormat` in `{Bf16, Int8}`, `page_size % 32 == 0`):
// - `KV_FMT_BF16` (`10.1 KiB` / `6.1 KiB` static threadgroup memory -> `3-5 TGs/core`):
//   streams `bfloat` `K[32, HD]` and `V[32, HD]` directly out of `KvPagePool` via
//   hardware `tensor` DMA (`0` `kv_tile` staging, `0` manual `ushort4` unpack, `3`
//   barriers per 32-key tile, and monotonic-max conditional output rescaling).
// - `KV_FMT_INT8` (`25.9 KiB` / `14.1 KiB` static threadgroup memory):
//   dequantizes `int8` `K`/`V` into `kv_tile[32, HD]` `bfloat` and executes full-width
//   `K = HD` `matmul2d` cooperative tensor contractions.

struct TensorPrefillPagedAttnParams {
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

/// Pre-quantize BF16 paged KV keys (`[kheads, pad32(total_kv), head_dim]`) once per layer
/// so all `q_blocks` (`up to 96x`) stream contiguous `int8_t` `K` (`2 x int4` loads/thread)
/// instead of repeating `BF16 -> FP32 -> INT8` quantization `96x`.
kernel void attention_prefill_quant_k_paged_bf16(device const uchar* pool [[buffer(0)]],
                                                 device const uint* page_table [[buffer(1)]],
                                                 device char* k_i8_out [[buffer(2)]],
                                                 device float* k_scales_out [[buffer(3)]],
                                                 constant TensorPrefillPagedAttnParams& p [[buffer(4)]],
                                                 uint2 tgpig [[threadgroup_position_in_grid]],
                                                 ushort sg [[simdgroup_index_in_threadgroup]],
                                                 ushort lane [[thread_index_in_simdgroup]]) {
    const uint total_kv = p.offset + p.tokens;
    const uint total_kv_pad = (total_kv + 31u) & ~31u;
    const uint flat = tgpig.x * 4u + uint(sg);
    if (flat >= total_kv_pad * p.kheads || (p.head_dim != 128u && p.head_dim != 256u)) {
        return;
    }
    const uint kvh = flat / total_kv_pad;
    const uint kt = flat % total_kv_pad;
    const uint hd = p.head_dim;
    device char4* kdst = reinterpret_cast<device char4*>(k_i8_out + ulong(flat) * ulong(hd));
    if (kt >= total_kv) {
        if (lane == 0u) {
            k_scales_out[flat] = 0.0f;
        }
        kdst[lane] = char4(0);
        if (hd == 256u) {
            kdst[32u + lane] = char4(0);
        }
        return;
    }
    const uint phys = page_table[kt / p.page_size];
    const uint in_page = kt % p.page_size;
    const ulong hbytes = ulong(hd) * 2ul;
    const ulong base_slot = ulong(phys) * p.slot_bytes + ulong(in_page * p.kheads + kvh) * hbytes;
    device const ushort4* ksrc = reinterpret_cast<device const ushort4*>(pool + base_slot + ulong(p.k_offset));

    const float4 f0 = as_type<float4>(uint4(ksrc[lane]) << 16u);
    const float4 a0 = fabs(f0);
    float k_amax = max(max(a0.x, a0.y), max(a0.z, a0.w));
    float4 f1 = float4(0.0f);
    if (hd == 256u) {
        f1 = as_type<float4>(uint4(ksrc[32u + lane]) << 16u);
        const float4 a1 = fabs(f1);
        k_amax = max(k_amax, max(max(a1.x, a1.y), max(a1.z, a1.w)));
    }
    k_amax = simd_max(k_amax);
    const float k_inv = (k_amax > 0x1p-100f) ? (127.0f / k_amax) : 0.0f;
    if (lane == 0u) {
        k_scales_out[flat] = (k_amax > 0x1p-100f) ? (k_amax * (1.0f / 127.0f)) : 0.0f;
    }
    kdst[lane] = char4(int4(clamp(rint(f0 * k_inv), float4(-127.0f), float4(127.0f))));
    if (hd == 256u) {
        kdst[32u + lane] = char4(int4(clamp(rint(f1 * k_inv), float4(-127.0f), float4(127.0f))));
    }
}

// Compile-time element indices `0..63` for `64`-element `cooperative_tensor` loads,
// stores, and rescales (`16 x 128` tiles per simdgroup). The Metal 4 compiler keeps a
// runtime `get_capacity()` loop as `!llvm.loop`, which blocks register promotion.
#define NN_ATTN_CT8(M, B) \
    M((B) + 0) M((B) + 1) M((B) + 2) M((B) + 3) \
    M((B) + 4) M((B) + 5) M((B) + 6) M((B) + 7)
#define NN_ATTN_CT64(M) \
    NN_ATTN_CT8(M, 0)  NN_ATTN_CT8(M, 8)  NN_ATTN_CT8(M, 16) NN_ATTN_CT8(M, 24) \
    NN_ATTN_CT8(M, 32) NN_ATTN_CT8(M, 40) NN_ATTN_CT8(M, 48) NN_ATTN_CT8(M, 56)

// `10.38 KiB` (`<= 10.66 KiB` -> `3` TGs/core = `24` warps/core) multiplexed stage for
// `attention_prefill_tensor_paged_bf16_core` (`BQ = 64`, `BK = 32`):
// - `k_i8[DepthSlices * BK * SliceD]` (`8 KiB`) stages coalesced per-key INT8 K for `127 TFLOPS` `qk_i8`
//   when no pre-quantized `K` workspace is bound
// - `sc_exch[NumBands * 128]` (`8 KiB`) exchanges `(ch=0 <-> ch=1)` partial score rows
// - `p_hi[BQ * 16]` (`2 KiB`, unioned after `sc_exch` read barrier) stages the upper 16-col probability half
//   for direct `tensor(device bfloat*, ...)` `V` DMA
// - `v_half` (`8 KiB`) is used only on the final partial tail tile (`tile_len < 32`)
// - `q_sc_init[BQ]` holds per-row `Q` scales at entry and Split-KV running maxima at exit
template <ushort HD>
union Bf16AttnStage {
    float  q_sc_init[64];
    int8_t k_i8[uint(HD) * 32u];
    int4   sc_exch[(HD == 256u) ? 512u : 1u];
    bfloat p_hi[64u * 16u];
    bfloat v_half[uint(HD) * 16u];
};

// Shared Apple10+ Metal 4 core for unsplit and Split-KV `BF16` paged causal prefill
// FlashAttention with `INT8` `QK^T` (`qk_i8`, `127 TFLOPS`) and direct-DMA `bfloat` `V`.
// - `PrequantOnly = false`: chooses at run time between the pre-quantized `K` workspace
//   (`p._pad & 1`) and inline per-tile `BF16 -> INT8` `K` quantization.
// - `PrequantOnly = true`: always streams the pre-quantized `int8_t` `K` workspace written by
//   `attention_prefill_quant_k_paged_bf16`. Dropping the inline path frees enough registers to
//   keep the `64`-element `out_acc` register-resident via `NN_ATTN_CT64` at `3` TGs/core.
// - `SplitKv = true`: `split = group.y / num_q_blocks` (outer), `qb` (inner) SLC-coherent launch
//   order over KV chunks `[split * chunk, (split + 1) * chunk)`, writing unnormalized partial
//   outputs plus base-2 `(running_max, running_sum)` for `attention_tensor_split_combine`.
template <ushort HD, bool PrequantOnly, bool SplitKv>
static inline __attribute__((always_inline)) void attention_prefill_tensor_paged_bf16_core(
    device const float* q,
    device const uchar* pool,
    device const uint* page_table,
    device float* out,
    device float* meta,
    constant TensorPrefillPagedAttnParams& p,
    device const uchar* k_i8_pre,
    device const float* k_scales_pre,
    threadgroup Bf16AttnStage<HD>& stage,
    threadgroup bfloat* smem_p,
    threadgroup float* k_scales,
    threadgroup float* row_meta,
    threadgroup uint& tg_any_rescale,
    uint2 group,
    uint tid) {
    constexpr ushort BQ = 64u;
    constexpr ushort BK = 32u;
    constexpr ushort SliceD = 128u;
    constexpr ushort DepthSlices = HD / SliceD;
    constexpr ushort NumBands = 4u;
    constexpr ushort Threads = NumBands * DepthSlices * 32u;
    constexpr float LOG2E = 1.4426950408889634f;

    const uint gqa = p.qheads / p.kheads;
    const uint total_q_rows = p.tokens * gqa;
    const uint num_q_blocks = (total_q_rows + uint(BQ) - 1u) / uint(BQ);
    if (group.x >= p.kheads || p.head_dim != uint(HD)) {
        return;
    }
    uint qb = 0u;
    uint split = 0u;
    if constexpr (SplitKv) {
        if (num_q_blocks == 0u || p.page_size < uint(BK) || (p.page_size % uint(BK)) != 0u
            || (p.chunk % uint(BK)) != 0u) {
            return;
        }
        split = group.y / num_q_blocks;
        qb = num_q_blocks - 1u - (group.y % num_q_blocks);
        if (split >= max(p.splits, 1u)) {
            return;
        }
    } else {
        (void)meta;
        if (group.y >= num_q_blocks) {
            return;
        }
        qb = num_q_blocks - 1u - group.y;
    }

    const uint kvh = group.x;
    const uint q_start = qb * uint(BQ);
    const uint q_valid_rows = min(uint(BQ), total_q_rows - q_start);
    const uint k_end_limit = p.offset + ((q_start + q_valid_rows - 1u) / gqa) + 1u;
    const uint k_start = SplitKv ? (split * p.chunk) : 0u;
    const uint k_end = SplitKv ? min(k_end_limit, k_start + p.chunk) : k_end_limit;
    const ulong split_qh_base = SplitKv ? (ulong(split) * ulong(p.tokens * p.qheads)) : 0ul;
    if constexpr (SplitKv) {
        if (k_start >= k_end) {
            if (tid < q_valid_rows) {
                const uint qf = q_start + tid;
                const uint qi = qf / gqa;
                const uint h = kvh * gqa + (qf % gqa);
                const ulong m_idx = (split_qh_base + ulong(qi) * ulong(p.qheads) + ulong(h)) * 2ul;
                *reinterpret_cast<device float2*>(&meta[m_idx]) = float2(-INFINITY, 0.0f);
            }
            return;
        }
    }

    const ushort sg = ushort(tid >> 5u);
    const ushort lane = ushort(tid & 31u);
    const ushort band = sg / DepthSlices;
    const ushort ch = sg % DepthSlices;
    const uint ch_d_start = uint(ch) * uint(SliceD);
    const short2 mcoord = mxu_coord(lane);
    const uint cx = uint(mcoord.x >> 2);
    const uint cy = uint(mcoord.y);

    // Visits every element of a `64`-element cooperative tensor: compile-time `NN_ATTN_CT64`
    // indices on the pre-quantized path, the runtime capacity loop on the inline path.
    #define NN_BF16_FOR_EACH_CT(CT, M) \
        if constexpr (PrequantOnly) { \
            NN_ATTN_CT64(M) \
        } else { \
            _Pragma("unroll") \
            for (ushort ct_i = 0; ct_i < (CT).get_capacity(); ++ct_i) { \
                if ((CT).is_valid_element(ct_i)) { \
                    M(ct_i) \
                } \
            } \
        }

    constexpr ushort LanesPerRow = Threads / BQ;
    const ushort s_row = ushort(tid / uint(LanesPerRow));
    const ushort s_part = ushort(tid % uint(LanesPerRow));
    const uint my_q_flat = q_start + uint(s_row);
    const bool my_q_valid = (my_q_flat < total_q_rows);
    const uint my_qi = my_q_flat / gqa;
    const uint my_h = kvh * gqa + (my_q_flat % gqa);

    const uint q_vecs = uint(HD) >> 2u;
    float q_amax = 0.0f;
    if (my_q_valid) {
        device const float4* qsrc = reinterpret_cast<device const float4*>(
            q + (ulong(my_qi) * ulong(p.qheads) + ulong(my_h)) * ulong(HD));
        for (uint qv = uint(s_part); qv < q_vecs; qv += uint(LanesPerRow)) {
            const float4 f4 = fabs(qsrc[qv]);
            q_amax = max(q_amax, max(max(f4.x, f4.y), max(f4.z, f4.w)));
        }
    }
    q_amax = max(q_amax, simd_shuffle_xor(q_amax, 1u));
    if constexpr (LanesPerRow == 4u) {
        q_amax = max(q_amax, simd_shuffle_xor(q_amax, 2u));
    }
    const float q_inv = (q_amax > 0x1p-100f) ? (127.0f / q_amax) : 0.0f;
    if (s_part == 0u) {
        stage.q_sc_init[uint(s_row)] = (q_amax > 0x1p-100f) ? ((q_amax * (1.0f / 127.0f)) * p.scale * LOG2E) : 0.0f;
        row_meta[uint(s_row)] = q_inv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto pt_band = tensor(
        &smem_p[uint(band) * 16u * 16u],
        extents<int, 16, 16>{},
        array<int, 2>{1, 16});
    auto pt_band_hi = tensor(
        &stage.p_hi[uint(band) * 16u * 16u],
        extents<int, 16, 16>{},
        array<int, 2>{1, 16});
    auto smem_k_ch = tensor(
        &stage.k_i8[uint(ch) * uint(BK) * uint(SliceD)],
        extents<int, SliceD, BK>{},
        array<int, 2>{1, int(SliceD)});
    auto smem_v_ch = tensor(
        &stage.v_half[uint(ch) * 16u * uint(SliceD)],
        extents<int, SliceD, 16>{},
        array<int, 2>{1, int(SliceD)});

    constexpr auto qk_desc = matmul2d_descriptor(
        16, BK, SliceD, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto pv16_desc = matmul2d_descriptor(
        16, SliceD, 16, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroup> qk_i8;
    matmul2d<pv16_desc, execution_simdgroup> pv16;

    // `16 x 128` cooperative tensors hold exactly `64` elements per lane; compile-time
    // `NN_ATTN_CT64` indices keep them in registers (a runtime `get_capacity()` loop
    // stays an `!llvm.loop` on the Metal 4 compiler and blocks register promotion).
    using q_ct_i8_t = decltype(qk_i8.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>());
    auto q_ct_i8 = qk_i8.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    #define NN_BF16_LOAD_Q_CT_ELEM(I) \
        { \
            auto idx = q_ct_i8.get_multidimensional_index(ushort(I)); \
            const uint qr = uint(band) * 16u + uint(idx[1]); \
            const uint q_flat = q_start + qr; \
            if (q_flat < total_q_rows) { \
                const uint qi = q_flat / gqa; \
                const uint h = kvh * gqa + (q_flat % gqa); \
                const uint d = ch_d_start + uint(idx[0]); \
                const float v = q[(ulong(qi) * ulong(p.qheads) + ulong(h)) * ulong(HD) + ulong(d)]; \
                q_ct_i8[ushort(I)] = int8_t(int(clamp(rint(v * row_meta[qr]), -127.0f, 127.0f))); \
            } else { \
                q_ct_i8[ushort(I)] = int8_t(0); \
            } \
        }
    NN_BF16_FOR_EACH_CT(q_ct_i8, NN_BF16_LOAD_Q_CT_ELEM)
    #undef NN_BF16_LOAD_Q_CT_ELEM

    auto out_acc = pv16.template get_destination_cooperative_tensor<decltype(pt_band), decltype(smem_v_ch), float>();
    #define NN_BF16_ZERO_OUT_ACC(I) out_acc[ushort(I)] = 0.0f;
    NN_BF16_FOR_EACH_CT(out_acc, NN_BF16_ZERO_OUT_ACC)
    #undef NN_BF16_ZERO_OUT_ACC

    constexpr uint KLanesPerRow = uint(Threads) / uint(BK);
    const uint kr_k = tid / KLanesPerRow;
    const uint kl_k = tid % KLanesPerRow;
    const uint k_col_base = kl_k * 32u;
    const uint k_ch = k_col_base >> 7u;
    const uint k_in_ch = k_col_base & 127u;

    constexpr uint VLanesPerRow = uint(Threads) / 16u;
    const uint vr_v = tid / VLanesPerRow;
    const uint vl_v = tid % VLanesPerRow;
    const uint v_col_base = vl_v * 16u;
    const uint v_ch = v_col_base >> 7u;
    const uint v_in_ch = v_col_base & 127u;

    const uint qr0 = uint(band) * 16u + cy;
    const uint qr1 = qr0 + 8u;
    const float q_sc0 = stage.q_sc_init[qr0];
    const float q_sc1 = stage.q_sc_init[qr1];
    const bool q_val0 = (q_start + qr0 < total_q_rows);
    const bool q_val1 = (q_start + qr1 < total_q_rows);
    const uint kmax0 = p.offset + ((q_start + qr0) / gqa);
    const uint kmax1 = p.offset + ((q_start + qr1) / gqa);
    constexpr uint SoftmaxRowsPerSg = (DepthSlices == 2u) ? 1u : 2u;
    float running_max[SoftmaxRowsPerSg];
    float running_sum[SoftmaxRowsPerSg];
    #pragma unroll
    for (uint r = 0u; r < SoftmaxRowsPerSg; ++r) {
        running_max[r] = -INFINITY;
        running_sum[r] = 0.0f;
    }

    const ulong hbytes = ulong(HD) * 2ul;
    const ulong kv_row_bytes = ulong(p.kheads) * hbytes;
    threadgroup bfloat4* smem_p4 = reinterpret_cast<threadgroup bfloat4*>(smem_p);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr float LAZY_MAX_STEP = 4.0f;
    for (uint kt_base = k_start; kt_base < k_end; kt_base += uint(BK)) {
        const uint tile_len = min(uint(BK), k_end - kt_base);
        const uint phys = page_table[kt_base / p.page_size];
        const uint in_page0 = kt_base % p.page_size;
        const ulong page_slot = ulong(phys) * p.slot_bytes;
        const ulong head_slot = page_slot + ulong(in_page0 * p.kheads + kvh) * hbytes;

        if (tid == 0u) {
            tg_any_rescale = 0u;
        }

        const uint k_lo0 = cx * 4u;
        const uint k_hi0 = 16u + cx * 4u;
        float4 ks_lo;
        float4 ks_hi;
        auto scores_i32 = qk_i8.template get_destination_cooperative_tensor<q_ct_i8_t, decltype(smem_k_ch), int32_t>();
        bool use_prequant_k = true;
        if constexpr (!PrequantOnly) {
            use_prequant_k = (p._pad & 1u) != 0u;
        }
        if (use_prequant_k) {
            // Stream pre-quantized INT8 K directly from device/SLC via hardware `tensor` DMA
            // (`0` manual 8-KiB SMEM copy and `2` fewer 256-thread barriers per 32-key tile).
            const uint total_kv_pad = (p.offset + p.tokens + 31u) & ~31u;
            const uint head_kv_base = kvh * total_kv_pad + kt_base;
            device int8_t* k_dev = reinterpret_cast<device int8_t*>(
                const_cast<device uchar*>(
                    k_i8_pre + ulong(head_kv_base) * ulong(HD) + ulong(ch_d_start)));
            auto dev_k_ch = tensor(k_dev, extents<int, SliceD, BK>{}, array<int, 2>{1, int(HD)});
            qk_i8.run(q_ct_i8, dev_k_ch, scores_i32);
            ks_lo = *reinterpret_cast<device const float4*>(&k_scales_pre[head_kv_base + k_lo0]);
            ks_hi = *reinterpret_cast<device const float4*>(&k_scales_pre[head_kv_base + k_hi0]);
        } else {
            // Inline fallback when `k_scratch` is omitted.
            uint4 kr_u4[4];
            ushort2 k_umax2 = ushort2(0u);
            if (kr_k < tile_len) {
                device const uint4* ksrc4 = reinterpret_cast<device const uint4*>(
                    pool + head_slot + ulong(p.k_offset) + ulong(kr_k) * kv_row_bytes + ulong(k_col_base) * 2ul);
                #pragma unroll
                for (uint u = 0u; u < 4u; ++u) {
                    const uint4 raw = ksrc4[u];
                    kr_u4[u] = raw;
                    const uint4 mag = raw & 0x7fff7fffu;
                    const ushort2 m01 = max(as_type<ushort2>(mag.x), as_type<ushort2>(mag.y));
                    const ushort2 m23 = max(as_type<ushort2>(mag.z), as_type<ushort2>(mag.w));
                    k_umax2 = max(k_umax2, max(m01, m23));
                }
            } else {
                #pragma unroll
                for (uint u = 0u; u < 4u; ++u) {
                    kr_u4[u] = uint4(0u);
                }
            }
            float k_amax = as_type<float>(uint(max(k_umax2.x, k_umax2.y)) << 16u);
            k_amax = max(k_amax, simd_shuffle_xor(k_amax, 1u));
            k_amax = max(k_amax, simd_shuffle_xor(k_amax, 2u));
            if constexpr (KLanesPerRow == 8u) {
                k_amax = max(k_amax, simd_shuffle_xor(k_amax, 4u));
            }
            const float k_inv = (k_amax > 0x1p-100f) ? (127.0f / k_amax) : 0.0f;
            if (kl_k == 0u) {
                k_scales[kr_k] = (k_amax > 0x1p-100f) ? (k_amax * (1.0f / 127.0f)) : 0.0f;
            }
            threadgroup char4* kdst = reinterpret_cast<threadgroup char4*>(
                &stage.k_i8[(k_ch * uint(BK) + kr_k) * uint(SliceD) + k_in_ch]);
            #pragma unroll
            for (uint u = 0u; u < 4u; ++u) {
                const ushort4 lo16 = as_type<ushort4>(kr_u4[u].xy);
                const ushort4 hi16 = as_type<ushort4>(kr_u4[u].zw);
                const float4 f_lo = as_type<float4>(uint4(lo16) << 16u);
                const float4 f_hi = as_type<float4>(uint4(hi16) << 16u);
                kdst[u * 2u + 0u] = char4(int4(clamp(rint(f_lo * k_inv), float4(-127.0f), float4(127.0f))));
                kdst[u * 2u + 1u] = char4(int4(clamp(rint(f_hi * k_inv), float4(-127.0f), float4(127.0f))));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            qk_i8.run(q_ct_i8, smem_k_ch, scores_i32);
            ks_lo = *reinterpret_cast<threadgroup const float4*>(&k_scales[k_lo0]);
            ks_hi = *reinterpret_cast<threadgroup const float4*>(&k_scales[k_hi0]);
            if constexpr (DepthSlices == 2u) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        int4 sc_quad[4];
        sc_quad[0] = int4(scores_i32[0],  scores_i32[1],  scores_i32[2],  scores_i32[3]);
        sc_quad[1] = int4(scores_i32[4],  scores_i32[5],  scores_i32[6],  scores_i32[7]);
        sc_quad[2] = int4(scores_i32[8],  scores_i32[9],  scores_i32[10], scores_i32[11]);
        sc_quad[3] = int4(scores_i32[12], scores_i32[13], scores_i32[14], scores_i32[15]);

        bfloat4 p_hi_reg[SoftmaxRowsPerSg];
        if constexpr (DepthSlices == 2u) {
            const uint ex_base = uint(band) * 128u + uint(lane) * 2u;
            if (ch == 1u) {
                stage.sc_exch[ex_base + 0u] = sc_quad[0];
                stage.sc_exch[ex_base + 1u] = sc_quad[2];
            } else {
                stage.sc_exch[ex_base + 64u + 0u] = sc_quad[1];
                stage.sc_exch[ex_base + 64u + 1u] = sc_quad[3];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            int4 my_lo = (ch == 0u) ? (sc_quad[0] + stage.sc_exch[ex_base + 0u])
                                    : (sc_quad[1] + stage.sc_exch[ex_base + 64u + 0u]);
            int4 my_hi = (ch == 0u) ? (sc_quad[2] + stage.sc_exch[ex_base + 1u])
                                    : (sc_quad[3] + stage.sc_exch[ex_base + 64u + 1u]);
            if (tile_len == uint(BK)) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            const uint qr = (ch == 0u) ? qr0 : qr1;
            const float q_sc = (ch == 0u) ? q_sc0 : q_sc1;
            const bool q_val = (ch == 0u) ? q_val0 : q_val1;
            const uint kmax = (ch == 0u) ? kmax0 : kmax1;
            const bool row_all_valid = q_val && (kt_base + uint(BK) - 1u <= kmax) && (tile_len == uint(BK));

            float4 lv_lo = float4(my_lo) * (q_sc * ks_lo);
            float4 lv_hi = float4(my_hi) * (q_sc * ks_hi);
            if (!row_all_valid) {
                #pragma unroll
                for (ushort j = 0u; j < 4u; ++j) {
                    const uint key_lo = kt_base + k_lo0 + uint(j);
                    const uint key_hi = kt_base + k_hi0 + uint(j);
                    if (!q_val || key_lo > kmax || key_lo >= k_end) {
                        lv_lo[j] = -INFINITY;
                    }
                    if (!q_val || key_hi > kmax || key_hi >= k_end) {
                        lv_hi[j] = -INFINITY;
                    }
                }
            }
            float tmax = max(
                max(max(lv_lo.x, lv_lo.y), max(lv_lo.z, lv_lo.w)),
                max(max(lv_hi.x, lv_hi.y), max(lv_hi.z, lv_hi.w)));
            tmax = max(tmax, simd_shuffle_xor(tmax, 1u));
            tmax = max(tmax, simd_shuffle_xor(tmax, 8u));

            bool do_rescale = false;
            float rescale = 1.0f;
            float next_max = running_max[0];
            if (next_max == -INFINITY) {
                next_max = tmax;
                rescale = 0.0f;
            } else if (tmax > next_max + LAZY_MAX_STEP) {
                next_max = tmax;
                rescale = fast::exp2(running_max[0] - next_max);
                do_rescale = true;
            }

            float4 ex_lo;
            float4 ex_hi;
            float tsum = 0.0f;
            #pragma unroll
            for (ushort j = 0u; j < 4u; ++j) {
                const float e0 = (lv_lo[j] == -INFINITY || next_max == -INFINITY) ? 0.0f : fast::exp2(lv_lo[j] - next_max);
                const float e1 = (lv_hi[j] == -INFINITY || next_max == -INFINITY) ? 0.0f : fast::exp2(lv_hi[j] - next_max);
                ex_lo[j] = e0;
                ex_hi[j] = e1;
                tsum += e0 + e1;
            }
            tsum += simd_shuffle_xor(tsum, 1u);
            tsum += simd_shuffle_xor(tsum, 8u);
            running_sum[0] = (do_rescale ? (running_sum[0] * rescale) : running_sum[0]) + tsum;
            running_max[0] = next_max;

            smem_p4[qr * 4u + cx] = bfloat4(ex_lo);
            const bfloat4 bhi = bfloat4(ex_hi);
            p_hi_reg[0] = bhi;
            if (tile_len == uint(BK)) {
                reinterpret_cast<threadgroup bfloat4*>(stage.p_hi)[qr * 4u + cx] = bhi;
            }
            if ((lane & 9u) == 0u) {
                row_meta[qr] = do_rescale ? rescale : 1.0f;
                if (do_rescale) {
                    tg_any_rescale = 1u;
                }
            }
        } else {
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint r_sub = 0u; r_sub < 2u; ++r_sub) {
                const uint qr = (r_sub == 0u) ? qr0 : qr1;
                const float q_sc = (r_sub == 0u) ? q_sc0 : q_sc1;
                const bool q_val = (r_sub == 0u) ? q_val0 : q_val1;
                const uint kmax = (r_sub == 0u) ? kmax0 : kmax1;
                const bool row_all_valid = q_val && (kt_base + uint(BK) - 1u <= kmax) && (tile_len == uint(BK));

                float4 lv_lo = float4(sc_quad[r_sub]) * (q_sc * ks_lo);
                float4 lv_hi = float4(sc_quad[2u + r_sub]) * (q_sc * ks_hi);
                if (!row_all_valid) {
                    #pragma unroll
                    for (ushort j = 0u; j < 4u; ++j) {
                        const uint key_lo = kt_base + k_lo0 + uint(j);
                        const uint key_hi = kt_base + k_hi0 + uint(j);
                        if (!q_val || key_lo > kmax || key_lo >= k_end) {
                            lv_lo[j] = -INFINITY;
                        }
                        if (!q_val || key_hi > kmax || key_hi >= k_end) {
                            lv_hi[j] = -INFINITY;
                        }
                    }
                }
                float tmax = max(
                    max(max(lv_lo.x, lv_lo.y), max(lv_lo.z, lv_lo.w)),
                    max(max(lv_hi.x, lv_hi.y), max(lv_hi.z, lv_hi.w)));
                tmax = max(tmax, simd_shuffle_xor(tmax, 1u));
                tmax = max(tmax, simd_shuffle_xor(tmax, 8u));

                bool do_rescale = false;
                float rescale = 1.0f;
                float next_max = running_max[r_sub];
                if (next_max == -INFINITY) {
                    next_max = tmax;
                    rescale = 0.0f;
                } else if (tmax > next_max + LAZY_MAX_STEP) {
                    next_max = tmax;
                    rescale = fast::exp2(running_max[r_sub] - next_max);
                    do_rescale = true;
                }

                float4 ex_lo;
                float4 ex_hi;
                float tsum = 0.0f;
                #pragma unroll
                for (ushort j = 0u; j < 4u; ++j) {
                    const float e0 = (lv_lo[j] == -INFINITY || next_max == -INFINITY) ? 0.0f : fast::exp2(lv_lo[j] - next_max);
                    const float e1 = (lv_hi[j] == -INFINITY || next_max == -INFINITY) ? 0.0f : fast::exp2(lv_hi[j] - next_max);
                    ex_lo[j] = e0;
                    ex_hi[j] = e1;
                    tsum += e0 + e1;
                }
                tsum += simd_shuffle_xor(tsum, 1u);
                tsum += simd_shuffle_xor(tsum, 8u);
                running_sum[r_sub] = (do_rescale ? (running_sum[r_sub] * rescale) : running_sum[r_sub]) + tsum;
                running_max[r_sub] = next_max;

                smem_p4[qr * 4u + cx] = bfloat4(ex_lo);
                const bfloat4 bhi = bfloat4(ex_hi);
                p_hi_reg[r_sub] = bhi;
                if (tile_len == uint(BK)) {
                    reinterpret_cast<threadgroup bfloat4*>(stage.p_hi)[qr * 4u + cx] = bhi;
                }
                if ((lane & 9u) == 0u) {
                    row_meta[qr] = do_rescale ? rescale : 1.0f;
                    if (do_rescale) {
                        tg_any_rescale = 1u;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const ulong v_base = head_slot + ulong(p.v_offset);
        #define NN_BF16_RESCALE_OUT_ACC(I) \
            { \
                auto idx = out_acc.get_multidimensional_index(ushort(I)); \
                const float rsc = row_meta[uint(band) * 16u + uint(idx[1])]; \
                if (rsc != 1.0f) { \
                    out_acc[ushort(I)] *= rsc; \
                } \
            }
        if (tile_len == uint(BK)) {
            if (tg_any_rescale != 0u) {
                NN_BF16_FOR_EACH_CT(out_acc, NN_BF16_RESCALE_OUT_ACC)
            }
            const int kv_stride_elems = int(p.kheads * uint(HD));
            device bfloat* v_dev0 = reinterpret_cast<device bfloat*>(
                const_cast<device uchar*>(pool + v_base + ulong(ch_d_start) * 2ul));
            device bfloat* v_dev1 = v_dev0 + 16ul * ulong(kv_stride_elems);
            auto dev_v0 = tensor(v_dev0, extents<int, SliceD, 16>{}, array<int, 2>{1, kv_stride_elems});
            auto dev_v1 = tensor(v_dev1, extents<int, SliceD, 16>{}, array<int, 2>{1, kv_stride_elems});
            pv16.run(pt_band, dev_v0, out_acc);
            pv16.run(pt_band_hi, dev_v1, out_acc);
        } else {
            // Partial tail tile (`tile_len < 32`): stage masked V into `stage.v_half`.
            {
                threadgroup uint4* vdst = reinterpret_cast<threadgroup uint4*>(
                    &stage.v_half[(v_ch * 16u + vr_v) * uint(SliceD) + v_in_ch]);
                if (vr_v < tile_len) {
                    device const uint4* vsrc = reinterpret_cast<device const uint4*>(
                        pool + v_base + ulong(vr_v) * kv_row_bytes + ulong(v_col_base) * 2ul);
                    vdst[0] = vsrc[0];
                    vdst[1] = vsrc[1];
                } else {
                    vdst[0] = uint4(0u);
                    vdst[1] = uint4(0u);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tg_any_rescale != 0u) {
                NN_BF16_FOR_EACH_CT(out_acc, NN_BF16_RESCALE_OUT_ACC)
            }

            pv16.run(pt_band, smem_v_ch, out_acc);

            if (tile_len > 16u) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if constexpr (DepthSlices == 2u) {
                    const uint qr = (ch == 0u) ? qr0 : qr1;
                    smem_p4[qr * 4u + cx] = p_hi_reg[0];
                } else {
                    smem_p4[qr0 * 4u + cx] = p_hi_reg[0];
                    smem_p4[qr1 * 4u + cx] = p_hi_reg[1];
                }
                const uint r1 = 16u + vr_v;
                threadgroup uint4* vdst = reinterpret_cast<threadgroup uint4*>(
                    &stage.v_half[(v_ch * 16u + vr_v) * uint(SliceD) + v_in_ch]);
                if (r1 < tile_len) {
                    device const uint4* vsrc = reinterpret_cast<device const uint4*>(
                        pool + v_base + ulong(r1) * kv_row_bytes + ulong(v_col_base) * 2ul);
                    vdst[0] = vsrc[0];
                    vdst[1] = vsrc[1];
                } else {
                    vdst[0] = uint4(0u);
                    vdst[1] = uint4(0u);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                pv16.run(pt_band, smem_v_ch, out_acc);
            }
        }
        #undef NN_BF16_RESCALE_OUT_ACC

        if (kt_base + uint(BK) < k_end) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Completes every simdgroup's final-tile reads of `row_meta` (rescale factors) and
    // `stage` (`p_hi` / `v_half`) before the epilogue reuses them.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if constexpr (DepthSlices == 2u) {
        if ((lane & 9u) == 0u) {
            const uint qr = (ch == 0u) ? qr0 : qr1;
            if constexpr (SplitKv) {
                stage.q_sc_init[qr] = running_max[0];
            }
            row_meta[qr] = running_sum[0];
        }
    } else if ((lane & 9u) == 0u) {
        if constexpr (SplitKv) {
            stage.q_sc_init[qr0] = running_max[0];
            stage.q_sc_init[qr1] = running_max[1];
        }
        row_meta[qr0] = running_sum[0];
        row_meta[qr1] = running_sum[1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if constexpr (SplitKv) {
        if (tid < q_valid_rows) {
            const uint qf = q_start + tid;
            const uint qi = qf / gqa;
            const uint h = kvh * gqa + (qf % gqa);
            const ulong m_idx = (split_qh_base + ulong(qi) * ulong(p.qheads) + ulong(h)) * 2ul;
            *reinterpret_cast<device float2*>(&meta[m_idx]) = float2(stage.q_sc_init[tid], row_meta[tid]);
        }
        #define NN_BF16_STORE_PARTIAL_ELEM(I) \
            { \
                auto idx = out_acc.get_multidimensional_index(ushort(I)); \
                const uint row_i = uint(band) * 16u + uint(idx[1]); \
                const uint q_flat_i = q_start + row_i; \
                if (q_flat_i < total_q_rows) { \
                    const uint qi_i = q_flat_i / gqa; \
                    const uint h_i = kvh * gqa + (q_flat_i % gqa); \
                    const uint d_i = ch_d_start + uint(idx[0]); \
                    out[(split_qh_base + ulong(qi_i) * ulong(p.qheads) + ulong(h_i)) * ulong(HD) + ulong(d_i)] = \
                        out_acc[ushort(I)]; \
                } \
            }
        NN_BF16_FOR_EACH_CT(out_acc, NN_BF16_STORE_PARTIAL_ELEM)
        #undef NN_BF16_STORE_PARTIAL_ELEM
    } else {
        #define NN_BF16_STORE_OUT_ELEM(I) \
            { \
                auto idx = out_acc.get_multidimensional_index(ushort(I)); \
                const uint row_i = uint(band) * 16u + uint(idx[1]); \
                const uint q_flat_i = q_start + row_i; \
                if (q_flat_i < total_q_rows) { \
                    const uint qi_i = q_flat_i / gqa; \
                    const uint h_i = kvh * gqa + (q_flat_i % gqa); \
                    const uint d_i = ch_d_start + uint(idx[0]); \
                    const float denom = row_meta[row_i]; \
                    const float inv_d = (denom > 0.0f && isfinite(denom)) ? (1.0f / denom) : 0.0f; \
                    out[(ulong(qi_i) * ulong(p.qheads) + ulong(h_i)) * ulong(HD) + ulong(d_i)] = \
                        out_acc[ushort(I)] * inv_d; \
                } \
            }
        NN_BF16_FOR_EACH_CT(out_acc, NN_BF16_STORE_OUT_ELEM)
        #undef NN_BF16_STORE_OUT_ELEM
    }
    #undef NN_BF16_FOR_EACH_CT
}

template <ushort HD, bool PrequantOnly = false>
kernel void attention_prefill_tensor_paged_bf16_impl(device const float* q [[buffer(0)]],
                                                     device const uchar* pool [[buffer(1)]],
                                                     device const uint* page_table [[buffer(2)]],
                                                     device float* out [[buffer(3)]],
                                                     constant TensorPrefillPagedAttnParams& p [[buffer(4)]],
                                                     device const uchar* k_i8_pre [[buffer(5)]],
                                                     device const float* k_scales_pre [[buffer(6)]],
                                                     uint2 group [[threadgroup_position_in_grid]],
                                                     uint tid [[thread_index_in_threadgroup]]) {
    alignas(16) threadgroup Bf16AttnStage<HD> stage;
    alignas(16) threadgroup bfloat smem_p[64u * 16u];
    threadgroup float k_scales[32];
    threadgroup float row_meta[64];
    threadgroup uint tg_any_rescale;
    attention_prefill_tensor_paged_bf16_core<HD, PrequantOnly, false>(
        q, pool, page_table, out, nullptr, p, k_i8_pre, k_scales_pre,
        stage, smem_p, k_scales, row_meta, tg_any_rescale, group, tid);
}

// Split-KV `INT8`-`K` + `BF16`-`V` paged causal prefill: streams the pre-quantized `K`
// workspace (`k_i8_pre` + `k_scales_pre`) and splits KV so `M = 128..1024` long-KV chunks fill
// whole Apple10 waves while keeping `127 TFLOPS` `qk_i8` and `1 B/elem` `K` traffic.
template <ushort HD>
kernel void attention_prefill_tensor_paged_split_prequant_bf16_impl(
    device const float* q [[buffer(0)]],
    device const uchar* pool [[buffer(1)]],
    device const uint* page_table [[buffer(2)]],
    device float* partial [[buffer(3)]],
    device float* meta [[buffer(4)]],
    constant TensorPrefillPagedAttnParams& p [[buffer(5)]],
    device const uchar* k_i8_pre [[buffer(6)]],
    device const float* k_scales_pre [[buffer(7)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    alignas(16) threadgroup Bf16AttnStage<HD> stage;
    alignas(16) threadgroup bfloat smem_p[64u * 16u];
    threadgroup float k_scales[32];
    threadgroup float row_meta[64];
    threadgroup uint tg_any_rescale;
    attention_prefill_tensor_paged_bf16_core<HD, true, true>(
        q, pool, page_table, partial, meta, p, k_i8_pre, k_scales_pre,
        stage, smem_p, k_scales, row_meta, tg_any_rescale, group, tid);
}

// Shared Apple10+ Metal 4 `matmul2d` core for unsplit, Split-KV causal, and Split-KV
// tree-masked paged `INT8` FlashAttention (`HD = {128, 256}`, `BQ = 64`, `BK = 32`).
//
// Key hardware optimizations:
// 1. SLC-coherent `qb`-inner Split-KV launch order (`split = group.y / num_q_blocks`):
//    co-schedules all `q_blocks` of the same KV split in the same GPU waves so SLC
//    pages are shared across query blocks instead of thrashing across splits.
// 2. Direct-DMA `qk_i8` (`int8 x int8 -> int32`) and `pv32` (`threadgroup bfloat x
//    device int8_t -> float`): streams both `K` and `V` directly from paged device
//    memory with zero `V` staging (`stage.v_half` removed), eliminating `char4 ->
//    bfloat4` unpack ALU and halving `PV` matmuls (`2x pv16 -> 1x pv32`). Because
//    `page_size >= 32 && page_size % 32 == 0` and `chunk % 32 == 0`, every tile
//    (including partial tail tiles) satisfies `in_page0 + 32 <= page_size`; tail
//    `k_scale`/`v_scale` slots are never loaded and softmax writes exact `0.0bf` into
//    `stage.smem_p` for masked/tail keys (`0.0bf * int8_t == 0.0f`, NaN-safe).
// 3. Compact TG SRAM (`8.52 KiB` at `HD = 256` -> `3` TGs/core = `100%` occupancy;
//    `4.52 KiB` at `HD = 128`) by aliasing `stage.smem_p` with `stage.sc_exch`,
//    dead-band elision (`band_active = band * 16 < q_valid_rows`), and `qk_i8` /
//    prior-tile `pv32` overlap (`4` barriers/page at `HD = 256`, `2` at `HD = 128`).
template <ushort HD, ushort NumBands, bool SeparateSmemP = (HD == 256u && NumBands <= 2u)>
struct alignas(16) Int8AttnTgMem {
    enum : uint {
        BQ = uint(NumBands) * 16u,
        BK = 32u,
        SliceD = 128u,
        DepthSlices = uint(HD) / 128u,
        ScExchCount = (DepthSlices == 2u) ? (uint(NumBands) * 128u) : 1u,
    };

    struct InitMeta {
        float q_sc_init[BQ];
        uint  qh_row_idx[BQ];
    };

    union Stage {
        InitMeta init;
        int4     sc_exch[ScExchCount];
        bfloat   smem_p[BQ * BK];
    };
    static_assert(sizeof(Stage) == ((DepthSlices == 2u) ? (uint(NumBands) * 2048u) : (uint(NumBands) * 1024u)),
                  "Stage must stay at NumBands * 2048 B (HD=256) or NumBands * 1024 B (HD=128)");

    alignas(16) Stage stage;
    alignas(16) float kv_scales_sh[2u * BK];
    float row_meta[BQ];
    uint band_any_rescale[NumBands];
};

template <ushort HD, ushort NumBands>
struct alignas(16) Int8AttnTgMem<HD, NumBands, true> {
    enum : uint {
        BQ = uint(NumBands) * 16u,
        BK = 32u,
        SliceD = 128u,
        DepthSlices = uint(HD) / 128u,
        ScExchCount = uint(NumBands) * 128u,
    };

    struct InitMeta {
        float q_sc_init[BQ];
        uint  qh_row_idx[BQ];
    };

    union Stage {
        InitMeta init;
        int4     sc_exch[ScExchCount];
    };
    static_assert(sizeof(Stage) == uint(NumBands) * 2048u,
                  "Stage must stay at NumBands * 2048 B");

    alignas(16) Stage stage;
    alignas(16) bfloat smem_p_sep[BQ * BK];
    alignas(16) float kv_scales_sh[2u * BK];
    float row_meta[BQ];
    uint band_any_rescale[NumBands * 2u];
};

template <ushort HD, ushort NumBands, bool SplitKv, bool TreeMask>
static inline __attribute__((always_inline)) void attention_prefill_tensor_paged_int8_core(
    device const float* q,
    device const uchar* pool,
    device const uint* page_table,
    device float* out_or_partial,
    device float* meta,
    constant TensorPrefillPagedAttnParams& p,
    constant uint* anc_masks,
    threadgroup Int8AttnTgMem<HD, NumBands>& tg_mem,
    uint2 group,
    uint tid) {
    constexpr ushort BQ = NumBands * 16u;
    constexpr ushort BK = 32u;
    constexpr ushort SliceD = 128u;
    constexpr ushort DepthSlices = HD / SliceD;
    constexpr ushort Threads = NumBands * DepthSlices * 32u;
    constexpr float LOG2E = 1.4426950408889634f;

    const uint gqa = p.qheads / p.kheads;
    const uint total_q_rows = p.tokens * gqa;
    const uint num_q_blocks = (total_q_rows + uint(BQ) - 1u) / uint(BQ);
    if (num_q_blocks == 0u || group.x >= p.kheads || p.head_dim != uint(HD)
        || p.page_size < uint(BK) || (p.page_size % uint(BK)) != 0u) {
        return;
    }
    if constexpr (SplitKv) {
        if ((p.chunk % uint(BK)) != 0u) {
            return;
        }
    }
    if constexpr (TreeMask) {
        if (p.tokens == 0u || p.tokens > 16u) {
            return;
        }
    } else {
        (void)anc_masks;
    }

    uint qb = 0u;
    uint split = 0u;
    if constexpr (SplitKv) {
        const uint splits = max(p.splits, 1u);
        split = group.y / num_q_blocks;
        const uint qb_rem = group.y % num_q_blocks;
        qb = TreeMask ? qb_rem : (num_q_blocks - 1u - qb_rem);
        if (split >= splits) {
            return;
        }
    } else {
        (void)meta;
        if (group.y >= num_q_blocks) {
            return;
        }
        qb = num_q_blocks - 1u - group.y;
    }

    const uint kvh = group.x;
    const uint q_start = qb * uint(BQ);
    const uint q_valid_rows = min(uint(BQ), total_q_rows - q_start);
    const uint k_end_limit = TreeMask
        ? (p.offset + p.tokens)
        : (p.offset + ((q_start + q_valid_rows - 1u) / gqa) + 1u);
    const uint k_start = SplitKv ? (split * p.chunk) : 0u;
    const uint k_end = SplitKv ? min(k_end_limit, k_start + p.chunk) : k_end_limit;

    const uint total_qh = p.tokens * p.qheads;
    const ulong split_qh_base = SplitKv ? (ulong(split) * ulong(total_qh)) : 0ul;

    if constexpr (SplitKv) {
        if (k_start >= k_end) {
            if (tid < q_valid_rows) {
                const uint qf = q_start + tid;
                const uint qi = qf / gqa;
                const uint h = kvh * gqa + (qf % gqa);
                const ulong m_idx = (split_qh_base + ulong(qi) * ulong(p.qheads) + ulong(h)) * 2ul;
                *reinterpret_cast<device float2*>(&meta[m_idx]) = float2(-INFINITY, 0.0f);
            }
            return;
        }
    }

    const ushort sg = ushort(tid >> 5u);
    const ushort lane = ushort(tid & 31u);
    const ushort band = sg / DepthSlices;
    const ushort ch = sg % DepthSlices;
    const uint ch_d_start = uint(ch) * uint(SliceD);
    const bool band_active = (uint(band) * 16u < q_valid_rows);
    const short2 mcoord = mxu_coord(lane);
    const uint cx = uint(mcoord.x >> 2);
    const uint cy = uint(mcoord.y);

    constexpr bool SeparateSmemP = (DepthSlices == 2u && NumBands <= 2u);
    static_assert(!SeparateSmemP || sizeof(Int8AttnTgMem<HD, NumBands>) <= 6544u,
                  "Bq32/Bq16 Int8AttnTgMem must stay <= 6544 B (<= 32768 / 5 = 6553 B for 5 TGs/core)");
    static_assert(SeparateSmemP || sizeof(Int8AttnTgMem<HD, NumBands>) <= ((DepthSlices == 2u) ? 8720u : 4624u),
                  "Int8AttnTgMem must stay <= 8720 B (HD=256) or 4624 B (HD=128)");
    threadgroup auto& stage = tg_mem.stage;
    threadgroup bfloat* smem_p_base = [&]() -> threadgroup bfloat* {
        if constexpr (SeparateSmemP) {
            return tg_mem.smem_p_sep;
        } else {
            return tg_mem.stage.smem_p;
        }
    }();
    threadgroup float* kv_scales_sh = tg_mem.kv_scales_sh;
    threadgroup float* row_meta = tg_mem.row_meta;
    threadgroup uint* band_any_rescale = tg_mem.band_any_rescale;

    constexpr ushort LanesPerRow = Threads / BQ;
    const ushort s_row = ushort(tid / uint(LanesPerRow));
    const ushort s_part = ushort(tid % uint(LanesPerRow));
    const uint my_q_flat = q_start + uint(s_row);
    const bool my_q_valid = (my_q_flat < total_q_rows);
    const uint my_qi = my_q_flat / gqa;
    const uint my_h = kvh * gqa + (my_q_flat % gqa);

    const uint q_vecs = uint(HD) >> 2u;
    float q_amax = 0.0f;
    if (my_q_valid) {
        device const float4* qsrc = reinterpret_cast<device const float4*>(
            q + (ulong(my_qi) * ulong(p.qheads) + ulong(my_h)) * ulong(HD));
        for (uint qv = uint(s_part); qv < q_vecs; qv += uint(LanesPerRow)) {
            const float4 f4 = fabs(qsrc[qv]);
            q_amax = max(q_amax, max(max(f4.x, f4.y), max(f4.z, f4.w)));
        }
    }
    q_amax = max(q_amax, simd_shuffle_xor(q_amax, 1u));
    if constexpr (LanesPerRow == 4u) {
        q_amax = max(q_amax, simd_shuffle_xor(q_amax, 2u));
    }
    const float q_inv = (q_amax > 0x1p-100f) ? (127.0f / q_amax) : 0.0f;
    if (s_part == 0u) {
        stage.init.q_sc_init[uint(s_row)] = (q_amax > 0x1p-100f) ? ((q_amax * (1.0f / 127.0f)) * p.scale * LOG2E) : 0.0f;
        stage.init.qh_row_idx[uint(s_row)] = my_q_valid ? (my_qi * p.qheads + my_h) : 0u;
        row_meta[uint(s_row)] = q_inv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong hbytes = ulong(HD);
    const ulong kv_row_bytes = ulong(p.kheads) * hbytes;
    auto pt_band = tensor(
        &smem_p_base[uint(band) * 16u * uint(BK)],
        extents<int, int(BK), 16>{},
        array<int, 2>{1, int(BK)});
    auto dev_kv_type = tensor(
        static_cast<device int8_t*>(nullptr),
        extents<int, int(SliceD), int(BK)>{},
        array<int, 2>{1, int(kv_row_bytes)});

    constexpr auto qk_desc = matmul2d_descriptor(
        16, int(BK), int(SliceD), false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto pv32_desc = matmul2d_descriptor(
        16, int(SliceD), int(BK), false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroup> qk_i8;
    matmul2d<pv32_desc, execution_simdgroup> pv32;

    const uint qr0 = uint(band) * 16u + cy;
    const uint qr1 = qr0 + 8u;
    const float q_sc0 = stage.init.q_sc_init[qr0];
    const float q_sc1 = stage.init.q_sc_init[qr1];
    const bool q_val0 = (q_start + qr0 < total_q_rows);
    const bool q_val1 = (q_start + qr1 < total_q_rows);
    const uint qi0 = (q_start + qr0) / gqa;
    const uint qi1 = (q_start + qr1) / gqa;

    using q_ct_i8_t = decltype(qk_i8.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>());
    auto q_ct_i8 = qk_i8.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    if (band_active) {
        #define NN_LOAD_Q_CT_ELEM(I) \
            { \
                auto idx = q_ct_i8.get_multidimensional_index(ushort(I)); \
                const uint qr = uint(band) * 16u + uint(idx[1]); \
                if (q_start + qr < total_q_rows) { \
                    const uint d = ch_d_start + uint(idx[0]); \
                    const float v = q[ulong(stage.init.qh_row_idx[qr]) * ulong(HD) + ulong(d)]; \
                    q_ct_i8[ushort(I)] = int8_t(int(clamp(rint(v * row_meta[qr]), -127.0f, 127.0f))); \
                } else { \
                    q_ct_i8[ushort(I)] = int8_t(0); \
                } \
            }
        NN_ATTN_CT64(NN_LOAD_Q_CT_ELEM)
        #undef NN_LOAD_Q_CT_ELEM
    }

    auto out_acc = pv32.template get_destination_cooperative_tensor<decltype(pt_band), decltype(dev_kv_type), float>();
    #define NN_ZERO_OUT_ACC(I) out_acc[ushort(I)] = 0.0f;
    NN_ATTN_CT64(NN_ZERO_OUT_ACC)
    #undef NN_ZERO_OUT_ACC
    const uint kmax_or_mask0 = TreeMask
        ? ((q_val0 && qi0 < 16u) ? anc_masks[qi0] : 0u)
        : (p.offset + qi0);
    const uint kmax_or_mask1 = TreeMask
        ? ((q_val1 && qi1 < 16u) ? anc_masks[qi1] : 0u)
        : (p.offset + qi1);

    constexpr uint SoftmaxRowsPerSg = (DepthSlices == 2u) ? 1u : 2u;
    float running_max[SoftmaxRowsPerSg];
    float running_sum[SoftmaxRowsPerSg];
    #pragma unroll
    for (uint r = 0u; r < SoftmaxRowsPerSg; ++r) {
        running_max[r] = -INFINITY;
        running_sum[r] = 0.0f;
    }

    threadgroup bfloat4* smem_p4 = reinterpret_cast<threadgroup bfloat4*>(smem_p_base);
    const bool page_pow2 = (p.page_size & (p.page_size - 1u)) == 0u;
    const uint page_shift = ctz(p.page_size);
    const uint page_mask = p.page_size - 1u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr float LAZY_MAX_STEP = 4.0f;
    for (uint kt_base = k_start; kt_base < k_end; kt_base += uint(BK)) {
        const uint tile_len = min(uint(BK), k_end - kt_base);
        const uint phys = page_pow2
            ? page_table[kt_base >> page_shift]
            : page_table[kt_base / p.page_size];
        const uint in_page0 = (p.page_size == uint(BK))
            ? 0u
            : (page_pow2 ? (kt_base & page_mask) : (kt_base % p.page_size));
        const ulong page_slot = ulong(phys) * p.slot_bytes;
        const ulong head_slot = page_slot + ulong(in_page0 * p.kheads + kvh) * hbytes;

        // Safe before syncing the prior tile's `pv32`: all warps finished reading
        // `kv_scales_sh` before the prior tile's `smem_p` publish barrier.
        if constexpr (Threads < 2u * uint(BK)) {
            if (tid < uint(BK)) {
                kv_scales_sh[tid] = (tid < tile_len)
                    ? *reinterpret_cast<device const float*>(
                          pool + page_slot + ulong(p.k_scale_offset) + ulong((in_page0 + tid) * p.kheads + kvh) * 4ul)
                    : 0.0f;
                kv_scales_sh[uint(BK) + tid] = (tid < tile_len)
                    ? *reinterpret_cast<device const float*>(
                          pool + page_slot + ulong(p.v_scale_offset) + ulong((in_page0 + tid) * p.kheads + kvh) * 4ul)
                    : 0.0f;
            }
        } else {
            if (tid < uint(BK)) {
                kv_scales_sh[tid] = (tid < tile_len)
                    ? *reinterpret_cast<device const float*>(
                          pool + page_slot + ulong(p.k_scale_offset) + ulong((in_page0 + tid) * p.kheads + kvh) * 4ul)
                    : 0.0f;
            } else if (tid < 2u * uint(BK)) {
                const uint st = tid - uint(BK);
                kv_scales_sh[tid] = (st < tile_len)
                    ? *reinterpret_cast<device const float*>(
                          pool + page_slot + ulong(p.v_scale_offset) + ulong((in_page0 + st) * p.kheads + kvh) * 4ul)
                    : 0.0f;
            }
        }

        auto scores_i32 = qk_i8.template get_destination_cooperative_tensor<q_ct_i8_t, decltype(dev_kv_type), int32_t>();
        if (band_active) {
            device int8_t* k_dev = reinterpret_cast<device int8_t*>(
                const_cast<device uchar*>(pool + head_slot + ulong(p.k_offset) + ulong(ch_d_start)));
            auto dev_k_ch = tensor(k_dev, extents<int, int(SliceD), int(BK)>{}, array<int, 2>{1, int(kv_row_bytes)});
            qk_i8.run(q_ct_i8, dev_k_ch, scores_i32);
        }

        if constexpr (DepthSlices == 2u && SeparateSmemP) {
            // 2-barrier schedule (`SeparateSmemP`): `smem_p_sep` does not alias `stage.sc_exch`,
            // so `sc_exch` writes proceed immediately while `qk_i8` overlaps prior tile's `pv32`.
            const uint ex_band = uint(band) * 128u + uint(lane);
            int4 own_lo = int4(0);
            int4 own_hi = int4(0);
            if (band_active) {
                const int4 sq0 = int4(scores_i32[0],  scores_i32[1],  scores_i32[2],  scores_i32[3]);
                const int4 sq1 = int4(scores_i32[4],  scores_i32[5],  scores_i32[6],  scores_i32[7]);
                const int4 sq2 = int4(scores_i32[8],  scores_i32[9],  scores_i32[10], scores_i32[11]);
                const int4 sq3 = int4(scores_i32[12], scores_i32[13], scores_i32[14], scores_i32[15]);
                if (ch == 1u) {
                    stage.sc_exch[ex_band + 0u] = sq0;
                    stage.sc_exch[ex_band + 32u] = sq2;
                    own_lo = sq1;
                    own_hi = sq3;
                } else {
                    stage.sc_exch[ex_band + 64u] = sq1;
                    stage.sc_exch[ex_band + 96u] = sq3;
                    own_lo = sq0;
                    own_hi = sq2;
                }
            }
            // Barrier #1: completes prior tile's `pv32` (`smem_p_sep` + `row_meta` + `band_any_rescale`)
            // and publishes current tile's `stage.sc_exch` and `kv_scales_sh`.
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint qr = (ch == 0u) ? qr0 : qr1;
            if (band_active) {
                const uint rd_ex = ex_band + uint(ch) * 64u;
                const int4 my_lo = own_lo + stage.sc_exch[rd_ex + 0u];
                const int4 my_hi = own_hi + stage.sc_exch[rd_ex + 32u];

                const float q_sc = (ch == 0u) ? q_sc0 : q_sc1;
                const bool q_val = (ch == 0u) ? q_val0 : q_val1;
                const uint km = (ch == 0u) ? kmax_or_mask0 : kmax_or_mask1;
                const uint k_lo0 = cx * 4u;
                const uint k_hi0 = 16u + cx * 4u;
                const float4 ks_lo = *reinterpret_cast<threadgroup const float4*>(&kv_scales_sh[k_lo0]);
                const float4 ks_hi = *reinterpret_cast<threadgroup const float4*>(&kv_scales_sh[k_hi0]);
                const float4 vs_lo = *reinterpret_cast<threadgroup const float4*>(&kv_scales_sh[uint(BK) + k_lo0]);
                const float4 vs_hi = *reinterpret_cast<threadgroup const float4*>(&kv_scales_sh[uint(BK) + k_hi0]);
                const bool row_all_valid = TreeMask
                    ? (q_val && (kt_base + uint(BK) <= p.offset) && (tile_len == uint(BK)))
                    : (q_val && (kt_base + uint(BK) - 1u <= km) && (tile_len == uint(BK)));

                float4 lv_lo = float4(my_lo) * (q_sc * ks_lo);
                float4 lv_hi = float4(my_hi) * (q_sc * ks_hi);
                if (!row_all_valid) {
                    #pragma unroll
                    for (ushort j = 0u; j < 4u; ++j) {
                        const uint key_lo = kt_base + k_lo0 + uint(j);
                        const uint key_hi = kt_base + k_hi0 + uint(j);
                        if constexpr (TreeMask) {
                            const bool allow_lo = q_val && (key_lo < k_end)
                                && ((key_lo < p.offset) || (((km >> (key_lo - p.offset)) & 1u) != 0u));
                            const bool allow_hi = q_val && (key_hi < k_end)
                                && ((key_hi < p.offset) || (((km >> (key_hi - p.offset)) & 1u) != 0u));
                            if (!allow_lo) {
                                lv_lo[j] = -INFINITY;
                            }
                            if (!allow_hi) {
                                lv_hi[j] = -INFINITY;
                            }
                        } else {
                            if (!q_val || key_lo > km || key_lo >= k_end) {
                                lv_lo[j] = -INFINITY;
                            }
                            if (!q_val || key_hi > km || key_hi >= k_end) {
                                lv_hi[j] = -INFINITY;
                            }
                        }
                    }
                }
                float tmax = max(
                    max(max(lv_lo.x, lv_lo.y), max(lv_lo.z, lv_lo.w)),
                    max(max(lv_hi.x, lv_hi.y), max(lv_hi.z, lv_hi.w)));
                tmax = max(tmax, simd_shuffle_xor(tmax, 1u));
                tmax = max(tmax, simd_shuffle_xor(tmax, 8u));

                bool do_rescale = false;
                float rescale = 1.0f;
                float next_max = running_max[0];
                if (next_max == -INFINITY) {
                    next_max = tmax;
                    rescale = 0.0f;
                } else if (tmax > next_max + LAZY_MAX_STEP) {
                    next_max = tmax;
                    rescale = fast::exp2(running_max[0] - next_max);
                    do_rescale = true;
                }

                float4 ex_lo;
                float4 ex_hi;
                if (row_all_valid) {
                    ex_lo = fast::exp2(lv_lo - next_max);
                    ex_hi = fast::exp2(lv_hi - next_max);
                } else {
                    ex_lo = float4(
                        (lv_lo.x == -INFINITY || next_max == -INFINITY) ? 0.0f : fast::exp2(lv_lo.x - next_max),
                        (lv_lo.y == -INFINITY || next_max == -INFINITY) ? 0.0f : fast::exp2(lv_lo.y - next_max),
                        (lv_lo.z == -INFINITY || next_max == -INFINITY) ? 0.0f : fast::exp2(lv_lo.z - next_max),
                        (lv_lo.w == -INFINITY || next_max == -INFINITY) ? 0.0f : fast::exp2(lv_lo.w - next_max));
                    ex_hi = float4(
                        (lv_hi.x == -INFINITY || next_max == -INFINITY) ? 0.0f : fast::exp2(lv_hi.x - next_max),
                        (lv_hi.y == -INFINITY || next_max == -INFINITY) ? 0.0f : fast::exp2(lv_hi.y - next_max),
                        (lv_hi.z == -INFINITY || next_max == -INFINITY) ? 0.0f : fast::exp2(lv_hi.z - next_max),
                        (lv_hi.w == -INFINITY || next_max == -INFINITY) ? 0.0f : fast::exp2(lv_hi.w - next_max));
                }
                float tsum = (ex_lo.x + ex_hi.x) + (ex_lo.y + ex_hi.y) + (ex_lo.z + ex_hi.z) + (ex_lo.w + ex_hi.w);
                tsum += simd_shuffle_xor(tsum, 1u);
                tsum += simd_shuffle_xor(tsum, 8u);
                running_sum[0] = (do_rescale ? (running_sum[0] * rescale) : running_sum[0]) + tsum;
                running_max[0] = next_max;

                smem_p4[qr * 8u + cx] = bfloat4(ex_lo * vs_lo);
                smem_p4[qr * 8u + 4u + cx] = bfloat4(ex_hi * vs_hi);
                if ((lane & 9u) == 0u) {
                    row_meta[qr] = do_rescale ? rescale : 1.0f;
                }
                const bool sg_rsc = simd_any(do_rescale);
                if (lane == 0u) {
                    band_any_rescale[uint(band) * 2u + uint(ch)] = sg_rsc ? 1u : 0u;
                }
            }
            // Barrier #2: publishes `smem_p_sep`, `row_meta`, and `band_any_rescale`, and
            // completes all reads of `stage.sc_exch` and `kv_scales_sh` before next tile.
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (band_active) {
                if ((band_any_rescale[uint(band) * 2u + 0u] | band_any_rescale[uint(band) * 2u + 1u]) != 0u) {
                    #define NN_RESCALE_OUT_ACC(I) \
                        { \
                            auto idx = out_acc.get_multidimensional_index(ushort(I)); \
                            const float rsc = row_meta[uint(band) * 16u + uint(idx[1])]; \
                            if (rsc != 1.0f) { \
                                out_acc[ushort(I)] *= rsc; \
                            } \
                        }
                    NN_ATTN_CT64(NN_RESCALE_OUT_ACC)
                    #undef NN_RESCALE_OUT_ACC
                }
                device int8_t* v_dev = reinterpret_cast<device int8_t*>(
                    const_cast<device uchar*>(pool + head_slot + ulong(p.v_offset) + ulong(ch_d_start)));
                auto dev_v_ch = tensor(v_dev, extents<int, int(SliceD), int(BK)>{}, array<int, 2>{1, int(kv_row_bytes)});
                pv32.run(pt_band, dev_v_ch, out_acc);
            }
        } else if constexpr (DepthSlices == 2u) {
            // Barrier #1 (tile > 0): completes prior tile's `pv32` reads of `stage.smem_p`
            // while letting `qk_i8` (`K` DMA) overlap with trailing `pv32` (`V` DMA).
            if (kt_base > k_start) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (tid < uint(NumBands)) {
                band_any_rescale[tid] = 0u;
            }
            const uint ex_band = uint(band) * 128u + uint(lane);
            int4 own_lo = int4(0);
            int4 own_hi = int4(0);
            if (band_active) {
                const int4 sq0 = int4(scores_i32[0],  scores_i32[1],  scores_i32[2],  scores_i32[3]);
                const int4 sq1 = int4(scores_i32[4],  scores_i32[5],  scores_i32[6],  scores_i32[7]);
                const int4 sq2 = int4(scores_i32[8],  scores_i32[9],  scores_i32[10], scores_i32[11]);
                const int4 sq3 = int4(scores_i32[12], scores_i32[13], scores_i32[14], scores_i32[15]);
                if (ch == 1u) {
                    stage.sc_exch[ex_band + 0u] = sq0;
                    stage.sc_exch[ex_band + 32u] = sq2;
                    own_lo = sq1;
                    own_hi = sq3;
                } else {
                    stage.sc_exch[ex_band + 64u] = sq1;
                    stage.sc_exch[ex_band + 96u] = sq3;
                    own_lo = sq0;
                    own_hi = sq2;
                }
            }
            // Barrier #2: publishes `stage.sc_exch`, `kv_scales_sh`, and `band_any_rescale = 0`.
            threadgroup_barrier(mem_flags::mem_threadgroup);

            bfloat4 p_lo_reg = bfloat4(0.0bf);
            bfloat4 p_hi_reg = bfloat4(0.0bf);
            const uint qr = (ch == 0u) ? qr0 : qr1;
            if (band_active) {
                const uint rd_ex = ex_band + uint(ch) * 64u;
                const int4 my_lo = own_lo + stage.sc_exch[rd_ex + 0u];
                const int4 my_hi = own_hi + stage.sc_exch[rd_ex + 32u];

                const float q_sc = (ch == 0u) ? q_sc0 : q_sc1;
                const bool q_val = (ch == 0u) ? q_val0 : q_val1;
                const uint km = (ch == 0u) ? kmax_or_mask0 : kmax_or_mask1;
                const uint k_lo0 = cx * 4u;
                const uint k_hi0 = 16u + cx * 4u;
                const float4 ks_lo = *reinterpret_cast<threadgroup const float4*>(&kv_scales_sh[k_lo0]);
                const float4 ks_hi = *reinterpret_cast<threadgroup const float4*>(&kv_scales_sh[k_hi0]);
                const float4 vs_lo = *reinterpret_cast<threadgroup const float4*>(&kv_scales_sh[uint(BK) + k_lo0]);
                const float4 vs_hi = *reinterpret_cast<threadgroup const float4*>(&kv_scales_sh[uint(BK) + k_hi0]);
                const bool row_all_valid = TreeMask
                    ? (q_val && (kt_base + uint(BK) <= p.offset) && (tile_len == uint(BK)))
                    : (q_val && (kt_base + uint(BK) - 1u <= km) && (tile_len == uint(BK)));

                float4 lv_lo = float4(my_lo) * (q_sc * ks_lo);
                float4 lv_hi = float4(my_hi) * (q_sc * ks_hi);
                if (!row_all_valid) {
                    #pragma unroll
                    for (ushort j = 0u; j < 4u; ++j) {
                        const uint key_lo = kt_base + k_lo0 + uint(j);
                        const uint key_hi = kt_base + k_hi0 + uint(j);
                        if constexpr (TreeMask) {
                            const bool allow_lo = q_val && (key_lo < k_end)
                                && ((key_lo < p.offset) || (((km >> (key_lo - p.offset)) & 1u) != 0u));
                            const bool allow_hi = q_val && (key_hi < k_end)
                                && ((key_hi < p.offset) || (((km >> (key_hi - p.offset)) & 1u) != 0u));
                            if (!allow_lo) {
                                lv_lo[j] = -INFINITY;
                            }
                            if (!allow_hi) {
                                lv_hi[j] = -INFINITY;
                            }
                        } else {
                            if (!q_val || key_lo > km || key_lo >= k_end) {
                                lv_lo[j] = -INFINITY;
                            }
                            if (!q_val || key_hi > km || key_hi >= k_end) {
                                lv_hi[j] = -INFINITY;
                            }
                        }
                    }
                }
                float tmax = max(
                    max(max(lv_lo.x, lv_lo.y), max(lv_lo.z, lv_lo.w)),
                    max(max(lv_hi.x, lv_hi.y), max(lv_hi.z, lv_hi.w)));
                tmax = max(tmax, simd_shuffle_xor(tmax, 1u));
                tmax = max(tmax, simd_shuffle_xor(tmax, 8u));

                bool do_rescale = false;
                float rescale = 1.0f;
                float next_max = running_max[0];
                if (next_max == -INFINITY) {
                    next_max = tmax;
                    rescale = 0.0f;
                } else if (tmax > next_max + LAZY_MAX_STEP) {
                    next_max = tmax;
                    rescale = fast::exp2(running_max[0] - next_max);
                    do_rescale = true;
                }

                float4 ex_lo;
                float4 ex_hi;
                if (row_all_valid) {
                    ex_lo = fast::exp2(lv_lo - next_max);
                    ex_hi = fast::exp2(lv_hi - next_max);
                } else {
                    ex_lo = float4(
                        (lv_lo.x == -INFINITY || next_max == -INFINITY) ? 0.0f : fast::exp2(lv_lo.x - next_max),
                        (lv_lo.y == -INFINITY || next_max == -INFINITY) ? 0.0f : fast::exp2(lv_lo.y - next_max),
                        (lv_lo.z == -INFINITY || next_max == -INFINITY) ? 0.0f : fast::exp2(lv_lo.z - next_max),
                        (lv_lo.w == -INFINITY || next_max == -INFINITY) ? 0.0f : fast::exp2(lv_lo.w - next_max));
                    ex_hi = float4(
                        (lv_hi.x == -INFINITY || next_max == -INFINITY) ? 0.0f : fast::exp2(lv_hi.x - next_max),
                        (lv_hi.y == -INFINITY || next_max == -INFINITY) ? 0.0f : fast::exp2(lv_hi.y - next_max),
                        (lv_hi.z == -INFINITY || next_max == -INFINITY) ? 0.0f : fast::exp2(lv_hi.z - next_max),
                        (lv_hi.w == -INFINITY || next_max == -INFINITY) ? 0.0f : fast::exp2(lv_hi.w - next_max));
                }
                float tsum = (ex_lo.x + ex_hi.x) + (ex_lo.y + ex_hi.y) + (ex_lo.z + ex_hi.z) + (ex_lo.w + ex_hi.w);
                tsum += simd_shuffle_xor(tsum, 1u);
                tsum += simd_shuffle_xor(tsum, 8u);
                running_sum[0] = (do_rescale ? (running_sum[0] * rescale) : running_sum[0]) + tsum;
                running_max[0] = next_max;

                p_lo_reg = bfloat4(ex_lo * vs_lo);
                p_hi_reg = bfloat4(ex_hi * vs_hi);
                if ((lane & 9u) == 0u) {
                    row_meta[qr] = do_rescale ? rescale : 1.0f;
                    if (do_rescale) {
                        band_any_rescale[band] = 1u;
                    }
                }
            }
            // Barrier #3: completes all reads of `stage.sc_exch` and `kv_scales_sh`,
            // and publishes `row_meta` / `band_any_rescale` before aliasing `stage.smem_p`.
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (band_active) {
                smem_p4[qr * 8u + cx] = p_lo_reg;
                smem_p4[qr * 8u + 4u + cx] = p_hi_reg;
                if (band_any_rescale[band] != 0u) {
                    #define NN_RESCALE_OUT_ACC_4B(I) \
                        { \
                            auto idx = out_acc.get_multidimensional_index(ushort(I)); \
                            const float rsc = row_meta[uint(band) * 16u + uint(idx[1])]; \
                            if (rsc != 1.0f) { \
                                out_acc[ushort(I)] *= rsc; \
                            } \
                        }
                    NN_ATTN_CT64(NN_RESCALE_OUT_ACC_4B)
                    #undef NN_RESCALE_OUT_ACC_4B
                }
            }
            // Barrier #4: publishes `stage.smem_p` for direct-DMA `pv32`.
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (band_active) {
                device int8_t* v_dev = reinterpret_cast<device int8_t*>(
                    const_cast<device uchar*>(pool + head_slot + ulong(p.v_offset) + ulong(ch_d_start)));
                auto dev_v_ch = tensor(v_dev, extents<int, int(SliceD), int(BK)>{}, array<int, 2>{1, int(kv_row_bytes)});
                pv32.run(pt_band, dev_v_ch, out_acc);
            }
        } else {
            // Barrier #1 (`HD = 128`): publishes `kv_scales_sh` and completes prior tile's
            // `pv32` reads of `stage.smem_p` (2 barriers/page total).
            threadgroup_barrier(mem_flags::mem_threadgroup);

            bool sg_any_rescale = false;
            if (band_active) {
                const int4 sc_quad[4] = {
                    int4(scores_i32[0],  scores_i32[1],  scores_i32[2],  scores_i32[3]),
                    int4(scores_i32[4],  scores_i32[5],  scores_i32[6],  scores_i32[7]),
                    int4(scores_i32[8],  scores_i32[9],  scores_i32[10], scores_i32[11]),
                    int4(scores_i32[12], scores_i32[13], scores_i32[14], scores_i32[15]),
                };
                const uint k_lo0 = cx * 4u;
                const uint k_hi0 = 16u + cx * 4u;
                const float4 ks_lo = *reinterpret_cast<threadgroup const float4*>(&kv_scales_sh[k_lo0]);
                const float4 ks_hi = *reinterpret_cast<threadgroup const float4*>(&kv_scales_sh[k_hi0]);
                const float4 vs_lo = *reinterpret_cast<threadgroup const float4*>(&kv_scales_sh[uint(BK) + k_lo0]);
                const float4 vs_hi = *reinterpret_cast<threadgroup const float4*>(&kv_scales_sh[uint(BK) + k_hi0]);
                bool any_rsc = false;

                #pragma unroll
                for (uint r_sub = 0u; r_sub < 2u; ++r_sub) {
                    const uint qr = (r_sub == 0u) ? qr0 : qr1;
                    const float q_sc = (r_sub == 0u) ? q_sc0 : q_sc1;
                    const bool q_val = (r_sub == 0u) ? q_val0 : q_val1;
                    const uint km = (r_sub == 0u) ? kmax_or_mask0 : kmax_or_mask1;
                    const bool row_all_valid = TreeMask
                        ? (q_val && (kt_base + uint(BK) <= p.offset) && (tile_len == uint(BK)))
                        : (q_val && (kt_base + uint(BK) - 1u <= km) && (tile_len == uint(BK)));

                    float4 lv_lo = float4(sc_quad[r_sub]) * (q_sc * ks_lo);
                    float4 lv_hi = float4(sc_quad[2u + r_sub]) * (q_sc * ks_hi);
                    if (!row_all_valid) {
                        #pragma unroll
                        for (ushort j = 0u; j < 4u; ++j) {
                            const uint key_lo = kt_base + k_lo0 + uint(j);
                            const uint key_hi = kt_base + k_hi0 + uint(j);
                            if constexpr (TreeMask) {
                                const bool allow_lo = q_val && (key_lo < k_end)
                                    && ((key_lo < p.offset) || (((km >> (key_lo - p.offset)) & 1u) != 0u));
                                const bool allow_hi = q_val && (key_hi < k_end)
                                    && ((key_hi < p.offset) || (((km >> (key_hi - p.offset)) & 1u) != 0u));
                                if (!allow_lo) {
                                    lv_lo[j] = -INFINITY;
                                }
                                if (!allow_hi) {
                                    lv_hi[j] = -INFINITY;
                                }
                            } else {
                                if (!q_val || key_lo > km || key_lo >= k_end) {
                                    lv_lo[j] = -INFINITY;
                                }
                                if (!q_val || key_hi > km || key_hi >= k_end) {
                                    lv_hi[j] = -INFINITY;
                                }
                            }
                        }
                    }
                    float tmax = max(
                        max(max(lv_lo.x, lv_lo.y), max(lv_lo.z, lv_lo.w)),
                        max(max(lv_hi.x, lv_hi.y), max(lv_hi.z, lv_hi.w)));
                    tmax = max(tmax, simd_shuffle_xor(tmax, 1u));
                    tmax = max(tmax, simd_shuffle_xor(tmax, 8u));

                    bool do_rescale = false;
                    float rescale = 1.0f;
                    float next_max = running_max[r_sub];
                    if (next_max == -INFINITY) {
                        next_max = tmax;
                        rescale = 0.0f;
                    } else if (tmax > next_max + LAZY_MAX_STEP) {
                        next_max = tmax;
                        rescale = fast::exp2(running_max[r_sub] - next_max);
                        do_rescale = true;
                    }

                    float4 ex_lo;
                    float4 ex_hi;
                    if (row_all_valid) {
                        ex_lo = fast::exp2(lv_lo - next_max);
                        ex_hi = fast::exp2(lv_hi - next_max);
                    } else {
                        ex_lo = float4(
                            (lv_lo.x == -INFINITY || next_max == -INFINITY) ? 0.0f : fast::exp2(lv_lo.x - next_max),
                            (lv_lo.y == -INFINITY || next_max == -INFINITY) ? 0.0f : fast::exp2(lv_lo.y - next_max),
                            (lv_lo.z == -INFINITY || next_max == -INFINITY) ? 0.0f : fast::exp2(lv_lo.z - next_max),
                            (lv_lo.w == -INFINITY || next_max == -INFINITY) ? 0.0f : fast::exp2(lv_lo.w - next_max));
                        ex_hi = float4(
                            (lv_hi.x == -INFINITY || next_max == -INFINITY) ? 0.0f : fast::exp2(lv_hi.x - next_max),
                            (lv_hi.y == -INFINITY || next_max == -INFINITY) ? 0.0f : fast::exp2(lv_hi.y - next_max),
                            (lv_hi.z == -INFINITY || next_max == -INFINITY) ? 0.0f : fast::exp2(lv_hi.z - next_max),
                            (lv_hi.w == -INFINITY || next_max == -INFINITY) ? 0.0f : fast::exp2(lv_hi.w - next_max));
                    }
                    float tsum = (ex_lo.x + ex_hi.x) + (ex_lo.y + ex_hi.y) + (ex_lo.z + ex_hi.z) + (ex_lo.w + ex_hi.w);
                    tsum += simd_shuffle_xor(tsum, 1u);
                    tsum += simd_shuffle_xor(tsum, 8u);
                    running_sum[r_sub] = (do_rescale ? (running_sum[r_sub] * rescale) : running_sum[r_sub]) + tsum;
                    running_max[r_sub] = next_max;

                    smem_p4[qr * 8u + cx] = bfloat4(ex_lo * vs_lo);
                    smem_p4[qr * 8u + 4u + cx] = bfloat4(ex_hi * vs_hi);
                    if ((lane & 9u) == 0u) {
                        row_meta[qr] = do_rescale ? rescale : 1.0f;
                    }
                    any_rsc = any_rsc || do_rescale;
                }
                sg_any_rescale = simd_any(any_rsc);
            }
            // Barrier #2 (`HD = 128`): publishes `stage.smem_p`/`row_meta` and completes all
            // reads of `kv_scales_sh` before the next tile overwrites `kv_scales_sh`.
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (band_active) {
                if (sg_any_rescale) {
                    #pragma unroll
                    for (ushort i = 0; i < out_acc.get_capacity(); ++i) {
                        if (!out_acc.is_valid_element(i)) {
                            continue;
                        }
                        auto idx = out_acc.get_multidimensional_index(i);
                        const float rsc = row_meta[uint(band) * 16u + uint(idx[1])];
                        if (rsc != 1.0f) {
                            out_acc[i] *= rsc;
                        }
                    }
                }
                device int8_t* v_dev = reinterpret_cast<device int8_t*>(
                    const_cast<device uchar*>(pool + head_slot + ulong(p.v_offset) + ulong(ch_d_start)));
                auto dev_v_ch = tensor(v_dev, extents<int, int(SliceD), int(BK)>{}, array<int, 2>{1, int(kv_row_bytes)});
                pv32.run(pt_band, dev_v_ch, out_acc);
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if constexpr (SplitKv) {
        if (band_active) {
            if constexpr (DepthSlices == 2u) {
                if ((lane & 9u) == 0u) {
                    const uint qr = (ch == 0u) ? qr0 : qr1;
                    stage.init.q_sc_init[qr] = running_max[0];
                    row_meta[qr] = running_sum[0];
                }
            } else if ((lane & 9u) == 0u) {
                stage.init.q_sc_init[qr0] = running_max[0];
                row_meta[qr0] = running_sum[0];
                stage.init.q_sc_init[qr1] = running_max[1];
                row_meta[qr1] = running_sum[1];
            }
        }
        if (tid < q_valid_rows) {
            const uint qf = q_start + tid;
            const uint qi = qf / gqa;
            const uint h = kvh * gqa + (qf % gqa);
            stage.init.qh_row_idx[tid] = qi * p.qheads + h;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < q_valid_rows) {
            const uint qh_idx = stage.init.qh_row_idx[tid];
            const ulong m_idx = (split_qh_base + ulong(qh_idx)) * 2ul;
            *reinterpret_cast<device float2*>(&meta[m_idx]) = float2(stage.init.q_sc_init[tid], row_meta[tid]);
        }

        if (band_active) {
            const ulong split_elem_base = split_qh_base * ulong(HD);
            #define NN_STORE_PARTIAL_ELEM(I) \
                { \
                    auto idx = out_acc.get_multidimensional_index(ushort(I)); \
                    const uint row_i = uint(band) * 16u + uint(idx[1]); \
                    if (q_start + row_i < total_q_rows) { \
                        const uint d_i = ch_d_start + uint(idx[0]); \
                        out_or_partial[split_elem_base + ulong(stage.init.qh_row_idx[row_i]) * ulong(HD) + ulong(d_i)] = \
                            out_acc[ushort(I)]; \
                    } \
                }
            NN_ATTN_CT64(NN_STORE_PARTIAL_ELEM)
            #undef NN_STORE_PARTIAL_ELEM
        }
    } else {
        if (band_active) {
            if constexpr (DepthSlices == 2u) {
                if ((lane & 9u) == 0u) {
                    row_meta[(ch == 0u) ? qr0 : qr1] = running_sum[0];
                }
            } else if ((lane & 9u) == 0u) {
                row_meta[qr0] = running_sum[0];
                row_meta[qr1] = running_sum[1];
            }
        }
        if (tid < q_valid_rows) {
            const uint qf = q_start + tid;
            const uint qi = qf / gqa;
            const uint h = kvh * gqa + (qf % gqa);
            stage.init.qh_row_idx[tid] = qi * p.qheads + h;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (band_active) {
            #define NN_STORE_OUT_ELEM(I) \
                { \
                    auto idx = out_acc.get_multidimensional_index(ushort(I)); \
                    const uint row_i = uint(band) * 16u + uint(idx[1]); \
                    if (q_start + row_i < total_q_rows) { \
                        const uint d_i = ch_d_start + uint(idx[0]); \
                        const float denom = row_meta[row_i]; \
                        const float inv_d = (denom > 0.0f && isfinite(denom)) ? (1.0f / denom) : 0.0f; \
                        out_or_partial[ulong(stage.init.qh_row_idx[row_i]) * ulong(HD) + ulong(d_i)] = \
                            out_acc[ushort(I)] * inv_d; \
                    } \
                }
            NN_ATTN_CT64(NN_STORE_OUT_ELEM)
            #undef NN_STORE_OUT_ELEM
        }
    }
}

template <ushort HD, ushort NumBands = 4u>
kernel void attention_prefill_tensor_paged_int8_impl(device const float* q [[buffer(0)]],
                                                     device const uchar* pool [[buffer(1)]],
                                                     device const uint* page_table [[buffer(2)]],
                                                     device float* out [[buffer(3)]],
                                                     constant TensorPrefillPagedAttnParams& p [[buffer(4)]],
                                                     uint2 group [[threadgroup_position_in_grid]],
                                                     uint tid [[thread_index_in_threadgroup]]) {
    threadgroup Int8AttnTgMem<HD, NumBands> tg_mem;
    attention_prefill_tensor_paged_int8_core<HD, NumBands, false, false>(
        q, pool, page_table, out, nullptr, p, nullptr, tg_mem, group, tid);
}

using AttnPrefillTensorPagedBf16Fn = void(device const float*, device const uchar*, device const uint*,
                                          device float*, constant TensorPrefillPagedAttnParams&,
                                          device const uchar*, device const float*,
                                          uint2, uint);
using AttnPrefillTensorPagedFn = void(device const float*, device const uchar*, device const uint*,
                                      device float*, constant TensorPrefillPagedAttnParams&, uint2, uint);

template [[host_name("attention_prefill_tensor_paged_hd128_bf16")]] kernel AttnPrefillTensorPagedBf16Fn attention_prefill_tensor_paged_bf16_impl<128u, false>;
template [[host_name("attention_prefill_tensor_paged_hd128_int8")]] kernel AttnPrefillTensorPagedFn attention_prefill_tensor_paged_int8_impl<128u, 4u>;
template [[host_name("attention_prefill_tensor_paged_hd256_bf16")]] kernel AttnPrefillTensorPagedBf16Fn attention_prefill_tensor_paged_bf16_impl<256u, false>;
template [[host_name("attention_prefill_tensor_paged_prequant_hd256_bf16")]] kernel AttnPrefillTensorPagedBf16Fn attention_prefill_tensor_paged_bf16_impl<256u, true>;
template [[host_name("attention_prefill_tensor_paged_hd256_int8")]] kernel AttnPrefillTensorPagedFn attention_prefill_tensor_paged_int8_impl<256u, 4u>;

using AttnPrefillTensorPagedSplitPrequantFn = void(device const float*, device const uchar*, device const uint*,
                                                   device float*, device float*,
                                                   constant TensorPrefillPagedAttnParams&,
                                                   device const uchar*, device const float*, uint2, uint);
template [[host_name("attention_prefill_tensor_paged_split_prequant_hd256_bf16")]] kernel AttnPrefillTensorPagedSplitPrequantFn attention_prefill_tensor_paged_split_prequant_bf16_impl<256u>;

// Split-KV variant of `attention_prefill_tensor_paged_int8_impl` (`8.52 KiB` TG SRAM ->
// `3` TGs/core = `100%` occupancy, SLC-coherent `qb`-inner `group.y` mapping).
template <ushort HD, ushort NumBands = 4u>
kernel void attention_prefill_tensor_paged_split_int8_impl(device const float* q [[buffer(0)]],
                                                           device const uchar* pool [[buffer(1)]],
                                                           device const uint* page_table [[buffer(2)]],
                                                           device float* partial [[buffer(3)]],
                                                           device float* meta [[buffer(4)]],
                                                           constant TensorPrefillPagedAttnParams& p [[buffer(5)]],
                                                           uint2 group [[threadgroup_position_in_grid]],
                                                           uint tid [[thread_index_in_threadgroup]]) {
    threadgroup Int8AttnTgMem<HD, NumBands> tg_mem;
    attention_prefill_tensor_paged_int8_core<HD, NumBands, true, false>(
        q, pool, page_table, partial, meta, p, nullptr, tg_mem, group, tid);
}

using AttnPrefillTensorPagedSplitFn = void(device const float*, device const uchar*, device const uint*,
                                           device float*, device float*,
                                           constant TensorPrefillPagedAttnParams&, uint2, uint);

template [[host_name("attention_prefill_tensor_paged_split_bq16_hd128_int8")]] kernel AttnPrefillTensorPagedSplitFn attention_prefill_tensor_paged_split_int8_impl<128u, 1u>;
template [[host_name("attention_prefill_tensor_paged_split_hd128_int8")]] kernel AttnPrefillTensorPagedSplitFn attention_prefill_tensor_paged_split_int8_impl<128u, 4u>;
template [[host_name("attention_prefill_tensor_paged_split_hd256_int8")]] kernel AttnPrefillTensorPagedSplitFn attention_prefill_tensor_paged_split_int8_impl<256u, 4u>;
template [[host_name("attention_prefill_tensor_paged_split_bq48_hd256_int8")]] kernel AttnPrefillTensorPagedSplitFn attention_prefill_tensor_paged_split_int8_impl<256u, 3u>;
template [[host_name("attention_prefill_tensor_paged_split_bq32_hd256_int8")]] kernel AttnPrefillTensorPagedSplitFn attention_prefill_tensor_paged_split_int8_impl<256u, 2u>;

// Additive tree-masked Split-KV variant (`tokens <= 16`, `anc_masks[qi]` bitmask over
// `[p.offset, p.offset + p.tokens)`), sharing the `8.52 KiB` direct-DMA `pv32` core.
template <ushort HD, ushort NumBands = 4u>
kernel void attention_prefill_tensor_paged_split_tree_int8_impl(device const float* q [[buffer(0)]],
                                                                device const uchar* pool [[buffer(1)]],
                                                                device const uint* page_table [[buffer(2)]],
                                                                device float* partial [[buffer(3)]],
                                                                device float* meta [[buffer(4)]],
                                                                constant TensorPrefillPagedAttnParams& p [[buffer(5)]],
                                                                constant uint* anc_masks [[buffer(6)]],
                                                                uint2 group [[threadgroup_position_in_grid]],
                                                                uint tid [[thread_index_in_threadgroup]]) {
    threadgroup Int8AttnTgMem<HD, NumBands> tg_mem;
    attention_prefill_tensor_paged_int8_core<HD, NumBands, true, true>(
        q, pool, page_table, partial, meta, p, anc_masks, tg_mem, group, tid);
}

using AttnPrefillTensorPagedSplitTreeFn = void(device const float*, device const uchar*, device const uint*,
                                               device float*, device float*,
                                               constant TensorPrefillPagedAttnParams&, constant uint*, uint2, uint);

template [[host_name("attention_prefill_tensor_paged_split_tree_hd128_int8")]] kernel AttnPrefillTensorPagedSplitTreeFn attention_prefill_tensor_paged_split_tree_int8_impl<128u, 4u>;
template [[host_name("attention_prefill_tensor_paged_split_tree_hd256_int8")]] kernel AttnPrefillTensorPagedSplitTreeFn attention_prefill_tensor_paged_split_tree_int8_impl<256u, 4u>;
template [[host_name("attention_prefill_tensor_paged_split_tree_bq48_hd256_int8")]] kernel AttnPrefillTensorPagedSplitTreeFn attention_prefill_tensor_paged_split_tree_int8_impl<256u, 3u>;
template [[host_name("attention_prefill_tensor_paged_split_tree_bq32_hd256_int8")]] kernel AttnPrefillTensorPagedSplitTreeFn attention_prefill_tensor_paged_split_tree_int8_impl<256u, 2u>;

// Shared Apple10+ Metal 4 direct-DMA `bfloat x bfloat -> float` Split-KV paged FlashAttention
// (`HD = {128, 256}`, `BQ = 64`, `BK = 32`, causal and tree-masked).
//
// Reads BOTH `K` and `V` directly from paged `device bfloat*` slots via hardware `tensor` DMA
// on full `32`-key page tiles (zero `K` staging, zero `V` staging, zero INT8 quant/dequant ALU,
// exact BF16 precision) while staying at `<= 10.27 KiB` TG SRAM (`3` TGs/core = `24` warps/core
// = `100%` occupancy on Apple10).
template <ushort HD, ushort NumBands>
struct alignas(16) Bf16SplitAttnTgMem {
    enum : uint {
        BQ = uint(NumBands) * 16u,
        BK = 32u,
        SliceD = 128u,
        DepthSlices = uint(HD) / 128u,
    };

    union Stage {
        float  m_init[BQ];
        float4 sc_exch[(DepthSlices == 2u) ? (NumBands * 128u) : 1u];
        bfloat p_hi[BQ * 16u];
        bfloat kv_tail[DepthSlices * 16u * SliceD];
    };

    alignas(16) Stage stage;
    alignas(16) bfloat smem_p[BQ * 16u];
    float row_meta[BQ];
    uint tg_any_rescale;
};

template <ushort HD, ushort NumBands, bool TreeMask>
static inline void attention_prefill_tensor_paged_split_bf16_core(
    device const float* q,
    device const uchar* pool,
    device const uint* page_table,
    device float* partial,
    device float* meta,
    constant TensorPrefillPagedAttnParams& p,
    constant uint* anc_masks,
    threadgroup Bf16SplitAttnTgMem<HD, NumBands>& tg_mem,
    uint2 group,
    uint tid) {
    constexpr ushort BQ = NumBands * 16u;
    constexpr ushort BK = 32u;
    constexpr ushort SliceD = 128u;
    constexpr ushort DepthSlices = HD / SliceD;
    constexpr ushort Threads = NumBands * DepthSlices * 32u;
    constexpr float LOG2E = 1.4426950408889634f;

    static_assert(sizeof(Bf16SplitAttnTgMem<HD, NumBands>) <= 10768u,
                  "Bf16SplitAttnTgMem must stay <= 10768 bytes (10.52 KiB) for 3 TGs/core");

    const uint gqa = p.qheads / p.kheads;
    const uint total_q_rows = p.tokens * gqa;
    const uint num_q_blocks = (total_q_rows + uint(BQ) - 1u) / uint(BQ);
    if (num_q_blocks == 0u || group.x >= p.kheads || p.head_dim != uint(HD)) {
        return;
    }
    if constexpr (TreeMask) {
        if (p.tokens == 0u || p.tokens > 16u) {
            return;
        }
    } else {
        (void)anc_masks;
    }

    const uint splits = max(p.splits, 1u);
    const uint split = group.y / num_q_blocks;
    const uint qb_rem = group.y % num_q_blocks;
    const uint qb = TreeMask ? qb_rem : (num_q_blocks - 1u - qb_rem);
    if (split >= splits) {
        return;
    }

    const uint kvh = group.x;
    const uint q_start = qb * uint(BQ);
    const uint q_valid_rows = min(uint(BQ), total_q_rows - q_start);
    const uint k_end_limit = TreeMask
        ? (p.offset + p.tokens)
        : (p.offset + ((q_start + q_valid_rows - 1u) / gqa) + 1u);
    const uint k_start = split * p.chunk;
    const uint k_end = min(k_end_limit, k_start + p.chunk);

    const uint total_qh = p.tokens * p.qheads;
    const ulong split_qh_base = ulong(split) * ulong(total_qh);

    if (k_start >= k_end) {
        if (tid < q_valid_rows) {
            const uint qf = q_start + tid;
            const uint qi = qf / gqa;
            const uint h = kvh * gqa + (qf % gqa);
            const ulong m_idx = (split_qh_base + ulong(qi) * ulong(p.qheads) + ulong(h)) * 2ul;
            *reinterpret_cast<device float2*>(&meta[m_idx]) = float2(-INFINITY, 0.0f);
        }
        return;
    }

    const ushort sg = ushort(tid >> 5u);
    const ushort lane = ushort(tid & 31u);
    const ushort band = sg / DepthSlices;
    const ushort ch = sg % DepthSlices;
    const uint ch_d_start = uint(ch) * uint(SliceD);
    const bool band_active = (uint(band) * 16u < q_valid_rows);
    const short2 mcoord = mxu_coord(lane);
    const uint cx = uint(mcoord.x >> 2);
    const uint cy = uint(mcoord.y);

    threadgroup auto& stage = tg_mem.stage;
    threadgroup bfloat* smem_p = tg_mem.smem_p;
    threadgroup float* row_meta = tg_mem.row_meta;
    threadgroup uint& tg_any_rescale = tg_mem.tg_any_rescale;

    auto pt_band = tensor(
        &smem_p[uint(band) * 16u * 16u],
        extents<int, 16, 16>{},
        array<int, 2>{1, 16});
    auto pt_band_hi = tensor(
        &stage.p_hi[uint(band) * 16u * 16u],
        extents<int, 16, 16>{},
        array<int, 2>{1, 16});
    auto smem_v_ch = tensor(
        &stage.kv_tail[uint(ch) * 16u * uint(SliceD)],
        extents<int, SliceD, 16>{},
        array<int, 2>{1, int(SliceD)});

    constexpr auto qk_desc = matmul2d_descriptor(
        16, BK, SliceD, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto pv16_desc = matmul2d_descriptor(
        16, SliceD, 16, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroup> qk_bf16;
    matmul2d<pv16_desc, execution_simdgroup> pv16;

    using q_ct_bf16_t = decltype(qk_bf16.template get_left_input_cooperative_tensor<bfloat, bfloat, float>());
    auto q_ct_bf16 = qk_bf16.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    // `16 x 128` cooperative tensors hold exactly `64` elements per lane (`NN_ATTN_CT64`).
    if (band_active) {
        #define NN_BF16S_LOAD_Q_CT_ELEM(I) \
            { \
                auto idx = q_ct_bf16.get_multidimensional_index(ushort(I)); \
                const uint qr = uint(band) * 16u + uint(idx[1]); \
                const uint q_flat = q_start + qr; \
                if (q_flat < total_q_rows) { \
                    const uint qi = q_flat / gqa; \
                    const uint h = kvh * gqa + (q_flat % gqa); \
                    const uint d = ch_d_start + uint(idx[0]); \
                    q_ct_bf16[ushort(I)] = bfloat(q[(ulong(qi) * ulong(p.qheads) + ulong(h)) * ulong(HD) + ulong(d)]); \
                } else { \
                    q_ct_bf16[ushort(I)] = bfloat(0.0f); \
                } \
            }
        NN_ATTN_CT64(NN_BF16S_LOAD_Q_CT_ELEM)
        #undef NN_BF16S_LOAD_Q_CT_ELEM
    }

    auto out_acc = pv16.template get_destination_cooperative_tensor<decltype(pt_band), decltype(smem_v_ch), float>();
    #define NN_BF16S_ZERO_OUT_ACC(I) out_acc[ushort(I)] = 0.0f;
    NN_ATTN_CT64(NN_BF16S_ZERO_OUT_ACC)
    #undef NN_BF16S_ZERO_OUT_ACC
    #define NN_BF16S_RESCALE_OUT_ACC(I) \
        { \
            auto idx = out_acc.get_multidimensional_index(ushort(I)); \
            const float rsc = row_meta[uint(band) * 16u + uint(idx[1])]; \
            if (rsc != 1.0f) { \
                out_acc[ushort(I)] *= rsc; \
            } \
        }

    constexpr uint VChunksPerRow = uint(HD) / 16u;
    constexpr uint VTotalChunks = 16u * VChunksPerRow;

    const uint qr0 = uint(band) * 16u + cy;
    const uint qr1 = qr0 + 8u;
    const bool q_val0 = (q_start + qr0 < total_q_rows);
    const bool q_val1 = (q_start + qr1 < total_q_rows);
    const uint qi0 = (q_start + qr0) / gqa;
    const uint qi1 = (q_start + qr1) / gqa;
    const uint kmax_or_mask0 = TreeMask
        ? ((q_val0 && qi0 < 16u) ? anc_masks[qi0] : 0u)
        : (p.offset + qi0);
    const uint kmax_or_mask1 = TreeMask
        ? ((q_val1 && qi1 < 16u) ? anc_masks[qi1] : 0u)
        : (p.offset + qi1);

    constexpr uint SoftmaxRowsPerSg = (DepthSlices == 2u) ? 1u : 2u;
    float running_max[SoftmaxRowsPerSg];
    float running_sum[SoftmaxRowsPerSg];
    #pragma unroll
    for (uint r = 0u; r < SoftmaxRowsPerSg; ++r) {
        running_max[r] = -INFINITY;
        running_sum[r] = 0.0f;
    }

    const float score_scale = p.scale * LOG2E;
    const ulong hbytes = ulong(HD) * 2ul;
    const ulong kv_row_bytes = ulong(p.kheads) * hbytes;
    const int kv_stride_elems = int(p.kheads * uint(HD));
    threadgroup bfloat4* smem_p4 = reinterpret_cast<threadgroup bfloat4*>(smem_p);

    constexpr float LAZY_MAX_STEP = 4.0f;
    for (uint kt_base = k_start; kt_base < k_end; kt_base += uint(BK)) {
        const uint tile_len = min(uint(BK), k_end - kt_base);
        const uint phys = page_table[kt_base / p.page_size];
        const uint in_page0 = kt_base % p.page_size;
        const ulong page_slot = ulong(phys) * p.slot_bytes;
        const ulong head_slot = page_slot + ulong(in_page0 * p.kheads + kvh) * hbytes;
        const bool full_page_tile = (tile_len == uint(BK)) && (in_page0 + uint(BK) <= p.page_size);

        if (tid == 0u) {
            tg_any_rescale = 0u;
        }

        // Physical KV pages are always >= 32 rows (`page_size % 32 == 0`, `kt_base % 32 == 0`),
        // so all 32 K rows reside inside `phys`. Any unused tail columns `>= tile_len` are masked
        // to `-INFINITY` before softmax reductions.
        device bfloat* k_dev = reinterpret_cast<device bfloat*>(
            const_cast<device uchar*>(pool + head_slot + ulong(p.k_offset) + ulong(ch_d_start) * 2ul));
        auto dev_k_ch = tensor(k_dev, extents<int, SliceD, BK>{}, array<int, 2>{1, kv_stride_elems});
        auto scores_f32 = qk_bf16.template get_destination_cooperative_tensor<q_ct_bf16_t, decltype(dev_k_ch), float>();
        if (band_active) {
            qk_bf16.run(q_ct_bf16, dev_k_ch, scores_f32);
        }

        bfloat4 p_hi_reg[SoftmaxRowsPerSg];
        if constexpr (DepthSlices == 2u) {
            const uint ex_band = uint(band) * 128u + uint(lane);
            float4 own_lo = float4(0.0f);
            float4 own_hi = float4(0.0f);
            if (band_active) {
                const float4 sq0 = float4(scores_f32[0],  scores_f32[1],  scores_f32[2],  scores_f32[3]);
                const float4 sq1 = float4(scores_f32[4],  scores_f32[5],  scores_f32[6],  scores_f32[7]);
                const float4 sq2 = float4(scores_f32[8],  scores_f32[9],  scores_f32[10], scores_f32[11]);
                const float4 sq3 = float4(scores_f32[12], scores_f32[13], scores_f32[14], scores_f32[15]);
                if (ch == 1u) {
                    stage.sc_exch[ex_band + 0u] = sq0;
                    stage.sc_exch[ex_band + 32u] = sq2;
                    own_lo = sq1;
                    own_hi = sq3;
                } else {
                    stage.sc_exch[ex_band + 64u] = sq1;
                    stage.sc_exch[ex_band + 96u] = sq3;
                    own_lo = sq0;
                    own_hi = sq2;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float4 my_lo = float4(0.0f);
            float4 my_hi = float4(0.0f);
            if (band_active) {
                const uint rd_ex = ex_band + uint(ch) * 64u;
                my_lo = own_lo + stage.sc_exch[rd_ex + 0u];
                my_hi = own_hi + stage.sc_exch[rd_ex + 32u];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (band_active) {
                const uint qr = (ch == 0u) ? qr0 : qr1;
                const bool q_val = (ch == 0u) ? q_val0 : q_val1;
                const uint km = (ch == 0u) ? kmax_or_mask0 : kmax_or_mask1;
                const uint k_lo0 = cx * 4u;
                const uint k_hi0 = 16u + cx * 4u;
                const bool row_all_valid = TreeMask
                    ? (q_val && (kt_base + uint(BK) <= p.offset) && (tile_len == uint(BK)))
                    : (q_val && (kt_base + uint(BK) - 1u <= km) && (tile_len == uint(BK)));

                float4 lv_lo = my_lo * score_scale;
                float4 lv_hi = my_hi * score_scale;
                if (!row_all_valid) {
                    #pragma unroll
                    for (ushort j = 0u; j < 4u; ++j) {
                        const uint key_lo = kt_base + k_lo0 + uint(j);
                        const uint key_hi = kt_base + k_hi0 + uint(j);
                        if constexpr (TreeMask) {
                            const bool allow_lo = q_val && (key_lo < k_end)
                                && ((key_lo < p.offset) || (((km >> (key_lo - p.offset)) & 1u) != 0u));
                            const bool allow_hi = q_val && (key_hi < k_end)
                                && ((key_hi < p.offset) || (((km >> (key_hi - p.offset)) & 1u) != 0u));
                            if (!allow_lo) {
                                lv_lo[j] = -INFINITY;
                            }
                            if (!allow_hi) {
                                lv_hi[j] = -INFINITY;
                            }
                        } else {
                            if (!q_val || key_lo > km || key_lo >= k_end) {
                                lv_lo[j] = -INFINITY;
                            }
                            if (!q_val || key_hi > km || key_hi >= k_end) {
                                lv_hi[j] = -INFINITY;
                            }
                        }
                    }
                }
                float tmax = max(
                    max(max(lv_lo.x, lv_lo.y), max(lv_lo.z, lv_lo.w)),
                    max(max(lv_hi.x, lv_hi.y), max(lv_hi.z, lv_hi.w)));
                tmax = max(tmax, simd_shuffle_xor(tmax, 1u));
                tmax = max(tmax, simd_shuffle_xor(tmax, 8u));

                bool do_rescale = false;
                float rescale = 1.0f;
                float next_max = running_max[0];
                if (next_max == -INFINITY) {
                    next_max = tmax;
                    rescale = 0.0f;
                } else if (tmax > next_max + LAZY_MAX_STEP) {
                    next_max = tmax;
                    rescale = fast::exp2(running_max[0] - next_max);
                    do_rescale = true;
                }

                float4 ex_lo;
                float4 ex_hi;
                if (row_all_valid) {
                    ex_lo = fast::exp2(lv_lo - next_max);
                    ex_hi = fast::exp2(lv_hi - next_max);
                } else {
                    ex_lo = float4(
                        (lv_lo.x == -INFINITY || next_max == -INFINITY) ? 0.0f : fast::exp2(lv_lo.x - next_max),
                        (lv_lo.y == -INFINITY || next_max == -INFINITY) ? 0.0f : fast::exp2(lv_lo.y - next_max),
                        (lv_lo.z == -INFINITY || next_max == -INFINITY) ? 0.0f : fast::exp2(lv_lo.z - next_max),
                        (lv_lo.w == -INFINITY || next_max == -INFINITY) ? 0.0f : fast::exp2(lv_lo.w - next_max));
                    ex_hi = float4(
                        (lv_hi.x == -INFINITY || next_max == -INFINITY) ? 0.0f : fast::exp2(lv_hi.x - next_max),
                        (lv_hi.y == -INFINITY || next_max == -INFINITY) ? 0.0f : fast::exp2(lv_hi.y - next_max),
                        (lv_hi.z == -INFINITY || next_max == -INFINITY) ? 0.0f : fast::exp2(lv_hi.z - next_max),
                        (lv_hi.w == -INFINITY || next_max == -INFINITY) ? 0.0f : fast::exp2(lv_hi.w - next_max));
                }
                float tsum = (ex_lo.x + ex_hi.x) + (ex_lo.y + ex_hi.y) + (ex_lo.z + ex_hi.z) + (ex_lo.w + ex_hi.w);
                tsum += simd_shuffle_xor(tsum, 1u);
                tsum += simd_shuffle_xor(tsum, 8u);
                running_sum[0] = (do_rescale ? (running_sum[0] * rescale) : running_sum[0]) + tsum;
                running_max[0] = next_max;

                smem_p4[qr * 4u + cx] = bfloat4(ex_lo);
                const bfloat4 bhi = bfloat4(ex_hi);
                p_hi_reg[0] = bhi;
                if (full_page_tile) {
                    reinterpret_cast<threadgroup bfloat4*>(stage.p_hi)[qr * 4u + cx] = bhi;
                }
                if ((lane & 9u) == 0u) {
                    row_meta[qr] = do_rescale ? rescale : 1.0f;
                    if (do_rescale) {
                        tg_any_rescale = 1u;
                    }
                }
            }
        } else {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (band_active) {
                const float4 sc_quad[4] = {
                    float4(scores_f32[0],  scores_f32[1],  scores_f32[2],  scores_f32[3]),
                    float4(scores_f32[4],  scores_f32[5],  scores_f32[6],  scores_f32[7]),
                    float4(scores_f32[8],  scores_f32[9],  scores_f32[10], scores_f32[11]),
                    float4(scores_f32[12], scores_f32[13], scores_f32[14], scores_f32[15]),
                };
                const uint k_lo0 = cx * 4u;
                const uint k_hi0 = 16u + cx * 4u;

                #pragma unroll
                for (uint r_sub = 0u; r_sub < 2u; ++r_sub) {
                    const uint qr = (r_sub == 0u) ? qr0 : qr1;
                    const bool q_val = (r_sub == 0u) ? q_val0 : q_val1;
                    const uint km = (r_sub == 0u) ? kmax_or_mask0 : kmax_or_mask1;
                    const bool row_all_valid = TreeMask
                        ? (q_val && (kt_base + uint(BK) <= p.offset) && (tile_len == uint(BK)))
                        : (q_val && (kt_base + uint(BK) - 1u <= km) && (tile_len == uint(BK)));

                    float4 lv_lo = sc_quad[r_sub] * score_scale;
                    float4 lv_hi = sc_quad[2u + r_sub] * score_scale;
                    if (!row_all_valid) {
                        #pragma unroll
                        for (ushort j = 0u; j < 4u; ++j) {
                            const uint key_lo = kt_base + k_lo0 + uint(j);
                            const uint key_hi = kt_base + k_hi0 + uint(j);
                            if constexpr (TreeMask) {
                                const bool allow_lo = q_val && (key_lo < k_end)
                                    && ((key_lo < p.offset) || (((km >> (key_lo - p.offset)) & 1u) != 0u));
                                const bool allow_hi = q_val && (key_hi < k_end)
                                    && ((key_hi < p.offset) || (((km >> (key_hi - p.offset)) & 1u) != 0u));
                                if (!allow_lo) {
                                    lv_lo[j] = -INFINITY;
                                }
                                if (!allow_hi) {
                                    lv_hi[j] = -INFINITY;
                                }
                            } else {
                                if (!q_val || key_lo > km || key_lo >= k_end) {
                                    lv_lo[j] = -INFINITY;
                                }
                                if (!q_val || key_hi > km || key_hi >= k_end) {
                                    lv_hi[j] = -INFINITY;
                                }
                            }
                        }
                    }
                    float tmax = max(
                        max(max(lv_lo.x, lv_lo.y), max(lv_lo.z, lv_lo.w)),
                        max(max(lv_hi.x, lv_hi.y), max(lv_hi.z, lv_hi.w)));
                    tmax = max(tmax, simd_shuffle_xor(tmax, 1u));
                    tmax = max(tmax, simd_shuffle_xor(tmax, 8u));

                    bool do_rescale = false;
                    float rescale = 1.0f;
                    float next_max = running_max[r_sub];
                    if (next_max == -INFINITY) {
                        next_max = tmax;
                        rescale = 0.0f;
                    } else if (tmax > next_max + LAZY_MAX_STEP) {
                        next_max = tmax;
                        rescale = fast::exp2(running_max[r_sub] - next_max);
                        do_rescale = true;
                    }

                    float4 ex_lo;
                    float4 ex_hi;
                    if (row_all_valid) {
                        ex_lo = fast::exp2(lv_lo - next_max);
                        ex_hi = fast::exp2(lv_hi - next_max);
                    } else {
                        ex_lo = float4(
                            (lv_lo.x == -INFINITY || next_max == -INFINITY) ? 0.0f : fast::exp2(lv_lo.x - next_max),
                            (lv_lo.y == -INFINITY || next_max == -INFINITY) ? 0.0f : fast::exp2(lv_lo.y - next_max),
                            (lv_lo.z == -INFINITY || next_max == -INFINITY) ? 0.0f : fast::exp2(lv_lo.z - next_max),
                            (lv_lo.w == -INFINITY || next_max == -INFINITY) ? 0.0f : fast::exp2(lv_lo.w - next_max));
                        ex_hi = float4(
                            (lv_hi.x == -INFINITY || next_max == -INFINITY) ? 0.0f : fast::exp2(lv_hi.x - next_max),
                            (lv_hi.y == -INFINITY || next_max == -INFINITY) ? 0.0f : fast::exp2(lv_hi.y - next_max),
                            (lv_hi.z == -INFINITY || next_max == -INFINITY) ? 0.0f : fast::exp2(lv_hi.z - next_max),
                            (lv_hi.w == -INFINITY || next_max == -INFINITY) ? 0.0f : fast::exp2(lv_hi.w - next_max));
                    }
                    float tsum = (ex_lo.x + ex_hi.x) + (ex_lo.y + ex_hi.y) + (ex_lo.z + ex_hi.z) + (ex_lo.w + ex_hi.w);
                    tsum += simd_shuffle_xor(tsum, 1u);
                    tsum += simd_shuffle_xor(tsum, 8u);
                    running_sum[r_sub] = (do_rescale ? (running_sum[r_sub] * rescale) : running_sum[r_sub]) + tsum;
                    running_max[r_sub] = next_max;

                    smem_p4[qr * 4u + cx] = bfloat4(ex_lo);
                    const bfloat4 bhi = bfloat4(ex_hi);
                    p_hi_reg[r_sub] = bhi;
                    if (full_page_tile) {
                        reinterpret_cast<threadgroup bfloat4*>(stage.p_hi)[qr * 4u + cx] = bhi;
                    }
                    if ((lane & 9u) == 0u) {
                        row_meta[qr] = do_rescale ? rescale : 1.0f;
                        if (do_rescale) {
                            tg_any_rescale = 1u;
                        }
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const ulong v_base = head_slot + ulong(p.v_offset);
        if (full_page_tile) {
            if (band_active && tg_any_rescale != 0u) {
                NN_ATTN_CT64(NN_BF16S_RESCALE_OUT_ACC)
            }
            if (band_active) {
                device bfloat* v_dev0 = reinterpret_cast<device bfloat*>(
                    const_cast<device uchar*>(pool + v_base + ulong(ch_d_start) * 2ul));
                device bfloat* v_dev1 = v_dev0 + 16ul * ulong(kv_stride_elems);
                auto dev_v0 = tensor(v_dev0, extents<int, SliceD, 16>{}, array<int, 2>{1, kv_stride_elems});
                auto dev_v1 = tensor(v_dev1, extents<int, SliceD, 16>{}, array<int, 2>{1, kv_stride_elems});
                pv16.run(pt_band, dev_v0, out_acc);
                pv16.run(pt_band_hi, dev_v1, out_acc);
            }
        } else {
            #pragma unroll
            for (uint vc = tid; vc < VTotalChunks; vc += uint(Threads)) {
                const uint vr_v = vc / VChunksPerRow;
                const uint v_col_base = (vc % VChunksPerRow) * 16u;
                const uint v_ch = v_col_base >> 7u;
                const uint v_in_ch = v_col_base & 127u;
                threadgroup uint4* vdst = reinterpret_cast<threadgroup uint4*>(
                    &stage.kv_tail[(v_ch * 16u + vr_v) * uint(SliceD) + v_in_ch]);
                if (vr_v < tile_len) {
                    device const uint4* vsrc = reinterpret_cast<device const uint4*>(
                        pool + v_base + ulong(vr_v) * kv_row_bytes + ulong(v_col_base) * 2ul);
                    vdst[0] = vsrc[0];
                    vdst[1] = vsrc[1];
                } else {
                    vdst[0] = uint4(0u);
                    vdst[1] = uint4(0u);
                }
            }
            if (band_active && tg_any_rescale != 0u) {
                NN_ATTN_CT64(NN_BF16S_RESCALE_OUT_ACC)
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (band_active) {
                pv16.run(pt_band, smem_v_ch, out_acc);
            }

            if (tile_len > 16u) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (band_active) {
                    if constexpr (DepthSlices == 2u) {
                        const uint qr = (ch == 0u) ? qr0 : qr1;
                        smem_p4[qr * 4u + cx] = p_hi_reg[0];
                    } else {
                        smem_p4[qr0 * 4u + cx] = p_hi_reg[0];
                        smem_p4[qr1 * 4u + cx] = p_hi_reg[1];
                    }
                }
                #pragma unroll
                for (uint vc = tid; vc < VTotalChunks; vc += uint(Threads)) {
                    const uint vr_v = vc / VChunksPerRow;
                    const uint v_col_base = (vc % VChunksPerRow) * 16u;
                    const uint v_ch = v_col_base >> 7u;
                    const uint v_in_ch = v_col_base & 127u;
                    const uint r1 = 16u + vr_v;
                    threadgroup uint4* vdst = reinterpret_cast<threadgroup uint4*>(
                        &stage.kv_tail[(v_ch * 16u + vr_v) * uint(SliceD) + v_in_ch]);
                    if (r1 < tile_len) {
                        device const uint4* vsrc = reinterpret_cast<device const uint4*>(
                            pool + v_base + ulong(r1) * kv_row_bytes + ulong(v_col_base) * 2ul);
                        vdst[0] = vsrc[0];
                        vdst[1] = vsrc[1];
                    } else {
                        vdst[0] = uint4(0u);
                        vdst[1] = uint4(0u);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (band_active) {
                    pv16.run(pt_band, smem_v_ch, out_acc);
                }
            }
        }

        if (kt_base + uint(BK) < k_end) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (band_active) {
        if constexpr (DepthSlices == 2u) {
            if ((lane & 9u) == 0u) {
                const uint qr = (ch == 0u) ? qr0 : qr1;
                stage.m_init[qr] = running_max[0];
                row_meta[qr] = running_sum[0];
            }
        } else if ((lane & 9u) == 0u) {
            stage.m_init[qr0] = running_max[0];
            row_meta[qr0] = running_sum[0];
            stage.m_init[qr1] = running_max[1];
            row_meta[qr1] = running_sum[1];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < q_valid_rows) {
        const uint qf = q_start + tid;
        const uint qi = qf / gqa;
        const uint h = kvh * gqa + (qf % gqa);
        const ulong m_idx = (split_qh_base + ulong(qi) * ulong(p.qheads) + ulong(h)) * 2ul;
        *reinterpret_cast<device float2*>(&meta[m_idx]) = float2(stage.m_init[tid], row_meta[tid]);
    }

    if (band_active) {
        #define NN_BF16S_STORE_PARTIAL_ELEM(I) \
            { \
                auto idx = out_acc.get_multidimensional_index(ushort(I)); \
                const uint row_i = uint(band) * 16u + uint(idx[1]); \
                const uint q_flat_i = q_start + row_i; \
                if (q_flat_i < total_q_rows) { \
                    const uint qi_i = q_flat_i / gqa; \
                    const uint h_i = kvh * gqa + (q_flat_i % gqa); \
                    const uint d_i = ch_d_start + uint(idx[0]); \
                    partial[(split_qh_base + ulong(qi_i) * ulong(p.qheads) + ulong(h_i)) * ulong(HD) + ulong(d_i)] = \
                        out_acc[ushort(I)]; \
                } \
            }
        NN_ATTN_CT64(NN_BF16S_STORE_PARTIAL_ELEM)
        #undef NN_BF16S_STORE_PARTIAL_ELEM
    }
    #undef NN_BF16S_RESCALE_OUT_ACC
}

template <ushort HD, ushort NumBands = 4u>
kernel void attention_prefill_tensor_paged_split_bf16_impl(device const float* q [[buffer(0)]],
                                                           device const uchar* pool [[buffer(1)]],
                                                           device const uint* page_table [[buffer(2)]],
                                                           device float* partial [[buffer(3)]],
                                                           device float* meta [[buffer(4)]],
                                                           constant TensorPrefillPagedAttnParams& p [[buffer(5)]],
                                                           uint2 group [[threadgroup_position_in_grid]],
                                                           uint tid [[thread_index_in_threadgroup]]) {
    threadgroup Bf16SplitAttnTgMem<HD, NumBands> tg_mem;
    attention_prefill_tensor_paged_split_bf16_core<HD, NumBands, false>(
        q, pool, page_table, partial, meta, p, nullptr, tg_mem, group, tid);
}

template <ushort HD, ushort NumBands = 4u>
kernel void attention_prefill_tensor_paged_split_tree_bf16_impl(device const float* q [[buffer(0)]],
                                                                device const uchar* pool [[buffer(1)]],
                                                                device const uint* page_table [[buffer(2)]],
                                                                device float* partial [[buffer(3)]],
                                                                device float* meta [[buffer(4)]],
                                                                constant TensorPrefillPagedAttnParams& p [[buffer(5)]],
                                                                constant uint* anc_masks [[buffer(6)]],
                                                                uint2 group [[threadgroup_position_in_grid]],
                                                                uint tid [[thread_index_in_threadgroup]]) {
    threadgroup Bf16SplitAttnTgMem<HD, NumBands> tg_mem;
    attention_prefill_tensor_paged_split_bf16_core<HD, NumBands, true>(
        q, pool, page_table, partial, meta, p, anc_masks, tg_mem, group, tid);
}

template [[host_name("attention_prefill_tensor_paged_split_bq16_hd128_bf16")]] kernel AttnPrefillTensorPagedSplitFn attention_prefill_tensor_paged_split_bf16_impl<128u, 1u>;
template [[host_name("attention_prefill_tensor_paged_split_hd128_bf16")]] kernel AttnPrefillTensorPagedSplitFn attention_prefill_tensor_paged_split_bf16_impl<128u, 4u>;
template [[host_name("attention_prefill_tensor_paged_split_hd256_bf16")]] kernel AttnPrefillTensorPagedSplitFn attention_prefill_tensor_paged_split_bf16_impl<256u, 4u>;
template [[host_name("attention_prefill_tensor_paged_split_bq48_hd256_bf16")]] kernel AttnPrefillTensorPagedSplitFn attention_prefill_tensor_paged_split_bf16_impl<256u, 3u>;
template [[host_name("attention_prefill_tensor_paged_split_bq32_hd256_bf16")]] kernel AttnPrefillTensorPagedSplitFn attention_prefill_tensor_paged_split_bf16_impl<256u, 2u>;
template [[host_name("attention_prefill_tensor_paged_split_tree_hd128_bf16")]] kernel AttnPrefillTensorPagedSplitTreeFn attention_prefill_tensor_paged_split_tree_bf16_impl<128u, 4u>;
template [[host_name("attention_prefill_tensor_paged_split_tree_hd256_bf16")]] kernel AttnPrefillTensorPagedSplitTreeFn attention_prefill_tensor_paged_split_tree_bf16_impl<256u, 4u>;
template [[host_name("attention_prefill_tensor_paged_split_tree_bq48_hd256_bf16")]] kernel AttnPrefillTensorPagedSplitTreeFn attention_prefill_tensor_paged_split_tree_bf16_impl<256u, 3u>;
template [[host_name("attention_prefill_tensor_paged_split_tree_bq32_hd256_bf16")]] kernel AttnPrefillTensorPagedSplitTreeFn attention_prefill_tensor_paged_split_tree_bf16_impl<256u, 2u>;

// Online base-2 softmax reduction across `p.splits` partial outputs produced by
// `attention_prefill_tensor_paged_split_{,tree_}{,bq32_,bq48_}hd{128,256}_{int8,bf16}`.
// Warp-level `simd_max` / `simd_sum` fast path covers up to `128` splits (`4` splits/lane
// in warp 0) with zero extra reads when `splits <= 32` / `<= 64` / `<= 96`.
kernel void attention_tensor_split_combine(device const float* partial [[buffer(0)]],
                                           device const float* meta [[buffer(1)]],
                                           device float* out [[buffer(2)]],
                                           constant TensorPrefillPagedAttnParams& p [[buffer(3)]],
                                           uint row_qh [[threadgroup_position_in_grid]],
                                           uint d [[thread_index_in_threadgroup]]) {
    const uint total_qh = p.tokens * p.qheads;
    const uint splits = max(p.splits, 1u);
    threadgroup float sh_w[128];
    threadgroup float sh_inv_denom;

    if (splits <= 128u && p.head_dim >= 32u) {
        if (row_qh >= total_qh) {
            return;
        }
        if (d < 32u) {
            float m0 = -INFINITY, m1 = -INFINITY, m2 = -INFINITY, m3 = -INFINITY;
            float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;
            float local_max = -INFINITY;
            #define NN_COMBINE_LOAD_META(K_IDX, M_REG, L_REG) \
                { \
                    const uint sk = d + (K_IDX) * 32u; \
                    if (sk < splits) { \
                        const ulong idx = (ulong(sk) * ulong(total_qh) + ulong(row_qh)) * 2ul; \
                        const float2 ml = *reinterpret_cast<device const float2*>(&meta[idx]); \
                        if (ml.y > 0.0f && isfinite(ml.x)) { \
                            (M_REG) = ml.x; \
                            (L_REG) = ml.y; \
                            local_max = max(local_max, ml.x); \
                        } \
                    } \
                }
            NN_COMBINE_LOAD_META(0u, m0, l0)
            NN_COMBINE_LOAD_META(1u, m1, l1)
            NN_COMBINE_LOAD_META(2u, m2, l2)
            NN_COMBINE_LOAD_META(3u, m3, l3)
            #undef NN_COMBINE_LOAD_META
            const float m_max = simd_max(local_max);
            float sum_part = 0.0f;
            #define NN_COMBINE_STORE_W(K_IDX, M_REG, L_REG) \
                { \
                    const uint sk = d + (K_IDX) * 32u; \
                    if (sk < splits) { \
                        const float wk = ((L_REG) > 0.0f && isfinite(m_max)) ? fast::exp2((M_REG) - m_max) : 0.0f; \
                        sh_w[sk] = wk; \
                        sum_part += (L_REG) * wk; \
                    } \
                }
            NN_COMBINE_STORE_W(0u, m0, l0)
            NN_COMBINE_STORE_W(1u, m1, l1)
            NN_COMBINE_STORE_W(2u, m2, l2)
            NN_COMBINE_STORE_W(3u, m3, l3)
            #undef NN_COMBINE_STORE_W
            const float denom = simd_sum(sum_part);
            if (d == 0u) {
                sh_inv_denom = (denom > 0.0f && isfinite(denom)) ? (1.0f / denom) : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (d >= p.head_dim) {
            return;
        }
        const float inv_denom = sh_inv_denom;
        if (inv_denom == 0.0f) {
            out[ulong(row_qh) * ulong(p.head_dim) + ulong(d)] = 0.0f;
            return;
        }
        float acc = 0.0f;
        for (uint s = 0u; s < splits; ++s) {
            const float w = sh_w[s];
            if (w > 0.0f) {
                const ulong base_qh = ulong(s) * ulong(total_qh) + ulong(row_qh);
                acc += partial[base_qh * ulong(p.head_dim) + ulong(d)] * w;
            }
        }
        out[ulong(row_qh) * ulong(p.head_dim) + ulong(d)] = acc * inv_denom;
        return;
    }

    if (row_qh >= total_qh || d >= p.head_dim) {
        return;
    }
    float m_max = -INFINITY;
    for (uint s = 0u; s < splits; ++s) {
        const ulong idx = (ulong(s) * ulong(total_qh) + ulong(row_qh)) * 2ul;
        const float l_s = meta[idx + 1ul];
        if (l_s > 0.0f) {
            m_max = max(m_max, meta[idx + 0ul]);
        }
    }
    if (!isfinite(m_max)) {
        out[ulong(row_qh) * ulong(p.head_dim) + ulong(d)] = 0.0f;
        return;
    }
    float acc = 0.0f;
    float denom = 0.0f;
    for (uint s = 0u; s < splits; ++s) {
        const ulong base_qh = ulong(s) * ulong(total_qh) + ulong(row_qh);
        const float m_s = meta[base_qh * 2ul + 0ul];
        const float l_s = meta[base_qh * 2ul + 1ul];
        if (l_s > 0.0f && isfinite(m_s)) {
            const float w = fast::exp2(m_s - m_max);
            denom += l_s * w;
            acc += partial[base_qh * ulong(p.head_dim) + ulong(d)] * w;
        }
    }
    out[ulong(row_qh) * ulong(p.head_dim) + ulong(d)] = (denom > 0.0f && isfinite(denom)) ? (acc / denom) : 0.0f;
}

// ---------------------------------------------------------------------------
// 6. Apple10+ Metal 4 `matmul2d` Chunked WY Gated DeltaNet (`C = 64`)
// ---------------------------------------------------------------------------

static inline void mxu_gdn_negate_mat8x8(thread simdgroup_matrix<float, 8, 8>& m) {
    m.thread_elements()[0] = -m.thread_elements()[0];
    m.thread_elements()[1] = -m.thread_elements()[1];
}

kernel void gdn_wy_prep_tensor_c64(device const float* conv [[buffer(0)]],
                                   device const float* g [[buffer(1)]],
                                   device const float* beta [[buffer(2)]],
                                   device bfloat* q_pack_out [[buffer(3)]],
                                   device bfloat* k_pack_out [[buffer(4)]],
                                   device bfloat* kd_t_out [[buffer(5)]],
                                   device bfloat* qk_scaled_out [[buffer(6)]],
                                   device bfloat* t_out [[buffer(7)]],
                                   device float* g_cum_out [[buffer(8)]],
                                   constant uint4& cfg [[buffer(9)]],
                                   constant uint4& cfg2 [[buffer(10)]],
                                   uint2 group [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint C = 64u;
    constexpr uint BLK_STRIDE = 36u;

    const uint tokens = cfg.x;
    const uint value_heads = cfg.y;
    const uint key_dim = cfg.z;
    const uint raw_key_heads = cfg2.x;
    const bool tiled_kv = (raw_key_heads & GDN_TILED_KV_FLAG) != 0u;
    const uint key_heads = raw_key_heads & GDN_KEY_HEADS_MASK;
    const uint num_chunks = cfg2.y;
    const uint conv_stride = cfg2.z;
    const uint key_total = cfg2.w;

    const uint key_head = group.x;
    const uint c_idx = group.y;
    if (key_heads == 0u || key_head >= key_heads || c_idx >= num_chunks || key_dim != 128u || value_heads % key_heads != 0u) {
        return;
    }

    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const uint sg_r = sg >> 1u;
    const uint sg_c = sg & 1u;
    const uint t_base = c_idx * C;
    const uint valid_rows = (t_base < tokens) ? min(C, tokens - t_base) : 0u;
    const uint key_repeat = value_heads / key_heads;

    // Compact `14.0 KiB` (`<= 16 KiB` -> `2` TGs/core = `2x` occupancy!) block-lower-triangular
    // storage: `blk00` (`[0..31, 0..31]`), `blk10` (`[32..63, 0..31]`), `blk11` (`[32..63, 32..63]`).
    union WyPrepStage {
        struct {
            float b00[32u * BLK_STRIDE];
            float b10[32u * BLK_STRIDE];
            float b11[32u * BLK_STRIDE];
        };
        bfloat tr_tile[64u * 72u];
    };
    alignas(16) threadgroup WyPrepStage wy_stage;
    threadgroup float* blk00 = wy_stage.b00;
    threadgroup float* blk10 = wy_stage.b10;
    threadgroup float* blk11 = wy_stage.b11;
    threadgroup float g_cum[C];
    threadgroup float beta_s[C];

    threadgroup bfloat* q_sub = reinterpret_cast<threadgroup bfloat*>(blk00);
    threadgroup bfloat* k_sub = reinterpret_cast<threadgroup bfloat*>(blk10);
    auto qt = tensor(q_sub, extents<int, 32, 64>{}, array<int, 2>{1, 32});
    auto kt = tensor(k_sub, extents<int, 32, 64>{}, array<int, 2>{1, 32});

    constexpr auto gram_desc = matmul2d_descriptor(
        64, 64, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<gram_desc, execution_simdgroups<4>> gram_op;

    auto qk_acc = gram_op.template get_destination_cooperative_tensor<decltype(qt), decltype(kt), float>();
    auto kk_acc = gram_op.template get_destination_cooperative_tensor<decltype(kt), decltype(kt), float>();
    #pragma unroll
    for (ushort i = 0; i < qk_acc.get_capacity(); ++i) {
        if (qk_acc.is_valid_element(i)) {
            qk_acc[i] = 0.0f;
            kk_acc[i] = 0.0f;
        }
    }

    device bfloat* q_hk = q_pack_out + ulong(c_idx * key_heads + key_head) * ulong(C * 128u);
    device bfloat* k_hk = k_pack_out + ulong(c_idx * key_heads + key_head) * ulong(C * 128u);

    for (uint d0 = 0u; d0 < 128u; d0 += 32u) {
        for (uint idx4 = tid; idx4 < (C * 32u) / 4u; idx4 += 128u) {
            const uint r = idx4 >> 3u;
            const uint c = (idx4 & 7u) << 2u;
            bfloat4 qv = bfloat4(0.0bf);
            bfloat4 kv = bfloat4(0.0bf);
            if (r < valid_rows) {
                device const float* rptr = conv + ulong(t_base + r) * ulong(conv_stride);
                qv = bfloat4(*reinterpret_cast<device const float4*>(rptr + ulong(key_head * 128u + d0 + c)));
                kv = bfloat4(*reinterpret_cast<device const float4*>(rptr + ulong(key_total + key_head * 128u + d0 + c)));
            }
            reinterpret_cast<threadgroup bfloat4*>(q_sub)[idx4] = qv;
            reinterpret_cast<threadgroup bfloat4*>(k_sub)[idx4] = kv;
            *reinterpret_cast<device bfloat4*>(q_hk + r * 128u + d0 + c) = qv;
            *reinterpret_cast<device bfloat4*>(k_hk + r * 128u + d0 + c) = kv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        gram_op.run(qt, kt, qk_acc);
        gram_op.run(kt, kt, kk_acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup bfloat* tr_tile = wy_stage.tr_tile;

    for (uint rep = 0u; rep < key_repeat; ++rep) {
        const uint head = tiled_kv ? (rep * key_heads + key_head) : (key_head * key_repeat + rep);
        device float* g_dst = g_cum_out + ulong(c_idx * value_heads + head) * ulong(C);
        if (sg == 0u) {
            float g0 = 0.0f;
            float g1 = 0.0f;
            if (lane < valid_rows) {
                const float a0 = g[ulong(t_base + lane) * ulong(value_heads) + ulong(head)];
                g0 = (a0 > 0.0f) ? log(a0) : -104.0f;
            }
            if (32u + lane < valid_rows) {
                const float a1 = g[ulong(t_base + 32u + lane) * ulong(value_heads) + ulong(head)];
                g1 = (a1 > 0.0f) ? log(a1) : -104.0f;
            }
            const float s0 = simd_prefix_inclusive_sum(g0);
            const float s1 = simd_broadcast(s0, ushort(31)) + simd_prefix_inclusive_sum(g1);
            g_cum[lane] = s0;
            g_cum[32u + lane] = s1;
            g_dst[lane] = s0;
            g_dst[32u + lane] = s1;
        } else if (sg == 1u) {
            beta_s[lane] = (lane < valid_rows)
                ? beta[ulong(t_base + lane) * ulong(value_heads) + ulong(head)]
                : 0.0f;
        } else if (sg == 2u) {
            beta_s[32u + lane] = (32u + lane < valid_rows)
                ? beta[ulong(t_base + 32u + lane) * ulong(value_heads) + ulong(head)]
                : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device bfloat* qk_dst = qk_scaled_out + ulong(c_idx * value_heads + head) * ulong(C * C);
        #pragma unroll
        for (ushort e = 0; e < qk_acc.get_capacity(); ++e) {
            if (!qk_acc.is_valid_element(e)) {
                continue;
            }
            auto idx = qk_acc.get_multidimensional_index(e);
            const uint col = uint(idx[0]);
            const uint row = uint(idx[1]);
            bfloat val = 0.0bf;
            if (row < valid_rows && col <= row) {
                val = bfloat(qk_acc[e] * fast::exp(g_cum[row] - g_cum[col]));
            }
            qk_dst[row * C + col] = val;
        }

        #pragma unroll
        for (ushort e = 0; e < kk_acc.get_capacity(); ++e) {
            if (!kk_acc.is_valid_element(e)) {
                continue;
            }
            auto idx = kk_acc.get_multidimensional_index(e);
            const uint col = uint(idx[0]);
            const uint row = uint(idx[1]);
            const bool active_lt = (col < row) && (row < valid_rows);
            const float val = active_lt
                ? (beta_s[row] * fast::exp(g_cum[row] - g_cum[col]) * kk_acc[e])
                : ((row == col) ? 1.0f : 0.0f);
            if (row < 32u) {
                if (col < 32u) {
                    blk00[row * BLK_STRIDE + col] = val;
                }
            } else if (col < 32u) {
                blk10[(row - 32u) * BLK_STRIDE + col] = val;
            } else {
                blk11[(row - 32u) * BLK_STRIDE + (col - 32u)] = val;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 16x16 diagonal block forward substitution in exact FP32 (`sg` 0..3).
        {
            threadgroup float* dbase = (sg < 2u) ? blk00 : blk11;
            const uint sub = (sg & 1u) * 16u;
            threadgroup float* blk = dbase + sub * BLK_STRIDE + sub;
            for (uint r = 0u; r < 16u; ++r) {
                const float a_row = (lane < 16u) ? blk[r * BLK_STRIDE + lane] : 0.0f;
                float sum = 0.0f;
                for (uint m = 0u; m < r; ++m) {
                    const float a_rm = simd_shuffle(a_row, ushort(m));
                    if (lane <= m) {
                        sum = fma(a_rm, blk[m * BLK_STRIDE + lane], sum);
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                if (lane < 16u) {
                    blk[r * BLK_STRIDE + lane] = (lane < r) ? (-sum) : ((lane == r) ? 1.0f : 0.0f);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Merge 16x16 blocks into 32x32 inverse blocks across all 4 simdgroups (`sg` 0,1 -> `blk00`, `sg` 2,3 -> `blk11`).
        {
            threadgroup float* dblk = (sg < 2u) ? blk00 : blk11;
            const uint col_off = (sg & 1u) * 8u;
            simdgroup_matrix<float, 8, 8> t11_00, t11_01, t11_10, t11_11;
            simdgroup_matrix<float, 8, 8> t00_0, t00_1;
            simdgroup_load(t11_00, dblk + 16u * BLK_STRIDE + 16u, BLK_STRIDE, ulong2(0, 0), false);
            simdgroup_load(t11_01, dblk + 16u * BLK_STRIDE + 24u, BLK_STRIDE, ulong2(0, 0), false);
            simdgroup_load(t11_10, dblk + 24u * BLK_STRIDE + 16u, BLK_STRIDE, ulong2(0, 0), false);
            simdgroup_load(t11_11, dblk + 24u * BLK_STRIDE + 24u, BLK_STRIDE, ulong2(0, 0), false);
            simdgroup_load(t00_0,  dblk + 0u * BLK_STRIDE + col_off, BLK_STRIDE, ulong2(0, 0), false);
            simdgroup_load(t00_1,  dblk + 8u * BLK_STRIDE + col_off, BLK_STRIDE, ulong2(0, 0), false);

            // Compute `A10_tilde = A10 @ T00[:, col_off..col_off+7]` first so `Q10 = -T11 @ A10_tilde` needs no intermediate SMEM exchange.
            simdgroup_matrix<float, 8, 8> a10_00, a10_01, a10_10, a10_11;
            simdgroup_load(a10_00, dblk + 16u * BLK_STRIDE + 0u, BLK_STRIDE, ulong2(0, 0), false);
            simdgroup_load(a10_01, dblk + 16u * BLK_STRIDE + 8u, BLK_STRIDE, ulong2(0, 0), false);
            simdgroup_load(a10_10, dblk + 24u * BLK_STRIDE + 0u, BLK_STRIDE, ulong2(0, 0), false);
            simdgroup_load(a10_11, dblk + 24u * BLK_STRIDE + 8u, BLK_STRIDE, ulong2(0, 0), false);

            simdgroup_matrix<float, 8, 8> m0 = simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_matrix<float, 8, 8> m1 = simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_multiply_accumulate(m0, a10_00, t00_0, m0);
            simdgroup_multiply_accumulate(m0, a10_01, t00_1, m0);
            simdgroup_multiply_accumulate(m1, a10_10, t00_0, m1);
            simdgroup_multiply_accumulate(m1, a10_11, t00_1, m1);

            simdgroup_matrix<float, 8, 8> q0 = simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_matrix<float, 8, 8> q1 = simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_multiply_accumulate(q0, t11_00, m0, q0);
            simdgroup_multiply_accumulate(q0, t11_01, m1, q0);
            simdgroup_multiply_accumulate(q1, t11_10, m0, q1);
            simdgroup_multiply_accumulate(q1, t11_11, m1, q1);
            mxu_gdn_negate_mat8x8(q0);
            mxu_gdn_negate_mat8x8(q1);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_store(q0, dblk + 16u * BLK_STRIDE + col_off, BLK_STRIDE, ulong2(0, 0), false);
            simdgroup_store(q1, dblk + 24u * BLK_STRIDE + col_off, BLK_STRIDE, ulong2(0, 0), false);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Merge the two 32x32 diagonal inverse blocks into `blk10 = (-blk11 * blk10) * blk00`.
        {
            const uint sr = sg_r * 16u;
            const uint sc = sg_c * 16u;
            simdgroup_matrix<float, 8, 8> p00 = simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_matrix<float, 8, 8> p01 = simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_matrix<float, 8, 8> p10 = simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_matrix<float, 8, 8> p11 = simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint tk = 0u; tk < 4u; ++tk) {
                simdgroup_matrix<float, 8, 8> l0, l1, r0, r1;
                simdgroup_load(l0, blk11 + (sr + 0u) * BLK_STRIDE + tk * 8u, BLK_STRIDE, ulong2(0, 0), false);
                simdgroup_load(l1, blk11 + (sr + 8u) * BLK_STRIDE + tk * 8u, BLK_STRIDE, ulong2(0, 0), false);
                simdgroup_load(r0, blk10 + (tk * 8u) * BLK_STRIDE + sc + 0u, BLK_STRIDE, ulong2(0, 0), false);
                simdgroup_load(r1, blk10 + (tk * 8u) * BLK_STRIDE + sc + 8u, BLK_STRIDE, ulong2(0, 0), false);
                simdgroup_multiply_accumulate(p00, l0, r0, p00);
                simdgroup_multiply_accumulate(p01, l0, r1, p01);
                simdgroup_multiply_accumulate(p10, l1, r0, p10);
                simdgroup_multiply_accumulate(p11, l1, r1, p11);
            }
            mxu_gdn_negate_mat8x8(p00);
            mxu_gdn_negate_mat8x8(p01);
            mxu_gdn_negate_mat8x8(p10);
            mxu_gdn_negate_mat8x8(p11);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_store(p00, blk10 + (sr + 0u) * BLK_STRIDE + sc + 0u, BLK_STRIDE, ulong2(0, 0), false);
            simdgroup_store(p01, blk10 + (sr + 0u) * BLK_STRIDE + sc + 8u, BLK_STRIDE, ulong2(0, 0), false);
            simdgroup_store(p10, blk10 + (sr + 8u) * BLK_STRIDE + sc + 0u, BLK_STRIDE, ulong2(0, 0), false);
            simdgroup_store(p11, blk10 + (sr + 8u) * BLK_STRIDE + sc + 8u, BLK_STRIDE, ulong2(0, 0), false);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_matrix<float, 8, 8> q00 = simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_matrix<float, 8, 8> q01 = simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_matrix<float, 8, 8> q10 = simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_matrix<float, 8, 8> q11 = simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint tk = 0u; tk < 4u; ++tk) {
                simdgroup_matrix<float, 8, 8> l0, l1, r0, r1;
                simdgroup_load(l0, blk10 + (sr + 0u) * BLK_STRIDE + tk * 8u, BLK_STRIDE, ulong2(0, 0), false);
                simdgroup_load(l1, blk10 + (sr + 8u) * BLK_STRIDE + tk * 8u, BLK_STRIDE, ulong2(0, 0), false);
                simdgroup_load(r0, blk00 + (tk * 8u) * BLK_STRIDE + sc + 0u, BLK_STRIDE, ulong2(0, 0), false);
                simdgroup_load(r1, blk00 + (tk * 8u) * BLK_STRIDE + sc + 8u, BLK_STRIDE, ulong2(0, 0), false);
                simdgroup_multiply_accumulate(q00, l0, r0, q00);
                simdgroup_multiply_accumulate(q01, l0, r1, q01);
                simdgroup_multiply_accumulate(q10, l1, r0, q10);
                simdgroup_multiply_accumulate(q11, l1, r1, q11);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_store(q00, blk10 + (sr + 0u) * BLK_STRIDE + sc + 0u, BLK_STRIDE, ulong2(0, 0), false);
            simdgroup_store(q01, blk10 + (sr + 0u) * BLK_STRIDE + sc + 8u, BLK_STRIDE, ulong2(0, 0), false);
            simdgroup_store(q10, blk10 + (sr + 8u) * BLK_STRIDE + sc + 0u, BLK_STRIDE, ulong2(0, 0), false);
            simdgroup_store(q11, blk10 + (sr + 8u) * BLK_STRIDE + sc + 8u, BLK_STRIDE, ulong2(0, 0), false);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        device bfloat* t_dst = t_out + ulong(c_idx * value_heads + head) * ulong(C * C);
        for (uint idx4 = tid; idx4 < (C * C) / 4u; idx4 += 128u) {
            const uint flat = idx4 << 2u;
            const uint r = flat >> 6u;
            const uint c0 = flat & 63u;
            bfloat4 bv = bfloat4(0.0bf);
            if (!(r < 32u && c0 >= 32u)) {
                threadgroup const float* src_blk = (r < 32u)
                    ? (blk00 + r * BLK_STRIDE + c0)
                    : ((c0 < 32u)
                        ? (blk10 + (r - 32u) * BLK_STRIDE + c0)
                        : (blk11 + (r - 32u) * BLK_STRIDE + (c0 - 32u)));
                const float4 f4 = *reinterpret_cast<threadgroup const float4*>(src_blk);
                #pragma unroll
                for (uint e = 0u; e < 4u; ++e) {
                    const uint c = c0 + e;
                    if (r < valid_rows && c <= r) {
                        bv[e] = bfloat(f4[e]);
                    } else if (c == r) {
                        bv[e] = bfloat(1.0f);
                    }
                }
            }
            reinterpret_cast<device bfloat4*>(t_dst)[idx4] = bv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Emit transposed `K^T` (`[128, 64]` `bfloat`) ONCE per `(chunk, key_head)` (`3x` fewer
    // barriers/writes and `3x` smaller L2 footprint across `key_repeat * v_tiles` consumers).
    constexpr uint TR64_STRIDE = 72u;
    device bfloat* kd_dst = kd_t_out + ulong(c_idx * key_heads + key_head) * ulong(128u * C);
    for (uint d0 = 0u; d0 < 128u; d0 += 64u) {
        for (uint idx8 = tid; idx8 < (64u * 64u) / 8u; idx8 += 128u) {
            const uint r = idx8 >> 3u;
            const uint c = (idx8 & 7u) << 3u;
            bfloat4 k0 = bfloat4(0.0bf);
            bfloat4 k1 = bfloat4(0.0bf);
            if (r < valid_rows) {
                k0 = *reinterpret_cast<device const bfloat4*>(k_hk + r * 128u + d0 + c);
                k1 = *reinterpret_cast<device const bfloat4*>(k_hk + r * 128u + d0 + c + 4u);
            }
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                tr_tile[(c + j) * TR64_STRIDE + r] = k0[j];
                tr_tile[(c + 4u + j) * TR64_STRIDE + r] = k1[j];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx8 = tid; idx8 < (64u * 64u) / 8u; idx8 += 128u) {
            const uint dr = idx8 >> 3u;
            const uint rc = (idx8 & 7u) << 3u;
            const bfloat4 o0 = *reinterpret_cast<threadgroup const bfloat4*>(tr_tile + dr * TR64_STRIDE + rc);
            const bfloat4 o1 = *reinterpret_cast<threadgroup const bfloat4*>(tr_tile + dr * TR64_STRIDE + rc + 4u);
            *reinterpret_cast<device bfloat4*>(kd_dst + (d0 + dr) * C + rc) = o0;
            *reinterpret_cast<device bfloat4*>(kd_dst + (d0 + dr) * C + rc + 4u) = o1;
        }
        if (d0 == 0u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void gdn_wy_scan_tensor_c64(device const float* conv [[buffer(0)]],
                                   device const float* beta [[buffer(1)]],
                                   device const bfloat* q_pack [[buffer(2)]],
                                   device const bfloat* k_pack [[buffer(3)]],
                                   device const bfloat* kd_t_pack [[buffer(4)]],
                                   device const bfloat* qk_scaled [[buffer(5)]],
                                   device const bfloat* t_mat [[buffer(6)]],
                                   device const float* g_cum [[buffer(7)]],
                                   device float* state [[buffer(8)]],
                                   device float* out [[buffer(9)]],
                                   constant uint4& cfg [[buffer(10)]],
                                   constant uint4& cfg2 [[buffer(11)]],
                                   uint2 group [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint C = 64u;
    constexpr uint BV = 32u;
    // Padded 80-byte (`40` bfloat = `20` 32-bit banks, 16-byte aligned for `tensor`) strides
    // eliminate 16-way shared-memory bank conflicts while keeping SRAM at `10.0 KiB` (`3` TGs/core).
    constexpr uint ST_STRIDE = 40u;
    constexpr uint RV_STRIDE = 40u;

    const uint tokens = cfg.x;
    const uint value_heads = cfg.y;
    const uint key_dim = cfg.z;
    const uint value_dim = cfg.w;
    const uint raw_key_heads = cfg2.x;
    const bool tiled_kv = (raw_key_heads & GDN_TILED_KV_FLAG) != 0u;
    const uint key_heads = raw_key_heads & GDN_KEY_HEADS_MASK;
    const uint num_chunks = cfg2.y;
    const bool out_bf16 = (cfg2.z & 0x80000000u) != 0u;
    const uint conv_stride = cfg2.z & 0x7fffffffu;
    const uint key_total = cfg2.w;

    const uint hv = group.x;
    const uint v_base = group.y * BV;
    if (key_heads == 0u || hv >= value_heads || v_base >= value_dim || key_dim != 128u || value_heads % key_heads != 0u) {
        return;
    }

    const uint sg = tid >> 5u;
    if (sg >= 8u) {
        return;
    }
    const ushort lane = ushort(tid & 31u);
    const short2 mcoord = mxu_coord(lane);
    const uint cx = uint(mcoord.x >> 2);
    const uint cy = uint(mcoord.y);
    const uint vc_lo = cx * 4u;
    const uint vc_hi = 16u + cx * 4u;
    const bool v_all_valid = (v_base + BV <= value_dim);
    const uint hk = tiled_kv ? (hv % key_heads) : (hv / (value_heads / key_heads));
    const uint v_total = value_heads * value_dim;
    const uint role = sg >> 2u;          // `0` (`sg 0..3`): K/R/V_new, `1` (`sg 4..7`): Q/O
    const uint tok_sg = (sg & 3u) * 16u; // `0, 16, 32, 48`
    const uint k_sg_base = sg * 16u;     // `0, 16, ..., 112` (`16` state rows per warp)

    // Disjoint-lifetime union (`10.0 KiB` <= `10.9 KiB` -> `3` TGs/core x `8` warps/TG = `24` warps/core = `100%` occupancy!).
    union GdnScanStage {
        bfloat st_bf16[128u * ST_STRIDE];
        bfloat rv_bf16[C * RV_STRIDE];
    };
    alignas(16) threadgroup GdnScanStage stage;

    constexpr auto mm_k32_desc = matmul2d_descriptor(
        16, 32, 32, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto mm_k16_desc = matmul2d_descriptor(
        16, 32, 16, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mm_k32_desc, execution_simdgroup> mm_k32;
    matmul2d<mm_k16_desc, execution_simdgroup> mm_k16;

    device bfloat* dummy_dev = const_cast<device bfloat*>(k_pack);
    auto dummy_l32 = tensor(dummy_dev, extents<int, 32, 16>{}, array<int, 2>{1, 128});
    auto dummy_r32 = tensor(stage.st_bf16, extents<int, 32, 32>{}, array<int, 2>{1, int(ST_STRIDE)});
    auto s_acc = mm_k32.template get_destination_cooperative_tensor<decltype(dummy_l32), decltype(dummy_r32), float>();

    device float* state_hv = state + ulong(hv * value_dim) * 128ul;
    #pragma unroll
    for (ushort i = 0; i < s_acc.get_capacity(); ++i) {
        if (!s_acc.is_valid_element(i)) {
            continue;
        }
        auto idx = s_acc.get_multidimensional_index(i);
        const uint v_col = uint(idx[0]);
        const uint k0 = k_sg_base + uint(idx[1]);
        const float sv = (v_base + v_col < value_dim)
            ? state_hv[ulong(v_base + v_col) * 128ul + ulong(k0)]
            : 0.0f;
        s_acc[i] = sv;
        stage.st_bf16[k0 * ST_STRIDE + v_col] = bfloat(sv);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint c_idx = 0u; c_idx < num_chunks; ++c_idx) {
        const uint t_base = c_idx * C;
        const uint valid_rows = (t_base < tokens) ? min(C, tokens - t_base) : 0u;
        const ulong ch_off = ulong(c_idx * value_heads + hv);
        const ulong hk_off = ulong(c_idx * key_heads + hk);
        device const float* g_ptr = g_cum + ch_off * ulong(C);

        auto ro_acc = mm_k32.template get_destination_cooperative_tensor<decltype(dummy_l32), decltype(dummy_r32), float>();
        #pragma unroll
        for (ushort i = 0; i < ro_acc.get_capacity(); ++i) {
            ro_acc[i] = 0.0f;
        }

        // Phase 1: `sg 0..3` run `K @ S^T -> r_acc` while `sg 4..7` simultaneously run `Q @ S^T -> o_acc`.
        device bfloat* qk_dev = const_cast<device bfloat*>(
            ((role == 0u) ? k_pack : q_pack) + hk_off * ulong(C * 128u) + ulong(tok_sg * 128u));
        #pragma unroll
        for (uint d0 = 0u; d0 < 128u; d0 += 32u) {
            auto l_t = tensor(qk_dev + d0, extents<int, 32, 16>{}, array<int, 2>{1, 128});
            auto st_sub = tensor(stage.st_bf16 + d0 * ST_STRIDE, extents<int, 32, 32>{}, array<int, 2>{1, int(ST_STRIDE)});
            mm_k32.run(l_t, st_sub, ro_acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (role == 0u) {
            if (v_all_valid) {
                #pragma unroll
                for (uint r_sub = 0u; r_sub < 2u; ++r_sub) {
                    const uint row_in_chunk = tok_sg + r_sub * 8u + cy;
                    const ushort e_lo = ushort(r_sub * 4u);
                    const ushort e_hi = ushort(8u + r_sub * 4u);
                    bfloat4 rv_lo = bfloat4(0.0bf);
                    bfloat4 rv_hi = bfloat4(0.0bf);
                    if (row_in_chunk < valid_rows) {
                        const uint tok = t_base + row_in_chunk;
                        const float eg = fast::exp(g_ptr[row_in_chunk]);
                        const float b_val = beta[ulong(tok) * ulong(value_heads) + ulong(hv)];
                        device const float* c_row = conv + ulong(tok) * ulong(conv_stride)
                            + ulong(2u * key_total + hv * value_dim + v_base);
                        const float4 vin_lo = *reinterpret_cast<device const float4*>(c_row + vc_lo);
                        const float4 vin_hi = *reinterpret_cast<device const float4*>(c_row + vc_hi);
                        const float4 r_lo = float4(ro_acc[e_lo + 0], ro_acc[e_lo + 1], ro_acc[e_lo + 2], ro_acc[e_lo + 3]);
                        const float4 r_hi = float4(ro_acc[e_hi + 0], ro_acc[e_hi + 1], ro_acc[e_hi + 2], ro_acc[e_hi + 3]);
                        rv_lo = bfloat4(b_val * fma(float4(-eg), r_lo, vin_lo));
                        rv_hi = bfloat4(b_val * fma(float4(-eg), r_hi, vin_hi));
                    }
                    *reinterpret_cast<threadgroup bfloat4*>(&stage.rv_bf16[row_in_chunk * RV_STRIDE + vc_lo]) = rv_lo;
                    *reinterpret_cast<threadgroup bfloat4*>(&stage.rv_bf16[row_in_chunk * RV_STRIDE + vc_hi]) = rv_hi;
                }
            } else {
                #pragma unroll
                for (ushort i = 0; i < ro_acc.get_capacity(); ++i) {
                    auto idx = ro_acc.get_multidimensional_index(i);
                    const uint v_col = uint(idx[0]);
                    const uint row_in_chunk = tok_sg + uint(idx[1]);
                    bfloat rv_val = 0.0bf;
                    if (row_in_chunk < valid_rows && v_base + v_col < value_dim) {
                        const uint tok = t_base + row_in_chunk;
                        const float eg = fast::exp(g_ptr[row_in_chunk]);
                        const float b_val = beta[ulong(tok) * ulong(value_heads) + ulong(hv)];
                        const float v_in = conv[ulong(tok) * ulong(conv_stride)
                            + ulong(2u * key_total + hv * value_dim + v_base + v_col)];
                        rv_val = bfloat(b_val * fma(-eg, ro_acc[i], v_in));
                    }
                    stage.rv_bf16[row_in_chunk * RV_STRIDE + v_col] = rv_val;
                }
            }
        } else {
            #pragma unroll
            for (uint r_sub = 0u; r_sub < 2u; ++r_sub) {
                const uint row_in_chunk = tok_sg + r_sub * 8u + cy;
                const float eg = (row_in_chunk < valid_rows) ? fast::exp(g_ptr[row_in_chunk]) : 0.0f;
                const ushort e_lo = ushort(r_sub * 4u);
                const ushort e_hi = ushort(8u + r_sub * 4u);
                #pragma unroll
                for (ushort j = 0u; j < 4u; ++j) {
                    ro_acc[e_lo + j] *= eg;
                    ro_acc[e_hi + j] *= eg;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase 2: `V_new = T @ R` (`sg 0..3`) in 32-wide causal K-blocks.
        device bfloat* t_base_ptr = const_cast<device bfloat*>(t_mat + ch_off * ulong(C * C));
        auto dummy_t32 = tensor(t_base_ptr, extents<int, 32, 16>{}, array<int, 2>{1, 64});
        auto dummy_rv32 = tensor(stage.rv_bf16, extents<int, 32, 32>{}, array<int, 2>{1, int(RV_STRIDE)});
        auto vnew_acc = mm_k32.template get_destination_cooperative_tensor<decltype(dummy_t32), decltype(dummy_rv32), float>();
        #pragma unroll
        for (ushort i = 0; i < vnew_acc.get_capacity(); ++i) {
            vnew_acc[i] = 0.0f;
        }
        const uint k_limit = tok_sg & ~31u;
        if (role == 0u) {
            for (uint src_t0 = 0u; src_t0 < k_limit; src_t0 += 32u) {
                auto t_sub = tensor(t_base_ptr + tok_sg * C + src_t0, extents<int, 32, 16>{}, array<int, 2>{1, 64});
                auto rv_sub = tensor(stage.rv_bf16 + src_t0 * RV_STRIDE, extents<int, 32, 32>{}, array<int, 2>{1, int(RV_STRIDE)});
                mm_k32.run(t_sub, rv_sub, vnew_acc);
            }
            if ((tok_sg & 16u) == 0u) {
                auto t_diag = tensor(t_base_ptr + tok_sg * C + k_limit, extents<int, 16, 16>{}, array<int, 2>{1, 64});
                auto rv_diag = tensor(stage.rv_bf16 + k_limit * RV_STRIDE, extents<int, 32, 16>{}, array<int, 2>{1, int(RV_STRIDE)});
                mm_k16.run(t_diag, rv_diag, vnew_acc);
            } else {
                auto t_sub = tensor(t_base_ptr + tok_sg * C + k_limit, extents<int, 32, 16>{}, array<int, 2>{1, 64});
                auto rv_sub = tensor(stage.rv_bf16 + k_limit * RV_STRIDE, extents<int, 32, 32>{}, array<int, 2>{1, int(RV_STRIDE)});
                mm_k32.run(t_sub, rv_sub, vnew_acc);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (role == 0u) {
            if (v_all_valid) {
                #pragma unroll
                for (uint r_sub = 0u; r_sub < 2u; ++r_sub) {
                    const uint row_in_chunk = tok_sg + r_sub * 8u + cy;
                    const ushort e_lo = ushort(r_sub * 4u);
                    const ushort e_hi = ushort(8u + r_sub * 4u);
                    bfloat4 vn_lo = bfloat4(0.0bf);
                    bfloat4 vn_hi = bfloat4(0.0bf);
                    if (row_in_chunk < valid_rows) {
                        vn_lo = bfloat4(float4(vnew_acc[e_lo + 0], vnew_acc[e_lo + 1], vnew_acc[e_lo + 2], vnew_acc[e_lo + 3]));
                        vn_hi = bfloat4(float4(vnew_acc[e_hi + 0], vnew_acc[e_hi + 1], vnew_acc[e_hi + 2], vnew_acc[e_hi + 3]));
                    }
                    *reinterpret_cast<threadgroup bfloat4*>(&stage.rv_bf16[row_in_chunk * RV_STRIDE + vc_lo]) = vn_lo;
                    *reinterpret_cast<threadgroup bfloat4*>(&stage.rv_bf16[row_in_chunk * RV_STRIDE + vc_hi]) = vn_hi;
                }
            } else {
                #pragma unroll
                for (ushort i = 0; i < vnew_acc.get_capacity(); ++i) {
                    auto idx = vnew_acc.get_multidimensional_index(i);
                    const uint v_col = uint(idx[0]);
                    const uint row_in_chunk = tok_sg + uint(idx[1]);
                    stage.rv_bf16[row_in_chunk * RV_STRIDE + v_col] =
                        (row_in_chunk < valid_rows && v_base + v_col < value_dim) ? bfloat(vnew_acc[i]) : bfloat(0.0f);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase 3a: `sg 4..7` compute `O = O_inter + QK_scaled @ V_new` -> `out`, while all 8 warps decay `s_acc`.
        const float g_end = g_ptr[C - 1u];
        const float chunk_decay = fast::exp(g_end);
        #pragma unroll
        for (ushort i = 0; i < s_acc.get_capacity(); ++i) {
            s_acc[i] *= chunk_decay;
        }
        if (role == 1u) {
            device bfloat* qk_base_ptr = const_cast<device bfloat*>(qk_scaled + ch_off * ulong(C * C));
            for (uint src_t0 = 0u; src_t0 < k_limit; src_t0 += 32u) {
                auto qk_sub = tensor(qk_base_ptr + tok_sg * C + src_t0, extents<int, 32, 16>{}, array<int, 2>{1, 64});
                auto rv_sub = tensor(stage.rv_bf16 + src_t0 * RV_STRIDE, extents<int, 32, 32>{}, array<int, 2>{1, int(RV_STRIDE)});
                mm_k32.run(qk_sub, rv_sub, ro_acc);
            }
            if ((tok_sg & 16u) == 0u) {
                auto qk_diag = tensor(qk_base_ptr + tok_sg * C + k_limit, extents<int, 16, 16>{}, array<int, 2>{1, 64});
                auto rv_diag = tensor(stage.rv_bf16 + k_limit * RV_STRIDE, extents<int, 32, 16>{}, array<int, 2>{1, int(RV_STRIDE)});
                mm_k16.run(qk_diag, rv_diag, ro_acc);
            } else {
                auto qk_sub = tensor(qk_base_ptr + tok_sg * C + k_limit, extents<int, 32, 16>{}, array<int, 2>{1, 64});
                auto rv_sub = tensor(stage.rv_bf16 + k_limit * RV_STRIDE, extents<int, 32, 32>{}, array<int, 2>{1, int(RV_STRIDE)});
                mm_k32.run(qk_sub, rv_sub, ro_acc);
            }

            if (out_bf16) {
                device bfloat* out_bf = reinterpret_cast<device bfloat*>(out);
                if (v_all_valid) {
                    #pragma unroll
                    for (uint r_sub = 0u; r_sub < 2u; ++r_sub) {
                        const uint tok = t_base + tok_sg + r_sub * 8u + cy;
                        if (tok < tokens) {
                            const ushort e_lo = ushort(r_sub * 4u);
                            const ushort e_hi = ushort(8u + r_sub * 4u);
                            device bfloat* out_row = out_bf + ulong(tok) * ulong(v_total) + ulong(hv * value_dim + v_base);
                            *reinterpret_cast<device bfloat4*>(out_row + vc_lo) =
                                bfloat4(float4(ro_acc[e_lo + 0], ro_acc[e_lo + 1], ro_acc[e_lo + 2], ro_acc[e_lo + 3]));
                            *reinterpret_cast<device bfloat4*>(out_row + vc_hi) =
                                bfloat4(float4(ro_acc[e_hi + 0], ro_acc[e_hi + 1], ro_acc[e_hi + 2], ro_acc[e_hi + 3]));
                        }
                    }
                } else {
                    #pragma unroll
                    for (ushort i = 0; i < ro_acc.get_capacity(); ++i) {
                        auto idx = ro_acc.get_multidimensional_index(i);
                        const uint v_col = uint(idx[0]);
                        const uint tok = t_base + tok_sg + uint(idx[1]);
                        if (tok < tokens && v_base + v_col < value_dim) {
                            out_bf[ulong(tok) * ulong(v_total) + ulong(hv * value_dim + v_base + v_col)] = bfloat(ro_acc[i]);
                        }
                    }
                }
            } else if (v_all_valid) {
                #pragma unroll
                for (uint r_sub = 0u; r_sub < 2u; ++r_sub) {
                    const uint tok = t_base + tok_sg + r_sub * 8u + cy;
                    if (tok < tokens) {
                        const ushort e_lo = ushort(r_sub * 4u);
                        const ushort e_hi = ushort(8u + r_sub * 4u);
                        device float* out_row = out + ulong(tok) * ulong(v_total) + ulong(hv * value_dim + v_base);
                        *reinterpret_cast<device float4*>(out_row + vc_lo) =
                            float4(ro_acc[e_lo + 0], ro_acc[e_lo + 1], ro_acc[e_lo + 2], ro_acc[e_lo + 3]);
                        *reinterpret_cast<device float4*>(out_row + vc_hi) =
                            float4(ro_acc[e_hi + 0], ro_acc[e_hi + 1], ro_acc[e_hi + 2], ro_acc[e_hi + 3]);
                    }
                }
            } else {
                #pragma unroll
                for (ushort i = 0; i < ro_acc.get_capacity(); ++i) {
                    auto idx = ro_acc.get_multidimensional_index(i);
                    const uint v_col = uint(idx[0]);
                    const uint tok = t_base + tok_sg + uint(idx[1]);
                    if (tok < tokens && v_base + v_col < value_dim) {
                        out[ulong(tok) * ulong(v_total) + ulong(hv * value_dim + v_base + v_col)] = ro_acc[i];
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase 3b: `sg 0..3` stage `exp(g_end - g_cum) * V_new`, then all 8 warps update their 16 rows of `S^T`.
        if (role == 0u) {
            if (v_all_valid) {
                #pragma unroll
                for (uint r_sub = 0u; r_sub < 2u; ++r_sub) {
                    const uint row_in_chunk = tok_sg + r_sub * 8u + cy;
                    const ushort e_lo = ushort(r_sub * 4u);
                    const ushort e_hi = ushort(8u + r_sub * 4u);
                    bfloat4 vd_lo = bfloat4(0.0bf);
                    bfloat4 vd_hi = bfloat4(0.0bf);
                    if (row_in_chunk < valid_rows) {
                        const float kd_sc = fast::exp(g_end - g_ptr[row_in_chunk]);
                        vd_lo = bfloat4(float4(vnew_acc[e_lo + 0], vnew_acc[e_lo + 1], vnew_acc[e_lo + 2], vnew_acc[e_lo + 3]) * kd_sc);
                        vd_hi = bfloat4(float4(vnew_acc[e_hi + 0], vnew_acc[e_hi + 1], vnew_acc[e_hi + 2], vnew_acc[e_hi + 3]) * kd_sc);
                    }
                    *reinterpret_cast<threadgroup bfloat4*>(&stage.rv_bf16[row_in_chunk * RV_STRIDE + vc_lo]) = vd_lo;
                    *reinterpret_cast<threadgroup bfloat4*>(&stage.rv_bf16[row_in_chunk * RV_STRIDE + vc_hi]) = vd_hi;
                }
            } else {
                #pragma unroll
                for (ushort i = 0; i < vnew_acc.get_capacity(); ++i) {
                    auto idx = vnew_acc.get_multidimensional_index(i);
                    const uint v_col = uint(idx[0]);
                    const uint row_in_chunk = tok_sg + uint(idx[1]);
                    stage.rv_bf16[row_in_chunk * RV_STRIDE + v_col] =
                        (row_in_chunk < valid_rows && v_base + v_col < value_dim)
                            ? bfloat(vnew_acc[i] * fast::exp(g_end - g_ptr[row_in_chunk]))
                            : bfloat(0.0f);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device bfloat* kd_base = const_cast<device bfloat*>(kd_t_pack + hk_off * ulong(128u * C));
        const uint num_halves = (valid_rows > 32u) ? 2u : 1u;
        for (uint h_idx = 0u; h_idx < num_halves; ++h_idx) {
            auto kt = tensor(kd_base + k_sg_base * C + h_idx * 32u, extents<int, 32, 16>{}, array<int, 2>{1, 64});
            auto vn_sub = tensor(stage.rv_bf16 + h_idx * 32u * RV_STRIDE, extents<int, 32, 32>{}, array<int, 2>{1, int(RV_STRIDE)});
            mm_k32.run(kt, vn_sub, s_acc);
        }

        if (c_idx + 1u < num_chunks) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint r_sub = 0u; r_sub < 2u; ++r_sub) {
                const uint k0 = k_sg_base + r_sub * 8u + cy;
                const ushort e_lo = ushort(r_sub * 4u);
                const ushort e_hi = ushort(8u + r_sub * 4u);
                *reinterpret_cast<threadgroup bfloat4*>(&stage.st_bf16[k0 * ST_STRIDE + vc_lo]) =
                    bfloat4(float4(s_acc[e_lo + 0], s_acc[e_lo + 1], s_acc[e_lo + 2], s_acc[e_lo + 3]));
                *reinterpret_cast<threadgroup bfloat4*>(&stage.st_bf16[k0 * ST_STRIDE + vc_hi]) =
                    bfloat4(float4(s_acc[e_hi + 0], s_acc[e_hi + 1], s_acc[e_hi + 2], s_acc[e_hi + 3]));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    #pragma unroll
    for (ushort i = 0; i < s_acc.get_capacity(); ++i) {
        if (!s_acc.is_valid_element(i)) {
            continue;
        }
        auto idx = s_acc.get_multidimensional_index(i);
        const uint v_col = uint(idx[0]);
        if (v_base + v_col < value_dim) {
            const uint k0 = k_sg_base + uint(idx[1]);
            state_hv[ulong(v_base + v_col) * 128ul + ulong(k0)] = s_acc[i];
        }
    }
}

/// Vectorized `float4` causal 4-tap depthwise `Conv1d + SiLU` prefill (`channels % 4 == 0`).
/// Each thread owns `4` contiguous channels (`16 B` coalesced loads/stores) across `8` tokens.
kernel void conv1d_silu_prefill_vec4(device const float* qkv [[buffer(0)]],
                                     device const ushort* weight [[buffer(1)]],
                                     device float* out [[buffer(2)]],
                                     device const float* state [[buffer(3)]],
                                     constant uint2& cfg [[buffer(4)]], // (tokens, channels)
                                     uint2 tgpig [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint TILE = 8u;
    const uint tokens = cfg.x;
    const uint channels = cfg.y;
    const uint quad_cols = channels >> 2u;
    const uint qcol = tgpig.x * 128u + tid;
    const uint t0 = tgpig.y * TILE;
    if (qcol >= quad_cols || t0 >= tokens) {
        return;
    }

    device const ushort4* w_ptr = reinterpret_cast<device const ushort4*>(weight + qcol * 16u);
    const ushort4 wc0 = w_ptr[0];
    const ushort4 wc1 = w_ptr[1];
    const ushort4 wc2 = w_ptr[2];
    const ushort4 wc3 = w_ptr[3];
    const float4 w0 = as_type<float4>(uint4(wc0.x, wc1.x, wc2.x, wc3.x) << 16u);
    const float4 w1 = as_type<float4>(uint4(wc0.y, wc1.y, wc2.y, wc3.y) << 16u);
    const float4 w2 = as_type<float4>(uint4(wc0.z, wc1.z, wc2.z, wc3.z) << 16u);
    const float4 w3 = as_type<float4>(uint4(wc0.w, wc1.w, wc2.w, wc3.w) << 16u);

    device const float4* qkv4 = reinterpret_cast<device const float4*>(qkv);
    device float4* out4 = reinterpret_cast<device float4*>(out);
    device const float4* st4 = reinterpret_cast<device const float4*>(state);

    float4 s0;
    float4 s1;
    float4 s2;
    if (t0 == 0u) {
        s0 = st4[0u * quad_cols + qcol];
        s1 = st4[1u * quad_cols + qcol];
        s2 = st4[2u * quad_cols + qcol];
    } else {
        s0 = (t0 >= 3u) ? qkv4[ulong(t0 - 3u) * quad_cols + qcol] : st4[ulong(t0) * quad_cols + qcol];
        s1 = (t0 >= 2u) ? qkv4[ulong(t0 - 2u) * quad_cols + qcol] : st4[ulong(t0 + 1u) * quad_cols + qcol];
        s2 = qkv4[ulong(t0 - 1u) * quad_cols + qcol];
    }

    const uint t_end = min(t0 + TILE, tokens);
    for (uint t = t0; t < t_end; ++t) {
        const ulong idx = ulong(t) * quad_cols + qcol;
        const float4 x3 = qkv4[idx];
        const float4 acc = fma(w3, x3, fma(w2, s2, fma(w1, s1, w0 * s0)));
        out4[idx] = acc / (1.0f + fast::exp(-acc));
        s0 = s1;
        s1 = s2;
        s2 = x3;
    }
}

/// Coalesced warp-per-head L2 Q/K normalization (`key_dim == 128`, `row_stride % 4 == 0`).
/// One SIMD group (`32` lanes x `float4` = `128` contiguous floats) normalizes one `(token, plane)`
/// in a single cache-line load + `simd_sum` + single cache-line store (`0` cross-token strides).
kernel void normalize_qk_warp(device float* q [[buffer(0)]],
                              device float* k [[buffer(1)]],
                              constant uint4& cfg [[buffer(2)]],       // (tokens, kheads, key_dim, row_stride)
                              constant float2& scale_eps [[buffer(3)]], // (inv_scale, eps)
                              uint2 tgpig [[threadgroup_position_in_grid]],
                              ushort sg [[simdgroup_index_in_threadgroup]],
                              ushort lane [[thread_index_in_simdgroup]]) {
    const uint tokens = cfg.x;
    const uint kheads = cfg.y;
    const uint key_dim = cfg.z;
    const uint row_stride = cfg.w;
    const uint token = tgpig.y;
    const uint slot = tgpig.x * 4u + uint(sg);
    if (token >= tokens || slot >= 2u * kheads || key_dim != 128u) {
        return;
    }

    const float inv_scale = scale_eps.x;
    const float rms_eps = scale_eps.y * inv_scale * inv_scale;
    const bool is_k = (slot >= kheads);
    const uint head = is_k ? (slot - kheads) : slot;
    const float factor = is_k ? inv_scale : (inv_scale * inv_scale);
    device float* base_ptr = (is_k ? k : q) + ulong(token) * ulong(row_stride) + ulong(head * 128u);
    device float4* vec = reinterpret_cast<device float4*>(base_ptr);

    const float4 v = vec[lane];
    const float sq = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, v.w * v.w)));
    const float total = simd_sum(sq);
    const float scale = factor * rsqrt(total * (1.0f / 128.0f) + rms_eps);
    vec[lane] = v * scale;
}

static inline float4 mxu_apply_partial_rope_q0(float4 qn0,
                                               ushort lane,
                                               uint row,
                                               uint rotary_dim,
                                               uint rope_offset,
                                               float theta_base) {
    if (rotary_dim == 32u || rotary_dim == 64u || rotary_dim == 128u) {
        const ushort half_lanes = ushort(rotary_dim >> 3u);
        const float4 qp = simd_shuffle_xor(qn0, half_lanes);
        if (lane < ushort(2u * half_lanes)) {
            const uint pair_lane = uint(lane) & uint(half_lanes - 1u);
            const float pos = float(rope_offset + row);
            const float inv_rot = -2.0f / float(rotary_dim);
            const uint i0 = pair_lane * 4u;
            const float4 f4 = pos * float4(
                pow(theta_base, float(i0 + 0u) * inv_rot),
                pow(theta_base, float(i0 + 1u) * inv_rot),
                pow(theta_base, float(i0 + 2u) * inv_rot),
                pow(theta_base, float(i0 + 3u) * inv_rot));
            const float4 c4 = cos(f4);
            const float4 s4 = sin(f4);
            qn0 = (lane < half_lanes) ? (qn0 * c4 - qp * s4) : (qp * s4 + qn0 * c4);
        }
    }
    return qn0;
}

/// Fused concatenated BF16 `[qg (qheads * 2 * head_dim) | k (kheads * head_dim) | v (kheads * head_dim)]`
/// unpack + `split_qgate` + per-head `RMSNorm(q, q_norm, eps)` (+ optional partial `rope_q` when
/// `rope_cfg.x` in `{32, 64, 128}`) + per-head `RMSNorm(k, k_norm, eps)` -> FP32.
/// Supports `head_dim` in `{128, 256}`. Dispatched as `(ceil_div(qheads + 2 * kheads, 4), rows, 128)`.
kernel void qkv_split_qgate_qknorm_bf16(device const ushort* qkv_bf16 [[buffer(0)]],
                                        device const float* q_norm [[buffer(1)]],
                                        device const float* k_norm [[buffer(2)]],
                                        device float* q_out [[buffer(3)]],
                                        device float* gate_out [[buffer(4)]],
                                        device float* k_out [[buffer(5)]],
                                        device float* v_out [[buffer(6)]],
                                        constant uint4& dims [[buffer(7)]], // (rows, qheads, kheads, head_dim)
                                        constant float& eps [[buffer(8)]],
                                        constant uint2& rope_cfg [[buffer(9)]], // (rotary_dim, rope_offset)
                                        constant float& theta_base [[buffer(10)]],
                                        uint2 tgpig [[threadgroup_position_in_grid]],
                                        ushort sg [[simdgroup_index_in_threadgroup]],
                                        ushort lane [[thread_index_in_simdgroup]]) {
    const uint rows = dims.x;
    const uint qheads = dims.y;
    const uint kheads = dims.z;
    const uint head_dim = dims.w;
    const uint row = tgpig.y;
    const uint slot = tgpig.x * 4u + uint(sg);
    if (row >= rows || slot >= qheads + 2u * kheads || (head_dim != 128u && head_dim != 256u)) {
        return;
    }

    const uint qg_cols = qheads * 2u * head_dim;
    const uint kv_cols = kheads * head_dim;
    const uint src_stride = qg_cols + 2u * kv_cols;
    device const ushort* src_row = qkv_bf16 + ulong(row) * ulong(src_stride);
    const float inv_hd = 1.0f / float(head_dim);

    if (slot < qheads) {
        const uint h = slot;
        device const ushort4* q_src4 = reinterpret_cast<device const ushort4*>(src_row + h * 2u * head_dim);
        device const ushort4* g_src4 = reinterpret_cast<device const ushort4*>(src_row + (h * 2u + 1u) * head_dim);
        device float4* q_dst4 = reinterpret_cast<device float4*>(q_out + (ulong(row) * qheads + h) * head_dim);
        device float4* g_dst4 = reinterpret_cast<device float4*>(gate_out + (ulong(row) * qheads + h) * head_dim);
        device const float4* qn4 = reinterpret_cast<device const float4*>(q_norm);

        const float4 q0 = as_type<float4>(uint4(q_src4[lane]) << 16u);
        const float4 g0 = as_type<float4>(uint4(g_src4[lane]) << 16u);
        g_dst4[lane] = g0;
        float sq = fma(q0.x, q0.x, fma(q0.y, q0.y, fma(q0.z, q0.z, q0.w * q0.w)));
        float4 q1 = float4(0.0f);
        if (head_dim == 256u) {
            q1 = as_type<float4>(uint4(q_src4[32u + lane]) << 16u);
            g_dst4[32u + lane] = as_type<float4>(uint4(g_src4[32u + lane]) << 16u);
            sq = fma(q1.x, q1.x, fma(q1.y, q1.y, fma(q1.z, q1.z, fma(q1.w, q1.w, sq))));
        }
        const float inv_rms = rsqrt(simd_sum(sq) * inv_hd + eps);
        const float4 qn0 = (q0 * inv_rms) * qn4[lane];
        q_dst4[lane] = mxu_apply_partial_rope_q0(qn0, lane, row, rope_cfg.x, rope_cfg.y, theta_base);
        if (head_dim == 256u) {
            q_dst4[32u + lane] = (q1 * inv_rms) * qn4[32u + lane];
        }
    } else if (slot < qheads + kheads) {
        const uint kh = slot - qheads;
        device const ushort4* k_src4 = reinterpret_cast<device const ushort4*>(src_row + qg_cols + kh * head_dim);
        device float4* k_dst4 = reinterpret_cast<device float4*>(k_out + (ulong(row) * kheads + kh) * head_dim);
        device const float4* kn4 = reinterpret_cast<device const float4*>(k_norm);

        const float4 k0 = as_type<float4>(uint4(k_src4[lane]) << 16u);
        float sq = fma(k0.x, k0.x, fma(k0.y, k0.y, fma(k0.z, k0.z, k0.w * k0.w)));
        float4 k1 = float4(0.0f);
        if (head_dim == 256u) {
            k1 = as_type<float4>(uint4(k_src4[32u + lane]) << 16u);
            sq = fma(k1.x, k1.x, fma(k1.y, k1.y, fma(k1.z, k1.z, fma(k1.w, k1.w, sq))));
        }
        const float inv_rms = rsqrt(simd_sum(sq) * inv_hd + eps);
        k_dst4[lane] = (k0 * inv_rms) * kn4[lane];
        if (head_dim == 256u) {
            k_dst4[32u + lane] = (k1 * inv_rms) * kn4[32u + lane];
        }
    } else {
        const uint vh = slot - (qheads + kheads);
        device const ushort4* v_src4 = reinterpret_cast<device const ushort4*>(src_row + qg_cols + kv_cols + vh * head_dim);
        device float4* v_dst4 = reinterpret_cast<device float4*>(v_out + (ulong(row) * kheads + vh) * head_dim);
        v_dst4[lane] = as_type<float4>(uint4(v_src4[lane]) << 16u);
        if (head_dim == 256u) {
            v_dst4[32u + lane] = as_type<float4>(uint4(v_src4[32u + lane]) << 16u);
        }
    }
}

/// Fused FP32 `split_qgate` + per-head `RMSNorm(q, q_norm, eps)` (+ optional partial `rope_q` when
/// `rope_cfg.x` in `{32, 64, 128}`) + in-place `RMSNorm(k, k_norm, eps)`.
/// Supports `head_dim` in `{128, 256}`. Dispatched as `(ceil_div(qheads + kheads, 4), rows, 128)`.
kernel void qgate_split_qknorm_f32(device const float* qg_in [[buffer(0)]],
                                   device float* k_inout [[buffer(1)]],
                                   device const float* q_norm [[buffer(2)]],
                                   device const float* k_norm [[buffer(3)]],
                                   device float* q_out [[buffer(4)]],
                                   device float* gate_out [[buffer(5)]],
                                   constant uint4& dims [[buffer(6)]], // (rows, qheads, kheads, head_dim)
                                   constant float& eps [[buffer(7)]],
                                   constant uint2& rope_cfg [[buffer(8)]], // (rotary_dim, rope_offset)
                                   constant float& theta_base [[buffer(9)]],
                                   uint2 tgpig [[threadgroup_position_in_grid]],
                                   ushort sg [[simdgroup_index_in_threadgroup]],
                                   ushort lane [[thread_index_in_simdgroup]]) {
    const uint rows = dims.x;
    const uint qheads = dims.y;
    const uint kheads = dims.z;
    const uint head_dim = dims.w;
    const uint row = tgpig.y;
    const uint slot = tgpig.x * 4u + uint(sg);
    if (row >= rows || slot >= qheads + kheads || (head_dim != 128u && head_dim != 256u)) {
        return;
    }

    const float inv_hd = 1.0f / float(head_dim);
    if (slot < qheads) {
        const uint h = slot;
        device const float* qg_row = qg_in + ulong(row) * ulong(qheads * 2u * head_dim);
        device const float4* q_src4 = reinterpret_cast<device const float4*>(qg_row + h * 2u * head_dim);
        device const float4* g_src4 = reinterpret_cast<device const float4*>(qg_row + (h * 2u + 1u) * head_dim);
        device float4* q_dst4 = reinterpret_cast<device float4*>(q_out + (ulong(row) * qheads + h) * head_dim);
        device float4* g_dst4 = reinterpret_cast<device float4*>(gate_out + (ulong(row) * qheads + h) * head_dim);
        device const float4* qn4 = reinterpret_cast<device const float4*>(q_norm);

        const float4 q0 = q_src4[lane];
        g_dst4[lane] = g_src4[lane];
        float sq = fma(q0.x, q0.x, fma(q0.y, q0.y, fma(q0.z, q0.z, q0.w * q0.w)));
        float4 q1 = float4(0.0f);
        if (head_dim == 256u) {
            q1 = q_src4[32u + lane];
            g_dst4[32u + lane] = g_src4[32u + lane];
            sq = fma(q1.x, q1.x, fma(q1.y, q1.y, fma(q1.z, q1.z, fma(q1.w, q1.w, sq))));
        }
        const float inv_rms = rsqrt(simd_sum(sq) * inv_hd + eps);
        const float4 qn0 = (q0 * inv_rms) * qn4[lane];
        q_dst4[lane] = mxu_apply_partial_rope_q0(qn0, lane, row, rope_cfg.x, rope_cfg.y, theta_base);
        if (head_dim == 256u) {
            q_dst4[32u + lane] = (q1 * inv_rms) * qn4[32u + lane];
        }
    } else {
        const uint kh = slot - qheads;
        device float4* k4 = reinterpret_cast<device float4*>(k_inout + (ulong(row) * kheads + kh) * head_dim);
        device const float4* kn4 = reinterpret_cast<device const float4*>(k_norm);

        const float4 k0 = k4[lane];
        float sq = fma(k0.x, k0.x, fma(k0.y, k0.y, fma(k0.z, k0.z, k0.w * k0.w)));
        float4 k1 = float4(0.0f);
        if (head_dim == 256u) {
            k1 = k4[32u + lane];
            sq = fma(k1.x, k1.x, fma(k1.y, k1.y, fma(k1.z, k1.z, fma(k1.w, k1.w, sq))));
        }
        const float inv_rms = rsqrt(simd_sum(sq) * inv_hd + eps);
        k4[lane] = (k0 * inv_rms) * kn4[lane];
        if (head_dim == 256u) {
            k4[32u + lane] = (k1 * inv_rms) * kn4[32u + lane];
        }
    }
}

/// Strided BF16 causal 4-tap depthwise `Conv1d + SiLU` (+ optional in-register `normalize_qk`
/// when `cfg.w = k_heads > 0` for `k_head_dim == 128`), reading `[tokens, channels]` directly out
/// of fused `[tokens, row_stride]` BF16 `qzba` output (`0` `conv_in` copy, `0` `normalize_qk` RMW).
kernel void conv1d_silu_bf16_strided(device const ushort* qzba_bf16 [[buffer(0)]],
                                     device const ushort* weight [[buffer(1)]],
                                     device float* out [[buffer(2)]],
                                     device const float* state [[buffer(3)]],
                                     constant uint4& cfg [[buffer(4)]], // (tokens, channels, row_stride, k_heads_hd128)
                                     uint2 tgpig [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint TILE = 8u;
    const uint tokens = cfg.x;
    const uint channels = cfg.y;
    const uint row_stride = cfg.z;
    const uint k_heads = cfg.w;
    const uint quad_cols = channels >> 2u;
    const uint stride_quads = row_stride >> 2u;
    const uint qcol = tgpig.x * 128u + tid;
    const uint t0 = tgpig.y * TILE;
    if (qcol >= quad_cols || t0 >= tokens) {
        return;
    }

    device const ushort4* w_ptr = reinterpret_cast<device const ushort4*>(weight + qcol * 16u);
    const ushort4 wc0 = w_ptr[0];
    const ushort4 wc1 = w_ptr[1];
    const ushort4 wc2 = w_ptr[2];
    const ushort4 wc3 = w_ptr[3];
    const float4 w0 = as_type<float4>(uint4(wc0.x, wc1.x, wc2.x, wc3.x) << 16u);
    const float4 w1 = as_type<float4>(uint4(wc0.y, wc1.y, wc2.y, wc3.y) << 16u);
    const float4 w2 = as_type<float4>(uint4(wc0.z, wc1.z, wc2.z, wc3.z) << 16u);
    const float4 w3 = as_type<float4>(uint4(wc0.w, wc1.w, wc2.w, wc3.w) << 16u);

    device const ushort4* src4 = reinterpret_cast<device const ushort4*>(qzba_bf16);
    device float4* out4 = reinterpret_cast<device float4*>(out);
    device const float4* st4 = reinterpret_cast<device const float4*>(state);

    float4 s0;
    float4 s1;
    float4 s2;
    if (t0 == 0u) {
        s0 = st4[0u * quad_cols + qcol];
        s1 = st4[1u * quad_cols + qcol];
        s2 = st4[2u * quad_cols + qcol];
    } else {
        s0 = (t0 >= 3u)
            ? as_type<float4>(uint4(src4[ulong(t0 - 3u) * stride_quads + qcol]) << 16u)
            : st4[ulong(t0) * quad_cols + qcol];
        s1 = (t0 >= 2u)
            ? as_type<float4>(uint4(src4[ulong(t0 - 2u) * stride_quads + qcol]) << 16u)
            : st4[ulong(t0 + 1u) * quad_cols + qcol];
        s2 = as_type<float4>(uint4(src4[ulong(t0 - 1u) * stride_quads + qcol]) << 16u);
    }

    const uint q_quads = k_heads * 32u;
    const uint qk_quads = q_quads * 2u;
    const bool do_norm = (k_heads > 0u) && (qcol < qk_quads);
    constexpr float INV_SCALE = 0.08838834764831845f; // 1 / sqrt(128)
    constexpr float Q_FACTOR = 1.0f / 128.0f;
    constexpr float RMS_EPS = 1e-6f / 128.0f;
    const float norm_factor = (qcol < q_quads) ? Q_FACTOR : INV_SCALE;

    const uint t_end = min(t0 + TILE, tokens);
    for (uint t = t0; t < t_end; ++t) {
        const float4 x3 = as_type<float4>(uint4(src4[ulong(t) * stride_quads + qcol]) << 16u);
        const float4 acc = fma(w3, x3, fma(w2, s2, fma(w1, s1, w0 * s0)));
        float4 val = acc / (1.0f + fast::exp(-acc));
        if (do_norm) {
            const float sq = fma(val.x, val.x, fma(val.y, val.y, fma(val.z, val.z, val.w * val.w)));
            val *= norm_factor * rsqrt(simd_sum(sq) * (1.0f / 128.0f) + RMS_EPS);
        }
        out4[ulong(t) * quad_cols + qcol] = val;
        s0 = s1;
        s1 = s2;
        s2 = x3;
    }
}

/// Update `[3, channels]` FP32 conv state from trailing rows of strided BF16 `qzba` (`tokens >= 3`),
/// AND simultaneously unpack `z [tokens, z_cols]` + compute `gdn_gates` (`g`, `beta`) from `[qzba + conv_dim]`.
/// Dispatched as `(ceil_div(max(z_cols / 4 + v_heads, channels / 4), 128), tokens, 128)`.
kernel void split_z_gdn_gates_bf16(device const ushort* qzba_bf16 [[buffer(0)]],
                                   device const float* a_log [[buffer(1)]],
                                   device const float* dt_bias [[buffer(2)]],
                                   device float* z_out [[buffer(3)]],
                                   device float* g_out [[buffer(4)]],
                                   device float* beta_out [[buffer(5)]],
                                   device float* conv_state [[buffer(6)]],
                                   constant uint4& dims [[buffer(7)]], // (tokens, conv_dim, z_cols | skip_z_bit31, v_heads)
                                   uint2 tgpig [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
    const uint tokens = dims.x;
    const uint conv_dim = dims.y;
    const bool skip_z = (dims.z & 0x80000000u) != 0u;
    const uint z_cols = dims.z & 0x7fffffffu;
    const uint v_heads = dims.w;
    const uint row = tgpig.y;
    const uint col_idx = tgpig.x * 128u + tid;
    if (row >= tokens) {
        return;
    }

    const bool is_tail_state_row = (tokens >= 3u) && (row >= tokens - 3u);
    if (skip_z && (tgpig.x * 128u >= v_heads) && !is_tail_state_row) {
        return;
    }

    const uint row_stride = conv_dim + z_cols + 2u * v_heads;
    device const ushort* src_row = qzba_bf16 + ulong(row) * ulong(row_stride);

    if (skip_z) {
        if (col_idx < v_heads) {
            const uint hv = col_idx;
            const float b_val = mxu_bf16_to_f32(src_row[conv_dim + z_cols + hv]);
            const float a_val = mxu_bf16_to_f32(src_row[conv_dim + z_cols + v_heads + hv]);
            const float x = a_val + dt_bias[hv];
            const float sp = (x > 20.0f) ? x : log(1.0f + exp(x));
            const ulong g_idx = ulong(row) * ulong(v_heads) + ulong(hv);
            g_out[g_idx] = exp(-exp(a_log[hv]) * sp);
            beta_out[g_idx] = 1.0f / (1.0f + exp(-b_val));
        }
    } else {
        // 1. Unpack `z` (`float4` per thread).
        const uint z_quads = z_cols >> 2u;
        if (col_idx < z_quads) {
            const ushort4 zb = reinterpret_cast<device const ushort4*>(src_row + conv_dim)[col_idx];
            reinterpret_cast<device float4*>(z_out + ulong(row) * ulong(z_cols))[col_idx] =
                as_type<float4>(uint4(zb) << 16u);
        } else if (col_idx < z_quads + v_heads) {
            // 2. Compute `beta = sigmoid(b)` and `g = exp(-exp(a_log) * softplus(a + dt_bias))`.
            const uint hv = col_idx - z_quads;
            const float b_val = mxu_bf16_to_f32(src_row[conv_dim + z_cols + hv]);
            const float a_val = mxu_bf16_to_f32(src_row[conv_dim + z_cols + v_heads + hv]);
            const float x = a_val + dt_bias[hv];
            const float sp = (x > 20.0f) ? x : log(1.0f + exp(x));
            const ulong g_idx = ulong(row) * ulong(v_heads) + ulong(hv);
            g_out[g_idx] = exp(-exp(a_log[hv]) * sp);
            beta_out[g_idx] = 1.0f / (1.0f + exp(-b_val));
        }
    }

    // 3. Trailing 3 rows (`tokens >= 3`) write updated `[3, conv_dim]` FP32 `conv_state` with zero race!
    if (is_tail_state_row) {
        const uint c_quads = conv_dim >> 2u;
        if (col_idx < c_quads) {
            const uint slot = row - (tokens - 3u);
            const ushort4 cb = reinterpret_cast<device const ushort4*>(src_row)[col_idx];
            reinterpret_cast<device float4*>(conv_state + ulong(slot) * ulong(conv_dim))[col_idx] =
                as_type<float4>(uint4(cb) << 16u);
        }
    }
}

/// Fused speculative-verify GDN prep (`tokens <= 16`, `k_head_dim == 128`):
/// Replaces `4` separate kernel dispatches (`split4_bf16_to_f32` + `gdn_gates` +
/// `conv1d_silu_[tree_]deferred` + `normalize_qk_warp`) with `1` single launch!
kernel void gdn_bf16_deferred_prep(device const ushort* qzba_bf16 [[buffer(0)]],
                                   device const float* pending_qkv [[buffer(1)]],
                                   device const ushort* conv_weight [[buffer(2)]],
                                   device const int* conv_idx [[buffer(3)]],
                                   device const float* a_log [[buffer(4)]],
                                   device const float* dt_bias [[buffer(5)]],
                                   device float* conv_in_out [[buffer(6)]],
                                   device float* conv_out [[buffer(7)]],
                                   device float* conv_state [[buffer(8)]],
                                   device float* z_out [[buffer(9)]],
                                   device float* g_out [[buffer(10)]],
                                   device float* beta_out [[buffer(11)]],
                                   constant uint4& dims [[buffer(12)]],  // (pending_tokens, tokens, conv_dim, z_cols)
                                   constant uint4& dims2 [[buffer(13)]], // (v_heads, k_heads, flags, 0)
                                   uint2 tgpig [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
    const uint pending_tokens = dims.x;
    const uint tokens = dims.y;
    const uint conv_dim = dims.z;
    const uint z_cols = dims.w;
    const uint v_heads = dims2.x;
    const uint k_heads = dims2.y;
    const bool use_tree_idx = (dims2.z & 1u) != 0u;
    if (tokens > 16u) {
        return;
    }

    const uint c_quads = conv_dim >> 2u;
    const uint conv_groups = (c_quads + 127u) >> 7u;
    const uint row_stride = conv_dim + z_cols + 2u * v_heads;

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

        if (!use_tree_idx) {
            for (uint r = 0u; r < tokens; ++r) {
                const ushort4 b4 = *reinterpret_cast<device const ushort4*>(
                    qzba_bf16 + ulong(r) * ulong(row_stride) + ulong(qcol * 4u));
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

        // Write `cin4` first and gather ancestor taps directly from L1-resident `cin4`
        // (`0` dynamic-indexed `float4[16]` stack array = `0` private-memory spill).
        for (uint r = 0u; r < tokens; ++r) {
            const ushort4 b4 = *reinterpret_cast<device const ushort4*>(
                qzba_bf16 + ulong(r) * ulong(row_stride) + ulong(qcol * 4u));
            cin4[ulong(r) * ulong(c_quads) + ulong(qcol)] = as_type<float4>(uint4(b4) << 16u);
        }
        for (uint r = 0u; r < tokens; ++r) {
            const int4 taps = reinterpret_cast<device const int4*>(conv_idx)[r];
            const float4 t0 = (taps.x == 0) ? s0 : ((taps.x == 1) ? s1 : ((taps.x == 2) ? s2 : cin4[ulong(uint(taps.x - 3)) * ulong(c_quads) + ulong(qcol)]));
            const float4 t1 = (taps.y == 0) ? s0 : ((taps.y == 1) ? s1 : ((taps.y == 2) ? s2 : cin4[ulong(uint(taps.y - 3)) * ulong(c_quads) + ulong(qcol)]));
            const float4 t2 = (taps.z == 0) ? s0 : ((taps.z == 1) ? s1 : ((taps.z == 2) ? s2 : cin4[ulong(uint(taps.z - 3)) * ulong(c_quads) + ulong(qcol)]));
            const float4 t3 = (taps.w == 0) ? s0 : ((taps.w == 1) ? s1 : ((taps.w == 2) ? s2 : cin4[ulong(uint(taps.w - 3)) * ulong(c_quads) + ulong(qcol)]));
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
    const bool skip_z = (dims2.z & 2u) != 0u;
    const uint z_quads = skip_z ? 0u : (z_cols >> 2u);
    const uint work_idx = (tgpig.x - conv_groups) * 128u + tid;
    if (!skip_z && work_idx < z_quads) {
        device float4* z4 = reinterpret_cast<device float4*>(z_out);
        for (uint r = 0u; r < tokens; ++r) {
            const ushort4 zb = reinterpret_cast<device const ushort4*>(
                qzba_bf16 + ulong(r) * ulong(row_stride) + ulong(conv_dim))[work_idx];
            z4[ulong(r) * ulong(z_quads) + ulong(work_idx)] = as_type<float4>(uint4(zb) << 16u);
        }
    } else if (work_idx < z_quads + v_heads) {
        const uint hv = work_idx - z_quads;
        const float neg_exp_a = -exp(a_log[hv]);
        const float dt_b = dt_bias[hv];
        for (uint r = 0u; r < tokens; ++r) {
            device const ushort* s_row = qzba_bf16 + ulong(r) * ulong(row_stride) + ulong(conv_dim + z_cols);
            const float b_val = mxu_bf16_to_f32(s_row[hv]);
            const float a_val = mxu_bf16_to_f32(s_row[v_heads + hv]);
            const float x = a_val + dt_b;
            const float sp = (x > 20.0f) ? x : log(1.0f + exp(x));
            const ulong g_idx = ulong(r) * ulong(v_heads) + ulong(hv);
            g_out[g_idx] = exp(neg_exp_a * sp);
            beta_out[g_idx] = 1.0f / (1.0f + exp(-b_val));
        }
    }
}

/// Matrix-parallel FP32 `simdgroup_float8x8` WY Tree Gated DeltaNet recurrence for `tokens <= 16`
/// (`key_dim == 128`, `value_dim % 32 == 0`).
///
/// Instead of walking `16` tree nodes sequentially in scalar ALUs (`16` state copies in SRAM),
/// exploits the exact tree-ancestor WY identity:
///   `(I + A) U = beta * (V - d_root * (K @ S_0^T))`,   `O = d_root * (Q @ S_0^T) + M @ U`
/// where `A[i, j]` (`j < i`) and `M[i, j]` (`j <= i`) are masked to tree ancestors `(j in anc(i))`
/// with exact path decay `prod_{u in (j..=i]} g[u]`.
///
/// Dispatched as `(value_heads, value_dim / 32, 160)` (`5` simdgroups = `1` Gram/solver builder +
/// `4` value-slice owners of `8` rows each; `6.6 KiB` SRAM -> `20/24` warps/core = `83%` occupancy,
/// `0` stack-allocated `thread` arrays).
template <bool HalfTree>
static inline __attribute__((always_inline)) void gdn_step_tree_wy_deferred_core(
    device const float* conv,
    device const float* g,
    device const float* beta,
    device const int* parent,
    device const float* state,
    device float* out,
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
        par_sh[tid] = (tid < tokens) ? parent[tid] : -1;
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
                if constexpr (!HalfTree) {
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
                if constexpr (!HalfTree) {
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
        if constexpr (!HalfTree) {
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
        if constexpr (!HalfTree) {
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

        if constexpr (!HalfTree) {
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
                out + ulong(r) * ulong(value_total) + ulong(head * value_dim + dv_tile + c)) =
                *reinterpret_cast<threadgroup const float4*>(q_sub + r * SUB_STRIDE + c);
        }
    }
}

kernel void gdn_step_tree_wy_deferred_w16(device const float* pending_conv [[buffer(0)]],
                                          device const float* pending_g [[buffer(1)]],
                                          device const float* pending_beta [[buffer(2)]],
                                          device const float* conv [[buffer(3)]],
                                          device const float* g [[buffer(4)]],
                                          device const float* beta [[buffer(5)]],
                                          device const int* parent [[buffer(6)]],
                                          device float* state [[buffer(7)]],
                                          device float* out [[buffer(8)]],
                                          constant uint4& cfg [[buffer(9)]],
                                          constant uint4& cfg2 [[buffer(10)]],
                                          uint2 group [[threadgroup_position_in_grid]],
                                          uint tid [[thread_index_in_threadgroup]],
                                          uint2 tpg [[threads_per_threadgroup]]) {
    constexpr uint MAX_W = 16u;
    constexpr uint SUB_STRIDE = 36u;
    const uint tokens = cfg.x;
    const uint value_heads = cfg.y;
    const uint key_dim = cfg.z;
    const uint value_dim = cfg.w;
    const uint raw_key_heads = cfg2.x;
    const bool tiled_kv = (raw_key_heads & GDN_TILED_KV_FLAG) != 0u;
    const uint key_heads = raw_key_heads & GDN_KEY_HEADS_MASK;
    const uint pending_tokens = cfg2.y;
    const uint key_total = cfg2.w;
    const uint head = group.x;
    const uint dv_tile = group.y * 32u;
    if (key_heads == 0u || head >= value_heads || dv_tile + 32u > value_dim || value_heads % key_heads != 0u
        || tokens > MAX_W || key_dim != 128u || tpg.x != 160u) {
        return;
    }

    const uint sg = tid >> 5u;
    const uint l = tid & 31u;
    const uint key_repeat = value_heads / key_heads;
    const uint key_head = tiled_kv ? (head % key_heads) : (head / key_repeat);
    const uint value_total = value_heads * value_dim;
    const uint row_stride = 2u * key_total + value_total;
    const uint owner_dv = (sg >= 1u) ? (dv_tile + (sg - 1u) * 8u) : dv_tile;

    // `6.6 KiB` total threadgroup SRAM (`20 / 24` warps/core = `83.3%` occupancy on Apple10).
    alignas(16) threadgroup float k_sub[MAX_W * SUB_STRIDE];
    alignas(16) threadgroup float q_sub[MAX_W * SUB_STRIDE];
    alignas(16) threadgroup float t_mat[MAX_W * MAX_W];
    alignas(16) threadgroup float m_mat[MAX_W * MAX_W];
    threadgroup int par_sh[MAX_W];
    threadgroup float g_val_sh[MAX_W];
    threadgroup float d_root_s[MAX_W];
    threadgroup float beta_s[MAX_W];

    // 1. Commit `pending_tokens` into `state` across the 4 owner simdgroups (`8` `dv` rows each,
    //    `16` named floats per 4-row half -> `0` `alloca` stack spills).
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
        gdn_step_tree_wy_deferred_core<true>(
            conv, g, beta, parent, state, out, tokens, value_heads, value_dim,
            key_head, key_total, value_total, row_stride, head, dv_tile, owner_dv,
            sg, l, tid, k_sub, q_sub, t_mat, m_mat, par_sh, g_val_sh, d_root_s, beta_s);
    } else {
        gdn_step_tree_wy_deferred_core<false>(
            conv, g, beta, parent, state, out, tokens, value_heads, value_dim,
            key_head, key_total, value_total, row_stride, head, dv_tile, owner_dv,
            sg, l, tid, k_sub, q_sub, t_mat, m_mat, par_sh, g_val_sh, d_root_s, beta_s);
    }
}

// ---------------------------------------------------------------------------
// 1-Threadgroup (32-thread) GPU Speculative Tree Topology Packer
// ---------------------------------------------------------------------------
//
// Consumes the per-lane outputs of `draft_select_tree_gpu` directly on GPU
// (zero host readback) and packs them into target verification buffers:
//   - `packed_tokens`   : contiguous `[total_rows]` token IDs (tail padded with anchor)
//   - `parent_out`      : `[lanes, 16]` topological parent indices (tail padded with 0)
//   - `conv_idx_out`    : `[lanes, conv_stride_elems]` causal conv1d gather indices
//                         derived by walking `parent` up `conv_k - 1` steps
//   - `batch_lanes_out` : patches `depths[0..16]` (words 8..24) and
//                         `ancestor_masks[0..16]` (words 24..40) in-place inside
//                         each lane's pre-staged `PagedBatchLaneDesc`, reading
//                         `row_offset = word[0]` and `fixed_width = word[1]`.
//
// Dispatch: `grid = (lanes, 1, 1)`, `threadgroup = (32, 1, 1)` (0 B TG SRAM).
kernel void pack_gpu_tree_verify_inputs(
    device const uint* verify_tokens [[buffer(0)]],
    device const int* verify_parent [[buffer(1)]],
    device const uint* verify_depths [[buffer(2)]],
    device const uint* verify_anc_masks [[buffer(3)]],
    device const uint* verify_width [[buffer(4)]],
    device uint* packed_tokens [[buffer(5)]],
    device int* parent_out [[buffer(6)]],
    device int* conv_idx_out [[buffer(7)]],
    device uint* batch_lanes_out [[buffer(8)]],
    constant uint4& cfg [[buffer(9)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint lanes = cfg.x;
    const uint conv_k = cfg.y;
    const uint conv_stride_elems = cfg.z;
    const uint batch_lane_stride_words = cfg.w;
    if (tg_id >= lanes) {
        return;
    }

    const uint src_base = tg_id * 16u;
    const ulong lane_base = ulong(tg_id) * ulong(batch_lane_stride_words);
    const uint row_offset = batch_lanes_out[lane_base + 0ul];
    const uint fixed_w = min(batch_lanes_out[lane_base + 1ul], 16u);
    const uint raw_w = verify_width[tg_id];
    const uint actual_w = (fixed_w == 0u) ? 0u : clamp(raw_w, 1u, fixed_w);
    const uint anchor = verify_tokens[src_base + 0u];

    const bool active = (lane < actual_w);
    const uint tok = (lane < 16u) ? (active ? verify_tokens[src_base + lane] : anchor) : 0u;
    const int par = (lane == 0u)
        ? -1
        : ((lane < 16u) ? (active ? verify_parent[src_base + lane] : 0) : -1);
    const uint dep = (lane == 0u)
        ? 0u
        : ((lane < 16u) ? (active ? verify_depths[src_base + lane] : 1u) : 0u);
    const uint mask = (lane == 0u)
        ? 1u
        : ((lane < 16u) ? (active ? verify_anc_masks[src_base + lane] : (1u | (1u << lane))) : 0u);

    if (lane < fixed_w) {
        packed_tokens[ulong(row_offset) + ulong(lane)] = tok;
    }
    if (lane < 16u) {
        parent_out[ulong(src_base) + ulong(lane)] = par;
        batch_lanes_out[lane_base + 8ul + ulong(lane)] = dep;
        batch_lanes_out[lane_base + 24ul + ulong(lane)] = mask;
    }

    if (conv_k > 0u) {
        const uint state_rows = conv_k - 1u;
        int cur = (lane < fixed_w) ? int(lane) : -1;
        int state_cursor = int(state_rows) - 1;
        const ulong c_base =
            ulong(tg_id) * ulong(conv_stride_elems) + ulong(lane) * ulong(conv_k);
        for (int tap = int(conv_k) - 1; tap >= 0; --tap) {
            const int next_p = simd_shuffle(par, ushort(clamp(cur, 0, 15)));
            int val;
            if (cur >= 0) {
                val = int(state_rows) + cur;
                cur = (cur == 0) ? -1 : next_p;
            } else {
                val = state_cursor;
                state_cursor -= 1;
            }
            if (lane < fixed_w) {
                conv_idx_out[c_base + ulong(tap)] = val;
            }
        }
    }
}
