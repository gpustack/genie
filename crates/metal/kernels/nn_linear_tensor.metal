// ---------------------------------------------------------------------------
// The tensor-operations affine 4-bit matmul
// ---------------------------------------------------------------------------
//
// # What this is for
//
// The simdgroup matrix kernel in `nn_linear.metal` runs on the device's
// float32 pipes. Its rate is bounded by that pipe, and the pipe's ceiling on
// this device is about fourteen teraflops, which the shipped kernel already
// reaches two thirds of. The M5's matrix units are a different path, and they
// are reached through the Metal 4 tensor operations rather than through
// `simdgroup_matrix`.
//
// The tensor operation's own constraint is the reduction: this device runs it
// only at a reduction of thirty-two. That is not a wall to the path, it is the
// path's design constraint, and this kernel is built for it. The reduction is
// chunked at thirty-two and accumulated over the input's whole width inside
// the threadgroup, so one dispatch covers one output tile.
//
// # The tile
//
// A threadgroup owns `TENSOR_ROWS` activation rows and `TENSOR_COLS` output
// columns and walks the input's columns in chunks of `TENSOR_K`. Each chunk
// stages the dequantised weight as half, and the activation is read from
// device memory as half.
//
// **The activation is not staged.** The matrix units are half-native, and the
// operation reads a device-memory half operand far faster than it reads a
// threadgroup-memory one: the same schedule with the activation staged in
// threadgroup memory reaches about seventeen teraflops on this device, and the
// same schedule with the activation handed to the operation from device
// memory reaches about forty-nine.
//
// The activation is half in device memory because the engine's activation
// buffer is float32, so `f32_to_f16` converts it once, before the matmul. The
// conversion rounds exactly as the staging did, so the two schedules form the
// same products of the same half values.
//
// # The operands
//
// The tensor operation's layout is not the obvious one, and it was read off
// the device rather than assumed. The left operand is declared with the
// reduction on its fast dimension and the rows on its slow one; the right
// operand likewise, with the output columns on its slow dimension; and the
// destination has the output columns on its fast dimension and the rows on its
// slow one. So a left operand's element `(k, m)` is at
// `m * row_stride + k`, a right operand's element `(k, n)` is at
// `n * row_stride + k`, and the destination's element `(m, n)` is at
// `m * row_stride + n`.
//
// The destination's orientation is the opposite of the operands'. That is
// what the operation's transpose flags say: the right operand is handed over
// transposed, and the left one is not.
//
// # The fold
//
// The operation runs in `multiply_accumulate` mode. In the default mode it
// overwrites the destination instead of accumulating, and only the last chunk
// of the input survives; the mode is what makes the chunks add up.
//
// The operands are half, so the products are the products of half values and
// the sum is the device's. This kernel therefore agrees with the one-row
// kernel to a tolerance and not bit for bit.

#include <metal_stdlib>
#include <metal_tensor>
#ifndef __MetalTensorOpsAvailability__
#define __MetalTensorOpsAvailability__
#define __TENSOR_OPS_SUPPORT_DEPLOYMENT_TARGET_26_2 1
#define __TENSOR_OPS_SUPPORT_DEPLOYMENT_TARGET_27_0 ((__ENVIRONMENT_OS_VERSION_MIN_REQUIRED__) >= 270000)
#endif
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

/// The activation rows one threadgroup holds (standard M > 64 tile).
constant uint TENSOR_ROWS = 128;
/// The activation rows one threadgroup holds for medium prefill blocks (`32 < M <= 64`).
constant uint TENSOR_ROWS_M64 = 64;
/// The output columns one threadgroup holds (standard tile).
constant uint TENSOR_COLS = 64;
/// The input's columns one chunk holds: one full 64-element quantization group.
/// Halves scale/bias loads and threadgroup barriers compared to K=32 while
/// reaching ~57.8 TFLOPS (91% of peak FP16 matmul2d on Apple10).
constant uint TENSOR_K = 64;

/// The lanes one conversion's threadgroup holds.
constant uint CONVERT_LANES = 64;

/// The bfloat16 the committed layout carries.
///
/// The name differs from the one-row kernel's helper because the two files
/// are compiled separately and linked, and two translation units may not
/// define the same helper.
inline float nn_tensor_bf16_to_f32(ushort bits) {
    return as_type<float>(uint(bits) << 16);
}

inline float nn_tensor_tanh_clamped(float x) {
    if (isnan(x)) {
        return x;
    }
    const float ax = fabs(x);
    if (ax < 0.0625f) {
        const float x2 = x * x;
        return fma(x * x2, fma(x2, 2.0f / 15.0f, -1.0f / 3.0f), x);
    }
    if (ax >= 15.0f) {
        return copysign(1.0f, x);
    }
    return precise::tanh(x);
}

/// Branchless binary16 exponent-injection dequant of 8 packed 4-bit nibbles.
inline void nn_tensor_dequant8_h2(uint word, half scale, half bias, threadgroup half* dst) {
    const half2 s = half2(scale);
    const half2 b = half2(bias);
    const half2 q04 = as_type<half2>((word & 0x000f000fu) | 0x64006400u) - half2(1024.0h);
    const half2 q15 = as_type<half2>((word & 0x00f000f0u) | 0x54005400u) - half2(64.0h);
    const uint hi = word >> 8u;
    const half2 q26 = as_type<half2>((hi & 0x000f000fu) | 0x64006400u) - half2(1024.0h);
    const half2 q37 = as_type<half2>((hi & 0x00f000f0u) | 0x54005400u) - half2(64.0h);
    const half2 v04 = fma(q04, s, b);
    const half2 v15 = fma(q15, s, b);
    const half2 v26 = fma(q26, s, b);
    const half2 v37 = fma(q37, s, b);
    *reinterpret_cast<threadgroup half4*>(dst) = half4(v04.x, v15.x, v26.x, v37.x);
    *reinterpret_cast<threadgroup half4*>(dst + 4) = half4(v04.y, v15.y, v26.y, v37.y);
}

/// Convert a float32 activation block into a bfloat16 block padded to 64 rows.
kernel void f32_to_bf16(
    device const float* x [[buffer(0)]],       // [rows, width]
    device bfloat* out [[buffer(1)]],          // [padded rows, width]
    uint3 grid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]],
    constant uint2& shape [[buffer(6)]]) {     // (rows, width)
    const uint row = grid.y;
    const uint col = (grid.x * CONVERT_LANES + tid.x) * 4u;
    if (col >= shape.y) {
        return;
    }
    const ulong base = ulong(row) * ulong(shape.y) + ulong(col);
    if (((shape.y & 3u) == 0u) && col + 3u < shape.y) {
        if (row < shape.x) {
            *reinterpret_cast<device bfloat4*>(out + base) =
                bfloat4(*reinterpret_cast<device const float4*>(x + base));
        } else {
            *reinterpret_cast<device bfloat4*>(out + base) = bfloat4(bfloat(0.0f));
        }
        return;
    }
    for (uint i = 0u; i < 4u && col + i < shape.y; ++i) {
        out[base + i] = (row < shape.x) ? bfloat(x[base + i]) : bfloat(0.0f);
    }
}

/// Convert a float32 activation block into the half block the matmul reads.
///
/// The block is padded to whole tiles of activation rows with zeros. The
/// operation reads whole tiles, so a block whose rows are not a whole number
/// of tiles would have its last tile read past the block; the zeros are the
/// padding that keeps the read inside the buffer.
///
/// `shape` carries the block's row count and its width.
///
/// The shape sits at index six, past the matmul's own arguments. The two
/// kernels share an encoder, and an encoder's argument table holds one kind
/// per index, so the two kernels must not disagree about what an index is.
kernel void f32_to_f16(
    device const float* x [[buffer(0)]],       // [rows, width]
    device half* out [[buffer(1)]],            // [padded rows, width]
    uint3 grid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]],
    constant uint2& shape [[buffer(6)]]) {     // (rows, width)
    const uint row = grid.y;
    const uint col = (grid.x * CONVERT_LANES + tid.x) * 4u;
    if (col >= shape.y) {
        return;
    }
    const ulong base = ulong(row) * ulong(shape.y) + ulong(col);
    if (((shape.y & 3u) == 0u) && col + 3u < shape.y) {
        if (row < shape.x) {
            *reinterpret_cast<device half4*>(out + base) =
                half4(*reinterpret_cast<device const float4*>(x + base));
        } else {
            *reinterpret_cast<device half4*>(out + base) = half4(0.0h);
        }
        return;
    }
    for (uint i = 0u; i < 4u && col + i < shape.y; ++i) {
        out[base + i] = (row < shape.x) ? half(x[base + i]) : half(0.0f);
    }
}

template <typename OutT, uint BM, uint BN = TENSOR_COLS>
inline void q4_matmul_tensor_impl(device const half* x,
                                  device const uint* packed,
                                  device const ushort* scales,
                                  device const ushort* biases,
                                  device OutT* out,
                                  constant uint4& dims,
                                  threadgroup half* wgt,
                                  uint3 grid,
                                  uint3 tid) {
    static_assert(BN == 64u || BN == 32u, "q4_matmul_tensor_impl supports BN=64 or BN=32");
    uint rows = dims.x;
    uint out_features = dims.y;
    uint in_features = dims.z;

    uint lane = tid.x;

    // The threadgroup's tile: the activation rows and the output columns.
    uint row_base = grid.y * BM;
    uint col_base = grid.x * BN;

    // The packed weight's rows span the weight's own whole width even when
    // the reduction covers only its leading columns (the ANE lane's split
    // down projection reduces over the GPU's channels of the full weight):
    // dims.w names that whole width, and 0 means "the reduction's own".
    uint weight_in = (dims.w == 0u) ? in_features : dims.w;
    uint words_per_row = weight_in / 8;
    uint groups_per_row = weight_in / 64;

    // The staged weight, dequantised, as half (allocated in kernel entry).

    constexpr auto descriptor = matmul2d_descriptor(
        static_cast<int>(BM),        // the m outer dim of the local tile
        static_cast<int>(BN),        // the n outer dim of the local tile
        static_cast<int>(TENSOR_K),  // full 64-element quantization group
        false,                       // the left operand is not transposed
        true,                        // the right operand is
        false,                       // relaxed precision is off
        matmul2d_descriptor::mode::multiply_accumulate);

    matmul2d<descriptor, execution_simdgroups<4>> op;

    device half* x_tile = const_cast<device half*>(x) + ulong(row_base) * ulong(in_features);
    auto left = tensor(x_tile,
                       dextents<int32_t, 2>((int)TENSOR_K, (int)BM),
                       array<int, 2>({1, (int)in_features}));
    auto right = tensor(wgt, dextents<int32_t, 2>((int)TENSOR_K, (int)BN),
                        array<int, 2>({1, (int)TENSOR_K}));

    auto acc = op.template get_destination_cooperative_tensor<decltype(left), decltype(right), float>();

    // 128 lanes cover BN output cols x (128 / BN) slices per 64-weight group.
    const uint c = (BN == 64u) ? (lane >> 1u) : (lane >> 2u);
    const uint sub = (BN == 64u) ? (lane & 1u) : (lane & 3u);
    const uint col = col_base + c;
    const bool valid_col = (col < out_features);
    const ulong col_safe = ulong(valid_col ? col : (out_features - 1u));
    device const uint* w_base = packed + col_safe * ulong(words_per_row)
        + ulong((BN == 64u) ? (sub * 4u) : (sub * 2u));
    device const ushort* s_base = scales + col_safe * ulong(groups_per_row);
    device const ushort* b_base = biases + col_safe * ulong(groups_per_row);
    threadgroup half* row_dst = wgt + c * TENSOR_K + ((BN == 64u) ? (sub * 32u) : (sub * 16u));

    for (uint chunk = 0; chunk < in_features; chunk += TENSOR_K) {
        const uint group = chunk >> 6u;
        if (valid_col) {
            const half scale = half(nn_tensor_bf16_to_f32(s_base[group]));
            const half bias = half(nn_tensor_bf16_to_f32(b_base[group]));
            if constexpr (BN == 64u) {
                const uint4 qw = *reinterpret_cast<device const uint4*>(w_base + ulong(chunk >> 3u));
                nn_tensor_dequant8_h2(qw.x, scale, bias, row_dst + 0u);
                nn_tensor_dequant8_h2(qw.y, scale, bias, row_dst + 8u);
                nn_tensor_dequant8_h2(qw.z, scale, bias, row_dst + 16u);
                nn_tensor_dequant8_h2(qw.w, scale, bias, row_dst + 24u);
            } else {
                const uint2 qw = *reinterpret_cast<device const uint2*>(w_base + ulong(chunk >> 3u));
                nn_tensor_dequant8_h2(qw.x, scale, bias, row_dst + 0u);
                nn_tensor_dequant8_h2(qw.y, scale, bias, row_dst + 8u);
            }
        } else {
            threadgroup half4* z = reinterpret_cast<threadgroup half4*>(row_dst);
            constexpr uint Z_COUNT = (BN == 64u) ? 8u : 4u;
            #pragma unroll
            for (uint e = 0u; e < Z_COUNT; ++e) {
                z[e] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto lop = tensor(x_tile + chunk,
                          dextents<int32_t, 2>((int)TENSOR_K, (int)BM),
                          array<int, 2>({1, (int)in_features}));
        auto rop = tensor(wgt, dextents<int32_t, 2>((int)TENSOR_K, (int)BN),
                          array<int, 2>({1, (int)TENSOR_K}));
        op.run(lop, rop, acc);

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // ---- store ----
    //
    // The destination's extent is the whole tile, but the block's rows and
    // columns may be fewer than the tile's, so the short edges are bounded by
    // the destination tensor's dynamic extents.
    uint tile_rows = min(BM, rows - row_base);
    uint tile_cols = min(BN, out_features - col_base);
    auto tile = tensor(out + ulong(row_base) * ulong(out_features) + col_base,
                       dextents<int32_t, 2>((int)tile_cols, (int)tile_rows),
                       array<int, 2>({1, (int)out_features}));
    if constexpr (is_same_v<OutT, float>) {
        acc.store(tile);
    } else {
        auto out_ct = op.template get_destination_cooperative_tensor<decltype(left), decltype(right), OutT>();
        for (int i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                out_ct[i] = OutT(acc[i]);
            }
        }
        out_ct.store(tile);
    }
}

kernel void q4_matmul_tensor(device const half* x [[buffer(0)]],       // [rows, in], half
                             device const uint* packed [[buffer(1)]],   // [out, in / 8]
                             device const ushort* scales [[buffer(2)]], // [out, in / 64]
                             device const ushort* biases [[buffer(3)]],  // [out, in / 64]
                             device float* out [[buffer(4)]],            // [rows, out]
                             constant uint4& dims [[buffer(5)]],         // (rows, out, in, weight_in)
                             uint3 grid [[threadgroup_position_in_grid]],
                             uint3 tid [[thread_position_in_threadgroup]]) {
    threadgroup half wgt[TENSOR_COLS * TENSOR_K];
    q4_matmul_tensor_impl<float, TENSOR_ROWS, TENSOR_COLS>(x, packed, scales, biases, out, dims, wgt, grid, tid);
}

kernel void q4_matmul_tensor_bf16(device const half* x [[buffer(0)]],       // [rows, in], half
                                  device const uint* packed [[buffer(1)]],   // [out, in / 8]
                                  device const ushort* scales [[buffer(2)]], // [out, in / 64]
                                  device const ushort* biases [[buffer(3)]], // [out, in / 64]
                                  device bfloat* out [[buffer(4)]],          // [rows, out], bf16
                                  constant uint4& dims [[buffer(5)]],        // (rows, out, in, weight_in)
                                  uint3 grid [[threadgroup_position_in_grid]],
                                  uint3 tid [[thread_position_in_threadgroup]]) {
    threadgroup half wgt[TENSOR_COLS * TENSOR_K];
    q4_matmul_tensor_impl<bfloat, TENSOR_ROWS, TENSOR_COLS>(x, packed, scales, biases, out, dims, wgt, grid, tid);
}

kernel void q4_matmul_tensor_m64(device const half* x [[buffer(0)]],       // [rows, in], half
                                 device const uint* packed [[buffer(1)]],   // [out, in / 8]
                                 device const ushort* scales [[buffer(2)]], // [out, in / 64]
                                 device const ushort* biases [[buffer(3)]], // [out, in / 64]
                                 device float* out [[buffer(4)]],           // [rows, out]
                                 constant uint4& dims [[buffer(5)]],        // (rows, out, in, weight_in)
                                 uint3 grid [[threadgroup_position_in_grid]],
                                 uint3 tid [[thread_position_in_threadgroup]]) {
    threadgroup half wgt[TENSOR_COLS * TENSOR_K];
    q4_matmul_tensor_impl<float, TENSOR_ROWS_M64, TENSOR_COLS>(x, packed, scales, biases, out, dims, wgt, grid, tid);
}

kernel void q4_matmul_tensor_bf16_m64(device const half* x [[buffer(0)]],       // [rows, in], half
                                      device const uint* packed [[buffer(1)]],   // [out, in / 8]
                                      device const ushort* scales [[buffer(2)]], // [out, in / 64]
                                      device const ushort* biases [[buffer(3)]], // [out, in / 64]
                                      device bfloat* out [[buffer(4)]],          // [rows, out], bf16
                                      constant uint4& dims [[buffer(5)]],        // (rows, out, in, weight_in)
                                      uint3 grid [[threadgroup_position_in_grid]],
                                      uint3 tid [[thread_position_in_threadgroup]]) {
    threadgroup half wgt[TENSOR_COLS * TENSOR_K];
    q4_matmul_tensor_impl<bfloat, TENSOR_ROWS_M64, TENSOR_COLS>(x, packed, scales, biases, out, dims, wgt, grid, tid);
}

/// Branchless binary16 exponent-injection dequant of 4 packed 4-bit nibbles (`bits [15:0]`).
inline half4 nn_tensor_dequant4_h(uint h16, half2 s, half2 b) {
    const uint p2 = (h16 & 0x00ffu) | ((h16 & 0xff00u) << 8u);
    const half2 q02 = as_type<half2>((p2 & 0x000f000fu) | 0x64006400u) - half2(1024.0h);
    const half2 q13 = as_type<half2>((p2 & 0x00f000f0u) | 0x54005400u) - half2(64.0h);
    const half2 v02 = fma(q02, s, b);
    const half2 v13 = fma(q13, s, b);
    return half4(v02.x, v13.x, v02.y, v13.y);
}

inline half nn_q4_epilogue_up_swiglu(float up_val, bfloat gate_val) {
    const float g = float(gate_val);
    const float v = (g / (1.0f + exp(-g))) * up_val;
    return half(clamp(v, -65504.0f, 65504.0f));
}

template <uint WALK>
inline uint2 nn_q4_swizzle_tile(uint tile_x, uint tile_y, uint grid_x, uint grid_y) {
    const uint at = tile_y * grid_x + tile_x;
    const uint strip = at / (WALK * grid_x);
    const uint rem = at - strip * (WALK * grid_x);
    const uint strip_h = min(WALK, grid_y - strip * WALK);
    return uint2(rem / strip_h, strip * WALK + (rem % strip_h));
}

/// Lock-free cross-threadgroup split-K arrival barrier with device-scope fences.
/// Returns `true` for every lane in the last arriving threadgroup.
inline bool nn_q4_splitk_arrive_last(device atomic_uint* counter,
                                     uint splits,
                                     uint tid,
                                     threadgroup uint* arrival) {
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    threadgroup_barrier(mem_flags::mem_device);
    if (tid == 0u) {
        *arrival = atomic_fetch_add_explicit(counter, 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (*arrival != splits - 1u) {
        return false;
    }
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    return true;
}

inline void nn_q4_splitk_release(device atomic_uint* counter, uint tid) {
    if (tid == 0u) {
        atomic_store_explicit(counter, 0u, memory_order_relaxed);
    }
}

/// Small/medium-M high-bandwidth Apple10 FP16 x Q4G64 TensorOps matmul (zero TG SRAM, zero barriers).
/// Each simdgroup executes independent `16 x 32 x 16` `execution_simdgroup` MMA steps with a single
/// `16 x 32` FP32 accumulator (`16` floats/lane, preserving full core warp occupancy) and 2-group
/// software-pipelined `uint2` Q4G64 loads:
/// - `tg_threads = 32` (`1 x 1` SG): `16 rows x 32 cols` (`BN = 32`)
/// - `tg_threads = 64, rows <= 16` (`1 x 2` SG): `16 rows x 64 cols` (`BN = 64`)
/// - `tg_threads = 64, rows > 16` (`2 x 1` SG): `32 rows x 32 cols` (`BN = 32`)
/// - `tg_threads = 128, rows > 16` (`2 x 2` SG): `32 rows x 64 cols` (`BN = 64`)
/// Supports multi-row `grid.y` (`M <= 64`) and fused epilogues (`0=F32, 1=BF16, 2=Residual, 3=UpSwigluF16`).
template <uint Ep, typename OutT>
inline void q4_matmul_tensor_m32_sg_impl(device const half* x,
                                         device const uint* packed,
                                         device const ushort* scales,
                                         device const ushort* biases,
                                         device OutT* out,
                                         device const bfloat* aux_gate,
                                         constant uint4& dims,
                                         uint2 tgpig,
                                         ushort lane,
                                         ushort sg,
                                         ushort tg_threads) {
    constexpr int FRAG_M = 16;
    constexpr int FRAG_N = 32;
    constexpr int FRAG_K = 16;

    const uint rows = dims.x;
    const uint out_features = dims.y;
    const uint in_features = dims.z;
    const bool two_m = (rows > 16u) && (tg_threads >= 64u);
    const uint sg_n_count = uint(tg_threads) >> (two_m ? 6u : 5u);
    const uint bn = sg_n_count * 32u;
    const uint sg_m = two_m ? uint(sg & 1u) : 0u;
    const uint sg_n = two_m ? uint(sg >> 1u) : uint(sg);
    if (sg_n >= sg_n_count) {
        return;
    }
    const uint bm = two_m ? 32u : 16u;
    const uint row_base = tgpig.y * bm + sg_m * 16u;
    const uint col_base = tgpig.x * bn + sg_n * 32u;
    if (col_base >= out_features) {
        return;
    }
    if (row_base >= rows) {
        if constexpr (Ep == 3u) {
            const uint padded_rows = (rows <= 64u) ? 64u : (((rows + 127u) / 128u) * 128u);
            for (uint r = row_base; r < min(row_base + 16u, padded_rows); ++r) {
                const uint oc = col_base + uint(lane);
                if (oc < out_features) {
                    out[ulong(r) * ulong(out_features) + ulong(oc)] = OutT(0.0h);
                }
            }
        }
        return;
    }

    const uint weight_in = (dims.w == 0u) ? in_features : dims.w;
    const uint words_per_row = weight_in >> 3u;
    const uint groups_per_row = weight_in >> 6u;
    const uint k_groups = in_features >> 6u;

    const uint qid = uint(lane >> 2u);
    const uint cx = (qid & 2u) | uint(lane & 1u);
    const uint cy = (qid & 4u) | uint((lane >> 1u) & 3u);

    constexpr auto desc = matmul2d_descriptor(
        FRAG_M,
        FRAG_N,
        FRAG_K,
        false,
        true,
        false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;

    device const uint* w_ptr[4];
    #pragma unroll
    for (uint q = 0u; q < 4u; ++q) {
        const uint n_q = min(col_base + cy + 8u * q, out_features - 1u);
        w_ptr[q] = packed + ulong(n_q) * ulong(words_per_row) + ulong(cx * 2u);
    }

    const uint col_lane = col_base + uint(lane);
    const bool valid_col_lane = (col_lane < out_features);
    const ulong sb_off = ulong(valid_col_lane ? col_lane : (out_features - 1u)) * ulong(groups_per_row);
    device const ushort* s_lane_ptr = scales + sb_off;
    device const ushort* b_lane_ptr = biases + sb_off;

    device const half* a_ptr0 = x + ulong(row_base + cy) * ulong(in_features) + ulong(cx * 16u);
    device const half* a_ptr1 = x + ulong(row_base + cy + 8u) * ulong(in_features) + ulong(cx * 16u);

    using ct_a_t = decltype(op.template get_left_input_cooperative_tensor<half, half, float>());
    using ct_b_t = decltype(op.template get_right_input_cooperative_tensor<half, half, float>());
    auto ct_a = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto ct_b = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto acc = op.template get_destination_cooperative_tensor<ct_a_t, ct_b_t, float>();

    #define NN_M32_ZERO_ACC(I) acc[I] = 0.0f;
    NN_M32_ZERO_ACC(0)  NN_M32_ZERO_ACC(1)  NN_M32_ZERO_ACC(2)  NN_M32_ZERO_ACC(3)
    NN_M32_ZERO_ACC(4)  NN_M32_ZERO_ACC(5)  NN_M32_ZERO_ACC(6)  NN_M32_ZERO_ACC(7)
    NN_M32_ZERO_ACC(8)  NN_M32_ZERO_ACC(9)  NN_M32_ZERO_ACC(10) NN_M32_ZERO_ACC(11)
    NN_M32_ZERO_ACC(12) NN_M32_ZERO_ACC(13) NN_M32_ZERO_ACC(14) NN_M32_ZERO_ACC(15)
    #undef NN_M32_ZERO_ACC

    #define NN_M32_STEP_ONE(A_BASE, T_IDX, W0_H16, W1_H16, W2_H16, W3_H16, SC0, BI0, SC1, BI1, SC2, BI2, SC3, BI3) \
        { \
            const half4 db0 = nn_tensor_dequant4_h((W0_H16), (SC0), (BI0)); \
            const half4 db1 = nn_tensor_dequant4_h((W1_H16), (SC1), (BI1)); \
            const half4 db2 = nn_tensor_dequant4_h((W2_H16), (SC2), (BI2)); \
            const half4 db3 = nn_tensor_dequant4_h((W3_H16), (SC3), (BI3)); \
            ct_b[0]  = db0.x; ct_b[1]  = db0.y; ct_b[2]  = db0.z; ct_b[3]  = db0.w; \
            ct_b[4]  = db1.x; ct_b[5]  = db1.y; ct_b[6]  = db1.z; ct_b[7]  = db1.w; \
            ct_b[8]  = db2.x; ct_b[9]  = db2.y; ct_b[10] = db2.z; ct_b[11] = db2.w; \
            ct_b[12] = db3.x; ct_b[13] = db3.y; ct_b[14] = db3.z; ct_b[15] = db3.w; \
            const ulong a_off = (A_BASE) + ulong((T_IDX) * 4u); \
            const half4 a0 = *reinterpret_cast<device const half4*>(a_ptr0 + a_off); \
            const half4 a1 = *reinterpret_cast<device const half4*>(a_ptr1 + a_off); \
            ct_a[0] = a0.x; ct_a[1] = a0.y; ct_a[2] = a0.z; ct_a[3] = a0.w; \
            ct_a[4] = a1.x; ct_a[5] = a1.y; ct_a[6] = a1.z; ct_a[7] = a1.w; \
            op.run(ct_a, ct_b, acc); \
        }

    uint g = 0u;
    for (; g + 1u < k_groups; g += 2u) {
        ushort2 s_pair = ushort2(0u);
        ushort2 b_pair = ushort2(0u);
        if (valid_col_lane) {
            s_pair = *reinterpret_cast<device const packed_ushort2*>(s_lane_ptr + g);
            b_pair = *reinterpret_cast<device const packed_ushort2*>(b_lane_ptr + g);
        }
        const uint sb_a = uint(s_pair.x) | (uint(b_pair.x) << 16u);
        const uint sb_b = uint(s_pair.y) | (uint(b_pair.y) << 16u);

        const ulong w_off_a = ulong(g * 8u);
        const ulong w_off_b = ulong((g + 1u) * 8u);
        const uint2 wa0 = *reinterpret_cast<device const uint2*>(w_ptr[0] + w_off_a);
        const uint2 wa1 = *reinterpret_cast<device const uint2*>(w_ptr[1] + w_off_a);
        const uint2 wa2 = *reinterpret_cast<device const uint2*>(w_ptr[2] + w_off_a);
        const uint2 wa3 = *reinterpret_cast<device const uint2*>(w_ptr[3] + w_off_a);
        const uint2 wb0 = *reinterpret_cast<device const uint2*>(w_ptr[0] + w_off_b);
        const uint2 wb1 = *reinterpret_cast<device const uint2*>(w_ptr[1] + w_off_b);
        const uint2 wb2 = *reinterpret_cast<device const uint2*>(w_ptr[2] + w_off_b);
        const uint2 wb3 = *reinterpret_cast<device const uint2*>(w_ptr[3] + w_off_b);

        {
            const uint sba0 = simd_shuffle(sb_a, ushort(cy));
            const uint sba1 = simd_shuffle(sb_a, ushort(cy + 8u));
            const uint sba2 = simd_shuffle(sb_a, ushort(cy + 16u));
            const uint sba3 = simd_shuffle(sb_a, ushort(cy + 24u));
            const half2 sca0 = half2(half(as_type<float>(sba0 << 16u)));
            const half2 bia0 = half2(half(as_type<float>(sba0 & 0xffff0000u)));
            const half2 sca1 = half2(half(as_type<float>(sba1 << 16u)));
            const half2 bia1 = half2(half(as_type<float>(sba1 & 0xffff0000u)));
            const half2 sca2 = half2(half(as_type<float>(sba2 << 16u)));
            const half2 bia2 = half2(half(as_type<float>(sba2 & 0xffff0000u)));
            const half2 sca3 = half2(half(as_type<float>(sba3 << 16u)));
            const half2 bia3 = half2(half(as_type<float>(sba3 & 0xffff0000u)));
            const ulong a_base = ulong(g * 64u);
            NN_M32_STEP_ONE(a_base, 0u, wa0.x & 0xffffu, wa1.x & 0xffffu, wa2.x & 0xffffu, wa3.x & 0xffffu, sca0, bia0, sca1, bia1, sca2, bia2, sca3, bia3)
            NN_M32_STEP_ONE(a_base, 1u, wa0.x >> 16u,    wa1.x >> 16u,    wa2.x >> 16u,    wa3.x >> 16u,    sca0, bia0, sca1, bia1, sca2, bia2, sca3, bia3)
            NN_M32_STEP_ONE(a_base, 2u, wa0.y & 0xffffu, wa1.y & 0xffffu, wa2.y & 0xffffu, wa3.y & 0xffffu, sca0, bia0, sca1, bia1, sca2, bia2, sca3, bia3)
            NN_M32_STEP_ONE(a_base, 3u, wa0.y >> 16u,    wa1.y >> 16u,    wa2.y >> 16u,    wa3.y >> 16u,    sca0, bia0, sca1, bia1, sca2, bia2, sca3, bia3)
        }

        {
            const uint sbb0 = simd_shuffle(sb_b, ushort(cy));
            const uint sbb1 = simd_shuffle(sb_b, ushort(cy + 8u));
            const uint sbb2 = simd_shuffle(sb_b, ushort(cy + 16u));
            const uint sbb3 = simd_shuffle(sb_b, ushort(cy + 24u));
            const half2 scb0 = half2(half(as_type<float>(sbb0 << 16u)));
            const half2 bib0 = half2(half(as_type<float>(sbb0 & 0xffff0000u)));
            const half2 scb1 = half2(half(as_type<float>(sbb1 << 16u)));
            const half2 bib1 = half2(half(as_type<float>(sbb1 & 0xffff0000u)));
            const half2 scb2 = half2(half(as_type<float>(sbb2 << 16u)));
            const half2 bib2 = half2(half(as_type<float>(sbb2 & 0xffff0000u)));
            const half2 scb3 = half2(half(as_type<float>(sbb3 << 16u)));
            const half2 bib3 = half2(half(as_type<float>(sbb3 & 0xffff0000u)));
            const ulong a_base = ulong((g + 1u) * 64u);
            NN_M32_STEP_ONE(a_base, 0u, wb0.x & 0xffffu, wb1.x & 0xffffu, wb2.x & 0xffffu, wb3.x & 0xffffu, scb0, bib0, scb1, bib1, scb2, bib2, scb3, bib3)
            NN_M32_STEP_ONE(a_base, 1u, wb0.x >> 16u,    wb1.x >> 16u,    wb2.x >> 16u,    wb3.x >> 16u,    scb0, bib0, scb1, bib1, scb2, bib2, scb3, bib3)
            NN_M32_STEP_ONE(a_base, 2u, wb0.y & 0xffffu, wb1.y & 0xffffu, wb2.y & 0xffffu, wb3.y & 0xffffu, scb0, bib0, scb1, bib1, scb2, bib2, scb3, bib3)
            NN_M32_STEP_ONE(a_base, 3u, wb0.y >> 16u,    wb1.y >> 16u,    wb2.y >> 16u,    wb3.y >> 16u,    scb0, bib0, scb1, bib1, scb2, bib2, scb3, bib3)
        }
    }

    for (; g < k_groups; ++g) {
        const ushort s_u16 = valid_col_lane ? s_lane_ptr[g] : ushort(0u);
        const ushort b_u16 = valid_col_lane ? b_lane_ptr[g] : ushort(0u);
        const uint sb = uint(s_u16) | (uint(b_u16) << 16u);
        const uint sb0 = simd_shuffle(sb, ushort(cy));
        const uint sb1 = simd_shuffle(sb, ushort(cy + 8u));
        const uint sb2 = simd_shuffle(sb, ushort(cy + 16u));
        const uint sb3 = simd_shuffle(sb, ushort(cy + 24u));
        const half2 sc0 = half2(half(as_type<float>(sb0 << 16u)));
        const half2 bi0 = half2(half(as_type<float>(sb0 & 0xffff0000u)));
        const half2 sc1 = half2(half(as_type<float>(sb1 << 16u)));
        const half2 bi1 = half2(half(as_type<float>(sb1 & 0xffff0000u)));
        const half2 sc2 = half2(half(as_type<float>(sb2 << 16u)));
        const half2 bi2 = half2(half(as_type<float>(sb2 & 0xffff0000u)));
        const half2 sc3 = half2(half(as_type<float>(sb3 << 16u)));
        const half2 bi3 = half2(half(as_type<float>(sb3 & 0xffff0000u)));

        const ulong w_off = ulong(g * 8u);
        const uint2 wv0 = *reinterpret_cast<device const uint2*>(w_ptr[0] + w_off);
        const uint2 wv1 = *reinterpret_cast<device const uint2*>(w_ptr[1] + w_off);
        const uint2 wv2 = *reinterpret_cast<device const uint2*>(w_ptr[2] + w_off);
        const uint2 wv3 = *reinterpret_cast<device const uint2*>(w_ptr[3] + w_off);
        const ulong a_base = ulong(g * 64u);
        NN_M32_STEP_ONE(a_base, 0u, wv0.x & 0xffffu, wv1.x & 0xffffu, wv2.x & 0xffffu, wv3.x & 0xffffu, sc0, bi0, sc1, bi1, sc2, bi2, sc3, bi3)
        NN_M32_STEP_ONE(a_base, 1u, wv0.x >> 16u,    wv1.x >> 16u,    wv2.x >> 16u,    wv3.x >> 16u,    sc0, bi0, sc1, bi1, sc2, bi2, sc3, bi3)
        NN_M32_STEP_ONE(a_base, 2u, wv0.y & 0xffffu, wv1.y & 0xffffu, wv2.y & 0xffffu, wv3.y & 0xffffu, sc0, bi0, sc1, bi1, sc2, bi2, sc3, bi3)
        NN_M32_STEP_ONE(a_base, 3u, wv0.y >> 16u,    wv1.y >> 16u,    wv2.y >> 16u,    wv3.y >> 16u,    sc0, bi0, sc1, bi1, sc2, bi2, sc3, bi3)
    }
    #undef NN_M32_STEP_ONE

    if constexpr (Ep == 0u) {
        const uint tile_cols = min(32u, out_features - col_base);
        const uint tile_rows = min(16u, rows - row_base);
        auto dst = tensor(out + ulong(row_base) * ulong(out_features) + col_base,
                          dextents<int32_t, 2>((int)tile_cols, (int)tile_rows),
                          array<int, 2>({1, (int)out_features}));
        acc.store(dst);
    } else if constexpr (Ep == 1u) {
        const uint tile_cols = min(32u, out_features - col_base);
        const uint tile_rows = min(16u, rows - row_base);
        auto dst = tensor(out + ulong(row_base) * ulong(out_features) + col_base,
                          dextents<int32_t, 2>((int)tile_cols, (int)tile_rows),
                          array<int, 2>({1, (int)out_features}));
        auto out_ct = op.template get_destination_cooperative_tensor<ct_a_t, ct_b_t, OutT>();
        #define NN_M32_CVT(I) out_ct[I] = OutT(acc[I]);
        NN_M32_CVT(0)  NN_M32_CVT(1)  NN_M32_CVT(2)  NN_M32_CVT(3)
        NN_M32_CVT(4)  NN_M32_CVT(5)  NN_M32_CVT(6)  NN_M32_CVT(7)
        NN_M32_CVT(8)  NN_M32_CVT(9)  NN_M32_CVT(10) NN_M32_CVT(11)
        NN_M32_CVT(12) NN_M32_CVT(13) NN_M32_CVT(14) NN_M32_CVT(15)
        #undef NN_M32_CVT
        out_ct.store(dst);
    } else if constexpr (Ep == 2u) {
        const uint tile_cols = min(32u, out_features - col_base);
        const uint tile_rows = min(16u, rows - row_base);
        auto dst = tensor(out + ulong(row_base) * ulong(out_features) + col_base,
                          dextents<int32_t, 2>((int)tile_cols, (int)tile_rows),
                          array<int, 2>({1, (int)out_features}));
        auto res_ct = op.template get_destination_cooperative_tensor<ct_a_t, ct_b_t, float>();
        res_ct.load(dst);
        #define NN_M32_ADD(I) res_ct[I] += acc[I];
        NN_M32_ADD(0)  NN_M32_ADD(1)  NN_M32_ADD(2)  NN_M32_ADD(3)
        NN_M32_ADD(4)  NN_M32_ADD(5)  NN_M32_ADD(6)  NN_M32_ADD(7)
        NN_M32_ADD(8)  NN_M32_ADD(9)  NN_M32_ADD(10) NN_M32_ADD(11)
        NN_M32_ADD(12) NN_M32_ADD(13) NN_M32_ADD(14) NN_M32_ADD(15)
        #undef NN_M32_ADD
        res_ct.store(dst);
    } else if constexpr (Ep == 3u) {
        const uint tile_cols = min(32u, out_features - col_base);
        const uint tile_rows = min(16u, rows - row_base);
        auto gate_src = tensor(const_cast<device bfloat*>(aux_gate) + ulong(row_base) * ulong(out_features) + col_base,
                               dextents<int32_t, 2>((int)tile_cols, (int)tile_rows),
                               array<int, 2>({1, (int)out_features}));
        auto dst = tensor(out + ulong(row_base) * ulong(out_features) + col_base,
                          dextents<int32_t, 2>((int)tile_cols, (int)tile_rows),
                          array<int, 2>({1, (int)out_features}));
        auto gate_ct = op.template get_destination_cooperative_tensor<ct_a_t, ct_b_t, bfloat>();
        auto out_ct = op.template get_destination_cooperative_tensor<ct_a_t, ct_b_t, OutT>();
        gate_ct.load(gate_src);
        #define NN_M32_SWIGLU(I) out_ct[I] = nn_q4_epilogue_up_swiglu(acc[I], gate_ct[I]);
        NN_M32_SWIGLU(0)  NN_M32_SWIGLU(1)  NN_M32_SWIGLU(2)  NN_M32_SWIGLU(3)
        NN_M32_SWIGLU(4)  NN_M32_SWIGLU(5)  NN_M32_SWIGLU(6)  NN_M32_SWIGLU(7)
        NN_M32_SWIGLU(8)  NN_M32_SWIGLU(9)  NN_M32_SWIGLU(10) NN_M32_SWIGLU(11)
        NN_M32_SWIGLU(12) NN_M32_SWIGLU(13) NN_M32_SWIGLU(14) NN_M32_SWIGLU(15)
        #undef NN_M32_SWIGLU
        out_ct.store(dst);
        const uint padded_rows = (rows <= 64u) ? 64u : (((rows + 127u) / 128u) * 128u);
        if (row_base + 16u > rows && row_base + tile_rows < padded_rows) {
            const uint oc = col_base + uint(lane);
            if (oc < out_features) {
                for (uint r = row_base + tile_rows; r < min(row_base + 16u, padded_rows); ++r) {
                    out[ulong(r) * ulong(out_features) + ulong(oc)] = OutT(0.0h);
                }
            }
        }
    }
}

kernel void q4_matmul_tensor_m32(device const half* x [[buffer(0)]],
                                 device const uint* packed [[buffer(1)]],
                                 device const ushort* scales [[buffer(2)]],
                                 device const ushort* biases [[buffer(3)]],
                                 device float* out [[buffer(4)]],
                                 constant uint4& dims [[buffer(5)]],
                                 uint2 tgpig [[threadgroup_position_in_grid]],
                                 ushort lane [[thread_index_in_simdgroup]],
                                 ushort sg [[simdgroup_index_in_threadgroup]],
                                 ushort2 tgp [[threads_per_threadgroup]]) {
    q4_matmul_tensor_m32_sg_impl<0u, float>(x, packed, scales, biases, out, nullptr, dims, tgpig, lane, sg, tgp.x);
}

kernel void q4_matmul_tensor_bf16_m32(device const half* x [[buffer(0)]],
                                      device const uint* packed [[buffer(1)]],
                                      device const ushort* scales [[buffer(2)]],
                                      device const ushort* biases [[buffer(3)]],
                                      device bfloat* out [[buffer(4)]],
                                      constant uint4& dims [[buffer(5)]],
                                      uint2 tgpig [[threadgroup_position_in_grid]],
                                      ushort lane [[thread_index_in_simdgroup]],
                                      ushort sg [[simdgroup_index_in_threadgroup]],
                                      ushort2 tgp [[threads_per_threadgroup]]) {
    q4_matmul_tensor_m32_sg_impl<1u, bfloat>(x, packed, scales, biases, out, nullptr, dims, tgpig, lane, sg, tgp.x);
}

kernel void q4_matmul_tensor_residual_m32(device const half* x [[buffer(0)]],
                                          device const uint* packed [[buffer(1)]],
                                          device const ushort* scales [[buffer(2)]],
                                          device const ushort* biases [[buffer(3)]],
                                          device float* out [[buffer(4)]],
                                          constant uint4& dims [[buffer(5)]],
                                          uint2 tgpig [[threadgroup_position_in_grid]],
                                          ushort lane [[thread_index_in_simdgroup]],
                                          ushort sg [[simdgroup_index_in_threadgroup]],
                                          ushort2 tgp [[threads_per_threadgroup]]) {
    q4_matmul_tensor_m32_sg_impl<2u, float>(x, packed, scales, biases, out, nullptr, dims, tgpig, lane, sg, tgp.x);
}

kernel void q4_matmul_tensor_up_swiglu_m32(device const half* x [[buffer(0)]],
                                           device const uint* packed [[buffer(1)]],
                                           device const ushort* scales [[buffer(2)]],
                                           device const ushort* biases [[buffer(3)]],
                                           device half* out [[buffer(4)]],
                                           constant uint4& dims [[buffer(5)]],
                                           device const bfloat* aux_gate [[buffer(6)]],
                                           uint2 tgpig [[threadgroup_position_in_grid]],
                                           ushort lane [[thread_index_in_simdgroup]],
                                           ushort sg [[simdgroup_index_in_threadgroup]],
                                           ushort2 tgp [[threads_per_threadgroup]]) {
    q4_matmul_tensor_m32_sg_impl<3u, half>(x, packed, scales, biases, out, aux_gate, dims, tgpig, lane, sg, tgp.x);
}

/// Zero-SRAM split-K Apple10 FP16 x Q4G64 TensorOps matmul (`grid = (N/bn, row_tiles, splits)`).
/// Eliminates low-occupancy wave stalls on narrow/down projections (`N=48, 1024, 5120`, `K=5120..17408`)
/// at small M (`9..=64`) using lock-free device-fenced last-arriving reduction into `out` (or `out += sum`).
template <bool AddResidual>
inline void q4_matmul_tensor_m32_splitk_impl(device const half* x,
                                             device const uint* packed,
                                             device const ushort* scales,
                                             device const ushort* biases,
                                             device float* out,
                                             device coherent(device) float* partials,
                                             device atomic_uint* counters,
                                             constant uint4& dims,
                                             uint3 tgpig,
                                             uint3 grid_size,
                                             uint tid,
                                             ushort lane,
                                             ushort sg,
                                             ushort tg_threads,
                                             threadgroup uint* arrival) {
    constexpr int FRAG_M = 16;
    constexpr int FRAG_N = 32;
    constexpr int FRAG_K = 16;

    const uint rows = dims.x;
    const uint out_features = dims.y;
    const uint in_features = dims.z;
    const uint splits = grid_size.z;
    const uint split = tgpig.z;
    const bool two_m = (rows > 16u) && (tg_threads >= 64u);
    const uint sg_n_count = uint(tg_threads) >> (two_m ? 6u : 5u);
    const uint bn = sg_n_count * 32u;
    const uint sg_m = two_m ? uint(sg & 1u) : 0u;
    const uint sg_n = two_m ? uint(sg >> 1u) : uint(sg);
    const uint bm = two_m ? 32u : 16u;
    const uint row_base = tgpig.y * bm + sg_m * 16u;
    const uint col_base = tgpig.x * bn + sg_n * 32u;
    const bool active_sg = (sg_n < sg_n_count) && (row_base < rows) && (col_base < out_features);

    const uint weight_in = (dims.w == 0u) ? in_features : dims.w;
    const uint words_per_row = weight_in >> 3u;
    const uint groups_per_row = weight_in >> 6u;
    const uint k_groups = in_features >> 6u;
    const uint g_start = (split * k_groups) / splits;
    const uint g_end = ((split + 1u) * k_groups) / splits;

    const uint qid = uint(lane >> 2u);
    const uint cx = (qid & 2u) | uint(lane & 1u);
    const uint cy = (qid & 4u) | uint((lane >> 1u) & 3u);

    constexpr auto desc = matmul2d_descriptor(
        FRAG_M, FRAG_N, FRAG_K, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    using ct_a_t = decltype(op.template get_left_input_cooperative_tensor<half, half, float>());
    using ct_b_t = decltype(op.template get_right_input_cooperative_tensor<half, half, float>());
    auto ct_a = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto ct_b = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto acc = op.template get_destination_cooperative_tensor<ct_a_t, ct_b_t, float>();

    #define NN_SK_ZERO(I) acc[I] = 0.0f;
    NN_SK_ZERO(0)  NN_SK_ZERO(1)  NN_SK_ZERO(2)  NN_SK_ZERO(3)
    NN_SK_ZERO(4)  NN_SK_ZERO(5)  NN_SK_ZERO(6)  NN_SK_ZERO(7)
    NN_SK_ZERO(8)  NN_SK_ZERO(9)  NN_SK_ZERO(10) NN_SK_ZERO(11)
    NN_SK_ZERO(12) NN_SK_ZERO(13) NN_SK_ZERO(14) NN_SK_ZERO(15)
    #undef NN_SK_ZERO

    if (active_sg) {
        device const uint* w_ptr[4];
        #pragma unroll
        for (uint q = 0u; q < 4u; ++q) {
            const uint n_q = min(col_base + cy + 8u * q, out_features - 1u);
            w_ptr[q] = packed + ulong(n_q) * ulong(words_per_row) + ulong(cx * 2u);
        }
        const uint col_lane = col_base + uint(lane);
        const bool valid_col_lane = (col_lane < out_features);
        const ulong sb_off = ulong(valid_col_lane ? col_lane : (out_features - 1u)) * ulong(groups_per_row);
        device const ushort* s_lane_ptr = scales + sb_off;
        device const ushort* b_lane_ptr = biases + sb_off;

        device const half* a_ptr0 = x + ulong(row_base + cy) * ulong(in_features) + ulong(cx * 16u);
        device const half* a_ptr1 = x + ulong(row_base + cy + 8u) * ulong(in_features) + ulong(cx * 16u);

        #define NN_SK_STEP(A_BASE, T_IDX, W0_H16, W1_H16, W2_H16, W3_H16, SC0, BI0, SC1, BI1, SC2, BI2, SC3, BI3) \
            { \
                const half4 db0 = nn_tensor_dequant4_h((W0_H16), (SC0), (BI0)); \
                const half4 db1 = nn_tensor_dequant4_h((W1_H16), (SC1), (BI1)); \
                const half4 db2 = nn_tensor_dequant4_h((W2_H16), (SC2), (BI2)); \
                const half4 db3 = nn_tensor_dequant4_h((W3_H16), (SC3), (BI3)); \
                ct_b[0]  = db0.x; ct_b[1]  = db0.y; ct_b[2]  = db0.z; ct_b[3]  = db0.w; \
                ct_b[4]  = db1.x; ct_b[5]  = db1.y; ct_b[6]  = db1.z; ct_b[7]  = db1.w; \
                ct_b[8]  = db2.x; ct_b[9]  = db2.y; ct_b[10] = db2.z; ct_b[11] = db2.w; \
                ct_b[12] = db3.x; ct_b[13] = db3.y; ct_b[14] = db3.z; ct_b[15] = db3.w; \
                const ulong a_off = (A_BASE) + ulong((T_IDX) * 4u); \
                const half4 a0 = *reinterpret_cast<device const half4*>(a_ptr0 + a_off); \
                const half4 a1 = *reinterpret_cast<device const half4*>(a_ptr1 + a_off); \
                ct_a[0] = a0.x; ct_a[1] = a0.y; ct_a[2] = a0.z; ct_a[3] = a0.w; \
                ct_a[4] = a1.x; ct_a[5] = a1.y; ct_a[6] = a1.z; ct_a[7] = a1.w; \
                op.run(ct_a, ct_b, acc); \
            }

        uint g = g_start;
        for (; g + 1u < g_end; g += 2u) {
            ushort2 s_pair = ushort2(0u);
            ushort2 b_pair = ushort2(0u);
            if (valid_col_lane) {
                s_pair = *reinterpret_cast<device const packed_ushort2*>(s_lane_ptr + g);
                b_pair = *reinterpret_cast<device const packed_ushort2*>(b_lane_ptr + g);
            }
            const uint sb_a = uint(s_pair.x) | (uint(b_pair.x) << 16u);
            const uint sb_b = uint(s_pair.y) | (uint(b_pair.y) << 16u);
            const ulong w_off_a = ulong(g * 8u);
            const ulong w_off_b = ulong((g + 1u) * 8u);
            const uint2 wa0 = *reinterpret_cast<device const uint2*>(w_ptr[0] + w_off_a);
            const uint2 wa1 = *reinterpret_cast<device const uint2*>(w_ptr[1] + w_off_a);
            const uint2 wa2 = *reinterpret_cast<device const uint2*>(w_ptr[2] + w_off_a);
            const uint2 wa3 = *reinterpret_cast<device const uint2*>(w_ptr[3] + w_off_a);
            const uint2 wb0 = *reinterpret_cast<device const uint2*>(w_ptr[0] + w_off_b);
            const uint2 wb1 = *reinterpret_cast<device const uint2*>(w_ptr[1] + w_off_b);
            const uint2 wb2 = *reinterpret_cast<device const uint2*>(w_ptr[2] + w_off_b);
            const uint2 wb3 = *reinterpret_cast<device const uint2*>(w_ptr[3] + w_off_b);
            {
                const uint sba0 = simd_shuffle(sb_a, ushort(cy));
                const uint sba1 = simd_shuffle(sb_a, ushort(cy + 8u));
                const uint sba2 = simd_shuffle(sb_a, ushort(cy + 16u));
                const uint sba3 = simd_shuffle(sb_a, ushort(cy + 24u));
                const half2 sca0 = half2(half(as_type<float>(sba0 << 16u)));
                const half2 bia0 = half2(half(as_type<float>(sba0 & 0xffff0000u)));
                const half2 sca1 = half2(half(as_type<float>(sba1 << 16u)));
                const half2 bia1 = half2(half(as_type<float>(sba1 & 0xffff0000u)));
                const half2 sca2 = half2(half(as_type<float>(sba2 << 16u)));
                const half2 bia2 = half2(half(as_type<float>(sba2 & 0xffff0000u)));
                const half2 sca3 = half2(half(as_type<float>(sba3 << 16u)));
                const half2 bia3 = half2(half(as_type<float>(sba3 & 0xffff0000u)));
                const ulong a_base = ulong(g * 64u);
                NN_SK_STEP(a_base, 0u, wa0.x & 0xffffu, wa1.x & 0xffffu, wa2.x & 0xffffu, wa3.x & 0xffffu, sca0, bia0, sca1, bia1, sca2, bia2, sca3, bia3)
                NN_SK_STEP(a_base, 1u, wa0.x >> 16u,    wa1.x >> 16u,    wa2.x >> 16u,    wa3.x >> 16u,    sca0, bia0, sca1, bia1, sca2, bia2, sca3, bia3)
                NN_SK_STEP(a_base, 2u, wa0.y & 0xffffu, wa1.y & 0xffffu, wa2.y & 0xffffu, wa3.y & 0xffffu, sca0, bia0, sca1, bia1, sca2, bia2, sca3, bia3)
                NN_SK_STEP(a_base, 3u, wa0.y >> 16u,    wa1.y >> 16u,    wa2.y >> 16u,    wa3.y >> 16u,    sca0, bia0, sca1, bia1, sca2, bia2, sca3, bia3)
            }
            {
                const uint sbb0 = simd_shuffle(sb_b, ushort(cy));
                const uint sbb1 = simd_shuffle(sb_b, ushort(cy + 8u));
                const uint sbb2 = simd_shuffle(sb_b, ushort(cy + 16u));
                const uint sbb3 = simd_shuffle(sb_b, ushort(cy + 24u));
                const half2 scb0 = half2(half(as_type<float>(sbb0 << 16u)));
                const half2 bib0 = half2(half(as_type<float>(sbb0 & 0xffff0000u)));
                const half2 scb1 = half2(half(as_type<float>(sbb1 << 16u)));
                const half2 bib1 = half2(half(as_type<float>(sbb1 & 0xffff0000u)));
                const half2 scb2 = half2(half(as_type<float>(sbb2 << 16u)));
                const half2 bib2 = half2(half(as_type<float>(sbb2 & 0xffff0000u)));
                const half2 scb3 = half2(half(as_type<float>(sbb3 << 16u)));
                const half2 bib3 = half2(half(as_type<float>(sbb3 & 0xffff0000u)));
                const ulong a_base = ulong((g + 1u) * 64u);
                NN_SK_STEP(a_base, 0u, wb0.x & 0xffffu, wb1.x & 0xffffu, wb2.x & 0xffffu, wb3.x & 0xffffu, scb0, bib0, scb1, bib1, scb2, bib2, scb3, bib3)
                NN_SK_STEP(a_base, 1u, wb0.x >> 16u,    wb1.x >> 16u,    wb2.x >> 16u,    wb3.x >> 16u,    scb0, bib0, scb1, bib1, scb2, bib2, scb3, bib3)
                NN_SK_STEP(a_base, 2u, wb0.y & 0xffffu, wb1.y & 0xffffu, wb2.y & 0xffffu, wb3.y & 0xffffu, scb0, bib0, scb1, bib1, scb2, bib2, scb3, bib3)
                NN_SK_STEP(a_base, 3u, wb0.y >> 16u,    wb1.y >> 16u,    wb2.y >> 16u,    wb3.y >> 16u,    scb0, bib0, scb1, bib1, scb2, bib2, scb3, bib3)
            }
        }
        for (; g < g_end; ++g) {
            const ushort s_u16 = valid_col_lane ? s_lane_ptr[g] : ushort(0u);
            const ushort b_u16 = valid_col_lane ? b_lane_ptr[g] : ushort(0u);
            const uint sb = uint(s_u16) | (uint(b_u16) << 16u);
            const uint sb0 = simd_shuffle(sb, ushort(cy));
            const uint sb1 = simd_shuffle(sb, ushort(cy + 8u));
            const uint sb2 = simd_shuffle(sb, ushort(cy + 16u));
            const uint sb3 = simd_shuffle(sb, ushort(cy + 24u));
            const half2 sc0 = half2(half(as_type<float>(sb0 << 16u)));
            const half2 bi0 = half2(half(as_type<float>(sb0 & 0xffff0000u)));
            const half2 sc1 = half2(half(as_type<float>(sb1 << 16u)));
            const half2 bi1 = half2(half(as_type<float>(sb1 & 0xffff0000u)));
            const half2 sc2 = half2(half(as_type<float>(sb2 << 16u)));
            const half2 bi2 = half2(half(as_type<float>(sb2 & 0xffff0000u)));
            const half2 sc3 = half2(half(as_type<float>(sb3 << 16u)));
            const half2 bi3 = half2(half(as_type<float>(sb3 & 0xffff0000u)));
            const ulong w_off = ulong(g * 8u);
            const uint2 wv0 = *reinterpret_cast<device const uint2*>(w_ptr[0] + w_off);
            const uint2 wv1 = *reinterpret_cast<device const uint2*>(w_ptr[1] + w_off);
            const uint2 wv2 = *reinterpret_cast<device const uint2*>(w_ptr[2] + w_off);
            const uint2 wv3 = *reinterpret_cast<device const uint2*>(w_ptr[3] + w_off);
            const ulong a_base = ulong(g * 64u);
            NN_SK_STEP(a_base, 0u, wv0.x & 0xffffu, wv1.x & 0xffffu, wv2.x & 0xffffu, wv3.x & 0xffffu, sc0, bi0, sc1, bi1, sc2, bi2, sc3, bi3)
            NN_SK_STEP(a_base, 1u, wv0.x >> 16u,    wv1.x >> 16u,    wv2.x >> 16u,    wv3.x >> 16u,    sc0, bi0, sc1, bi1, sc2, bi2, sc3, bi3)
            NN_SK_STEP(a_base, 2u, wv0.y & 0xffffu, wv1.y & 0xffffu, wv2.y & 0xffffu, wv3.y & 0xffffu, sc0, bi0, sc1, bi1, sc2, bi2, sc3, bi3)
            NN_SK_STEP(a_base, 3u, wv0.y >> 16u,    wv1.y >> 16u,    wv2.y >> 16u,    wv3.y >> 16u,    sc0, bi0, sc1, bi1, sc2, bi2, sc3, bi3)
        }
        #undef NN_SK_STEP
    }

    const ulong slice_stride = ulong(rows) * ulong(out_features);
    if (splits == 1u) {
        if (active_sg) {
            #pragma unroll
            for (ushort i = 0; i < acc.get_capacity(); ++i) {
                if (!acc.is_valid_element(i)) continue;
                const auto idx = acc.get_multidimensional_index(i);
                const uint r = row_base + uint(idx[1]);
                const uint oc = col_base + uint(idx[0]);
                if (r < rows && oc < out_features) {
                    const ulong o = ulong(r) * ulong(out_features) + ulong(oc);
                    if constexpr (AddResidual) {
                        out[o] += acc[i];
                    } else {
                        out[o] = acc[i];
                    }
                }
            }
        }
        return;
    }

    if (active_sg) {
        #pragma unroll
        for (ushort i = 0; i < acc.get_capacity(); ++i) {
            if (!acc.is_valid_element(i)) continue;
            const auto idx = acc.get_multidimensional_index(i);
            const uint r = row_base + uint(idx[1]);
            const uint oc = col_base + uint(idx[0]);
            if (r < rows && oc < out_features) {
                partials[ulong(split) * slice_stride + ulong(r) * ulong(out_features) + ulong(oc)] = acc[i];
            }
        }
    }

    device atomic_uint* ctr = counters + ulong(tgpig.y) * ulong(grid_size.x) + ulong(tgpig.x);
    if (!nn_q4_splitk_arrive_last(ctr, splits, tid, arrival)) {
        return;
    }

    if (active_sg) {
        #pragma unroll
        for (ushort i = 0; i < acc.get_capacity(); ++i) {
            if (!acc.is_valid_element(i)) continue;
            const auto idx = acc.get_multidimensional_index(i);
            const uint r = row_base + uint(idx[1]);
            const uint oc = col_base + uint(idx[0]);
            if (r < rows && oc < out_features) {
                const ulong o = ulong(r) * ulong(out_features) + ulong(oc);
                float total = 0.0f;
                for (uint s = 0u; s < splits; ++s) {
                    total += (s == split) ? acc[i] : partials[ulong(s) * slice_stride + o];
                }
                if constexpr (AddResidual) {
                    out[o] += total;
                } else {
                    out[o] = total;
                }
            }
        }
    }
    nn_q4_splitk_release(ctr, tid);
}

kernel void q4_matmul_tensor_m32_splitk(device const half* x [[buffer(0)]],
                                        device const uint* packed [[buffer(1)]],
                                        device const ushort* scales [[buffer(2)]],
                                        device const ushort* biases [[buffer(3)]],
                                        device float* out [[buffer(4)]],
                                        constant uint4& dims [[buffer(5)]],
                                        device coherent(device) float* partials [[buffer(6)]],
                                        device atomic_uint* counters [[buffer(7)]],
                                        uint3 tgpig [[threadgroup_position_in_grid]],
                                        uint3 grid_size [[threadgroups_per_grid]],
                                        uint tid [[thread_index_in_threadgroup]],
                                        ushort lane [[thread_index_in_simdgroup]],
                                        ushort sg [[simdgroup_index_in_threadgroup]],
                                        ushort3 tgp [[threads_per_threadgroup]]) {
    threadgroup uint arrival;
    q4_matmul_tensor_m32_splitk_impl<false>(x, packed, scales, biases, out, partials, counters, dims, tgpig, grid_size, tid, lane, sg, tgp.x, &arrival);
}

kernel void q4_matmul_tensor_residual_m32_splitk(device const half* x [[buffer(0)]],
                                                 device const uint* packed [[buffer(1)]],
                                                 device const ushort* scales [[buffer(2)]],
                                                 device const ushort* biases [[buffer(3)]],
                                                 device float* out [[buffer(4)]],
                                                 constant uint4& dims [[buffer(5)]],
                                                 device coherent(device) float* partials [[buffer(6)]],
                                                 device atomic_uint* counters [[buffer(7)]],
                                                 uint3 tgpig [[threadgroup_position_in_grid]],
                                                 uint3 grid_size [[threadgroups_per_grid]],
                                                 uint tid [[thread_index_in_threadgroup]],
                                                 ushort lane [[thread_index_in_simdgroup]],
                                                 ushort sg [[simdgroup_index_in_threadgroup]],
                                                 ushort3 tgp [[threads_per_threadgroup]]) {
    threadgroup uint arrival;
    q4_matmul_tensor_m32_splitk_impl<true>(x, packed, scales, biases, out, partials, counters, dims, tgpig, grid_size, tid, lane, sg, tgp.x, &arrival);
}

// ---------------------------------------------------------------------------
// Single-buffered 8 KiB swizzled prefill (`BM=128`) & medium-M staged (`M=49..128`)
// Apple10 Q4G64 TensorOps kernels with fused epilogues
// ---------------------------------------------------------------------------
//
// Epilogue codes:
//   0 = F32 store (`out[o] = v`)
//   1 = BF16 store (`out[o] = bfloat(v)`)
//   2 = FP32 in-place residual (`out[o] += v`)
//   3 = Up * SiLU(gate_bf16) -> padded FP16 activation (`out_half[o] = half(clamp(silu(gate) * v))`)

/// Single-buffered `8 KiB` (`64 x 64` half) swizzled Q4G64 prefill kernel (`BM = 4 * SG_ROWS, BN=64, BK=64`).
/// Preserves full Apple10 threadgroup residency (`8 KiB`), uses `BK=64` to match Q4G64 group width
/// (peak `56-59 TF` on M5 Max; double-buffered `KS=32` regressed `-17%..-25%` due to halved K-depth),
/// uses 2D tile swizzle (`WALK=8`), vectorized `out_ct`/`res_ct` cooperative stores, and runs
/// per-simdgroup `execution_simdgroups<1>` (`4` SGs x `SG_ROWS`) so tail SGs past `rows` skip MMA.
template <uint SG_ROWS, uint Ep, typename OutT>
inline void q4_f16_prefill_impl(device const half* x,
                                device const uint* packed,
                                device const ushort* scales,
                                device const ushort* biases,
                                device OutT* out,
                                device const bfloat* aux_gate,
                                constant uint4& dims,
                                threadgroup half* wgt,
                                uint3 grid,
                                uint3 grid_size,
                                uint tid,
                                ushort sg) {
    constexpr uint BM = 4u * SG_ROWS;
    constexpr uint BN = 64u;
    constexpr uint BK = 64u;

    const uint rows = dims.x;
    const uint out_features = dims.y;
    const uint in_features = dims.z;
    const uint weight_in = (dims.w == 0u) ? in_features : dims.w;
    const uint words_per_row = weight_in >> 3u;
    const uint groups_per_row = weight_in >> 6u;
    const uint k_groups = in_features >> 6u;

    const uint2 swiz = nn_q4_swizzle_tile<8u>(grid.x, grid.y, grid_size.x, grid_size.y);
    const uint col_base = swiz.x * BN;
    const uint row_base = swiz.y * BM;
    if (row_base >= rows || col_base >= out_features) {
        return;
    }

    const uint sg_row_base = row_base + uint(sg) * SG_ROWS;
    const bool owns_rows = sg_row_base < rows;
    const uint safe_sg_row_base = owns_rows ? sg_row_base : 0u;

    constexpr auto desc = matmul2d_descriptor(
        static_cast<int>(SG_ROWS),
        static_cast<int>(BN),
        static_cast<int>(BK),
        false,
        true,
        false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<1>> op;

    device half* x_sg = const_cast<device half*>(x) + ulong(safe_sg_row_base) * ulong(in_features);
    auto a_full = tensor(x_sg,
                         dextents<int32_t, 2>((int)in_features, (int)SG_ROWS),
                         array<int, 2>({1, (int)in_features}));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> bt(
        wgt, dextents<int32_t, 2>((int)BK, (int)BN), array<int, 2>({1, (int)BK}));
    auto b0 = bt.slice<BK, BN>(0, 0);
    auto a0 = a_full.template slice<BK, SG_ROWS>(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
    #pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
        acc[i] = 0.0f;
    }

    const uint c = tid >> 1u;
    const uint sub = tid & 1u;
    const uint col = col_base + c;
    const bool valid_col = (col < out_features);
    const ulong col_safe = ulong(valid_col ? col : (out_features - 1u));
    device const uint* w_base = packed + col_safe * ulong(words_per_row) + ulong(sub * 4u);
    device const ushort* s_base = scales + col_safe * ulong(groups_per_row);
    device const ushort* b_base = biases + col_safe * ulong(groups_per_row);
    threadgroup half* row_dst = wgt + c * BK + sub * 32u;

    for (uint g = 0u; g < k_groups; ++g) {
        if (valid_col) {
            const half scale = half(nn_tensor_bf16_to_f32(s_base[g]));
            const half bias = half(nn_tensor_bf16_to_f32(b_base[g]));
            const uint4 qw = *reinterpret_cast<device const uint4*>(w_base + ulong(g << 3u));
            nn_tensor_dequant8_h2(qw.x, scale, bias, row_dst + 0u);
            nn_tensor_dequant8_h2(qw.y, scale, bias, row_dst + 8u);
            nn_tensor_dequant8_h2(qw.z, scale, bias, row_dst + 16u);
            nn_tensor_dequant8_h2(qw.w, scale, bias, row_dst + 24u);
        } else {
            threadgroup half4* z = reinterpret_cast<threadgroup half4*>(row_dst);
            #pragma unroll
            for (uint e = 0u; e < 8u; ++e) {
                z[e] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (owns_rows) {
            auto a_slice = a_full.template slice<BK, SG_ROWS>((int)(g * BK), 0);
            op.run(a_slice, b0, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if constexpr (Ep == 3u) {
        const uint padded_rows = ((rows + BM - 1u) / BM) * BM;
        if (!owns_rows) {
            const uint lane = tid & 31u;
            for (uint r = sg_row_base; r < min(sg_row_base + SG_ROWS, padded_rows); ++r) {
                for (uint dc = lane; dc < BN; dc += 32u) {
                    const uint oc = col_base + dc;
                    if (oc < out_features) {
                        out[ulong(r) * ulong(out_features) + ulong(oc)] = OutT(0.0h);
                    }
                }
            }
            return;
        }
        #pragma unroll
        for (ushort i = 0; i < acc.get_capacity(); ++i) {
            if (!acc.is_valid_element(i)) continue;
            const auto idx = acc.get_multidimensional_index(i);
            const uint r = sg_row_base + uint(idx[1]);
            const uint oc = col_base + uint(idx[0]);
            if (oc >= out_features) continue;
            const ulong o = ulong(r) * ulong(out_features) + ulong(oc);
            if (r < rows) {
                out[o] = nn_q4_epilogue_up_swiglu(acc[i], aux_gate[o]);
            } else if (r < padded_rows) {
                out[o] = OutT(0.0h);
            }
        }
        return;
    }

    if (!owns_rows) {
        return;
    }

    const uint tile_rows = min(SG_ROWS, rows - sg_row_base);
    const uint tile_cols = min(BN, out_features - col_base);
    if constexpr (Ep == 0u) {
        auto tile = tensor(out + ulong(sg_row_base) * ulong(out_features) + ulong(col_base),
                           dextents<int32_t, 2>((int)tile_cols, (int)tile_rows),
                           array<int, 2>({1, (int)out_features}));
        acc.store(tile);
    } else if constexpr (Ep == 1u) {
        auto tile = tensor(out + ulong(sg_row_base) * ulong(out_features) + ulong(col_base),
                           dextents<int32_t, 2>((int)tile_cols, (int)tile_rows),
                           array<int, 2>({1, (int)out_features}));
        auto out_ct = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), OutT>();
        #pragma unroll
        for (ushort i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                out_ct[i] = OutT(acc[i]);
            }
        }
        out_ct.store(tile);
    } else if constexpr (Ep == 2u) {
        if (tile_rows == SG_ROWS && tile_cols == BN) {
            auto tile = tensor(out + ulong(sg_row_base) * ulong(out_features) + ulong(col_base),
                               dextents<int32_t, 2>((int)BN, (int)SG_ROWS),
                               array<int, 2>({1, (int)out_features}));
            auto res_ct = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
            res_ct.load(tile);
            #pragma unroll
            for (ushort i = 0; i < acc.get_capacity(); ++i) {
                if (acc.is_valid_element(i)) {
                    res_ct[i] += acc[i];
                }
            }
            res_ct.store(tile);
        } else {
            #pragma unroll
            for (ushort i = 0; i < acc.get_capacity(); ++i) {
                if (!acc.is_valid_element(i)) continue;
                const auto idx = acc.get_multidimensional_index(i);
                const uint r = sg_row_base + uint(idx[1]);
                const uint oc = col_base + uint(idx[0]);
                if (r < rows && oc < out_features) {
                    out[ulong(r) * ulong(out_features) + ulong(oc)] += acc[i];
                }
            }
        }
    }
}

template <uint Ep, typename OutT>
inline void q4_f16_prefill_m128_impl(device const half* x,
                                     device const uint* packed,
                                     device const ushort* scales,
                                     device const ushort* biases,
                                     device OutT* out,
                                     device const bfloat* aux_gate,
                                     constant uint4& dims,
                                     threadgroup half* wgt,
                                     uint3 grid,
                                     uint3 grid_size,
                                     uint tid,
                                     ushort sg) {
    q4_f16_prefill_impl<32u, Ep, OutT>(x, packed, scales, biases, out, aux_gate, dims, wgt, grid, grid_size, tid, sg);
}

kernel void q4_f16_prefill_m128(device const half* x [[buffer(0)]],
                                device const uint* packed [[buffer(1)]],
                                device const ushort* scales [[buffer(2)]],
                                device const ushort* biases [[buffer(3)]],
                                device float* out [[buffer(4)]],
                                constant uint4& dims [[buffer(5)]],
                                uint3 grid [[threadgroup_position_in_grid]],
                                uint3 grid_size [[threadgroups_per_grid]],
                                uint tid [[thread_index_in_threadgroup]],
                                ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half wgt[64u * 64u];
    q4_f16_prefill_m128_impl<0u, float>(x, packed, scales, biases, out, nullptr, dims, wgt, grid, grid_size, tid, sg);
}

kernel void q4_f16_prefill_bf16_m128(device const half* x [[buffer(0)]],
                                     device const uint* packed [[buffer(1)]],
                                     device const ushort* scales [[buffer(2)]],
                                     device const ushort* biases [[buffer(3)]],
                                     device bfloat* out [[buffer(4)]],
                                     constant uint4& dims [[buffer(5)]],
                                     uint3 grid [[threadgroup_position_in_grid]],
                                     uint3 grid_size [[threadgroups_per_grid]],
                                     uint tid [[thread_index_in_threadgroup]],
                                     ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half wgt[64u * 64u];
    q4_f16_prefill_m128_impl<1u, bfloat>(x, packed, scales, biases, out, nullptr, dims, wgt, grid, grid_size, tid, sg);
}

kernel void q4_f16_prefill_residual_m128(device const half* x [[buffer(0)]],
                                         device const uint* packed [[buffer(1)]],
                                         device const ushort* scales [[buffer(2)]],
                                         device const ushort* biases [[buffer(3)]],
                                         device float* out [[buffer(4)]],
                                         constant uint4& dims [[buffer(5)]],
                                         uint3 grid [[threadgroup_position_in_grid]],
                                         uint3 grid_size [[threadgroups_per_grid]],
                                         uint tid [[thread_index_in_threadgroup]],
                                         ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half wgt[64u * 64u];
    q4_f16_prefill_m128_impl<2u, float>(x, packed, scales, biases, out, nullptr, dims, wgt, grid, grid_size, tid, sg);
}

kernel void q4_f16_prefill_up_swiglu_m128(device const half* x [[buffer(0)]],
                                          device const uint* packed [[buffer(1)]],
                                          device const ushort* scales [[buffer(2)]],
                                          device const ushort* biases [[buffer(3)]],
                                          device half* out [[buffer(4)]],
                                          constant uint4& dims [[buffer(5)]],
                                          device const bfloat* aux_gate [[buffer(6)]],
                                          uint3 grid [[threadgroup_position_in_grid]],
                                          uint3 grid_size [[threadgroups_per_grid]],
                                          uint tid [[thread_index_in_threadgroup]],
                                          ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half wgt[64u * 64u];
    q4_f16_prefill_m128_impl<3u, half>(x, packed, scales, biases, out, aux_gate, dims, wgt, grid, grid_size, tid, sg);
}

/// Independent per-simdgroup double-buffered staged Q4G64 Metal 4 kernel (`BN=64 = 2 SGs x 32 cols`, `KS=32`, `8 KiB/TG`).
/// Zero cross-simdgroup barriers (`simdgroup_barrier` only). Serves `33 <= M <= 128` (`1` or `2` row groups of `m48`/`m64`).
template <ushort Rows, uint Ep, typename OutT>
inline void q4_f16_staged_impl(device const half* x,
                               device const uint* packed,
                               device const ushort* scales,
                               device const ushort* biases,
                               device OutT* out,
                               device const bfloat* aux_gate,
                               constant uint4& dims,
                               threadgroup half* stage,
                               uint3 grid,
                               ushort lane,
                               ushort sg) {
    constexpr uint SG_COLS = 32u;
    constexpr uint BN = 64u;
    constexpr uint KS = 32u;
    constexpr uint STAGE_PER_SG = 2u * SG_COLS * KS;

    const uint rows = dims.x;
    const uint out_features = dims.y;
    const uint in_features = dims.z;
    const uint weight_in = (dims.w == 0u) ? in_features : dims.w;
    const uint words_per_row = weight_in >> 3u;
    const uint groups_per_row = weight_in >> 6u;
    const uint total_steps = in_features / KS;

    const uint row_base = grid.y * uint(Rows);
    const uint col_base = grid.x * BN + uint(sg) * SG_COLS;
    if (row_base >= rows || col_base >= out_features) {
        return;
    }

    threadgroup half* my_stage = stage + uint(sg) * STAGE_PER_SG;
    constexpr auto desc = matmul2d_descriptor(
        static_cast<int>(Rows),
        static_cast<int>(SG_COLS),
        static_cast<int>(KS),
        false,
        true,
        false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<1>> op;

    device half* x_tile = const_cast<device half*>(x) + ulong(row_base) * ulong(in_features);
    auto a_full = tensor(x_tile,
                         dextents<int32_t, 2>((int)in_features, (int)Rows),
                         array<int, 2>({1, (int)in_features}));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> bt0(
        my_stage, dextents<int32_t, 2>((int)KS, (int)SG_COLS), array<int, 2>({1, (int)KS}));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> bt1(
        my_stage + SG_COLS * KS, dextents<int32_t, 2>((int)KS, (int)SG_COLS), array<int, 2>({1, (int)KS}));
    auto b0 = bt0.slice<KS, SG_COLS>(0, 0);
    auto b1 = bt1.slice<KS, SG_COLS>(0, 0);
    auto a0 = a_full.template slice<KS, Rows>(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
    #pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
        acc[i] = 0.0f;
    }

    const uint col = col_base + uint(lane);
    const bool valid_col = (col < out_features);
    const ulong col_safe = ulong(valid_col ? col : (out_features - 1u));
    device const uint* w_col = packed + col_safe * ulong(words_per_row);
    device const ushort* s_col = scales + col_safe * ulong(groups_per_row);
    device const ushort* b_col = biases + col_safe * ulong(groups_per_row);

    uint4 qw = uint4(0u);
    half scale = half(0.0h);
    half bias = half(0.0h);
    if (total_steps > 0u && valid_col) {
        qw = *reinterpret_cast<device const uint4*>(w_col);
        scale = half(nn_tensor_bf16_to_f32(s_col[0]));
        bias = half(nn_tensor_bf16_to_f32(b_col[0]));
    }
    for (uint step = 0u; step < total_steps; ++step) {
        const uint buf = step & 1u;
        threadgroup half* row_dst = my_stage + buf * (SG_COLS * KS) + uint(lane) * KS;
        if (valid_col) {
            nn_tensor_dequant8_h2(qw.x, scale, bias, row_dst + 0u);
            nn_tensor_dequant8_h2(qw.y, scale, bias, row_dst + 8u);
            nn_tensor_dequant8_h2(qw.z, scale, bias, row_dst + 16u);
            nn_tensor_dequant8_h2(qw.w, scale, bias, row_dst + 24u);
        } else {
            threadgroup half4* z = reinterpret_cast<threadgroup half4*>(row_dst);
            #pragma unroll
            for (uint e = 0u; e < 8u; ++e) {
                z[e] = half4(0.0h);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        if (step + 1u < total_steps && valid_col) {
            const uint ns = step + 1u;
            qw = *reinterpret_cast<device const uint4*>(w_col + ulong(ns << 2u));
            if ((ns & 1u) == 0u) {
                const uint ng = ns >> 1u;
                scale = half(nn_tensor_bf16_to_f32(s_col[ng]));
                bias = half(nn_tensor_bf16_to_f32(b_col[ng]));
            }
        }

        auto a_slice = a_full.template slice<KS, Rows>((int)(step * KS), 0);
        if (buf != 0u) {
            op.run(a_slice, b1, acc);
        } else {
            op.run(a_slice, b0, acc);
        }
    }

    if constexpr (Ep == 0u) {
        const uint tile_rows = min(uint(Rows), rows - row_base);
        const uint tile_cols = min(SG_COLS, out_features - col_base);
        auto tile = tensor(out + ulong(row_base) * ulong(out_features) + ulong(col_base),
                           dextents<int32_t, 2>((int)tile_cols, (int)tile_rows),
                           array<int, 2>({1, (int)out_features}));
        acc.store(tile);
    } else if constexpr (Ep == 1u) {
        #pragma unroll
        for (ushort i = 0; i < acc.get_capacity(); ++i) {
            if (!acc.is_valid_element(i)) continue;
            const auto idx = acc.get_multidimensional_index(i);
            const uint r = row_base + uint(idx[1]);
            const uint oc = col_base + uint(idx[0]);
            if (r < rows && oc < out_features) {
                out[ulong(r) * ulong(out_features) + ulong(oc)] = OutT(acc[i]);
            }
        }
    } else if constexpr (Ep == 2u) {
        const uint tile_rows = min(uint(Rows), rows - row_base);
        const uint tile_cols = min(SG_COLS, out_features - col_base);
        auto tile = tensor(out + ulong(row_base) * ulong(out_features) + ulong(col_base),
                           dextents<int32_t, 2>((int)tile_cols, (int)tile_rows),
                           array<int, 2>({1, (int)out_features}));
        auto res_ct = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
        res_ct.load(tile);
        #pragma unroll
        for (ushort i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                res_ct[i] += acc[i];
            }
        }
        res_ct.store(tile);
    } else if constexpr (Ep == 3u) {
        const uint tile_rows = min(uint(Rows), rows - row_base);
        const uint tile_cols = min(SG_COLS, out_features - col_base);
        auto gate_src = tensor(const_cast<device bfloat*>(aux_gate) + ulong(row_base) * ulong(out_features) + ulong(col_base),
                               dextents<int32_t, 2>((int)tile_cols, (int)tile_rows),
                               array<int, 2>({1, (int)out_features}));
        auto tile = tensor(out + ulong(row_base) * ulong(out_features) + ulong(col_base),
                           dextents<int32_t, 2>((int)tile_cols, (int)tile_rows),
                           array<int, 2>({1, (int)out_features}));
        auto gate_ct = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), bfloat>();
        auto out_ct = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), OutT>();
        gate_ct.load(gate_src);
        #pragma unroll
        for (ushort i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                out_ct[i] = nn_q4_epilogue_up_swiglu(acc[i], gate_ct[i]);
            }
        }
        out_ct.store(tile);
        const uint padded_rows = (rows <= 64u) ? 64u : (((rows + 127u) / 128u) * 128u);
        if (row_base + uint(Rows) > rows && row_base + tile_rows < padded_rows) {
            const uint oc = col_base + uint(lane);
            if (oc < out_features) {
                for (uint r = row_base + tile_rows; r < min(row_base + uint(Rows), padded_rows); ++r) {
                    out[ulong(r) * ulong(out_features) + ulong(oc)] = OutT(0.0h);
                }
            }
        }
    }
}

#define Q4_F16_STAGED_KERNEL(NAME, ROWS, EP, OUT_T) \
kernel void NAME(device const half* x [[buffer(0)]], \
                 device const uint* packed [[buffer(1)]], \
                 device const ushort* scales [[buffer(2)]], \
                 device const ushort* biases [[buffer(3)]], \
                 device OUT_T* out [[buffer(4)]], \
                 constant uint4& dims [[buffer(5)]], \
                 uint3 grid [[threadgroup_position_in_grid]], \
                 ushort lane [[thread_index_in_simdgroup]], \
                 ushort sg [[simdgroup_index_in_threadgroup]]) { \
    threadgroup half stage[2u * 2u * 32u * 32u]; \
    q4_f16_staged_impl<(ROWS), (EP), OUT_T>(x, packed, scales, biases, out, nullptr, dims, stage, grid, lane, sg); \
}

#define Q4_F16_STAGED_UP_SWIGLU_KERNEL(NAME, ROWS) \
kernel void NAME(device const half* x [[buffer(0)]], \
                 device const uint* packed [[buffer(1)]], \
                 device const ushort* scales [[buffer(2)]], \
                 device const ushort* biases [[buffer(3)]], \
                 device half* out [[buffer(4)]], \
                 constant uint4& dims [[buffer(5)]], \
                 device const bfloat* aux_gate [[buffer(6)]], \
                 uint3 grid [[threadgroup_position_in_grid]], \
                 ushort lane [[thread_index_in_simdgroup]], \
                 ushort sg [[simdgroup_index_in_threadgroup]]) { \
    threadgroup half stage[2u * 2u * 32u * 32u]; \
    q4_f16_staged_impl<(ROWS), 3u, half>(x, packed, scales, biases, out, aux_gate, dims, stage, grid, lane, sg); \
}

Q4_F16_STAGED_KERNEL(q4_f16_staged_m48, 48u, 0u, float)
Q4_F16_STAGED_KERNEL(q4_f16_staged_m64, 64u, 0u, float)
Q4_F16_STAGED_KERNEL(q4_f16_staged_bf16_m48, 48u, 1u, bfloat)
Q4_F16_STAGED_KERNEL(q4_f16_staged_bf16_m64, 64u, 1u, bfloat)
Q4_F16_STAGED_KERNEL(q4_f16_staged_residual_m48, 48u, 2u, float)
Q4_F16_STAGED_KERNEL(q4_f16_staged_residual_m64, 64u, 2u, float)
Q4_F16_STAGED_UP_SWIGLU_KERNEL(q4_f16_staged_up_swiglu_m48, 48u)
Q4_F16_STAGED_UP_SWIGLU_KERNEL(q4_f16_staged_up_swiglu_m64, 64u)

#undef Q4_F16_STAGED_UP_SWIGLU_KERNEL
#undef Q4_F16_STAGED_KERNEL

// ---------------------------------------------------------------------------
// Metal 4 TensorOps Causal Paged BF16 Prefill Attention (Apple10+)
// ---------------------------------------------------------------------------
//
// Reads BF16 K and V directly from physical 32-token pages in `pool` via
// strided 2D device tensors (zero K/V threadgroup staging!). Only Q (`BQ x D`),
// scores (`BQ x 32`), and probabilities (`BQ x 32`) sit in TG SRAM:
//   BQ=16, D=256: 8 + 2 + 1 + 0.125 = 11.125 KiB TG SRAM
//   BQ=32, D=256: 16 + 4 + 2 + 0.25 = 22.25 KiB TG SRAM

struct PrefillTensorPagedAttnParams {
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

template <ushort BQ, ushort D>
kernel void attention_prefill_tensor_paged_bf16_impl(
    device const float* q [[buffer(0)]],
    device const uchar* pool [[buffer(1)]],
    device const uint* page_table [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant PrefillTensorPagedAttnParams& p [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    static_assert(BQ == 16u || BQ == 32u, "BQ must be 16 or 32");
    static_assert(D == 128u || D == 256u, "D must be 128 or 256");
    constexpr ushort BN = 32u;
    constexpr ushort HALF_D = 128u;
    constexpr uint THREADS = 128u;
    constexpr ushort LANES_PER_ROW = THREADS / BQ; // 8 for BQ=16, 4 for BQ=32
    constexpr ushort RUNS = BN / (LANES_PER_ROW * 4u); // 1 for BQ=16, 2 for BQ=32

    const uint num_q_blocks = (p.tokens + uint(BQ) - 1u) / uint(BQ);
    if (group.x >= p.qheads || group.y >= num_q_blocks || p.page_size < uint(BN) || (p.page_size % uint(BN)) != 0u) {
        return;
    }

    // Longest causal query blocks first to minimize wave-tail stragglers.
    const uint q_start = (num_q_blocks - 1u - group.y) * uint(BQ);
    const uint q_head = group.x;
    const uint kv_head = q_head / (p.qheads / p.kheads);
    const uint k_end = p.offset + min(q_start + uint(BQ), p.tokens);

    alignas(16) threadgroup bfloat q_stage[BQ * D];
    alignas(16) threadgroup float score_storage[BQ * BN];
    alignas(16) threadgroup bfloat probs[BQ * BN];
    threadgroup float row_sum[BQ];
    threadgroup float prev_scale[BQ];

    // Cooperatively load Q[q_start..q_start+BQ, 0..D] FP32 -> BF16 into TG SRAM.
    const uint total_q_vecs = (uint(BQ) * uint(D)) >> 2u;
    for (uint vi = tid; vi < total_q_vecs; vi += THREADS) {
        const uint r = (vi << 2u) / uint(D);
        const uint c = (vi << 2u) % uint(D);
        const uint qi = q_start + r;
        bfloat4 qv = bfloat4(bfloat(0.0f));
        if (qi < p.tokens) {
            device const float* qr = q + (ulong(qi) * ulong(p.qheads) + ulong(q_head)) * ulong(D) + ulong(c);
            qv = bfloat4(*reinterpret_cast<device const float4*>(qr));
        }
        *reinterpret_cast<threadgroup bfloat4*>(q_stage + r * uint(D) + c) = qv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto qk_set_desc = matmul2d_descriptor(
        static_cast<int>(BQ), static_cast<int>(BN), static_cast<int>(HALF_D),
        false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto qk_acc_desc = matmul2d_descriptor(
        static_cast<int>(BQ), static_cast<int>(BN), static_cast<int>(HALF_D),
        false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto pv_desc = matmul2d_descriptor(
        static_cast<int>(BQ), static_cast<int>(HALF_D), static_cast<int>(BN),
        false, false, false, matmul2d_descriptor::mode::multiply_accumulate);

    matmul2d<qk_set_desc, execution_simdgroups<4>> qk_set;
    matmul2d<qk_acc_desc, execution_simdgroups<4>> qk_acc;
    matmul2d<pv_desc, execution_simdgroups<4>> pv;

    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> qt_full(
        q_stage, dextents<int32_t, 2>((int)D, (int)BQ), array<int, 2>({1, (int)D}));
    auto q_lo = qt_full.template slice<HALF_D, BQ>(0, 0);
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> st_full(
        score_storage, dextents<int32_t, 2>((int)BN, (int)BQ), array<int, 2>({1, (int)BN}));
    auto s0 = st_full.template slice<BN, BQ>(0, 0);
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> pt_full(
        probs, dextents<int32_t, 2>((int)BN, (int)BQ), array<int, 2>({1, (int)BN}));
    auto p0 = pt_full.template slice<BN, BQ>(0, 0);

    const int kv_stride_elems = int(p.kheads * uint(D));
    device bfloat* dummy_kv = const_cast<device bfloat*>(reinterpret_cast<device const bfloat*>(pool));
    auto k_dummy_t = tensor(dummy_kv, dextents<int32_t, 2>((int)HALF_D, (int)BN), array<int, 2>({1, kv_stride_elems}));
    auto k_dummy0 = k_dummy_t.template slice<HALF_D, BN>(0, 0);
    auto v_dummy_t = tensor(dummy_kv, dextents<int32_t, 2>((int)HALF_D, (int)BN), array<int, 2>({1, kv_stride_elems}));
    auto v_dummy0 = v_dummy_t.template slice<HALF_D, BN>(0, 0);

    auto scores = qk_set.template get_destination_cooperative_tensor<decltype(q_lo), decltype(k_dummy0), float>();
    auto running0 = pv.template get_destination_cooperative_tensor<decltype(p0), decltype(v_dummy0), float>();
    auto running1 = pv.template get_destination_cooperative_tensor<decltype(p0), decltype(v_dummy0), float>();
    #pragma unroll
    for (ushort i = 0; i < running0.get_capacity(); ++i) {
        if (running0.is_valid_element(i)) {
            running0[i] = 0.0f;
            if constexpr (D == 256u) {
                running1[i] = 0.0f;
            }
        }
    }

    const ushort row = ushort(tid / uint(LANES_PER_ROW));
    const ushort part = ushort(tid % uint(LANES_PER_ROW));
    const uint qi = q_start + uint(row);
    const uint q_causal_max = p.offset + qi;
    const float scale_log2 = p.scale * 1.4426950408889634f;
    float running_max = -INFINITY;
    float running_sum = 0.0f;

    threadgroup const float4* row_scores =
        reinterpret_cast<threadgroup const float4*>(score_storage + uint(row) * uint(BN));
    threadgroup bfloat4* row_probs =
        reinterpret_cast<threadgroup bfloat4*>(probs + uint(row) * uint(BN));

    for (uint kt = 0u; kt < k_end; kt += uint(BN)) {
        const uint phys = page_table[kt / p.page_size];
        const uint in_page0 = kt % p.page_size;
        const ulong slot_base = ulong(phys) * p.slot_bytes;
        const ulong head_off = ulong(in_page0 * p.kheads + kv_head) * ulong(D) * 2ul;
        device bfloat* k_ptr = const_cast<device bfloat*>(
            reinterpret_cast<device const bfloat*>(pool + slot_base + ulong(p.k_offset) + head_off));

        auto kt0 = tensor(k_ptr, dextents<int32_t, 2>((int)HALF_D, (int)BN), array<int, 2>({1, kv_stride_elems}));
        auto k0 = kt0.template slice<HALF_D, BN>(0, 0);
        qk_set.run(q_lo, k0, scores);
        if constexpr (D == 256u) {
            auto q_hi = qt_full.template slice<HALF_D, BQ>((int)HALF_D, 0);
            auto kt1 = tensor(k_ptr + HALF_D, dextents<int32_t, 2>((int)HALF_D, (int)BN), array<int, 2>({1, kv_stride_elems}));
            auto k1 = kt1.template slice<HALF_D, BN>(0, 0);
            qk_acc.run(q_hi, k1, scores);
        }
        scores.store(s0);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float logits[RUNS * 4u];
        float tile_max = -INFINITY;
        const bool all_visible = (kt + uint(BN) - 1u <= p.offset + q_start) && (kt + uint(BN) <= k_end) && (qi < p.tokens);
        if (all_visible) {
            #pragma unroll
            for (ushort r = 0u; r < RUNS; ++r) {
                const float4 sc = row_scores[r * LANES_PER_ROW + part] * scale_log2;
                logits[r * 4u + 0u] = sc.x;
                logits[r * 4u + 1u] = sc.y;
                logits[r * 4u + 2u] = sc.z;
                logits[r * 4u + 3u] = sc.w;
                tile_max = max(tile_max, max(max(sc.x, sc.y), max(sc.z, sc.w)));
            }
        } else {
            #pragma unroll
            for (ushort r = 0u; r < RUNS; ++r) {
                const ushort run = r * LANES_PER_ROW + part;
                const float4 sc = row_scores[run] * scale_log2;
                const uint k0_idx = kt + uint(run) * 4u;
                #pragma unroll
                for (ushort j = 0u; j < 4u; ++j) {
                    const uint key = k0_idx + uint(j);
                    const float val = (qi < p.tokens && key <= q_causal_max && key < k_end) ? sc[j] : -INFINITY;
                    logits[r * 4u + j] = val;
                    tile_max = max(tile_max, val);
                }
            }
        }
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, 1));
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, 2));
        if constexpr (LANES_PER_ROW == 8u) {
            tile_max = max(tile_max, simd_shuffle_xor(tile_max, 4));
        }

        const float next_max = max(running_max, tile_max);
        const float safe_max = isfinite(next_max) ? next_max : 0.0f;
        const float rescale = (running_max == -INFINITY || !isfinite(next_max))
            ? 0.0f
            : fast::exp2(running_max - safe_max);
        float tile_sum = 0.0f;
        #pragma unroll
        for (ushort r = 0u; r < RUNS; ++r) {
            float4 exps;
            exps.x = (logits[r * 4u + 0u] == -INFINITY) ? 0.0f : fast::exp2(logits[r * 4u + 0u] - safe_max);
            exps.y = (logits[r * 4u + 1u] == -INFINITY) ? 0.0f : fast::exp2(logits[r * 4u + 1u] - safe_max);
            exps.z = (logits[r * 4u + 2u] == -INFINITY) ? 0.0f : fast::exp2(logits[r * 4u + 2u] - safe_max);
            exps.w = (logits[r * 4u + 3u] == -INFINITY) ? 0.0f : fast::exp2(logits[r * 4u + 3u] - safe_max);
            tile_sum += (exps.x + exps.y) + (exps.z + exps.w);
            row_probs[r * LANES_PER_ROW + part] = bfloat4(exps);
        }
        tile_sum += simd_shuffle_xor(tile_sum, 1);
        tile_sum += simd_shuffle_xor(tile_sum, 2);
        if constexpr (LANES_PER_ROW == 8u) {
            tile_sum += simd_shuffle_xor(tile_sum, 4);
        }
        running_sum = running_sum * rescale + tile_sum;
        running_max = next_max;
        if (part == 0u) {
            prev_scale[row] = rescale;
            row_sum[row] = running_sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (ushort i = 0; i < running0.get_capacity(); ++i) {
            if (!running0.is_valid_element(i)) continue;
            const auto idx = running0.get_multidimensional_index(i);
            const float sc = prev_scale[idx[1]];
            running0[i] *= sc;
            if constexpr (D == 256u) {
                running1[i] *= sc;
            }
        }

        device bfloat* v_ptr = const_cast<device bfloat*>(
            reinterpret_cast<device const bfloat*>(pool + slot_base + ulong(p.v_offset) + head_off));
        auto vt0 = tensor(v_ptr, dextents<int32_t, 2>((int)HALF_D, (int)BN), array<int, 2>({1, kv_stride_elems}));
        auto v0 = vt0.template slice<HALF_D, BN>(0, 0);
        pv.run(p0, v0, running0);
        if constexpr (D == 256u) {
            auto vt1 = tensor(v_ptr + HALF_D, dextents<int32_t, 2>((int)HALF_D, (int)BN), array<int, 2>({1, kv_stride_elems}));
            auto v1 = vt1.template slice<HALF_D, BN>(0, 0);
            pv.run(p0, v1, running1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const ulong out_row_stride = ulong(p.qheads) * ulong(D);
    const ulong out_head_off = ulong(q_head) * ulong(D);
    #pragma unroll
    for (ushort i = 0; i < running0.get_capacity(); ++i) {
        if (!running0.is_valid_element(i)) continue;
        const auto idx = running0.get_multidimensional_index(i);
        const uint r = uint(idx[1]);
        const uint qi_o = q_start + r;
        if (qi_o >= p.tokens) continue;
        const float denom = row_sum[r];
        const float inv_l = (denom > 0.0f && isfinite(denom)) ? (1.0f / denom) : 0.0f;
        const uint d = uint(idx[0]);
        out[ulong(qi_o) * out_row_stride + out_head_off + ulong(d)] = running0[i] * inv_l;
        if constexpr (D == 256u) {
            out[ulong(qi_o) * out_row_stride + out_head_off + ulong(HALF_D + d)] = running1[i] * inv_l;
        }
    }
}

using AttnPrefillTensorPagedFn = void(device const float*, device const uchar*, device const uint*,
                                      device float*, constant PrefillTensorPagedAttnParams&,
                                      uint2, uint);
template [[host_name("attention_prefill_tensor_paged_bf16_d128_bq16")]]
kernel AttnPrefillTensorPagedFn attention_prefill_tensor_paged_bf16_impl<16u, 128u>;
template [[host_name("attention_prefill_tensor_paged_bf16_d256_bq16")]]
kernel AttnPrefillTensorPagedFn attention_prefill_tensor_paged_bf16_impl<16u, 256u>;

/// Unpack 8 contiguous 5-bit unsigned weights from 40 bits split across `a` (q0..q5)
/// and `b` (q6..q7) into two dequantized `half4` vectors.
inline void nn_tensor_q5_unpack8(uint a, uint b, half4 s4, half4 b4, threadgroup half4* dst4) {
    const half4 lo = half4(
        half((a >> 0u) & 0x1Fu),
        half((a >> 5u) & 0x1Fu),
        half((a >> 10u) & 0x1Fu),
        half((a >> 15u) & 0x1Fu));
    const half4 hi = half4(
        half((a >> 20u) & 0x1Fu),
        half((a >> 25u) & 0x1Fu),
        half((b >> 0u) & 0x1Fu),
        half((b >> 5u) & 0x1Fu));
    dst4[0] = fma(lo, s4, b4);
    dst4[1] = fma(hi, s4, b4);
}

template <uint BM>
inline void q5_matmul_tensor_impl(device const half* x,
                                  device const uint* packed,
                                  device const ushort* scales,
                                  device const ushort* biases,
                                  device float* out,
                                  constant uint4& dims,
                                  threadgroup half* wgt,
                                  uint3 grid,
                                  uint3 tid) {
    const uint rows = dims.x;
    const uint out_features = dims.y;
    const uint in_features = dims.z;
    const uint weight_in = (dims.w == 0u) ? in_features : dims.w;
    const uint row_base = grid.y * BM;
    const uint col_base = grid.x * TENSOR_COLS;
    const uint groups_per_row = weight_in >> 6u;
    const uint k_groups = in_features >> 6u;
    const uint words_per_row = groups_per_row * 10u;
    if (k_groups == 0u) {
        return;
    }

    constexpr auto descriptor = matmul2d_descriptor(
        static_cast<int>(BM),
        TENSOR_COLS,
        static_cast<int>(TENSOR_K),
        false,
        true,
        false,
        matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto descriptor_set = matmul2d_descriptor(
        static_cast<int>(BM),
        TENSOR_COLS,
        static_cast<int>(TENSOR_K),
        false,
        true,
        false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<descriptor, execution_simdgroups<4>> op;
    matmul2d<descriptor_set, execution_simdgroups<4>> op_set;

    device half* x_tile = const_cast<device half*>(x) + ulong(row_base) * ulong(in_features);
    auto left = tensor(x_tile,
                       dextents<int32_t, 2>((int)TENSOR_K, (int)BM),
                       array<int, 2>({1, (int)in_features}));
    auto right = tensor(wgt, dextents<int32_t, 2>((int)TENSOR_K, (int)TENSOR_COLS),
                        array<int, 2>({1, (int)TENSOR_K}));
    auto acc = op.template get_destination_cooperative_tensor<decltype(left), decltype(right), float>();

    const uint c = tid.x >> 1u;
    const uint half_idx = tid.x & 1u;
    const uint col = col_base + c;
    const bool valid_col = (col < out_features);
    const ulong col_safe = ulong(valid_col ? col : (out_features - 1u));
    device const uint* w_base = packed + col_safe * ulong(words_per_row) + ulong(half_idx * 5u);
    device const ushort* s_base = scales + col_safe * ulong(groups_per_row);
    device const ushort* b_base = biases + col_safe * ulong(groups_per_row);
    threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(wgt + c * TENSOR_K + half_idx * 32u);

    for (uint g = 0u; g < k_groups; ++g) {
        if (valid_col) {
            device const uint* wp = w_base + ulong(g * 10u);
            const uint u0 = wp[0];
            const uint u1 = wp[1];
            const uint u2 = wp[2];
            const uint u3 = wp[3];
            const uint u4 = wp[4];
            const half4 s4 = half4(half(nn_tensor_bf16_to_f32(s_base[g])));
            const half4 b4 = half4(half(nn_tensor_bf16_to_f32(b_base[g])));
            nn_tensor_q5_unpack8(u0, (u0 >> 30u) | (u1 << 2u), s4, b4, dst4 + 0u);
            nn_tensor_q5_unpack8((u1 >> 8u) | (u2 << 24u), u2 >> 6u, s4, b4, dst4 + 2u);
            nn_tensor_q5_unpack8((u2 >> 16u) | (u3 << 16u), u3 >> 14u, s4, b4, dst4 + 4u);
            nn_tensor_q5_unpack8((u3 >> 24u) | (u4 << 8u), u4 >> 22u, s4, b4, dst4 + 6u);
        } else {
            #pragma unroll
            for (uint e = 0u; e < 8u; ++e) {
                dst4[e] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto lop = tensor(x_tile + ulong(g * TENSOR_K),
                          dextents<int32_t, 2>((int)TENSOR_K, (int)BM),
                          array<int, 2>({1, (int)in_features}));
        auto rop = tensor(wgt, dextents<int32_t, 2>((int)TENSOR_K, (int)TENSOR_COLS),
                          array<int, 2>({1, (int)TENSOR_K}));
        if (g == 0u) {
            op_set.run(lop, rop, acc);
        } else {
            op.run(lop, rop, acc);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint tile_rows = min(BM, rows - row_base);
    const uint tile_cols = min(TENSOR_COLS, out_features - col_base);
    auto tile = tensor(out + ulong(row_base) * ulong(out_features) + col_base,
                       dextents<int32_t, 2>((int)tile_cols, (int)tile_rows),
                       array<int, 2>({1, (int)out_features}));
    acc.store(tile);
}

/// Metal 4 tensor-operations affine 5-bit (Q5G64) matmul: [rows, in] x [out, in]^T.
kernel void q5_matmul_tensor(device const half* x [[buffer(0)]],       // [padded rows, in], half
                             device const uint* packed [[buffer(1)]],   // [out, (in / 64) * 10]
                             device const ushort* scales [[buffer(2)]], // [out, in / 64]
                             device const ushort* biases [[buffer(3)]], // [out, in / 64]
                             device float* out [[buffer(4)]],           // [rows, out]
                             constant uint4& dims [[buffer(5)]],        // (rows, out, in, weight_in)
                             uint3 grid [[threadgroup_position_in_grid]],
                             uint3 tid [[thread_position_in_threadgroup]]) {
    threadgroup half wgt[TENSOR_COLS * TENSOR_K];
    q5_matmul_tensor_impl<TENSOR_ROWS>(x, packed, scales, biases, out, dims, wgt, grid, tid);
}

kernel void q5_matmul_tensor_m64(device const half* x [[buffer(0)]],       // [padded rows, in], half
                                 device const uint* packed [[buffer(1)]],   // [out, (in / 64) * 10]
                                 device const ushort* scales [[buffer(2)]], // [out, in / 64]
                                 device const ushort* biases [[buffer(3)]], // [out, in / 64]
                                 device float* out [[buffer(4)]],           // [rows, out]
                                 constant uint4& dims [[buffer(5)]],        // (rows, out, in, weight_in)
                                 uint3 grid [[threadgroup_position_in_grid]],
                                 uint3 tid [[thread_position_in_threadgroup]]) {
    threadgroup half wgt[TENSOR_COLS * TENSOR_K];
    q5_matmul_tensor_impl<TENSOR_ROWS_M64>(x, packed, scales, biases, out, dims, wgt, grid, tid);
}

/// The activation rows one threadgroup holds for small prefill blocks (`rows <= 32`).
constant uint TENSOR_ROWS_M32 = 32;

/// Branchless IEEE-754 binary16 exponent-injection dequant of 4 contiguous 6-bit unsigned weights
/// from the low 24 bits of `w` into `half4` (`0` `uitofp` conversions, `0` shifts for `q0` & `q3`).
inline half4 nn_tensor_q6_unpack4(uint w, half2 s2, half2 b2) {
#pragma clang fp reassociate(off) contract(off)
    const half2 q02 =
        as_type<half2>(((w & 0x3fu) | ((w << 4u) & 0x003f0000u)) | 0x64006400u) - half2(1024.0h);
    const half2 q13 =
        as_type<half2>((((w >> 4u) & 0xfcu) | (w & 0x00fc0000u)) | 0x5c005c00u) - half2(256.0h);
    const half2 v02 = fma(q02, s2, b2);
    const half2 v13 = fma(q13, s2, b2);
    return half4(v02.x, v13.x, v02.y, v13.y);
}

inline half4 nn_tensor_q6_unpack4(uint w, half scale, half bias) {
    return nn_tensor_q6_unpack4(w, half2(scale), half2(bias));
}

/// Branchless IEEE-754 binary16 exponent-injection dequant of 4 packed 8-bit unsigned weights
/// from `w` into `half4` (`0` `uitofp` conversions, pure `half2` FMA avoiding `half4` JIT bugs).
inline half4 nn_tensor_q8_unpack4(uint w, half2 s2, half2 b2) {
#pragma clang fp reassociate(off) contract(off)
    const half2 q02 = as_type<half2>((w & 0x00ff00ffu) | 0x64006400u) - half2(1024.0h);
    const half2 q13 = as_type<half2>(((w >> 8u) & 0x00ff00ffu) | 0x64006400u) - half2(1024.0h);
    const half2 v02 = fma(q02, s2, b2);
    const half2 v13 = fma(q13, s2, b2);
    return half4(v02.x, v13.x, v02.y, v13.y);
}

struct Q6Split5Params {
    uint rows;
    uint total_out;
    uint in_features;
    uint end0;
    uint end1;
    uint end2;
    uint end3;
    uint end4;
};

template <uint BM>
inline void q6_matmul_tensor_core_impl(device const half* x,
                                       device const uint* packed,
                                       device const ushort* scales,
                                       device const ushort* biases,
                                       device float* out_ptr,
                                       uint rows,
                                       uint out_features,
                                       uint in_features,
                                       uint out_stride,
                                       uint row_base,
                                       uint col_base,
                                       uint tile_cols,
                                       threadgroup half* wgt,
                                       uint lane) {
    const uint groups_per_row = in_features >> 6u;
    const uint words_per_row = groups_per_row * 12u;

    if (groups_per_row == 0u) {
        return;
    }

    constexpr auto descriptor = matmul2d_descriptor(
        static_cast<int>(BM),
        TENSOR_COLS,
        static_cast<int>(TENSOR_K),
        false,
        true,
        false,
        matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto descriptor_set = matmul2d_descriptor(
        static_cast<int>(BM),
        TENSOR_COLS,
        static_cast<int>(TENSOR_K),
        false,
        true,
        false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<descriptor, execution_simdgroups<4>> op;
    matmul2d<descriptor_set, execution_simdgroups<4>> op_set;

    device half* x_tile = const_cast<device half*>(x) + ulong(row_base) * ulong(in_features);
    auto left = tensor(x_tile,
                       dextents<int32_t, 2>((int)TENSOR_K, (int)BM),
                       array<int, 2>({1, (int)in_features}));
    auto right = tensor(wgt, dextents<int32_t, 2>((int)TENSOR_K, (int)TENSOR_COLS),
                        array<int, 2>({1, (int)TENSOR_K}));
    auto acc = op.template get_destination_cooperative_tensor<decltype(left), decltype(right), float>();

    const uint c = lane >> 1u;
    const uint half_idx = lane & 1u;
    const uint col = col_base + c;
    const bool valid_col = (col < out_features);
    const ulong col_safe = ulong(valid_col ? col : (out_features - 1u));
    device const uint* w_base = packed + col_safe * ulong(words_per_row) + ulong(half_idx * 6u);
    device const ushort* s_base = scales + col_safe * ulong(groups_per_row);
    device const ushort* b_base = biases + col_safe * ulong(groups_per_row);
    const uint stage_stride = TENSOR_COLS * TENSOR_K;
    const uint lane_w_off = c * TENSOR_K + half_idx * 32u;

    ushort4 s_cache = ushort4(0u);
    ushort4 b_cache = ushort4(0u);
    uint2 q01 = uint2(0u);
    uint2 q23 = uint2(0u);
    uint2 q45 = uint2(0u);
    if (valid_col) {
        if (groups_per_row >= 4u) {
            s_cache = ushort4(*reinterpret_cast<device const packed_ushort4*>(s_base));
            b_cache = ushort4(*reinterpret_cast<device const packed_ushort4*>(b_base));
        } else {
            s_cache = ushort4(
                s_base[0],
                (groups_per_row > 1u) ? s_base[1] : ushort(0u),
                (groups_per_row > 2u) ? s_base[2] : ushort(0u),
                ushort(0u));
            b_cache = ushort4(
                b_base[0],
                (groups_per_row > 1u) ? b_base[1] : ushort(0u),
                (groups_per_row > 2u) ? b_base[2] : ushort(0u),
                ushort(0u));
        }
        device const uint2* wp2 = reinterpret_cast<device const uint2*>(w_base);
        q01 = wp2[0];
        q23 = wp2[1];
        q45 = wp2[2];
    }

    for (uint g = 0u; g < groups_per_row; ++g) {
        threadgroup half* cur_wgt = wgt + (g & 1u) * stage_stride;
        threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(cur_wgt + lane_w_off);
        if (valid_col) {
            const uint gm = g & 3u;
            const ushort su = (gm == 0u) ? s_cache.x : ((gm == 1u) ? s_cache.y : ((gm == 2u) ? s_cache.z : s_cache.w));
            const ushort bu = (gm == 0u) ? b_cache.x : ((gm == 1u) ? b_cache.y : ((gm == 2u) ? b_cache.z : b_cache.w));
            const half2 s2 = half2(half(nn_tensor_bf16_to_f32(su)));
            const half2 b2 = half2(half(nn_tensor_bf16_to_f32(bu)));
            dst4[0] = nn_tensor_q6_unpack4(q01.x, s2, b2);
            dst4[1] = nn_tensor_q6_unpack4((q01.x >> 24u) | (q01.y << 8u), s2, b2);
            dst4[2] = nn_tensor_q6_unpack4((q01.y >> 16u) | (q23.x << 16u), s2, b2);
            dst4[3] = nn_tensor_q6_unpack4(q23.x >> 8u, s2, b2);
            dst4[4] = nn_tensor_q6_unpack4(q23.y, s2, b2);
            dst4[5] = nn_tensor_q6_unpack4((q23.y >> 24u) | (q45.x << 8u), s2, b2);
            dst4[6] = nn_tensor_q6_unpack4((q45.x >> 16u) | (q45.y << 16u), s2, b2);
            dst4[7] = nn_tensor_q6_unpack4(q45.y >> 8u, s2, b2);
        } else {
            #pragma unroll
            for (uint e = 0u; e < 8u; ++e) {
                dst4[e] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint gn = g + 1u;
        if (valid_col && gn < groups_per_row) {
            device const uint2* wp2 = reinterpret_cast<device const uint2*>(w_base + ulong(gn * 12u));
            q01 = wp2[0];
            q23 = wp2[1];
            q45 = wp2[2];
            if ((gn & 3u) == 0u) {
                if (gn + 3u < groups_per_row) {
                    s_cache = ushort4(*reinterpret_cast<device const packed_ushort4*>(s_base + gn));
                    b_cache = ushort4(*reinterpret_cast<device const packed_ushort4*>(b_base + gn));
                } else {
                    s_cache = ushort4(
                        s_base[gn],
                        (gn + 1u < groups_per_row) ? s_base[gn + 1u] : ushort(0u),
                        (gn + 2u < groups_per_row) ? s_base[gn + 2u] : ushort(0u),
                        ushort(0u));
                    b_cache = ushort4(
                        b_base[gn],
                        (gn + 1u < groups_per_row) ? b_base[gn + 1u] : ushort(0u),
                        (gn + 2u < groups_per_row) ? b_base[gn + 2u] : ushort(0u),
                        ushort(0u));
                }
            }
        }

        auto lop = tensor(x_tile + ulong(g * TENSOR_K),
                          dextents<int32_t, 2>((int)TENSOR_K, (int)BM),
                          array<int, 2>({1, (int)in_features}));
        auto rop = tensor(cur_wgt, dextents<int32_t, 2>((int)TENSOR_K, (int)TENSOR_COLS),
                          array<int, 2>({1, (int)TENSOR_K}));
        if (g == 0u) {
            op_set.run(lop, rop, acc);
        } else {
            op.run(lop, rop, acc);
        }
    }

    const uint tile_rows = min(BM, rows - row_base);
    auto tile = tensor(out_ptr,
                       dextents<int32_t, 2>((int)tile_cols, (int)tile_rows),
                       array<int, 2>({1, (int)out_stride}));
    acc.store(tile);
}

inline uint2 nn_tensor_swizzle_tile(uint2 grp, uint col_tiles, uint row_tiles) {
    if (row_tiles <= 1u) {
        return grp;
    }
    const uint linear = grp.y * col_tiles + grp.x;
    const uint strip = linear / (4u * col_tiles);
    const uint rem = linear - strip * (4u * col_tiles);
    const uint strip_h = min(4u, row_tiles - strip * 4u);
    return uint2(rem / strip_h, strip * 4u + (rem % strip_h));
}

template <uint BM>
inline void q6_matmul_tensor_impl(device const half* x,
                                  device const uint* packed,
                                  device const ushort* scales,
                                  device const ushort* biases,
                                  device float* out,
                                  constant uint4& dims,
                                  threadgroup half* wgt,
                                  uint3 grid,
                                  uint3 tid) {
    const uint rows = dims.x;
    const uint out_features = dims.y;
    const uint in_features = dims.z;
    const uint col_tiles = (out_features + TENSOR_COLS - 1u) / TENSOR_COLS;
    const uint row_tiles = (rows + BM - 1u) / BM;
    const uint2 swz = nn_tensor_swizzle_tile(grid.xy, col_tiles, row_tiles);
    const uint row_base = swz.y * BM;
    const uint col_base = swz.x * TENSOR_COLS;
    if (row_base >= rows || col_base >= out_features) {
        return;
    }
    const uint tile_cols = min(TENSOR_COLS, out_features - col_base);
    device float* out_ptr = out + ulong(row_base) * ulong(out_features) + ulong(col_base);
    q6_matmul_tensor_core_impl<BM>(
        x, packed, scales, biases, out_ptr, rows, out_features, in_features,
        out_features, row_base, col_base, tile_cols, wgt, tid.x);
}

template <uint BM>
inline void q6_matmul_tensor_split5_impl(device const half* x,
                                         device const uint* packed,
                                         device const ushort* scales,
                                         device const ushort* biases,
                                         device float* out0,
                                         device float* out1,
                                         device float* out2,
                                         device float* out3,
                                         device float* out4,
                                         constant Q6Split5Params& p,
                                         threadgroup half* wgt,
                                         uint3 grid,
                                         uint3 tid) {
    const uint rows = p.rows;
    const uint total_out = p.total_out;
    const uint in_features = p.in_features;
    const uint col_tiles = (total_out + TENSOR_COLS - 1u) / TENSOR_COLS;
    const uint row_tiles = (rows + BM - 1u) / BM;
    const uint2 swz = nn_tensor_swizzle_tile(grid.xy, col_tiles, row_tiles);
    const uint row_base = swz.y * BM;
    const uint col_base = swz.x * TENSOR_COLS;
    if (row_base >= rows || col_base >= total_out) {
        return;
    }

    device float* dst_buf = out0;
    uint sub_start = 0u;
    uint sub_end = p.end0;
    if (col_base >= p.end3) {
        dst_buf = out4;
        sub_start = p.end3;
        sub_end = p.end4;
    } else if (col_base >= p.end2) {
        dst_buf = out3;
        sub_start = p.end2;
        sub_end = p.end3;
    } else if (col_base >= p.end1) {
        dst_buf = out2;
        sub_start = p.end1;
        sub_end = p.end2;
    } else if (col_base >= p.end0) {
        dst_buf = out1;
        sub_start = p.end0;
        sub_end = p.end1;
    }
    const uint sub_width = sub_end - sub_start;
    const uint local_col = col_base - sub_start;
    const uint tile_cols = min(TENSOR_COLS, sub_end - col_base);
    device float* out_ptr = dst_buf + ulong(row_base) * ulong(sub_width) + ulong(local_col);

    q6_matmul_tensor_core_impl<BM>(
        x, packed, scales, biases, out_ptr, rows, total_out, in_features,
        sub_width, row_base, col_base, tile_cols, wgt, tid.x);
}

/// Metal 4 tensor-operations affine 6-bit (Q6G64) matmul: [rows, in] x [out, in]^T.
kernel void q6_matmul_tensor(device const half* x [[buffer(0)]],       // [padded rows, in], half
                             device const uint* packed [[buffer(1)]],   // [out, in * 3 / 16]
                             device const ushort* scales [[buffer(2)]], // [out, in / 64]
                             device const ushort* biases [[buffer(3)]], // [out, in / 64]
                             device float* out [[buffer(4)]],           // [rows, out]
                             constant uint4& dims [[buffer(5)]],        // (rows, out, in, 0)
                             uint3 grid [[threadgroup_position_in_grid]],
                             uint3 tid [[thread_position_in_threadgroup]]) {
    alignas(16) threadgroup half wgt[2u * TENSOR_COLS * TENSOR_K];
    q6_matmul_tensor_impl<TENSOR_ROWS>(x, packed, scales, biases, out, dims, wgt, grid, tid);
}

kernel void q6_matmul_tensor_m64(device const half* x [[buffer(0)]],       // [padded rows, in], half
                                 device const uint* packed [[buffer(1)]],   // [out, in * 3 / 16]
                                 device const ushort* scales [[buffer(2)]], // [out, in / 64]
                                 device const ushort* biases [[buffer(3)]], // [out, in / 64]
                                 device float* out [[buffer(4)]],           // [rows, out]
                                 constant uint4& dims [[buffer(5)]],        // (rows, out, in, 0)
                                 uint3 grid [[threadgroup_position_in_grid]],
                                 uint3 tid [[thread_position_in_threadgroup]]) {
    alignas(16) threadgroup half wgt[2u * TENSOR_COLS * TENSOR_K];
    q6_matmul_tensor_impl<TENSOR_ROWS_M64>(x, packed, scales, biases, out, dims, wgt, grid, tid);
}

kernel void q6_matmul_tensor_m32(device const half* x [[buffer(0)]],       // [padded rows, in], half
                                 device const uint* packed [[buffer(1)]],   // [out, in * 3 / 16]
                                 device const ushort* scales [[buffer(2)]], // [out, in / 64]
                                 device const ushort* biases [[buffer(3)]], // [out, in / 64]
                                 device float* out [[buffer(4)]],           // [rows, out]
                                 constant uint4& dims [[buffer(5)]],        // (rows, out, in, 0)
                                 uint3 grid [[threadgroup_position_in_grid]],
                                 uint3 tid [[thread_position_in_threadgroup]]) {
    alignas(16) threadgroup half wgt[2u * TENSOR_COLS * TENSOR_K];
    q6_matmul_tensor_impl<TENSOR_ROWS_M32>(x, packed, scales, biases, out, dims, wgt, grid, tid);
}

/// Zero-SRAM, barrier-free `execution_simdgroup` (`16 x 32 x 16`) `Q6G64` TensorOps core
/// (`M <= 16`: `64` threads / `1 x 2` simdgroups; `17 <= M <= 32`: `128` threads / `2 x 2` simdgroups, `BN = 64`).
inline void q6_matmul_sg_tensor_core_impl(device const half* x,
                                          device const uint* packed,
                                          device const ushort* scales,
                                          device const ushort* biases,
                                          device float* out_ptr,
                                          uint rows,
                                          uint total_out,
                                          uint in_features,
                                          uint out_stride,
                                          uint row_base,
                                          uint col_base,
                                          uint tile_cols,
                                          ushort lane,
                                          uint cx,
                                          uint cy) {
    constexpr int FRAG_M = 16;
    constexpr int FRAG_N = 32;
    constexpr int FRAG_K = 16;

    const uint words_per_row = (in_features * 3u) >> 4u;
    const uint groups_per_row = in_features >> 6u;

    constexpr auto desc = matmul2d_descriptor(
        FRAG_M,
        FRAG_N,
        FRAG_K,
        false,
        true,
        false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;

    device const uint* w_ptr[4];
    #pragma unroll
    for (uint q = 0u; q < 4u; ++q) {
        const uint n_q = min(col_base + cy + 8u * q, total_out - 1u);
        w_ptr[q] = packed + ulong(n_q) * ulong(words_per_row) + ulong(cx * 3u);
    }

    const uint col_lane = col_base + uint(lane);
    const bool valid_col_lane = (col_lane < total_out);
    const ulong sb_off = ulong(valid_col_lane ? col_lane : (total_out - 1u)) * ulong(groups_per_row);
    device const ushort* s_lane_ptr = scales + sb_off;
    device const ushort* b_lane_ptr = biases + sb_off;

    const bool has_r0 = (row_base + cy < rows);
    const bool has_r1 = (row_base + cy + 8u < rows);
    device const half* a_ptr0 =
        x + ulong(min(row_base + cy, rows - 1u)) * ulong(in_features) + ulong(cx * 16u);
    device const half* a_ptr1 =
        x + ulong(min(row_base + cy + 8u, rows - 1u)) * ulong(in_features) + ulong(cx * 16u);

    using ct_a_t = decltype(op.template get_left_input_cooperative_tensor<half, half, float>());
    using ct_b_t = decltype(op.template get_right_input_cooperative_tensor<half, half, float>());
    auto ct_a = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto ct_b = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto acc = op.template get_destination_cooperative_tensor<ct_a_t, ct_b_t, float>();

    #define NN_Q6_SG_ZERO_ACC(I) acc[I] = 0.0f;
    NN_Q6_SG_ZERO_ACC(0)  NN_Q6_SG_ZERO_ACC(1)  NN_Q6_SG_ZERO_ACC(2)  NN_Q6_SG_ZERO_ACC(3)
    NN_Q6_SG_ZERO_ACC(4)  NN_Q6_SG_ZERO_ACC(5)  NN_Q6_SG_ZERO_ACC(6)  NN_Q6_SG_ZERO_ACC(7)
    NN_Q6_SG_ZERO_ACC(8)  NN_Q6_SG_ZERO_ACC(9)  NN_Q6_SG_ZERO_ACC(10) NN_Q6_SG_ZERO_ACC(11)
    NN_Q6_SG_ZERO_ACC(12) NN_Q6_SG_ZERO_ACC(13) NN_Q6_SG_ZERO_ACC(14) NN_Q6_SG_ZERO_ACC(15)
    #undef NN_Q6_SG_ZERO_ACC

    #define NN_Q6_SG_STEP(A_BASE, T_IDX, B0, B1, B2, B3, SC0, BI0, SC1, BI1, SC2, BI2, SC3, BI3) \
        { \
            const half4 db0 = nn_tensor_q6_unpack4((B0), (SC0), (BI0)); \
            const half4 db1 = nn_tensor_q6_unpack4((B1), (SC1), (BI1)); \
            const half4 db2 = nn_tensor_q6_unpack4((B2), (SC2), (BI2)); \
            const half4 db3 = nn_tensor_q6_unpack4((B3), (SC3), (BI3)); \
            ct_b[0]  = db0.x; ct_b[1]  = db0.y; ct_b[2]  = db0.z; ct_b[3]  = db0.w; \
            ct_b[4]  = db1.x; ct_b[5]  = db1.y; ct_b[6]  = db1.z; ct_b[7]  = db1.w; \
            ct_b[8]  = db2.x; ct_b[9]  = db2.y; ct_b[10] = db2.z; ct_b[11] = db2.w; \
            ct_b[12] = db3.x; ct_b[13] = db3.y; ct_b[14] = db3.z; ct_b[15] = db3.w; \
            const ulong a_off = (A_BASE) + ulong((T_IDX) * 4u); \
            const half4 a0 = has_r0 ? *reinterpret_cast<device const half4*>(a_ptr0 + a_off) : half4(0.0h); \
            const half4 a1 = has_r1 ? *reinterpret_cast<device const half4*>(a_ptr1 + a_off) : half4(0.0h); \
            ct_a[0] = a0.x; ct_a[1] = a0.y; ct_a[2] = a0.z; ct_a[3] = a0.w; \
            ct_a[4] = a1.x; ct_a[5] = a1.y; ct_a[6] = a1.z; ct_a[7] = a1.w; \
            op.run(ct_a, ct_b, acc); \
        }

    for (uint g = 0u; g < groups_per_row; ++g) {
        const ushort s_u16 = valid_col_lane ? s_lane_ptr[g] : ushort(0u);
        const ushort b_u16 = valid_col_lane ? b_lane_ptr[g] : ushort(0u);
        const uint sb = uint(s_u16) | (uint(b_u16) << 16u);
        const uint sb0 = simd_shuffle(sb, ushort(cy));
        const uint sb1 = simd_shuffle(sb, ushort(cy + 8u));
        const uint sb2 = simd_shuffle(sb, ushort(cy + 16u));
        const uint sb3 = simd_shuffle(sb, ushort(cy + 24u));
        const half2 sc0 = half2(half(as_type<float>(sb0 << 16u)));
        const half2 bi0 = half2(half(as_type<float>(sb0 & 0xffff0000u)));
        const half2 sc1 = half2(half(as_type<float>(sb1 << 16u)));
        const half2 bi1 = half2(half(as_type<float>(sb1 & 0xffff0000u)));
        const half2 sc2 = half2(half(as_type<float>(sb2 << 16u)));
        const half2 bi2 = half2(half(as_type<float>(sb2 & 0xffff0000u)));
        const half2 sc3 = half2(half(as_type<float>(sb3 << 16u)));
        const half2 bi3 = half2(half(as_type<float>(sb3 & 0xffff0000u)));

        const ulong w_off = ulong(g * 12u);
        const uint w00 = w_ptr[0][w_off + 0u];
        const uint w01 = w_ptr[0][w_off + 1u];
        const uint w02 = w_ptr[0][w_off + 2u];
        const uint w10 = w_ptr[1][w_off + 0u];
        const uint w11 = w_ptr[1][w_off + 1u];
        const uint w12 = w_ptr[1][w_off + 2u];
        const uint w20 = w_ptr[2][w_off + 0u];
        const uint w21 = w_ptr[2][w_off + 1u];
        const uint w22 = w_ptr[2][w_off + 2u];
        const uint w30 = w_ptr[3][w_off + 0u];
        const uint w31 = w_ptr[3][w_off + 1u];
        const uint w32 = w_ptr[3][w_off + 2u];

        const ulong a_base = ulong(g * 64u);
        NN_Q6_SG_STEP(a_base, 0u, w00, w10, w20, w30, sc0, bi0, sc1, bi1, sc2, bi2, sc3, bi3)
        NN_Q6_SG_STEP(a_base, 1u, (w00 >> 24u) | (w01 << 8u), (w10 >> 24u) | (w11 << 8u), (w20 >> 24u) | (w21 << 8u), (w30 >> 24u) | (w31 << 8u), sc0, bi0, sc1, bi1, sc2, bi2, sc3, bi3)
        NN_Q6_SG_STEP(a_base, 2u, (w01 >> 16u) | (w02 << 16u), (w11 >> 16u) | (w12 << 16u), (w21 >> 16u) | (w22 << 16u), (w31 >> 16u) | (w32 << 16u), sc0, bi0, sc1, bi1, sc2, bi2, sc3, bi3)
        NN_Q6_SG_STEP(a_base, 3u, w02 >> 8u, w12 >> 8u, w22 >> 8u, w32 >> 8u, sc0, bi0, sc1, bi1, sc2, bi2, sc3, bi3)
    }
    #undef NN_Q6_SG_STEP

    const uint tile_rows = min(16u, rows - row_base);
    #pragma unroll
    for (uint r = 0u; r < 2u; ++r) {
        const uint r_local = r * 8u + cy;
        if (r_local >= tile_rows) {
            continue;
        }
        device float* row_out = out_ptr + ulong(r_local) * ulong(out_stride);
        #pragma unroll
        for (uint half_n = 0u; half_n < 2u; ++half_n) {
            const uint c_local = cx * 4u + half_n * 16u;
            const int e0 = int(half_n * 8u + r * 4u);
            if (((out_stride & 3u) == 0u) && (c_local + 3u < tile_cols)) {
                *reinterpret_cast<device float4*>(row_out + c_local) =
                    float4(acc[e0 + 0], acc[e0 + 1], acc[e0 + 2], acc[e0 + 3]);
            } else {
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    if (c_local + j < tile_cols) {
                        row_out[c_local + j] = acc[e0 + int(j)];
                    }
                }
            }
        }
    }
}

kernel void q6_matmul_sg_tensor_m32(device const half* x [[buffer(0)]],       // [padded rows, in], half
                                    device const uint* packed [[buffer(1)]],   // [out, in * 3 / 16]
                                    device const ushort* scales [[buffer(2)]], // [out, in / 64]
                                    device const ushort* biases [[buffer(3)]], // [out, in / 64]
                                    device float* out [[buffer(4)]],           // [rows, out]
                                    constant uint4& dims [[buffer(5)]],        // (rows, out, in, 0)
                                    uint2 tgpig [[threadgroup_position_in_grid]],
                                    ushort lane [[thread_index_in_simdgroup]],
                                    ushort sg [[simdgroup_index_in_threadgroup]],
                                    ushort2 tgp [[threads_per_threadgroup]]) {
    const uint rows = dims.x;
    const uint out_features = dims.y;
    const uint in_features = dims.z;
    const bool two_m = (rows > 16u) && (tgp.x >= 128u);
    const uint sg_n_count = uint(tgp.x) >> (two_m ? 6u : 5u);
    const uint bn = sg_n_count * 32u;
    const uint sg_m = two_m ? uint(sg & 1u) : 0u;
    const uint sg_n = two_m ? uint(sg >> 1u) : uint(sg);
    if (sg_n >= sg_n_count) {
        return;
    }
    const uint row_base = sg_m * 16u;
    const uint col_base = tgpig.x * bn + sg_n * 32u;
    if (row_base >= rows || col_base >= out_features) {
        return;
    }
    const uint qid = uint(lane >> 2u);
    const uint cx = (qid & 2u) | uint(lane & 1u);
    const uint cy = (qid & 4u) | uint((lane >> 1u) & 3u);
    const uint tile_cols = min(32u, out_features - col_base);
    device float* out_ptr = out + ulong(row_base) * ulong(out_features) + ulong(col_base);
    q6_matmul_sg_tensor_core_impl(
        x, packed, scales, biases, out_ptr, rows, out_features, in_features,
        out_features, row_base, col_base, tile_cols, lane, cx, cy);
}

kernel void q6_matmul_sg_tensor_split5_m32(device const half* x [[buffer(0)]],
                                           device const uint* packed [[buffer(1)]],
                                           device const ushort* scales [[buffer(2)]],
                                           device const ushort* biases [[buffer(3)]],
                                           device float* out0 [[buffer(4)]],
                                           device float* out1 [[buffer(5)]],
                                           device float* out2 [[buffer(6)]],
                                           device float* out3 [[buffer(7)]],
                                           device float* out4 [[buffer(8)]],
                                           constant Q6Split5Params& p [[buffer(9)]],
                                           uint2 tgpig [[threadgroup_position_in_grid]],
                                           ushort lane [[thread_index_in_simdgroup]],
                                           ushort sg [[simdgroup_index_in_threadgroup]],
                                           ushort2 tgp [[threads_per_threadgroup]]) {
    const uint rows = p.rows;
    const uint total_out = p.total_out;
    const uint in_features = p.in_features;
    const bool two_m = (rows > 16u) && (tgp.x >= 128u);
    const uint sg_n_count = uint(tgp.x) >> (two_m ? 6u : 5u);
    const uint bn = sg_n_count * 32u;
    const uint sg_m = two_m ? uint(sg & 1u) : 0u;
    const uint sg_n = two_m ? uint(sg >> 1u) : uint(sg);
    if (sg_n >= sg_n_count) {
        return;
    }
    const uint row_base = sg_m * 16u;
    const uint col_base = tgpig.x * bn + sg_n * 32u;
    if (row_base >= rows || col_base >= total_out) {
        return;
    }

    device float* dst_buf = out0;
    uint sub_start = 0u;
    uint sub_end = p.end0;
    if (col_base >= p.end3) {
        dst_buf = out4;
        sub_start = p.end3;
        sub_end = p.end4;
    } else if (col_base >= p.end2) {
        dst_buf = out3;
        sub_start = p.end2;
        sub_end = p.end3;
    } else if (col_base >= p.end1) {
        dst_buf = out2;
        sub_start = p.end1;
        sub_end = p.end2;
    } else if (col_base >= p.end0) {
        dst_buf = out1;
        sub_start = p.end0;
        sub_end = p.end1;
    }
    const uint sub_width = sub_end - sub_start;
    const uint local_col = col_base - sub_start;
    const uint tile_cols = min(32u, sub_end - col_base);
    device float* out_ptr = dst_buf + ulong(row_base) * ulong(sub_width) + ulong(local_col);

    const uint qid = uint(lane >> 2u);
    const uint cx = (qid & 2u) | uint(lane & 1u);
    const uint cy = (qid & 4u) | uint((lane >> 1u) & 3u);
    q6_matmul_sg_tensor_core_impl(
        x, packed, scales, biases, out_ptr, rows, total_out, in_features,
        sub_width, row_base, col_base, tile_cols, lane, cx, cy);
}

#define DEFINE_Q6_TENSOR_SPLIT5_KERNEL(BM_VAL, SUFFIX)                                           \
    kernel void q6_matmul_tensor_split5##SUFFIX(                                                 \
        device const half* x [[buffer(0)]],                                                      \
        device const uint* packed [[buffer(1)]],                                                 \
        device const ushort* scales [[buffer(2)]],                                               \
        device const ushort* biases [[buffer(3)]],                                               \
        device float* out0 [[buffer(4)]],                                                        \
        device float* out1 [[buffer(5)]],                                                        \
        device float* out2 [[buffer(6)]],                                                        \
        device float* out3 [[buffer(7)]],                                                        \
        device float* out4 [[buffer(8)]],                                                        \
        constant Q6Split5Params& p [[buffer(9)]],                                                \
        uint3 grid [[threadgroup_position_in_grid]],                                             \
        uint3 tid [[thread_position_in_threadgroup]]                                             \
    ) {                                                                                          \
        alignas(16) threadgroup half wgt[2u * TENSOR_COLS * TENSOR_K];                           \
        q6_matmul_tensor_split5_impl<BM_VAL>(                                                    \
            x, packed, scales, biases, out0, out1, out2, out3, out4, p, wgt, grid, tid           \
        );                                                                                       \
    }

DEFINE_Q6_TENSOR_SPLIT5_KERNEL(TENSOR_ROWS, )
DEFINE_Q6_TENSOR_SPLIT5_KERNEL(TENSOR_ROWS_M64, _m64)
DEFINE_Q6_TENSOR_SPLIT5_KERNEL(TENSOR_ROWS_M32, _m32)
#undef DEFINE_Q6_TENSOR_SPLIT5_KERNEL

template <uint BM>
inline void q8_matmul_tensor_impl(device const half* x,
                                  device const uint* packed,
                                  device const ushort* scales,
                                  device const ushort* biases,
                                  device float* out,
                                  constant uint4& dims,
                                  threadgroup half* wgt,
                                  uint3 grid,
                                  uint3 tid) {
    const uint rows = dims.x;
    const uint out_features = dims.y;
    const uint in_features = dims.z;
    const uint col_tiles = (out_features + TENSOR_COLS - 1u) / TENSOR_COLS;
    const uint row_tiles = (rows + BM - 1u) / BM;
    const uint2 swz = nn_tensor_swizzle_tile(grid.xy, col_tiles, row_tiles);
    const uint row_base = swz.y * BM;
    const uint col_base = swz.x * TENSOR_COLS;
    if (row_base >= rows || col_base >= out_features) {
        return;
    }
    const uint groups_per_row = in_features >> 6u;
    const uint words_per_row = in_features >> 2u;

    constexpr auto descriptor = matmul2d_descriptor(
        static_cast<int>(BM),
        TENSOR_COLS,
        static_cast<int>(TENSOR_K),
        false,
        true,
        false,
        matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto descriptor_set = matmul2d_descriptor(
        static_cast<int>(BM),
        TENSOR_COLS,
        static_cast<int>(TENSOR_K),
        false,
        true,
        false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<descriptor, execution_simdgroups<4>> op;
    matmul2d<descriptor_set, execution_simdgroups<4>> op_set;

    device half* x_tile = const_cast<device half*>(x) + ulong(row_base) * ulong(in_features);
    auto left = tensor(x_tile,
                       dextents<int32_t, 2>((int)TENSOR_K, (int)BM),
                       array<int, 2>({1, (int)in_features}));
    auto right = tensor(wgt, dextents<int32_t, 2>((int)TENSOR_K, (int)TENSOR_COLS),
                        array<int, 2>({1, (int)TENSOR_K}));
    auto acc = op.template get_destination_cooperative_tensor<decltype(left), decltype(right), float>();

    const uint c = tid.x >> 1u;
    const uint half_idx = tid.x & 1u;
    const uint col = col_base + c;
    const bool valid_col = (col < out_features);
    const ulong col_safe = ulong(valid_col ? col : (out_features - 1u));
    device const uint* w_base = packed + col_safe * ulong(words_per_row) + ulong(half_idx * 8u);
    device const ushort* s_base = scales + col_safe * ulong(groups_per_row);
    device const ushort* b_base = biases + col_safe * ulong(groups_per_row);
    threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(wgt + c * TENSOR_K + half_idx * 32u);

    ushort4 s_cache = ushort4(0u);
    ushort4 b_cache = ushort4(0u);
    for (uint g = 0u; g < groups_per_row; ++g) {
        if ((g & 3u) == 0u && valid_col) {
            if (g + 3u < groups_per_row) {
                s_cache = ushort4(*reinterpret_cast<device const packed_ushort4*>(s_base + g));
                b_cache = ushort4(*reinterpret_cast<device const packed_ushort4*>(b_base + g));
            } else {
                s_cache = ushort4(
                    s_base[g],
                    (g + 1u < groups_per_row) ? s_base[g + 1u] : ushort(0u),
                    (g + 2u < groups_per_row) ? s_base[g + 2u] : ushort(0u),
                    ushort(0u));
                b_cache = ushort4(
                    b_base[g],
                    (g + 1u < groups_per_row) ? b_base[g + 1u] : ushort(0u),
                    (g + 2u < groups_per_row) ? b_base[g + 2u] : ushort(0u),
                    ushort(0u));
            }
        }
        if (valid_col) {
            const uint gm = g & 3u;
            const ushort su = (gm == 0u) ? s_cache.x : ((gm == 1u) ? s_cache.y : ((gm == 2u) ? s_cache.z : s_cache.w));
            const ushort bu = (gm == 0u) ? b_cache.x : ((gm == 1u) ? b_cache.y : ((gm == 2u) ? b_cache.z : b_cache.w));
            device const uint4* wp = reinterpret_cast<device const uint4*>(w_base + ulong(g * 16u));
            const uint4 q0 = wp[0];
            const uint4 q1 = wp[1];
            const half4 s4 = half4(half(nn_tensor_bf16_to_f32(su)));
            const half4 b4 = half4(half(nn_tensor_bf16_to_f32(bu)));
            dst4[0] = fma(half4(as_type<uchar4>(q0.x)), s4, b4);
            dst4[1] = fma(half4(as_type<uchar4>(q0.y)), s4, b4);
            dst4[2] = fma(half4(as_type<uchar4>(q0.z)), s4, b4);
            dst4[3] = fma(half4(as_type<uchar4>(q0.w)), s4, b4);
            dst4[4] = fma(half4(as_type<uchar4>(q1.x)), s4, b4);
            dst4[5] = fma(half4(as_type<uchar4>(q1.y)), s4, b4);
            dst4[6] = fma(half4(as_type<uchar4>(q1.z)), s4, b4);
            dst4[7] = fma(half4(as_type<uchar4>(q1.w)), s4, b4);
        } else {
            #pragma unroll
            for (uint e = 0u; e < 8u; ++e) {
                dst4[e] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto lop = tensor(x_tile + ulong(g * TENSOR_K),
                          dextents<int32_t, 2>((int)TENSOR_K, (int)BM),
                          array<int, 2>({1, (int)in_features}));
        auto rop = tensor(wgt, dextents<int32_t, 2>((int)TENSOR_K, (int)TENSOR_COLS),
                          array<int, 2>({1, (int)TENSOR_K}));
        if (g == 0u) {
            op_set.run(lop, rop, acc);
        } else {
            op.run(lop, rop, acc);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint tile_rows = min(BM, rows - row_base);
    const uint tile_cols = min(TENSOR_COLS, out_features - col_base);
    auto tile = tensor(out + ulong(row_base) * ulong(out_features) + col_base,
                       dextents<int32_t, 2>((int)tile_cols, (int)tile_rows),
                       array<int, 2>({1, (int)out_features}));
    acc.store(tile);
}

/// Metal 4 tensor-operations affine 8-bit (Q8G64) matmul: [rows, in] x [out, in]^T.
kernel void q8_matmul_tensor(device const half* x [[buffer(0)]],       // [padded rows, in], half
                             device const uint* packed [[buffer(1)]],   // [out, in / 4]
                             device const ushort* scales [[buffer(2)]], // [out, in / 64]
                             device const ushort* biases [[buffer(3)]], // [out, in / 64]
                             device float* out [[buffer(4)]],           // [rows, out]
                             constant uint4& dims [[buffer(5)]],        // (rows, out, in, 0)
                             uint3 grid [[threadgroup_position_in_grid]],
                             uint3 tid [[thread_position_in_threadgroup]]) {
    threadgroup half wgt[TENSOR_COLS * TENSOR_K];
    q8_matmul_tensor_impl<TENSOR_ROWS>(x, packed, scales, biases, out, dims, wgt, grid, tid);
}

kernel void q8_matmul_tensor_m64(device const half* x [[buffer(0)]],       // [padded rows, in], half
                                 device const uint* packed [[buffer(1)]],   // [out, in / 4]
                                 device const ushort* scales [[buffer(2)]], // [out, in / 64]
                                 device const ushort* biases [[buffer(3)]], // [out, in / 64]
                                 device float* out [[buffer(4)]],           // [rows, out]
                                 constant uint4& dims [[buffer(5)]],        // (rows, out, in, 0)
                                 uint3 grid [[threadgroup_position_in_grid]],
                                 uint3 tid [[thread_position_in_threadgroup]]) {
    threadgroup half wgt[TENSOR_COLS * TENSOR_K];
    q8_matmul_tensor_impl<TENSOR_ROWS_M64>(x, packed, scales, biases, out, dims, wgt, grid, tid);
}

kernel void q8_matmul_tensor_m32(device const half* x [[buffer(0)]],       // [padded rows, in], half
                                 device const uint* packed [[buffer(1)]],   // [out, in / 4]
                                 device const ushort* scales [[buffer(2)]], // [out, in / 64]
                                 device const ushort* biases [[buffer(3)]], // [out, in / 64]
                                 device float* out [[buffer(4)]],           // [rows, out]
                                 constant uint4& dims [[buffer(5)]],        // (rows, out, in, 0)
                                 uint3 grid [[threadgroup_position_in_grid]],
                                 uint3 tid [[thread_position_in_threadgroup]]) {
    threadgroup half wgt[TENSOR_COLS * TENSOR_K];
    q8_matmul_tensor_impl<TENSOR_ROWS_M32>(x, packed, scales, biases, out, dims, wgt, grid, tid);
}

/// Zero-SRAM, barrier-free `execution_simdgroup` (`16 x 32 x 16`) `Q8G64` TensorOps matmul
/// (`M <= 16`: `64` threads / `1 x 2` simdgroups; `17 <= M <= 32`: `128` threads / `2 x 2` simdgroups, `BN = 64`).
kernel void q8_matmul_sg_tensor_m32(device const half* x [[buffer(0)]],       // [padded rows, in], half
                                    device const uint* packed [[buffer(1)]],   // [out, in / 4]
                                    device const ushort* scales [[buffer(2)]], // [out, in / 64]
                                    device const ushort* biases [[buffer(3)]], // [out, in / 64]
                                    device float* out [[buffer(4)]],           // [rows, out]
                                    constant uint4& dims [[buffer(5)]],        // (rows, out, in, 0)
                                    uint2 tgpig [[threadgroup_position_in_grid]],
                                    ushort lane [[thread_index_in_simdgroup]],
                                    ushort sg [[simdgroup_index_in_threadgroup]],
                                    ushort2 tgp [[threads_per_threadgroup]]) {
    constexpr int FRAG_M = 16;
    constexpr int FRAG_N = 32;
    constexpr int FRAG_K = 16;

    const uint rows = dims.x;
    const uint out_features = dims.y;
    const uint in_features = dims.z;
    const bool two_m = (rows > 16u) && (tgp.x >= 128u);
    const uint sg_n_count = uint(tgp.x) >> (two_m ? 6u : 5u);
    const uint bn = sg_n_count * 32u;
    const uint sg_m = two_m ? uint(sg & 1u) : 0u;
    const uint sg_n = two_m ? uint(sg >> 1u) : uint(sg);
    if (sg_n >= sg_n_count) {
        return;
    }
    const uint row_base = sg_m * 16u;
    const uint col_base = tgpig.x * bn + sg_n * 32u;
    if (row_base >= rows || col_base >= out_features) {
        return;
    }

    const uint words_per_row = in_features >> 2u;
    const uint groups_per_row = in_features >> 6u;
    const uint qid = uint(lane >> 2u);
    const uint cx = (qid & 2u) | uint(lane & 1u);
    const uint cy = (qid & 4u) | uint((lane >> 1u) & 3u);

    constexpr auto desc = matmul2d_descriptor(
        FRAG_M,
        FRAG_N,
        FRAG_K,
        false,
        true,
        false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;

    device const uint* w_ptr[4];
    #pragma unroll
    for (uint q = 0u; q < 4u; ++q) {
        const uint n_q = min(col_base + cy + 8u * q, out_features - 1u);
        w_ptr[q] = packed + ulong(n_q) * ulong(words_per_row) + ulong(cx * 4u);
    }

    const uint col_lane = col_base + uint(lane);
    const bool valid_col_lane = (col_lane < out_features);
    const ulong sb_off = ulong(valid_col_lane ? col_lane : (out_features - 1u)) * ulong(groups_per_row);
    device const ushort* s_lane_ptr = scales + sb_off;
    device const ushort* b_lane_ptr = biases + sb_off;

    const bool has_r0 = (row_base + cy < rows);
    const bool has_r1 = (row_base + cy + 8u < rows);
    device const half* a_ptr0 =
        x + ulong(min(row_base + cy, rows - 1u)) * ulong(in_features) + ulong(cx * 16u);
    device const half* a_ptr1 =
        x + ulong(min(row_base + cy + 8u, rows - 1u)) * ulong(in_features) + ulong(cx * 16u);

    using ct_a_t = decltype(op.template get_left_input_cooperative_tensor<half, half, float>());
    using ct_b_t = decltype(op.template get_right_input_cooperative_tensor<half, half, float>());
    auto ct_a = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto ct_b = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto acc = op.template get_destination_cooperative_tensor<ct_a_t, ct_b_t, float>();

    #define NN_Q8_SG_ZERO_ACC(I) acc[I] = 0.0f;
    NN_Q8_SG_ZERO_ACC(0)  NN_Q8_SG_ZERO_ACC(1)  NN_Q8_SG_ZERO_ACC(2)  NN_Q8_SG_ZERO_ACC(3)
    NN_Q8_SG_ZERO_ACC(4)  NN_Q8_SG_ZERO_ACC(5)  NN_Q8_SG_ZERO_ACC(6)  NN_Q8_SG_ZERO_ACC(7)
    NN_Q8_SG_ZERO_ACC(8)  NN_Q8_SG_ZERO_ACC(9)  NN_Q8_SG_ZERO_ACC(10) NN_Q8_SG_ZERO_ACC(11)
    NN_Q8_SG_ZERO_ACC(12) NN_Q8_SG_ZERO_ACC(13) NN_Q8_SG_ZERO_ACC(14) NN_Q8_SG_ZERO_ACC(15)
    #undef NN_Q8_SG_ZERO_ACC

    #define NN_Q8_SG_STEP(A_BASE, T_IDX, W0, W1, W2, W3, SC0, BI0, SC1, BI1, SC2, BI2, SC3, BI3) \
        { \
            const half4 db0 = nn_tensor_q8_unpack4((W0), (SC0), (BI0)); \
            const half4 db1 = nn_tensor_q8_unpack4((W1), (SC1), (BI1)); \
            const half4 db2 = nn_tensor_q8_unpack4((W2), (SC2), (BI2)); \
            const half4 db3 = nn_tensor_q8_unpack4((W3), (SC3), (BI3)); \
            ct_b[0]  = db0.x; ct_b[1]  = db0.y; ct_b[2]  = db0.z; ct_b[3]  = db0.w; \
            ct_b[4]  = db1.x; ct_b[5]  = db1.y; ct_b[6]  = db1.z; ct_b[7]  = db1.w; \
            ct_b[8]  = db2.x; ct_b[9]  = db2.y; ct_b[10] = db2.z; ct_b[11] = db2.w; \
            ct_b[12] = db3.x; ct_b[13] = db3.y; ct_b[14] = db3.z; ct_b[15] = db3.w; \
            const ulong a_off = (A_BASE) + ulong((T_IDX) * 4u); \
            const half4 a0 = has_r0 ? *reinterpret_cast<device const half4*>(a_ptr0 + a_off) : half4(0.0h); \
            const half4 a1 = has_r1 ? *reinterpret_cast<device const half4*>(a_ptr1 + a_off) : half4(0.0h); \
            ct_a[0] = a0.x; ct_a[1] = a0.y; ct_a[2] = a0.z; ct_a[3] = a0.w; \
            ct_a[4] = a1.x; ct_a[5] = a1.y; ct_a[6] = a1.z; ct_a[7] = a1.w; \
            op.run(ct_a, ct_b, acc); \
        }

    for (uint g = 0u; g < groups_per_row; ++g) {
        const ushort s_u16 = valid_col_lane ? s_lane_ptr[g] : ushort(0u);
        const ushort b_u16 = valid_col_lane ? b_lane_ptr[g] : ushort(0u);
        const ushort su0 = simd_shuffle(s_u16, ushort(cy));
        const ushort bu0 = simd_shuffle(b_u16, ushort(cy));
        const ushort su1 = simd_shuffle(s_u16, ushort(cy + 8u));
        const ushort bu1 = simd_shuffle(b_u16, ushort(cy + 8u));
        const ushort su2 = simd_shuffle(s_u16, ushort(cy + 16u));
        const ushort bu2 = simd_shuffle(b_u16, ushort(cy + 16u));
        const ushort su3 = simd_shuffle(s_u16, ushort(cy + 24u));
        const ushort bu3 = simd_shuffle(b_u16, ushort(cy + 24u));
        const half2 sc0 = half2(half(nn_tensor_bf16_to_f32(su0)));
        const half2 bi0 = half2(half(nn_tensor_bf16_to_f32(bu0)));
        const half2 sc1 = half2(half(nn_tensor_bf16_to_f32(su1)));
        const half2 bi1 = half2(half(nn_tensor_bf16_to_f32(bu1)));
        const half2 sc2 = half2(half(nn_tensor_bf16_to_f32(su2)));
        const half2 bi2 = half2(half(nn_tensor_bf16_to_f32(bu2)));
        const half2 sc3 = half2(half(nn_tensor_bf16_to_f32(su3)));
        const half2 bi3 = half2(half(nn_tensor_bf16_to_f32(bu3)));

        const ulong w_off = ulong(g * 16u);
        const uint4 wv0 = uint4(*reinterpret_cast<device const packed_uint4*>(w_ptr[0] + w_off));
        const uint4 wv1 = uint4(*reinterpret_cast<device const packed_uint4*>(w_ptr[1] + w_off));
        const uint4 wv2 = uint4(*reinterpret_cast<device const packed_uint4*>(w_ptr[2] + w_off));
        const uint4 wv3 = uint4(*reinterpret_cast<device const packed_uint4*>(w_ptr[3] + w_off));

        const ulong a_base = ulong(g * 64u);
        NN_Q8_SG_STEP(a_base, 0u, wv0.x, wv1.x, wv2.x, wv3.x, sc0, bi0, sc1, bi1, sc2, bi2, sc3, bi3)
        NN_Q8_SG_STEP(a_base, 1u, wv0.y, wv1.y, wv2.y, wv3.y, sc0, bi0, sc1, bi1, sc2, bi2, sc3, bi3)
        NN_Q8_SG_STEP(a_base, 2u, wv0.z, wv1.z, wv2.z, wv3.z, sc0, bi0, sc1, bi1, sc2, bi2, sc3, bi3)
        NN_Q8_SG_STEP(a_base, 3u, wv0.w, wv1.w, wv2.w, wv3.w, sc0, bi0, sc1, bi1, sc2, bi2, sc3, bi3)
    }
    #undef NN_Q8_SG_STEP

    const uint tile_cols = min(32u, out_features - col_base);
    const uint tile_rows = min(16u, rows - row_base);
    #pragma unroll
    for (uint r = 0u; r < 2u; ++r) {
        const uint r_local = r * 8u + cy;
        if (r_local >= tile_rows) {
            continue;
        }
        device float* row_out = out + ulong(row_base + r_local) * ulong(out_features) + ulong(col_base);
        #pragma unroll
        for (uint half_n = 0u; half_n < 2u; ++half_n) {
            const uint c_local = cx * 4u + half_n * 16u;
            const int e0 = int(half_n * 8u + r * 4u);
            if (((out_features & 3u) == 0u) && (c_local + 3u < tile_cols)) {
                *reinterpret_cast<device float4*>(row_out + c_local) =
                    float4(acc[e0 + 0], acc[e0 + 1], acc[e0 + 2], acc[e0 + 3]);
            } else {
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    if (c_local + j < tile_cols) {
                        row_out[c_local + j] = acc[e0 + int(j)];
                    }
                }
            }
        }
    }
}

/// Zero-staging Metal 4 direct device-memory mixed `10`-bit FP16 activation x BF16 weight -> FP32
/// matmul (`BM = 32, BN = 64, dynamic_extent, execution_simdgroups<4>`, full `16 x 32` Neural
/// Accelerator width per simdgroup, zero TG SRAM, zero barriers).
kernel void bf16_f16a_matmul_tensor(device const half* x [[buffer(0)]],
                                    device const bfloat* weight [[buffer(1)]],
                                    device float* out [[buffer(2)]],
                                    constant uint4& dims [[buffer(3)]],
                                    uint3 grid [[threadgroup_position_in_grid]]) {
    constexpr uint BM = 32u;
    constexpr uint BN = 64u;
    const uint rows = dims.x;
    const uint out_features = dims.y;
    const uint in_features = dims.z;
    const uint out_stride = (dims.w != 0u) ? dims.w : out_features;
    const uint col_base = grid.x * BN;
    const uint row_base = grid.y * BM;
    if (row_base >= rows || col_base >= out_features) {
        return;
    }

    constexpr auto descriptor = matmul2d_descriptor(
        BM,
        BN,
        static_cast<int>(dynamic_extent),
        false,
        true,
        false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<descriptor, execution_simdgroups<4>> op;

    const uint tile_rows = min(BM, rows - row_base);
    const uint tile_cols = min(BN, out_features - col_base);
    device half* x_tile = const_cast<device half*>(x) + ulong(row_base) * ulong(in_features);
    device bfloat* w_tile = const_cast<device bfloat*>(weight) + ulong(col_base) * ulong(in_features);
    auto lop = tensor(x_tile,
                      dextents<int32_t, 2>((int)in_features, (int)tile_rows),
                      array<int, 2>({1, (int)in_features}));
    auto rop = tensor(w_tile,
                      dextents<int32_t, 2>((int)in_features, (int)tile_cols),
                      array<int, 2>({1, (int)in_features}));
    auto tile = tensor(out + ulong(row_base) * ulong(out_stride) + col_base,
                       dextents<int32_t, 2>((int)tile_cols, (int)tile_rows),
                       array<int, 2>({1, (int)out_stride}));
    op.run(lop, rop, tile);
}

/// Batched (`grid.z = 0..gates`) zero-staging Metal 4 mixed FP16 activation x BF16 weight -> FP32
/// matmul (`BM = 32, BN = 64, dynamic_extent, execution_simdgroups<4>`, `128` threads/TG).
kernel void loop_down_bf16_f16a_batched_tensor(device const half* x [[buffer(0)]],
                                               device const bfloat* weight [[buffer(1)]],
                                               device float* out [[buffer(2)]],
                                               constant uint4& dims [[buffer(3)]],
                                               uint3 grid [[threadgroup_position_in_grid]]) {
    constexpr uint BM = 32u;
    constexpr uint BN = 64u;
    const uint rows = dims.x;
    const uint out_features = dims.y;
    const uint in_features = dims.z;
    const uint gates = dims.w;
    const uint g = grid.z;
    const uint col_base = grid.x * BN;
    const uint row_base = grid.y * BM;
    if (g >= gates || row_base >= rows || col_base >= out_features) {
        return;
    }

    constexpr auto descriptor = matmul2d_descriptor(
        BM,
        BN,
        static_cast<int>(dynamic_extent),
        false,
        true,
        false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<descriptor, execution_simdgroups<4>> op;

    const uint tile_rows = min(BM, rows - row_base);
    const uint tile_cols = min(BN, out_features - col_base);
    device half* xg = const_cast<device half*>(x) + ulong(g) * ulong(rows) * ulong(in_features);
    device bfloat* wg = const_cast<device bfloat*>(weight) + ulong(g) * ulong(out_features) * ulong(in_features);
    device float* outg = out + ulong(g) * ulong(rows) * ulong(out_features);
    auto lop = tensor(xg + ulong(row_base) * ulong(in_features),
                      dextents<int32_t, 2>((int)in_features, (int)tile_rows),
                      array<int, 2>({1, (int)in_features}));
    auto rop = tensor(wg + ulong(col_base) * ulong(in_features),
                      dextents<int32_t, 2>((int)in_features, (int)tile_cols),
                      array<int, 2>({1, (int)in_features}));
    auto tile = tensor(outg + ulong(row_base) * ulong(out_features) + col_base,
                       dextents<int32_t, 2>((int)tile_cols, (int)tile_rows),
                       array<int, 2>({1, (int)out_features}));
    op.run(lop, rop, tile);
}

/// Batched (`grid.z = 0..gates`) single-simdgroup Metal 4 mixed FP16 activation x BF16 weight -> FP32
/// matmul (`BM = 16, BN = 32, dynamic_extent, execution_simdgroup`, `32` threads/TG) for `16 <= rows <= 32`.
kernel void loop_down_bf16_f16a_batched_tensor_m16(device const half* x [[buffer(0)]],
                                                   device const bfloat* weight [[buffer(1)]],
                                                   device float* out [[buffer(2)]],
                                                   constant uint4& dims [[buffer(3)]],
                                                   uint3 grid [[threadgroup_position_in_grid]]) {
    constexpr uint BM = 16u;
    constexpr uint BN = 32u;
    const uint rows = dims.x;
    const uint out_features = dims.y;
    const uint in_features = dims.z;
    const uint gates = dims.w;
    const uint g = grid.z;
    const uint col_base = grid.x * BN;
    const uint row_base = grid.y * BM;
    if (g >= gates || row_base >= rows || col_base >= out_features) {
        return;
    }

    constexpr auto descriptor = matmul2d_descriptor(
        BM,
        BN,
        static_cast<int>(dynamic_extent),
        false,
        true,
        false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<descriptor, execution_simdgroup> op;

    const uint tile_rows = min(BM, rows - row_base);
    const uint tile_cols = min(BN, out_features - col_base);
    device half* xg = const_cast<device half*>(x) + ulong(g) * ulong(rows) * ulong(in_features);
    device bfloat* wg = const_cast<device bfloat*>(weight) + ulong(g) * ulong(out_features) * ulong(in_features);
    device float* outg = out + ulong(g) * ulong(rows) * ulong(out_features);
    auto lop = tensor(xg + ulong(row_base) * ulong(in_features),
                      dextents<int32_t, 2>((int)in_features, (int)tile_rows),
                      array<int, 2>({1, (int)in_features}));
    auto rop = tensor(wg + ulong(col_base) * ulong(in_features),
                      dextents<int32_t, 2>((int)in_features, (int)tile_cols),
                      array<int, 2>({1, (int)in_features}));
    auto tile = tensor(outg + ulong(row_base) * ulong(out_features) + col_base,
                       dextents<int32_t, 2>((int)tile_cols, (int)tile_rows),
                       array<int, 2>({1, (int)out_features}));
    op.run(lop, rop, tile);
}

struct LoopCtrlMixTensorParams {
    uint rows;
    uint hidden_size;
    uint rank;
    uint gates;
    uint shared_cur;
    uint pad0;
    uint pad1;
    uint pad2;
};

/// Batched (`grid.z = 0..gates`) zero-staging Metal 4 mixed FP16 activation x BF16 weight -> FP16
/// matmul (`BM = 32, BN = 64, dynamic_extent, execution_simdgroups<4>`, `128` threads/TG) with
/// FP32 accumulation, feeding `loop_controller_mix_bf16_f16a_batched_tensor` directly in `half`.
kernel void loop_down_bf16_f16a_batched_f16out_tensor(device const half* x [[buffer(0)]],
                                                      device const bfloat* weight [[buffer(1)]],
                                                      device half* out [[buffer(2)]],
                                                      constant uint4& dims [[buffer(3)]],
                                                      uint3 grid [[threadgroup_position_in_grid]]) {
    constexpr uint BM = 64u;
    constexpr uint BN = 32u;
    const uint rows = dims.x;
    const uint out_features = dims.y;
    const uint in_features = dims.z;
    const uint gates = dims.w;
    const uint g = grid.z;
    const uint col_base = grid.x * BN;
    const uint row_base = grid.y * BM;
    if (g >= gates || row_base >= rows || col_base >= out_features) {
        return;
    }

    constexpr auto descriptor = matmul2d_descriptor(
        BM,
        BN,
        static_cast<int>(dynamic_extent),
        false,
        true,
        false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<descriptor, execution_simdgroups<4>> op;

    const uint tile_rows = min(BM, rows - row_base);
    const uint tile_cols = min(BN, out_features - col_base);
    device half* xg = const_cast<device half*>(x) + ulong(g) * ulong(rows) * ulong(in_features);
    device bfloat* wg = const_cast<device bfloat*>(weight) + ulong(g) * ulong(out_features) * ulong(in_features);
    device half* outg = out + ulong(g) * ulong(rows) * ulong(out_features);
    auto lop = tensor(xg + ulong(row_base) * ulong(in_features),
                      dextents<int32_t, 2>((int)in_features, (int)tile_rows),
                      array<int, 2>({1, (int)in_features}));
    auto rop = tensor(wg + ulong(col_base) * ulong(in_features),
                      dextents<int32_t, 2>((int)in_features, (int)tile_cols),
                      array<int, 2>({1, (int)in_features}));
    auto acc = op.template get_destination_cooperative_tensor<decltype(lop), decltype(rop), float>();
    op.run(lop, rop, acc);
    #pragma unroll
    for (ushort i = 0; i + 3 < acc.get_capacity(); i += 4) {
        if (!acc.is_valid_element(i)) {
            continue;
        }
        auto idx0 = acc.get_multidimensional_index(i);
        const uint r = row_base + uint(idx0[1]);
        const uint c0 = col_base + uint(idx0[0]);
        if (r < rows) {
            if (((out_features & 3u) == 0u) && (c0 + 3u < out_features)) {
                *reinterpret_cast<device half4*>(outg + ulong(r) * ulong(out_features) + ulong(c0)) =
                    half4(
                        half(clamp(acc[i + 0], -65504.0f, 65504.0f)),
                        half(clamp(acc[i + 1], -65504.0f, 65504.0f)),
                        half(clamp(acc[i + 2], -65504.0f, 65504.0f)),
                        half(clamp(acc[i + 3], -65504.0f, 65504.0f)));
            } else {
                #pragma unroll
                for (ushort j = 0; j < 4; ++j) {
                    if (c0 + uint(j) < out_features) {
                        outg[ulong(r) * ulong(out_features) + ulong(c0 + uint(j))] =
                            half(clamp(acc[i + j], -65504.0f, 65504.0f));
                    }
                }
            }
        }
    }
}

/// Batched (`grid.z = 0..gates`) single-simdgroup Metal 4 mixed FP16 activation x BF16 weight -> FP16
/// matmul (`BM = 16, BN = 32, dynamic_extent, execution_simdgroup`, `32` threads/TG) with FP32
/// accumulation for `16 <= rows <= 32`.
kernel void loop_down_bf16_f16a_batched_f16out_tensor_m16(device const half* x [[buffer(0)]],
                                                          device const bfloat* weight [[buffer(1)]],
                                                          device half* out [[buffer(2)]],
                                                          constant uint4& dims [[buffer(3)]],
                                                          uint3 grid [[threadgroup_position_in_grid]]) {
    constexpr uint BM = 16u;
    constexpr uint BN = 32u;
    const uint rows = dims.x;
    const uint out_features = dims.y;
    const uint in_features = dims.z;
    const uint gates = dims.w;
    const uint g = grid.z;
    const uint col_base = grid.x * BN;
    const uint row_base = grid.y * BM;
    if (g >= gates || row_base >= rows || col_base >= out_features) {
        return;
    }

    constexpr auto descriptor = matmul2d_descriptor(
        BM,
        BN,
        static_cast<int>(dynamic_extent),
        false,
        true,
        false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<descriptor, execution_simdgroup> op;

    const uint tile_rows = min(BM, rows - row_base);
    const uint tile_cols = min(BN, out_features - col_base);
    device half* xg = const_cast<device half*>(x) + ulong(g) * ulong(rows) * ulong(in_features);
    device bfloat* wg = const_cast<device bfloat*>(weight) + ulong(g) * ulong(out_features) * ulong(in_features);
    device half* outg = out + ulong(g) * ulong(rows) * ulong(out_features);
    auto lop = tensor(xg + ulong(row_base) * ulong(in_features),
                      dextents<int32_t, 2>((int)in_features, (int)tile_rows),
                      array<int, 2>({1, (int)in_features}));
    auto rop = tensor(wg + ulong(col_base) * ulong(in_features),
                      dextents<int32_t, 2>((int)in_features, (int)tile_cols),
                      array<int, 2>({1, (int)in_features}));
    auto acc = op.template get_destination_cooperative_tensor<decltype(lop), decltype(rop), float>();
    op.run(lop, rop, acc);
    #pragma unroll
    for (ushort i = 0; i + 3 < acc.get_capacity(); i += 4) {
        if (!acc.is_valid_element(i)) {
            continue;
        }
        auto idx0 = acc.get_multidimensional_index(i);
        const uint r = row_base + uint(idx0[1]);
        const uint c0 = col_base + uint(idx0[0]);
        if (r < rows) {
            if (((out_features & 3u) == 0u) && (c0 + 3u < out_features)) {
                *reinterpret_cast<device half4*>(outg + ulong(r) * ulong(out_features) + ulong(c0)) =
                    half4(
                        half(clamp(acc[i + 0], -65504.0f, 65504.0f)),
                        half(clamp(acc[i + 1], -65504.0f, 65504.0f)),
                        half(clamp(acc[i + 2], -65504.0f, 65504.0f)),
                        half(clamp(acc[i + 3], -65504.0f, 65504.0f)));
            } else {
                #pragma unroll
                for (ushort j = 0; j < 4; ++j) {
                    if (c0 + uint(j) < out_features) {
                        outg[ulong(r) * ulong(out_features) + ulong(c0 + uint(j))] =
                            half(clamp(acc[i + j], -65504.0f, 65504.0f));
                    }
                }
            }
        }
    }
}

/// Batched (`grid.z = 0..gates`) zero-SRAM, zero-barrier Metal 4 TensorOps loop-controller
/// `forget + gain + tanh mix` (`BM = 32, BN = 64, dynamic_extent, execution_simdgroups<4>`, `128` threads/TG).
/// Streams `device half* gate` and `device bfloat* w_forget / w_gain` directly into register
/// `cooperative_tensor<..., float> acc_f, acc_g` and fuses `(1 - tanh(acc_f)) * cur + tanh(acc_g) * msg`.
kernel void loop_controller_mix_bf16_f16a_batched_tensor(
    device const float* cur [[buffer(0)]],
    device const float* msg [[buffer(1)]],
    device const half* gate [[buffer(2)]],
    device const bfloat* w_forget [[buffer(3)]],
    device const bfloat* w_gain [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant LoopCtrlMixTensorParams& p [[buffer(6)]],
    uint3 group [[threadgroup_position_in_grid]]) {
    constexpr uint BM = 32u;
    constexpr uint BN = 64u;
    constexpr uint SWIZZLE_M = 8u;
    const uint g = group.z;
    if (g >= p.gates) {
        return;
    }
    const uint grid_cols = (p.hidden_size + BN - 1u) / BN;
    const uint grid_rows = (p.rows + BM - 1u) / BM;
    if (group.x >= grid_cols || group.y >= grid_rows) {
        return;
    }
    const uint rg_base = (group.y / SWIZZLE_M) * SWIZZLE_M;
    const uint rg_len = min(SWIZZLE_M, grid_rows - rg_base);
    const uint local_id = (group.y - rg_base) * grid_cols + group.x;
    const uint col_base = (local_id / rg_len) * BN;
    const uint row_base = (rg_base + (local_id % rg_len)) * BM;
    if (col_base >= p.hidden_size || row_base >= p.rows) {
        return;
    }

    device const float* cur_g = (p.shared_cur != 0u)
        ? cur
        : (cur + ulong(g) * ulong(p.rows) * ulong(p.hidden_size));
    device const float* msg_g = msg + ulong(g) * ulong(p.rows) * ulong(p.hidden_size);
    device half* gate_g = const_cast<device half*>(gate) + ulong(g) * ulong(p.rows) * ulong(p.rank);
    device bfloat* wf_g = const_cast<device bfloat*>(w_forget) + ulong(g) * ulong(p.hidden_size) * ulong(p.rank);
    device bfloat* wg_g = const_cast<device bfloat*>(w_gain) + ulong(g) * ulong(p.hidden_size) * ulong(p.rank);
    device float* out_g = out + ulong(g) * ulong(p.rows) * ulong(p.hidden_size);

    constexpr auto descriptor = matmul2d_descriptor(
        BM,
        BN,
        static_cast<int>(dynamic_extent),
        false,
        true,
        false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<descriptor, execution_simdgroups<4>> op;

    const uint tile_rows = min(BM, p.rows - row_base);
    const uint tile_cols = min(BN, p.hidden_size - col_base);
    auto lop = tensor(gate_g + ulong(row_base) * ulong(p.rank),
                      dextents<int32_t, 2>((int)p.rank, (int)tile_rows),
                      array<int, 2>({1, (int)p.rank}));
    auto rop_f = tensor(wf_g + ulong(col_base) * ulong(p.rank),
                        dextents<int32_t, 2>((int)p.rank, (int)tile_cols),
                        array<int, 2>({1, (int)p.rank}));
    auto rop_g = tensor(wg_g + ulong(col_base) * ulong(p.rank),
                        dextents<int32_t, 2>((int)p.rank, (int)tile_cols),
                        array<int, 2>({1, (int)p.rank}));
    auto acc_f = op.template get_destination_cooperative_tensor<decltype(lop), decltype(rop_f), float>();
    auto acc_g = op.template get_destination_cooperative_tensor<decltype(lop), decltype(rop_g), float>();
    op.run(lop, rop_f, acc_f);
    op.run(lop, rop_g, acc_g);

    #pragma unroll
    for (ushort i = 0; i + 3 < acc_f.get_capacity(); i += 4) {
        if (!acc_f.is_valid_element(i)) {
            continue;
        }
        auto idx0 = acc_f.get_multidimensional_index(i);
        const uint r = row_base + uint(idx0[1]);
        const uint c0 = col_base + uint(idx0[0]);
        if (r < p.rows) {
            if (((p.hidden_size & 3u) == 0u) && (c0 + 3u < p.hidden_size)) {
                const ulong out_idx = ulong(r) * ulong(p.hidden_size) + ulong(c0);
                const float4 cur4 = *reinterpret_cast<device const float4*>(cur_g + out_idx);
                const float4 msg4 = *reinterpret_cast<device const float4*>(msg_g + out_idx);
                const float4 fg4 = float4(
                    1.0f - nn_tensor_tanh_clamped(acc_f[i + 0]),
                    1.0f - nn_tensor_tanh_clamped(acc_f[i + 1]),
                    1.0f - nn_tensor_tanh_clamped(acc_f[i + 2]),
                    1.0f - nn_tensor_tanh_clamped(acc_f[i + 3]));
                const float4 gn4 = float4(
                    nn_tensor_tanh_clamped(acc_g[i + 0]),
                    nn_tensor_tanh_clamped(acc_g[i + 1]),
                    nn_tensor_tanh_clamped(acc_g[i + 2]),
                    nn_tensor_tanh_clamped(acc_g[i + 3]));
                *reinterpret_cast<device float4*>(out_g + out_idx) = fma(fg4, cur4, gn4 * msg4);
            } else {
                #pragma unroll
                for (ushort j = 0; j < 4; ++j) {
                    const uint cj = c0 + uint(j);
                    if (cj < p.hidden_size) {
                        const ulong out_idx = ulong(r) * ulong(p.hidden_size) + ulong(cj);
                        const float forget = nn_tensor_tanh_clamped(acc_f[i + j]);
                        const float gain = nn_tensor_tanh_clamped(acc_g[i + j]);
                        out_g[out_idx] = fma(1.0f - forget, cur_g[out_idx], gain * msg_g[out_idx]);
                    }
                }
            }
        }
    }
}

/// Batched (`grid.z = 0..gates`) single-simdgroup Metal 4 TensorOps loop-controller
/// `forget + gain + tanh mix` (`BM = 16, BN = 32, dynamic_extent, execution_simdgroup`, `32` threads/TG)
/// for `16 <= rows <= 32`.
kernel void loop_controller_mix_bf16_f16a_batched_tensor_m16(
    device const float* cur [[buffer(0)]],
    device const float* msg [[buffer(1)]],
    device const half* gate [[buffer(2)]],
    device const bfloat* w_forget [[buffer(3)]],
    device const bfloat* w_gain [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant LoopCtrlMixTensorParams& p [[buffer(6)]],
    uint3 group [[threadgroup_position_in_grid]]) {
    constexpr uint BM = 16u;
    constexpr uint BN = 32u;
    const uint g = group.z;
    const uint col_base = group.x * BN;
    const uint row_base = group.y * BM;
    if (g >= p.gates || col_base >= p.hidden_size || row_base >= p.rows) {
        return;
    }

    device const float* cur_g = (p.shared_cur != 0u)
        ? cur
        : (cur + ulong(g) * ulong(p.rows) * ulong(p.hidden_size));
    device const float* msg_g = msg + ulong(g) * ulong(p.rows) * ulong(p.hidden_size);
    device half* gate_g = const_cast<device half*>(gate) + ulong(g) * ulong(p.rows) * ulong(p.rank);
    device bfloat* wf_g = const_cast<device bfloat*>(w_forget) + ulong(g) * ulong(p.hidden_size) * ulong(p.rank);
    device bfloat* wg_g = const_cast<device bfloat*>(w_gain) + ulong(g) * ulong(p.hidden_size) * ulong(p.rank);
    device float* out_g = out + ulong(g) * ulong(p.rows) * ulong(p.hidden_size);

    constexpr auto descriptor = matmul2d_descriptor(
        BM,
        BN,
        static_cast<int>(dynamic_extent),
        false,
        true,
        false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<descriptor, execution_simdgroup> op;

    const uint tile_rows = min(BM, p.rows - row_base);
    const uint tile_cols = min(BN, p.hidden_size - col_base);
    auto lop = tensor(gate_g + ulong(row_base) * ulong(p.rank),
                      dextents<int32_t, 2>((int)p.rank, (int)tile_rows),
                      array<int, 2>({1, (int)p.rank}));
    auto rop_f = tensor(wf_g + ulong(col_base) * ulong(p.rank),
                        dextents<int32_t, 2>((int)p.rank, (int)tile_cols),
                        array<int, 2>({1, (int)p.rank}));
    auto rop_g = tensor(wg_g + ulong(col_base) * ulong(p.rank),
                        dextents<int32_t, 2>((int)p.rank, (int)tile_cols),
                        array<int, 2>({1, (int)p.rank}));
    auto acc_f = op.template get_destination_cooperative_tensor<decltype(lop), decltype(rop_f), float>();
    auto acc_g = op.template get_destination_cooperative_tensor<decltype(lop), decltype(rop_g), float>();
    op.run(lop, rop_f, acc_f);
    op.run(lop, rop_g, acc_g);

    #pragma unroll
    for (ushort i = 0; i < acc_f.get_capacity(); ++i) {
        if (!acc_f.is_valid_element(i)) {
            continue;
        }
        auto idx = acc_f.get_multidimensional_index(i);
        const uint r = row_base + idx[1];
        const uint c = col_base + idx[0];
        if (r < p.rows && c < p.hidden_size) {
            const ulong out_idx = ulong(r) * ulong(p.hidden_size) + ulong(c);
            const float forget = nn_tensor_tanh_clamped(acc_f[i]);
            const float gain = nn_tensor_tanh_clamped(acc_g[i]);
            out_g[out_idx] = fma(1.0f - forget, cur_g[out_idx], gain * msg_g[out_idx]);
        }
    }
}

/// Zero-staging Metal 4 direct device-memory single-simdgroup mixed `10`-bit FP16 activation x BF16
/// weight -> FP32 matmul (`BM = 16, BN = 32, dynamic_extent, execution_simdgroup`, `32` threads/TG)
/// for ultra-narrow `out_features <= 32` (e.g., `N = 24`) and small prefill blocks (`rows <= 32`).
kernel void bf16_f16a_matmul_tensor_m64(device const half* x [[buffer(0)]],
                                        device const bfloat* weight [[buffer(1)]],
                                        device float* out [[buffer(2)]],
                                        constant uint4& dims [[buffer(3)]],
                                        uint3 grid [[threadgroup_position_in_grid]]) {
    constexpr uint BM = 16u;
    constexpr uint BN = 32u;
    const uint rows = dims.x;
    const uint out_features = dims.y;
    const uint in_features = dims.z;
    const uint out_stride = (dims.w != 0u) ? dims.w : out_features;
    const uint col_base = grid.x * BN;
    const uint row_base = grid.y * BM;
    if (row_base >= rows || col_base >= out_features) {
        return;
    }

    constexpr auto descriptor = matmul2d_descriptor(
        BM,
        BN,
        static_cast<int>(dynamic_extent),
        false,
        true,
        false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<descriptor, execution_simdgroup> op;

    const uint tile_rows = min(BM, rows - row_base);
    const uint tile_cols = min(BN, out_features - col_base);
    device half* x_tile = const_cast<device half*>(x) + ulong(row_base) * ulong(in_features);
    device bfloat* w_tile = const_cast<device bfloat*>(weight) + ulong(col_base) * ulong(in_features);
    auto lop = tensor(x_tile,
                      dextents<int32_t, 2>((int)in_features, (int)tile_rows),
                      array<int, 2>({1, (int)in_features}));
    auto rop = tensor(w_tile,
                      dextents<int32_t, 2>((int)in_features, (int)tile_cols),
                      array<int, 2>({1, (int)in_features}));
    auto tile = tensor(out + ulong(row_base) * ulong(out_stride) + col_base,
                       dextents<int32_t, 2>((int)tile_cols, (int)tile_rows),
                       array<int, 2>({1, (int)out_stride}));
    op.run(lop, rop, tile);
}

/// Zero-SRAM, zero-barrier, zero-conversion Apple10 narrow BF16 TensorOps matmul (`BM = 16, BN = 32, BK = 16`,
/// `1` simdgroup = `32` threads/TG). Streams FP32 activations (`float4 -> half4`) and BF16 weights
/// (`ushort4 -> half4`) directly into `execution_simdgroup` cooperative tensor registers, launching
/// `ceil(N / 32) * ceil(M / 16)` independent threadgroups to saturate all GPU cores on narrow `N <= 128`
/// without any `f32_to_f16` pass or threadgroup barriers.
kernel void bf16_f32a_matmul_tensor_s16(device const float* x [[buffer(0)]],
                                        device const ushort* weight [[buffer(1)]],
                                        device float* out [[buffer(2)]],
                                        constant uint4& dims [[buffer(3)]],
                                        uint2 tgpig [[threadgroup_position_in_grid]],
                                        ushort lane [[thread_index_in_simdgroup]]) {
    const uint rows = dims.x;
    const uint out_features = dims.y;
    const uint in_features = dims.z;
    const uint row_base = tgpig.y * 16u;
    const uint col_base = tgpig.x * 32u;
    if (row_base >= rows || col_base >= out_features) {
        return;
    }

    const uint qid = uint(lane >> 2u);
    const uint cx = (qid & 2u) | uint(lane & 1u);
    const uint cy = (qid & 4u) | uint((lane >> 1u) & 3u);

    constexpr auto desc = matmul2d_descriptor(
        16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_set = matmul2d_descriptor(
        16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;
    matmul2d<desc_set, execution_simdgroup> op_set;

    using ct_a_t = decltype(op.template get_left_input_cooperative_tensor<half, half, float>());
    using ct_b_t = decltype(op.template get_right_input_cooperative_tensor<half, half, float>());
    auto ct_a = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto ct_b = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto acc = op.template get_destination_cooperative_tensor<ct_a_t, ct_b_t, float>();

    const uint r0 = min(row_base + cy, rows - 1u);
    const uint r1 = min(row_base + cy + 8u, rows - 1u);
    device const float* x_ptr0 = x + ulong(r0) * ulong(in_features) + ulong(cx * 4u);
    device const float* x_ptr1 = x + ulong(r1) * ulong(in_features) + ulong(cx * 4u);

    device const ushort* w_ptr[4];
    #pragma unroll
    for (uint q = 0u; q < 4u; ++q) {
        const uint n_q = min(col_base + cy + 8u * q, out_features - 1u);
        w_ptr[q] = weight + ulong(n_q) * ulong(in_features) + ulong(cx * 4u);
    }

    const uint vec_end = in_features & ~15u;
    for (uint k0 = 0u; k0 < vec_end; k0 += 16u) {
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const ushort4 wu = ushort4(*reinterpret_cast<device const packed_ushort4*>(w_ptr[q] + ulong(k0)));
            const float4 wf = as_type<float4>(uint4(wu) << 16u);
            const half4 wh = half4(clamp(wf, float4(-65504.0f), float4(65504.0f)));
            const int base = q * 4;
            ct_b[base + 0] = wh.x;
            ct_b[base + 1] = wh.y;
            ct_b[base + 2] = wh.z;
            ct_b[base + 3] = wh.w;
        }
        const float4 xf0 = float4(*reinterpret_cast<device const packed_float4*>(x_ptr0 + ulong(k0)));
        const float4 xf1 = float4(*reinterpret_cast<device const packed_float4*>(x_ptr1 + ulong(k0)));
        const half4 xh0 = half4(clamp(xf0, float4(-65504.0f), float4(65504.0f)));
        const half4 xh1 = half4(clamp(xf1, float4(-65504.0f), float4(65504.0f)));
        ct_a[0] = xh0.x; ct_a[1] = xh0.y; ct_a[2] = xh0.z; ct_a[3] = xh0.w;
        ct_a[4] = xh1.x; ct_a[5] = xh1.y; ct_a[6] = xh1.z; ct_a[7] = xh1.w;
        if (k0 == 0u) {
            op_set.run(ct_a, ct_b, acc);
        } else {
            op.run(ct_a, ct_b, acc);
        }
    }

    if (vec_end < in_features) {
        const uint k_lane = vec_end + cx * 4u;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int base = q * 4;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const float wf = (k_lane + j < in_features)
                    ? nn_tensor_bf16_to_f32(w_ptr[q][ulong(vec_end + j)])
                    : 0.0f;
                ct_b[base + int(j)] = half(clamp(wf, -65504.0f, 65504.0f));
            }
        }
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const bool ok = (k_lane + j < in_features);
            ct_a[int(j)] = ok ? half(clamp(x_ptr0[ulong(vec_end + j)], -65504.0f, 65504.0f)) : half(0.0h);
            ct_a[4 + int(j)] = ok ? half(clamp(x_ptr1[ulong(vec_end + j)], -65504.0f, 65504.0f)) : half(0.0h);
        }
        if (vec_end == 0u) {
            op_set.run(ct_a, ct_b, acc);
        } else {
            op.run(ct_a, ct_b, acc);
        }
    }

    const uint tile_cols = min(32u, out_features - col_base);
    const uint tile_rows = min(16u, rows - row_base);
    auto dst = tensor(out + ulong(row_base) * ulong(out_features) + ulong(col_base),
                      dextents<int32_t, 2>((int)tile_cols, (int)tile_rows),
                      array<int, 2>({1, (int)out_features}));
    acc.store(dst);
}

/// Zero-staging Metal 4 direct device-memory BF16 x BF16 -> FP32 matmul.
/// Reads both activation and weight tensors directly from device memory at
/// ~60+ TFLOPS with zero threadgroup memory and zero barriers.
kernel void bf16_matmul_tensor(device const bfloat* x [[buffer(0)]],      // [padded rows, in]
                               device const bfloat* weight [[buffer(1)]], // [out, in]
                               device float* out [[buffer(2)]],           // [rows, out_stride]
                               constant uint4& dims [[buffer(3)]],        // (rows, out, in, out_stride)
                               uint3 grid [[threadgroup_position_in_grid]]) {
    constexpr uint BM = 64u;
    constexpr uint BN = 64u;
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

    constexpr auto descriptor = matmul2d_descriptor(
        BM,
        BN,
        static_cast<int>(dynamic_extent),
        false,
        true,
        false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<descriptor, execution_simdgroups<4>> op;

    const uint tile_rows = min(BM, rows - row_base);
    const uint tile_cols = min(BN, out_features - col_base);
    device bfloat* x_tile = const_cast<device bfloat*>(x) + ulong(row_base) * ulong(in_features);
    device bfloat* w_tile = const_cast<device bfloat*>(weight) + ulong(col_base) * ulong(in_features);
    auto lop = tensor(x_tile,
                      dextents<int32_t, 2>((int)in_features, (int)tile_rows),
                      array<int, 2>({1, (int)in_features}));
    auto rop = tensor(w_tile,
                      dextents<int32_t, 2>((int)in_features, (int)tile_cols),
                      array<int, 2>({1, (int)in_features}));
    auto tile = tensor(out + ulong(row_base) * ulong(out_stride) + col_base,
                       dextents<int32_t, 2>((int)tile_cols, (int)tile_rows),
                       array<int, 2>({1, (int)out_stride}));
    op.run(lop, rop, tile);
}

/// Zero-staging Metal 4 direct device-memory `32 x 64` BF16 x BF16 -> FP32 matmul for narrow-N /
/// small-M projections (`16 x 32` full Neural Accelerator width per simdgroup across 4 warps).
kernel void bf16_matmul_tensor_m32(device const bfloat* x [[buffer(0)]],      // [padded rows, in]
                                   device const bfloat* weight [[buffer(1)]], // [out, in]
                                   device float* out [[buffer(2)]],           // [rows, out_stride]
                                   constant uint4& dims [[buffer(3)]],        // (rows, out, in, out_stride)
                                   uint3 grid [[threadgroup_position_in_grid]]) {
    constexpr uint BM = 32u;
    constexpr uint BN = 64u;
    const uint rows = dims.x;
    const uint out_features = dims.y;
    const uint in_features = dims.z;
    const uint out_stride = (dims.w != 0u) ? dims.w : out_features;
    const uint col_base = grid.x * BN;
    const uint row_base = grid.y * BM;
    if (row_base >= rows || col_base >= out_features) {
        return;
    }

    constexpr auto descriptor = matmul2d_descriptor(
        BM,
        BN,
        static_cast<int>(dynamic_extent),
        false,
        true,
        false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<descriptor, execution_simdgroups<4>> op;

    const uint tile_rows = min(BM, rows - row_base);
    const uint tile_cols = min(BN, out_features - col_base);
    device bfloat* x_tile = const_cast<device bfloat*>(x) + ulong(row_base) * ulong(in_features);
    device bfloat* w_tile = const_cast<device bfloat*>(weight) + ulong(col_base) * ulong(in_features);
    auto lop = tensor(x_tile,
                      dextents<int32_t, 2>((int)in_features, (int)tile_rows),
                      array<int, 2>({1, (int)in_features}));
    auto rop = tensor(w_tile,
                      dextents<int32_t, 2>((int)in_features, (int)tile_cols),
                      array<int, 2>({1, (int)in_features}));
    auto tile = tensor(out + ulong(row_base) * ulong(out_stride) + col_base,
                       dextents<int32_t, 2>((int)tile_cols, (int)tile_rows),
                       array<int, 2>({1, (int)out_stride}));
    op.run(lop, rop, tile);
}

inline float nn_tensor_erf(float value) {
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

// Epilogue codes for fused dense BF16 Metal 4 TensorOps projections:
//   0 = Bias only
//   1 = Bias + GELU_tanh (block MLP fc1)
//   2 = Bias + GELU_erf  (merger fc1)
//   3 = Bias + Residual add (out += acc + bias, OutT == float)
//   4 = Bias + LayerScale + Residual add (out += scale * (acc + bias), OutT == float)
template <uint Epilogue, typename OutT, uint BM, uint BN>
inline void bf16_matmul_tensor_epilogue_impl(device const bfloat* x,
                                             device const bfloat* weight,
                                             device const float* bias,
                                             device const float* scale,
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

    // Static BK = 64 chunked accumulation when `in_features` is a multiple of 64
    // (1152, 1536, 4608) avoids per-load bounds checks; arbitrary tail widths
    // (4304 = 67*64 + 16) use dynamic_extent cleanly in one op (keeping a single
    // matmul2d op per branch avoids extra register pressure).
    if ((in_features & 63u) == 0u && tile_cols == BN) {
        constexpr uint BK = 64u;
        constexpr auto desc = matmul2d_descriptor(
            static_cast<int>(BM),
            static_cast<int>(BN),
            static_cast<int>(BK),
            false,
            true,
            false,
            matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroups<4>> op;
        auto a_full = tensor(x_tile,
                             dextents<int32_t, 2>((int)in_features, (int)BM),
                             array<int, 2>({1, (int)in_features}));
        auto b_full = tensor(w_tile,
                             dextents<int32_t, 2>((int)in_features, (int)BN),
                             array<int, 2>({1, (int)in_features}));
        auto a0 = a_full.template slice<BK, BM>(0, 0);
        auto b0 = b_full.template slice<BK, BN>(0, 0);
        auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
        #pragma unroll
        for (ushort i = 0; i < acc.get_capacity(); ++i) {
            acc[i] = 0.0f;
        }
        for (uint chunk = 0u; chunk < in_features; chunk += BK) {
            auto a_slice = a_full.template slice<BK, BM>((int)chunk, 0);
            auto b_slice = b_full.template slice<BK, BN>((int)chunk, 0);
            op.run(a_slice, b_slice, acc);
            threadgroup_barrier(mem_flags::mem_none);
        }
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
                v = 0.5f * v * (1.0f + nn_tensor_erf(v * 0.7071067811865476f));
            }
            device OutT* dst = out + ulong(r) * ulong(out_stride) + ulong(c);
            if constexpr (Epilogue == 3u) {
                *dst = *dst + v;
            } else if constexpr (Epilogue == 4u) {
                *dst = fma(scale[c], v, *dst);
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
            v = 0.5f * v * (1.0f + nn_tensor_erf(v * 0.7071067811865476f));
        }
        device OutT* dst = out + ulong(r) * ulong(out_stride) + ulong(c);
        if constexpr (Epilogue == 3u) {
            *dst = *dst + v;
        } else if constexpr (Epilogue == 4u) {
            *dst = fma(scale[c], v, *dst);
        } else {
            *dst = OutT(v);
        }
    }
}

kernel void bf16_matmul_tensor_bias_bf16(device const bfloat* x [[buffer(0)]],
                                         device const bfloat* weight [[buffer(1)]],
                                         device const float* bias [[buffer(2)]],
                                         device bfloat* out [[buffer(3)]],
                                         constant uint4& dims [[buffer(4)]],
                                         uint3 grid [[threadgroup_position_in_grid]]) {
    bf16_matmul_tensor_epilogue_impl<0u, bfloat, 64u, 128u>(x, weight, bias, bias, out, dims, grid);
}

kernel void bf16_matmul_tensor_bias_f32(device const bfloat* x [[buffer(0)]],
                                        device const bfloat* weight [[buffer(1)]],
                                        device const float* bias [[buffer(2)]],
                                        device float* out [[buffer(3)]],
                                        constant uint4& dims [[buffer(4)]],
                                        uint3 grid [[threadgroup_position_in_grid]]) {
    bf16_matmul_tensor_epilogue_impl<0u, float, 64u, 64u>(x, weight, bias, bias, out, dims, grid);
}

kernel void bf16_matmul_tensor_bias_residual_f32(device const bfloat* x [[buffer(0)]],
                                                 device const bfloat* weight [[buffer(1)]],
                                                 device const float* bias [[buffer(2)]],
                                                 device float* out [[buffer(3)]],
                                                 constant uint4& dims [[buffer(4)]],
                                                 uint3 grid [[threadgroup_position_in_grid]]) {
    bf16_matmul_tensor_epilogue_impl<3u, float, 64u, 64u>(x, weight, bias, bias, out, dims, grid);
}

kernel void bf16_matmul_tensor_bias_scaled_residual_f32(device const bfloat* x [[buffer(0)]],
                                                        device const bfloat* weight [[buffer(1)]],
                                                        device const float* bias [[buffer(2)]],
                                                        device const float* scale [[buffer(3)]],
                                                        device float* out [[buffer(4)]],
                                                        constant uint4& dims [[buffer(5)]],
                                                        uint3 grid [[threadgroup_position_in_grid]]) {
    bf16_matmul_tensor_epilogue_impl<4u, float, 64u, 64u>(x, weight, bias, scale, out, dims, grid);
}

kernel void bf16_matmul_tensor_bias_gelu_tanh_bf16(device const bfloat* x [[buffer(0)]],
                                                   device const bfloat* weight [[buffer(1)]],
                                                   device const float* bias [[buffer(2)]],
                                                   device bfloat* out [[buffer(3)]],
                                                   constant uint4& dims [[buffer(4)]],
                                                   uint3 grid [[threadgroup_position_in_grid]]) {
    bf16_matmul_tensor_epilogue_impl<1u, bfloat, 64u, 128u>(x, weight, bias, bias, out, dims, grid);
}

kernel void bf16_matmul_tensor_bias_gelu_erf_bf16(device const bfloat* x [[buffer(0)]],
                                                  device const bfloat* weight [[buffer(1)]],
                                                  device const float* bias [[buffer(2)]],
                                                  device bfloat* out [[buffer(3)]],
                                                  constant uint4& dims [[buffer(4)]],
                                                  uint3 grid [[threadgroup_position_in_grid]]) {
    bf16_matmul_tensor_epilogue_impl<2u, bfloat, 64u, 128u>(x, weight, bias, bias, out, dims, grid);
}

// Metal 4 `mpp::tensor_ops::matmul2d` bidirectional `cu_seqlens` FlashAttention-2.
//
// Reads head-major BF16 Q/K `[heads, padded_rows, DQ]` (DQ = ceil(D/16)*16) and
// V `[heads, padded_rows, D]` (tail rows zeroed by `vision_qkv_rope_bf16`), runs
// `32 x 128 x DQ` QK^T and `32 x D x 128` PV on 4 simdgroups (128 threads, 24.25 KiB
// TG SRAM), and stores normalized BF16 directly into row-major `[padded_64, heads * D]`.
template <ushort D, ushort DQ>
kernel void vision_seg_attention_tensor(device const bfloat* q_planes [[buffer(0)]],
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
    constexpr ushort Runs = N / (LanesPerRow * 4u); // 8 float4s = 32 keys per lane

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
        auto scores = qk.template get_destination_cooperative_tensor<decltype(q0), decltype(k0), float>();
        qk.run(q0, k0, scores);
        scores.store(s0);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float logits[Runs * 4u];
        float tile_max = -INFINITY;
        const bool full_valid = tg_single_seg && (tile_k_base >= tg_k_start)
            && (tile_k_base + uint(N) <= tg_k_end);
        if (full_valid) {
            #pragma unroll
            for (ushort r = 0; r < Runs; ++r) {
                const ushort run = r * LanesPerRow + part;
                const float4 sc = row_scores[run] * scale_log2;
                logits[r * 4u + 0u] = sc.x;
                logits[r * 4u + 1u] = sc.y;
                logits[r * 4u + 2u] = sc.z;
                logits[r * 4u + 3u] = sc.w;
                tile_max = max(tile_max, max(max(sc.x, sc.y), max(sc.z, sc.w)));
            }
        } else {
            #pragma unroll
            for (ushort r = 0; r < Runs; ++r) {
                const ushort run = r * LanesPerRow + part;
                const float4 sc = row_scores[run] * scale_log2;
                const uint k0_idx = tile_k_base + uint(run) * 4u;
                #pragma unroll
                for (ushort j = 0; j < 4u; ++j) {
                    const uint key = k0_idx + uint(j);
                    const float val = (my_found && key >= my_start && key < my_end) ? sc[j] : -INFINITY;
                    logits[r * 4u + j] = val;
                    tile_max = max(tile_max, val);
                }
            }
        }
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, 1));
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, 2));

        const float next_max = max(running_max, tile_max);
        const float rescale =
            (running_max == -INFINITY || next_max == -INFINITY) ? 0.0f : exp2(running_max - next_max);
        float tile_sum = 0.0f;
        #pragma unroll
        for (ushort r = 0; r < Runs; ++r) {
            float4 exps;
            #pragma unroll
            for (ushort j = 0; j < 4u; ++j) {
                const float lv = logits[r * 4u + j];
                const float e = (lv == -INFINITY || next_max == -INFINITY) ? 0.0f : exp2(lv - next_max);
                exps[j] = e;
                tile_sum += e;
            }
            row_probs[r * LanesPerRow + part] = bfloat4(exps);
        }
        tile_sum += simd_shuffle_xor(tile_sum, 1);
        tile_sum += simd_shuffle_xor(tile_sum, 2);
        running_sum = running_sum * rescale + tile_sum;
        running_max = next_max;
        if (part == 0u) {
            previous_scale[row] = rescale;
            row_sum[row] = running_sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (ushort i = 0; i < running.get_capacity(); ++i) {
            if (!running.is_valid_element(i)) {
                continue;
            }
            auto idx = running.get_multidimensional_index(i);
            running[i] *= previous_scale[idx[1]];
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

using VisionSegAttnTensorFn = void(device const bfloat*, device const bfloat*, device const bfloat*,
                                   device const uint*, device bfloat*, constant uint4&,
                                   uint2, uint);
template [[host_name("vision_seg_attention_tensor_d72")]] kernel VisionSegAttnTensorFn vision_seg_attention_tensor<72u, 80u>;
template [[host_name("vision_seg_attention_tensor_d64")]] kernel VisionSegAttnTensorFn vision_seg_attention_tensor<64u, 64u>;

/// Apple10 small-M (`rows = 4..=16`) native `simdgroup_matrix<bfloat, 8, 8>`
/// BF16 matmul with FP32 accumulation (`NT = 2`, `SK = 4`, 128 threads/TG).
/// Reaches ~555 GB/s (1.87x faster than FP32 `simdgroup_matrix<float, 8, 8>`)
/// with identical BF16 dynamic range and zero overflow risk.
kernel void bf16_matmul_bfloat_mma(device const float* x [[buffer(0)]],       // [rows, in]
                                   device const ushort* weight [[buffer(1)]], // [out, in] bf16
                                   device float* out [[buffer(2)]],           // [rows, out_stride]
                                   constant uint4& dims [[buffer(3)]],        // (rows, out, in, out_stride)
                                   uint2 group [[threadgroup_position_in_grid]],
                                   uint lane [[thread_index_in_threadgroup]]) {
    constexpr uint NT = 2u;
    constexpr uint SK = 4u;
    constexpr uint COLS = 8u * NT;

    const uint rows = dims.x;
    const uint out_features = dims.y;
    const uint in_features = dims.z;
    const uint out_stride = (dims.w != 0u) ? dims.w : out_features;

    const uint sg = lane >> 5u;
    const uint l = lane & 31u;
    const uint n0 = group.x * COLS;
    const uint r0 = group.y * 8u;
    if (n0 >= out_features || r0 >= rows) {
        return;
    }

    const uint fm = ((l >> 4u) << 2u) + ((l >> 1u) & 3u);
    const uint fn = (((l >> 3u) & 1u) << 2u) + ((l & 1u) << 1u);

    device const ushort* wptr[NT];
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) {
        const uint nr = min(n0 + 8u * t + fm, out_features - 1u);
        wptr[t] = weight + ulong(nr) * ulong(in_features) + ulong(4u * fn);
    }
    device const float* x0 =
        x + ulong(min(r0 + fn, rows - 1u)) * ulong(in_features) + ulong(4u * fm);
    device const float* x1 =
        x + ulong(min(r0 + fn + 1u, rows - 1u)) * ulong(in_features) + ulong(4u * fm);

    simdgroup_matrix<float, 8, 8> P[NT];
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) {
        P[t] = simdgroup_matrix<float, 8, 8>(0.0f);
    }

    for (uint k0 = sg * 32u; k0 < in_features; k0 += SK * 32u) {
        const float4 xa = *reinterpret_cast<device const float4*>(x0 + ulong(k0));
        const float4 xb = *reinterpret_cast<device const float4*>(x1 + ulong(k0));
        simdgroup_matrix<bfloat, 8, 8> b0, b1, b2, b3;
        reinterpret_cast<thread bfloat2&>(b0.thread_elements()) = bfloat2(bfloat(xa.x), bfloat(xb.x));
        reinterpret_cast<thread bfloat2&>(b1.thread_elements()) = bfloat2(bfloat(xa.y), bfloat(xb.y));
        reinterpret_cast<thread bfloat2&>(b2.thread_elements()) = bfloat2(bfloat(xa.z), bfloat(xb.z));
        reinterpret_cast<thread bfloat2&>(b3.thread_elements()) = bfloat2(bfloat(xa.w), bfloat(xb.w));
        #pragma unroll
        for (uint t = 0u; t < NT; ++t) {
            device const ushort* wp = wptr[t] + ulong(k0);
            const ushort4 w0 = *reinterpret_cast<device const ushort4*>(wp);
            const ushort4 w1 = *reinterpret_cast<device const ushort4*>(wp + 4u);
            simdgroup_matrix<bfloat, 8, 8> a0, a1, a2, a3;
            reinterpret_cast<thread bfloat2&>(a0.thread_elements()) =
                bfloat2(as_type<bfloat>(w0.x), as_type<bfloat>(w1.x));
            reinterpret_cast<thread bfloat2&>(a1.thread_elements()) =
                bfloat2(as_type<bfloat>(w0.y), as_type<bfloat>(w1.y));
            reinterpret_cast<thread bfloat2&>(a2.thread_elements()) =
                bfloat2(as_type<bfloat>(w0.z), as_type<bfloat>(w1.z));
            reinterpret_cast<thread bfloat2&>(a3.thread_elements()) =
                bfloat2(as_type<bfloat>(w0.w), as_type<bfloat>(w1.w));
            simdgroup_multiply_accumulate(P[t], a0, b0, P[t]);
            simdgroup_multiply_accumulate(P[t], a1, b1, P[t]);
            simdgroup_multiply_accumulate(P[t], a2, b2, P[t]);
            simdgroup_multiply_accumulate(P[t], a3, b3, P[t]);
        }
    }

    threadgroup float sp[SK * NT * 64u];
    const uint tg_base = sg * (NT * 64u);
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) {
        const float2 p = reinterpret_cast<thread float2&>(P[t].thread_elements());
        const uint c_local = 8u * t + fm;
        sp[tg_base + fn * COLS + c_local] = p.x;
        sp[tg_base + (fn + 1u) * COLS + c_local] = p.y;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = lane; i < NT * 64u; i += SK * 32u) {
        float v = 0.0f;
        #pragma unroll
        for (uint q = 0u; q < SK; ++q) {
            v += sp[q * (NT * 64u) + i];
        }
        const uint row = r0 + i / COLS;
        const uint n = n0 + i % COLS;
        if (row < rows && n < out_features) {
            out[ulong(row) * ulong(out_stride) + ulong(n)] = v;
        }
    }
}

// ---------------------------------------------------------------------------
// Apple10 Metal 4 W4A8 (`int8_t x int8_t -> int32_t`) affine Q4G64 prefill
// ---------------------------------------------------------------------------

constant uint W4A8_QUANT_THREADS = 128u;
constant uint W4A8_QUANT_GROUPS_PER_TG = W4A8_QUANT_THREADS / 16u;
constant uint W4A8_QUANT_ROWS_PER_TG = 4u;
constant int W4A8_FRAG_M = 16;
constant int W4A8_FRAG_N = 32;
constant int W4A8_FRAG_K = 16;
constant int W4A8_ELEMENTS = 16;

/// Quantize 4 contiguous floats owned by lane `sub` (`0..15`) within one
/// 64-element group `(row, g)` into pre-deinterleaved `int8_t` codes + `float2(s_x, sum_x)`.
///
/// Even `sub` (`2u`) and odd `sub` (`2u + 1`) exchange odd/even pairs so word `2u`
/// holds `(8u+0, 8u+2, 8u+4, 8u+6)` and word `2u+1` holds `(8u+1, 8u+3, 8u+5, 8u+7)`,
/// matching `(word >> (4 * (t & 1))) & 0x0f0f0f0fu` of MLX packed 4-bit weights directly.
inline void nn_w4a8_quantize_group64(float4 xv,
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

/// Dynamic per-row per-64-group FP32 -> INT8 quantizer (`codes` + `float2(s_x, sum_x)`).
kernel void f32_to_i8_g64(device const float* x [[buffer(0)]],      // [rows, cols]
                          device char* codes [[buffer(1)]],         // [rows, cols]
                          device float2* scales [[buffer(2)]],      // [cols / 64, storage_rows]
                          constant uint3& dims [[buffer(3)]],       // (rows, cols, storage_rows)
                          uint2 tgpig [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_threadgroup]]) {
    const uint rows = dims.x;
    const uint cols = dims.y;
    const uint storage_rows = dims.z;
    const uint g = tgpig.x * W4A8_QUANT_GROUPS_PER_TG + (lane >> 4u);
    const ushort sub = ushort(lane & 15u);
    if (g >= (cols >> 6u)) {
        return;
    }
    const uint r0 = tgpig.y * W4A8_QUANT_ROWS_PER_TG;
    const ulong col_off = ulong(g * 64u + uint(sub) * 4u);
    #pragma unroll
    for (uint r = 0u; r < W4A8_QUANT_ROWS_PER_TG; ++r) {
        const uint row = r0 + r;
        if (row >= rows) {
            break;
        }
        const float4 xv = *reinterpret_cast<device const float4*>(x + ulong(row) * ulong(cols) + col_off);
        nn_w4a8_quantize_group64(xv, row, cols, storage_rows, g, sub, codes, scales);
    }
}

/// Dynamic per-row per-64-group BF16 -> INT8 quantizer (`codes` + `float2(s_x, sum_x)`).
kernel void bf16_to_i8_g64(device const ushort* x [[buffer(0)]],    // [rows, cols] bf16
                           device char* codes [[buffer(1)]],        // [rows, cols]
                           device float2* scales [[buffer(2)]],     // [cols / 64, storage_rows]
                           constant uint3& dims [[buffer(3)]],      // (rows, cols, storage_rows)
                           uint2 tgpig [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_threadgroup]]) {
    const uint rows = dims.x;
    const uint cols = dims.y;
    const uint storage_rows = dims.z;
    const uint g = tgpig.x * W4A8_QUANT_GROUPS_PER_TG + (lane >> 4u);
    const ushort sub = ushort(lane & 15u);
    if (g >= (cols >> 6u)) {
        return;
    }
    const uint r0 = tgpig.y * W4A8_QUANT_ROWS_PER_TG;
    const ulong col_off = ulong(g * 64u + uint(sub) * 4u);
    #pragma unroll
    for (uint r = 0u; r < W4A8_QUANT_ROWS_PER_TG; ++r) {
        const uint row = r0 + r;
        if (row >= rows) {
            break;
        }
        const ushort4 xb = *reinterpret_cast<device const ushort4*>(x + ulong(row) * ulong(cols) + col_off);
        const float4 xv = as_type<float4>(uint4(xb) << 16u);
        nn_w4a8_quantize_group64(xv, row, cols, storage_rows, g, sub, codes, scales);
    }
}

/// Fused FP32 SwiGLU (`SiLU(gate) * linear`) -> per-64-group INT8 (`codes` + `scales`).
kernel void swiglu_f32_to_i8_g64(device const float* gate [[buffer(0)]],   // [rows, cols]
                                 device const float* linear [[buffer(1)]], // [rows, cols]
                                 device char* codes [[buffer(2)]],         // [rows, cols]
                                 device float2* scales [[buffer(3)]],      // [cols / 64, storage_rows]
                                 constant uint3& dims [[buffer(4)]],       // (rows, cols, storage_rows)
                                 uint2 tgpig [[threadgroup_position_in_grid]],
                                 uint lane [[thread_index_in_threadgroup]]) {
    const uint rows = dims.x;
    const uint cols = dims.y;
    const uint storage_rows = dims.z;
    const uint g = tgpig.x * W4A8_QUANT_GROUPS_PER_TG + (lane >> 4u);
    const ushort sub = ushort(lane & 15u);
    if (g >= (cols >> 6u)) {
        return;
    }
    const uint r0 = tgpig.y * W4A8_QUANT_ROWS_PER_TG;
    const ulong col_off = ulong(g * 64u + uint(sub) * 4u);
    #pragma unroll
    for (uint r = 0u; r < W4A8_QUANT_ROWS_PER_TG; ++r) {
        const uint row = r0 + r;
        if (row >= rows) {
            break;
        }
        const ulong base = ulong(row) * ulong(cols) + col_off;
        const float4 gv = *reinterpret_cast<device const float4*>(gate + base);
        const float4 uv = *reinterpret_cast<device const float4*>(linear + base);
        const float4 xv = (gv / (1.0f + exp(-gv))) * uv;
        nn_w4a8_quantize_group64(xv, row, cols, storage_rows, g, sub, codes, scales);
    }
}

/// Fused BF16 SwiGLU (`SiLU(gate_bf16) * linear_bf16`) -> per-64-group INT8 (`codes` + `scales`).
kernel void swiglu_bf16_to_i8_g64(device const ushort* gate [[buffer(0)]],   // [rows, cols] bf16
                                  device const ushort* linear [[buffer(1)]], // [rows, cols] bf16
                                  device char* codes [[buffer(2)]],          // [rows, cols]
                                  device float2* scales [[buffer(3)]],       // [cols / 64, storage_rows]
                                  constant uint3& dims [[buffer(4)]],        // (rows, cols, storage_rows)
                                  uint2 tgpig [[threadgroup_position_in_grid]],
                                  uint lane [[thread_index_in_threadgroup]]) {
    const uint rows = dims.x;
    const uint cols = dims.y;
    const uint storage_rows = dims.z;
    const uint g = tgpig.x * W4A8_QUANT_GROUPS_PER_TG + (lane >> 4u);
    const ushort sub = ushort(lane & 15u);
    if (g >= (cols >> 6u)) {
        return;
    }
    const uint r0 = tgpig.y * W4A8_QUANT_ROWS_PER_TG;
    const ulong col_off = ulong(g * 64u + uint(sub) * 4u);
    #pragma unroll
    for (uint r = 0u; r < W4A8_QUANT_ROWS_PER_TG; ++r) {
        const uint row = r0 + r;
        if (row >= rows) {
            break;
        }
        const ulong base = ulong(row) * ulong(cols) + col_off;
        const ushort4 gb = *reinterpret_cast<device const ushort4*>(gate + base);
        const ushort4 ub = *reinterpret_cast<device const ushort4*>(linear + base);
        const float4 gv = as_type<float4>(uint4(gb) << 16u);
        const float4 uv = as_type<float4>(uint4(ub) << 16u);
        const float4 xv = (gv / (1.0f + exp(-gv))) * uv;
        nn_w4a8_quantize_group64(xv, row, cols, storage_rows, g, sub, codes, scales);
    }
}

/// Fused attention output gate (`plain * sigmoid(gate)`) -> per-64-group INT8 (`codes` + `scales`).
kernel void mul_sigmoid_to_i8_g64(device const float* plain [[buffer(0)]],  // [rows, cols]
                                  device const float* gate [[buffer(1)]],   // [rows, cols]
                                  device char* codes [[buffer(2)]],         // [rows, cols]
                                  device float2* scales [[buffer(3)]],      // [cols / 64, storage_rows]
                                  constant uint3& dims [[buffer(4)]],       // (rows, cols, storage_rows)
                                  uint2 tgpig [[threadgroup_position_in_grid]],
                                  uint lane [[thread_index_in_threadgroup]]) {
    const uint rows = dims.x;
    const uint cols = dims.y;
    const uint storage_rows = dims.z;
    const uint g = tgpig.x * W4A8_QUANT_GROUPS_PER_TG + (lane >> 4u);
    const ushort sub = ushort(lane & 15u);
    if (g >= (cols >> 6u)) {
        return;
    }
    const uint r0 = tgpig.y * W4A8_QUANT_ROWS_PER_TG;
    const ulong col_off = ulong(g * 64u + uint(sub) * 4u);
    #pragma unroll
    for (uint r = 0u; r < W4A8_QUANT_ROWS_PER_TG; ++r) {
        const uint row = r0 + r;
        if (row >= rows) {
            break;
        }
        const ulong base = ulong(row) * ulong(cols) + col_off;
        const float4 pv = *reinterpret_cast<device const float4*>(plain + base);
        const float4 gv = *reinterpret_cast<device const float4*>(gate + base);
        const float4 xv = pv / (1.0f + exp(-gv));
        nn_w4a8_quantize_group64(xv, row, cols, storage_rows, g, sub, codes, scales);
    }
}

/// Lane `(x, y)` coordinate inside Apple10's `16x32x16` `int8` `matmul2d` fragment.
inline short2 nn_w4a8_coord(ushort lane) {
    const short qid = short(lane >> 2u);
    return short2(((qid & 2) | short(lane & 1u)) * 4, (qid & 4) | short((lane >> 1u) & 3u));
}

/// Map linear tile index `at` (`tgpig.y * WALK + tgpig.x`) onto `(col_tile, row_tile)`
/// in vertical strips of `WALK` row tiles per column tile so weight columns stay hot in GPU L2/SLC.
template <uint WALK>
inline uint2 nn_w4a8_walk(uint at, uint col_tiles, uint row_tiles) {
    const uint strip = at / (WALK * col_tiles);
    const uint rem = at - strip * (WALK * col_tiles);
    const uint strip_h = min(WALK, row_tiles - strip * WALK);
    return uint2(rem / strip_h, strip * WALK + (rem % strip_h));
}

/// Per-simdgroup `32x32` W4A8 (`int8 x int8 -> int32` per 64-group, folded in FP32)
/// cooperative tensor matmul over standard MLX affine Q4G64 weights (zero TG SRAM).
///
/// Used by high-reuse `128x32` (`4x1` simdgroups) prefill kernels where minimal
/// register pressure maximizes core occupancy (`~75.5 TFLOPS` on Apple10).
template <typename OutT>
inline void q4_matmul_tensor_w4a8_sg_prefill(device const char* codes,
                                             device const float2* x_scales,
                                             device const uint* packed,
                                             device const ushort* w_scales,
                                             device const ushort* w_biases,
                                             device OutT* out,
                                             uint rows,
                                             uint out_features,
                                             uint in_features,
                                             uint weight_in,
                                             uint storage_rows,
                                             uint row_base,
                                             uint col_base,
                                             ushort lane) {
    const uint words_per_row = weight_in >> 3u;
    const uint groups_per_row = weight_in >> 6u;
    const uint k_groups = in_features >> 6u;
    const short2 coord = nn_w4a8_coord(lane);
    const uint cx = uint(coord.x >> 2);
    const uint cy = uint(coord.y);

    constexpr auto desc_acc = matmul2d_descriptor(
        W4A8_FRAG_M,
        W4A8_FRAG_N,
        W4A8_FRAG_K,
        false,
        true,
        false,
        matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_set = matmul2d_descriptor(
        W4A8_FRAG_M,
        W4A8_FRAG_N,
        W4A8_FRAG_K,
        false,
        true,
        false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc_acc, execution_simdgroup> op;
    matmul2d<desc_set, execution_simdgroup> op_set;

    using ct_a_t = decltype(op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>());
    using ct_b_t = decltype(op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>());
    auto ct_a = op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto ct_b = op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto acc0 = op.template get_destination_cooperative_tensor<ct_a_t, ct_b_t, int32_t>();
    auto acc1 = op.template get_destination_cooperative_tensor<ct_a_t, ct_b_t, int32_t>();

    float cf[2][W4A8_ELEMENTS];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        #pragma unroll
        for (int e = 0; e < W4A8_ELEMENTS; ++e) {
            cf[i][e] = 0.0f;
        }
    }

    device const uint* w_ptr[4];
    #pragma unroll
    for (uint q = 0u; q < 4u; ++q) {
        const uint n_q = min(col_base + cy + 8u * q, out_features - 1u);
        w_ptr[q] = packed + ulong(n_q) * ulong(words_per_row) + ulong(cx * 2u);
    }

    const uint col_lane = col_base + uint(lane);
    const bool valid_col_lane = (col_lane < out_features);
    const ulong sb_off = ulong(valid_col_lane ? col_lane : (out_features - 1u)) * ulong(groups_per_row);
    device const ushort* s_lane_ptr = w_scales + sb_off;
    device const ushort* b_lane_ptr = w_biases + sb_off;

    const bool has_hf1 = (row_base + 16u < rows);
    const uint m00 = min(row_base + cy, rows - 1u);
    const uint m01 = min(row_base + cy + 8u, rows - 1u);
    const uint m10 = min(row_base + 16u + cy, rows - 1u);
    const uint m11 = min(row_base + 24u + cy, rows - 1u);

    device const char* a_ptr00 = codes + ulong(m00) * ulong(in_features) + ulong(cx * 16u);
    device const char* a_ptr01 = codes + ulong(m01) * ulong(in_features) + ulong(cx * 16u);
    device const char* a_ptr10 = codes + ulong(m10) * ulong(in_features) + ulong(cx * 16u);
    device const char* a_ptr11 = codes + ulong(m11) * ulong(in_features) + ulong(cx * 16u);

    ushort4 s_cache = ushort4(0u);
    ushort4 b_cache = ushort4(0u);
    for (uint g = 0u; g < k_groups; ++g) {
        if ((g & 3u) == 0u && valid_col_lane) {
            if (g + 3u < k_groups) {
                s_cache = ushort4(*reinterpret_cast<device const packed_ushort4*>(s_lane_ptr + g));
                b_cache = ushort4(*reinterpret_cast<device const packed_ushort4*>(b_lane_ptr + g));
            } else {
                s_cache = ushort4(
                    s_lane_ptr[g],
                    (g + 1u < k_groups) ? s_lane_ptr[g + 1u] : ushort(0u),
                    (g + 2u < k_groups) ? s_lane_ptr[g + 2u] : ushort(0u),
                    ushort(0u));
                b_cache = ushort4(
                    b_lane_ptr[g],
                    (g + 1u < k_groups) ? b_lane_ptr[g + 1u] : ushort(0u),
                    (g + 2u < k_groups) ? b_lane_ptr[g + 2u] : ushort(0u),
                    ushort(0u));
            }
        }
        const uint g_mod = g & 3u;
        const ushort s_u16 = (g_mod == 0u) ? s_cache.x : ((g_mod == 1u) ? s_cache.y : ((g_mod == 2u) ? s_cache.z : s_cache.w));
        const ushort b_u16 = (g_mod == 0u) ? b_cache.x : ((g_mod == 1u) ? b_cache.y : ((g_mod == 2u) ? b_cache.z : b_cache.w));
        const uint sb_lane = uint(s_u16) | (uint(b_u16) << 16u);

        uint2 wv[4];
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            wv[q] = *reinterpret_cast<device const uint2*>(w_ptr[q] + ulong(g * 8u));
        }

        #pragma unroll
        for (uint t = 0u; t < 4u; ++t) {
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const uint word = (t < 2u) ? wv[q].x : wv[q].y;
                const uint bits = (word >> (4u * (t & 1u))) & 0x0f0f0f0fu;
                const char4 quad = as_type<char4>(bits);
                const int base = q * 4;
                ct_b[base + 0] = quad.x;
                ct_b[base + 1] = quad.y;
                ct_b[base + 2] = quad.z;
                ct_b[base + 3] = quad.w;
            }

            const ulong a_off = ulong(g * 64u + t * 4u);
            {
                const char4 qa0 = as_type<char4>(*reinterpret_cast<device const uint*>(a_ptr00 + a_off));
                const char4 qa1 = as_type<char4>(*reinterpret_cast<device const uint*>(a_ptr01 + a_off));
                ct_a[0] = qa0.x; ct_a[1] = qa0.y; ct_a[2] = qa0.z; ct_a[3] = qa0.w;
                ct_a[4] = qa1.x; ct_a[5] = qa1.y; ct_a[6] = qa1.z; ct_a[7] = qa1.w;
                if (t == 0u) {
                    op_set.run(ct_a, ct_b, acc0);
                } else {
                    op.run(ct_a, ct_b, acc0);
                }
            }
            if (has_hf1) {
                const char4 qa0 = as_type<char4>(*reinterpret_cast<device const uint*>(a_ptr10 + a_off));
                const char4 qa1 = as_type<char4>(*reinterpret_cast<device const uint*>(a_ptr11 + a_off));
                ct_a[0] = qa0.x; ct_a[1] = qa0.y; ct_a[2] = qa0.z; ct_a[3] = qa0.w;
                ct_a[4] = qa1.x; ct_a[5] = qa1.y; ct_a[6] = qa1.z; ct_a[7] = qa1.w;
                if (t == 0u) {
                    op_set.run(ct_a, ct_b, acc1);
                } else {
                    op.run(ct_a, ct_b, acc1);
                }
            }
        }

        float sw[8];
        float bw[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint sb0 = simd_shuffle(sb_lane, ushort(coord.x + j));
            const uint sb1 = simd_shuffle(sb_lane, ushort(coord.x + 16 + j));
            sw[j] = as_type<float>(sb0 << 16u);
            bw[j] = as_type<float>(sb0 & 0xffff0000u);
            sw[j + 4] = as_type<float>(sb1 << 16u);
            bw[j + 4] = as_type<float>(sb1 & 0xffff0000u);
        }

        const ulong sc_base = ulong(g) * ulong(storage_rows);
        const float2 sa00 = x_scales[sc_base + ulong(m00)];
        const float2 sa01 = x_scales[sc_base + ulong(m01)];
        #pragma unroll
        for (int e = 0; e < W4A8_ELEMENTS; ++e) {
            const float2 sa = (((e & 7) >> 2) == 0) ? sa00 : sa01;
            const int c_idx = (e & 3) + ((e >> 3) << 2);
            cf[0][e] = fma(sa.x * sw[c_idx], float(acc0[e]), fma(bw[c_idx], sa.y, cf[0][e]));
        }

        if (has_hf1) {
            const float2 sa10 = x_scales[sc_base + ulong(m10)];
            const float2 sa11 = x_scales[sc_base + ulong(m11)];
            #pragma unroll
            for (int e = 0; e < W4A8_ELEMENTS; ++e) {
                const float2 sa = (((e & 7) >> 2) == 0) ? sa10 : sa11;
                const int c_idx = (e & 3) + ((e >> 3) << 2);
                cf[1][e] = fma(sa.x * sw[c_idx], float(acc1[e]), fma(bw[c_idx], sa.y, cf[1][e]));
            }
        }
    }

    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        if (i == 1 && !has_hf1) {
            continue;
        }
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const uint m = row_base + uint(i * 16 + r * 8) + cy;
            if (m >= rows) {
                continue;
            }
            #pragma unroll
            for (int half_n = 0; half_n < 2; ++half_n) {
                const uint n0 = col_base + uint(coord.x) + uint(half_n * 16);
                const int e0 = half_n * 8 + r * 4;
                if (((out_features & 3u) == 0u) && (n0 + 3u < out_features)) {
                    device OutT* dst = out + ulong(m) * ulong(out_features) + ulong(n0);
                    if constexpr (is_same_v<OutT, float>) {
                        *reinterpret_cast<device float4*>(dst) =
                            float4(cf[i][e0 + 0], cf[i][e0 + 1], cf[i][e0 + 2], cf[i][e0 + 3]);
                    } else {
                        *reinterpret_cast<device bfloat4*>(dst) = bfloat4(
                            bfloat(cf[i][e0 + 0]),
                            bfloat(cf[i][e0 + 1]),
                            bfloat(cf[i][e0 + 2]),
                            bfloat(cf[i][e0 + 3]));
                    }
                } else {
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j) {
                        if (n0 + j < out_features) {
                            out[ulong(m) * ulong(out_features) + ulong(n0 + j)] =
                                OutT(cf[i][e0 + int(j)]);
                        }
                    }
                }
            }
        }
    }
}

/// 2-group weight-pipelined, 128-bit `packed_uint4` activation-loaded W4A8
/// per-simdgroup matmul tuned for verify tiles (`m64`/`m32`), specialized at
/// compile time on `TWO_HF` so `M = 33..=64` has zero `has_hf1` branches or
/// register spills and `M <= 16` halves accumulator registers (`acc0`/`cf0` only).
template <typename OutT, bool TWO_HF>
inline void q4_matmul_tensor_w4a8_sg_verify(device const char* codes,
                                            device const float2* x_scales,
                                            device const uint* packed,
                                            device const ushort* w_scales,
                                            device const ushort* w_biases,
                                            device OutT* out,
                                            uint rows,
                                            uint out_features,
                                            uint in_features,
                                            uint weight_in,
                                            uint storage_rows,
                                            uint row_base,
                                            uint col_base,
                                            ushort lane) {
    const uint words_per_row = weight_in >> 3u;
    const uint groups_per_row = weight_in >> 6u;
    const uint k_groups = in_features >> 6u;
    const short2 coord = nn_w4a8_coord(lane);
    const uint cx = uint(coord.x >> 2);
    const uint cy = uint(coord.y);

    constexpr auto desc_acc = matmul2d_descriptor(
        W4A8_FRAG_M,
        W4A8_FRAG_N,
        W4A8_FRAG_K,
        false,
        true,
        false,
        matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_set = matmul2d_descriptor(
        W4A8_FRAG_M,
        W4A8_FRAG_N,
        W4A8_FRAG_K,
        false,
        true,
        false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc_acc, execution_simdgroup> op;
    matmul2d<desc_set, execution_simdgroup> op_set;

    using ct_a_t = decltype(op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>());
    using ct_b_t = decltype(op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>());
    auto ct_a = op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto ct_b = op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto acc0 = op.template get_destination_cooperative_tensor<ct_a_t, ct_b_t, int32_t>();

    float cf0[W4A8_ELEMENTS];
    #pragma unroll
    for (int e = 0; e < W4A8_ELEMENTS; ++e) {
        cf0[e] = 0.0f;
    }

    device const uint* w_ptr[4];
    #pragma unroll
    for (uint q = 0u; q < 4u; ++q) {
        const uint n_q = min(col_base + cy + 8u * q, out_features - 1u);
        w_ptr[q] = packed + ulong(n_q) * ulong(words_per_row) + ulong(cx * 2u);
    }

    const uint col_lane = col_base + uint(lane);
    const bool valid_col_lane = (col_lane < out_features);
    const ulong sb_off = ulong(valid_col_lane ? col_lane : (out_features - 1u)) * ulong(groups_per_row);
    device const ushort* s_lane_ptr = w_scales + sb_off;
    device const ushort* b_lane_ptr = w_biases + sb_off;

    const uint m00 = min(row_base + cy, rows - 1u);
    const uint m01 = min(row_base + cy + 8u, rows - 1u);
    device const char* a_ptr00 = codes + ulong(m00) * ulong(in_features) + ulong(cx * 16u);
    device const char* a_ptr01 = codes + ulong(m01) * ulong(in_features) + ulong(cx * 16u);

    if constexpr (!TWO_HF) {
        #define NN_W4A8_RUN_GROUP1(G_IDX, SB_VAL, WV_ARR) \
            { \
                const ulong a_base = ulong((G_IDX) * 64u); \
                const uint4 qa00 = uint4(*reinterpret_cast<device const packed_uint4*>(a_ptr00 + a_base)); \
                const uint4 qa01 = uint4(*reinterpret_cast<device const packed_uint4*>(a_ptr01 + a_base)); \
                const ulong sc_base = ulong((G_IDX)) * ulong(storage_rows); \
                const float2 sa00 = x_scales[sc_base + ulong(m00)]; \
                const float2 sa01 = x_scales[sc_base + ulong(m01)]; \
                _Pragma("unroll") \
                for (uint t = 0u; t < 4u; ++t) { \
                    _Pragma("unroll") \
                    for (int q = 0; q < 4; ++q) { \
                        const uint word = (t < 2u) ? (WV_ARR)[q].x : (WV_ARR)[q].y; \
                        const uint bits = (word >> (4u * (t & 1u))) & 0x0f0f0f0fu; \
                        const char4 quad = as_type<char4>(bits); \
                        const int base = q * 4; \
                        ct_b[base + 0] = quad.x; \
                        ct_b[base + 1] = quad.y; \
                        ct_b[base + 2] = quad.z; \
                        ct_b[base + 3] = quad.w; \
                    } \
                    const uint u0 = (t == 0u) ? qa00.x : ((t == 1u) ? qa00.y : ((t == 2u) ? qa00.z : qa00.w)); \
                    const uint u1 = (t == 0u) ? qa01.x : ((t == 1u) ? qa01.y : ((t == 2u) ? qa01.z : qa01.w)); \
                    const char4 c0 = as_type<char4>(u0); \
                    const char4 c1 = as_type<char4>(u1); \
                    ct_a[0] = c0.x; ct_a[1] = c0.y; ct_a[2] = c0.z; ct_a[3] = c0.w; \
                    ct_a[4] = c1.x; ct_a[5] = c1.y; ct_a[6] = c1.z; ct_a[7] = c1.w; \
                    if (t == 0u) { \
                        op_set.run(ct_a, ct_b, acc0); \
                    } else { \
                        op.run(ct_a, ct_b, acc0); \
                    } \
                } \
                float sw[8]; \
                float bw[8]; \
                _Pragma("unroll") \
                for (int j = 0; j < 4; ++j) { \
                    const uint sb0 = simd_shuffle((SB_VAL), ushort(coord.x + j)); \
                    const uint sb1 = simd_shuffle((SB_VAL), ushort(coord.x + 16 + j)); \
                    sw[j] = as_type<float>(sb0 << 16u); \
                    bw[j] = as_type<float>(sb0 & 0xffff0000u); \
                    sw[j + 4] = as_type<float>(sb1 << 16u); \
                    bw[j + 4] = as_type<float>(sb1 & 0xffff0000u); \
                } \
                _Pragma("unroll") \
                for (int e = 0; e < W4A8_ELEMENTS; ++e) { \
                    const float2 sa = (((e & 7) >> 2) == 0) ? sa00 : sa01; \
                    const int c_idx = (e & 3) + ((e >> 3) << 2); \
                    cf0[e] = fma(sa.x * sw[c_idx], float(acc0[e]), fma(bw[c_idx], sa.y, cf0[e])); \
                } \
            }

        ushort4 s_cache = ushort4(0u);
        ushort4 b_cache = ushort4(0u);
        uint g = 0u;
        for (; g + 1u < k_groups; g += 2u) {
            if ((g & 3u) == 0u && valid_col_lane) {
                if (g + 3u < k_groups) {
                    s_cache = ushort4(*reinterpret_cast<device const packed_ushort4*>(s_lane_ptr + g));
                    b_cache = ushort4(*reinterpret_cast<device const packed_ushort4*>(b_lane_ptr + g));
                } else {
                    s_cache = ushort4(
                        s_lane_ptr[g],
                        s_lane_ptr[g + 1u],
                        (g + 2u < k_groups) ? s_lane_ptr[g + 2u] : ushort(0u),
                        ushort(0u));
                    b_cache = ushort4(
                        b_lane_ptr[g],
                        b_lane_ptr[g + 1u],
                        (g + 2u < k_groups) ? b_lane_ptr[g + 2u] : ushort(0u),
                        ushort(0u));
                }
            }
            const bool hi_pair = ((g & 2u) != 0u);
            const uint sb_a = hi_pair
                ? (uint(s_cache.z) | (uint(b_cache.z) << 16u))
                : (uint(s_cache.x) | (uint(b_cache.x) << 16u));
            const uint sb_b = hi_pair
                ? (uint(s_cache.w) | (uint(b_cache.w) << 16u))
                : (uint(s_cache.y) | (uint(b_cache.y) << 16u));

            uint2 wa[4];
            uint2 wb[4];
            const ulong w_off_a = ulong(g * 8u);
            const ulong w_off_b = ulong((g + 1u) * 8u);
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                wa[q] = *reinterpret_cast<device const uint2*>(w_ptr[q] + w_off_a);
                wb[q] = *reinterpret_cast<device const uint2*>(w_ptr[q] + w_off_b);
            }
            NN_W4A8_RUN_GROUP1(g, sb_a, wa)
            NN_W4A8_RUN_GROUP1(g + 1u, sb_b, wb)
        }
        if (g < k_groups) {
            const ushort s_u16 = valid_col_lane ? s_lane_ptr[g] : ushort(0u);
            const ushort b_u16 = valid_col_lane ? b_lane_ptr[g] : ushort(0u);
            const uint sb_lane = uint(s_u16) | (uint(b_u16) << 16u);
            uint2 wv[4];
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                wv[q] = *reinterpret_cast<device const uint2*>(w_ptr[q] + ulong(g * 8u));
            }
            NN_W4A8_RUN_GROUP1(g, sb_lane, wv)
        }
        #undef NN_W4A8_RUN_GROUP1

        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const uint m = row_base + uint(r * 8) + cy;
            if (m >= rows) {
                continue;
            }
            #pragma unroll
            for (int half_n = 0; half_n < 2; ++half_n) {
                const uint n0 = col_base + uint(coord.x) + uint(half_n * 16);
                const int e0 = half_n * 8 + r * 4;
                if (((out_features & 3u) == 0u) && (n0 + 3u < out_features)) {
                    device OutT* dst = out + ulong(m) * ulong(out_features) + ulong(n0);
                    if constexpr (is_same_v<OutT, float>) {
                        *reinterpret_cast<device float4*>(dst) =
                            float4(cf0[e0 + 0], cf0[e0 + 1], cf0[e0 + 2], cf0[e0 + 3]);
                    } else {
                        *reinterpret_cast<device bfloat4*>(dst) = bfloat4(
                            bfloat(cf0[e0 + 0]),
                            bfloat(cf0[e0 + 1]),
                            bfloat(cf0[e0 + 2]),
                            bfloat(cf0[e0 + 3]));
                    }
                } else {
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j) {
                        if (n0 + j < out_features) {
                            out[ulong(m) * ulong(out_features) + ulong(n0 + j)] =
                                OutT(cf0[e0 + int(j)]);
                        }
                    }
                }
            }
        }
        return;
    }

    auto acc1 = op.template get_destination_cooperative_tensor<ct_a_t, ct_b_t, int32_t>();
    float cf1[W4A8_ELEMENTS];
    #pragma unroll
    for (int e = 0; e < W4A8_ELEMENTS; ++e) {
        cf1[e] = 0.0f;
    }

    const uint m10 = min(row_base + 16u + cy, rows - 1u);
    const uint m11 = min(row_base + 24u + cy, rows - 1u);
    device const char* a_ptr10 = codes + ulong(m10) * ulong(in_features) + ulong(cx * 16u);
    device const char* a_ptr11 = codes + ulong(m11) * ulong(in_features) + ulong(cx * 16u);

    #define NN_W4A8_RUN_GROUP2(G_IDX, SB_VAL, WV_ARR) \
        { \
            const ulong a_base = ulong((G_IDX) * 64u); \
            const uint4 qa00 = uint4(*reinterpret_cast<device const packed_uint4*>(a_ptr00 + a_base)); \
            const uint4 qa01 = uint4(*reinterpret_cast<device const packed_uint4*>(a_ptr01 + a_base)); \
            const uint4 qa10 = uint4(*reinterpret_cast<device const packed_uint4*>(a_ptr10 + a_base)); \
            const uint4 qa11 = uint4(*reinterpret_cast<device const packed_uint4*>(a_ptr11 + a_base)); \
            _Pragma("unroll") \
            for (uint t = 0u; t < 4u; ++t) { \
                _Pragma("unroll") \
                for (int q = 0; q < 4; ++q) { \
                    const uint word = (t < 2u) ? (WV_ARR)[q].x : (WV_ARR)[q].y; \
                    const uint bits = (word >> (4u * (t & 1u))) & 0x0f0f0f0fu; \
                    const char4 quad = as_type<char4>(bits); \
                    const int base = q * 4; \
                    ct_b[base + 0] = quad.x; \
                    ct_b[base + 1] = quad.y; \
                    ct_b[base + 2] = quad.z; \
                    ct_b[base + 3] = quad.w; \
                } \
                { \
                    const uint u0 = (t == 0u) ? qa00.x : ((t == 1u) ? qa00.y : ((t == 2u) ? qa00.z : qa00.w)); \
                    const uint u1 = (t == 0u) ? qa01.x : ((t == 1u) ? qa01.y : ((t == 2u) ? qa01.z : qa01.w)); \
                    const char4 c0 = as_type<char4>(u0); \
                    const char4 c1 = as_type<char4>(u1); \
                    ct_a[0] = c0.x; ct_a[1] = c0.y; ct_a[2] = c0.z; ct_a[3] = c0.w; \
                    ct_a[4] = c1.x; ct_a[5] = c1.y; ct_a[6] = c1.z; ct_a[7] = c1.w; \
                    if (t == 0u) { \
                        op_set.run(ct_a, ct_b, acc0); \
                    } else { \
                        op.run(ct_a, ct_b, acc0); \
                    } \
                } \
                { \
                    const uint u0 = (t == 0u) ? qa10.x : ((t == 1u) ? qa10.y : ((t == 2u) ? qa10.z : qa10.w)); \
                    const uint u1 = (t == 0u) ? qa11.x : ((t == 1u) ? qa11.y : ((t == 2u) ? qa11.z : qa11.w)); \
                    const char4 c0 = as_type<char4>(u0); \
                    const char4 c1 = as_type<char4>(u1); \
                    ct_a[0] = c0.x; ct_a[1] = c0.y; ct_a[2] = c0.z; ct_a[3] = c0.w; \
                    ct_a[4] = c1.x; ct_a[5] = c1.y; ct_a[6] = c1.z; ct_a[7] = c1.w; \
                    if (t == 0u) { \
                        op_set.run(ct_a, ct_b, acc1); \
                    } else { \
                        op.run(ct_a, ct_b, acc1); \
                    } \
                } \
            } \
            const ulong sc_base = ulong((G_IDX)) * ulong(storage_rows); \
            const float2 sa00 = x_scales[sc_base + ulong(m00)]; \
            const float2 sa01 = x_scales[sc_base + ulong(m01)]; \
            const float2 sa10 = x_scales[sc_base + ulong(m10)]; \
            const float2 sa11 = x_scales[sc_base + ulong(m11)]; \
            float sw[8]; \
            float bw[8]; \
            _Pragma("unroll") \
            for (int j = 0; j < 4; ++j) { \
                const uint sb0 = simd_shuffle((SB_VAL), ushort(coord.x + j)); \
                const uint sb1 = simd_shuffle((SB_VAL), ushort(coord.x + 16 + j)); \
                sw[j] = as_type<float>(sb0 << 16u); \
                bw[j] = as_type<float>(sb0 & 0xffff0000u); \
                sw[j + 4] = as_type<float>(sb1 << 16u); \
                bw[j + 4] = as_type<float>(sb1 & 0xffff0000u); \
            } \
            _Pragma("unroll") \
            for (int e = 0; e < W4A8_ELEMENTS; ++e) { \
                const float2 sa = (((e & 7) >> 2) == 0) ? sa00 : sa01; \
                const int c_idx = (e & 3) + ((e >> 3) << 2); \
                cf0[e] = fma(sa.x * sw[c_idx], float(acc0[e]), fma(bw[c_idx], sa.y, cf0[e])); \
            } \
            _Pragma("unroll") \
            for (int e = 0; e < W4A8_ELEMENTS; ++e) { \
                const float2 sa = (((e & 7) >> 2) == 0) ? sa10 : sa11; \
                const int c_idx = (e & 3) + ((e >> 3) << 2); \
                cf1[e] = fma(sa.x * sw[c_idx], float(acc1[e]), fma(bw[c_idx], sa.y, cf1[e])); \
            } \
        }

    ushort4 s_cache = ushort4(0u);
    ushort4 b_cache = ushort4(0u);
    uint g = 0u;
    for (; g + 1u < k_groups; g += 2u) {
        if ((g & 3u) == 0u && valid_col_lane) {
            if (g + 3u < k_groups) {
                s_cache = ushort4(*reinterpret_cast<device const packed_ushort4*>(s_lane_ptr + g));
                b_cache = ushort4(*reinterpret_cast<device const packed_ushort4*>(b_lane_ptr + g));
            } else {
                s_cache = ushort4(
                    s_lane_ptr[g],
                    s_lane_ptr[g + 1u],
                    (g + 2u < k_groups) ? s_lane_ptr[g + 2u] : ushort(0u),
                    ushort(0u));
                b_cache = ushort4(
                    b_lane_ptr[g],
                    b_lane_ptr[g + 1u],
                    (g + 2u < k_groups) ? b_lane_ptr[g + 2u] : ushort(0u),
                    ushort(0u));
            }
        }
        const bool hi_pair = ((g & 2u) != 0u);
        const uint sb_a = hi_pair
            ? (uint(s_cache.z) | (uint(b_cache.z) << 16u))
            : (uint(s_cache.x) | (uint(b_cache.x) << 16u));
        const uint sb_b = hi_pair
            ? (uint(s_cache.w) | (uint(b_cache.w) << 16u))
            : (uint(s_cache.y) | (uint(b_cache.y) << 16u));

        uint2 wa[4];
        uint2 wb[4];
        const ulong w_off_a = ulong(g * 8u);
        const ulong w_off_b = ulong((g + 1u) * 8u);
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            wa[q] = *reinterpret_cast<device const uint2*>(w_ptr[q] + w_off_a);
            wb[q] = *reinterpret_cast<device const uint2*>(w_ptr[q] + w_off_b);
        }
        NN_W4A8_RUN_GROUP2(g, sb_a, wa)
        NN_W4A8_RUN_GROUP2(g + 1u, sb_b, wb)
    }
    if (g < k_groups) {
        const ushort s_u16 = valid_col_lane ? s_lane_ptr[g] : ushort(0u);
        const ushort b_u16 = valid_col_lane ? b_lane_ptr[g] : ushort(0u);
        const uint sb_lane = uint(s_u16) | (uint(b_u16) << 16u);
        uint2 wv[4];
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            wv[q] = *reinterpret_cast<device const uint2*>(w_ptr[q] + ulong(g * 8u));
        }
        NN_W4A8_RUN_GROUP2(g, sb_lane, wv)
    }
    #undef NN_W4A8_RUN_GROUP2

    #define NN_W4A8_STORE_HF(HF_ROW_BASE, CF_ARR) \
        _Pragma("unroll") \
        for (int r = 0; r < 2; ++r) { \
            const uint m = (HF_ROW_BASE) + uint(r * 8) + cy; \
            if (m >= rows) { \
                continue; \
            } \
            _Pragma("unroll") \
            for (int half_n = 0; half_n < 2; ++half_n) { \
                const uint n0 = col_base + uint(coord.x) + uint(half_n * 16); \
                const int e0 = half_n * 8 + r * 4; \
                if (((out_features & 3u) == 0u) && (n0 + 3u < out_features)) { \
                    device OutT* dst = out + ulong(m) * ulong(out_features) + ulong(n0); \
                    if constexpr (is_same_v<OutT, float>) { \
                        *reinterpret_cast<device float4*>(dst) = \
                            float4((CF_ARR)[e0 + 0], (CF_ARR)[e0 + 1], (CF_ARR)[e0 + 2], (CF_ARR)[e0 + 3]); \
                    } else { \
                        *reinterpret_cast<device bfloat4*>(dst) = bfloat4( \
                            bfloat((CF_ARR)[e0 + 0]), \
                            bfloat((CF_ARR)[e0 + 1]), \
                            bfloat((CF_ARR)[e0 + 2]), \
                            bfloat((CF_ARR)[e0 + 3])); \
                    } \
                } else { \
                    _Pragma("unroll") \
                    for (uint j = 0u; j < 4u; ++j) { \
                        if (n0 + j < out_features) { \
                            out[ulong(m) * ulong(out_features) + ulong(n0 + j)] = \
                                OutT((CF_ARR)[e0 + int(j)]); \
                        } \
                    } \
                } \
            } \
        }
    NN_W4A8_STORE_HF(row_base, cf0)
    NN_W4A8_STORE_HF(row_base + 16u, cf1)
    #undef NN_W4A8_STORE_HF
}

template <typename OutT, uint SG_M, uint SG_N, uint WALK, bool PIPELINE2 = false>
inline void q4_matmul_tensor_w4a8_entry(device const char* codes,
                                        device const float2* x_scales,
                                        device const uint* packed,
                                        device const ushort* w_scales,
                                        device const ushort* w_biases,
                                        device OutT* out,
                                        constant uint4& dims,
                                        constant uint& storage_rows,
                                        uint2 tgpig,
                                        ushort lane,
                                        ushort sg) {
    constexpr uint BM = 32u * SG_M;
    constexpr uint BN = 32u * SG_N;
    const uint rows = dims.x;
    const uint out_features = dims.y;
    const uint in_features = dims.z;
    const uint weight_in = (dims.w == 0u) ? in_features : dims.w;
    const uint col_tiles = (out_features + BN - 1u) / BN;
    const uint row_tiles = (rows + BM - 1u) / BM;
    const uint at = tgpig.y * WALK + tgpig.x;
    if (at >= col_tiles * row_tiles) {
        return;
    }
    const uint2 tile = nn_w4a8_walk<WALK>(at, col_tiles, row_tiles);
    const uint sg_m = uint(sg) / SG_N;
    const uint sg_n = uint(sg) % SG_N;
    const uint row_base = tile.y * BM + sg_m * 32u;
    const uint col_base = tile.x * BN + sg_n * 32u;
    if (row_base >= rows || col_base >= out_features) {
        return;
    }
    if constexpr (PIPELINE2) {
        if (row_base + 16u < rows) {
            q4_matmul_tensor_w4a8_sg_verify<OutT, true>(
                codes,
                x_scales,
                packed,
                w_scales,
                w_biases,
                out,
                rows,
                out_features,
                in_features,
                weight_in,
                storage_rows,
                row_base,
                col_base,
                lane);
        } else {
            q4_matmul_tensor_w4a8_sg_verify<OutT, false>(
                codes,
                x_scales,
                packed,
                w_scales,
                w_biases,
                out,
                rows,
                out_features,
                in_features,
                weight_in,
                storage_rows,
                row_base,
                col_base,
                lane);
        }
    } else {
        q4_matmul_tensor_w4a8_sg_prefill<OutT>(
            codes,
            x_scales,
            packed,
            w_scales,
            w_biases,
            out,
            rows,
            out_features,
            in_features,
            weight_in,
            storage_rows,
            row_base,
            col_base,
            lane);
    }
}

/// High-reuse `128x32` (`4x1` simdgroups, `128` threads) W4A8 Q4G64 TensorOps matmul -> FP32.
kernel void q4_matmul_tensor_w4a8(device const char* codes [[buffer(0)]],        // [rows, in]
                                  device const float2* x_scales [[buffer(1)]],   // [in / 64, storage_rows]
                                  device const uint* packed [[buffer(2)]],       // [out, weight_in / 8]
                                  device const ushort* w_scales [[buffer(3)]],   // [out, weight_in / 64]
                                  device const ushort* w_biases [[buffer(4)]],   // [out, weight_in / 64]
                                  device float* out [[buffer(5)]],               // [rows, out]
                                  constant uint4& dims [[buffer(6)]],            // (rows, out, in, weight_in)
                                  constant uint& storage_rows [[buffer(7)]],
                                  uint2 tgpig [[threadgroup_position_in_grid]],
                                  ushort lane [[thread_index_in_simdgroup]],
                                  ushort sg [[simdgroup_index_in_threadgroup]]) {
    q4_matmul_tensor_w4a8_entry<float, 4u, 1u, 16u, false>(
        codes, x_scales, packed, w_scales, w_biases, out, dims, storage_rows, tgpig, lane, sg);
}

/// High-reuse `128x32` (`4x1` simdgroups, `128` threads) W4A8 Q4G64 TensorOps matmul -> BF16.
kernel void q4_matmul_tensor_w4a8_bf16(device const char* codes [[buffer(0)]],        // [rows, in]
                                       device const float2* x_scales [[buffer(1)]],   // [in / 64, storage_rows]
                                       device const uint* packed [[buffer(2)]],       // [out, weight_in / 8]
                                       device const ushort* w_scales [[buffer(3)]],   // [out, weight_in / 64]
                                       device const ushort* w_biases [[buffer(4)]],   // [out, weight_in / 64]
                                       device bfloat* out [[buffer(5)]],              // [rows, out] bf16
                                       constant uint4& dims [[buffer(6)]],            // (rows, out, in, weight_in)
                                       constant uint& storage_rows [[buffer(7)]],
                                       uint2 tgpig [[threadgroup_position_in_grid]],
                                       ushort lane [[thread_index_in_simdgroup]],
                                       ushort sg [[simdgroup_index_in_threadgroup]]) {
    q4_matmul_tensor_w4a8_entry<bfloat, 4u, 1u, 16u, false>(
        codes, x_scales, packed, w_scales, w_biases, out, dims, storage_rows, tgpig, lane, sg);
}

/// Medium-M `64x64` (`2x2` simdgroups, `128` threads) W4A8 Q4G64 TensorOps matmul -> FP32.
kernel void q4_matmul_tensor_w4a8_m64(device const char* codes [[buffer(0)]],        // [rows, in]
                                      device const float2* x_scales [[buffer(1)]],   // [in / 64, storage_rows]
                                      device const uint* packed [[buffer(2)]],       // [out, weight_in / 8]
                                      device const ushort* w_scales [[buffer(3)]],   // [out, weight_in / 64]
                                      device const ushort* w_biases [[buffer(4)]],   // [out, weight_in / 64]
                                      device float* out [[buffer(5)]],               // [rows, out]
                                      constant uint4& dims [[buffer(6)]],            // (rows, out, in, weight_in)
                                      constant uint& storage_rows [[buffer(7)]],
                                      uint2 tgpig [[threadgroup_position_in_grid]],
                                      ushort lane [[thread_index_in_simdgroup]],
                                      ushort sg [[simdgroup_index_in_threadgroup]]) {
    q4_matmul_tensor_w4a8_entry<float, 2u, 2u, 16u, true>(
        codes, x_scales, packed, w_scales, w_biases, out, dims, storage_rows, tgpig, lane, sg);
}

/// Medium-M `64x64` (`2x2` simdgroups, `128` threads) W4A8 Q4G64 TensorOps matmul -> BF16.
kernel void q4_matmul_tensor_w4a8_bf16_m64(device const char* codes [[buffer(0)]],        // [rows, in]
                                           device const float2* x_scales [[buffer(1)]],   // [in / 64, storage_rows]
                                           device const uint* packed [[buffer(2)]],       // [out, weight_in / 8]
                                           device const ushort* w_scales [[buffer(3)]],   // [out, weight_in / 64]
                                           device const ushort* w_biases [[buffer(4)]],   // [out, weight_in / 64]
                                           device bfloat* out [[buffer(5)]],              // [rows, out] bf16
                                           constant uint4& dims [[buffer(6)]],            // (rows, out, in, weight_in)
                                           constant uint& storage_rows [[buffer(7)]],
                                           uint2 tgpig [[threadgroup_position_in_grid]],
                                           ushort lane [[thread_index_in_simdgroup]],
                                           ushort sg [[simdgroup_index_in_threadgroup]]) {
    q4_matmul_tensor_w4a8_entry<bfloat, 2u, 2u, 16u, true>(
        codes, x_scales, packed, w_scales, w_biases, out, dims, storage_rows, tgpig, lane, sg);
}

/// Small-M `32x64` (`1x2` simdgroups, `64` threads) W4A8 Q4G64 TensorOps matmul -> FP32.
kernel void q4_matmul_tensor_w4a8_m32(device const char* codes [[buffer(0)]],        // [rows, in]
                                      device const float2* x_scales [[buffer(1)]],   // [in / 64, storage_rows]
                                      device const uint* packed [[buffer(2)]],       // [out, weight_in / 8]
                                      device const ushort* w_scales [[buffer(3)]],   // [out, weight_in / 64]
                                      device const ushort* w_biases [[buffer(4)]],   // [out, weight_in / 64]
                                      device float* out [[buffer(5)]],               // [rows, out]
                                      constant uint4& dims [[buffer(6)]],            // (rows, out, in, weight_in)
                                      constant uint& storage_rows [[buffer(7)]],
                                      uint2 tgpig [[threadgroup_position_in_grid]],
                                      ushort lane [[thread_index_in_simdgroup]],
                                      ushort sg [[simdgroup_index_in_threadgroup]]) {
    q4_matmul_tensor_w4a8_entry<float, 1u, 2u, 16u, true>(
        codes, x_scales, packed, w_scales, w_biases, out, dims, storage_rows, tgpig, lane, sg);
}

/// Small-M `32x64` (`1x2` simdgroups, `64` threads) W4A8 Q4G64 TensorOps matmul -> BF16.
kernel void q4_matmul_tensor_w4a8_bf16_m32(device const char* codes [[buffer(0)]],        // [rows, in]
                                           device const float2* x_scales [[buffer(1)]],   // [in / 64, storage_rows]
                                           device const uint* packed [[buffer(2)]],       // [out, weight_in / 8]
                                           device const ushort* w_scales [[buffer(3)]],   // [out, weight_in / 64]
                                           device const ushort* w_biases [[buffer(4)]],   // [out, weight_in / 64]
                                           device bfloat* out [[buffer(5)]],              // [rows, out] bf16
                                           constant uint4& dims [[buffer(6)]],            // (rows, out, in, weight_in)
                                           constant uint& storage_rows [[buffer(7)]],
                                           uint2 tgpig [[threadgroup_position_in_grid]],
                                           ushort lane [[thread_index_in_simdgroup]],
                                           ushort sg [[simdgroup_index_in_threadgroup]]) {
    q4_matmul_tensor_w4a8_entry<bfloat, 1u, 2u, 16u, true>(
        codes, x_scales, packed, w_scales, w_biases, out, dims, storage_rows, tgpig, lane, sg);
}

struct Q6W6A8Split5Params {
    uint rows;
    uint total_out;
    uint in_features;
    uint storage_rows;
    uint end0;
    uint end1;
    uint end2;
    uint end3;
    uint end4;
    uint pad0;
    uint pad1;
    uint pad2;
};

/// Zero-SRAM, barrier-free Apple10 W6A8 (`int8 x int8 -> int32` per 64-group, `128 x 32` `4x1` SGs)
/// TensorOps matmul over MLX affine `Q6G64` weights (`q in [0, 63] subset int8_t`), specialized on
/// `TWO_HF` at entry so the inner `K` loop has zero `has_hf1` branches or `uint4` PHI spills.
///
/// Status: retained and verified, currently unrouted on Apple10. Across `1,216` dispatches of
/// `4,096 x {8576, 2304} x 2304` row-major `Q6G64`, measured `241.7 ms` pure + `~14 ms`
/// quantization (`255.7 ms` total) vs `230.92 ms` for cooperative FP16 `q6_matmul_tensor{,_split5}`
/// (per-warp 6-bit cross-word unpack + per-64-group FP32 affine fold saturates Apple10 scalar ALU).
/// Re-evaluate on future hardware with higher scalar ALU ratios, hardware block-scaled `matmul2d`,
/// or larger group sizes.
template <bool TWO_HF>
inline void q6_matmul_tensor_w6a8_sg_impl(device const char* codes,
                                          device const float2* x_scales,
                                          device const uint* packed,
                                          device const ushort* w_scales,
                                          device const ushort* w_biases,
                                          device float* dst_buf,
                                          uint rows,
                                          uint total_out,
                                          uint in_features,
                                          uint storage_rows,
                                          uint row_base,
                                          uint col_base,
                                          uint sub_start,
                                          uint sub_end,
                                          ushort lane) {
    const uint groups_per_row = in_features >> 6u;
    const uint words_per_row = groups_per_row * 12u;
    const short2 coord = nn_w4a8_coord(lane);
    const uint cx = uint(coord.x >> 2);
    const uint cy = uint(coord.y);

    constexpr auto desc_acc = matmul2d_descriptor(
        W4A8_FRAG_M,
        W4A8_FRAG_N,
        W4A8_FRAG_K,
        false,
        true,
        false,
        matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_set = matmul2d_descriptor(
        W4A8_FRAG_M,
        W4A8_FRAG_N,
        W4A8_FRAG_K,
        false,
        true,
        false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc_acc, execution_simdgroup> op;
    matmul2d<desc_set, execution_simdgroup> op_set;

    using ct_a_t = decltype(op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>());
    using ct_b_t = decltype(op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>());
    auto ct_a = op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto ct_b = op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto acc0 = op.template get_destination_cooperative_tensor<ct_a_t, ct_b_t, int32_t>();

    device const uint* w_ptr[4];
    #pragma unroll
    for (uint q = 0u; q < 4u; ++q) {
        const uint n_q = min(col_base + cy + 8u * q, total_out - 1u);
        w_ptr[q] = packed + ulong(n_q) * ulong(words_per_row) + ulong(cx * 3u);
    }

    const uint col_lane = col_base + uint(lane);
    const bool valid_col_lane = (col_lane < total_out);
    const ulong sb_off = ulong(valid_col_lane ? col_lane : (total_out - 1u)) * ulong(groups_per_row);
    device const ushort* s_lane_ptr = w_scales + sb_off;
    device const ushort* b_lane_ptr = w_biases + sb_off;

    const uint m00 = min(row_base + cy, rows - 1u);
    const uint m01 = min(row_base + cy + 8u, rows - 1u);
    device const char* a_ptr00 = codes + ulong(m00) * ulong(in_features) + ulong(cx * 16u);
    device const char* a_ptr01 = codes + ulong(m01) * ulong(in_features) + ulong(cx * 16u);

    float cf0[W4A8_ELEMENTS];
    #pragma unroll
    for (int e = 0; e < W4A8_ELEMENTS; ++e) {
        cf0[e] = 0.0f;
    }

    if constexpr (!TWO_HF) {
        ushort4 s_cache = ushort4(0u);
        ushort4 b_cache = ushort4(0u);
        for (uint g = 0u; g < groups_per_row; ++g) {
            if ((g & 3u) == 0u && valid_col_lane) {
                if (g + 3u < groups_per_row) {
                    s_cache = ushort4(*reinterpret_cast<device const packed_ushort4*>(s_lane_ptr + g));
                    b_cache = ushort4(*reinterpret_cast<device const packed_ushort4*>(b_lane_ptr + g));
                } else {
                    s_cache = ushort4(
                        s_lane_ptr[g],
                        (g + 1u < groups_per_row) ? s_lane_ptr[g + 1u] : ushort(0u),
                        (g + 2u < groups_per_row) ? s_lane_ptr[g + 2u] : ushort(0u),
                        ushort(0u));
                    b_cache = ushort4(
                        b_lane_ptr[g],
                        (g + 1u < groups_per_row) ? b_lane_ptr[g + 1u] : ushort(0u),
                        (g + 2u < groups_per_row) ? b_lane_ptr[g + 2u] : ushort(0u),
                        ushort(0u));
                }
            }
            const uint gm = g & 3u;
            const ushort s_u16 = (gm == 0u) ? s_cache.x : ((gm == 1u) ? s_cache.y : ((gm == 2u) ? s_cache.z : s_cache.w));
            const ushort b_u16 = (gm == 0u) ? b_cache.x : ((gm == 1u) ? b_cache.y : ((gm == 2u) ? b_cache.z : b_cache.w));
            const uint sb_lane = uint(s_u16) | (uint(b_u16) << 16u);

            uint u0[4], u1[4], u2[4];
            const ulong w_off = ulong(g * 12u);
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                device const uint* wp = w_ptr[q] + w_off;
                u0[q] = wp[0];
                u1[q] = wp[1];
                u2[q] = wp[2];
            }

            #pragma unroll
            for (uint t = 0u; t < 4u; ++t) {
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    char4 quad;
                    if (t == 0u) {
                        quad = char4(
                            char(u0[q] & 0x3fu),
                            char((u0[q] >> 12u) & 0x3fu),
                            char((u0[q] >> 24u) & 0x3fu),
                            char((u1[q] >> 4u) & 0x3fu));
                    } else if (t == 1u) {
                        quad = char4(
                            char((u0[q] >> 6u) & 0x3fu),
                            char((u0[q] >> 18u) & 0x3fu),
                            char(((u0[q] >> 30u) | (u1[q] << 2u)) & 0x3fu),
                            char((u1[q] >> 10u) & 0x3fu));
                    } else if (t == 2u) {
                        quad = char4(
                            char((u1[q] >> 16u) & 0x3fu),
                            char(((u1[q] >> 28u) | (u2[q] << 4u)) & 0x3fu),
                            char((u2[q] >> 8u) & 0x3fu),
                            char((u2[q] >> 20u) & 0x3fu));
                    } else {
                        quad = char4(
                            char((u1[q] >> 22u) & 0x3fu),
                            char((u2[q] >> 2u) & 0x3fu),
                            char((u2[q] >> 14u) & 0x3fu),
                            char(u2[q] >> 26u));
                    }
                    const int base = q * 4;
                    ct_b[base + 0] = quad.x;
                    ct_b[base + 1] = quad.y;
                    ct_b[base + 2] = quad.z;
                    ct_b[base + 3] = quad.w;
                }
                const ulong a_off = ulong(g * 64u + t * 4u);
                const char4 c0 = as_type<char4>(*reinterpret_cast<device const uint*>(a_ptr00 + a_off));
                const char4 c1 = as_type<char4>(*reinterpret_cast<device const uint*>(a_ptr01 + a_off));
                ct_a[0] = c0.x; ct_a[1] = c0.y; ct_a[2] = c0.z; ct_a[3] = c0.w;
                ct_a[4] = c1.x; ct_a[5] = c1.y; ct_a[6] = c1.z; ct_a[7] = c1.w;
                if (t == 0u) {
                    op_set.run(ct_a, ct_b, acc0);
                } else {
                    op.run(ct_a, ct_b, acc0);
                }
            }

            float sw[8];
            float bw[8];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint sb0 = simd_shuffle(sb_lane, ushort(coord.x + j));
                const uint sb1 = simd_shuffle(sb_lane, ushort(coord.x + 16 + j));
                sw[j] = as_type<float>(sb0 << 16u);
                bw[j] = as_type<float>(sb0 & 0xffff0000u);
                sw[j + 4] = as_type<float>(sb1 << 16u);
                bw[j + 4] = as_type<float>(sb1 & 0xffff0000u);
            }

            const ulong sc_base = ulong(g) * ulong(storage_rows);
            const float2 sa00 = x_scales[sc_base + ulong(m00)];
            const float2 sa01 = x_scales[sc_base + ulong(m01)];
            #pragma unroll
            for (int e = 0; e < W4A8_ELEMENTS; ++e) {
                const float2 sa = (((e & 7) >> 2) == 0) ? sa00 : sa01;
                const int c_idx = (e & 3) + ((e >> 3) << 2);
                cf0[e] = fma(sa.x * sw[c_idx], float(acc0[e]), fma(bw[c_idx], sa.y, cf0[e]));
            }
        }

        const uint sub_width = sub_end - sub_start;
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const uint m = row_base + uint(r * 8) + cy;
            if (m >= rows) {
                continue;
            }
            #pragma unroll
            for (int half_n = 0; half_n < 2; ++half_n) {
                const uint n0 = col_base + uint(coord.x) + uint(half_n * 16);
                const uint local_n0 = n0 - sub_start;
                const int e0 = half_n * 8 + r * 4;
                if (((sub_width & 3u) == 0u) && (n0 + 3u < sub_end)) {
                    *reinterpret_cast<device float4*>(dst_buf + ulong(m) * ulong(sub_width) + ulong(local_n0)) =
                        float4(cf0[e0 + 0], cf0[e0 + 1], cf0[e0 + 2], cf0[e0 + 3]);
                } else {
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j) {
                        if (n0 + j < sub_end) {
                            dst_buf[ulong(m) * ulong(sub_width) + ulong(local_n0 + j)] = cf0[e0 + int(j)];
                        }
                    }
                }
            }
        }
        return;
    }

    auto acc1 = op.template get_destination_cooperative_tensor<ct_a_t, ct_b_t, int32_t>();
    float cf1[W4A8_ELEMENTS];
    #pragma unroll
    for (int e = 0; e < W4A8_ELEMENTS; ++e) {
        cf1[e] = 0.0f;
    }

    const uint m10 = min(row_base + 16u + cy, rows - 1u);
    const uint m11 = min(row_base + 24u + cy, rows - 1u);
    device const char* a_ptr10 = codes + ulong(m10) * ulong(in_features) + ulong(cx * 16u);
    device const char* a_ptr11 = codes + ulong(m11) * ulong(in_features) + ulong(cx * 16u);

    ushort4 s_cache = ushort4(0u);
    ushort4 b_cache = ushort4(0u);
    for (uint g = 0u; g < groups_per_row; ++g) {
        if ((g & 3u) == 0u && valid_col_lane) {
            if (g + 3u < groups_per_row) {
                s_cache = ushort4(*reinterpret_cast<device const packed_ushort4*>(s_lane_ptr + g));
                b_cache = ushort4(*reinterpret_cast<device const packed_ushort4*>(b_lane_ptr + g));
            } else {
                s_cache = ushort4(
                    s_lane_ptr[g],
                    (g + 1u < groups_per_row) ? s_lane_ptr[g + 1u] : ushort(0u),
                    (g + 2u < groups_per_row) ? s_lane_ptr[g + 2u] : ushort(0u),
                    ushort(0u));
                b_cache = ushort4(
                    b_lane_ptr[g],
                    (g + 1u < groups_per_row) ? b_lane_ptr[g + 1u] : ushort(0u),
                    (g + 2u < groups_per_row) ? b_lane_ptr[g + 2u] : ushort(0u),
                    ushort(0u));
            }
        }
        const uint gm = g & 3u;
        const ushort s_u16 = (gm == 0u) ? s_cache.x : ((gm == 1u) ? s_cache.y : ((gm == 2u) ? s_cache.z : s_cache.w));
        const ushort b_u16 = (gm == 0u) ? b_cache.x : ((gm == 1u) ? b_cache.y : ((gm == 2u) ? b_cache.z : b_cache.w));
        const uint sb_lane = uint(s_u16) | (uint(b_u16) << 16u);

        uint u0[4], u1[4], u2[4];
        const ulong w_off = ulong(g * 12u);
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            device const uint* wp = w_ptr[q] + w_off;
            u0[q] = wp[0];
            u1[q] = wp[1];
            u2[q] = wp[2];
        }

        #pragma unroll
        for (uint t = 0u; t < 4u; ++t) {
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                char4 quad;
                if (t == 0u) {
                    quad = char4(
                        char(u0[q] & 0x3fu),
                        char((u0[q] >> 12u) & 0x3fu),
                        char((u0[q] >> 24u) & 0x3fu),
                        char((u1[q] >> 4u) & 0x3fu));
                } else if (t == 1u) {
                    quad = char4(
                        char((u0[q] >> 6u) & 0x3fu),
                        char((u0[q] >> 18u) & 0x3fu),
                        char(((u0[q] >> 30u) | (u1[q] << 2u)) & 0x3fu),
                        char((u1[q] >> 10u) & 0x3fu));
                } else if (t == 2u) {
                    quad = char4(
                        char((u1[q] >> 16u) & 0x3fu),
                        char(((u1[q] >> 28u) | (u2[q] << 4u)) & 0x3fu),
                        char((u2[q] >> 8u) & 0x3fu),
                        char((u2[q] >> 20u) & 0x3fu));
                } else {
                    quad = char4(
                        char((u1[q] >> 22u) & 0x3fu),
                        char((u2[q] >> 2u) & 0x3fu),
                        char((u2[q] >> 14u) & 0x3fu),
                        char(u2[q] >> 26u));
                }
                const int base = q * 4;
                ct_b[base + 0] = quad.x;
                ct_b[base + 1] = quad.y;
                ct_b[base + 2] = quad.z;
                ct_b[base + 3] = quad.w;
            }
            const ulong a_off = ulong(g * 64u + t * 4u);
            {
                const char4 c0 = as_type<char4>(*reinterpret_cast<device const uint*>(a_ptr00 + a_off));
                const char4 c1 = as_type<char4>(*reinterpret_cast<device const uint*>(a_ptr01 + a_off));
                ct_a[0] = c0.x; ct_a[1] = c0.y; ct_a[2] = c0.z; ct_a[3] = c0.w;
                ct_a[4] = c1.x; ct_a[5] = c1.y; ct_a[6] = c1.z; ct_a[7] = c1.w;
                if (t == 0u) {
                    op_set.run(ct_a, ct_b, acc0);
                } else {
                    op.run(ct_a, ct_b, acc0);
                }
            }
            {
                const char4 c0 = as_type<char4>(*reinterpret_cast<device const uint*>(a_ptr10 + a_off));
                const char4 c1 = as_type<char4>(*reinterpret_cast<device const uint*>(a_ptr11 + a_off));
                ct_a[0] = c0.x; ct_a[1] = c0.y; ct_a[2] = c0.z; ct_a[3] = c0.w;
                ct_a[4] = c1.x; ct_a[5] = c1.y; ct_a[6] = c1.z; ct_a[7] = c1.w;
                if (t == 0u) {
                    op_set.run(ct_a, ct_b, acc1);
                } else {
                    op.run(ct_a, ct_b, acc1);
                }
            }
        }

        float sw[8];
        float bw[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint sb0 = simd_shuffle(sb_lane, ushort(coord.x + j));
            const uint sb1 = simd_shuffle(sb_lane, ushort(coord.x + 16 + j));
            sw[j] = as_type<float>(sb0 << 16u);
            bw[j] = as_type<float>(sb0 & 0xffff0000u);
            sw[j + 4] = as_type<float>(sb1 << 16u);
            bw[j + 4] = as_type<float>(sb1 & 0xffff0000u);
        }

        const ulong sc_base = ulong(g) * ulong(storage_rows);
        const float2 sa00 = x_scales[sc_base + ulong(m00)];
        const float2 sa01 = x_scales[sc_base + ulong(m01)];
        const float2 sa10 = x_scales[sc_base + ulong(m10)];
        const float2 sa11 = x_scales[sc_base + ulong(m11)];
        #pragma unroll
        for (int e = 0; e < W4A8_ELEMENTS; ++e) {
            const float2 sa = (((e & 7) >> 2) == 0) ? sa00 : sa01;
            const int c_idx = (e & 3) + ((e >> 3) << 2);
            cf0[e] = fma(sa.x * sw[c_idx], float(acc0[e]), fma(bw[c_idx], sa.y, cf0[e]));
        }
        #pragma unroll
        for (int e = 0; e < W4A8_ELEMENTS; ++e) {
            const float2 sa = (((e & 7) >> 2) == 0) ? sa10 : sa11;
            const int c_idx = (e & 3) + ((e >> 3) << 2);
            cf1[e] = fma(sa.x * sw[c_idx], float(acc1[e]), fma(bw[c_idx], sa.y, cf1[e]));
        }
    }

    const uint sub_width = sub_end - sub_start;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        thread const float* cfi = (i == 0) ? cf0 : cf1;
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const uint m = row_base + uint(i * 16 + r * 8) + cy;
            if (m >= rows) {
                continue;
            }
            #pragma unroll
            for (int half_n = 0; half_n < 2; ++half_n) {
                const uint n0 = col_base + uint(coord.x) + uint(half_n * 16);
                const uint local_n0 = n0 - sub_start;
                const int e0 = half_n * 8 + r * 4;
                if (((sub_width & 3u) == 0u) && (n0 + 3u < sub_end)) {
                    *reinterpret_cast<device float4*>(dst_buf + ulong(m) * ulong(sub_width) + ulong(local_n0)) =
                        float4(cfi[e0 + 0], cfi[e0 + 1], cfi[e0 + 2], cfi[e0 + 3]);
                } else {
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j) {
                        if (n0 + j < sub_end) {
                            dst_buf[ulong(m) * ulong(sub_width) + ulong(local_n0 + j)] = cfi[e0 + int(j)];
                        }
                    }
                }
            }
        }
    }
}

kernel void q6_matmul_tensor_w6a8(device const char* codes [[buffer(0)]],
                                  device const float2* x_scales [[buffer(1)]],
                                  device const uint* packed [[buffer(2)]],
                                  device const ushort* w_scales [[buffer(3)]],
                                  device const ushort* w_biases [[buffer(4)]],
                                  device float* out [[buffer(5)]],
                                  constant uint4& dims [[buffer(6)]], // (rows, out, in, storage_rows)
                                  uint2 tgpig [[threadgroup_position_in_grid]],
                                  ushort lane [[thread_index_in_simdgroup]],
                                  ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint rows = dims.x;
    const uint out_features = dims.y;
    const uint in_features = dims.z;
    const uint storage_rows = dims.w;
    const uint col_tiles = (out_features + 31u) >> 5u;
    const uint row_tiles = (rows + 127u) >> 7u;
    const uint at = tgpig.y * col_tiles + tgpig.x;
    if (at >= col_tiles * row_tiles || sg >= 4u) {
        return;
    }
    const uint2 tile = nn_w4a8_walk<16u>(at, col_tiles, row_tiles);
    const uint row_base = tile.y * 128u + uint(sg) * 32u;
    const uint col_base = tile.x * 32u;
    if (row_base >= rows || col_base >= out_features) {
        return;
    }
    if (row_base + 16u < rows) {
        q6_matmul_tensor_w6a8_sg_impl<true>(
            codes, x_scales, packed, w_scales, w_biases, out, rows, out_features,
            in_features, storage_rows, row_base, col_base, 0u, out_features, lane);
    } else {
        q6_matmul_tensor_w6a8_sg_impl<false>(
            codes, x_scales, packed, w_scales, w_biases, out, rows, out_features,
            in_features, storage_rows, row_base, col_base, 0u, out_features, lane);
    }
}

kernel void q6_matmul_tensor_w6a8_split5(device const char* codes [[buffer(0)]],
                                         device const float2* x_scales [[buffer(1)]],
                                         device const uint* packed [[buffer(2)]],
                                         device const ushort* w_scales [[buffer(3)]],
                                         device const ushort* w_biases [[buffer(4)]],
                                         device float* out0 [[buffer(5)]],
                                         device float* out1 [[buffer(6)]],
                                         device float* out2 [[buffer(7)]],
                                         device float* out3 [[buffer(8)]],
                                         device float* out4 [[buffer(9)]],
                                         constant Q6W6A8Split5Params& p [[buffer(10)]],
                                         uint2 tgpig [[threadgroup_position_in_grid]],
                                         ushort lane [[thread_index_in_simdgroup]],
                                         ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint rows = p.rows;
    const uint total_out = p.total_out;
    const uint col_tiles = (total_out + 31u) >> 5u;
    const uint row_tiles = (rows + 127u) >> 7u;
    const uint at = tgpig.y * col_tiles + tgpig.x;
    if (at >= col_tiles * row_tiles || sg >= 4u) {
        return;
    }
    const uint2 tile = nn_w4a8_walk<16u>(at, col_tiles, row_tiles);
    const uint row_base = tile.y * 128u + uint(sg) * 32u;
    const uint col_base = tile.x * 32u;
    if (row_base >= rows || col_base >= total_out) {
        return;
    }

    device float* dst_buf = out0;
    uint sub_start = 0u;
    uint sub_end = p.end0;
    if (col_base >= p.end3) {
        dst_buf = out4;
        sub_start = p.end3;
        sub_end = p.end4;
    } else if (col_base >= p.end2) {
        dst_buf = out3;
        sub_start = p.end2;
        sub_end = p.end3;
    } else if (col_base >= p.end1) {
        dst_buf = out2;
        sub_start = p.end1;
        sub_end = p.end2;
    } else if (col_base >= p.end0) {
        dst_buf = out1;
        sub_start = p.end0;
        sub_end = p.end1;
    }

    if (row_base + 16u < rows) {
        q6_matmul_tensor_w6a8_sg_impl<true>(
            codes, x_scales, packed, w_scales, w_biases, dst_buf, rows, total_out,
            p.in_features, p.storage_rows, row_base, col_base, sub_start, sub_end, lane);
    } else {
        q6_matmul_tensor_w6a8_sg_impl<false>(
            codes, x_scales, packed, w_scales, w_biases, dst_buf, rows, total_out,
            p.in_features, p.storage_rows, row_base, col_base, sub_start, sub_end, lane);
    }
}

// ---------------------------------------------------------------------------
// Apple10 Metal 4 Grouped MoE GEMM (`Q4/Q5/Q6/Q8/BF16` x `{m64, m32, m16}`)
// ---------------------------------------------------------------------------

enum MoeTensorQuantFmt : uint {
    MOE_TFMT_Q4 = 4u,
    MOE_TFMT_Q5 = 5u,
    MOE_TFMT_Q6 = 6u,
    MOE_TFMT_Q8 = 8u,
    MOE_TFMT_BF16 = 16u,
};

struct MoeTensorExecParams {
    uint num_tokens;
    uint hidden_size;
    uint intermediate_size;
    uint act_kind;         // 0 = SwiGLU, 1 = SITU, 2 = ClampedSwiGLU
    float gate_softcap;
    float up_softcap;
    uint pad0;
    uint pad1;
};

inline float nn_tensor_sigmoid(float x) {
    if (isnan(x)) {
        return x;
    }
    if (x >= 0.0f) {
        const float e = precise::exp(-x);
        return 1.0f / (1.0f + e);
    } else {
        const float e = precise::exp(x);
        return e / (1.0f + e);
    }
}

inline float nn_tensor_eval_pair(float gate,
                                 float up,
                                 uint act_kind,
                                 float gate_softcap,
                                 float up_softcap) {
    const float sig = nn_tensor_sigmoid(gate);
    if (act_kind == 0u) {
        return (gate * sig) * up;
    }
    if (act_kind == 2u) {
        const float lim = gate_softcap;
        const float sg = gate * sig;
        const float silu_clamped = (sg > lim) ? lim : sg;
        const float up_clamped = (up < -lim) ? -lim : ((up > lim) ? lim : up);
        return silu_clamped * up_clamped;
    }
    const float gt = nn_tensor_tanh_clamped(gate / gate_softcap);
    const float ut = nn_tensor_tanh_clamped(up / up_softcap);
    return (gate_softcap * gt * sig) * (up_softcap * ut);
}

/// Gather `x[grouped_tokens[row], k]` (`FP32`) into contiguous saturated `FP16`
/// `x_grouped_half[total_assign, hidden_size]` so Metal 4 `matmul2d` reads `A`
/// directly from device memory with zero TG SRAM activation staging.
/// Dispatched with grid `(ceil_div(hidden_size, 256), total_assign, 1)` and `64` threads/TG.
kernel void moe_gather_x_half_f32(device const float* x [[buffer(0)]],
                                  device const uint* grouped_tokens [[buffer(1)]],
                                  device half* x_grouped_half [[buffer(2)]],
                                  constant uint2& shape [[buffer(3)]], // (total_assign, hidden_size)
                                  uint3 grid [[threadgroup_position_in_grid]],
                                  uint3 tid [[thread_position_in_threadgroup]]) {
    const uint row = grid.y;
    const uint total_assign = shape.x;
    const uint hidden_size = shape.y;
    const uint col = (grid.x * CONVERT_LANES + tid.x) * 4u;
    if (col >= hidden_size) {
        return;
    }
    const ulong dst_base = ulong(row) * ulong(hidden_size) + ulong(col);
    if (row >= total_assign) {
        if (((hidden_size & 3u) == 0u) && col + 3u < hidden_size) {
            *reinterpret_cast<device half4*>(x_grouped_half + dst_base) = half4(0.0h);
            return;
        }
        for (uint i = 0u; i < 4u && (col + i) < hidden_size; ++i) {
            x_grouped_half[dst_base + i] = half(0.0h);
        }
        return;
    }
    const uint tok = grouped_tokens[row];
    const ulong src_base = ulong(tok) * ulong(hidden_size) + ulong(col);
    if (((hidden_size & 3u) == 0u) && col + 3u < hidden_size) {
        const float4 v = *reinterpret_cast<device const float4*>(x + src_base);
        *reinterpret_cast<device half4*>(x_grouped_half + dst_base) =
            half4(clamp(v, float4(-65504.0f), float4(65504.0f)));
        return;
    }
    for (uint i = 0u; i < 4u && (col + i) < hidden_size; ++i) {
        x_grouped_half[dst_base + i] = half(clamp(x[src_base + i], -65504.0f, 65504.0f));
    }
}

/// Gather pre-converted `x_half[grouped_tokens[row], k]` (`FP16`) into contiguous
/// `x_grouped_half[total_assign, hidden_size]`, halving activation gather read bandwidth
/// when `router_gate` already populated `x_half`.
kernel void moe_gather_x_half_f16(device const half* x_half [[buffer(0)]],
                                  device const uint* grouped_tokens [[buffer(1)]],
                                  device half* x_grouped_half [[buffer(2)]],
                                  constant uint2& shape [[buffer(3)]], // (total_assign, hidden_size)
                                  uint3 grid [[threadgroup_position_in_grid]],
                                  uint3 tid [[thread_position_in_threadgroup]],
                                  uint3 tgs [[threads_per_threadgroup]],
                                  uint3 n_tgs [[threadgroups_per_grid]]) {
    const uint total_assign = shape.x;
    const uint hidden_size = shape.y;
    if (tgs.x == 256u && n_tgs.y == 1u && ((hidden_size & 3u) == 0u)) {
        const uint row = grid.x * 4u + (tid.x >> 6u);
        const uint lane_c = (tid.x & 63u) * 4u;
        const ulong dst_row = ulong(row) * ulong(hidden_size);
        if (row >= total_assign) {
            for (uint col = lane_c; col < hidden_size; col += 256u) {
                *reinterpret_cast<device half4*>(x_grouped_half + dst_row + col) = half4(0.0h);
            }
            return;
        }
        const uint tok = grouped_tokens[row];
        const ulong src_row = ulong(tok) * ulong(hidden_size);
        for (uint col = lane_c; col < hidden_size; col += 256u) {
            *reinterpret_cast<device half4*>(x_grouped_half + dst_row + col) =
                *reinterpret_cast<device const half4*>(x_half + src_row + col);
        }
        return;
    }
    const uint row = grid.y;
    const uint col = (grid.x * CONVERT_LANES + tid.x) * 4u;
    if (col >= hidden_size) {
        return;
    }
    const ulong dst_base = ulong(row) * ulong(hidden_size) + ulong(col);
    if (row >= total_assign) {
        if (((hidden_size & 3u) == 0u) && col + 3u < hidden_size) {
            *reinterpret_cast<device half4*>(x_grouped_half + dst_base) = half4(0.0h);
            return;
        }
        for (uint i = 0u; i < 4u && (col + i) < hidden_size; ++i) {
            x_grouped_half[dst_base + i] = half(0.0h);
        }
        return;
    }
    const uint tok = grouped_tokens[row];
    const ulong src_base = ulong(tok) * ulong(hidden_size) + ulong(col);
    if (((hidden_size & 3u) == 0u) && col + 3u < hidden_size) {
        *reinterpret_cast<device half4*>(x_grouped_half + dst_base) =
            *reinterpret_cast<device const half4*>(x_half + src_base);
        return;
    }
    for (uint i = 0u; i < 4u && (col + i) < hidden_size; ++i) {
        x_grouped_half[dst_base + i] = x_half[src_base + i];
    }
}

template <uint FMT, uint BM, bool IS_W13, typename OutT, bool PADDED_ACT = false>
inline void moe_gemm_tensor_impl(device const half* act_grouped,
                                 device const uint* packed,
                                 device const ushort* scales,
                                 device const ushort* biases,
                                 device const ushort* bf16_weight,
                                 device const uint4* tile_descs,
                                 device const float* grouped_weights,
                                 device OutT* out,
                                 constant MoeTensorExecParams& p,
                                 threadgroup half* wgt,
                                 uint3 grid,
                                 uint3 tid) {
    const uint4 desc_row = tile_descs[grid.y];
    const uint eid = desc_row.x;
    const uint row_start = desc_row.y;
    const uint row_count = desc_row.z;

    const uint out_features = IS_W13 ? (2u * p.intermediate_size) : p.hidden_size;
    const uint in_features = IS_W13 ? p.hidden_size : p.intermediate_size;
    const uint col_base = grid.x * TENSOR_COLS;
    if (col_base >= out_features || row_count == 0u) {
        return;
    }

    constexpr auto descriptor = matmul2d_descriptor(
        static_cast<int>(BM),
        static_cast<int>(TENSOR_COLS),
        static_cast<int>(TENSOR_K),
        false,
        true,
        false,
        matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto descriptor_set = matmul2d_descriptor(
        static_cast<int>(BM),
        static_cast<int>(TENSOR_COLS),
        static_cast<int>(TENSOR_K),
        false,
        true,
        false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<descriptor, execution_simdgroups<4>> op;
    matmul2d<descriptor_set, execution_simdgroups<4>> op_set;

    const int act_m_ext = PADDED_ACT ? static_cast<int>(BM) : static_cast<int>(row_count);
    device half* x_tile =
        const_cast<device half*>(act_grouped) + ulong(row_start) * ulong(in_features);
    auto left_init = tensor(x_tile,
                            dextents<int32_t, 2>((int)TENSOR_K, act_m_ext),
                            array<int, 2>({1, (int)in_features}));
    auto right_init = tensor(wgt,
                             dextents<int32_t, 2>((int)TENSOR_K, (int)TENSOR_COLS),
                             array<int, 2>({1, (int)TENSOR_K}));
    auto acc = op.template get_destination_cooperative_tensor<decltype(left_init), decltype(right_init), float>();

    const uint c = tid.x >> 1u;
    const uint half_idx = tid.x & 1u;
    const uint col = col_base + c;
    const bool valid_col = (col < out_features);
    const ulong full_row_idx = ulong(eid) * ulong(out_features) + ulong(valid_col ? col : (out_features - 1u));
    threadgroup half* row_dst = wgt + c * TENSOR_K + half_idx * 32u;
    threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(row_dst);

    if constexpr (FMT == MOE_TFMT_BF16) {
        device const ushort* w_row_base = bf16_weight + full_row_idx * ulong(in_features);
        const bool aligned_k = ((in_features & 63u) == 0u);
        for (uint k0 = 0u; k0 < in_features; k0 += TENSOR_K) {
            const uint k_lane_base = k0 + half_idx * 32u;
            if (valid_col && (aligned_k || (k_lane_base + 31u) < in_features)) {
                device const ushort* wp = w_row_base + ulong(k_lane_base);
                #pragma unroll
                for (uint e = 0u; e < 8u; ++e) {
                    const ushort4 wb = *reinterpret_cast<device const packed_ushort4*>(wp + e * 4u);
                    const float4 wf = as_type<float4>(uint4(wb) << 16u);
                    dst4[e] = half4(clamp(wf, float4(-65504.0f), float4(65504.0f)));
                }
            } else if (valid_col) {
                for (uint e = 0u; e < 32u; ++e) {
                    const uint ki = k_lane_base + e;
                    row_dst[e] = (ki < in_features)
                        ? half(clamp(nn_tensor_bf16_to_f32(w_row_base[ki]), -65504.0f, 65504.0f))
                        : half(0.0h);
                }
            } else {
                #pragma unroll
                for (uint e = 0u; e < 8u; ++e) {
                    dst4[e] = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint k_rem = min(TENSOR_K, in_features - k0);
            auto lop = tensor(x_tile + ulong(k0),
                              dextents<int32_t, 2>((int)k_rem, act_m_ext),
                              array<int, 2>({1, (int)in_features}));
            auto rop = tensor(wgt,
                              dextents<int32_t, 2>((int)TENSOR_K, (int)TENSOR_COLS),
                              array<int, 2>({1, (int)TENSOR_K}));
            if (k0 == 0u) {
                op_set.run(lop, rop, acc);
            } else {
                op.run(lop, rop, acc);
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        const uint groups_per_row = in_features >> 6u;
        constexpr uint WORDS_PER_GROUP = (FMT == MOE_TFMT_Q4) ? 8u
                                       : (FMT == MOE_TFMT_Q5) ? 10u
                                       : (FMT == MOE_TFMT_Q6) ? 12u
                                                              : 16u;
        constexpr uint HALF_WORDS = WORDS_PER_GROUP >> 1u;
        const ulong words_per_row = ulong(groups_per_row) * ulong(WORDS_PER_GROUP);
        device const uint* w_base = packed + full_row_idx * words_per_row + ulong(half_idx * HALF_WORDS);
        device const ushort* s_base = scales + full_row_idx * ulong(groups_per_row);
        device const ushort* b_base = biases + full_row_idx * ulong(groups_per_row);

        for (uint g = 0u; g < groups_per_row; ++g) {
            if (valid_col) {
                const half scale = half(nn_tensor_bf16_to_f32(s_base[g]));
                const half bias = half(nn_tensor_bf16_to_f32(b_base[g]));
                device const uint* wp = w_base + ulong(g * WORDS_PER_GROUP);
                if constexpr (FMT == MOE_TFMT_Q4) {
                    const uint4 qw = *reinterpret_cast<device const uint4*>(wp);
                    nn_tensor_dequant8_h2(qw.x, scale, bias, row_dst + 0u);
                    nn_tensor_dequant8_h2(qw.y, scale, bias, row_dst + 8u);
                    nn_tensor_dequant8_h2(qw.z, scale, bias, row_dst + 16u);
                    nn_tensor_dequant8_h2(qw.w, scale, bias, row_dst + 24u);
                } else if constexpr (FMT == MOE_TFMT_Q5) {
                    const uint u0 = wp[0];
                    const uint u1 = wp[1];
                    const uint u2 = wp[2];
                    const uint u3 = wp[3];
                    const uint u4 = wp[4];
                    const half4 s4 = half4(scale);
                    const half4 b4 = half4(bias);
                    nn_tensor_q5_unpack8(u0, (u0 >> 30u) | (u1 << 2u), s4, b4, dst4 + 0u);
                    nn_tensor_q5_unpack8((u1 >> 8u) | (u2 << 24u), u2 >> 6u, s4, b4, dst4 + 2u);
                    nn_tensor_q5_unpack8((u2 >> 16u) | (u3 << 16u), u3 >> 14u, s4, b4, dst4 + 4u);
                    nn_tensor_q5_unpack8((u3 >> 24u) | (u4 << 8u), u4 >> 22u, s4, b4, dst4 + 6u);
                } else if constexpr (FMT == MOE_TFMT_Q6) {
                    #pragma unroll
                    for (uint sub = 0u; sub < 2u; ++sub) {
                        const uint u0 = wp[sub * 3u + 0u];
                        const uint u1 = wp[sub * 3u + 1u];
                        const uint u2 = wp[sub * 3u + 2u];
                        dst4[sub * 4u + 0u] = nn_tensor_q6_unpack4(u0, scale, bias);
                        dst4[sub * 4u + 1u] = nn_tensor_q6_unpack4((u0 >> 24u) | (u1 << 8u), scale, bias);
                        dst4[sub * 4u + 2u] = nn_tensor_q6_unpack4((u1 >> 16u) | (u2 << 16u), scale, bias);
                        dst4[sub * 4u + 3u] = nn_tensor_q6_unpack4(u2 >> 8u, scale, bias);
                    }
                } else {
                    device const uint4* wp4 = reinterpret_cast<device const uint4*>(wp);
                    const uint4 q0 = wp4[0];
                    const uint4 q1 = wp4[1];
                    const half4 s4 = half4(scale);
                    const half4 b4 = half4(bias);
                    dst4[0] = fma(half4(as_type<uchar4>(q0.x)), s4, b4);
                    dst4[1] = fma(half4(as_type<uchar4>(q0.y)), s4, b4);
                    dst4[2] = fma(half4(as_type<uchar4>(q0.z)), s4, b4);
                    dst4[3] = fma(half4(as_type<uchar4>(q0.w)), s4, b4);
                    dst4[4] = fma(half4(as_type<uchar4>(q1.x)), s4, b4);
                    dst4[5] = fma(half4(as_type<uchar4>(q1.y)), s4, b4);
                    dst4[6] = fma(half4(as_type<uchar4>(q1.z)), s4, b4);
                    dst4[7] = fma(half4(as_type<uchar4>(q1.w)), s4, b4);
                }
            } else {
                #pragma unroll
                for (uint e = 0u; e < 8u; ++e) {
                    dst4[e] = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            auto lop = tensor(x_tile + ulong(g * TENSOR_K),
                              dextents<int32_t, 2>((int)TENSOR_K, act_m_ext),
                              array<int, 2>({1, (int)in_features}));
            auto rop = tensor(wgt,
                              dextents<int32_t, 2>((int)TENSOR_K, (int)TENSOR_COLS),
                              array<int, 2>({1, (int)TENSOR_K}));
            if (g == 0u) {
                op_set.run(lop, rop, acc);
            } else {
                op.run(lop, rop, acc);
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Epilogue:
    if constexpr (IS_W13) {
        // Fast path: fuse even/odd (gate, up) column pairs directly in cooperative_tensor
        // registers when adjacent capacity slots hold consecutive columns of the same row.
        bool reg_paired = ((acc.get_capacity() & 1) == 0);
        #pragma unroll
        for (ushort i = 0; i + 1 < acc.get_capacity(); i += 2) {
            const bool v0 = acc.is_valid_element(i);
            const bool v1 = acc.is_valid_element(i + 1);
            if (v0 != v1) {
                reg_paired = false;
            } else if (v0) {
                auto i0 = acc.get_multidimensional_index(i);
                auto i1 = acc.get_multidimensional_index(i + 1);
                if (i0[1] != i1[1] || ((i0[0] & 1) != 0) || (i1[0] != i0[0] + 1)) {
                    reg_paired = false;
                }
            }
        }
        if (reg_paired) {
            #pragma unroll
            for (ushort i = 0; i + 1 < acc.get_capacity(); i += 2) {
                if (!acc.is_valid_element(i)) {
                    continue;
                }
                auto idx0 = acc.get_multidimensional_index(i);
                const uint r_local = uint(idx0[1]);
                const uint c0 = col_base + uint(idx0[0]);
                if (r_local < row_count && c0 < out_features) {
                    const float act = nn_tensor_eval_pair(
                        acc[i], acc[i + 1], p.act_kind, p.gate_softcap, p.up_softcap);
                    const uint gp = row_start + r_local;
                    const uint inter_col = c0 >> 1u;
                    out[ulong(gp) * ulong(p.intermediate_size) + ulong(inter_col)] =
                        OutT(half(clamp(act, -65504.0f, 65504.0f)));
                }
            }
        } else {
            // Layout-independent fallback reusing `wgt` (`8 KiB` = `32 x 64` floats) in 32-row passes.
            threadgroup float* epi = reinterpret_cast<threadgroup float*>(wgt);
            constexpr uint PASSES = (BM + 31u) / 32u;
            #pragma unroll
            for (uint pass = 0u; pass < PASSES; ++pass) {
                const uint r_lo = pass * 32u;
                const uint r_hi = min(r_lo + 32u, BM);
                #pragma unroll
                for (ushort i = 0; i < acc.get_capacity(); ++i) {
                    if (!acc.is_valid_element(i)) {
                        continue;
                    }
                    auto idx = acc.get_multidimensional_index(i);
                    const uint r_local = uint(idx[1]);
                    if (r_local >= r_lo && r_local < r_hi) {
                        epi[(r_local - r_lo) * TENSOR_COLS + uint(idx[0])] = acc[i];
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const uint pairs = (r_hi - r_lo) * (TENSOR_COLS >> 1u);
                for (uint pi = tid.x; pi < pairs; pi += 128u) {
                    const uint r_local = r_lo + (pi >> 5u);
                    const uint pair_c = pi & 31u;
                    const uint c0 = col_base + pair_c * 2u;
                    if (r_local < row_count && c0 < out_features) {
                        const uint base = (r_local - r_lo) * TENSOR_COLS + pair_c * 2u;
                        const float act = nn_tensor_eval_pair(
                            epi[base], epi[base + 1u], p.act_kind, p.gate_softcap, p.up_softcap);
                        const uint gp = row_start + r_local;
                        out[ulong(gp) * ulong(p.intermediate_size) + ulong(c0 >> 1u)] =
                            OutT(half(clamp(act, -65504.0f, 65504.0f)));
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    } else {
        if constexpr (is_same_v<OutT, float>) {
            #pragma unroll
            for (ushort i = 0; i < acc.get_capacity(); ++i) {
                if (!acc.is_valid_element(i)) {
                    continue;
                }
                auto idx = acc.get_multidimensional_index(i);
                const uint r_local = uint(idx[1]);
                if (r_local < row_count) {
                    acc[i] *= grouped_weights[row_start + r_local];
                }
            }
            const uint tile_cols = min(TENSOR_COLS, out_features - col_base);
            auto tile = tensor(out + ulong(row_start) * ulong(out_features) + ulong(col_base),
                               dextents<int32_t, 2>((int)tile_cols, (int)row_count),
                               array<int, 2>({1, (int)out_features}));
            acc.store(tile);
        } else {
            #pragma unroll
            for (ushort i = 0; i < acc.get_capacity(); ++i) {
                if (!acc.is_valid_element(i)) {
                    continue;
                }
                auto idx = acc.get_multidimensional_index(i);
                const uint r_local = uint(idx[1]);
                const uint c_out = col_base + uint(idx[0]);
                if (r_local < row_count && c_out < out_features) {
                    const uint gp = row_start + r_local;
                    out[ulong(gp) * ulong(out_features) + ulong(c_out)] =
                        OutT(acc[i] * grouped_weights[gp]);
                }
            }
        }
    }
}

/// Fast static-`BM` (`BM = 128` / `BM = 64`) Apple10 `execution_simdgroups<4>` Q4G64 Grouped MoE
/// GEMM over `+128`-row padded `x_grouped_half` / `inter_padded_half`. Uses `op_set` on `g == 0`,
/// `ushort4` 4-group scale/bias caching, `packed_half2` register-direct `SITU` stores (`w13`), and
/// hardware cooperative `acc.store(tile)` (`w2`).
template <uint BN = TENSOR_COLS, typename AccT>
inline void moe_coop_store_w2(thread AccT& acc,
                              device float* out,
                              device const float* grouped_weights,
                              uint row_start,
                              uint row_count,
                              uint col_base,
                              uint out_features) {
    #pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) {
            continue;
        }
        auto idx = acc.get_multidimensional_index(i);
        const uint r_local = uint(idx[1]);
        if (r_local < row_count) {
            acc[i] *= grouped_weights[row_start + r_local];
        }
    }
    const uint tile_cols = min(BN, out_features - col_base);
    auto tile = tensor(out + ulong(row_start) * ulong(out_features) + ulong(col_base),
                       dextents<int32_t, 2>((int)tile_cols, (int)row_count),
                       array<int, 2>({1, (int)out_features}));
    acc.store(tile);
}

template <uint BN = TENSOR_COLS, typename AccT>
inline void moe_coop_store_w2(thread AccT& acc,
                              device bfloat* out,
                              device const float* grouped_weights,
                              uint row_start,
                              uint row_count,
                              uint col_base,
                              uint out_features) {
    #pragma unroll
    for (ushort i = 0; i + 3 < acc.get_capacity(); i += 4) {
        if (!acc.is_valid_element(i)) {
            continue;
        }
        auto idx0 = acc.get_multidimensional_index(i);
        const uint r_local = uint(idx0[1]);
        const uint c0 = col_base + uint(idx0[0]);
        if (r_local < row_count) {
            const uint gp = row_start + r_local;
            const float rw = grouped_weights[gp];
            if (((out_features & 3u) == 0u) && (c0 + 3u < out_features)) {
                *reinterpret_cast<device bfloat4*>(out + ulong(gp) * ulong(out_features) + ulong(c0)) =
                    bfloat4(
                        bfloat(acc[i + 0] * rw),
                        bfloat(acc[i + 1] * rw),
                        bfloat(acc[i + 2] * rw),
                        bfloat(acc[i + 3] * rw));
            } else {
                #pragma unroll
                for (ushort j = 0; j < 4; ++j) {
                    if (c0 + uint(j) < out_features) {
                        out[ulong(gp) * ulong(out_features) + ulong(c0 + uint(j))] =
                            bfloat(acc[i + j] * rw);
                    }
                }
            }
        }
    }
}

inline void moe_sg_store_w2_vec4(device float* dst, float4 v) {
    *reinterpret_cast<device float4*>(dst) = v;
}

inline void moe_sg_store_w2_vec4(device bfloat* dst, float4 v) {
    *reinterpret_cast<device bfloat4*>(dst) =
        bfloat4(bfloat(v.x), bfloat(v.y), bfloat(v.z), bfloat(v.w));
}

template <uint BM, bool IS_W13, typename OutT, uint BN = TENSOR_COLS>
inline void moe_gemm_q4_tensor_coop_impl(device const half* act_grouped,
                                         device const uint* packed,
                                         device const ushort* scales,
                                         device const ushort* biases,
                                         device const uint4* tile_descs,
                                         device const float* grouped_weights,
                                         device OutT* out,
                                         constant MoeTensorExecParams& p,
                                         threadgroup half* wgt,
                                         uint3 grid,
                                         uint3 tid) {
    static_assert(BN == 64u || BN == 32u, "moe_gemm_q4_tensor_coop_impl supports BN=64 or BN=32");
    const uint4 desc_row = tile_descs[grid.y];
    const uint eid = desc_row.x;
    const uint row_start = desc_row.y;
    const uint row_count = desc_row.z;

    const uint out_features = IS_W13 ? (2u * p.intermediate_size) : p.hidden_size;
    const uint in_features = IS_W13 ? p.hidden_size : p.intermediate_size;
    const uint col_base = grid.x * BN;
    if (col_base >= out_features || row_count == 0u) {
        return;
    }

    constexpr auto descriptor_set = matmul2d_descriptor(
        static_cast<int>(BM),
        static_cast<int>(BN),
        static_cast<int>(TENSOR_K),
        false,
        true,
        false,
        matmul2d_descriptor::mode::multiply);
    constexpr auto descriptor = matmul2d_descriptor(
        static_cast<int>(BM),
        static_cast<int>(BN),
        static_cast<int>(TENSOR_K),
        false,
        true,
        false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor_set, execution_simdgroups<4>> op_set;
    matmul2d<descriptor, execution_simdgroups<4>> op;

    device half* x_tile =
        const_cast<device half*>(act_grouped) + ulong(row_start) * ulong(in_features);
    auto left_init = tensor(x_tile,
                            dextents<int32_t, 2>((int)TENSOR_K, (int)BM),
                            array<int, 2>({1, (int)in_features}));
    auto right_init = tensor(wgt,
                             dextents<int32_t, 2>((int)TENSOR_K, (int)BN),
                             array<int, 2>({1, (int)TENSOR_K}));
    auto acc = op.template get_destination_cooperative_tensor<decltype(left_init), decltype(right_init), float>();

    const uint c = (BN == 64u) ? (tid.x >> 1u) : (tid.x >> 2u);
    const uint sub = (BN == 64u) ? (tid.x & 1u) : (tid.x & 3u);
    const uint col = col_base + c;
    const bool valid_col = (col < out_features);
    const ulong full_row_idx = ulong(eid) * ulong(out_features) + ulong(valid_col ? col : (out_features - 1u));
    const uint stage_stride = BN * TENSOR_K;
    const uint lane_w_off = c * TENSOR_K + ((BN == 64u) ? (sub * 32u) : (sub * 16u));

    const uint groups_per_row = in_features >> 6u;
    if (groups_per_row == 0u) {
        return;
    }
    const ulong words_per_row = ulong(groups_per_row) * 8ul;
    device const uint* w_base =
        packed + full_row_idx * words_per_row + ulong((BN == 64u) ? (sub * 4u) : (sub * 2u));
    device const ushort* s_base = scales + full_row_idx * ulong(groups_per_row);
    device const ushort* b_base = biases + full_row_idx * ulong(groups_per_row);

    ushort4 s_q4 = ushort4(0u);
    ushort4 b_q4 = ushort4(0u);
    ushort s_u16 = ushort(0u);
    ushort b_u16 = ushort(0u);
    uint4 qw4 = uint4(0u);
    uint2 qw2 = uint2(0u);
    if (valid_col) {
        if (groups_per_row >= 4u) {
            s_q4 = *reinterpret_cast<device const packed_ushort4*>(s_base);
            b_q4 = *reinterpret_cast<device const packed_ushort4*>(b_base);
            s_u16 = s_q4.x;
            b_u16 = b_q4.x;
        } else {
            s_u16 = s_base[0];
            b_u16 = b_base[0];
        }
        if constexpr (BN == 64u) {
            qw4 = *reinterpret_cast<device const uint4*>(w_base);
        } else {
            qw2 = *reinterpret_cast<device const uint2*>(w_base);
        }
    }

    for (uint g = 0u; g < groups_per_row; ++g) {
        threadgroup half* cur_stage = wgt + (g & 1u) * stage_stride;
        threadgroup half* r_dst = cur_stage + lane_w_off;
        if (valid_col) {
            const half scale = half(nn_tensor_bf16_to_f32(s_u16));
            const half bias = half(nn_tensor_bf16_to_f32(b_u16));
            if constexpr (BN == 64u) {
                nn_tensor_dequant8_h2(qw4.x, scale, bias, r_dst + 0u);
                nn_tensor_dequant8_h2(qw4.y, scale, bias, r_dst + 8u);
                nn_tensor_dequant8_h2(qw4.z, scale, bias, r_dst + 16u);
                nn_tensor_dequant8_h2(qw4.w, scale, bias, r_dst + 24u);
            } else {
                nn_tensor_dequant8_h2(qw2.x, scale, bias, r_dst + 0u);
                nn_tensor_dequant8_h2(qw2.y, scale, bias, r_dst + 8u);
            }
        } else {
            threadgroup half4* d4 = reinterpret_cast<threadgroup half4*>(r_dst);
            constexpr uint Z_COUNT = (BN == 64u) ? 8u : 4u;
            #pragma unroll
            for (uint e = 0u; e < Z_COUNT; ++e) {
                d4[e] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint gn = g + 1u;
        if (valid_col && gn < groups_per_row) {
            const uint rem4 = gn & 3u;
            if (rem4 == 0u) {
                if (gn + 3u < groups_per_row) {
                    s_q4 = *reinterpret_cast<device const packed_ushort4*>(s_base + gn);
                    b_q4 = *reinterpret_cast<device const packed_ushort4*>(b_base + gn);
                    s_u16 = s_q4.x;
                    b_u16 = b_q4.x;
                } else {
                    s_u16 = s_base[gn];
                    b_u16 = b_base[gn];
                }
            } else if (gn - rem4 + 3u < groups_per_row) {
                s_u16 = (rem4 == 1u) ? s_q4.y : ((rem4 == 2u) ? s_q4.z : s_q4.w);
                b_u16 = (rem4 == 1u) ? b_q4.y : ((rem4 == 2u) ? b_q4.z : b_q4.w);
            } else {
                s_u16 = s_base[gn];
                b_u16 = b_base[gn];
            }
            if constexpr (BN == 64u) {
                qw4 = *reinterpret_cast<device const uint4*>(w_base + ulong(gn * 8u));
            } else {
                qw2 = *reinterpret_cast<device const uint2*>(w_base + ulong(gn * 8u));
            }
        }

        auto lop = tensor(x_tile + ulong(g * TENSOR_K),
                          dextents<int32_t, 2>((int)TENSOR_K, (int)BM),
                          array<int, 2>({1, (int)in_features}));
        auto rop = tensor(cur_stage,
                          dextents<int32_t, 2>((int)TENSOR_K, (int)BN),
                          array<int, 2>({1, (int)TENSOR_K}));
        if (g == 0u) {
            op_set.run(lop, rop, acc);
        } else {
            op.run(lop, rop, acc);
        }
    }

    if constexpr (IS_W13) {
        #pragma unroll
        for (ushort i = 0; i + 3 < acc.get_capacity(); i += 4) {
            if (!acc.is_valid_element(i)) {
                continue;
            }
            auto idx0 = acc.get_multidimensional_index(i);
            const uint r_local = uint(idx0[1]);
            const uint c0 = col_base + uint(idx0[0]);
            if (r_local < row_count) {
                const uint gp = row_start + r_local;
                if (c0 + 3u < out_features) {
                    const float a0 = nn_tensor_eval_pair(
                        acc[i + 0], acc[i + 1], p.act_kind, p.gate_softcap, p.up_softcap);
                    const float a1 = nn_tensor_eval_pair(
                        acc[i + 2], acc[i + 3], p.act_kind, p.gate_softcap, p.up_softcap);
                    const ulong dst_off = ulong(gp) * ulong(p.intermediate_size) + ulong(c0 >> 1u);
                    *reinterpret_cast<device packed_half2*>(out + dst_off) = half2(
                        half(clamp(a0, -65504.0f, 65504.0f)),
                        half(clamp(a1, -65504.0f, 65504.0f)));
                } else if (c0 + 1u < out_features) {
                    const float a0 = nn_tensor_eval_pair(
                        acc[i + 0], acc[i + 1], p.act_kind, p.gate_softcap, p.up_softcap);
                    out[ulong(gp) * ulong(p.intermediate_size) + ulong(c0 >> 1u)] =
                        OutT(half(clamp(a0, -65504.0f, 65504.0f)));
                }
            }
        }
    } else {
        moe_coop_store_w2<BN>(
            acc, out, grouped_weights, row_start, row_count, col_base, out_features);
    }
}

#define DEFINE_MOE_TENSOR_BUCKET(SUFFIX, FMT_ENUM, BM_VAL, MTAG)                                \
    kernel void moe_gemm_w13_situ_##SUFFIX##_tensor_##MTAG(                                     \
        device const half* x_grouped_half [[buffer(0)]],                                        \
        device const uint* packed [[buffer(1)]],                                                \
        device const ushort* scales [[buffer(2)]],                                              \
        device const ushort* biases [[buffer(3)]],                                              \
        device const uint4* tile_descs [[buffer(4)]],                                           \
        device half* inter_half [[buffer(5)]],                                                  \
        constant MoeTensorExecParams& p [[buffer(6)]],                                          \
        uint3 grid [[threadgroup_position_in_grid]],                                            \
        uint3 tid [[thread_position_in_threadgroup]]                                            \
    ) {                                                                                         \
        alignas(16) threadgroup half wgt[TENSOR_COLS * TENSOR_K];                               \
        moe_gemm_tensor_impl<FMT_ENUM, BM_VAL, true, half, true>(                               \
            x_grouped_half, packed, scales, biases, nullptr, tile_descs, nullptr,               \
            inter_half, p, wgt, grid, tid                                                       \
        );                                                                                      \
    }                                                                                           \
    kernel void moe_gemm_w2_##SUFFIX##_tensor_##MTAG(                                           \
        device const half* inter_half [[buffer(0)]],                                            \
        device const uint* packed [[buffer(1)]],                                                \
        device const ushort* scales [[buffer(2)]],                                              \
        device const ushort* biases [[buffer(3)]],                                              \
        device const uint4* tile_descs [[buffer(4)]],                                           \
        device const float* grouped_weights [[buffer(5)]],                                      \
        device float* expert_y [[buffer(6)]],                                                   \
        constant MoeTensorExecParams& p [[buffer(7)]],                                          \
        uint3 grid [[threadgroup_position_in_grid]],                                            \
        uint3 tid [[thread_position_in_threadgroup]]                                            \
    ) {                                                                                         \
        alignas(16) threadgroup half wgt[TENSOR_COLS * TENSOR_K];                               \
        moe_gemm_tensor_impl<FMT_ENUM, BM_VAL, false, float, true>(                             \
            inter_half, packed, scales, biases, nullptr, tile_descs, grouped_weights,           \
            expert_y, p, wgt, grid, tid                                                         \
        );                                                                                      \
    }

#define DEFINE_MOE_TENSOR_ALL_BUCKETS(SUFFIX, FMT_ENUM)  \
    DEFINE_MOE_TENSOR_BUCKET(SUFFIX, FMT_ENUM, 64u, m64) \
    DEFINE_MOE_TENSOR_BUCKET(SUFFIX, FMT_ENUM, 32u, m32) \
    DEFINE_MOE_TENSOR_BUCKET(SUFFIX, FMT_ENUM, 16u, m16)

/// Zero-SRAM, barrier-free Apple10 `execution_simdgroup` (`16 x 32 x 16`) Q4G64 Grouped MoE
/// GEMM for `BM = 32` (`2 x 2` simdgroups, `128` threads) and `BM = 16` (`1 x 2` simdgroups,
/// `64` threads). Uses 2-group pipelined `uint2` weight loads and direct register-only
/// `SITU`/`SwiGLU` or `grouped_weights` epilogue (`~1.8x` higher DRAM BW than TG-SRAM staging).
template <uint BM, bool IS_W13, typename OutT, bool IS_INDEXED = false>
inline void moe_gemm_q4_tensor_sg_impl(device const half* act_grouped,
                                       device const uint* packed,
                                       device const ushort* scales,
                                       device const ushort* biases,
                                       device const uint4* tile_descs,
                                       device const float* grouped_weights,
                                       device OutT* out,
                                       constant MoeTensorExecParams& p,
                                       uint2 tgpig,
                                       ushort lane,
                                       ushort sg,
                                       ushort tg_threads,
                                       device const uint* grouped_tokens = nullptr) {
    constexpr int FRAG_M = 16;
    constexpr int FRAG_N = 32;
    constexpr int FRAG_K = 16;

    const uint4 desc_row = tile_descs[tgpig.y];
    const uint eid = desc_row.x;
    const uint row_start = desc_row.y;
    const uint row_count = desc_row.z;

    const uint out_features = IS_W13 ? (2u * p.intermediate_size) : p.hidden_size;
    const uint in_features = IS_W13 ? p.hidden_size : p.intermediate_size;
    const uint sg_n_count = (BM == 32u) ? 2u : max(2u, uint(tg_threads) >> 5u);
    const uint bn = sg_n_count * 32u;
    const uint sg_m = (BM == 32u) ? uint(sg & 1u) : 0u;
    const uint sg_n = (BM == 32u) ? uint(sg >> 1u) : uint(sg);
    if (sg_n >= sg_n_count || row_count == 0u) {
        return;
    }
    const uint local_row_base = sg_m * 16u;
    const uint col_base = tgpig.x * bn + sg_n * 32u;
    if (local_row_base >= row_count || col_base >= out_features) {
        return;
    }

    const uint words_per_row = in_features >> 3u;
    const uint groups_per_row = in_features >> 6u;
    const uint k_groups = groups_per_row;

    const uint qid = uint(lane >> 2u);
    const uint cx = (qid & 2u) | uint(lane & 1u);
    const uint cy = (qid & 4u) | uint((lane >> 1u) & 3u);

    constexpr auto desc = matmul2d_descriptor(
        FRAG_M,
        FRAG_N,
        FRAG_K,
        false,
        true,
        false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;

    const ulong expert_row_base = ulong(eid) * ulong(out_features);
    device const uint* w_ptr[4];
    #pragma unroll
    for (uint q = 0u; q < 4u; ++q) {
        const uint n_q = min(col_base + cy + 8u * q, out_features - 1u);
        w_ptr[q] = packed + (expert_row_base + ulong(n_q)) * ulong(words_per_row) + ulong(cx * 2u);
    }

    const uint col_lane = col_base + uint(lane);
    const bool valid_col_lane = (col_lane < out_features);
    const ulong sb_off =
        (expert_row_base + ulong(valid_col_lane ? col_lane : (out_features - 1u))) * ulong(groups_per_row);
    device const ushort* s_lane_ptr = scales + sb_off;
    device const ushort* b_lane_ptr = biases + sb_off;

    const bool has_r1 = (local_row_base + 8u < row_count);
    const uint r0 = min(local_row_base + cy, row_count - 1u);
    const uint r1 = min(local_row_base + cy + 8u, row_count - 1u);
    const uint src_r0 = IS_INDEXED ? grouped_tokens[row_start + r0] : (row_start + r0);
    const uint src_r1 = IS_INDEXED ? grouped_tokens[row_start + r1] : (row_start + r1);
    device const half* a_ptr0 =
        act_grouped + ulong(src_r0) * ulong(in_features) + ulong(cx * 16u);
    device const half* a_ptr1 =
        act_grouped + ulong(src_r1) * ulong(in_features) + ulong(cx * 16u);

    using ct_a_t = decltype(op.template get_left_input_cooperative_tensor<half, half, float>());
    using ct_b_t = decltype(op.template get_right_input_cooperative_tensor<half, half, float>());
    auto ct_a = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto ct_b = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto acc = op.template get_destination_cooperative_tensor<ct_a_t, ct_b_t, float>();

    #define NN_MOE_SG_ZERO_ACC(I) acc[I] = 0.0f;
    NN_MOE_SG_ZERO_ACC(0)  NN_MOE_SG_ZERO_ACC(1)  NN_MOE_SG_ZERO_ACC(2)  NN_MOE_SG_ZERO_ACC(3)
    NN_MOE_SG_ZERO_ACC(4)  NN_MOE_SG_ZERO_ACC(5)  NN_MOE_SG_ZERO_ACC(6)  NN_MOE_SG_ZERO_ACC(7)
    NN_MOE_SG_ZERO_ACC(8)  NN_MOE_SG_ZERO_ACC(9)  NN_MOE_SG_ZERO_ACC(10) NN_MOE_SG_ZERO_ACC(11)
    NN_MOE_SG_ZERO_ACC(12) NN_MOE_SG_ZERO_ACC(13) NN_MOE_SG_ZERO_ACC(14) NN_MOE_SG_ZERO_ACC(15)
    #undef NN_MOE_SG_ZERO_ACC

    #define MOE_SG_STEP_ONE(G_VAL, A_BASE, T_IDX, W0_H16, W1_H16, W2_H16, W3_H16, SC0, BI0, SC1, BI1, SC2, BI2, SC3, BI3) \
        { \
            const half4 db0 = nn_tensor_dequant4_h((W0_H16), (SC0), (BI0)); \
            const half4 db1 = nn_tensor_dequant4_h((W1_H16), (SC1), (BI1)); \
            const half4 db2 = nn_tensor_dequant4_h((W2_H16), (SC2), (BI2)); \
            const half4 db3 = nn_tensor_dequant4_h((W3_H16), (SC3), (BI3)); \
            ct_b[0]  = db0.x; ct_b[1]  = db0.y; ct_b[2]  = db0.z; ct_b[3]  = db0.w; \
            ct_b[4]  = db1.x; ct_b[5]  = db1.y; ct_b[6]  = db1.z; ct_b[7]  = db1.w; \
            ct_b[8]  = db2.x; ct_b[9]  = db2.y; ct_b[10] = db2.z; ct_b[11] = db2.w; \
            ct_b[12] = db3.x; ct_b[13] = db3.y; ct_b[14] = db3.z; ct_b[15] = db3.w; \
            const ulong a_off = (A_BASE) + ulong((T_IDX) * 4u); \
            const half4 a0 = *reinterpret_cast<device const half4*>(a_ptr0 + a_off); \
            const half4 a1 = has_r1 ? *reinterpret_cast<device const half4*>(a_ptr1 + a_off) : half4(0.0h); \
            ct_a[0] = a0.x; ct_a[1] = a0.y; ct_a[2] = a0.z; ct_a[3] = a0.w; \
            ct_a[4] = a1.x; ct_a[5] = a1.y; ct_a[6] = a1.z; ct_a[7] = a1.w; \
            op.run(ct_a, ct_b, acc); \
        }

    uint g = 0u;
    for (; g + 1u < k_groups; g += 2u) {
        ushort2 s_pair = ushort2(0u);
        ushort2 b_pair = ushort2(0u);
        if (valid_col_lane) {
            s_pair = *reinterpret_cast<device const packed_ushort2*>(s_lane_ptr + g);
            b_pair = *reinterpret_cast<device const packed_ushort2*>(b_lane_ptr + g);
        }
        const uint sb_a = uint(s_pair.x) | (uint(b_pair.x) << 16u);
        const uint sb_b = uint(s_pair.y) | (uint(b_pair.y) << 16u);

        const ulong w_off_a = ulong(g * 8u);
        const ulong w_off_b = ulong((g + 1u) * 8u);
        const uint2 wa0 = *reinterpret_cast<device const uint2*>(w_ptr[0] + w_off_a);
        const uint2 wa1 = *reinterpret_cast<device const uint2*>(w_ptr[1] + w_off_a);
        const uint2 wa2 = *reinterpret_cast<device const uint2*>(w_ptr[2] + w_off_a);
        const uint2 wa3 = *reinterpret_cast<device const uint2*>(w_ptr[3] + w_off_a);
        const uint2 wb0 = *reinterpret_cast<device const uint2*>(w_ptr[0] + w_off_b);
        const uint2 wb1 = *reinterpret_cast<device const uint2*>(w_ptr[1] + w_off_b);
        const uint2 wb2 = *reinterpret_cast<device const uint2*>(w_ptr[2] + w_off_b);
        const uint2 wb3 = *reinterpret_cast<device const uint2*>(w_ptr[3] + w_off_b);

        {
            const uint sba0 = simd_shuffle(sb_a, ushort(cy));
            const uint sba1 = simd_shuffle(sb_a, ushort(cy + 8u));
            const uint sba2 = simd_shuffle(sb_a, ushort(cy + 16u));
            const uint sba3 = simd_shuffle(sb_a, ushort(cy + 24u));
            const half2 sca0 = half2(half(as_type<float>(sba0 << 16u)));
            const half2 bia0 = half2(half(as_type<float>(sba0 & 0xffff0000u)));
            const half2 sca1 = half2(half(as_type<float>(sba1 << 16u)));
            const half2 bia1 = half2(half(as_type<float>(sba1 & 0xffff0000u)));
            const half2 sca2 = half2(half(as_type<float>(sba2 << 16u)));
            const half2 bia2 = half2(half(as_type<float>(sba2 & 0xffff0000u)));
            const half2 sca3 = half2(half(as_type<float>(sba3 << 16u)));
            const half2 bia3 = half2(half(as_type<float>(sba3 & 0xffff0000u)));
            const ulong a_base = ulong(g * 64u);
            MOE_SG_STEP_ONE(g, a_base, 0u, wa0.x & 0xffffu, wa1.x & 0xffffu, wa2.x & 0xffffu, wa3.x & 0xffffu, sca0, bia0, sca1, bia1, sca2, bia2, sca3, bia3)
            MOE_SG_STEP_ONE(g, a_base, 1u, wa0.x >> 16u,    wa1.x >> 16u,    wa2.x >> 16u,    wa3.x >> 16u,    sca0, bia0, sca1, bia1, sca2, bia2, sca3, bia3)
            MOE_SG_STEP_ONE(g, a_base, 2u, wa0.y & 0xffffu, wa1.y & 0xffffu, wa2.y & 0xffffu, wa3.y & 0xffffu, sca0, bia0, sca1, bia1, sca2, bia2, sca3, bia3)
            MOE_SG_STEP_ONE(g, a_base, 3u, wa0.y >> 16u,    wa1.y >> 16u,    wa2.y >> 16u,    wa3.y >> 16u,    sca0, bia0, sca1, bia1, sca2, bia2, sca3, bia3)
        }
        {
            const uint sbb0 = simd_shuffle(sb_b, ushort(cy));
            const uint sbb1 = simd_shuffle(sb_b, ushort(cy + 8u));
            const uint sbb2 = simd_shuffle(sb_b, ushort(cy + 16u));
            const uint sbb3 = simd_shuffle(sb_b, ushort(cy + 24u));
            const half2 scb0 = half2(half(as_type<float>(sbb0 << 16u)));
            const half2 bib0 = half2(half(as_type<float>(sbb0 & 0xffff0000u)));
            const half2 scb1 = half2(half(as_type<float>(sbb1 << 16u)));
            const half2 bib1 = half2(half(as_type<float>(sbb1 & 0xffff0000u)));
            const half2 scb2 = half2(half(as_type<float>(sbb2 << 16u)));
            const half2 bib2 = half2(half(as_type<float>(sbb2 & 0xffff0000u)));
            const half2 scb3 = half2(half(as_type<float>(sbb3 << 16u)));
            const half2 bib3 = half2(half(as_type<float>(sbb3 & 0xffff0000u)));
            const ulong a_base = ulong((g + 1u) * 64u);
            MOE_SG_STEP_ONE(g + 1u, a_base, 0u, wb0.x & 0xffffu, wb1.x & 0xffffu, wb2.x & 0xffffu, wb3.x & 0xffffu, scb0, bib0, scb1, bib1, scb2, bib2, scb3, bib3)
            MOE_SG_STEP_ONE(g + 1u, a_base, 1u, wb0.x >> 16u,    wb1.x >> 16u,    wb2.x >> 16u,    wb3.x >> 16u,    scb0, bib0, scb1, bib1, scb2, bib2, scb3, bib3)
            MOE_SG_STEP_ONE(g + 1u, a_base, 2u, wb0.y & 0xffffu, wb1.y & 0xffffu, wb2.y & 0xffffu, wb3.y & 0xffffu, scb0, bib0, scb1, bib1, scb2, bib2, scb3, bib3)
            MOE_SG_STEP_ONE(g + 1u, a_base, 3u, wb0.y >> 16u,    wb1.y >> 16u,    wb2.y >> 16u,    wb3.y >> 16u,    scb0, bib0, scb1, bib1, scb2, bib2, scb3, bib3)
        }
    }
    if (g < k_groups) {
        const ushort s_u16 = valid_col_lane ? s_lane_ptr[g] : ushort(0u);
        const ushort b_u16 = valid_col_lane ? b_lane_ptr[g] : ushort(0u);
        const uint sb = uint(s_u16) | (uint(b_u16) << 16u);
        const uint sb0 = simd_shuffle(sb, ushort(cy));
        const uint sb1 = simd_shuffle(sb, ushort(cy + 8u));
        const uint sb2 = simd_shuffle(sb, ushort(cy + 16u));
        const uint sb3 = simd_shuffle(sb, ushort(cy + 24u));
        const half2 sc0 = half2(half(as_type<float>(sb0 << 16u)));
        const half2 bi0 = half2(half(as_type<float>(sb0 & 0xffff0000u)));
        const half2 sc1 = half2(half(as_type<float>(sb1 << 16u)));
        const half2 bi1 = half2(half(as_type<float>(sb1 & 0xffff0000u)));
        const half2 sc2 = half2(half(as_type<float>(sb2 << 16u)));
        const half2 bi2 = half2(half(as_type<float>(sb2 & 0xffff0000u)));
        const half2 sc3 = half2(half(as_type<float>(sb3 << 16u)));
        const half2 bi3 = half2(half(as_type<float>(sb3 & 0xffff0000u)));
        const ulong w_off = ulong(g * 8u);
        const uint2 wv0 = *reinterpret_cast<device const uint2*>(w_ptr[0] + w_off);
        const uint2 wv1 = *reinterpret_cast<device const uint2*>(w_ptr[1] + w_off);
        const uint2 wv2 = *reinterpret_cast<device const uint2*>(w_ptr[2] + w_off);
        const uint2 wv3 = *reinterpret_cast<device const uint2*>(w_ptr[3] + w_off);
        const ulong a_base = ulong(g * 64u);
        MOE_SG_STEP_ONE(g, a_base, 0u, wv0.x & 0xffffu, wv1.x & 0xffffu, wv2.x & 0xffffu, wv3.x & 0xffffu, sc0, bi0, sc1, bi1, sc2, bi2, sc3, bi3)
        MOE_SG_STEP_ONE(g, a_base, 1u, wv0.x >> 16u,    wv1.x >> 16u,    wv2.x >> 16u,    wv3.x >> 16u,    sc0, bi0, sc1, bi1, sc2, bi2, sc3, bi3)
        MOE_SG_STEP_ONE(g, a_base, 2u, wv0.y & 0xffffu, wv1.y & 0xffffu, wv2.y & 0xffffu, wv3.y & 0xffffu, sc0, bi0, sc1, bi1, sc2, bi2, sc3, bi3)
        MOE_SG_STEP_ONE(g, a_base, 3u, wv0.y >> 16u,    wv1.y >> 16u,    wv2.y >> 16u,    wv3.y >> 16u,    sc0, bi0, sc1, bi1, sc2, bi2, sc3, bi3)
    }
    #undef MOE_SG_STEP_ONE

    // Direct register epilogue using Apple10's verified `16 x 32` coordinate layout:
    // `r in {0, 1}` -> `r_local = local_row_base + r*8 + cy`,
    // `half_n in {0, 1}` -> 4 consecutive cols `n0 = col_base + cx*4 + half_n*16 + {0..3}` at `e0 = half_n*8 + r*4`.
    #pragma unroll
    for (uint r = 0u; r < 2u; ++r) {
        const uint r_local = local_row_base + r * 8u + cy;
        if (r_local >= row_count) {
            continue;
        }
        const uint gp = row_start + r_local;
        if constexpr (IS_W13) {
            #pragma unroll
            for (uint half_n = 0u; half_n < 2u; ++half_n) {
                const uint n0 = col_base + cx * 4u + half_n * 16u;
                const int e0 = int(half_n * 8u + r * 4u);
                if (n0 + 3u < out_features) {
                    const float a0 = nn_tensor_eval_pair(
                        acc[e0 + 0], acc[e0 + 1], p.act_kind, p.gate_softcap, p.up_softcap);
                    const float a1 = nn_tensor_eval_pair(
                        acc[e0 + 2], acc[e0 + 3], p.act_kind, p.gate_softcap, p.up_softcap);
                    const ulong dst_off = ulong(gp) * ulong(p.intermediate_size) + ulong(n0 >> 1u);
                    *reinterpret_cast<device packed_half2*>(out + dst_off) = half2(
                        half(clamp(a0, -65504.0f, 65504.0f)),
                        half(clamp(a1, -65504.0f, 65504.0f)));
                } else {
                    if (n0 + 1u < out_features) {
                        const float a0 = nn_tensor_eval_pair(
                            acc[e0 + 0], acc[e0 + 1], p.act_kind, p.gate_softcap, p.up_softcap);
                        out[ulong(gp) * ulong(p.intermediate_size) + ulong(n0 >> 1u)] =
                            OutT(half(clamp(a0, -65504.0f, 65504.0f)));
                    }
                    if (n0 + 3u < out_features) {
                        const float a1 = nn_tensor_eval_pair(
                            acc[e0 + 2], acc[e0 + 3], p.act_kind, p.gate_softcap, p.up_softcap);
                        out[ulong(gp) * ulong(p.intermediate_size) + ulong((n0 >> 1u) + 1u)] =
                            OutT(half(clamp(a1, -65504.0f, 65504.0f)));
                    }
                }
            }
        } else {
            const float rw = grouped_weights[gp];
            #pragma unroll
            for (uint half_n = 0u; half_n < 2u; ++half_n) {
                const uint n0 = col_base + cx * 4u + half_n * 16u;
                const int e0 = int(half_n * 8u + r * 4u);
                if (((out_features & 3u) == 0u) && (n0 + 3u < out_features)) {
                    device OutT* dst = out + ulong(gp) * ulong(out_features) + ulong(n0);
                    moe_sg_store_w2_vec4(
                        dst, float4(acc[e0 + 0], acc[e0 + 1], acc[e0 + 2], acc[e0 + 3]) * rw);
                } else {
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j) {
                        if (n0 + j < out_features) {
                            out[ulong(gp) * ulong(out_features) + ulong(n0 + j)] =
                                OutT(acc[e0 + int(j)] * rw);
                        }
                    }
                }
            }
        }
    }
}

#define DEFINE_MOE_TENSOR_Q4_SG_BUCKET(BM_VAL, MTAG)                                            \
    kernel void moe_gemm_w13_situ_q4_tensor_##MTAG(                                             \
        device const half* x_grouped_half [[buffer(0)]],                                        \
        device const uint* packed [[buffer(1)]],                                                \
        device const ushort* scales [[buffer(2)]],                                              \
        device const ushort* biases [[buffer(3)]],                                              \
        device const uint4* tile_descs [[buffer(4)]],                                           \
        device half* inter_half [[buffer(5)]],                                                  \
        constant MoeTensorExecParams& p [[buffer(6)]],                                          \
        uint2 tgpig [[threadgroup_position_in_grid]],                                           \
        ushort lane [[thread_index_in_simdgroup]],                                              \
        ushort sg [[simdgroup_index_in_threadgroup]],                                           \
        ushort2 tgp [[threads_per_threadgroup]]                                                 \
    ) {                                                                                         \
        moe_gemm_q4_tensor_sg_impl<BM_VAL, true, half>(                                         \
            x_grouped_half, packed, scales, biases, tile_descs, nullptr,                        \
            inter_half, p, tgpig, lane, sg, tgp.x                                               \
        );                                                                                      \
    }                                                                                           \
    kernel void moe_gemm_w13_situ_q4_idx_tensor_##MTAG(                                         \
        device const half* x_half [[buffer(0)]],                                                \
        device const uint* packed [[buffer(1)]],                                                \
        device const ushort* scales [[buffer(2)]],                                              \
        device const ushort* biases [[buffer(3)]],                                              \
        device const uint4* tile_descs [[buffer(4)]],                                           \
        device const uint* grouped_tokens [[buffer(5)]],                                        \
        device half* inter_half [[buffer(6)]],                                                  \
        constant MoeTensorExecParams& p [[buffer(7)]],                                          \
        uint2 tgpig [[threadgroup_position_in_grid]],                                           \
        ushort lane [[thread_index_in_simdgroup]],                                              \
        ushort sg [[simdgroup_index_in_threadgroup]],                                           \
        ushort2 tgp [[threads_per_threadgroup]]                                                 \
    ) {                                                                                         \
        moe_gemm_q4_tensor_sg_impl<BM_VAL, true, half, true>(                                   \
            x_half, packed, scales, biases, tile_descs, nullptr,                                \
            inter_half, p, tgpig, lane, sg, tgp.x, grouped_tokens                               \
        );                                                                                      \
    }                                                                                           \
    kernel void moe_gemm_w2_q4_tensor_##MTAG(                                                   \
        device const half* inter_half [[buffer(0)]],                                            \
        device const uint* packed [[buffer(1)]],                                                \
        device const ushort* scales [[buffer(2)]],                                              \
        device const ushort* biases [[buffer(3)]],                                              \
        device const uint4* tile_descs [[buffer(4)]],                                           \
        device const float* grouped_weights [[buffer(5)]],                                      \
        device float* expert_y [[buffer(6)]],                                                   \
        constant MoeTensorExecParams& p [[buffer(7)]],                                          \
        uint2 tgpig [[threadgroup_position_in_grid]],                                           \
        ushort lane [[thread_index_in_simdgroup]],                                              \
        ushort sg [[simdgroup_index_in_threadgroup]],                                           \
        ushort2 tgp [[threads_per_threadgroup]]                                                 \
    ) {                                                                                         \
        moe_gemm_q4_tensor_sg_impl<BM_VAL, false, float>(                                       \
            inter_half, packed, scales, biases, tile_descs, grouped_weights,                    \
            expert_y, p, tgpig, lane, sg, tgp.x                                                 \
        );                                                                                      \
    }                                                                                           \
    kernel void moe_gemm_w2_q4_tensor_bf16_##MTAG(                                              \
        device const half* inter_half [[buffer(0)]],                                            \
        device const uint* packed [[buffer(1)]],                                                \
        device const ushort* scales [[buffer(2)]],                                              \
        device const ushort* biases [[buffer(3)]],                                              \
        device const uint4* tile_descs [[buffer(4)]],                                           \
        device const float* grouped_weights [[buffer(5)]],                                      \
        device bfloat* expert_y_bf16 [[buffer(6)]],                                             \
        constant MoeTensorExecParams& p [[buffer(7)]],                                          \
        uint2 tgpig [[threadgroup_position_in_grid]],                                           \
        ushort lane [[thread_index_in_simdgroup]],                                              \
        ushort sg [[simdgroup_index_in_threadgroup]],                                           \
        ushort2 tgp [[threads_per_threadgroup]]                                                 \
    ) {                                                                                         \
        moe_gemm_q4_tensor_sg_impl<BM_VAL, false, bfloat>(                                      \
            inter_half, packed, scales, biases, tile_descs, grouped_weights,                    \
            expert_y_bf16, p, tgpig, lane, sg, tgp.x                                            \
        );                                                                                      \
    }

#define DEFINE_MOE_TENSOR_Q4_COOP_BUCKET(BM_VAL, BN_VAL, MTAG)                                  \
    kernel void moe_gemm_w13_situ_q4_tensor_##MTAG(                                             \
        device const half* x_grouped_half [[buffer(0)]],                                        \
        device const uint* packed [[buffer(1)]],                                                \
        device const ushort* scales [[buffer(2)]],                                              \
        device const ushort* biases [[buffer(3)]],                                              \
        device const uint4* tile_descs [[buffer(4)]],                                           \
        device half* inter_half [[buffer(5)]],                                                  \
        constant MoeTensorExecParams& p [[buffer(6)]],                                          \
        uint3 grid [[threadgroup_position_in_grid]],                                            \
        uint3 tid [[thread_position_in_threadgroup]]                                            \
    ) {                                                                                         \
        alignas(16) threadgroup half wgt[2u * BN_VAL * TENSOR_K];                               \
        moe_gemm_q4_tensor_coop_impl<BM_VAL, true, half, BN_VAL>(                               \
            x_grouped_half, packed, scales, biases, tile_descs, nullptr,                        \
            inter_half, p, wgt, grid, tid                                                       \
        );                                                                                      \
    }                                                                                           \
    kernel void moe_gemm_w2_q4_tensor_##MTAG(                                                   \
        device const half* inter_half [[buffer(0)]],                                            \
        device const uint* packed [[buffer(1)]],                                                \
        device const ushort* scales [[buffer(2)]],                                              \
        device const ushort* biases [[buffer(3)]],                                              \
        device const uint4* tile_descs [[buffer(4)]],                                           \
        device const float* grouped_weights [[buffer(5)]],                                      \
        device float* expert_y [[buffer(6)]],                                                   \
        constant MoeTensorExecParams& p [[buffer(7)]],                                          \
        uint3 grid [[threadgroup_position_in_grid]],                                            \
        uint3 tid [[thread_position_in_threadgroup]]                                            \
    ) {                                                                                         \
        alignas(16) threadgroup half wgt[2u * BN_VAL * TENSOR_K];                               \
        moe_gemm_q4_tensor_coop_impl<BM_VAL, false, float, BN_VAL>(                             \
            inter_half, packed, scales, biases, tile_descs, grouped_weights,                    \
            expert_y, p, wgt, grid, tid                                                         \
        );                                                                                      \
    }                                                                                           \
    kernel void moe_gemm_w2_q4_tensor_bf16_##MTAG(                                              \
        device const half* inter_half [[buffer(0)]],                                            \
        device const uint* packed [[buffer(1)]],                                                \
        device const ushort* scales [[buffer(2)]],                                              \
        device const ushort* biases [[buffer(3)]],                                              \
        device const uint4* tile_descs [[buffer(4)]],                                           \
        device const float* grouped_weights [[buffer(5)]],                                      \
        device bfloat* expert_y_bf16 [[buffer(6)]],                                             \
        constant MoeTensorExecParams& p [[buffer(7)]],                                          \
        uint3 grid [[threadgroup_position_in_grid]],                                            \
        uint3 tid [[thread_position_in_threadgroup]]                                            \
    ) {                                                                                         \
        alignas(16) threadgroup half wgt[2u * BN_VAL * TENSOR_K];                               \
        moe_gemm_q4_tensor_coop_impl<BM_VAL, false, bfloat, BN_VAL>(                            \
            inter_half, packed, scales, biases, tile_descs, grouped_weights,                    \
            expert_y_bf16, p, wgt, grid, tid                                                    \
        );                                                                                      \
    }

/// Zero-SRAM, barrier-free Apple10 W4A8 (`int8 x int8 -> int32` per 64-group) Q4G64 Grouped MoE
/// GEMM (`m128`: `4x1` SGs `128x32`; `m64`: `2x2` SGs `64x64`; `m32`: `2x2` SGs `32x64` `TWO_HF=false`;
/// `m16`: `1x2` SGs `16x64` `TWO_HF=false`).
/// - `IS_W13 == true`: reads un-gathered `x_codes[num_tokens, hidden_size]` via `grouped_tokens`
///   (`1.3 MB` L2-resident across all experts, zero gather kernel!) and writes exact FP32 `SITU`
///   into `inter_f32[total_assign, intermediate_size]`.
/// - `IS_W13 == false`: reads `inter_codes[total_assign, intermediate_size]` and writes weighted
///   FP32 `expert_y[total_assign, hidden_size]`.
template <uint SG_M, uint SG_N, bool TWO_HF, bool PIPE_2G, bool IS_W13>
inline void moe_gemm_q4_w4a8_tensor_sg_impl(device const char* act_codes,
                                            device const float2* act_scales,
                                            device const uint* packed,
                                            device const ushort* w_scales,
                                            device const ushort* w_biases,
                                            device const uint4* tile_descs,
                                            device const uint* grouped_tokens,
                                            device const float* grouped_weights,
                                            device bfloat* out,
                                            constant MoeTensorExecParams& p,
                                            uint2 tgpig,
                                            ushort lane,
                                            ushort sg) {
    const uint4 desc_row = tile_descs[tgpig.y];
    const uint eid = desc_row.x;
    const uint row_start = desc_row.y;
    const uint row_count = desc_row.z;

    const uint out_features = IS_W13 ? (2u * p.intermediate_size) : p.hidden_size;
    const uint in_features = IS_W13 ? p.hidden_size : p.intermediate_size;
    const uint storage_rows = IS_W13 ? p.pad0 : p.pad1;

    const uint sg_m = (SG_N == 1u) ? uint(sg) : (uint(sg) % SG_M);
    const uint sg_n = (SG_N == 1u) ? 0u : (uint(sg) / SG_M);
    if (sg_m >= SG_M || sg_n >= SG_N || row_count == 0u) {
        return;
    }
    constexpr uint ROWS_PER_SG = TWO_HF ? 32u : 16u;
    const uint local_row_base = sg_m * ROWS_PER_SG;
    const uint col_base = tgpig.x * (SG_N * 32u) + sg_n * 32u;
    if (local_row_base >= row_count || col_base >= out_features) {
        return;
    }

    const uint words_per_row = in_features >> 3u;
    const uint groups_per_row = in_features >> 6u;
    const uint k_groups = groups_per_row;
    const short2 coord = nn_w4a8_coord(lane);
    const uint cx = uint(coord.x >> 2);
    const uint cy = uint(coord.y);

    constexpr auto desc_acc = matmul2d_descriptor(
        W4A8_FRAG_M,
        W4A8_FRAG_N,
        W4A8_FRAG_K,
        false,
        true,
        false,
        matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_set = matmul2d_descriptor(
        W4A8_FRAG_M,
        W4A8_FRAG_N,
        W4A8_FRAG_K,
        false,
        true,
        false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc_acc, execution_simdgroup> op;
    matmul2d<desc_set, execution_simdgroup> op_set;

    using ct_a_t = decltype(op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>());
    using ct_b_t = decltype(op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>());
    auto ct_a = op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto ct_b = op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto acc0 = op.template get_destination_cooperative_tensor<ct_a_t, ct_b_t, int32_t>();

    float cf0[W4A8_ELEMENTS];
    #pragma unroll
    for (int e = 0; e < W4A8_ELEMENTS; ++e) {
        cf0[e] = 0.0f;
    }

    const ulong expert_row_base = ulong(eid) * ulong(out_features);
    device const uint* w_ptr[4];
    #pragma unroll
    for (uint q = 0u; q < 4u; ++q) {
        const uint n_q = min(col_base + cy + 8u * q, out_features - 1u);
        w_ptr[q] = packed + (expert_row_base + ulong(n_q)) * ulong(words_per_row) + ulong(cx * 2u);
    }

    const uint col_lane = col_base + uint(lane);
    const bool valid_col_lane = (col_lane < out_features);
    const ulong sb_off =
        (expert_row_base + ulong(valid_col_lane ? col_lane : (out_features - 1u))) * ulong(groups_per_row);
    device const ushort* s_lane_ptr = w_scales + sb_off;
    device const ushort* b_lane_ptr = w_biases + sb_off;

    const uint gp00 = row_start + min(local_row_base + cy, row_count - 1u);
    const uint gp01 = row_start + min(local_row_base + cy + 8u, row_count - 1u);
    const uint m00 = IS_W13 ? grouped_tokens[gp00] : gp00;
    const uint m01 = IS_W13 ? grouped_tokens[gp01] : gp01;
    device const char* a_ptr00 = act_codes + ulong(m00) * ulong(in_features) + ulong(cx * 16u);
    device const char* a_ptr01 = act_codes + ulong(m01) * ulong(in_features) + ulong(cx * 16u);

    if constexpr (!TWO_HF) {
        #define MOE_W4A8_RUN_G1(G_IDX, SB_VAL, WV_ARR) \
            { \
                const ulong a_base = ulong((G_IDX) * 64u); \
                const uint4 qa00 = uint4(*reinterpret_cast<device const packed_uint4*>(a_ptr00 + a_base)); \
                const uint4 qa01 = uint4(*reinterpret_cast<device const packed_uint4*>(a_ptr01 + a_base)); \
                const ulong sc_base = ulong((G_IDX)) * ulong(storage_rows); \
                const float2 sa00 = act_scales[sc_base + ulong(m00)]; \
                const float2 sa01 = act_scales[sc_base + ulong(m01)]; \
                _Pragma("unroll") \
                for (uint t = 0u; t < 4u; ++t) { \
                    _Pragma("unroll") \
                    for (int q = 0; q < 4; ++q) { \
                        const uint word = (t < 2u) ? (WV_ARR)[q].x : (WV_ARR)[q].y; \
                        const uint bits = (word >> (4u * (t & 1u))) & 0x0f0f0f0fu; \
                        const char4 quad = as_type<char4>(bits); \
                        const int base = q * 4; \
                        ct_b[base + 0] = quad.x; \
                        ct_b[base + 1] = quad.y; \
                        ct_b[base + 2] = quad.z; \
                        ct_b[base + 3] = quad.w; \
                    } \
                    const uint u0 = (t == 0u) ? qa00.x : ((t == 1u) ? qa00.y : ((t == 2u) ? qa00.z : qa00.w)); \
                    const uint u1 = (t == 0u) ? qa01.x : ((t == 1u) ? qa01.y : ((t == 2u) ? qa01.z : qa01.w)); \
                    const char4 c0 = as_type<char4>(u0); \
                    const char4 c1 = as_type<char4>(u1); \
                    ct_a[0] = c0.x; ct_a[1] = c0.y; ct_a[2] = c0.z; ct_a[3] = c0.w; \
                    ct_a[4] = c1.x; ct_a[5] = c1.y; ct_a[6] = c1.z; ct_a[7] = c1.w; \
                    if (t == 0u) { \
                        op_set.run(ct_a, ct_b, acc0); \
                    } else { \
                        op.run(ct_a, ct_b, acc0); \
                    } \
                } \
                float sw[8]; \
                float bw[8]; \
                _Pragma("unroll") \
                for (int j = 0; j < 4; ++j) { \
                    const uint sb0 = simd_shuffle((SB_VAL), ushort(coord.x + j)); \
                    const uint sb1 = simd_shuffle((SB_VAL), ushort(coord.x + 16 + j)); \
                    sw[j] = as_type<float>(sb0 << 16u); \
                    bw[j] = as_type<float>(sb0 & 0xffff0000u); \
                    sw[j + 4] = as_type<float>(sb1 << 16u); \
                    bw[j + 4] = as_type<float>(sb1 & 0xffff0000u); \
                } \
                _Pragma("unroll") \
                for (int e = 0; e < W4A8_ELEMENTS; ++e) { \
                    const float2 sa = (((e & 7) >> 2) == 0) ? sa00 : sa01; \
                    const int c_idx = (e & 3) + ((e >> 3) << 2); \
                    cf0[e] = fma(sa.x * sw[c_idx], float(acc0[e]), fma(bw[c_idx], sa.y, cf0[e])); \
                } \
            }

        ushort4 s_cache = ushort4(0u);
        ushort4 b_cache = ushort4(0u);
        uint g = 0u;
        for (; g + 1u < k_groups; g += 2u) {
            if ((g & 3u) == 0u && valid_col_lane) {
                if (g + 3u < k_groups) {
                    s_cache = ushort4(*reinterpret_cast<device const packed_ushort4*>(s_lane_ptr + g));
                    b_cache = ushort4(*reinterpret_cast<device const packed_ushort4*>(b_lane_ptr + g));
                } else {
                    s_cache = ushort4(
                        s_lane_ptr[g],
                        s_lane_ptr[g + 1u],
                        (g + 2u < k_groups) ? s_lane_ptr[g + 2u] : ushort(0u),
                        ushort(0u));
                    b_cache = ushort4(
                        b_lane_ptr[g],
                        b_lane_ptr[g + 1u],
                        (g + 2u < k_groups) ? b_lane_ptr[g + 2u] : ushort(0u),
                        ushort(0u));
                }
            }
            const bool hi_pair = ((g & 2u) != 0u);
            const uint sb_a = hi_pair
                ? (uint(s_cache.z) | (uint(b_cache.z) << 16u))
                : (uint(s_cache.x) | (uint(b_cache.x) << 16u));
            const uint sb_b = hi_pair
                ? (uint(s_cache.w) | (uint(b_cache.w) << 16u))
                : (uint(s_cache.y) | (uint(b_cache.y) << 16u));

            uint2 wa[4];
            uint2 wb[4];
            const ulong w_off_a = ulong(g * 8u);
            const ulong w_off_b = ulong((g + 1u) * 8u);
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                wa[q] = *reinterpret_cast<device const uint2*>(w_ptr[q] + w_off_a);
                wb[q] = *reinterpret_cast<device const uint2*>(w_ptr[q] + w_off_b);
            }
            MOE_W4A8_RUN_G1(g, sb_a, wa)
            MOE_W4A8_RUN_G1(g + 1u, sb_b, wb)
        }
        if (g < k_groups) {
            const ushort s_u16 = valid_col_lane ? s_lane_ptr[g] : ushort(0u);
            const ushort b_u16 = valid_col_lane ? b_lane_ptr[g] : ushort(0u);
            const uint sb_lane = uint(s_u16) | (uint(b_u16) << 16u);
            uint2 wv[4];
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                wv[q] = *reinterpret_cast<device const uint2*>(w_ptr[q] + ulong(g * 8u));
            }
            MOE_W4A8_RUN_G1(g, sb_lane, wv)
        }
        #undef MOE_W4A8_RUN_G1

        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const uint r_local = local_row_base + uint(r * 8) + cy;
            if (r_local >= row_count) {
                continue;
            }
            const uint gp = row_start + r_local;
            if constexpr (IS_W13) {
                #pragma unroll
                for (int half_n = 0; half_n < 2; ++half_n) {
                    const uint n0 = col_base + uint(coord.x) + uint(half_n * 16);
                    const int e0 = half_n * 8 + r * 4;
                    if (n0 + 3u < out_features) {
                        const float a0 = nn_tensor_eval_pair(
                            cf0[e0 + 0], cf0[e0 + 1], p.act_kind, p.gate_softcap, p.up_softcap);
                        const float a1 = nn_tensor_eval_pair(
                            cf0[e0 + 2], cf0[e0 + 3], p.act_kind, p.gate_softcap, p.up_softcap);
                        const ulong dst_off = ulong(gp) * ulong(p.intermediate_size) + ulong(n0 >> 1u);
                        out[dst_off] = bfloat(a0);
                        out[dst_off + 1ul] = bfloat(a1);
                    } else if (n0 + 1u < out_features) {
                        const float a0 = nn_tensor_eval_pair(
                            cf0[e0 + 0], cf0[e0 + 1], p.act_kind, p.gate_softcap, p.up_softcap);
                        out[ulong(gp) * ulong(p.intermediate_size) + ulong(n0 >> 1u)] = bfloat(a0);
                    }
                }
            } else {
                const float rw = grouped_weights[gp];
                #pragma unroll
                for (int half_n = 0; half_n < 2; ++half_n) {
                    const uint n0 = col_base + uint(coord.x) + uint(half_n * 16);
                    const int e0 = half_n * 8 + r * 4;
                    if (((out_features & 3u) == 0u) && (n0 + 3u < out_features)) {
                        *reinterpret_cast<device bfloat4*>(out + ulong(gp) * ulong(out_features) + ulong(n0)) =
                            bfloat4(
                                bfloat(cf0[e0 + 0] * rw),
                                bfloat(cf0[e0 + 1] * rw),
                                bfloat(cf0[e0 + 2] * rw),
                                bfloat(cf0[e0 + 3] * rw));
                    } else {
                        #pragma unroll
                        for (uint j = 0u; j < 4u; ++j) {
                            if (n0 + j < out_features) {
                                out[ulong(gp) * ulong(out_features) + ulong(n0 + j)] =
                                    bfloat(cf0[e0 + int(j)] * rw);
                            }
                        }
                    }
                }
            }
        }
        return;
    }

    auto acc1 = op.template get_destination_cooperative_tensor<ct_a_t, ct_b_t, int32_t>();
    float cf1[W4A8_ELEMENTS];
    #pragma unroll
    for (int e = 0; e < W4A8_ELEMENTS; ++e) {
        cf1[e] = 0.0f;
    }

    const bool has_hf1 = (local_row_base + 16u < row_count);
    const uint gp10 = row_start + min(local_row_base + 16u + cy, row_count - 1u);
    const uint gp11 = row_start + min(local_row_base + 24u + cy, row_count - 1u);
    const uint m10 = IS_W13 ? grouped_tokens[gp10] : gp10;
    const uint m11 = IS_W13 ? grouped_tokens[gp11] : gp11;
    device const char* a_ptr10 = act_codes + ulong(m10) * ulong(in_features) + ulong(cx * 16u);
    device const char* a_ptr11 = act_codes + ulong(m11) * ulong(in_features) + ulong(cx * 16u);

    if constexpr (PIPE_2G) {
        #define MOE_W4A8_RUN_G2(G_IDX, SB_VAL, WV_ARR) \
            { \
                const ulong a_base = ulong((G_IDX) * 64u); \
                const uint4 qa00 = uint4(*reinterpret_cast<device const packed_uint4*>(a_ptr00 + a_base)); \
                const uint4 qa01 = uint4(*reinterpret_cast<device const packed_uint4*>(a_ptr01 + a_base)); \
                const uint4 qa10 = uint4(*reinterpret_cast<device const packed_uint4*>(a_ptr10 + a_base)); \
                const uint4 qa11 = uint4(*reinterpret_cast<device const packed_uint4*>(a_ptr11 + a_base)); \
                _Pragma("unroll") \
                for (uint t = 0u; t < 4u; ++t) { \
                    _Pragma("unroll") \
                    for (int q = 0; q < 4; ++q) { \
                        const uint word = (t < 2u) ? (WV_ARR)[q].x : (WV_ARR)[q].y; \
                        const uint bits = (word >> (4u * (t & 1u))) & 0x0f0f0f0fu; \
                        const char4 quad = as_type<char4>(bits); \
                        const int base = q * 4; \
                        ct_b[base + 0] = quad.x; \
                        ct_b[base + 1] = quad.y; \
                        ct_b[base + 2] = quad.z; \
                        ct_b[base + 3] = quad.w; \
                    } \
                    { \
                        const uint u0 = (t == 0u) ? qa00.x : ((t == 1u) ? qa00.y : ((t == 2u) ? qa00.z : qa00.w)); \
                        const uint u1 = (t == 0u) ? qa01.x : ((t == 1u) ? qa01.y : ((t == 2u) ? qa01.z : qa01.w)); \
                        const char4 c0 = as_type<char4>(u0); \
                        const char4 c1 = as_type<char4>(u1); \
                        ct_a[0] = c0.x; ct_a[1] = c0.y; ct_a[2] = c0.z; ct_a[3] = c0.w; \
                        ct_a[4] = c1.x; ct_a[5] = c1.y; ct_a[6] = c1.z; ct_a[7] = c1.w; \
                        if (t == 0u) { \
                            op_set.run(ct_a, ct_b, acc0); \
                        } else { \
                            op.run(ct_a, ct_b, acc0); \
                        } \
                    } \
                    { \
                        const uint u0 = (t == 0u) ? qa10.x : ((t == 1u) ? qa10.y : ((t == 2u) ? qa10.z : qa10.w)); \
                        const uint u1 = (t == 0u) ? qa11.x : ((t == 1u) ? qa11.y : ((t == 2u) ? qa11.z : qa11.w)); \
                        const char4 c0 = as_type<char4>(u0); \
                        const char4 c1 = as_type<char4>(u1); \
                        ct_a[0] = c0.x; ct_a[1] = c0.y; ct_a[2] = c0.z; ct_a[3] = c0.w; \
                        ct_a[4] = c1.x; ct_a[5] = c1.y; ct_a[6] = c1.z; ct_a[7] = c1.w; \
                        if (t == 0u) { \
                            op_set.run(ct_a, ct_b, acc1); \
                        } else { \
                            op.run(ct_a, ct_b, acc1); \
                        } \
                    } \
                } \
                const ulong sc_base = ulong((G_IDX)) * ulong(storage_rows); \
                const float2 sa00 = act_scales[sc_base + ulong(m00)]; \
                const float2 sa01 = act_scales[sc_base + ulong(m01)]; \
                const float2 sa10 = act_scales[sc_base + ulong(m10)]; \
                const float2 sa11 = act_scales[sc_base + ulong(m11)]; \
                float sw[8]; \
                float bw[8]; \
                _Pragma("unroll") \
                for (int j = 0; j < 4; ++j) { \
                    const uint sb0 = simd_shuffle((SB_VAL), ushort(coord.x + j)); \
                    const uint sb1 = simd_shuffle((SB_VAL), ushort(coord.x + 16 + j)); \
                    sw[j] = as_type<float>(sb0 << 16u); \
                    bw[j] = as_type<float>(sb0 & 0xffff0000u); \
                    sw[j + 4] = as_type<float>(sb1 << 16u); \
                    bw[j + 4] = as_type<float>(sb1 & 0xffff0000u); \
                } \
                _Pragma("unroll") \
                for (int e = 0; e < W4A8_ELEMENTS; ++e) { \
                    const float2 sa = (((e & 7) >> 2) == 0) ? sa00 : sa01; \
                    const int c_idx = (e & 3) + ((e >> 3) << 2); \
                    cf0[e] = fma(sa.x * sw[c_idx], float(acc0[e]), fma(bw[c_idx], sa.y, cf0[e])); \
                } \
                _Pragma("unroll") \
                for (int e = 0; e < W4A8_ELEMENTS; ++e) { \
                    const float2 sa = (((e & 7) >> 2) == 0) ? sa10 : sa11; \
                    const int c_idx = (e & 3) + ((e >> 3) << 2); \
                    cf1[e] = fma(sa.x * sw[c_idx], float(acc1[e]), fma(bw[c_idx], sa.y, cf1[e])); \
                } \
            }

        ushort4 s_cache = ushort4(0u);
        ushort4 b_cache = ushort4(0u);
        uint g = 0u;
        for (; g + 1u < k_groups; g += 2u) {
            if ((g & 3u) == 0u && valid_col_lane) {
                if (g + 3u < k_groups) {
                    s_cache = ushort4(*reinterpret_cast<device const packed_ushort4*>(s_lane_ptr + g));
                    b_cache = ushort4(*reinterpret_cast<device const packed_ushort4*>(b_lane_ptr + g));
                } else {
                    s_cache = ushort4(
                        s_lane_ptr[g],
                        s_lane_ptr[g + 1u],
                        (g + 2u < k_groups) ? s_lane_ptr[g + 2u] : ushort(0u),
                        ushort(0u));
                    b_cache = ushort4(
                        b_lane_ptr[g],
                        b_lane_ptr[g + 1u],
                        (g + 2u < k_groups) ? b_lane_ptr[g + 2u] : ushort(0u),
                        ushort(0u));
                }
            }
            const bool hi_pair = ((g & 2u) != 0u);
            const uint sb_a = hi_pair
                ? (uint(s_cache.z) | (uint(b_cache.z) << 16u))
                : (uint(s_cache.x) | (uint(b_cache.x) << 16u));
            const uint sb_b = hi_pair
                ? (uint(s_cache.w) | (uint(b_cache.w) << 16u))
                : (uint(s_cache.y) | (uint(b_cache.y) << 16u));

            uint2 wa[4];
            uint2 wb[4];
            const ulong w_off_a = ulong(g * 8u);
            const ulong w_off_b = ulong((g + 1u) * 8u);
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                wa[q] = *reinterpret_cast<device const uint2*>(w_ptr[q] + w_off_a);
                wb[q] = *reinterpret_cast<device const uint2*>(w_ptr[q] + w_off_b);
            }
            MOE_W4A8_RUN_G2(g, sb_a, wa)
            MOE_W4A8_RUN_G2(g + 1u, sb_b, wb)
        }
        if (g < k_groups) {
            const ushort s_u16 = valid_col_lane ? s_lane_ptr[g] : ushort(0u);
            const ushort b_u16 = valid_col_lane ? b_lane_ptr[g] : ushort(0u);
            const uint sb_lane = uint(s_u16) | (uint(b_u16) << 16u);
            uint2 wv[4];
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                wv[q] = *reinterpret_cast<device const uint2*>(w_ptr[q] + ulong(g * 8u));
            }
            MOE_W4A8_RUN_G2(g, sb_lane, wv)
        }
        #undef MOE_W4A8_RUN_G2
    } else {
        ushort4 s_cache = ushort4(0u);
        ushort4 b_cache = ushort4(0u);
        for (uint g = 0u; g < k_groups; ++g) {
            if ((g & 3u) == 0u && valid_col_lane) {
                if (g + 3u < k_groups) {
                    s_cache = ushort4(*reinterpret_cast<device const packed_ushort4*>(s_lane_ptr + g));
                    b_cache = ushort4(*reinterpret_cast<device const packed_ushort4*>(b_lane_ptr + g));
                } else {
                    s_cache = ushort4(
                        s_lane_ptr[g],
                        (g + 1u < k_groups) ? s_lane_ptr[g + 1u] : ushort(0u),
                        (g + 2u < k_groups) ? s_lane_ptr[g + 2u] : ushort(0u),
                        ushort(0u));
                    b_cache = ushort4(
                        b_lane_ptr[g],
                        (g + 1u < groups_per_row) ? b_lane_ptr[g + 1u] : ushort(0u),
                        (g + 2u < groups_per_row) ? b_lane_ptr[g + 2u] : ushort(0u),
                        ushort(0u));
                }
            }
            const uint g_mod = g & 3u;
            const ushort s_u16 = (g_mod == 0u) ? s_cache.x : ((g_mod == 1u) ? s_cache.y : ((g_mod == 2u) ? s_cache.z : s_cache.w));
            const ushort b_u16 = (g_mod == 0u) ? b_cache.x : ((g_mod == 1u) ? b_cache.y : ((g_mod == 2u) ? b_cache.z : b_cache.w));
            const uint sb_lane = uint(s_u16) | (uint(b_u16) << 16u);

            uint2 wv[4];
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                wv[q] = *reinterpret_cast<device const uint2*>(w_ptr[q] + ulong(g * 8u));
            }

            #pragma unroll
            for (uint t = 0u; t < 4u; ++t) {
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const uint word = (t < 2u) ? wv[q].x : wv[q].y;
                    const uint bits = (word >> (4u * (t & 1u))) & 0x0f0f0f0fu;
                    const char4 quad = as_type<char4>(bits);
                    const int base = q * 4;
                    ct_b[base + 0] = quad.x;
                    ct_b[base + 1] = quad.y;
                    ct_b[base + 2] = quad.z;
                    ct_b[base + 3] = quad.w;
                }
                const ulong a_off = ulong(g * 64u + t * 4u);
                {
                    const char4 qa0 = as_type<char4>(*reinterpret_cast<device const uint*>(a_ptr00 + a_off));
                    const char4 qa1 = as_type<char4>(*reinterpret_cast<device const uint*>(a_ptr01 + a_off));
                    ct_a[0] = qa0.x; ct_a[1] = qa0.y; ct_a[2] = qa0.z; ct_a[3] = qa0.w;
                    ct_a[4] = qa1.x; ct_a[5] = qa1.y; ct_a[6] = qa1.z; ct_a[7] = qa1.w;
                    if (t == 0u) {
                        op_set.run(ct_a, ct_b, acc0);
                    } else {
                        op.run(ct_a, ct_b, acc0);
                    }
                }
                if (has_hf1) {
                    const char4 qa0 = as_type<char4>(*reinterpret_cast<device const uint*>(a_ptr10 + a_off));
                    const char4 qa1 = as_type<char4>(*reinterpret_cast<device const uint*>(a_ptr11 + a_off));
                    ct_a[0] = qa0.x; ct_a[1] = qa0.y; ct_a[2] = qa0.z; ct_a[3] = qa0.w;
                    ct_a[4] = qa1.x; ct_a[5] = qa1.y; ct_a[6] = qa1.z; ct_a[7] = qa1.w;
                    if (t == 0u) {
                        op_set.run(ct_a, ct_b, acc1);
                    } else {
                        op.run(ct_a, ct_b, acc1);
                    }
                }
            }

            float sw[8];
            float bw[8];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint sb0 = simd_shuffle(sb_lane, ushort(coord.x + j));
                const uint sb1 = simd_shuffle(sb_lane, ushort(coord.x + 16 + j));
                sw[j] = as_type<float>(sb0 << 16u);
                bw[j] = as_type<float>(sb0 & 0xffff0000u);
                sw[j + 4] = as_type<float>(sb1 << 16u);
                bw[j + 4] = as_type<float>(sb1 & 0xffff0000u);
            }

            const ulong sc_base = ulong(g) * ulong(storage_rows);
            const float2 sa00 = act_scales[sc_base + ulong(m00)];
            const float2 sa01 = act_scales[sc_base + ulong(m01)];
            #pragma unroll
            for (int e = 0; e < W4A8_ELEMENTS; ++e) {
                const float2 sa = (((e & 7) >> 2) == 0) ? sa00 : sa01;
                const int c_idx = (e & 3) + ((e >> 3) << 2);
                cf0[e] = fma(sa.x * sw[c_idx], float(acc0[e]), fma(bw[c_idx], sa.y, cf0[e]));
            }
            if (has_hf1) {
                const float2 sa10 = act_scales[sc_base + ulong(m10)];
                const float2 sa11 = act_scales[sc_base + ulong(m11)];
                #pragma unroll
                for (int e = 0; e < W4A8_ELEMENTS; ++e) {
                    const float2 sa = (((e & 7) >> 2) == 0) ? sa10 : sa11;
                    const int c_idx = (e & 3) + ((e >> 3) << 2);
                    cf1[e] = fma(sa.x * sw[c_idx], float(acc1[e]), fma(bw[c_idx], sa.y, cf1[e]));
                }
            }
        }
    }

    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        if (i == 1 && !has_hf1) {
            continue;
        }
        thread const float* cfi = (i == 0) ? cf0 : cf1;
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const uint r_local = local_row_base + uint(i * 16 + r * 8) + cy;
            if (r_local >= row_count) {
                continue;
            }
            const uint gp = row_start + r_local;
            if constexpr (IS_W13) {
                #pragma unroll
                for (int half_n = 0; half_n < 2; ++half_n) {
                    const uint n0 = col_base + uint(coord.x) + uint(half_n * 16);
                    const int e0 = half_n * 8 + r * 4;
                    if (n0 + 3u < out_features) {
                        const float a0 = nn_tensor_eval_pair(
                            cfi[e0 + 0], cfi[e0 + 1], p.act_kind, p.gate_softcap, p.up_softcap);
                        const float a1 = nn_tensor_eval_pair(
                            cfi[e0 + 2], cfi[e0 + 3], p.act_kind, p.gate_softcap, p.up_softcap);
                        const ulong dst_off = ulong(gp) * ulong(p.intermediate_size) + ulong(n0 >> 1u);
                        out[dst_off] = bfloat(a0);
                        out[dst_off + 1ul] = bfloat(a1);
                    } else if (n0 + 1u < out_features) {
                        const float a0 = nn_tensor_eval_pair(
                            cfi[e0 + 0], cfi[e0 + 1], p.act_kind, p.gate_softcap, p.up_softcap);
                        out[ulong(gp) * ulong(p.intermediate_size) + ulong(n0 >> 1u)] = bfloat(a0);
                    }
                }
            } else {
                const float rw = grouped_weights[gp];
                #pragma unroll
                for (int half_n = 0; half_n < 2; ++half_n) {
                    const uint n0 = col_base + uint(coord.x) + uint(half_n * 16);
                    const int e0 = half_n * 8 + r * 4;
                    if (((out_features & 3u) == 0u) && (n0 + 3u < out_features)) {
                        *reinterpret_cast<device bfloat4*>(out + ulong(gp) * ulong(out_features) + ulong(n0)) =
                            bfloat4(
                                bfloat(cfi[e0 + 0] * rw),
                                bfloat(cfi[e0 + 1] * rw),
                                bfloat(cfi[e0 + 2] * rw),
                                bfloat(cfi[e0 + 3] * rw));
                    } else {
                        #pragma unroll
                        for (uint j = 0u; j < 4u; ++j) {
                            if (n0 + j < out_features) {
                                out[ulong(gp) * ulong(out_features) + ulong(n0 + j)] =
                                    bfloat(cfi[e0 + int(j)] * rw);
                            }
                        }
                    }
                }
            }
        }
    }
}

#define DEFINE_MOE_TENSOR_Q4_W4A8_BUCKET(SG_M_V, SG_N_V, TWO_HF_V, PIPE_V, MTAG)                \
    kernel void moe_gemm_w13_situ_q4_w4a8_tensor_##MTAG(                                        \
        device const char* x_codes [[buffer(0)]],                                               \
        device const float2* x_scales [[buffer(1)]],                                            \
        device const uint* packed [[buffer(2)]],                                                \
        device const ushort* scales [[buffer(3)]],                                              \
        device const ushort* biases [[buffer(4)]],                                              \
        device const uint4* tile_descs [[buffer(5)]],                                           \
        device const uint* grouped_tokens [[buffer(6)]],                                        \
        device bfloat* inter_bf16 [[buffer(7)]],                                                \
        constant MoeTensorExecParams& p [[buffer(8)]],                                          \
        uint2 tgpig [[threadgroup_position_in_grid]],                                           \
        ushort lane [[thread_index_in_simdgroup]],                                              \
        ushort sg [[simdgroup_index_in_threadgroup]]                                            \
    ) {                                                                                         \
        moe_gemm_q4_w4a8_tensor_sg_impl<SG_M_V, SG_N_V, TWO_HF_V, PIPE_V, true>(                \
            x_codes, x_scales, packed, scales, biases, tile_descs, grouped_tokens, nullptr,     \
            inter_bf16, p, tgpig, lane, sg                                                      \
        );                                                                                      \
    }                                                                                           \
    kernel void moe_gemm_w2_q4_w4a8_tensor_##MTAG(                                              \
        device const char* inter_codes [[buffer(0)]],                                           \
        device const float2* inter_scales [[buffer(1)]],                                        \
        device const uint* packed [[buffer(2)]],                                                \
        device const ushort* scales [[buffer(3)]],                                              \
        device const ushort* biases [[buffer(4)]],                                              \
        device const uint4* tile_descs [[buffer(5)]],                                           \
        device const float* grouped_weights [[buffer(6)]],                                      \
        device bfloat* expert_y_bf16 [[buffer(7)]],                                             \
        constant MoeTensorExecParams& p [[buffer(8)]],                                          \
        uint2 tgpig [[threadgroup_position_in_grid]],                                           \
        ushort lane [[thread_index_in_simdgroup]],                                              \
        ushort sg [[simdgroup_index_in_threadgroup]]                                            \
    ) {                                                                                         \
        moe_gemm_q4_w4a8_tensor_sg_impl<SG_M_V, SG_N_V, TWO_HF_V, PIPE_V, false>(               \
            inter_codes, inter_scales, packed, scales, biases, tile_descs, nullptr,             \
            grouped_weights, expert_y_bf16, p, tgpig, lane, sg                                  \
        );                                                                                      \
    }

DEFINE_MOE_TENSOR_Q4_COOP_BUCKET(128u, 64u, m128)
DEFINE_MOE_TENSOR_Q4_COOP_BUCKET(64u, 64u, m64)
DEFINE_MOE_TENSOR_Q4_SG_BUCKET(32u, m32)
DEFINE_MOE_TENSOR_Q4_SG_BUCKET(16u, m16)
DEFINE_MOE_TENSOR_Q4_W4A8_BUCKET(4u, 1u, true, false, m128)
DEFINE_MOE_TENSOR_Q4_W4A8_BUCKET(2u, 2u, true, false, m64)
DEFINE_MOE_TENSOR_Q4_W4A8_BUCKET(2u, 2u, false, true, m32)
DEFINE_MOE_TENSOR_Q4_W4A8_BUCKET(1u, 2u, false, true, m16)
DEFINE_MOE_TENSOR_ALL_BUCKETS(q5, MOE_TFMT_Q5)
DEFINE_MOE_TENSOR_ALL_BUCKETS(q6, MOE_TFMT_Q6)
DEFINE_MOE_TENSOR_ALL_BUCKETS(q8, MOE_TFMT_Q8)

#define DEFINE_MOE_TENSOR_BF16_BUCKET(BM_VAL, MTAG)                                             \
    kernel void moe_gemm_w13_situ_bf16_tensor_##MTAG(                                           \
        device const half* x_grouped_half [[buffer(0)]],                                        \
        device const ushort* weight [[buffer(1)]],                                              \
        device const uint4* tile_descs [[buffer(2)]],                                           \
        device half* inter_half [[buffer(3)]],                                                  \
        constant MoeTensorExecParams& p [[buffer(4)]],                                          \
        uint3 grid [[threadgroup_position_in_grid]],                                            \
        uint3 tid [[thread_position_in_threadgroup]]                                            \
    ) {                                                                                         \
        alignas(16) threadgroup half wgt[TENSOR_COLS * TENSOR_K];                               \
        moe_gemm_tensor_impl<MOE_TFMT_BF16, BM_VAL, true, half, true>(                          \
            x_grouped_half, nullptr, nullptr, nullptr, weight, tile_descs, nullptr,             \
            inter_half, p, wgt, grid, tid                                                       \
        );                                                                                      \
    }                                                                                           \
    kernel void moe_gemm_w2_bf16_tensor_##MTAG(                                                 \
        device const half* inter_half [[buffer(0)]],                                            \
        device const ushort* weight [[buffer(1)]],                                              \
        device const uint4* tile_descs [[buffer(2)]],                                           \
        device const float* grouped_weights [[buffer(3)]],                                      \
        device float* expert_y [[buffer(4)]],                                                   \
        constant MoeTensorExecParams& p [[buffer(5)]],                                          \
        uint3 grid [[threadgroup_position_in_grid]],                                            \
        uint3 tid [[thread_position_in_threadgroup]]                                            \
    ) {                                                                                         \
        alignas(16) threadgroup half wgt[TENSOR_COLS * TENSOR_K];                               \
        moe_gemm_tensor_impl<MOE_TFMT_BF16, BM_VAL, false, float, true>(                        \
            inter_half, nullptr, nullptr, nullptr, weight, tile_descs, grouped_weights,         \
            expert_y, p, wgt, grid, tid                                                         \
        );                                                                                      \
    }

DEFINE_MOE_TENSOR_BF16_BUCKET(64u, m64)
DEFINE_MOE_TENSOR_BF16_BUCKET(32u, m32)
DEFINE_MOE_TENSOR_BF16_BUCKET(16u, m16)

// ---------------------------------------------------------------------------
// Apple10 Metal 4 `matmul2d` FlashAttention-2 with relative-position bias (`HD = 128`, `rel_dim <= 32`)
// ---------------------------------------------------------------------------

constant uint INK2T_ATTN_FLAG_SINKS = 1u << 0u;
constant uint INK2T_ATTN_FLAG_GATE = 1u << 1u;
constant uint INK2T_ATTN_FLAG_Q_CLIP = 1u << 2u;
constant uint INK2T_ATTN_FLAG_Q_SCALE = 1u << 3u;
constant uint INK2T_ATTN_FLAG_REL_POS = 1u << 4u;
constant uint INK2T_ATTN_FLAG_REL_CLIP = 1u << 5u;
constant uint INK2T_ATTN_FLAG_REL_SCALE = 1u << 6u;
constant uint INK2T_ATTN_FLAG_LOG_SCALE = 1u << 7u;
constant uint INK2T_ATTN_FLAG_BF16_KV = 1u << 10u;
constant uint INK2T_ATTN_FLAG_OUT_F16 = 1u << 16u;

constant float INK2T_LOG2E = 1.4426950408889634f;
constant float INK2T_INV_SQRT_HD = 0.08838834764831845f; // 1 / sqrt(128)

struct RelPosTensorAttnParams {
    uint num_queries;
    uint num_q_heads;
    uint num_kv_heads;
    uint head_dim;
    uint start_pos;
    uint window_size;  // 0 = global causal, >0 = SWA window_size (ring capacity)
    uint d_rel;
    uint rel_extent;
    uint flags;
    uint log_n_floor;
    float log_alpha;
    float qk_clip_threshold;
    float rel_clip_threshold;
    float v_rms_eps;
    uint pad0;
    uint pad1;
};

/// Metal 4 `mpp::tensor_ops::matmul2d` FlashAttention-2 with relative-position bias (`HD = 128`, `rel_dim <= 32`).
///
/// Schedule: `M = 32` queries x `N = 64` keys x `D = 128`, `4` simdgroups (`128` threads/TG),
/// grid `(num_q_heads, ceil_div(num_queries, 32), 1)`.
/// TG SRAM layout (`32.0 KiB` exact, zero extra SRAM for `r_queries`, `row_sum`, or `prev_scale`):
/// - `q_tile[32 * 128]` `half` (`8 KiB`) — prepared once with `q_scale`, `q_clip`, `log_scale`, `1/sqrt(128)`.
/// - `kv_tile[64 * 128]` `half` (`16 KiB`) — shared K then V tile from dual `hist`/`batch` KV sources.
/// - `score_storage[32 * 64]` `float` (`8 KiB`) — holds FP32 QK^T scores, then in-place per-row
///   FP16 probabilities (bytes `0..127`, stride `128` halfs) + `rescale`/`row_sum` (bytes `128..135`).
/// - `r_queries` (`rel_dim <= 32`) stays in FP32 registers (`8` floats/lane, `simd_shuffle` across 4 lanes).
kernel void attn_relpos_tensor_hd128(device const float* q [[buffer(0)]],
                                            device const uchar* k_hist [[buffer(1)]],
                                            device const uchar* v_hist [[buffer(2)]],
                                            device const float* k_batch [[buffer(3)]],
                                            device const float* v_batch [[buffer(4)]],
                                            device const float* r_queries [[buffer(5)]],
                                            device const float* rel_proj [[buffer(6)]],
                                            device const float* q_scale [[buffer(7)]],
                                            device const float* r_scale [[buffer(8)]],
                                            device const float* sinks [[buffer(9)]],
                                            device const float* attn_gate [[buffer(10)]],
                                            device float* out [[buffer(11)]],
                                            constant RelPosTensorAttnParams& p [[buffer(12)]],
                                            uint2 group [[threadgroup_position_in_grid]],
                                            uint tid [[thread_index_in_threadgroup]]) {
    constexpr ushort M = 32u;
    constexpr ushort N = 64u;
    constexpr ushort D = 128u;
    constexpr ushort Simdgroups = 4u;
    constexpr ushort LanesPerRow = 4u;
    constexpr ushort Runs = N / (LanesPerRow * 4u); // 4 float4s = 16 keys per lane

    const uint h = group.x;
    const uint query_start = group.y * uint(M);
    if (h >= p.num_q_heads || query_start >= p.num_queries || p.head_dim != uint(D) || p.d_rel > 32u) {
        return;
    }

    const ushort row = ushort(tid / LanesPerRow);
    const ushort part = ushort(tid % LanesPerRow);
    const ushort lane_base = ushort((tid & 31u) & ~3u);
    const uint qi = query_start + uint(row);
    const bool q_valid = (qi < p.num_queries);

    const uint n_rep = p.num_q_heads / p.num_kv_heads;
    const uint kvh = h / n_rep;
    const ulong q_dim = ulong(p.num_q_heads) * ulong(D);
    const ulong kv_dim = ulong(p.num_kv_heads) * ulong(D);
    const ulong kvh_off = ulong(kvh) * ulong(D);

    const uint q_hi = min(query_start + uint(M), p.num_queries);
    const uint pos_first = p.start_pos + query_start;
    const uint pos_last = p.start_pos + (q_hi - 1u);
    const uint tg_k_start = (p.window_size > 0u && pos_first + 1u > p.window_size)
        ? (pos_first + 1u - p.window_size)
        : 0u;
    const uint tg_k_end = pos_last + 1u;

    const uint pos = p.start_pos + qi;
    const uint my_k_end = pos + 1u;
    const uint my_k_start = (p.window_size > 0u && my_k_end > p.window_size)
        ? (my_k_end - p.window_size)
        : 0u;

    float tau = 1.0f;
    if (q_valid && (p.flags & INK2T_ATTN_FLAG_LOG_SCALE) != 0u) {
        const float ratio = float(pos + 1u) / float(p.log_n_floor);
        tau = 1.0f + p.log_alpha * precise::log(max(1.0f, ratio));
    }

    alignas(16) threadgroup half q_tile[M * D];
    alignas(16) threadgroup half kv_tile[N * D];
    alignas(16) threadgroup float score_storage[M * N];

    // Prepare Q tile `[32, 128]` into `q_tile` (`4` lanes per row, `8` `float4`s per lane).
    {
        float4 qv[8];
        float q_sq = 0.0f;
        if (q_valid) {
            device const float4* qrow4 =
                reinterpret_cast<device const float4*>(q + ulong(qi) * q_dim + ulong(h) * ulong(D));
            device const float4* qsc4 =
                reinterpret_cast<device const float4*>(q_scale + ulong(h) * ulong(D));
            const bool has_q_scale = (p.flags & INK2T_ATTN_FLAG_Q_SCALE) != 0u;
            #pragma unroll
            for (uint u = 0u; u < 8u; ++u) {
                const uint v_i = u * 4u + uint(part);
                float4 val = qrow4[v_i];
                if (has_q_scale) {
                    val *= qsc4[v_i];
                }
                qv[u] = val;
                q_sq = fma(val.x, val.x, fma(val.y, val.y, fma(val.z, val.z, fma(val.w, val.w, q_sq))));
            }
        } else {
            #pragma unroll
            for (uint u = 0u; u < 8u; ++u) {
                qv[u] = float4(0.0f);
            }
        }
        q_sq += simd_shuffle_xor(q_sq, 1);
        q_sq += simd_shuffle_xor(q_sq, 2);
        float q_fac = tau * INK2T_INV_SQRT_HD;
        if ((p.flags & INK2T_ATTN_FLAG_Q_CLIP) != 0u) {
            q_fac *= min(1.0f, p.qk_clip_threshold / (sqrt(q_sq) + 1.0e-6f));
        }
        threadgroup half4* q_dst4 = reinterpret_cast<threadgroup half4*>(q_tile + uint(row) * uint(D));
        #pragma unroll
        for (uint u = 0u; u < 8u; ++u) {
            const uint v_i = u * 4u + uint(part);
            q_dst4[v_i] = q_valid
                ? half4(clamp(qv[u] * q_fac, float4(-65504.0f), float4(65504.0f)))
                : half4(0.0h);
        }
    }

    // Prepare optional `r_queries` (`d_rel <= 32`) in FP32 registers (`0 B` TG SRAM).
    const bool has_rel = ((p.flags & INK2T_ATTN_FLAG_REL_POS) != 0u) && (p.d_rel > 0u);
    const uint d_rel = p.d_rel;
    float r_loc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (has_rel) {
        float r_sq = 0.0f;
        if (q_valid) {
            const ulong r_dim = ulong(p.num_q_heads) * ulong(d_rel);
            device const float* rrow = r_queries + ulong(qi) * r_dim + ulong(h) * ulong(d_rel);
            device const float* rsc_row = r_scale + ulong(h) * ulong(d_rel);
            const bool has_r_scale = (p.flags & INK2T_ATTN_FLAG_REL_SCALE) != 0u;
            #pragma unroll
            for (uint u = 0u; u < 8u; ++u) {
                const uint rc = u * 4u + uint(part);
                if (rc < d_rel) {
                    float rv = rrow[rc];
                    if (has_r_scale) {
                        rv *= rsc_row[rc];
                    }
                    r_loc[u] = rv;
                    r_sq = fma(rv, rv, r_sq);
                }
            }
        }
        r_sq += simd_shuffle_xor(r_sq, 1);
        r_sq += simd_shuffle_xor(r_sq, 2);
        float r_fac = tau;
        if ((p.flags & INK2T_ATTN_FLAG_REL_CLIP) != 0u) {
            r_fac *= min(1.0f, p.rel_clip_threshold / (sqrt(r_sq) + 1.0e-6f));
        }
        #pragma unroll
        for (uint u = 0u; u < 8u; ++u) {
            r_loc[u] *= r_fac;
        }
    }

    auto qt = tensor(q_tile, dextents<int32_t, 2>((int)D, (int)M), array<int, 2>({1, (int)D}));
    auto q0 = qt.template slice<D, M>(0, 0);
    auto kt = tensor(kv_tile, dextents<int32_t, 2>((int)D, (int)N), array<int, 2>({1, (int)D}));
    auto k0 = kt.template slice<D, N>(0, 0);
    auto st = tensor(score_storage, dextents<int32_t, 2>((int)N, (int)M), array<int, 2>({1, (int)N}));
    auto s0 = st.template slice<N, M>(0, 0);

    threadgroup half* prob_base = reinterpret_cast<threadgroup half*>(score_storage);
    auto pt = tensor(prob_base, dextents<int32_t, 2>((int)N, (int)M), array<int, 2>({1, (int)(N * 2u)}));
    auto p0 = pt.template slice<N, M>(0, 0);
    auto vt = tensor(kv_tile, dextents<int32_t, 2>((int)D, (int)N), array<int, 2>({1, (int)D}));
    auto v0 = vt.template slice<D, N>(0, 0);

    constexpr auto qk_desc = matmul2d_descriptor(M, N, D, false, true, false);
    matmul2d<qk_desc, execution_simdgroups<Simdgroups>> qk;

    constexpr auto pv_desc = matmul2d_descriptor(
        M, D, N, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroups<Simdgroups>> pv;
    auto running = pv.template get_destination_cooperative_tensor<decltype(p0), decltype(v0), float>();
    #pragma unroll
    for (ushort i = 0; i < running.get_capacity(); ++i) {
        if (running.is_valid_element(i)) {
            running[i] = 0.0f;
        }
    }

    const bool has_sinks = (p.flags & INK2T_ATTN_FLAG_SINKS) != 0u;
    float running_max = (q_valid && has_sinks)
        ? (sinks[ulong(qi) * ulong(p.num_q_heads) + ulong(h)] * INK2T_LOG2E)
        : -INFINITY;
    float running_sum = (q_valid && has_sinks) ? 1.0f : 0.0f;

    threadgroup const float4* row_scores =
        reinterpret_cast<threadgroup const float4*>(score_storage + uint(row) * uint(N));
    threadgroup half4* row_probs =
        reinterpret_cast<threadgroup half4*>(score_storage + uint(row) * uint(N));
    const ulong rel_stride = ulong(p.rel_extent);
    const uint w_mask = p.window_size - 1u;
    const bool pow2_w = (p.window_size > 0u) && ((p.window_size & w_mask) == 0u);
    const bool hist_bf16 = (p.flags & INK2T_ATTN_FLAG_BF16_KV) != 0u;

    // Pre-shuffle `r_q4[0..3]` once outside the KV loop for `d_rel == 16` (`0` `simd_shuffle`s
    // per KV tile instead of `16` per KV tile!).
    float4 r_q4[8];
    const bool rel_mul4 = has_rel && ((d_rel & 3u) == 0u);
    const uint rel_u_end = d_rel >> 2u;
    if (rel_mul4) {
        #pragma unroll
        for (uint u = 0u; u < 8u; ++u) {
            if (u < rel_u_end) {
                const float ru = r_loc[u];
                r_q4[u] = float4(
                    simd_shuffle(ru, lane_base + 0u),
                    simd_shuffle(ru, lane_base + 1u),
                    simd_shuffle(ru, lane_base + 2u),
                    simd_shuffle(ru, lane_base + 3u));
            } else {
                r_q4[u] = float4(0.0f);
            }
        }
    }
    const uint rel_k_min = (pos_first >= p.rel_extent) ? (pos_first + 1u - p.rel_extent) : 0u;

    // Map 128 threads -> 16 rows x 8 lanes/row, iterated 4x (`r = kv_r0 + s*16`) with zero
    // live 64-bit pointer arrays across `qk.run` to avoid register spills!
    const uint kv_r0 = tid >> 3u;           // 0..15
    const uint kv_v0 = (tid & 7u) * 4u;     // 0, 4, 8, ..., 28

    for (uint tile_k_base = tg_k_start; tile_k_base < tg_k_end; tile_k_base += uint(N)) {
        const uint tile_len = min(uint(N), tg_k_end - tile_k_base);

        // Step A: cooperatively load K tile `[64, 128]` into `kv_tile`.
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            const uint r = kv_r0 + s * 16u;
            threadgroup half4* dst4 =
                reinterpret_cast<threadgroup half4*>(&kv_tile[r * uint(D) + kv_v0 * 4u]);
            if (r < tile_len) {
                const uint kp = tile_k_base + r;
                if (kp < p.start_pos) {
                    const uint slot = (p.window_size > 0u)
                        ? (pow2_w ? (kp & w_mask) : (kp % p.window_size))
                        : kp;
                    const ulong off = ulong(slot) * kv_dim + kvh_off;
                    if (hist_bf16) {
                        device const ushort4* k4 =
                            reinterpret_cast<device const ushort4*>(k_hist + off * 2ul) + kv_v0;
                        #pragma unroll
                        for (uint u = 0u; u < 4u; ++u) {
                            float4 fv = as_type<float4>(uint4(k4[u]) << 16u);
                            dst4[u] = half4(clamp(fv, float4(-65504.0f), float4(65504.0f)));
                        }
                    } else {
                        device const float4* k4 =
                            reinterpret_cast<device const float4*>(k_hist + off * 4ul) + kv_v0;
                        #pragma unroll
                        for (uint u = 0u; u < 4u; ++u) {
                            dst4[u] = half4(clamp(k4[u], float4(-65504.0f), float4(65504.0f)));
                        }
                    }
                } else {
                    device const float4* k4 =
                        reinterpret_cast<device const float4*>(k_batch + (ulong(kp - p.start_pos) * kv_dim + kvh_off)) + kv_v0;
                    #pragma unroll
                    for (uint u = 0u; u < 4u; ++u) {
                        dst4[u] = half4(clamp(k4[u], float4(-65504.0f), float4(65504.0f)));
                    }
                }
            } else {
                #pragma unroll
                for (uint u = 0u; u < 4u; ++u) {
                    dst4[u] = half4(0.0h);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Step B: QK^T via Metal 4 `matmul2d` (`32 x 64 x 128`) -> FP32 `score_storage`.
        auto scores = qk.template get_destination_cooperative_tensor<decltype(q0), decltype(k0), float>();
        qk.run(q0, k0, scores);
        scores.store(s0);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Step C: load V tile `[64, 128]` into `kv_tile` + FP32 online softmax -> in-place FP16 `prob_base`.
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            const uint r = kv_r0 + s * 16u;
            threadgroup half4* dst4 =
                reinterpret_cast<threadgroup half4*>(&kv_tile[r * uint(D) + kv_v0 * 4u]);
            if (r < tile_len) {
                const uint kp = tile_k_base + r;
                if (kp < p.start_pos) {
                    const uint slot = (p.window_size > 0u)
                        ? (pow2_w ? (kp & w_mask) : (kp % p.window_size))
                        : kp;
                    const ulong off = ulong(slot) * kv_dim + kvh_off;
                    if (hist_bf16) {
                        device const ushort4* v4 =
                            reinterpret_cast<device const ushort4*>(v_hist + off * 2ul) + kv_v0;
                        #pragma unroll
                        for (uint u = 0u; u < 4u; ++u) {
                            float4 fv = as_type<float4>(uint4(v4[u]) << 16u);
                            dst4[u] = half4(clamp(fv, float4(-65504.0f), float4(65504.0f)));
                        }
                    } else {
                        device const float4* v4 =
                            reinterpret_cast<device const float4*>(v_hist + off * 4ul) + kv_v0;
                        #pragma unroll
                        for (uint u = 0u; u < 4u; ++u) {
                            dst4[u] = half4(clamp(v4[u], float4(-65504.0f), float4(65504.0f)));
                        }
                    }
                } else {
                    device const float4* v4 =
                        reinterpret_cast<device const float4*>(v_batch + (ulong(kp - p.start_pos) * kv_dim + kvh_off)) + kv_v0;
                    #pragma unroll
                    for (uint u = 0u; u < 4u; ++u) {
                        dst4[u] = half4(clamp(v4[u], float4(-65504.0f), float4(65504.0f)));
                    }
                }
            } else {
                #pragma unroll
                for (uint u = 0u; u < 4u; ++u) {
                    dst4[u] = half4(0.0h);
                }
            }
        }

        float logits[Runs * 4u];
        #pragma unroll
        for (ushort r = 0u; r < Runs; ++r) {
            const ushort run = r * LanesPerRow + part;
            const float4 sc = row_scores[run];
            logits[r * 4u + 0u] = sc.x;
            logits[r * 4u + 1u] = sc.y;
            logits[r * 4u + 2u] = sc.z;
            logits[r * 4u + 3u] = sc.w;
        }

        // Exact 0-ULP skip when every `(query, key)` pair in this tile has `dist >= rel_extent`.
        if (has_rel && (tile_k_base + tile_len > rel_k_min)) {
            if (rel_mul4) {
                const bool tile_all_rel = q_valid
                    && (tile_k_base >= my_k_start)
                    && (tile_k_base + uint(N) <= my_k_end)
                    && ((pos - tile_k_base) < p.rel_extent);
                if (tile_all_rel) {
                    const ulong base_dlo = ulong(pos - (tile_k_base + uint(part) * 4u + 3u));
                    #pragma unroll
                    for (uint u = 0u; u < 8u; ++u) {
                        if (u >= rel_u_end) {
                            break;
                        }
                        const uint rc0 = u * 4u;
                        const float4 rq = r_q4[u];
                        device const float* rp0 = rel_proj + ulong(rc0 + 0u) * rel_stride;
                        device const float* rp1 = rel_proj + ulong(rc0 + 1u) * rel_stride;
                        device const float* rp2 = rel_proj + ulong(rc0 + 2u) * rel_stride;
                        device const float* rp3 = rel_proj + ulong(rc0 + 3u) * rel_stride;
                        #pragma unroll
                        for (ushort r = 0u; r < Runs; ++r) {
                            const ulong dlo = base_dlo - ulong(r * 16u);
                            float4 acc_v = rq.x * float4(*reinterpret_cast<device const packed_float4*>(rp0 + dlo));
                            acc_v = fma(rq.y, float4(*reinterpret_cast<device const packed_float4*>(rp1 + dlo)), acc_v);
                            acc_v = fma(rq.z, float4(*reinterpret_cast<device const packed_float4*>(rp2 + dlo)), acc_v);
                            acc_v = fma(rq.w, float4(*reinterpret_cast<device const packed_float4*>(rp3 + dlo)), acc_v);
                            logits[r * 4u + 0u] += acc_v.w;
                            logits[r * 4u + 1u] += acc_v.z;
                            logits[r * 4u + 2u] += acc_v.y;
                            logits[r * 4u + 3u] += acc_v.x;
                        }
                    }
                } else if (q_valid) {
                    bool run_full[Runs];
                    uint run_dlo[Runs];
                    #pragma unroll
                    for (ushort r = 0u; r < Runs; ++r) {
                        const uint k0_idx = tile_k_base + uint(r * LanesPerRow + part) * 4u;
                        const bool full = (k0_idx >= my_k_start)
                            && (k0_idx + 3u <= pos)
                            && ((pos - k0_idx) < p.rel_extent);
                        run_full[r] = full;
                        run_dlo[r] = full ? (pos - (k0_idx + 3u)) : 0u;
                    }
                    #pragma unroll
                    for (uint u = 0u; u < 8u; ++u) {
                        if (u >= rel_u_end) {
                            break;
                        }
                        const uint rc0 = u * 4u;
                        const float4 rq = r_q4[u];
                        device const float* rp0 = rel_proj + ulong(rc0 + 0u) * rel_stride;
                        device const float* rp1 = rel_proj + ulong(rc0 + 1u) * rel_stride;
                        device const float* rp2 = rel_proj + ulong(rc0 + 2u) * rel_stride;
                        device const float* rp3 = rel_proj + ulong(rc0 + 3u) * rel_stride;
                        #pragma unroll
                        for (ushort r = 0u; r < Runs; ++r) {
                            if (run_full[r]) {
                                const ulong dlo = ulong(run_dlo[r]);
                                float4 acc_v = rq.x * float4(*reinterpret_cast<device const packed_float4*>(rp0 + dlo));
                                acc_v = fma(rq.y, float4(*reinterpret_cast<device const packed_float4*>(rp1 + dlo)), acc_v);
                                acc_v = fma(rq.z, float4(*reinterpret_cast<device const packed_float4*>(rp2 + dlo)), acc_v);
                                acc_v = fma(rq.w, float4(*reinterpret_cast<device const packed_float4*>(rp3 + dlo)), acc_v);
                                logits[r * 4u + 0u] += acc_v.w;
                                logits[r * 4u + 1u] += acc_v.z;
                                logits[r * 4u + 2u] += acc_v.y;
                                logits[r * 4u + 3u] += acc_v.x;
                            } else {
                                const uint k0_idx = tile_k_base + uint(r * LanesPerRow + part) * 4u;
                                #pragma unroll
                                for (ushort j = 0u; j < 4u; ++j) {
                                    const uint key = k0_idx + uint(j);
                                    if (key >= my_k_start && key <= pos) {
                                        const uint dist = pos - key;
                                        if (dist < p.rel_extent) {
                                            float acc_r = fma(rq.y, rp1[dist], rq.x * rp0[dist]);
                                            acc_r = fma(rq.z, rp2[dist], acc_r);
                                            acc_r = fma(rq.w, rp3[dist], acc_r);
                                            logits[r * 4u + j] += acc_r;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            } else {
                bool run_full[Runs];
                uint run_dlo[Runs];
                #pragma unroll
                for (ushort r = 0u; r < Runs; ++r) {
                    const uint k0_idx = tile_k_base + uint(r * LanesPerRow + part) * 4u;
                    const bool full = q_valid
                        && (k0_idx >= my_k_start)
                        && (k0_idx + 3u <= pos)
                        && ((pos - k0_idx) < p.rel_extent);
                    run_full[r] = full;
                    run_dlo[r] = full ? (pos - (k0_idx + 3u)) : 0u;
                }
                const uint u_end = (d_rel + 3u) >> 2u;
                #pragma unroll
                for (uint u = 0u; u < 8u; ++u) {
                    if (u >= u_end) {
                        break;
                    }
                    const uint rc0 = u * 4u;
                    const float ru = r_loc[u];
                    const float4 r0 = float4(simd_shuffle(ru, lane_base + 0u));
                    const float4 r1 = float4(simd_shuffle(ru, lane_base + 1u));
                    const float4 r2 = float4(simd_shuffle(ru, lane_base + 2u));
                    const float4 r3 = float4(simd_shuffle(ru, lane_base + 3u));
                    if (q_valid) {
                        device const float* rp0 = rel_proj + ulong(rc0 + 0u) * rel_stride;
                        device const float* rp1 = rel_proj + ulong(rc0 + 1u) * rel_stride;
                        device const float* rp2 = rel_proj + ulong(rc0 + 2u) * rel_stride;
                        device const float* rp3 = rel_proj + ulong(rc0 + 3u) * rel_stride;
                        const bool has1 = (rc0 + 1u) < d_rel;
                        const bool has2 = (rc0 + 2u) < d_rel;
                        const bool has3 = (rc0 + 3u) < d_rel;
                        #pragma unroll
                        for (ushort r = 0u; r < Runs; ++r) {
                            if (run_full[r]) {
                                const ulong dlo = ulong(run_dlo[r]);
                                float4 acc_v = r0 * float4(*reinterpret_cast<device const packed_float4*>(rp0 + dlo));
                                if (has1) acc_v = fma(r1, float4(*reinterpret_cast<device const packed_float4*>(rp1 + dlo)), acc_v);
                                if (has2) acc_v = fma(r2, float4(*reinterpret_cast<device const packed_float4*>(rp2 + dlo)), acc_v);
                                if (has3) acc_v = fma(r3, float4(*reinterpret_cast<device const packed_float4*>(rp3 + dlo)), acc_v);
                                logits[r * 4u + 0u] += acc_v.w;
                                logits[r * 4u + 1u] += acc_v.z;
                                logits[r * 4u + 2u] += acc_v.y;
                                logits[r * 4u + 3u] += acc_v.x;
                            } else {
                                const uint k0_idx = tile_k_base + uint(r * LanesPerRow + part) * 4u;
                                #pragma unroll
                                for (ushort j = 0u; j < 4u; ++j) {
                                    const uint key = k0_idx + uint(j);
                                    if (key >= my_k_start && key <= pos) {
                                        const uint dist = pos - key;
                                        if (dist < p.rel_extent) {
                                            float acc_r = r0.x * rp0[dist];
                                            if (has1) acc_r = fma(r1.x, rp1[dist], acc_r);
                                            if (has2) acc_r = fma(r2.x, rp2[dist], acc_r);
                                            if (has3) acc_r = fma(r3.x, rp3[dist], acc_r);
                                            logits[r * 4u + j] += acc_r;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        float tile_max = -INFINITY;
        #pragma unroll
        for (ushort r = 0u; r < Runs; ++r) {
            const uint k0_idx = tile_k_base + uint(r * LanesPerRow + part) * 4u;
            #pragma unroll
            for (ushort j = 0u; j < 4u; ++j) {
                const uint key = k0_idx + uint(j);
                const float val = (q_valid && key >= my_k_start && key <= pos)
                    ? (logits[r * 4u + j] * INK2T_LOG2E)
                    : -INFINITY;
                logits[r * 4u + j] = val;
                tile_max = max(tile_max, val);
            }
        }
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, 1));
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, 2));

        const float next_max = max(running_max, tile_max);
        const float rescale =
            (running_max == -INFINITY || next_max == -INFINITY) ? 0.0f : exp2(running_max - next_max);
        float tile_sum = 0.0f;
        float4 exp_vecs[Runs];
        #pragma unroll
        for (ushort r = 0u; r < Runs; ++r) {
            float4 exps;
            #pragma unroll
            for (ushort j = 0u; j < 4u; ++j) {
                const float lv = logits[r * 4u + j];
                const float e = (lv == -INFINITY || next_max == -INFINITY) ? 0.0f : exp2(lv - next_max);
                exps[j] = e;
                tile_sum += e;
            }
            exp_vecs[r] = exps;
        }
        tile_sum += simd_shuffle_xor(tile_sum, 1);
        tile_sum += simd_shuffle_xor(tile_sum, 2);
        running_sum = running_sum * rescale + tile_sum;
        running_max = next_max;

        // Safe in-place write: all 4 lanes owning `row` finished reading `row_scores`
        // before the `simd_shuffle_xor` reductions above; `row_probs[0..15]` fits in
        // bytes `0..127` of `row`'s 256-byte slice and `rescale`/`running_sum` sit at `128..135`.
        #pragma unroll
        for (ushort r = 0u; r < Runs; ++r) {
            row_probs[r * LanesPerRow + part] = half4(exp_vecs[r]);
        }
        if (part == 0u) {
            score_storage[uint(row) * uint(N) + 32u] = rescale;
            score_storage[uint(row) * uint(N) + 33u] = running_sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Step D: rescale running accumulator and accumulate P @ V (`32 x 128 x 64`).
        #pragma unroll
        for (ushort i = 0; i < running.get_capacity(); ++i) {
            if (!running.is_valid_element(i)) {
                continue;
            }
            auto idx = running.get_multidimensional_index(i);
            running[i] *= score_storage[uint(idx[1]) * uint(N) + 32u];
        }
        pv.run(p0, v0, running);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const bool has_gate = (p.flags & INK2T_ATTN_FLAG_GATE) != 0u;
    #pragma unroll
    for (ushort i = 0; i < running.get_capacity(); ++i) {
        if (!running.is_valid_element(i)) {
            continue;
        }
        auto idx = running.get_multidimensional_index(i);
        const uint row_i = uint(idx[1]);
        const uint qi_i = query_start + row_i;
        if (qi_i >= p.num_queries) {
            continue;
        }
        const uint d_i = uint(idx[0]);
        const float denom = score_storage[row_i * uint(N) + 33u];
        const float inv_denom = (denom > 0.0f && isfinite(denom)) ? (1.0f / denom) : 0.0f;
        float val = running[i] * inv_denom;
        const ulong out_idx = ulong(qi_i) * q_dim + ulong(h) * ulong(D) + ulong(d_i);
        if (has_gate) {
            val *= nn_tensor_sigmoid(attn_gate[out_idx]);
        }
        out[out_idx] = val;
    }
}


struct RelPosTensorPagedAttnParams {
    RelPosTensorAttnParams base;
    ulong slot_bytes;
    uint k_offset;
    uint v_offset;
    uint page_size;
    uint max_pages;
};

/// Metal 4 `mpp::tensor_ops::matmul2d` FlashAttention-2 with relative-position bias (`HD = 128`, `rel_dim <= 32`)
/// reading pre-written BF16 K/V directly from `KvPagePool` (`pool` + `page_table`).
kernel void attn_relpos_paged_tensor_hd128(device const float* q [[buffer(0)]],
                                           device const uchar* pool [[buffer(1)]],
                                           device const uint* page_table [[buffer(2)]],
                                           device const float* r_queries [[buffer(3)]],
                                           device const float* rel_proj [[buffer(4)]],
                                           device const float* q_scale [[buffer(5)]],
                                           device const float* r_scale [[buffer(6)]],
                                           device const float* sinks [[buffer(7)]],
                                           device const float* attn_gate [[buffer(8)]],
                                           device float* out [[buffer(9)]],
                                           constant RelPosTensorPagedAttnParams& pp [[buffer(10)]],
                                           uint2 group [[threadgroup_position_in_grid]],
                                           uint tid [[thread_index_in_threadgroup]]) {
    constexpr ushort M = 32u;
    constexpr ushort N = 64u;
    constexpr ushort D = 128u;
    constexpr ushort Simdgroups = 4u;
    constexpr ushort LanesPerRow = 4u;
    constexpr ushort Runs = N / (LanesPerRow * 4u);

    const RelPosTensorAttnParams p = pp.base;
    const uint h = group.x;
    const uint query_start = group.y * uint(M);
    if (h >= p.num_q_heads || query_start >= p.num_queries || p.head_dim != uint(D) || p.d_rel > 32u) {
        return;
    }

    const ushort row = ushort(tid / LanesPerRow);
    const ushort part = ushort(tid % LanesPerRow);
    const ushort lane_base = ushort((tid & 31u) & ~3u);
    const uint qi = query_start + uint(row);
    const bool q_valid = (qi < p.num_queries);

    const uint n_rep = p.num_q_heads / p.num_kv_heads;
    const uint kvh = h / n_rep;
    const ulong q_dim = ulong(p.num_q_heads) * ulong(D);
    const ulong kv_dim = ulong(p.num_kv_heads) * ulong(D);
    const ulong kvh_off = ulong(kvh) * ulong(D);

    const uint q_hi = min(query_start + uint(M), p.num_queries);
    const uint pos_first = p.start_pos + query_start;
    const uint pos_last = p.start_pos + (q_hi - 1u);
    const uint tg_k_start = (p.window_size > 0u && pos_first + 1u > p.window_size)
        ? (pos_first + 1u - p.window_size)
        : 0u;
    const uint tg_k_end = pos_last + 1u;

    const uint pos = p.start_pos + qi;
    const uint my_k_end = pos + 1u;
    const uint my_k_start = (p.window_size > 0u && my_k_end > p.window_size)
        ? (my_k_end - p.window_size)
        : 0u;

    float tau = 1.0f;
    if (q_valid && (p.flags & INK2T_ATTN_FLAG_LOG_SCALE) != 0u) {
        const float ratio = float(pos + 1u) / float(p.log_n_floor);
        tau = 1.0f + p.log_alpha * precise::log(max(1.0f, ratio));
    }

    alignas(16) threadgroup half q_tile[M * D];
    alignas(16) threadgroup half kv_tile[N * D];
    alignas(16) threadgroup float score_storage[M * N];

    {
        float4 qv[8];
        float q_sq = 0.0f;
        if (q_valid) {
            device const float4* qrow4 =
                reinterpret_cast<device const float4*>(q + ulong(qi) * q_dim + ulong(h) * ulong(D));
            device const float4* qsc4 =
                reinterpret_cast<device const float4*>(q_scale + ulong(h) * ulong(D));
            const bool has_q_scale = (p.flags & INK2T_ATTN_FLAG_Q_SCALE) != 0u;
            #pragma unroll
            for (uint u = 0u; u < 8u; ++u) {
                const uint v_i = u * 4u + uint(part);
                float4 val = qrow4[v_i];
                if (has_q_scale) {
                    val *= qsc4[v_i];
                }
                qv[u] = val;
                q_sq = fma(val.x, val.x, fma(val.y, val.y, fma(val.z, val.z, fma(val.w, val.w, q_sq))));
            }
        } else {
            #pragma unroll
            for (uint u = 0u; u < 8u; ++u) {
                qv[u] = float4(0.0f);
            }
        }
        q_sq += simd_shuffle_xor(q_sq, 1);
        q_sq += simd_shuffle_xor(q_sq, 2);
        float q_fac = tau * INK2T_INV_SQRT_HD;
        if ((p.flags & INK2T_ATTN_FLAG_Q_CLIP) != 0u) {
            q_fac *= min(1.0f, p.qk_clip_threshold / (sqrt(q_sq) + 1.0e-6f));
        }
        threadgroup half4* q_dst4 = reinterpret_cast<threadgroup half4*>(q_tile + uint(row) * uint(D));
        #pragma unroll
        for (uint u = 0u; u < 8u; ++u) {
            const uint v_i = u * 4u + uint(part);
            q_dst4[v_i] = q_valid
                ? half4(clamp(qv[u] * q_fac, float4(-65504.0f), float4(65504.0f)))
                : half4(0.0h);
        }
    }

    const bool has_rel = ((p.flags & INK2T_ATTN_FLAG_REL_POS) != 0u) && (p.d_rel > 0u);
    const uint d_rel = p.d_rel;
    float r_loc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (has_rel) {
        float r_sq = 0.0f;
        if (q_valid) {
            const ulong r_dim = ulong(p.num_q_heads) * ulong(d_rel);
            device const float* rrow = r_queries + ulong(qi) * r_dim + ulong(h) * ulong(d_rel);
            device const float* rsc_row = r_scale + ulong(h) * ulong(d_rel);
            const bool has_r_scale = (p.flags & INK2T_ATTN_FLAG_REL_SCALE) != 0u;
            #pragma unroll
            for (uint u = 0u; u < 8u; ++u) {
                const uint rc = u * 4u + uint(part);
                if (rc < d_rel) {
                    float rv = rrow[rc];
                    if (has_r_scale) {
                        rv *= rsc_row[rc];
                    }
                    r_loc[u] = rv;
                    r_sq = fma(rv, rv, r_sq);
                }
            }
        }
        r_sq += simd_shuffle_xor(r_sq, 1);
        r_sq += simd_shuffle_xor(r_sq, 2);
        float r_fac = tau;
        if ((p.flags & INK2T_ATTN_FLAG_REL_CLIP) != 0u) {
            r_fac *= min(1.0f, p.rel_clip_threshold / (sqrt(r_sq) + 1.0e-6f));
        }
        #pragma unroll
        for (uint u = 0u; u < 8u; ++u) {
            r_loc[u] *= r_fac;
        }
    }

    auto qt = tensor(q_tile, dextents<int32_t, 2>((int)D, (int)M), array<int, 2>({1, (int)D}));
    auto q0 = qt.template slice<D, M>(0, 0);
    auto kt = tensor(kv_tile, dextents<int32_t, 2>((int)D, (int)N), array<int, 2>({1, (int)D}));
    auto k0 = kt.template slice<D, N>(0, 0);
    auto st = tensor(score_storage, dextents<int32_t, 2>((int)N, (int)M), array<int, 2>({1, (int)N}));
    auto s0 = st.template slice<N, M>(0, 0);

    threadgroup half* prob_base = reinterpret_cast<threadgroup half*>(score_storage);
    auto pt = tensor(prob_base, dextents<int32_t, 2>((int)N, (int)M), array<int, 2>({1, (int)(N * 2u)}));
    auto p0 = pt.template slice<N, M>(0, 0);
    auto vt = tensor(kv_tile, dextents<int32_t, 2>((int)D, (int)N), array<int, 2>({1, (int)D}));
    auto v0 = vt.template slice<D, N>(0, 0);

    constexpr auto qk_desc = matmul2d_descriptor(M, N, D, false, true, false);
    matmul2d<qk_desc, execution_simdgroups<Simdgroups>> qk;

    constexpr auto pv_desc = matmul2d_descriptor(
        M, D, N, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroups<Simdgroups>> pv;
    auto running = pv.template get_destination_cooperative_tensor<decltype(p0), decltype(v0), float>();
    #pragma unroll
    for (ushort i = 0; i < running.get_capacity(); ++i) {
        if (running.is_valid_element(i)) {
            running[i] = 0.0f;
        }
    }

    const bool has_sinks = (p.flags & INK2T_ATTN_FLAG_SINKS) != 0u;
    float running_max = (q_valid && has_sinks)
        ? (sinks[ulong(qi) * ulong(p.num_q_heads) + ulong(h)] * INK2T_LOG2E)
        : -INFINITY;
    float running_sum = (q_valid && has_sinks) ? 1.0f : 0.0f;

    threadgroup const float4* row_scores =
        reinterpret_cast<threadgroup const float4*>(score_storage + uint(row) * uint(N));
    threadgroup half4* row_probs =
        reinterpret_cast<threadgroup half4*>(score_storage + uint(row) * uint(N));
    const ulong rel_stride = ulong(p.rel_extent);
    const uint page_size = pp.page_size;

    float4 r_q4[8];
    const bool rel_mul4 = has_rel && ((d_rel & 3u) == 0u);
    const uint rel_u_end = d_rel >> 2u;
    if (rel_mul4) {
        #pragma unroll
        for (uint u = 0u; u < 8u; ++u) {
            if (u < rel_u_end) {
                const float ru = r_loc[u];
                r_q4[u] = float4(
                    simd_shuffle(ru, lane_base + 0u),
                    simd_shuffle(ru, lane_base + 1u),
                    simd_shuffle(ru, lane_base + 2u),
                    simd_shuffle(ru, lane_base + 3u));
            } else {
                r_q4[u] = float4(0.0f);
            }
        }
    }
    const uint rel_k_min = (pos_first >= p.rel_extent) ? (pos_first + 1u - p.rel_extent) : 0u;

    const uint kv_r0 = tid >> 3u;
    const uint kv_v0 = (tid & 7u) * 4u;

    for (uint tile_k_base = tg_k_start; tile_k_base < tg_k_end; tile_k_base += uint(N)) {
        const uint tile_len = min(uint(N), tg_k_end - tile_k_base);

        // Step A: cooperatively load K tile `[64, 128]` from paged BF16 `pool`.
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            const uint r = kv_r0 + s * 16u;
            threadgroup half4* dst4 =
                reinterpret_cast<threadgroup half4*>(&kv_tile[r * uint(D) + kv_v0 * 4u]);
            const uint kp = tile_k_base + r;
            const uint page_idx = (page_size == 32u) ? (kp >> 5u) : (kp / page_size);
            const uint in_page = (page_size == 32u) ? (kp & 31u) : (kp % page_size);
            if (r < tile_len && page_idx < pp.max_pages) {
                const uint slot_id = page_table[page_idx];
                const ulong byte_off = ulong(slot_id) * pp.slot_bytes
                    + ulong(pp.k_offset)
                    + (ulong(in_page) * kv_dim + kvh_off) * 2ul;
                device const ushort4* k4 =
                    reinterpret_cast<device const ushort4*>(pool + byte_off) + kv_v0;
                #pragma unroll
                for (uint u = 0u; u < 4u; ++u) {
                    float4 fv = as_type<float4>(uint4(k4[u]) << 16u);
                    dst4[u] = half4(clamp(fv, float4(-65504.0f), float4(65504.0f)));
                }
            } else {
                #pragma unroll
                for (uint u = 0u; u < 4u; ++u) {
                    dst4[u] = half4(0.0h);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto scores = qk.template get_destination_cooperative_tensor<decltype(q0), decltype(k0), float>();
        qk.run(q0, k0, scores);
        scores.store(s0);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Step C: load V tile `[64, 128]` from paged BF16 `pool` + FP32 online softmax.
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            const uint r = kv_r0 + s * 16u;
            threadgroup half4* dst4 =
                reinterpret_cast<threadgroup half4*>(&kv_tile[r * uint(D) + kv_v0 * 4u]);
            const uint kp = tile_k_base + r;
            const uint page_idx = (page_size == 32u) ? (kp >> 5u) : (kp / page_size);
            const uint in_page = (page_size == 32u) ? (kp & 31u) : (kp % page_size);
            if (r < tile_len && page_idx < pp.max_pages) {
                const uint slot_id = page_table[page_idx];
                const ulong byte_off = ulong(slot_id) * pp.slot_bytes
                    + ulong(pp.v_offset)
                    + (ulong(in_page) * kv_dim + kvh_off) * 2ul;
                device const ushort4* v4 =
                    reinterpret_cast<device const ushort4*>(pool + byte_off) + kv_v0;
                #pragma unroll
                for (uint u = 0u; u < 4u; ++u) {
                    float4 fv = as_type<float4>(uint4(v4[u]) << 16u);
                    dst4[u] = half4(clamp(fv, float4(-65504.0f), float4(65504.0f)));
                }
            } else {
                #pragma unroll
                for (uint u = 0u; u < 4u; ++u) {
                    dst4[u] = half4(0.0h);
                }
            }
        }

        float logits[Runs * 4u];
        #pragma unroll
        for (ushort r = 0u; r < Runs; ++r) {
            const ushort run = r * LanesPerRow + part;
            const float4 sc = row_scores[run];
            logits[r * 4u + 0u] = sc.x;
            logits[r * 4u + 1u] = sc.y;
            logits[r * 4u + 2u] = sc.z;
            logits[r * 4u + 3u] = sc.w;
        }

        if (has_rel && (tile_k_base + tile_len > rel_k_min)) {
            if (rel_mul4) {
                const bool tile_all_rel = q_valid
                    && (tile_k_base >= my_k_start)
                    && (tile_k_base + uint(N) <= my_k_end)
                    && ((pos - tile_k_base) < p.rel_extent);
                if (tile_all_rel) {
                    const ulong base_dlo = ulong(pos - (tile_k_base + uint(part) * 4u + 3u));
                    #pragma unroll
                    for (uint u = 0u; u < 8u; ++u) {
                        if (u >= rel_u_end) {
                            break;
                        }
                        const uint rc0 = u * 4u;
                        const float4 rq = r_q4[u];
                        device const float* rp0 = rel_proj + ulong(rc0 + 0u) * rel_stride;
                        device const float* rp1 = rel_proj + ulong(rc0 + 1u) * rel_stride;
                        device const float* rp2 = rel_proj + ulong(rc0 + 2u) * rel_stride;
                        device const float* rp3 = rel_proj + ulong(rc0 + 3u) * rel_stride;
                        #pragma unroll
                        for (ushort r = 0u; r < Runs; ++r) {
                            const ulong dlo = base_dlo - ulong(r * 16u);
                            float4 acc_v = rq.x * float4(*reinterpret_cast<device const packed_float4*>(rp0 + dlo));
                            acc_v = fma(rq.y, float4(*reinterpret_cast<device const packed_float4*>(rp1 + dlo)), acc_v);
                            acc_v = fma(rq.z, float4(*reinterpret_cast<device const packed_float4*>(rp2 + dlo)), acc_v);
                            acc_v = fma(rq.w, float4(*reinterpret_cast<device const packed_float4*>(rp3 + dlo)), acc_v);
                            logits[r * 4u + 0u] += acc_v.w;
                            logits[r * 4u + 1u] += acc_v.z;
                            logits[r * 4u + 2u] += acc_v.y;
                            logits[r * 4u + 3u] += acc_v.x;
                        }
                    }
                } else if (q_valid) {
                    bool run_full[Runs];
                    uint run_dlo[Runs];
                    #pragma unroll
                    for (ushort r = 0u; r < Runs; ++r) {
                        const uint k0_idx = tile_k_base + uint(r * LanesPerRow + part) * 4u;
                        const bool full = (k0_idx >= my_k_start)
                            && (k0_idx + 3u <= pos)
                            && ((pos - k0_idx) < p.rel_extent);
                        run_full[r] = full;
                        run_dlo[r] = full ? (pos - (k0_idx + 3u)) : 0u;
                    }
                    #pragma unroll
                    for (uint u = 0u; u < 8u; ++u) {
                        if (u >= rel_u_end) {
                            break;
                        }
                        const uint rc0 = u * 4u;
                        const float4 rq = r_q4[u];
                        device const float* rp0 = rel_proj + ulong(rc0 + 0u) * rel_stride;
                        device const float* rp1 = rel_proj + ulong(rc0 + 1u) * rel_stride;
                        device const float* rp2 = rel_proj + ulong(rc0 + 2u) * rel_stride;
                        device const float* rp3 = rel_proj + ulong(rc0 + 3u) * rel_stride;
                        #pragma unroll
                        for (ushort r = 0u; r < Runs; ++r) {
                            if (run_full[r]) {
                                const ulong dlo = ulong(run_dlo[r]);
                                float4 acc_v = rq.x * float4(*reinterpret_cast<device const packed_float4*>(rp0 + dlo));
                                acc_v = fma(rq.y, float4(*reinterpret_cast<device const packed_float4*>(rp1 + dlo)), acc_v);
                                acc_v = fma(rq.z, float4(*reinterpret_cast<device const packed_float4*>(rp2 + dlo)), acc_v);
                                acc_v = fma(rq.w, float4(*reinterpret_cast<device const packed_float4*>(rp3 + dlo)), acc_v);
                                logits[r * 4u + 0u] += acc_v.w;
                                logits[r * 4u + 1u] += acc_v.z;
                                logits[r * 4u + 2u] += acc_v.y;
                                logits[r * 4u + 3u] += acc_v.x;
                            } else {
                                const uint k0_idx = tile_k_base + uint(r * LanesPerRow + part) * 4u;
                                #pragma unroll
                                for (ushort j = 0u; j < 4u; ++j) {
                                    const uint key = k0_idx + uint(j);
                                    if (key >= my_k_start && key <= pos) {
                                        const uint dist = pos - key;
                                        if (dist < p.rel_extent) {
                                            float acc_r = fma(rq.y, rp1[dist], rq.x * rp0[dist]);
                                            acc_r = fma(rq.z, rp2[dist], acc_r);
                                            acc_r = fma(rq.w, rp3[dist], acc_r);
                                            logits[r * 4u + j] += acc_r;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            } else {
                bool run_full[Runs];
                uint run_dlo[Runs];
                #pragma unroll
                for (ushort r = 0u; r < Runs; ++r) {
                    const uint k0_idx = tile_k_base + uint(r * LanesPerRow + part) * 4u;
                    const bool full = q_valid
                        && (k0_idx >= my_k_start)
                        && (k0_idx + 3u <= pos)
                        && ((pos - k0_idx) < p.rel_extent);
                    run_full[r] = full;
                    run_dlo[r] = full ? (pos - (k0_idx + 3u)) : 0u;
                }
                const uint u_end = (d_rel + 3u) >> 2u;
                #pragma unroll
                for (uint u = 0u; u < 8u; ++u) {
                    if (u >= u_end) {
                        break;
                    }
                    const uint rc0 = u * 4u;
                    const float ru = r_loc[u];
                    const float4 r0 = float4(simd_shuffle(ru, lane_base + 0u));
                    const float4 r1 = float4(simd_shuffle(ru, lane_base + 1u));
                    const float4 r2 = float4(simd_shuffle(ru, lane_base + 2u));
                    const float4 r3 = float4(simd_shuffle(ru, lane_base + 3u));
                    if (q_valid) {
                        device const float* rp0 = rel_proj + ulong(rc0 + 0u) * rel_stride;
                        device const float* rp1 = rel_proj + ulong(rc0 + 1u) * rel_stride;
                        device const float* rp2 = rel_proj + ulong(rc0 + 2u) * rel_stride;
                        device const float* rp3 = rel_proj + ulong(rc0 + 3u) * rel_stride;
                        const bool has1 = (rc0 + 1u) < d_rel;
                        const bool has2 = (rc0 + 2u) < d_rel;
                        const bool has3 = (rc0 + 3u) < d_rel;
                        #pragma unroll
                        for (ushort r = 0u; r < Runs; ++r) {
                            if (run_full[r]) {
                                const ulong dlo = ulong(run_dlo[r]);
                                float4 acc_v = r0 * float4(*reinterpret_cast<device const packed_float4*>(rp0 + dlo));
                                if (has1) acc_v = fma(r1, float4(*reinterpret_cast<device const packed_float4*>(rp1 + dlo)), acc_v);
                                if (has2) acc_v = fma(r2, float4(*reinterpret_cast<device const packed_float4*>(rp2 + dlo)), acc_v);
                                if (has3) acc_v = fma(r3, float4(*reinterpret_cast<device const packed_float4*>(rp3 + dlo)), acc_v);
                                logits[r * 4u + 0u] += acc_v.w;
                                logits[r * 4u + 1u] += acc_v.z;
                                logits[r * 4u + 2u] += acc_v.y;
                                logits[r * 4u + 3u] += acc_v.x;
                            } else {
                                const uint k0_idx = tile_k_base + uint(r * LanesPerRow + part) * 4u;
                                #pragma unroll
                                for (ushort j = 0u; j < 4u; ++j) {
                                    const uint key = k0_idx + uint(j);
                                    if (key >= my_k_start && key <= pos) {
                                        const uint dist = pos - key;
                                        if (dist < p.rel_extent) {
                                            float acc_r = r0.x * rp0[dist];
                                            if (has1) acc_r = fma(r1.x, rp1[dist], acc_r);
                                            if (has2) acc_r = fma(r2.x, rp2[dist], acc_r);
                                            if (has3) acc_r = fma(r3.x, rp3[dist], acc_r);
                                            logits[r * 4u + j] += acc_r;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        float tile_max = -INFINITY;
        #pragma unroll
        for (ushort r = 0u; r < Runs; ++r) {
            const uint k0_idx = tile_k_base + uint(r * LanesPerRow + part) * 4u;
            #pragma unroll
            for (ushort j = 0u; j < 4u; ++j) {
                const uint key = k0_idx + uint(j);
                const float val = (q_valid && key >= my_k_start && key <= pos)
                    ? (logits[r * 4u + j] * INK2T_LOG2E)
                    : -INFINITY;
                logits[r * 4u + j] = val;
                tile_max = max(tile_max, val);
            }
        }
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, 1));
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, 2));

        const float next_max = max(running_max, tile_max);
        const float rescale =
            (running_max == -INFINITY || next_max == -INFINITY) ? 0.0f : exp2(running_max - next_max);
        float tile_sum = 0.0f;
        float4 exp_vecs[Runs];
        #pragma unroll
        for (ushort r = 0u; r < Runs; ++r) {
            float4 exps;
            #pragma unroll
            for (ushort j = 0u; j < 4u; ++j) {
                const float lv = logits[r * 4u + j];
                const float e = (lv == -INFINITY || next_max == -INFINITY) ? 0.0f : exp2(lv - next_max);
                exps[j] = e;
                tile_sum += e;
            }
            exp_vecs[r] = exps;
        }
        tile_sum += simd_shuffle_xor(tile_sum, 1);
        tile_sum += simd_shuffle_xor(tile_sum, 2);
        running_sum = running_sum * rescale + tile_sum;
        running_max = next_max;

        #pragma unroll
        for (ushort r = 0u; r < Runs; ++r) {
            row_probs[r * LanesPerRow + part] = half4(exp_vecs[r]);
        }
        if (part == 0u) {
            score_storage[uint(row) * uint(N) + 32u] = rescale;
            score_storage[uint(row) * uint(N) + 33u] = running_sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (ushort i = 0; i < running.get_capacity(); ++i) {
            if (!running.is_valid_element(i)) {
                continue;
            }
            auto idx = running.get_multidimensional_index(i);
            running[i] *= score_storage[uint(idx[1]) * uint(N) + 32u];
        }
        pv.run(p0, v0, running);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const bool has_gate = (p.flags & INK2T_ATTN_FLAG_GATE) != 0u;
    #pragma unroll
    for (ushort i = 0; i < running.get_capacity(); ++i) {
        if (!running.is_valid_element(i)) {
            continue;
        }
        auto idx = running.get_multidimensional_index(i);
        const uint row_i = uint(idx[1]);
        const uint qi_i = query_start + row_i;
        if (qi_i >= p.num_queries) {
            continue;
        }
        const uint d_i = uint(idx[0]);
        const float denom = score_storage[row_i * uint(N) + 33u];
        const float inv_denom = (denom > 0.0f && isfinite(denom)) ? (1.0f / denom) : 0.0f;
        float val = running[i] * inv_denom;
        const ulong out_idx = ulong(qi_i) * q_dim + ulong(h) * ulong(D) + ulong(d_i);
        if (has_gate) {
            val *= nn_tensor_sigmoid(attn_gate[out_idx]);
        }
        out[out_idx] = val;
    }
}


struct RelPosTensorPagedFmtAttnParams {
    RelPosTensorAttnParams base;
    ulong slot_bytes;
    uint k_offset;
    uint k_scale_offset;
    uint v_offset;
    uint v_scale_offset;
    uint page_size;
    uint max_pages;
};

/// Metal 4 `mpp::tensor_ops::matmul2d` FlashAttention-2 with relative-position bias (`HD = 128`, `rel_dim <= 32`)
/// reading pre-written symmetric INT8 K/V + FP32 scales directly from `KvPagePool` (`pool` + `page_table`).
kernel void attn_relpos_paged_tensor_int8_hd128(device const float* q [[buffer(0)]],
                                                device const uchar* pool [[buffer(1)]],
                                                device const uint* page_table [[buffer(2)]],
                                                device const float* r_queries [[buffer(3)]],
                                                device const float* rel_proj [[buffer(4)]],
                                                device const float* q_scale [[buffer(5)]],
                                                device const float* r_scale [[buffer(6)]],
                                                device const float* sinks [[buffer(7)]],
                                                device const float* attn_gate [[buffer(8)]],
                                                device float* out [[buffer(9)]],
                                                constant RelPosTensorPagedFmtAttnParams& pp [[buffer(10)]],
                                                uint2 group [[threadgroup_position_in_grid]],
                                                uint tid [[thread_index_in_threadgroup]]) {
    constexpr ushort M = 32u;
    constexpr ushort N = 64u;
    constexpr ushort D = 128u;
    constexpr ushort Simdgroups = 4u;
    constexpr ushort LanesPerRow = 4u;
    constexpr ushort Runs = N / (LanesPerRow * 4u);

    const RelPosTensorAttnParams p = pp.base;
    const uint h = group.x;
    const uint query_start = group.y * uint(M);
    if (h >= p.num_q_heads || query_start >= p.num_queries || p.head_dim != uint(D) || p.d_rel > 32u) {
        return;
    }

    const ushort row = ushort(tid / LanesPerRow);
    const ushort part = ushort(tid % LanesPerRow);
    const ushort lane_base = ushort((tid & 31u) & ~3u);
    const uint qi = query_start + uint(row);
    const bool q_valid = (qi < p.num_queries);

    const uint n_rep = p.num_q_heads / p.num_kv_heads;
    const uint kvh = h / n_rep;
    const ulong q_dim = ulong(p.num_q_heads) * ulong(D);
    const ulong kv_dim = ulong(p.num_kv_heads) * ulong(D);
    const ulong kvh_off = ulong(kvh) * ulong(D);

    const uint q_hi = min(query_start + uint(M), p.num_queries);
    const uint pos_first = p.start_pos + query_start;
    const uint pos_last = p.start_pos + (q_hi - 1u);
    const uint tg_k_start = (p.window_size > 0u && pos_first + 1u > p.window_size)
        ? (pos_first + 1u - p.window_size)
        : 0u;
    const uint tg_k_end = pos_last + 1u;

    const uint pos = p.start_pos + qi;
    const uint my_k_end = pos + 1u;
    const uint my_k_start = (p.window_size > 0u && my_k_end > p.window_size)
        ? (my_k_end - p.window_size)
        : 0u;

    float tau = 1.0f;
    if (q_valid && (p.flags & INK2T_ATTN_FLAG_LOG_SCALE) != 0u) {
        const float ratio = float(pos + 1u) / float(p.log_n_floor);
        tau = 1.0f + p.log_alpha * precise::log(max(1.0f, ratio));
    }

    alignas(16) threadgroup half q_tile[M * D];
    alignas(16) threadgroup half kv_tile[N * D];
    alignas(16) threadgroup float score_storage[M * N];

    {
        float4 qv[8];
        float q_sq = 0.0f;
        if (q_valid) {
            device const float4* qrow4 =
                reinterpret_cast<device const float4*>(q + ulong(qi) * q_dim + ulong(h) * ulong(D));
            device const float4* qsc4 =
                reinterpret_cast<device const float4*>(q_scale + ulong(h) * ulong(D));
            const bool has_q_scale = (p.flags & INK2T_ATTN_FLAG_Q_SCALE) != 0u;
            #pragma unroll
            for (uint u = 0u; u < 8u; ++u) {
                const uint v_i = u * 4u + uint(part);
                float4 val = qrow4[v_i];
                if (has_q_scale) {
                    val *= qsc4[v_i];
                }
                qv[u] = val;
                q_sq = fma(val.x, val.x, fma(val.y, val.y, fma(val.z, val.z, fma(val.w, val.w, q_sq))));
            }
        } else {
            #pragma unroll
            for (uint u = 0u; u < 8u; ++u) {
                qv[u] = float4(0.0f);
            }
        }
        q_sq += simd_shuffle_xor(q_sq, 1);
        q_sq += simd_shuffle_xor(q_sq, 2);
        float q_fac = tau * INK2T_INV_SQRT_HD;
        if ((p.flags & INK2T_ATTN_FLAG_Q_CLIP) != 0u) {
            q_fac *= min(1.0f, p.qk_clip_threshold / (sqrt(q_sq) + 1.0e-6f));
        }
        threadgroup half4* q_dst4 = reinterpret_cast<threadgroup half4*>(q_tile + uint(row) * uint(D));
        #pragma unroll
        for (uint u = 0u; u < 8u; ++u) {
            const uint v_i = u * 4u + uint(part);
            q_dst4[v_i] = q_valid
                ? half4(clamp(qv[u] * q_fac, float4(-65504.0f), float4(65504.0f)))
                : half4(0.0h);
        }
    }

    const bool has_rel = ((p.flags & INK2T_ATTN_FLAG_REL_POS) != 0u) && (p.d_rel > 0u);
    const uint d_rel = p.d_rel;
    float r_loc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (has_rel) {
        float r_sq = 0.0f;
        if (q_valid) {
            const ulong r_dim = ulong(p.num_q_heads) * ulong(d_rel);
            device const float* rrow = r_queries + ulong(qi) * r_dim + ulong(h) * ulong(d_rel);
            device const float* rsc_row = r_scale + ulong(h) * ulong(d_rel);
            const bool has_r_scale = (p.flags & INK2T_ATTN_FLAG_REL_SCALE) != 0u;
            #pragma unroll
            for (uint u = 0u; u < 8u; ++u) {
                const uint rc = u * 4u + uint(part);
                if (rc < d_rel) {
                    float rv = rrow[rc];
                    if (has_r_scale) {
                        rv *= rsc_row[rc];
                    }
                    r_loc[u] = rv;
                    r_sq = fma(rv, rv, r_sq);
                }
            }
        }
        r_sq += simd_shuffle_xor(r_sq, 1);
        r_sq += simd_shuffle_xor(r_sq, 2);
        float r_fac = tau;
        if ((p.flags & INK2T_ATTN_FLAG_REL_CLIP) != 0u) {
            r_fac *= min(1.0f, p.rel_clip_threshold / (sqrt(r_sq) + 1.0e-6f));
        }
        #pragma unroll
        for (uint u = 0u; u < 8u; ++u) {
            r_loc[u] *= r_fac;
        }
    }

    auto qt = tensor(q_tile, dextents<int32_t, 2>((int)D, (int)M), array<int, 2>({1, (int)D}));
    auto q0 = qt.template slice<D, M>(0, 0);
    auto kt = tensor(kv_tile, dextents<int32_t, 2>((int)D, (int)N), array<int, 2>({1, (int)D}));
    auto k0 = kt.template slice<D, N>(0, 0);
    auto st = tensor(score_storage, dextents<int32_t, 2>((int)N, (int)M), array<int, 2>({1, (int)N}));
    auto s0 = st.template slice<N, M>(0, 0);

    threadgroup half* prob_base = reinterpret_cast<threadgroup half*>(score_storage);
    auto pt = tensor(prob_base, dextents<int32_t, 2>((int)N, (int)M), array<int, 2>({1, (int)(N * 2u)}));
    auto p0 = pt.template slice<N, M>(0, 0);
    auto vt = tensor(kv_tile, dextents<int32_t, 2>((int)D, (int)N), array<int, 2>({1, (int)D}));
    auto v0 = vt.template slice<D, N>(0, 0);

    constexpr auto qk_desc = matmul2d_descriptor(M, N, D, false, true, false);
    matmul2d<qk_desc, execution_simdgroups<Simdgroups>> qk;

    constexpr auto pv_desc = matmul2d_descriptor(
        M, D, N, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroups<Simdgroups>> pv;
    auto running = pv.template get_destination_cooperative_tensor<decltype(p0), decltype(v0), float>();
    #pragma unroll
    for (ushort i = 0; i < running.get_capacity(); ++i) {
        if (running.is_valid_element(i)) {
            running[i] = 0.0f;
        }
    }

    const bool has_sinks = (p.flags & INK2T_ATTN_FLAG_SINKS) != 0u;
    float running_max = (q_valid && has_sinks)
        ? (sinks[ulong(qi) * ulong(p.num_q_heads) + ulong(h)] * INK2T_LOG2E)
        : -INFINITY;
    float running_sum = (q_valid && has_sinks) ? 1.0f : 0.0f;

    threadgroup const float4* row_scores =
        reinterpret_cast<threadgroup const float4*>(score_storage + uint(row) * uint(N));
    threadgroup half4* row_probs =
        reinterpret_cast<threadgroup half4*>(score_storage + uint(row) * uint(N));
    const ulong rel_stride = ulong(p.rel_extent);
    const uint page_size = pp.page_size;

    float4 r_q4[8];
    const bool rel_mul4 = has_rel && ((d_rel & 3u) == 0u);
    const uint rel_u_end = d_rel >> 2u;
    if (rel_mul4) {
        #pragma unroll
        for (uint u = 0u; u < 8u; ++u) {
            if (u < rel_u_end) {
                const float ru = r_loc[u];
                r_q4[u] = float4(
                    simd_shuffle(ru, lane_base + 0u),
                    simd_shuffle(ru, lane_base + 1u),
                    simd_shuffle(ru, lane_base + 2u),
                    simd_shuffle(ru, lane_base + 3u));
            } else {
                r_q4[u] = float4(0.0f);
            }
        }
    }
    const uint rel_k_min = (pos_first >= p.rel_extent) ? (pos_first + 1u - p.rel_extent) : 0u;

    const uint kv_r0 = tid >> 3u;
    const uint kv_v0 = (tid & 7u) * 4u;

    for (uint tile_k_base = tg_k_start; tile_k_base < tg_k_end; tile_k_base += uint(N)) {
        const uint tile_len = min(uint(N), tg_k_end - tile_k_base);

        // Step A: cooperatively load & dequantize INT8 K tile `[64, 128]` from `KvPagePool`.
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            const uint r = kv_r0 + s * 16u;
            threadgroup half4* dst4 =
                reinterpret_cast<threadgroup half4*>(&kv_tile[r * uint(D) + kv_v0 * 4u]);
            const uint kp = tile_k_base + r;
            const uint page_idx = (page_size == 32u) ? (kp >> 5u) : (kp / page_size);
            const uint in_page = (page_size == 32u) ? (kp & 31u) : (kp % page_size);
            if (r < tile_len && page_idx < pp.max_pages) {
                const uint slot_id = page_table[page_idx];
                const ulong slot_base = ulong(slot_id) * pp.slot_bytes;
                const ulong sc_idx = ulong(in_page * p.num_kv_heads + kvh) * 4ul;
                const float k_qsc = *reinterpret_cast<device const float*>(
                    pool + slot_base + ulong(pp.k_scale_offset) + sc_idx);
                const ulong byte_off = slot_base + ulong(pp.k_offset) + (ulong(in_page) * kv_dim + kvh_off);
                device const char4* k4 =
                    reinterpret_cast<device const char4*>(pool + byte_off) + kv_v0;
                #pragma unroll
                for (uint u = 0u; u < 4u; ++u) {
                    float4 fv = float4(k4[u]) * k_qsc;
                    dst4[u] = half4(clamp(fv, float4(-65504.0f), float4(65504.0f)));
                }
            } else {
                #pragma unroll
                for (uint u = 0u; u < 4u; ++u) {
                    dst4[u] = half4(0.0h);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto scores = qk.template get_destination_cooperative_tensor<decltype(q0), decltype(k0), float>();
        qk.run(q0, k0, scores);
        scores.store(s0);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Step C: load & dequantize INT8 V tile `[64, 128]` + FP32 online softmax.
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            const uint r = kv_r0 + s * 16u;
            threadgroup half4* dst4 =
                reinterpret_cast<threadgroup half4*>(&kv_tile[r * uint(D) + kv_v0 * 4u]);
            const uint kp = tile_k_base + r;
            const uint page_idx = (page_size == 32u) ? (kp >> 5u) : (kp / page_size);
            const uint in_page = (page_size == 32u) ? (kp & 31u) : (kp % page_size);
            if (r < tile_len && page_idx < pp.max_pages) {
                const uint slot_id = page_table[page_idx];
                const ulong slot_base = ulong(slot_id) * pp.slot_bytes;
                const ulong sc_idx = ulong(in_page * p.num_kv_heads + kvh) * 4ul;
                const float v_qsc = *reinterpret_cast<device const float*>(
                    pool + slot_base + ulong(pp.v_scale_offset) + sc_idx);
                const ulong byte_off = slot_base + ulong(pp.v_offset) + (ulong(in_page) * kv_dim + kvh_off);
                device const char4* v4 =
                    reinterpret_cast<device const char4*>(pool + byte_off) + kv_v0;
                #pragma unroll
                for (uint u = 0u; u < 4u; ++u) {
                    float4 fv = float4(v4[u]) * v_qsc;
                    dst4[u] = half4(clamp(fv, float4(-65504.0f), float4(65504.0f)));
                }
            } else {
                #pragma unroll
                for (uint u = 0u; u < 4u; ++u) {
                    dst4[u] = half4(0.0h);
                }
            }
        }

        float logits[Runs * 4u];
        #pragma unroll
        for (ushort r = 0u; r < Runs; ++r) {
            const ushort run = r * LanesPerRow + part;
            const float4 sc = row_scores[run];
            logits[r * 4u + 0u] = sc.x;
            logits[r * 4u + 1u] = sc.y;
            logits[r * 4u + 2u] = sc.z;
            logits[r * 4u + 3u] = sc.w;
        }

        if (has_rel && (tile_k_base + tile_len > rel_k_min)) {
            if (rel_mul4) {
                const bool tile_all_rel = q_valid
                    && (tile_k_base >= my_k_start)
                    && (tile_k_base + uint(N) <= my_k_end)
                    && ((pos - tile_k_base) < p.rel_extent);
                if (tile_all_rel) {
                    const ulong base_dlo = ulong(pos - (tile_k_base + uint(part) * 4u + 3u));
                    #pragma unroll
                    for (uint u = 0u; u < 8u; ++u) {
                        if (u >= rel_u_end) {
                            break;
                        }
                        const uint rc0 = u * 4u;
                        const float4 rq = r_q4[u];
                        device const float* rp0 = rel_proj + ulong(rc0 + 0u) * rel_stride;
                        device const float* rp1 = rel_proj + ulong(rc0 + 1u) * rel_stride;
                        device const float* rp2 = rel_proj + ulong(rc0 + 2u) * rel_stride;
                        device const float* rp3 = rel_proj + ulong(rc0 + 3u) * rel_stride;
                        #pragma unroll
                        for (ushort r = 0u; r < Runs; ++r) {
                            const ulong dlo = base_dlo - ulong(r * 16u);
                            float4 acc_v = rq.x * float4(*reinterpret_cast<device const packed_float4*>(rp0 + dlo));
                            acc_v = fma(rq.y, float4(*reinterpret_cast<device const packed_float4*>(rp1 + dlo)), acc_v);
                            acc_v = fma(rq.z, float4(*reinterpret_cast<device const packed_float4*>(rp2 + dlo)), acc_v);
                            acc_v = fma(rq.w, float4(*reinterpret_cast<device const packed_float4*>(rp3 + dlo)), acc_v);
                            logits[r * 4u + 0u] += acc_v.w;
                            logits[r * 4u + 1u] += acc_v.z;
                            logits[r * 4u + 2u] += acc_v.y;
                            logits[r * 4u + 3u] += acc_v.x;
                        }
                    }
                } else if (q_valid) {
                    bool run_full[Runs];
                    uint run_dlo[Runs];
                    #pragma unroll
                    for (ushort r = 0u; r < Runs; ++r) {
                        const uint k0_idx = tile_k_base + uint(r * LanesPerRow + part) * 4u;
                        const bool full = (k0_idx >= my_k_start)
                            && (k0_idx + 3u <= pos)
                            && ((pos - k0_idx) < p.rel_extent);
                        run_full[r] = full;
                        run_dlo[r] = full ? (pos - (k0_idx + 3u)) : 0u;
                    }
                    #pragma unroll
                    for (uint u = 0u; u < 8u; ++u) {
                        if (u >= rel_u_end) {
                            break;
                        }
                        const uint rc0 = u * 4u;
                        const float4 rq = r_q4[u];
                        device const float* rp0 = rel_proj + ulong(rc0 + 0u) * rel_stride;
                        device const float* rp1 = rel_proj + ulong(rc0 + 1u) * rel_stride;
                        device const float* rp2 = rel_proj + ulong(rc0 + 2u) * rel_stride;
                        device const float* rp3 = rel_proj + ulong(rc0 + 3u) * rel_stride;
                        #pragma unroll
                        for (ushort r = 0u; r < Runs; ++r) {
                            if (run_full[r]) {
                                const ulong dlo = ulong(run_dlo[r]);
                                float4 acc_v = rq.x * float4(*reinterpret_cast<device const packed_float4*>(rp0 + dlo));
                                acc_v = fma(rq.y, float4(*reinterpret_cast<device const packed_float4*>(rp1 + dlo)), acc_v);
                                acc_v = fma(rq.z, float4(*reinterpret_cast<device const packed_float4*>(rp2 + dlo)), acc_v);
                                acc_v = fma(rq.w, float4(*reinterpret_cast<device const packed_float4*>(rp3 + dlo)), acc_v);
                                logits[r * 4u + 0u] += acc_v.w;
                                logits[r * 4u + 1u] += acc_v.z;
                                logits[r * 4u + 2u] += acc_v.y;
                                logits[r * 4u + 3u] += acc_v.x;
                            } else {
                                const uint k0_idx = tile_k_base + uint(r * LanesPerRow + part) * 4u;
                                #pragma unroll
                                for (ushort j = 0u; j < 4u; ++j) {
                                    const uint key = k0_idx + uint(j);
                                    if (key >= my_k_start && key <= pos) {
                                        const uint dist = pos - key;
                                        if (dist < p.rel_extent) {
                                            float acc_r = fma(rq.y, rp1[dist], rq.x * rp0[dist]);
                                            acc_r = fma(rq.z, rp2[dist], acc_r);
                                            acc_r = fma(rq.w, rp3[dist], acc_r);
                                            logits[r * 4u + j] += acc_r;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            } else {
                bool run_full[Runs];
                uint run_dlo[Runs];
                #pragma unroll
                for (ushort r = 0u; r < Runs; ++r) {
                    const uint k0_idx = tile_k_base + uint(r * LanesPerRow + part) * 4u;
                    const bool full = q_valid
                        && (k0_idx >= my_k_start)
                        && (k0_idx + 3u <= pos)
                        && ((pos - k0_idx) < p.rel_extent);
                    run_full[r] = full;
                    run_dlo[r] = full ? (pos - (k0_idx + 3u)) : 0u;
                }
                const uint u_end = (d_rel + 3u) >> 2u;
                #pragma unroll
                for (uint u = 0u; u < 8u; ++u) {
                    if (u >= u_end) {
                        break;
                    }
                    const uint rc0 = u * 4u;
                    const float ru = r_loc[u];
                    const float4 r0 = float4(simd_shuffle(ru, lane_base + 0u));
                    const float4 r1 = float4(simd_shuffle(ru, lane_base + 1u));
                    const float4 r2 = float4(simd_shuffle(ru, lane_base + 2u));
                    const float4 r3 = float4(simd_shuffle(ru, lane_base + 3u));
                    if (q_valid) {
                        device const float* rp0 = rel_proj + ulong(rc0 + 0u) * rel_stride;
                        device const float* rp1 = rel_proj + ulong(rc0 + 1u) * rel_stride;
                        device const float* rp2 = rel_proj + ulong(rc0 + 2u) * rel_stride;
                        device const float* rp3 = rel_proj + ulong(rc0 + 3u) * rel_stride;
                        const bool has1 = (rc0 + 1u) < d_rel;
                        const bool has2 = (rc0 + 2u) < d_rel;
                        const bool has3 = (rc0 + 3u) < d_rel;
                        #pragma unroll
                        for (ushort r = 0u; r < Runs; ++r) {
                            if (run_full[r]) {
                                const ulong dlo = ulong(run_dlo[r]);
                                float4 acc_v = r0 * float4(*reinterpret_cast<device const packed_float4*>(rp0 + dlo));
                                if (has1) acc_v = fma(r1, float4(*reinterpret_cast<device const packed_float4*>(rp1 + dlo)), acc_v);
                                if (has2) acc_v = fma(r2, float4(*reinterpret_cast<device const packed_float4*>(rp2 + dlo)), acc_v);
                                if (has3) acc_v = fma(r3, float4(*reinterpret_cast<device const packed_float4*>(rp3 + dlo)), acc_v);
                                logits[r * 4u + 0u] += acc_v.w;
                                logits[r * 4u + 1u] += acc_v.z;
                                logits[r * 4u + 2u] += acc_v.y;
                                logits[r * 4u + 3u] += acc_v.x;
                            } else {
                                const uint k0_idx = tile_k_base + uint(r * LanesPerRow + part) * 4u;
                                #pragma unroll
                                for (ushort j = 0u; j < 4u; ++j) {
                                    const uint key = k0_idx + uint(j);
                                    if (key >= my_k_start && key <= pos) {
                                        const uint dist = pos - key;
                                        if (dist < p.rel_extent) {
                                            float acc_r = r0.x * rp0[dist];
                                            if (has1) acc_r = fma(r1.x, rp1[dist], acc_r);
                                            if (has2) acc_r = fma(r2.x, rp2[dist], acc_r);
                                            if (has3) acc_r = fma(r3.x, rp3[dist], acc_r);
                                            logits[r * 4u + j] += acc_r;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        float tile_max = -INFINITY;
        #pragma unroll
        for (ushort r = 0u; r < Runs; ++r) {
            const uint k0_idx = tile_k_base + uint(r * LanesPerRow + part) * 4u;
            #pragma unroll
            for (ushort j = 0u; j < 4u; ++j) {
                const uint key = k0_idx + uint(j);
                const float val = (q_valid && key >= my_k_start && key <= pos)
                    ? (logits[r * 4u + j] * INK2T_LOG2E)
                    : -INFINITY;
                logits[r * 4u + j] = val;
                tile_max = max(tile_max, val);
            }
        }
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, 1));
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, 2));

        const float next_max = max(running_max, tile_max);
        const float rescale =
            (running_max == -INFINITY || next_max == -INFINITY) ? 0.0f : exp2(running_max - next_max);
        float tile_sum = 0.0f;
        float4 exp_vecs[Runs];
        #pragma unroll
        for (ushort r = 0u; r < Runs; ++r) {
            float4 exps;
            #pragma unroll
            for (ushort j = 0u; j < 4u; ++j) {
                const float lv = logits[r * 4u + j];
                const float e = (lv == -INFINITY || next_max == -INFINITY) ? 0.0f : exp2(lv - next_max);
                exps[j] = e;
                tile_sum += e;
            }
            exp_vecs[r] = exps;
        }
        tile_sum += simd_shuffle_xor(tile_sum, 1);
        tile_sum += simd_shuffle_xor(tile_sum, 2);
        running_sum = running_sum * rescale + tile_sum;
        running_max = next_max;

        #pragma unroll
        for (ushort r = 0u; r < Runs; ++r) {
            row_probs[r * LanesPerRow + part] = half4(exp_vecs[r]);
        }
        if (part == 0u) {
            score_storage[uint(row) * uint(N) + 32u] = rescale;
            score_storage[uint(row) * uint(N) + 33u] = running_sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (ushort i = 0; i < running.get_capacity(); ++i) {
            if (!running.is_valid_element(i)) {
                continue;
            }
            auto idx = running.get_multidimensional_index(i);
            running[i] *= score_storage[uint(idx[1]) * uint(N) + 32u];
        }
        pv.run(p0, v0, running);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const bool has_gate = (p.flags & INK2T_ATTN_FLAG_GATE) != 0u;
    #pragma unroll
    for (ushort i = 0; i < running.get_capacity(); ++i) {
        if (!running.is_valid_element(i)) {
            continue;
        }
        auto idx = running.get_multidimensional_index(i);
        const uint row_i = uint(idx[1]);
        const uint qi_i = query_start + row_i;
        if (qi_i >= p.num_queries) {
            continue;
        }
        const uint d_i = uint(idx[0]);
        const float denom = score_storage[row_i * uint(N) + 33u];
        const float inv_denom = (denom > 0.0f && isfinite(denom)) ? (1.0f / denom) : 0.0f;
        float val = running[i] * inv_denom;
        const ulong out_idx = ulong(qi_i) * q_dim + ulong(h) * ulong(D) + ulong(d_i);
        if (has_gate) {
            val *= nn_tensor_sigmoid(attn_gate[out_idx]);
        }
        out[out_idx] = val;
    }
}

/// GQA (`n_rep in {2, 3, 4}`) Metal 4 `mpp::tensor_ops::matmul2d` paged FlashAttention-2
/// (`M = 32` = `n_rep * M_Q` with `M_Q = 16, 10, 8`, `N = 64`, `D = 128`, `Simdgroups = 4` = `128` threads/TG,
/// `32.0 KiB` TG SRAM with `q_tile[32 * 128]` resident in TG SRAM + `kv_tile[64 * 128]` + `score_storage[32 * 64]`):
/// - Gives every simdgroup full `16 x 32` Neural Accelerator width on both `qk` (`32 x 64`) and `pv` (`32 x 128`),
///   halves per-page barriers (`2` `KvPagePool` pages per iteration), and doubles per-thread register headroom;
/// - Shares each `2`-page (`64`-key) load & dequant across all `2..=4` GQA query heads;
/// - Supports optional `INK2T_ATTN_FLAG_OUT_F16` (`p.pad0 = padded_rows`) writing saturated `FP16` directly
///   into `x_half` with zero-padded tail rows `[num_queries .. padded_rows)` so `wo` skips `ws.attn_out` + `f32_to_f16`.
template <bool IS_INT8>
inline void attn_relpos_paged_tensor_gqa2_hd128_impl(device const float* q,
                                                     device const uchar* pool,
                                                     device const uint* page_table,
                                                     device const float* r_queries,
                                                     device const float* rel_proj,
                                                     device const float* q_scale,
                                                     device const float* r_scale,
                                                     device const float* sinks,
                                                     device const float* attn_gate,
                                                     device float* out,
                                                     const RelPosTensorPagedFmtAttnParams pp,
                                                     threadgroup half* q_tile,
                                                     threadgroup half* kv_tile,
                                                     threadgroup float* score_storage,
                                                     uint2 group,
                                                     uint tid) {
    constexpr ushort M = 32u;
    constexpr ushort N = 64u;
    constexpr ushort D = 128u;
    constexpr ushort Simdgroups = 4u;
    constexpr ushort LanesPerRow = 4u;
    constexpr ushort Runs = N / (LanesPerRow * 4u); // 4

    const RelPosTensorAttnParams p = pp.base;
    if (p.num_kv_heads == 0u || p.head_dim != uint(D) || p.d_rel > 32u) {
        return;
    }
    const uint n_rep = p.num_q_heads / p.num_kv_heads;
    if (n_rep < 2u || n_rep > 4u || p.num_q_heads != n_rep * p.num_kv_heads) {
        return;
    }
    const uint m_q = (n_rep == 2u) ? 16u : ((n_rep == 3u) ? 10u : 8u);
    const uint active_rows = n_rep * m_q;
    const uint kvh = group.x;
    const uint query_start = group.y * m_q;
    if (kvh >= p.num_kv_heads || query_start >= p.num_queries) {
        return;
    }

    const ushort row = ushort(tid / LanesPerRow); // 0..31
    const ushort part = ushort(tid % LanesPerRow); // 0..3
    const ushort lane_base = ushort((tid & 31u) & ~3u);
    const uint q_sub = uint(row) / m_q;
    const uint local_q = uint(row) - q_sub * m_q;
    const uint qi = query_start + local_q;
    const bool q_valid = (uint(row) < active_rows) && (qi < p.num_queries);
    const uint h = kvh * n_rep + min(q_sub, n_rep - 1u);

    const ulong q_dim = ulong(p.num_q_heads) * ulong(D);
    const ulong kv_dim = ulong(p.num_kv_heads) * ulong(D);
    const ulong kvh_off = ulong(kvh) * ulong(D);

    const uint page_size = pp.page_size;
    const uint q_hi = min(query_start + m_q, p.num_queries);
    const uint pos_first = p.start_pos + query_start;
    const uint pos_last = p.start_pos + (q_hi - 1u);
    const uint tg_k_start_raw = (p.window_size > 0u && pos_first + 1u > p.window_size)
        ? (pos_first + 1u - p.window_size)
        : 0u;
    const uint tg_k_start = (page_size == 32u) ? (tg_k_start_raw & ~31u) : tg_k_start_raw;
    const uint tg_k_end = pos_last + 1u;

    const uint pos = p.start_pos + qi;
    const uint my_k_end = pos + 1u;
    const uint my_k_start = (p.window_size > 0u && my_k_end > p.window_size)
        ? (my_k_end - p.window_size)
        : 0u;

    float tau = 1.0f;
    if (q_valid && (p.flags & INK2T_ATTN_FLAG_LOG_SCALE) != 0u) {
        const float ratio = float(pos + 1u) / float(p.log_n_floor);
        tau = 1.0f + p.log_alpha * precise::log(max(1.0f, ratio));
    }

    {
        float4 qv[8];
        float q_sq = 0.0f;
        if (q_valid) {
            device const float4* qrow4 =
                reinterpret_cast<device const float4*>(q + ulong(qi) * q_dim + ulong(h) * ulong(D));
            device const float4* qsc4 =
                reinterpret_cast<device const float4*>(q_scale + ulong(h) * ulong(D));
            const bool has_q_scale = (p.flags & INK2T_ATTN_FLAG_Q_SCALE) != 0u;
            #pragma unroll
            for (uint u = 0u; u < 8u; ++u) {
                const uint v_i = u * 4u + uint(part);
                float4 val = qrow4[v_i];
                if (has_q_scale) {
                    val *= qsc4[v_i];
                }
                qv[u] = val;
                q_sq = fma(val.x, val.x, fma(val.y, val.y, fma(val.z, val.z, fma(val.w, val.w, q_sq))));
            }
        } else {
            #pragma unroll
            for (uint u = 0u; u < 8u; ++u) {
                qv[u] = float4(0.0f);
            }
        }
        q_sq += simd_shuffle_xor(q_sq, 1);
        q_sq += simd_shuffle_xor(q_sq, 2);
        float q_fac = tau * INK2T_INV_SQRT_HD;
        if ((p.flags & INK2T_ATTN_FLAG_Q_CLIP) != 0u) {
            q_fac *= min(1.0f, p.qk_clip_threshold / (sqrt(q_sq) + 1.0e-6f));
        }
        threadgroup half4* q_dst4 = reinterpret_cast<threadgroup half4*>(q_tile + uint(row) * uint(D));
        #pragma unroll
        for (uint u = 0u; u < 8u; ++u) {
            const uint v_i = u * 4u + uint(part);
            q_dst4[v_i] = q_valid
                ? half4(clamp(qv[u] * q_fac, float4(-65504.0f), float4(65504.0f)))
                : half4(0.0h);
        }
    }

    const bool has_rel = ((p.flags & INK2T_ATTN_FLAG_REL_POS) != 0u) && (p.d_rel > 0u);
    const uint d_rel = p.d_rel;
    float r_loc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (has_rel) {
        float r_sq = 0.0f;
        if (q_valid) {
            const ulong r_dim = ulong(p.num_q_heads) * ulong(d_rel);
            device const float* rrow = r_queries + ulong(qi) * r_dim + ulong(h) * ulong(d_rel);
            device const float* rsc_row = r_scale + ulong(h) * ulong(d_rel);
            const bool has_r_scale = (p.flags & INK2T_ATTN_FLAG_REL_SCALE) != 0u;
            #pragma unroll
            for (uint u = 0u; u < 8u; ++u) {
                const uint rc = u * 4u + uint(part);
                if (rc < d_rel) {
                    float rv = rrow[rc];
                    if (has_r_scale) {
                        rv *= rsc_row[rc];
                    }
                    r_loc[u] = rv;
                    r_sq = fma(rv, rv, r_sq);
                }
            }
        }
        r_sq += simd_shuffle_xor(r_sq, 1);
        r_sq += simd_shuffle_xor(r_sq, 2);
        float r_fac = tau;
        if ((p.flags & INK2T_ATTN_FLAG_REL_CLIP) != 0u) {
            r_fac *= min(1.0f, p.rel_clip_threshold / (sqrt(r_sq) + 1.0e-6f));
        }
        #pragma unroll
        for (uint u = 0u; u < 8u; ++u) {
            r_loc[u] *= r_fac;
        }
    }

    auto qt = tensor(q_tile, dextents<int32_t, 2>((int)D, (int)M), array<int, 2>({1, (int)D}));
    auto q0 = qt.template slice<D, M>(0, 0);
    auto kt = tensor(kv_tile, dextents<int32_t, 2>((int)D, (int)N), array<int, 2>({1, (int)D}));
    auto k0 = kt.template slice<D, N>(0, 0);
    auto st = tensor(score_storage, dextents<int32_t, 2>((int)N, (int)M), array<int, 2>({1, (int)N}));
    auto s0 = st.template slice<N, M>(0, 0);

    threadgroup half* prob_base = reinterpret_cast<threadgroup half*>(score_storage);
    auto pt = tensor(prob_base, dextents<int32_t, 2>((int)N, (int)M), array<int, 2>({1, (int)(N * 2u)}));
    auto p0 = pt.template slice<N, M>(0, 0);
    auto vt = tensor(kv_tile, dextents<int32_t, 2>((int)D, (int)N), array<int, 2>({1, (int)D}));
    auto v0 = vt.template slice<D, N>(0, 0);

    constexpr auto qk_desc = matmul2d_descriptor(M, N, D, false, true, false);
    matmul2d<qk_desc, execution_simdgroups<Simdgroups>> qk;

    constexpr auto pv_desc = matmul2d_descriptor(
        M, D, N, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroups<Simdgroups>> pv;
    auto running = pv.template get_destination_cooperative_tensor<decltype(p0), decltype(v0), float>();
    #pragma unroll
    for (ushort i = 0; i < running.get_capacity(); ++i) {
        if (running.is_valid_element(i)) {
            running[i] = 0.0f;
        }
    }

    const bool has_sinks = (p.flags & INK2T_ATTN_FLAG_SINKS) != 0u;
    float running_max = (q_valid && has_sinks)
        ? (sinks[ulong(qi) * ulong(p.num_q_heads) + ulong(h)] * INK2T_LOG2E)
        : -INFINITY;
    float running_sum = (q_valid && has_sinks) ? 1.0f : 0.0f;

    threadgroup const float4* row_scores =
        reinterpret_cast<threadgroup const float4*>(score_storage + uint(row) * uint(N));
    threadgroup half4* row_probs =
        reinterpret_cast<threadgroup half4*>(score_storage + uint(row) * uint(N));
    const ulong rel_stride = ulong(p.rel_extent);
    const bool rel_mul4 = has_rel && ((d_rel & 3u) == 0u);
    const uint rel_u_end = (d_rel + 3u) >> 2u;
    const uint rel_k_min = (pos_first >= p.rel_extent) ? (pos_first + 1u - p.rel_extent) : 0u;
    float4 r_q4[8];
    if (rel_mul4) {
        #pragma unroll
        for (uint u = 0u; u < 8u; ++u) {
            if (u < rel_u_end) {
                const float ru = r_loc[u];
                r_q4[u] = float4(
                    simd_shuffle(ru, lane_base + 0u),
                    simd_shuffle(ru, lane_base + 1u),
                    simd_shuffle(ru, lane_base + 2u),
                    simd_shuffle(ru, lane_base + 3u));
            } else {
                r_q4[u] = float4(0.0f);
            }
        }
    }

    // 128 threads load `[64, 128]` in two 32-row passes (`4` threads/row x `8` vec4s = `128` cols).
    const uint kv_r_sub = tid >> 2u; // 0..31
    const uint kv_v0 = (tid & 3u) * 8u;

    for (uint tile_k_base = tg_k_start; tile_k_base < tg_k_end; tile_k_base += uint(N)) {
        const uint tile_len = min(uint(N), tg_k_end - tile_k_base);
        ulong slot_bases[2] = {0ul, 0ul};
        bool kv_oks[2] = {false, false};
        uint in_pages[2] = {0u, 0u};
        #pragma unroll
        for (uint sub = 0u; sub < 2u; ++sub) {
            const uint kv_r = sub * 32u + kv_r_sub;
            const uint kp = tile_k_base + kv_r;
            const uint page_idx = (page_size == 32u) ? ((tile_k_base >> 5u) + sub) : (kp / page_size);
            const uint in_page = (page_size == 32u) ? kv_r_sub : (kp % page_size);
            const bool ok = (kv_r < tile_len) && (page_idx < pp.max_pages);
            kv_oks[sub] = ok;
            in_pages[sub] = in_page;
            if (ok) {
                slot_bases[sub] = ulong(page_table[page_idx]) * pp.slot_bytes;
            }
        }

        // Step A: cooperatively load shared K tile `[64, 128]` once across all GQA query heads.
        #pragma unroll
        for (uint sub = 0u; sub < 2u; ++sub) {
            const uint kv_r = sub * 32u + kv_r_sub;
            threadgroup half4* dst4 =
                reinterpret_cast<threadgroup half4*>(&kv_tile[kv_r * uint(D) + kv_v0 * 4u]);
            if (kv_oks[sub]) {
                const uint in_page = in_pages[sub];
                const ulong slot_base = slot_bases[sub];
                if constexpr (IS_INT8) {
                    const ulong sc_idx = ulong(in_page * p.num_kv_heads + kvh) * 4ul;
                    const float k_qsc = *reinterpret_cast<device const float*>(
                        pool + slot_base + ulong(pp.k_scale_offset) + sc_idx);
                    const ulong byte_off =
                        slot_base + ulong(pp.k_offset) + (ulong(in_page) * kv_dim + kvh_off);
                    device const char4* k4 =
                        reinterpret_cast<device const char4*>(pool + byte_off) + kv_v0;
                    #pragma unroll
                    for (uint u = 0u; u < 8u; ++u) {
                        float4 fv = float4(k4[u]) * k_qsc;
                        dst4[u] = half4(clamp(fv, float4(-65504.0f), float4(65504.0f)));
                    }
                } else {
                    const ulong byte_off =
                        slot_base + ulong(pp.k_offset) + (ulong(in_page) * kv_dim + kvh_off) * 2ul;
                    device const ushort4* k4 =
                        reinterpret_cast<device const ushort4*>(pool + byte_off) + kv_v0;
                    #pragma unroll
                    for (uint u = 0u; u < 8u; ++u) {
                        float4 fv = as_type<float4>(uint4(k4[u]) << 16u);
                        dst4[u] = half4(clamp(fv, float4(-65504.0f), float4(65504.0f)));
                    }
                }
            } else {
                #pragma unroll
                for (uint u = 0u; u < 8u; ++u) {
                    dst4[u] = half4(0.0h);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto scores = qk.template get_destination_cooperative_tensor<decltype(q0), decltype(k0), float>();
        qk.run(q0, k0, scores);
        scores.store(s0);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Step C: load shared V tile `[64, 128]` + FP32 online softmax.
        #pragma unroll
        for (uint sub = 0u; sub < 2u; ++sub) {
            const uint kv_r = sub * 32u + kv_r_sub;
            threadgroup half4* dst4 =
                reinterpret_cast<threadgroup half4*>(&kv_tile[kv_r * uint(D) + kv_v0 * 4u]);
            if (kv_oks[sub]) {
                const uint in_page = in_pages[sub];
                const ulong slot_base = slot_bases[sub];
                if constexpr (IS_INT8) {
                    const ulong sc_idx = ulong(in_page * p.num_kv_heads + kvh) * 4ul;
                    const float v_qsc = *reinterpret_cast<device const float*>(
                        pool + slot_base + ulong(pp.v_scale_offset) + sc_idx);
                    const ulong byte_off =
                        slot_base + ulong(pp.v_offset) + (ulong(in_page) * kv_dim + kvh_off);
                    device const char4* v4 =
                        reinterpret_cast<device const char4*>(pool + byte_off) + kv_v0;
                    #pragma unroll
                    for (uint u = 0u; u < 8u; ++u) {
                        float4 fv = float4(v4[u]) * v_qsc;
                        dst4[u] = half4(clamp(fv, float4(-65504.0f), float4(65504.0f)));
                    }
                } else {
                    const ulong byte_off =
                        slot_base + ulong(pp.v_offset) + (ulong(in_page) * kv_dim + kvh_off) * 2ul;
                    device const ushort4* v4 =
                        reinterpret_cast<device const ushort4*>(pool + byte_off) + kv_v0;
                    #pragma unroll
                    for (uint u = 0u; u < 8u; ++u) {
                        float4 fv = as_type<float4>(uint4(v4[u]) << 16u);
                        dst4[u] = half4(clamp(fv, float4(-65504.0f), float4(65504.0f)));
                    }
                }
            } else {
                #pragma unroll
                for (uint u = 0u; u < 8u; ++u) {
                    dst4[u] = half4(0.0h);
                }
            }
        }

        float logits[Runs * 4u];
        #pragma unroll
        for (ushort r = 0u; r < Runs; ++r) {
            const ushort run = r * LanesPerRow + part;
            const float4 sc = row_scores[run];
            logits[r * 4u + 0u] = sc.x;
            logits[r * 4u + 1u] = sc.y;
            logits[r * 4u + 2u] = sc.z;
            logits[r * 4u + 3u] = sc.w;
        }

        if (has_rel && (tile_k_base + tile_len > rel_k_min)) {
            const bool tile_all_rel = rel_mul4
                && q_valid
                && (tile_k_base >= my_k_start)
                && (tile_k_base + uint(N) <= my_k_end)
                && ((pos - tile_k_base) < p.rel_extent);
            if (tile_all_rel) {
                const ulong base_dlo = ulong(pos - (tile_k_base + uint(part) * 4u + 3u));
                #pragma unroll
                for (uint u = 0u; u < 8u; ++u) {
                    if (u >= rel_u_end) {
                        break;
                    }
                    const uint rc0 = u * 4u;
                    const float4 rq = r_q4[u];
                    device const float* rp0 = rel_proj + ulong(rc0 + 0u) * rel_stride;
                    device const float* rp1 = rel_proj + ulong(rc0 + 1u) * rel_stride;
                    device const float* rp2 = rel_proj + ulong(rc0 + 2u) * rel_stride;
                    device const float* rp3 = rel_proj + ulong(rc0 + 3u) * rel_stride;
                    #pragma unroll
                    for (ushort r = 0u; r < Runs; ++r) {
                        const ulong dlo = base_dlo - ulong(r * 16u);
                        float4 acc_v = rq.x * float4(*reinterpret_cast<device const packed_float4*>(rp0 + dlo));
                        acc_v = fma(rq.y, float4(*reinterpret_cast<device const packed_float4*>(rp1 + dlo)), acc_v);
                        acc_v = fma(rq.z, float4(*reinterpret_cast<device const packed_float4*>(rp2 + dlo)), acc_v);
                        acc_v = fma(rq.w, float4(*reinterpret_cast<device const packed_float4*>(rp3 + dlo)), acc_v);
                        logits[r * 4u + 0u] += acc_v.w;
                        logits[r * 4u + 1u] += acc_v.z;
                        logits[r * 4u + 2u] += acc_v.y;
                        logits[r * 4u + 3u] += acc_v.x;
                    }
                }
            } else {
                bool run_full[Runs];
                uint run_dlo[Runs];
                #pragma unroll
                for (ushort r = 0u; r < Runs; ++r) {
                    const uint k0_idx = tile_k_base + uint(r * LanesPerRow + part) * 4u;
                    const bool full = q_valid
                        && (k0_idx >= my_k_start)
                        && (k0_idx + 3u <= pos)
                        && ((pos - k0_idx) < p.rel_extent);
                    run_full[r] = full;
                    run_dlo[r] = full ? (pos - (k0_idx + 3u)) : 0u;
                }
                #pragma unroll
                for (uint u = 0u; u < 8u; ++u) {
                    if (u >= rel_u_end) {
                        break;
                    }
                    const uint rc0 = u * 4u;
                    const float ru = r_loc[u];
                    const float4 r0 = float4(simd_shuffle(ru, lane_base + 0u));
                    const float4 r1 = float4(simd_shuffle(ru, lane_base + 1u));
                    const float4 r2 = float4(simd_shuffle(ru, lane_base + 2u));
                    const float4 r3 = float4(simd_shuffle(ru, lane_base + 3u));
                    if (q_valid) {
                        device const float* rp0 = rel_proj + ulong(rc0 + 0u) * rel_stride;
                        device const float* rp1 = rel_proj + ulong(rc0 + 1u) * rel_stride;
                        device const float* rp2 = rel_proj + ulong(rc0 + 2u) * rel_stride;
                        device const float* rp3 = rel_proj + ulong(rc0 + 3u) * rel_stride;
                        const bool has1 = (rc0 + 1u) < d_rel;
                        const bool has2 = (rc0 + 2u) < d_rel;
                        const bool has3 = (rc0 + 3u) < d_rel;
                        #pragma unroll
                        for (ushort r = 0u; r < Runs; ++r) {
                            if (run_full[r]) {
                                const ulong dlo = ulong(run_dlo[r]);
                                float4 acc_v = r0 * float4(*reinterpret_cast<device const packed_float4*>(rp0 + dlo));
                                if (has1) acc_v = fma(r1, float4(*reinterpret_cast<device const packed_float4*>(rp1 + dlo)), acc_v);
                                if (has2) acc_v = fma(r2, float4(*reinterpret_cast<device const packed_float4*>(rp2 + dlo)), acc_v);
                                if (has3) acc_v = fma(r3, float4(*reinterpret_cast<device const packed_float4*>(rp3 + dlo)), acc_v);
                                logits[r * 4u + 0u] += acc_v.w;
                                logits[r * 4u + 1u] += acc_v.z;
                                logits[r * 4u + 2u] += acc_v.y;
                                logits[r * 4u + 3u] += acc_v.x;
                            } else {
                                const uint k0_idx = tile_k_base + uint(r * LanesPerRow + part) * 4u;
                                #pragma unroll
                                for (ushort j = 0u; j < 4u; ++j) {
                                    const uint key = k0_idx + uint(j);
                                    if (key >= my_k_start && key <= pos) {
                                        const uint dist = pos - key;
                                        if (dist < p.rel_extent) {
                                            float acc_r = r0.x * rp0[dist];
                                            if (has1) acc_r = fma(r1.x, rp1[dist], acc_r);
                                            if (has2) acc_r = fma(r2.x, rp2[dist], acc_r);
                                            if (has3) acc_r = fma(r3.x, rp3[dist], acc_r);
                                            logits[r * 4u + j] += acc_r;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        float tile_max = -INFINITY;
        #pragma unroll
        for (ushort r = 0u; r < Runs; ++r) {
            const uint k0_idx = tile_k_base + uint(r * LanesPerRow + part) * 4u;
            #pragma unroll
            for (ushort j = 0u; j < 4u; ++j) {
                const uint key = k0_idx + uint(j);
                const float val = (q_valid && key >= my_k_start && key <= pos)
                    ? (logits[r * 4u + j] * INK2T_LOG2E)
                    : -INFINITY;
                logits[r * 4u + j] = val;
                tile_max = max(tile_max, val);
            }
        }
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, 1));
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, 2));

        const float next_max = max(running_max, tile_max);
        const float rescale =
            (running_max == -INFINITY || next_max == -INFINITY) ? 0.0f : exp2(running_max - next_max);
        float tile_sum = 0.0f;
        float4 exp_vecs[Runs];
        #pragma unroll
        for (ushort r = 0u; r < Runs; ++r) {
            float4 exps;
            #pragma unroll
            for (ushort j = 0u; j < 4u; ++j) {
                const float lv = logits[r * 4u + j];
                const float e = (lv == -INFINITY || next_max == -INFINITY) ? 0.0f : exp2(lv - next_max);
                exps[j] = e;
                tile_sum += e;
            }
            exp_vecs[r] = exps;
        }
        tile_sum += simd_shuffle_xor(tile_sum, 1);
        tile_sum += simd_shuffle_xor(tile_sum, 2);
        running_sum = running_sum * rescale + tile_sum;
        running_max = next_max;

        // For `N = 64`, `row_probs[0..15]` (`64` half = `128` bytes) occupies floats `0..31`,
        // leaving floats `32..33` free in each row's `64`-float slice for `rescale` & `running_sum`.
        #pragma unroll
        for (ushort r = 0u; r < Runs; ++r) {
            row_probs[r * LanesPerRow + part] = half4(exp_vecs[r]);
        }
        if (part == 0u) {
            score_storage[uint(row) * uint(N) + 32u] = rescale;
            score_storage[uint(row) * uint(N) + 33u] = running_sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (ushort i = 0; i < running.get_capacity(); ++i) {
            if (!running.is_valid_element(i)) {
                continue;
            }
            auto idx = running.get_multidimensional_index(i);
            running[i] *= score_storage[uint(idx[1]) * uint(N) + 32u];
        }
        pv.run(p0, v0, running);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const bool has_gate = (p.flags & INK2T_ATTN_FLAG_GATE) != 0u;
    const bool out_f16 = (p.flags & INK2T_ATTN_FLAG_OUT_F16) != 0u;
    device half* out_h = reinterpret_cast<device half*>(out);
    #pragma unroll
    for (ushort i = 0; i < running.get_capacity(); ++i) {
        if (!running.is_valid_element(i)) {
            continue;
        }
        auto idx = running.get_multidimensional_index(i);
        const uint row_i = uint(idx[1]);
        if (row_i >= active_rows) {
            continue;
        }
        const uint q_sub_i = row_i / m_q;
        const uint qi_i = query_start + (row_i - q_sub_i * m_q);
        if (qi_i >= p.num_queries) {
            continue;
        }
        const uint h_i = kvh * n_rep + q_sub_i;
        const uint d_i = uint(idx[0]);
        const float denom = score_storage[row_i * uint(N) + 33u];
        const float inv_denom = (denom > 0.0f && isfinite(denom)) ? (1.0f / denom) : 0.0f;
        float val = running[i] * inv_denom;
        const ulong out_idx = ulong(qi_i) * q_dim + ulong(h_i) * ulong(D) + ulong(d_i);
        if (has_gate) {
            val *= nn_tensor_sigmoid(attn_gate[out_idx]);
        }
        if (out_f16) {
            out_h[out_idx] = half(clamp(val, -65504.0f, 65504.0f));
        } else {
            out[out_idx] = val;
        }
    }

    // Zero-pad `[num_queries .. p.pad0)` on the final query tile when writing `FP16` directly into `x_half`.
    if (out_f16 && (query_start + m_q >= p.num_queries) && (p.pad0 > p.num_queries)) {
        const uint vec4s_per_kvh = n_rep * 32u; // <= 128 threads
        if (tid < vec4s_per_kvh) {
            const uint h_z = kvh * n_rep + (tid >> 5u);
            const ulong col_off = ulong(h_z) * ulong(D) + ulong((tid & 31u) * 4u);
            for (uint z_qi = p.num_queries; z_qi < p.pad0; ++z_qi) {
                *reinterpret_cast<device half4*>(out_h + ulong(z_qi) * q_dim + col_off) = half4(0.0h);
            }
        }
    }
}

kernel void attn_relpos_paged_tensor_gqa2_hd128(device const float* q [[buffer(0)]],
                                                device const uchar* pool [[buffer(1)]],
                                                device const uint* page_table [[buffer(2)]],
                                                device const float* r_queries [[buffer(3)]],
                                                device const float* rel_proj [[buffer(4)]],
                                                device const float* q_scale [[buffer(5)]],
                                                device const float* r_scale [[buffer(6)]],
                                                device const float* sinks [[buffer(7)]],
                                                device const float* attn_gate [[buffer(8)]],
                                                device float* out [[buffer(9)]],
                                                constant RelPosTensorPagedAttnParams& pp [[buffer(10)]],
                                                uint2 group [[threadgroup_position_in_grid]],
                                                uint tid [[thread_index_in_threadgroup]]) {
    alignas(16) threadgroup half q_tile[32u * 128u];
    alignas(16) threadgroup half kv_tile[64u * 128u];
    alignas(16) threadgroup float score_storage[32u * 64u];
    RelPosTensorPagedFmtAttnParams fmt_pp;
    fmt_pp.base = pp.base;
    fmt_pp.slot_bytes = pp.slot_bytes;
    fmt_pp.k_offset = pp.k_offset;
    fmt_pp.k_scale_offset = 0u;
    fmt_pp.v_offset = pp.v_offset;
    fmt_pp.v_scale_offset = 0u;
    fmt_pp.page_size = pp.page_size;
    fmt_pp.max_pages = pp.max_pages;
    attn_relpos_paged_tensor_gqa2_hd128_impl<false>(
        q, pool, page_table, r_queries, rel_proj, q_scale, r_scale,
        sinks, attn_gate, out, fmt_pp, q_tile, kv_tile, score_storage, group, tid);
}

kernel void attn_relpos_paged_tensor_gqa2_int8_hd128(device const float* q [[buffer(0)]],
                                                     device const uchar* pool [[buffer(1)]],
                                                     device const uint* page_table [[buffer(2)]],
                                                     device const float* r_queries [[buffer(3)]],
                                                     device const float* rel_proj [[buffer(4)]],
                                                     device const float* q_scale [[buffer(5)]],
                                                     device const float* r_scale [[buffer(6)]],
                                                     device const float* sinks [[buffer(7)]],
                                                     device const float* attn_gate [[buffer(8)]],
                                                     device float* out [[buffer(9)]],
                                                     constant RelPosTensorPagedFmtAttnParams& pp [[buffer(10)]],
                                                     uint2 group [[threadgroup_position_in_grid]],
                                                     uint tid [[thread_index_in_threadgroup]]) {
    alignas(16) threadgroup half q_tile[32u * 128u];
    alignas(16) threadgroup half kv_tile[64u * 128u];
    alignas(16) threadgroup float score_storage[32u * 64u];
    attn_relpos_paged_tensor_gqa2_hd128_impl<true>(
        q, pool, page_table, r_queries, rel_proj, q_scale, r_scale,
        sinks, attn_gate, out, pp, q_tile, kv_tile, score_storage, group, tid);
}

/// Apple10 Metal 4 direct-DMA `bfloat` Split-KV GQA-shared paged RelPos attention (`HD = 128`,
/// `page_size == 32`, `1 <= GQA <= 4`, `2 <= M <= 16`, `max_visible > 256`).
///
/// - Packs up to `m_q = (GQA == 1 ? 16 : (GQA == 2 ? 16 : (GQA == 3 ? 10 : 8)))` query rows ×
///   `GQA` heads (`<= 32` fused rows) into `q_tile[32 * 128]` `bfloat` (`8 KiB` TG SRAM).
/// - Streams each `32`-key BF16 page **directly from `KvPagePool` into the M5 Neural Accelerator**
///   via `mpp::tensor_ops::matmul2d` (`0 B` KV TG SRAM staging, zero BF16->FP16 software cast,
///   only `2` TG barriers per 32-key page, `14.1 KiB` total TG SRAM).
/// - Splits along whole `32`-key pages (`grid = (num_kv_heads * splits, q_blocks, 1)`), writing
///   directly to `out` when `splits == 1` or `(partial_v, partial_ml)` for `attn_relpos_bf16_kv_reduce`
///   when `splits > 1`. Optional `TREE_MODE` applies `tree_meta[qi] = uint2(depth, anc_mask)` on
///   tail pages intersecting `p.start_pos`.
template <bool TREE_MODE>
inline void attn_relpos_paged_tensor_gqa_split_hd128_impl(device const float* q,
                                                          device const uchar* pool,
                                                          device const uint* page_table,
                                                          device const float* r_queries,
                                                          device const float* rel_proj,
                                                          device const float* q_scale,
                                                          device const float* r_scale,
                                                          device const float* sinks,
                                                          device const float* attn_gate,
                                                          device float* partial_v,
                                                          device float* partial_ml,
                                                          device float* out,
                                                          device const uint2* tree_meta,
                                                          const RelPosTensorPagedAttnParams pp,
                                                          threadgroup bfloat* q_tile,
                                                          threadgroup float* score_storage,
                                                          threadgroup bfloat* probs_storage,
                                                          threadgroup float* rescale_buf,
                                                          threadgroup float* sum_buf,
                                                          uint2 group,
                                                          uint tid) {
    constexpr ushort M = 32u;
    constexpr ushort N = 32u;
    constexpr ushort D = 128u;
    constexpr ushort Simdgroups = 4u;
    constexpr ushort LanesPerRow = 4u;
    constexpr ushort Runs = N / (LanesPerRow * 4u); // 2

    const RelPosTensorAttnParams p = pp.base;
    const uint splits = max(p.pad0, 1u);
    const uint pages_per_split = max(p.pad1, 1u);
    const uint kvh = group.x / splits;
    const uint split = group.x % splits;
    if (p.num_kv_heads == 0u || p.head_dim != uint(D) || p.d_rel > 32u || pp.page_size != 32u) {
        return;
    }
    const uint n_rep = p.num_q_heads / p.num_kv_heads;
    if (n_rep == 0u || n_rep > 4u || p.num_q_heads != n_rep * p.num_kv_heads) {
        return;
    }
    const uint m_q = (n_rep <= 2u) ? 16u : ((n_rep == 3u) ? 10u : 8u);
    const uint active_rows = n_rep * m_q;
    const uint query_start = group.y * m_q;
    if (kvh >= p.num_kv_heads || query_start >= p.num_queries) {
        return;
    }

    const ushort row = ushort(tid / LanesPerRow); // 0..31
    const ushort part = ushort(tid % LanesPerRow); // 0..3
    const ushort lane_base = ushort((tid & 31u) & ~3u);
    const uint q_sub = uint(row) / m_q;
    const uint local_q = uint(row) - q_sub * m_q;
    const uint qi = query_start + local_q;
    const bool q_valid = (uint(row) < active_rows) && (qi < p.num_queries);
    const uint h = kvh * n_rep + min(q_sub, n_rep - 1u);

    const ulong q_dim = ulong(p.num_q_heads) * ulong(D);
    const ulong kv_dim = ulong(p.num_kv_heads) * ulong(D);
    const ulong kvh_off = ulong(kvh) * ulong(D);

    const uint q_hi = min(query_start + m_q, p.num_queries);
    const uint tg_k_start_raw = TREE_MODE
        ? ((p.window_size > 0u && p.start_pos + 1u > p.window_size)
               ? (p.start_pos + 1u - p.window_size)
               : 0u)
        : ((p.window_size > 0u && p.start_pos + query_start + 1u > p.window_size)
               ? (p.start_pos + query_start + 1u - p.window_size)
               : 0u);
    const uint tg_page_start = tg_k_start_raw >> 5u;
    const uint tg_k_end = p.start_pos + q_hi;
    const uint tg_page_end = (tg_k_end + 31u) >> 5u;

    const uint page_lo = tg_page_start + split * pages_per_split;
    const uint page_hi = min(tg_page_end, page_lo + pages_per_split);
    if (page_lo >= page_hi) {
        if (splits > 1u && q_valid && part == 0u) {
            const ulong slot = (ulong(qi) * ulong(p.num_q_heads) + ulong(h)) * ulong(splits) + ulong(split);
            partial_ml[slot * 2ul + 0ul] = -INFINITY;
            partial_ml[slot * 2ul + 1ul] = 0.0f;
        }
        return;
    }

    const uint d_q = (TREE_MODE && q_valid) ? tree_meta[qi].x : qi;
    const uint anc_mask = (TREE_MODE && q_valid) ? tree_meta[qi].y : 0xFFFFFFFFu;
    const uint pos = p.start_pos + d_q;
    const uint my_k_end = pos + 1u;
    const uint my_k_start = (p.window_size > 0u && my_k_end > p.window_size)
        ? (my_k_end - p.window_size)
        : 0u;

    float tau = 1.0f;
    if (q_valid && (p.flags & INK2T_ATTN_FLAG_LOG_SCALE) != 0u) {
        const float ratio = float(pos + 1u) / float(p.log_n_floor);
        tau = 1.0f + p.log_alpha * precise::log(max(1.0f, ratio));
    }

    {
        float4 qv[8];
        float q_sq = 0.0f;
        if (q_valid) {
            device const float4* qrow4 =
                reinterpret_cast<device const float4*>(q + ulong(qi) * q_dim + ulong(h) * ulong(D));
            device const float4* qsc4 =
                reinterpret_cast<device const float4*>(q_scale + ulong(h) * ulong(D));
            const bool has_q_scale = (p.flags & INK2T_ATTN_FLAG_Q_SCALE) != 0u;
            #pragma unroll
            for (uint u = 0u; u < 8u; ++u) {
                const uint v_i = u * 4u + uint(part);
                float4 val = qrow4[v_i];
                if (has_q_scale) {
                    val *= qsc4[v_i];
                }
                qv[u] = val;
                q_sq = fma(val.x, val.x, fma(val.y, val.y, fma(val.z, val.z, fma(val.w, val.w, q_sq))));
            }
        } else {
            #pragma unroll
            for (uint u = 0u; u < 8u; ++u) {
                qv[u] = float4(0.0f);
            }
        }
        q_sq += simd_shuffle_xor(q_sq, 1);
        q_sq += simd_shuffle_xor(q_sq, 2);
        float q_fac = tau * INK2T_INV_SQRT_HD;
        if ((p.flags & INK2T_ATTN_FLAG_Q_CLIP) != 0u) {
            q_fac *= min(1.0f, p.qk_clip_threshold / (sqrt(q_sq) + 1.0e-6f));
        }
        threadgroup bfloat4* q_dst4 = reinterpret_cast<threadgroup bfloat4*>(q_tile + uint(row) * uint(D));
        #pragma unroll
        for (uint u = 0u; u < 8u; ++u) {
            const uint v_i = u * 4u + uint(part);
            q_dst4[v_i] = q_valid ? bfloat4(qv[u] * q_fac) : bfloat4(0.0bf);
        }
    }

    const bool has_rel = ((p.flags & INK2T_ATTN_FLAG_REL_POS) != 0u) && (p.d_rel > 0u);
    const uint d_rel = p.d_rel;
    float r_loc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (has_rel) {
        float r_sq = 0.0f;
        if (q_valid) {
            const ulong r_dim = ulong(p.num_q_heads) * ulong(d_rel);
            device const float* rrow = r_queries + ulong(qi) * r_dim + ulong(h) * ulong(d_rel);
            device const float* rsc_row = r_scale + ulong(h) * ulong(d_rel);
            const bool has_r_scale = (p.flags & INK2T_ATTN_FLAG_REL_SCALE) != 0u;
            #pragma unroll
            for (uint u = 0u; u < 8u; ++u) {
                const uint rc = u * 4u + uint(part);
                if (rc < d_rel) {
                    float rv = rrow[rc];
                    if (has_r_scale) {
                        rv *= rsc_row[rc];
                    }
                    r_loc[u] = rv;
                    r_sq = fma(rv, rv, r_sq);
                }
            }
        }
        r_sq += simd_shuffle_xor(r_sq, 1);
        r_sq += simd_shuffle_xor(r_sq, 2);
        float r_fac = tau;
        if ((p.flags & INK2T_ATTN_FLAG_REL_CLIP) != 0u) {
            r_fac *= min(1.0f, p.rel_clip_threshold / (sqrt(r_sq) + 1.0e-6f));
        }
        #pragma unroll
        for (uint u = 0u; u < 8u; ++u) {
            r_loc[u] *= r_fac;
        }
    }

    const uint rel_u_end = (d_rel + 3u) >> 2u;
    const bool rel_mul4 = has_rel && ((d_rel & 3u) == 0u);
    float4 r_q4[8];
    if (rel_mul4) {
        #pragma unroll
        for (uint u = 0u; u < 8u; ++u) {
            if (u >= rel_u_end) {
                break;
            }
            const float ru = r_loc[u];
            r_q4[u] = float4(
                simd_shuffle(ru, lane_base + 0u),
                simd_shuffle(ru, lane_base + 1u),
                simd_shuffle(ru, lane_base + 2u),
                simd_shuffle(ru, lane_base + 3u));
        }
    }
    const uint rel_k_min = (p.start_pos > p.rel_extent) ? (p.start_pos - p.rel_extent) : 0u;

    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto qk_desc = matmul2d_descriptor(
        int(M), int(N), int(D), false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto pv_desc = matmul2d_descriptor(
        int(M), int(D), int(N), false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroups<Simdgroups>> qk;
    matmul2d<pv_desc, execution_simdgroups<Simdgroups>> pv;

    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> qt_full(
        q_tile, dextents<int32_t, 2>(int(D), int(M)), array<int, 2>({1, int(D)}));
    auto q0 = qt_full.template slice<D, M>(0, 0);
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> st_full(
        score_storage, dextents<int32_t, 2>(int(N), int(M)), array<int, 2>({1, int(N)}));
    auto s0 = st_full.template slice<N, M>(0, 0);
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> pt_full(
        probs_storage, dextents<int32_t, 2>(int(N), int(M)), array<int, 2>({1, int(N)}));
    auto p0 = pt_full.template slice<N, M>(0, 0);

    const int kv_stride_elems = int(kv_dim);
    device bfloat* dummy_kv = const_cast<device bfloat*>(reinterpret_cast<device const bfloat*>(pool));
    auto k_dummy_t = tensor(dummy_kv, dextents<int32_t, 2>(int(D), int(N)), array<int, 2>({1, kv_stride_elems}));
    auto k_dummy0 = k_dummy_t.template slice<D, N>(0, 0);
    auto v_dummy_t = tensor(dummy_kv, dextents<int32_t, 2>(int(D), int(N)), array<int, 2>({1, kv_stride_elems}));
    auto v_dummy0 = v_dummy_t.template slice<D, N>(0, 0);

    auto scores = qk.template get_destination_cooperative_tensor<decltype(q0), decltype(k_dummy0), float>();
    auto running = pv.template get_destination_cooperative_tensor<decltype(p0), decltype(v_dummy0), float>();
    #pragma unroll
    for (ushort i = 0; i < running.get_capacity(); ++i) {
        if (running.is_valid_element(i)) {
            running[i] = 0.0f;
        }
    }

    const bool has_sinks = (p.flags & INK2T_ATTN_FLAG_SINKS) != 0u;
    float running_max = (splits == 1u && q_valid && has_sinks)
        ? (sinks[ulong(qi) * ulong(p.num_q_heads) + ulong(h)] * INK2T_LOG2E)
        : -INFINITY;
    float running_sum = (splits == 1u && q_valid && has_sinks) ? 1.0f : 0.0f;
    if (part == 0u) {
        sum_buf[row] = running_sum;
    }

    const ulong rel_stride = ulong(p.rel_extent);
    threadgroup const float4* row_scores =
        reinterpret_cast<threadgroup const float4*>(score_storage + uint(row) * uint(N));
    threadgroup bfloat4* row_probs =
        reinterpret_cast<threadgroup bfloat4*>(probs_storage + uint(row) * uint(N));

    for (uint pg = page_lo; pg < page_hi; ++pg) {
        const uint tile_k_base = pg << 5u;
        const uint phys = page_table[pg];
        const ulong slot_base = ulong(phys) * pp.slot_bytes;
        const ulong head_off = kvh_off * 2ul;
        device bfloat* k_ptr = const_cast<device bfloat*>(
            reinterpret_cast<device const bfloat*>(pool + slot_base + ulong(pp.k_offset) + head_off));
        device bfloat* v_ptr = const_cast<device bfloat*>(
            reinterpret_cast<device const bfloat*>(pool + slot_base + ulong(pp.v_offset) + head_off));

        auto kt0 = tensor(k_ptr, dextents<int32_t, 2>(int(D), int(N)), array<int, 2>({1, kv_stride_elems}));
        auto k0 = kt0.template slice<D, N>(0, 0);
        qk.run(q0, k0, scores);
        scores.store(s0);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float logits[Runs * 4u];
        #pragma unroll
        for (ushort r = 0u; r < Runs; ++r) {
            const ushort run = r * LanesPerRow + part;
            const float4 sc = row_scores[run];
            logits[r * 4u + 0u] = sc.x;
            logits[r * 4u + 1u] = sc.y;
            logits[r * 4u + 2u] = sc.z;
            logits[r * 4u + 3u] = sc.w;
        }

        const uint safe_tile_end = TREE_MODE ? min(p.start_pos, tg_k_end) : min(my_k_end, tg_k_end);
        const bool all_in_window = q_valid && (tile_k_base >= my_k_start) && (tile_k_base + uint(N) <= safe_tile_end);

        if (has_rel && (tile_k_base + uint(N) > rel_k_min)) {
            const bool tile_all_rel = rel_mul4 && all_in_window && ((pos - tile_k_base) < p.rel_extent);
            if (tile_all_rel) {
                const ulong base_dlo = ulong(pos - (tile_k_base + uint(part) * 4u + 3u));
                #pragma unroll
                for (uint u = 0u; u < 8u; ++u) {
                    if (u >= rel_u_end) {
                        break;
                    }
                    const uint rc0 = u * 4u;
                    const float4 rq = r_q4[u];
                    device const float* rp0 = rel_proj + ulong(rc0 + 0u) * rel_stride;
                    device const float* rp1 = rel_proj + ulong(rc0 + 1u) * rel_stride;
                    device const float* rp2 = rel_proj + ulong(rc0 + 2u) * rel_stride;
                    device const float* rp3 = rel_proj + ulong(rc0 + 3u) * rel_stride;
                    #pragma unroll
                    for (ushort r = 0u; r < Runs; ++r) {
                        const ulong dlo = base_dlo - ulong(r * 16u);
                        float4 acc_v = rq.x * float4(*reinterpret_cast<device const packed_float4*>(rp0 + dlo));
                        acc_v = fma(rq.y, float4(*reinterpret_cast<device const packed_float4*>(rp1 + dlo)), acc_v);
                        acc_v = fma(rq.z, float4(*reinterpret_cast<device const packed_float4*>(rp2 + dlo)), acc_v);
                        acc_v = fma(rq.w, float4(*reinterpret_cast<device const packed_float4*>(rp3 + dlo)), acc_v);
                        logits[r * 4u + 0u] += acc_v.w;
                        logits[r * 4u + 1u] += acc_v.z;
                        logits[r * 4u + 2u] += acc_v.y;
                        logits[r * 4u + 3u] += acc_v.x;
                    }
                }
            } else {
                #pragma unroll
                for (uint u = 0u; u < 8u; ++u) {
                    if (u >= rel_u_end) {
                        break;
                    }
                    const uint rc0 = u * 4u;
                    const float ru = r_loc[u];
                    const float r0 = simd_shuffle(ru, lane_base + 0u);
                    const float r1 = simd_shuffle(ru, lane_base + 1u);
                    const float r2 = simd_shuffle(ru, lane_base + 2u);
                    const float r3 = simd_shuffle(ru, lane_base + 3u);
                    if (q_valid) {
                        device const float* rp0 = rel_proj + ulong(rc0 + 0u) * rel_stride;
                        device const float* rp1 = rel_proj + ulong(rc0 + 1u) * rel_stride;
                        device const float* rp2 = rel_proj + ulong(rc0 + 2u) * rel_stride;
                        device const float* rp3 = rel_proj + ulong(rc0 + 3u) * rel_stride;
                        const bool has1 = (rc0 + 1u) < d_rel;
                        const bool has2 = (rc0 + 2u) < d_rel;
                        const bool has3 = (rc0 + 3u) < d_rel;
                        #pragma unroll
                        for (ushort r = 0u; r < Runs; ++r) {
                            const uint k0_idx = tile_k_base + uint(r * LanesPerRow + part) * 4u;
                            #pragma unroll
                            for (ushort j = 0u; j < 4u; ++j) {
                                const uint key = k0_idx + uint(j);
                                bool key_ok = false;
                                uint dist = 0u;
                                if (key < tg_k_end) {
                                    if (!TREE_MODE || key < p.start_pos) {
                                        if (key >= my_k_start && key <= pos) {
                                            key_ok = true;
                                            dist = pos - key;
                                        }
                                    } else {
                                        const uint tj = key - p.start_pos;
                                        if (tj < p.num_queries && ((anc_mask >> tj) & 1u) != 0u) {
                                            const uint k_log = p.start_pos + tree_meta[tj].x;
                                            if (k_log >= my_k_start && k_log <= pos) {
                                                key_ok = true;
                                                dist = pos - k_log;
                                            }
                                        }
                                    }
                                }
                                if (key_ok && dist < p.rel_extent) {
                                    float acc_r = r0 * rp0[dist];
                                    if (has1) acc_r = fma(r1, rp1[dist], acc_r);
                                    if (has2) acc_r = fma(r2, rp2[dist], acc_r);
                                    if (has3) acc_r = fma(r3, rp3[dist], acc_r);
                                    logits[r * 4u + j] += acc_r;
                                }
                            }
                        }
                    }
                }
            }
        }

        float tile_max = -INFINITY;
        if (all_in_window) {
            #pragma unroll
            for (ushort r = 0u; r < Runs; ++r) {
                #pragma unroll
                for (ushort j = 0u; j < 4u; ++j) {
                    const float val = logits[r * 4u + j] * INK2T_LOG2E;
                    logits[r * 4u + j] = val;
                    tile_max = max(tile_max, val);
                }
            }
        } else {
            #pragma unroll
            for (ushort r = 0u; r < Runs; ++r) {
                const uint k0_idx = tile_k_base + uint(r * LanesPerRow + part) * 4u;
                #pragma unroll
                for (ushort j = 0u; j < 4u; ++j) {
                    const uint key = k0_idx + uint(j);
                    bool key_ok = false;
                    if (q_valid && key < tg_k_end) {
                        if (!TREE_MODE || key < p.start_pos) {
                            key_ok = (key >= my_k_start && key <= pos);
                        } else {
                            const uint tj = key - p.start_pos;
                            if (tj < p.num_queries && ((anc_mask >> tj) & 1u) != 0u) {
                                const uint k_log = p.start_pos + tree_meta[tj].x;
                                key_ok = (k_log >= my_k_start && k_log <= pos);
                            }
                        }
                    }
                    const float val = key_ok ? (logits[r * 4u + j] * INK2T_LOG2E) : -INFINITY;
                    logits[r * 4u + j] = val;
                    tile_max = max(tile_max, val);
                }
            }
        }
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, 1));
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, 2));

        const float next_max = max(running_max, tile_max);
        const float rescale =
            (running_max == -INFINITY || next_max == -INFINITY) ? 0.0f : exp2(running_max - next_max);
        float tile_sum = 0.0f;
        #pragma unroll
        for (ushort r = 0u; r < Runs; ++r) {
            float4 exps;
            #pragma unroll
            for (ushort j = 0u; j < 4u; ++j) {
                const float lv = logits[r * 4u + j];
                const float e = (lv == -INFINITY || next_max == -INFINITY) ? 0.0f : exp2(lv - next_max);
                exps[j] = e;
                tile_sum += e;
            }
            row_probs[r * LanesPerRow + part] = bfloat4(exps);
        }
        tile_sum += simd_shuffle_xor(tile_sum, 1);
        tile_sum += simd_shuffle_xor(tile_sum, 2);
        running_sum = running_sum * rescale + tile_sum;
        running_max = next_max;

        if (part == 0u) {
            rescale_buf[row] = rescale;
            sum_buf[row] = running_sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (ushort i = 0; i < running.get_capacity(); ++i) {
            if (!running.is_valid_element(i)) {
                continue;
            }
            auto idx = running.get_multidimensional_index(i);
            running[i] *= rescale_buf[uint(idx[1])];
        }
        auto vt0 = tensor(v_ptr, dextents<int32_t, 2>(int(D), int(N)), array<int, 2>({1, kv_stride_elems}));
        auto v0 = vt0.template slice<D, N>(0, 0);
        pv.run(p0, v0, running);
    }

    if (splits > 1u) {
        #pragma unroll
        for (ushort i = 0; i < running.get_capacity(); ++i) {
            if (!running.is_valid_element(i)) {
                continue;
            }
            auto idx = running.get_multidimensional_index(i);
            const uint row_i = uint(idx[1]);
            if (row_i >= active_rows) {
                continue;
            }
            const uint q_sub_i = row_i / m_q;
            const uint qi_i = query_start + (row_i - q_sub_i * m_q);
            if (qi_i >= p.num_queries) {
                continue;
            }
            const uint h_i = kvh * n_rep + q_sub_i;
            const uint d_i = uint(idx[0]);
            const ulong slot = (ulong(qi_i) * ulong(p.num_q_heads) + ulong(h_i)) * ulong(splits) + ulong(split);
            partial_v[slot * ulong(D) + ulong(d_i)] = running[i];
        }
        if (q_valid && part == 0u) {
            const ulong slot = (ulong(qi) * ulong(p.num_q_heads) + ulong(h)) * ulong(splits) + ulong(split);
            partial_ml[slot * 2ul + 0ul] = running_max;
            partial_ml[slot * 2ul + 1ul] = running_sum;
        }
        return;
    }

    const bool has_gate = (p.flags & INK2T_ATTN_FLAG_GATE) != 0u;
    #pragma unroll
    for (ushort i = 0; i < running.get_capacity(); ++i) {
        if (!running.is_valid_element(i)) {
            continue;
        }
        auto idx = running.get_multidimensional_index(i);
        const uint row_i = uint(idx[1]);
        if (row_i >= active_rows) {
            continue;
        }
        const uint q_sub_i = row_i / m_q;
        const uint qi_i = query_start + (row_i - q_sub_i * m_q);
        if (qi_i >= p.num_queries) {
            continue;
        }
        const uint h_i = kvh * n_rep + q_sub_i;
        const uint d_i = uint(idx[0]);
        const float denom = sum_buf[row_i];
        const float inv_denom = (denom > 0.0f && isfinite(denom)) ? (1.0f / denom) : 0.0f;
        float val = running[i] * inv_denom;
        const ulong out_idx = ulong(qi_i) * q_dim + ulong(h_i) * ulong(D) + ulong(d_i);
        if (has_gate) {
            val *= nn_tensor_sigmoid(attn_gate[out_idx]);
        }
        out[out_idx] = val;
    }
}

kernel void attn_relpos_paged_tensor_gqa_split_hd128(device const float* q [[buffer(0)]],
                                                     device const uchar* pool [[buffer(1)]],
                                                     device const uint* page_table [[buffer(2)]],
                                                     device const float* r_queries [[buffer(3)]],
                                                     device const float* rel_proj [[buffer(4)]],
                                                     device const float* q_scale [[buffer(5)]],
                                                     device const float* r_scale [[buffer(6)]],
                                                     device const float* sinks [[buffer(7)]],
                                                     device const float* attn_gate [[buffer(8)]],
                                                     device float* partial_v [[buffer(9)]],
                                                     device float* partial_ml [[buffer(10)]],
                                                     device float* out [[buffer(11)]],
                                                     constant RelPosTensorPagedAttnParams& pp [[buffer(12)]],
                                                     uint2 group [[threadgroup_position_in_grid]],
                                                     uint tid [[thread_index_in_threadgroup]]) {
    alignas(16) threadgroup bfloat q_tile[32u * 128u];
    alignas(16) threadgroup float score_storage[32u * 32u];
    alignas(16) threadgroup bfloat probs_storage[32u * 32u];
    threadgroup float rescale_buf[32u];
    threadgroup float sum_buf[32u];
    attn_relpos_paged_tensor_gqa_split_hd128_impl<false>(
        q, pool, page_table, r_queries, rel_proj, q_scale, r_scale, sinks, attn_gate,
        partial_v, partial_ml, out, nullptr, pp, q_tile, score_storage, probs_storage,
        rescale_buf, sum_buf, group, tid);
}

kernel void attn_relpos_paged_tree_tensor_gqa_split_hd128(device const float* q [[buffer(0)]],
                                                          device const uchar* pool [[buffer(1)]],
                                                          device const uint* page_table [[buffer(2)]],
                                                          device const float* r_queries [[buffer(3)]],
                                                          device const float* rel_proj [[buffer(4)]],
                                                          device const float* q_scale [[buffer(5)]],
                                                          device const float* r_scale [[buffer(6)]],
                                                          device const float* sinks [[buffer(7)]],
                                                          device const float* attn_gate [[buffer(8)]],
                                                          device float* partial_v [[buffer(9)]],
                                                          device float* partial_ml [[buffer(10)]],
                                                          device float* out [[buffer(11)]],
                                                          device const uint2* tree_meta [[buffer(12)]],
                                                          constant RelPosTensorPagedAttnParams& pp [[buffer(13)]],
                                                          uint2 group [[threadgroup_position_in_grid]],
                                                          uint tid [[thread_index_in_threadgroup]]) {
    alignas(16) threadgroup bfloat q_tile[32u * 128u];
    alignas(16) threadgroup float score_storage[32u * 32u];
    alignas(16) threadgroup bfloat probs_storage[32u * 32u];
    threadgroup float rescale_buf[32u];
    threadgroup float sum_buf[32u];
    attn_relpos_paged_tensor_gqa_split_hd128_impl<true>(
        q, pool, page_table, r_queries, rel_proj, q_scale, r_scale, sinks, attn_gate,
        partial_v, partial_ml, out, tree_meta, pp, q_tile, score_storage, probs_storage,
        rescale_buf, sum_buf, group, tid);
}

inline uint relpos_gqa_tile_queries(uint n_rep) {
    return (n_rep == 2u) ? 32u : ((n_rep == 3u) ? 21u : 16u);
}

/// Pre-scale, L2-clip, and pack `[M_Q, GQA, 128]` query heads per `(kvh, q_tile)` into
/// contiguous `device half* q_packed[((kvh * num_q_tiles + q_tile) * 64 + row) * 128]`
/// so `attn_relpos_paged_tensor_gqa_{hd128,int8_hd128}` streams `Q` directly from device memory
/// (`0 B` `q_tile` TG SRAM) and fits full `M = 64, N = 64` in `32.0 KiB` TG SRAM across
/// `GQA in {2, 3, 4}` (`M_Q = 32, 21, 16` -> `64, 63, 64` active rows out of `64`).
kernel void relpos_prep_q_gqa_f16(device const float* q [[buffer(0)]],
                                  device const float* q_scale [[buffer(1)]],
                                  device half* q_packed [[buffer(2)]],
                                  constant RelPosTensorAttnParams& p [[buffer(3)]],
                                  uint2 group [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint M = 64u;
    constexpr uint D = 128u;
    if (p.num_kv_heads == 0u || p.head_dim != D) {
        return;
    }
    const uint n_rep = p.num_q_heads / p.num_kv_heads;
    if (n_rep < 2u || n_rep > 4u || p.num_q_heads != n_rep * p.num_kv_heads) {
        return;
    }
    const uint m_q = relpos_gqa_tile_queries(n_rep);
    const uint active_rows = n_rep * m_q;
    const uint num_q_tiles = (p.num_queries + m_q - 1u) / m_q;
    const uint kvh = group.x;
    const uint qt_idx = group.y;
    const uint query_start = qt_idx * m_q;
    if (kvh >= p.num_kv_heads || qt_idx >= num_q_tiles) {
        return;
    }

    const uint row = tid >> 2u; // 0..63
    const uint part = tid & 3u; // 0..3
    const uint q_sub = row / m_q;
    const uint local_q = row - q_sub * m_q;
    const uint qi = query_start + local_q;
    const bool q_valid = (row < active_rows) && (qi < p.num_queries);
    const uint h = kvh * n_rep + min(q_sub, n_rep - 1u);

    float4 qv[8];
    float q_sq = 0.0f;
    if (q_valid) {
        const ulong q_dim = ulong(p.num_q_heads) * ulong(D);
        device const float4* qrow4 =
            reinterpret_cast<device const float4*>(q + ulong(qi) * q_dim + ulong(h) * ulong(D));
        device const float4* qsc4 =
            reinterpret_cast<device const float4*>(q_scale + ulong(h) * ulong(D));
        const bool has_q_scale = (p.flags & INK2T_ATTN_FLAG_Q_SCALE) != 0u;
        #pragma unroll
        for (uint u = 0u; u < 8u; ++u) {
            const uint v_i = u * 4u + part;
            float4 val = qrow4[v_i];
            if (has_q_scale) {
                val *= qsc4[v_i];
            }
            qv[u] = val;
            q_sq = fma(val.x, val.x, fma(val.y, val.y, fma(val.z, val.z, fma(val.w, val.w, q_sq))));
        }
    } else {
        #pragma unroll
        for (uint u = 0u; u < 8u; ++u) {
            qv[u] = float4(0.0f);
        }
    }
    q_sq += simd_shuffle_xor(q_sq, 1);
    q_sq += simd_shuffle_xor(q_sq, 2);

    float tau = 1.0f;
    if (q_valid && (p.flags & INK2T_ATTN_FLAG_LOG_SCALE) != 0u) {
        const uint pos = p.start_pos + qi;
        const float ratio = float(pos + 1u) / float(p.log_n_floor);
        tau = 1.0f + p.log_alpha * precise::log(max(1.0f, ratio));
    }
    float q_fac = tau * INK2T_INV_SQRT_HD;
    if ((p.flags & INK2T_ATTN_FLAG_Q_CLIP) != 0u) {
        q_fac *= min(1.0f, p.qk_clip_threshold / (sqrt(q_sq) + 1.0e-6f));
    }

    device half4* dst4 = reinterpret_cast<device half4*>(
        q_packed + (ulong(kvh * num_q_tiles + qt_idx) * ulong(M) + ulong(row)) * ulong(D));
    #pragma unroll
    for (uint u = 0u; u < 8u; ++u) {
        const uint v_i = u * 4u + part;
        dst4[v_i] = q_valid
            ? half4(clamp(qv[u] * q_fac, float4(-65504.0f), float4(65504.0f)))
            : half4(0.0h);
    }
}

template <bool IS_INT8>
inline void attn_relpos_paged_tensor_gqa_hd128_impl(device const half* q_packed,
                                                    device const uchar* pool,
                                                    device const uint* page_table,
                                                    device const float* r_queries,
                                                    device const float* rel_proj,
                                                    device const float* r_scale,
                                                    device const float* sinks,
                                                    device const float* attn_gate,
                                                    device float* out,
                                                    const RelPosTensorPagedFmtAttnParams pp,
                                                    threadgroup half* kv_tile,
                                                    threadgroup float* score_storage,
                                                    threadgroup half* prob_tile,
                                                    threadgroup half* rel_sram,
                                                    threadgroup float* row_meta,
                                                    uint2 group,
                                                    uint tid) {
    constexpr ushort M = 64u;
    constexpr ushort N = 32u;
    constexpr ushort D = 128u;
    constexpr ushort Simdgroups = 4u;
    constexpr ushort LanesPerRow = 2u;
    constexpr ushort Runs = N / (LanesPerRow * 4u); // 4

    const RelPosTensorAttnParams p = pp.base;
    if (p.num_kv_heads == 0u || p.head_dim != uint(D) || p.d_rel > 32u) {
        return;
    }
    const uint n_rep = p.num_q_heads / p.num_kv_heads;
    if (n_rep < 2u || n_rep > 4u || p.num_q_heads != n_rep * p.num_kv_heads) {
        return;
    }
    const uint m_q = relpos_gqa_tile_queries(n_rep);
    const uint active_rows = n_rep * m_q;
    const uint num_q_tiles = (p.num_queries + m_q - 1u) / m_q;
    const uint kvh = group.x;
    if (kvh >= p.num_kv_heads || group.y >= num_q_tiles) {
        return;
    }
    // Longest-Processing-Time-First (LPT) scheduling: launch deepest causal query tiles first.
    const uint qt_idx = (num_q_tiles - 1u) - group.y;
    const uint query_start = qt_idx * m_q;
    if (query_start >= p.num_queries) {
        return;
    }

    const ushort row = ushort(tid / LanesPerRow); // 0..63
    const ushort part = ushort(tid % LanesPerRow); // 0..1
    const ushort lane_base = ushort((tid & 31u) & ~1u);
    const uint q_sub = uint(row) / m_q;
    const uint local_q = uint(row) - q_sub * m_q;
    const uint qi = query_start + local_q;
    const bool q_valid = (uint(row) < active_rows) && (qi < p.num_queries);
    const uint h = kvh * n_rep + min(q_sub, n_rep - 1u);

    const ulong q_dim = ulong(p.num_q_heads) * ulong(D);
    const ulong kv_dim = ulong(p.num_kv_heads) * ulong(D);
    const ulong kvh_off = ulong(kvh) * ulong(D);

    const uint q_hi = min(query_start + m_q, p.num_queries);
    const uint pos_first = p.start_pos + query_start;
    const uint pos_last = p.start_pos + (q_hi - 1u);
    const uint tg_k_start = (p.window_size > 0u && pos_first + 1u > p.window_size)
        ? (pos_first + 1u - p.window_size)
        : 0u;
    const uint tg_k_end = pos_last + 1u;
    const uint last_k_start = (p.window_size > 0u && pos_last + 1u > p.window_size)
        ? (pos_last + 1u - p.window_size)
        : 0u;

    const uint pos = p.start_pos + qi;
    const uint my_k_end = pos + 1u;
    const uint my_k_start = (p.window_size > 0u && my_k_end > p.window_size)
        ? (my_k_end - p.window_size)
        : 0u;

    float tau = 1.0f;
    if (q_valid && (p.flags & INK2T_ATTN_FLAG_LOG_SCALE) != 0u) {
        const float ratio = float(pos + 1u) / float(p.log_n_floor);
        tau = 1.0f + p.log_alpha * precise::log(max(1.0f, ratio));
    }

    const bool has_rel = ((p.flags & INK2T_ATTN_FLAG_REL_POS) != 0u) && (p.d_rel > 0u);
    const uint d_rel = p.d_rel;
    float2 r_loc[8] = {
        float2(0.0f), float2(0.0f), float2(0.0f), float2(0.0f),
        float2(0.0f), float2(0.0f), float2(0.0f), float2(0.0f)};
    if (has_rel) {
        float r_sq = 0.0f;
        if (q_valid) {
            const ulong r_dim = ulong(p.num_q_heads) * ulong(d_rel);
            device const float* rrow = r_queries + ulong(qi) * r_dim + ulong(h) * ulong(d_rel);
            device const float* rsc_row = r_scale + ulong(h) * ulong(d_rel);
            const bool has_r_scale = (p.flags & INK2T_ATTN_FLAG_REL_SCALE) != 0u;
            #pragma unroll
            for (uint u = 0u; u < 8u; ++u) {
                const uint rc0 = u * 4u + uint(part) * 2u;
                float r0 = 0.0f;
                float r1 = 0.0f;
                if (rc0 < d_rel) {
                    r0 = rrow[rc0];
                    if (has_r_scale) {
                        r0 *= rsc_row[rc0];
                    }
                    r_sq = fma(r0, r0, r_sq);
                }
                if (rc0 + 1u < d_rel) {
                    r1 = rrow[rc0 + 1u];
                    if (has_r_scale) {
                        r1 *= rsc_row[rc0 + 1u];
                    }
                    r_sq = fma(r1, r1, r_sq);
                }
                r_loc[u] = float2(r0, r1);
            }
        }
        r_sq += simd_shuffle_xor(r_sq, 1);
        float r_fac = tau;
        if ((p.flags & INK2T_ATTN_FLAG_REL_CLIP) != 0u) {
            r_fac *= min(1.0f, p.rel_clip_threshold / (sqrt(r_sq) + 1.0e-6f));
        }
        #pragma unroll
        for (uint u = 0u; u < 8u; ++u) {
            r_loc[u] *= r_fac;
        }
    }

    device half* q_tile_dev = const_cast<device half*>(q_packed)
        + ulong(kvh * num_q_tiles + qt_idx) * ulong(uint(M) * uint(D));
    auto qt = tensor(q_tile_dev, dextents<int32_t, 2>((int)D, (int)M), array<int, 2>({1, (int)D}));
    auto q0 = qt.template slice<D, M>(0, 0);
    auto kt = tensor(kv_tile, dextents<int32_t, 2>((int)D, (int)N), array<int, 2>({1, (int)D}));
    auto k0 = kt.template slice<D, N>(0, 0);
    auto st = tensor(score_storage, dextents<int32_t, 2>((int)N, (int)M), array<int, 2>({1, (int)N}));
    auto s0 = st.template slice<N, M>(0, 0);

    auto pt = tensor(prob_tile, dextents<int32_t, 2>((int)N, (int)M), array<int, 2>({1, (int)N}));
    auto p0 = pt.template slice<N, M>(0, 0);
    auto vt = tensor(kv_tile, dextents<int32_t, 2>((int)D, (int)N), array<int, 2>({1, (int)D}));
    auto v0 = vt.template slice<D, N>(0, 0);

    auto k_dev_type = tensor(
        static_cast<device bfloat*>(nullptr),
        dextents<int32_t, 2>((int)D, (int)N),
        array<int, 2>({1, (int)kv_dim}));
    auto v0_dev_type = k_dev_type.template slice<D, N>(0, 0);

    constexpr auto qk_desc = matmul2d_descriptor(M, N, D, false, true, false);
    matmul2d<qk_desc, execution_simdgroups<Simdgroups>> qk;

    constexpr auto pv_desc = matmul2d_descriptor(
        M, D, N, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroups<Simdgroups>> pv;
    using RightSlice = metal::conditional_t<IS_INT8, decltype(v0), decltype(v0_dev_type)>;
    auto running = pv.template get_destination_cooperative_tensor<decltype(p0), RightSlice, float>();
    #pragma unroll
    for (ushort i = 0; i < running.get_capacity(); ++i) {
        if (running.is_valid_element(i)) {
            running[i] = 0.0f;
        }
    }

    const bool has_sinks = (p.flags & INK2T_ATTN_FLAG_SINKS) != 0u;
    float running_max = (q_valid && has_sinks)
        ? (sinks[ulong(qi) * ulong(p.num_q_heads) + ulong(h)] * INK2T_LOG2E)
        : -INFINITY;
    float running_sum = (q_valid && has_sinks) ? 1.0f : 0.0f;

    threadgroup const float4* row_scores =
        reinterpret_cast<threadgroup const float4*>(score_storage + uint(row) * uint(N));
    threadgroup half4* row_probs =
        reinterpret_cast<threadgroup half4*>(prob_tile + uint(row) * uint(N));
    // `row_meta`: `[0..63]` = rescale, `[64..127]` = running_sum.
    threadgroup float* row_rescale = row_meta;
    threadgroup float* row_denom = row_meta + 64u;
    if (part == 0u) {
        row_denom[row] = running_sum;
    }

    const ulong rel_stride = ulong(p.rel_extent);
    constexpr uint rel_row_stride = 20u;
    const uint page_size = pp.page_size;
    const uint rel_u_end = (d_rel + 3u) >> 2u;
    const uint rel_k_min = (pos_first >= p.rel_extent) ? (pos_first + 1u - p.rel_extent) : 0u;

    const uint kv_r0 = tid >> 2u; // 0..31 (4 threads/row x 8 vec4s = 128 cols)
    const uint kv_v0 = (tid & 3u) * 8u;
    const uint ld_rc = tid >> 3u; // 0..15
    const uint ld_d0 = (tid & 7u) * 8u; // 0..56 (64 dists)
    const uint aligned_k_start = (page_size == 32u) ? (tg_k_start & ~31u) : tg_k_start;

    for (uint tile_k_base = aligned_k_start; tile_k_base < tg_k_end; tile_k_base += uint(N)) {
        const uint tile_len = min(uint(N), tg_k_end - tile_k_base);
        const uint page_idx = (page_size == 32u) ? (tile_k_base >> 5u) : (tile_k_base / page_size);
        const bool page_has_rel = has_rel && (tile_k_base + tile_len > rel_k_min);
        const uint max_page_key = tile_k_base + tile_len - 1u;
        const uint min_dist = (pos_first > max_page_key) ? (pos_first - max_page_key) : 0u;

        if constexpr (!IS_INT8) {
            const ulong slot_base = (page_idx < pp.max_pages)
                ? (ulong(page_table[page_idx]) * pp.slot_bytes)
                : 0ul;
            device bfloat* k_ptr = reinterpret_cast<device bfloat*>(
                const_cast<device uchar*>(pool) + slot_base + ulong(pp.k_offset)) + kvh_off;
            auto kt_dev = tensor(k_ptr, dextents<int32_t, 2>((int)D, (int)N), array<int, 2>({1, (int)kv_dim}));
            auto k0_dev = kt_dev.template slice<D, N>(0, 0);
            auto scores = qk.template get_destination_cooperative_tensor<decltype(q0), decltype(k0_dev), float>();
            qk.run(q0, k0_dev, scores);
            scores.store(s0);
            if (page_has_rel && d_rel <= 16u) {
                #pragma unroll
                for (uint sub = 0u; sub < 2u; ++sub) {
                    const uint d_off = ld_d0 + sub * 4u;
                    const uint d_abs = min_dist + d_off;
                    float4 vals = float4(0.0f);
                    if (ld_rc < d_rel && d_abs < p.rel_extent) {
                        device const float* rp_row = rel_proj + ulong(ld_rc) * rel_stride;
                        if (d_abs + 3u < p.rel_extent) {
                            vals = float4(*reinterpret_cast<device const packed_float4*>(rp_row + d_abs));
                        } else {
                            vals.x = rp_row[d_abs];
                            vals.y = (d_abs + 1u < p.rel_extent) ? rp_row[d_abs + 1u] : 0.0f;
                            vals.z = (d_abs + 2u < p.rel_extent) ? rp_row[d_abs + 2u] : 0.0f;
                        }
                    }
                    rel_sram[(d_off + 0u) * rel_row_stride + ld_rc] = half(vals.x);
                    rel_sram[(d_off + 1u) * rel_row_stride + ld_rc] = half(vals.y);
                    rel_sram[(d_off + 2u) * rel_row_stride + ld_rc] = half(vals.z);
                    rel_sram[(d_off + 3u) * rel_row_stride + ld_rc] = half(vals.w);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            const uint kv_r = kv_r0;
            const uint kp = tile_k_base + kv_r;
            const uint p_idx = (page_size == 32u) ? page_idx : (kp / page_size);
            const uint in_page = (page_size == 32u) ? kv_r : (kp % page_size);
            const bool kv_ok = (kv_r < tile_len) && (kp >= tg_k_start) && (p_idx < pp.max_pages);
            const ulong slot_base = kv_ok ? (ulong(page_table[p_idx]) * pp.slot_bytes) : 0ul;
            threadgroup half4* dst4 =
                reinterpret_cast<threadgroup half4*>(&kv_tile[kv_r * uint(D) + kv_v0 * 4u]);
            if (kv_ok) {
                const ulong sc_idx = ulong(in_page * p.num_kv_heads + kvh) * 4ul;
                const float k_qsc = *reinterpret_cast<device const float*>(
                    pool + slot_base + ulong(pp.k_scale_offset) + sc_idx);
                const ulong byte_off =
                    slot_base + ulong(pp.k_offset) + (ulong(in_page) * kv_dim + kvh_off);
                device const char4* k4 =
                    reinterpret_cast<device const char4*>(pool + byte_off) + kv_v0;
                #pragma unroll
                for (uint u = 0u; u < 8u; ++u) {
                    float4 fv = float4(k4[u]) * k_qsc;
                    dst4[u] = half4(clamp(fv, float4(-65504.0f), float4(65504.0f)));
                }
            } else {
                #pragma unroll
                for (uint u = 0u; u < 8u; ++u) {
                    dst4[u] = half4(0.0h);
                }
            }
            if (page_has_rel && d_rel <= 16u) {
                #pragma unroll
                for (uint sub = 0u; sub < 2u; ++sub) {
                    const uint d_off = ld_d0 + sub * 4u;
                    const uint d_abs = min_dist + d_off;
                    float4 vals = float4(0.0f);
                    if (ld_rc < d_rel && d_abs < p.rel_extent) {
                        device const float* rp_row = rel_proj + ulong(ld_rc) * rel_stride;
                        if (d_abs + 3u < p.rel_extent) {
                            vals = float4(*reinterpret_cast<device const packed_float4*>(rp_row + d_abs));
                        } else {
                            vals.x = rp_row[d_abs];
                            vals.y = (d_abs + 1u < p.rel_extent) ? rp_row[d_abs + 1u] : 0.0f;
                            vals.z = (d_abs + 2u < p.rel_extent) ? rp_row[d_abs + 2u] : 0.0f;
                        }
                    }
                    rel_sram[(d_off + 0u) * rel_row_stride + ld_rc] = half(vals.x);
                    rel_sram[(d_off + 1u) * rel_row_stride + ld_rc] = half(vals.y);
                    rel_sram[(d_off + 2u) * rel_row_stride + ld_rc] = half(vals.z);
                    rel_sram[(d_off + 3u) * rel_row_stride + ld_rc] = half(vals.w);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            auto scores = qk.template get_destination_cooperative_tensor<decltype(q0), decltype(k0), float>();
            qk.run(q0, k0, scores);
            scores.store(s0);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (kv_ok) {
                const ulong sc_idx = ulong(in_page * p.num_kv_heads + kvh) * 4ul;
                const float v_qsc = *reinterpret_cast<device const float*>(
                    pool + slot_base + ulong(pp.v_scale_offset) + sc_idx);
                const ulong byte_off =
                    slot_base + ulong(pp.v_offset) + (ulong(in_page) * kv_dim + kvh_off);
                device const char4* v4 =
                    reinterpret_cast<device const char4*>(pool + byte_off) + kv_v0;
                #pragma unroll
                for (uint u = 0u; u < 8u; ++u) {
                    float4 fv = float4(v4[u]) * v_qsc;
                    dst4[u] = half4(clamp(fv, float4(-65504.0f), float4(65504.0f)));
                }
            } else {
                #pragma unroll
                for (uint u = 0u; u < 8u; ++u) {
                    dst4[u] = half4(0.0h);
                }
            }
        }

        float logits[Runs * 4u];
        #pragma unroll
        for (ushort r = 0u; r < Runs; ++r) {
            const ushort run = r * LanesPerRow + part;
            const float4 sc = row_scores[run];
            logits[r * 4u + 0u] = sc.x;
            logits[r * 4u + 1u] = sc.y;
            logits[r * 4u + 2u] = sc.z;
            logits[r * 4u + 3u] = sc.w;
        }

        const bool whole_page = (tile_len == uint(N))
            && (tile_k_base >= last_k_start)
            && (tile_k_base + uint(N) <= pos_first + 1u);

        if (page_has_rel && q_valid) {
            const bool all_in_rel = whole_page && ((pos_last - tile_k_base) < p.rel_extent);
            if (d_rel == 16u && all_in_rel) {
                const float4 rq0 = float4(
                    simd_shuffle(r_loc[0].x, lane_base),
                    simd_shuffle(r_loc[0].y, lane_base),
                    simd_shuffle(r_loc[0].x, lane_base + 1u),
                    simd_shuffle(r_loc[0].y, lane_base + 1u));
                const float4 rq1 = float4(
                    simd_shuffle(r_loc[1].x, lane_base),
                    simd_shuffle(r_loc[1].y, lane_base),
                    simd_shuffle(r_loc[1].x, lane_base + 1u),
                    simd_shuffle(r_loc[1].y, lane_base + 1u));
                const float4 rq2 = float4(
                    simd_shuffle(r_loc[2].x, lane_base),
                    simd_shuffle(r_loc[2].y, lane_base),
                    simd_shuffle(r_loc[2].x, lane_base + 1u),
                    simd_shuffle(r_loc[2].y, lane_base + 1u));
                const float4 rq3 = float4(
                    simd_shuffle(r_loc[3].x, lane_base),
                    simd_shuffle(r_loc[3].y, lane_base),
                    simd_shuffle(r_loc[3].x, lane_base + 1u),
                    simd_shuffle(r_loc[3].y, lane_base + 1u));
                #pragma unroll
                for (ushort r = 0u; r < Runs; ++r) {
                    const uint k0_idx = tile_k_base + uint(r * LanesPerRow + part) * 4u;
                    #pragma unroll
                    for (ushort j = 0u; j < 4u; ++j) {
                        const uint local_d = (pos - (k0_idx + uint(j))) - min_dist;
                        threadgroup const half4* b4 =
                            reinterpret_cast<threadgroup const half4*>(rel_sram + local_d * rel_row_stride);
                        logits[r * 4u + j] += dot(rq0, float4(b4[0])) + dot(rq1, float4(b4[1]))
                            + dot(rq2, float4(b4[2])) + dot(rq3, float4(b4[3]));
                    }
                }
            } else if (d_rel <= 16u) {
                #pragma unroll
                for (uint u = 0u; u < 4u; ++u) {
                    if (u >= rel_u_end) {
                        break;
                    }
                    const float2 ru = r_loc[u];
                    const float4 rq = float4(
                        simd_shuffle(ru.x, lane_base),
                        simd_shuffle(ru.y, lane_base),
                        simd_shuffle(ru.x, lane_base + 1u),
                        simd_shuffle(ru.y, lane_base + 1u));
                    #pragma unroll
                    for (ushort r = 0u; r < Runs; ++r) {
                        const uint k0_idx = tile_k_base + uint(r * LanesPerRow + part) * 4u;
                        #pragma unroll
                        for (ushort j = 0u; j < 4u; ++j) {
                            const uint key = k0_idx + uint(j);
                            if (key >= my_k_start && key <= pos) {
                                const uint dist = pos - key;
                                if (dist < p.rel_extent) {
                                    threadgroup const half4* b4 =
                                        reinterpret_cast<threadgroup const half4*>(rel_sram + (dist - min_dist) * rel_row_stride);
                                    logits[r * 4u + j] += dot(rq, float4(b4[u]));
                                }
                            }
                        }
                    }
                }
            } else {
                #pragma unroll
                for (uint u = 0u; u < 8u; ++u) {
                    if (u >= rel_u_end) {
                        break;
                    }
                    const uint rc0 = u * 4u;
                    const float2 ru = r_loc[u];
                    const float rx = simd_shuffle(ru.x, lane_base);
                    const float ry = simd_shuffle(ru.y, lane_base);
                    const float rz = simd_shuffle(ru.x, lane_base + 1u);
                    const float rw = simd_shuffle(ru.y, lane_base + 1u);
                    device const float* rp0 = rel_proj + ulong(rc0 + 0u) * rel_stride;
                    device const float* rp1 = rel_proj + ulong(rc0 + 1u) * rel_stride;
                    device const float* rp2 = rel_proj + ulong(rc0 + 2u) * rel_stride;
                    device const float* rp3 = rel_proj + ulong(rc0 + 3u) * rel_stride;
                    const bool has1 = (rc0 + 1u) < d_rel;
                    const bool has2 = (rc0 + 2u) < d_rel;
                    const bool has3 = (rc0 + 3u) < d_rel;
                    #pragma unroll
                    for (ushort r = 0u; r < Runs; ++r) {
                        const uint k0_idx = tile_k_base + uint(r * LanesPerRow + part) * 4u;
                        #pragma unroll
                        for (ushort j = 0u; j < 4u; ++j) {
                            const uint key = k0_idx + uint(j);
                            if (key >= my_k_start && key <= pos) {
                                const uint dist = pos - key;
                                if (dist < p.rel_extent) {
                                    float acc_r = rx * rp0[dist];
                                    if (has1) acc_r = fma(ry, rp1[dist], acc_r);
                                    if (has2) acc_r = fma(rz, rp2[dist], acc_r);
                                    if (has3) acc_r = fma(rw, rp3[dist], acc_r);
                                    logits[r * 4u + j] += acc_r;
                                }
                            }
                        }
                    }
                }
            }
        }

        float tile_max = -INFINITY;
        if (whole_page) {
            if (q_valid) {
                #pragma unroll
                for (ushort i = 0u; i < Runs * 4u; ++i) {
                    const float val = logits[i] * INK2T_LOG2E;
                    logits[i] = val;
                    tile_max = max(tile_max, val);
                }
            } else {
                #pragma unroll
                for (ushort i = 0u; i < Runs * 4u; ++i) {
                    logits[i] = -INFINITY;
                }
            }
        } else {
            #pragma unroll
            for (ushort r = 0u; r < Runs; ++r) {
                const uint k0_idx = tile_k_base + uint(r * LanesPerRow + part) * 4u;
                #pragma unroll
                for (ushort j = 0u; j < 4u; ++j) {
                    const uint key = k0_idx + uint(j);
                    const float val = (q_valid && key >= my_k_start && key <= pos)
                        ? (logits[r * 4u + j] * INK2T_LOG2E)
                        : -INFINITY;
                    logits[r * 4u + j] = val;
                    tile_max = max(tile_max, val);
                }
            }
        }
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, 1));

        const float prev_max = running_max;
        const float next_max = max(prev_max, tile_max);
        const float rescale = (prev_max == -INFINITY || next_max == -INFINITY)
            ? 0.0f
            : ((next_max == prev_max) ? 1.0f : exp2(prev_max - next_max));
        float tile_sum = 0.0f;
        float4 exp_vecs[Runs];
        #pragma unroll
        for (ushort r = 0u; r < Runs; ++r) {
            float4 exps;
            #pragma unroll
            for (ushort j = 0u; j < 4u; ++j) {
                const float lv = logits[r * 4u + j];
                const float e = (lv == -INFINITY || next_max == -INFINITY) ? 0.0f : exp2(lv - next_max);
                exps[j] = e;
                tile_sum += e;
            }
            exp_vecs[r] = exps;
        }
        tile_sum += simd_shuffle_xor(tile_sum, 1);
        running_sum = running_sum * rescale + tile_sum;
        running_max = next_max;

        #pragma unroll
        for (ushort r = 0u; r < Runs; ++r) {
            row_probs[r * LanesPerRow + part] = half4(exp_vecs[r]);
        }
        if (part == 0u) {
            row_rescale[row] = rescale;
            row_denom[row] = running_sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (ushort i = 0; i < running.get_capacity(); ++i) {
            if (!running.is_valid_element(i)) {
                continue;
            }
            auto idx = running.get_multidimensional_index(i);
            running[i] *= row_rescale[uint(idx[1])];
        }
        if constexpr (!IS_INT8) {
            const ulong slot_base = (page_idx < pp.max_pages)
                ? (ulong(page_table[page_idx]) * pp.slot_bytes)
                : 0ul;
            device bfloat* v_ptr = reinterpret_cast<device bfloat*>(
                const_cast<device uchar*>(pool) + slot_base + ulong(pp.v_offset)) + kvh_off;
            auto vt_dev = tensor(v_ptr, dextents<int32_t, 2>((int)D, (int)N), array<int, 2>({1, (int)kv_dim}));
            auto v0_dev = vt_dev.template slice<D, N>(0, 0);
            pv.run(p0, v0_dev, running);
        } else {
            pv.run(p0, v0, running);
            if (tile_k_base + uint(N) < tg_k_end) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    const bool has_gate = (p.flags & INK2T_ATTN_FLAG_GATE) != 0u;
    const bool out_f16 = (p.flags & INK2T_ATTN_FLAG_OUT_F16) != 0u;
    device half* out_h = reinterpret_cast<device half*>(out);
    #pragma unroll
    for (ushort i = 0; i < running.get_capacity(); ++i) {
        if (!running.is_valid_element(i)) {
            continue;
        }
        auto idx = running.get_multidimensional_index(i);
        const uint row_i = uint(idx[1]);
        if (row_i >= active_rows) {
            continue;
        }
        const uint q_sub_i = row_i / m_q;
        const uint qi_i = query_start + (row_i - q_sub_i * m_q);
        if (qi_i >= p.num_queries) {
            continue;
        }
        const uint h_i = kvh * n_rep + q_sub_i;
        const uint d_i = uint(idx[0]);
        const float denom = row_denom[row_i];
        const float inv_denom = (denom > 0.0f && isfinite(denom)) ? (1.0f / denom) : 0.0f;
        float val = running[i] * inv_denom;
        const ulong out_idx = ulong(qi_i) * q_dim + ulong(h_i) * ulong(D) + ulong(d_i);
        if (has_gate) {
            val *= nn_tensor_sigmoid(attn_gate[out_idx]);
        }
        if (out_f16) {
            out_h[out_idx] = half(clamp(val, -65504.0f, 65504.0f));
        } else {
            out[out_idx] = val;
        }
    }

    if (out_f16 && (query_start + m_q >= p.num_queries) && (p.pad0 > p.num_queries)) {
        const uint vec4s_per_kvh = n_rep * 32u;
        for (uint v = tid; v < vec4s_per_kvh; v += 128u) {
            const uint h_z = kvh * n_rep + (v >> 5u);
            const ulong col_off = ulong(h_z) * ulong(D) + ulong((v & 31u) * 4u);
            for (uint z_qi = p.num_queries; z_qi < p.pad0; ++z_qi) {
                *reinterpret_cast<device half4*>(out_h + ulong(z_qi) * q_dim + col_off) = half4(0.0h);
            }
        }
    }
}

kernel void attn_relpos_paged_tensor_gqa_hd128(device const half* q_packed [[buffer(0)]],
                                               device const uchar* pool [[buffer(1)]],
                                               device const uint* page_table [[buffer(2)]],
                                               device const float* r_queries [[buffer(3)]],
                                               device const float* rel_proj [[buffer(4)]],
                                               device const float* r_scale [[buffer(5)]],
                                               device const float* sinks [[buffer(6)]],
                                               device const float* attn_gate [[buffer(7)]],
                                               device float* out [[buffer(8)]],
                                               constant RelPosTensorPagedAttnParams& pp [[buffer(9)]],
                                               uint2 group [[threadgroup_position_in_grid]],
                                               uint tid [[thread_index_in_threadgroup]]) {
    // Total TG SRAM: 8,192 + 4,096 + 2,560 + 512 = 15,360 B (<= 16 KiB -> 2 TGs / 8 SGs per core!).
    alignas(16) threadgroup float score_storage[64u * 32u];
    alignas(16) threadgroup half prob_tile[64u * 32u];
    alignas(16) threadgroup half rel_sram[64u * 20u];
    alignas(16) threadgroup float row_meta[128u];
    RelPosTensorPagedFmtAttnParams fmt_pp;
    fmt_pp.base = pp.base;
    fmt_pp.slot_bytes = pp.slot_bytes;
    fmt_pp.k_offset = pp.k_offset;
    fmt_pp.k_scale_offset = 0u;
    fmt_pp.v_offset = pp.v_offset;
    fmt_pp.v_scale_offset = 0u;
    fmt_pp.page_size = pp.page_size;
    fmt_pp.max_pages = pp.max_pages;
    attn_relpos_paged_tensor_gqa_hd128_impl<false>(
        q_packed, pool, page_table, r_queries, rel_proj, r_scale,
        sinks, attn_gate, out, fmt_pp, prob_tile, score_storage, prob_tile, rel_sram, row_meta, group, tid);
}

kernel void attn_relpos_paged_tensor_gqa_int8_hd128(device const half* q_packed [[buffer(0)]],
                                                    device const uchar* pool [[buffer(1)]],
                                                    device const uint* page_table [[buffer(2)]],
                                                    device const float* r_queries [[buffer(3)]],
                                                    device const float* rel_proj [[buffer(4)]],
                                                    device const float* r_scale [[buffer(5)]],
                                                    device const float* sinks [[buffer(6)]],
                                                    device const float* attn_gate [[buffer(7)]],
                                                    device float* out [[buffer(8)]],
                                                    constant RelPosTensorPagedFmtAttnParams& pp [[buffer(9)]],
                                                    uint2 group [[threadgroup_position_in_grid]],
                                                    uint tid [[thread_index_in_threadgroup]]) {
    alignas(16) threadgroup half kv_tile[32u * 128u];
    alignas(16) threadgroup float score_storage[64u * 32u];
    alignas(16) threadgroup half prob_tile[64u * 32u];
    alignas(16) threadgroup half rel_sram[64u * 20u];
    alignas(16) threadgroup float row_meta[128u];
    attn_relpos_paged_tensor_gqa_hd128_impl<true>(
        q_packed, pool, page_table, r_queries, rel_proj, r_scale,
        sinks, attn_gate, out, pp, kv_tile, score_storage, prob_tile, rel_sram, row_meta, group, tid);
}
