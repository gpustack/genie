// The GPU side of a dense FFN split with the ANE.
//
// The ANE multiplies int8 weights and activations after a block-diagonal
// Hadamard rotation v -> diag(sign) H v / sqrt(n) of blocks of n values:
// orthogonal, it keeps the dot products of rows it rotates alike, and spreads
// their outliers before the per-token and per-row int8 scales. The weights
// arrive in Genie's affine 4-bit group-64 form — a packed U32 row whose word
// j/8 holds value j in nibble j%8 from the least significant bit, and one
// BF16 scale and bias per group of 64 — and leave as int8 rows under one
// shared scale each, which the first block copies into the ANE's scale
// surface. The activations leave `ane_ffn_rotate` scaled per token.
//
// The reference for every kernel here is `crates/models/ane/src/stage_ref.rs`;
// the device tests compare against it with a tolerance that names fp16.

#include <metal_stdlib>

using namespace metal;

// The magnitude every int8 value is quantized against, and the divisor the
// ANE dequantizes it by. Equal, so a scale and its dequantization cancel.
constant constexpr int kAneInt8Peak = 127;
constant constexpr int kAneInt8Unit = 127;
// The least magnitude a scale is taken against, so an all-zero row divides
// by the floor and every scale stays inside fp16.
constant constexpr float kAnePeakFloor = 0x1p-9f;
// One rotation block of the hidden inputs and of the weight rows over them.
constant constexpr uint kAneInputBlock = 128;
// One rotation block of the intermediate rows: four input blocks.
constant constexpr uint kAneIntermediateBlock = 512;
// The threadgroups of the rotate and the staging kernels hold four simdgroups.
constant constexpr uint kAneSimdgroups = 4;
constant constexpr uint kAneWeightRows = 4;
// The most blocks one simdgroup rotates: the hidden size a rotate threadgroup
// covers is 512 * this.
constant constexpr uint kAneRotateBlocks = 16;
// The pack and join tile: 32 x 32 values, 32 x 8 threads.
constant constexpr uint kAneTile = 32;
constant constexpr uint kAneTileRows = 8;

inline float ane_bf16_to_f32(ushort bits) {
    return as_type<float>(uint(bits) << 16);
}

// One block of K * 128 values held four values per lane in each 128 (value
// k * 128 + lane * 4 + e): two butterfly stages in registers and five across
// the simdgroup within each 128, then log2(K) in registers across them.
template <uint K>
inline void ane_ffn_rotate_block(thread float (&value)[K][4], uint lane, device const float *sign) {
    for (uint k = 0; k < K; ++k) {
        thread float (&v)[4] = value[k];
        for (uint half_span = 1; half_span < 4; half_span <<= 1)
            for (uint e = 0; e < 4; ++e)
                if (!(e & half_span)) {
                    const float a = v[e], b = v[e + half_span];
                    v[e] = a + b;
                    v[e + half_span] = a - b;
                }
        for (uint mask = 1; mask < 32; mask <<= 1)
            for (uint e = 0; e < 4; ++e) {
                const float other = simd_shuffle_xor(v[e], mask);
                v[e] = (lane & mask) ? other - v[e] : v[e] + other;
            }
    }
    for (uint half_span = 1; half_span < K; half_span <<= 1)
        for (uint k = 0; k < K; ++k)
            if (!(k & half_span))
                for (uint e = 0; e < 4; ++e) {
                    const float a = value[k][e], b = value[k + half_span][e];
                    value[k][e] = a + b;
                    value[k + half_span][e] = a - b;
                }
    const float norm = rsqrt(float(K * kAneInputBlock));
    for (uint k = 0; k < K; ++k)
        for (uint e = 0; e < 4; ++e)
            value[k][e] *= sign[k * kAneInputBlock + lane * 4 + e] * norm;
}

struct AneFfnRotateParams {
    uint hidden;
};

// One threadgroup per token, each simdgroup rotating at most
// kAneRotateBlocks of its input blocks: the rotated row scaled to
// +-kAneInt8Peak, and the scale back times the ANE's unit.
kernel void ane_ffn_rotate(device const float *input [[buffer(0)]],
                           device const float *sign [[buffer(1)]],
                           device half *rotated [[buffer(2)]],
                           device half *token_scale [[buffer(3)]],
                           constant AneFfnRotateParams &params [[buffer(4)]],
                           uint row [[threadgroup_position_in_grid]],
                           uint simd_group [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint simd_groups [[simdgroups_per_threadgroup]]) {
    threadgroup float peaks[kAneSimdgroups];
    const uint blocks = params.hidden / kAneInputBlock / simd_groups;
    float value[kAneRotateBlocks][1][4];
    float peak = 0.0f;
    for (uint block = 0; block < blocks; ++block) {
        const uint origin = row * params.hidden + (simd_group * blocks + block) * kAneInputBlock + lane * 4;
        for (uint e = 0; e < 4; ++e) value[block][0][e] = input[origin + e];
        ane_ffn_rotate_block<1>(value[block], lane, sign);
        for (uint e = 0; e < 4; ++e) peak = max(peak, fabs(value[block][0][e]));
    }
    peak = simd_max(peak);
    if (lane == 0) peaks[simd_group] = peak;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    peak = 0.0f;
    for (uint group = 0; group < kAneSimdgroups; ++group) peak = max(peak, peaks[group]);
    const float scale = max(peak, kAnePeakFloor) / float(kAneInt8Peak), inverse = 1.0f / scale;
    for (uint block = 0; block < blocks; ++block) {
        const uint origin = row * params.hidden + (simd_group * blocks + block) * kAneInputBlock + lane * 4;
        for (uint e = 0; e < 4; ++e) rotated[origin + e] = half(value[block][0][e] * inverse);
    }
    if (simd_group == 0 && lane == 0) token_scale[row] = half(scale * float(kAneInt8Unit));
}

struct AneFfnPackParams {
    uint hidden;
    uint channel;
    uint stride; // bytes
};

// kAneTile x kAneTile tiles of rows x channels, kAneTile x kAneTileRows
// threads: the rotated rows go out channel-major in int8, the layout the
// ANE's input surfaces declare.
kernel void ane_ffn_pack(device const half *rotated [[buffer(0)]],
                         device char *packed [[buffer(1)]],
                         constant AneFfnPackParams &params [[buffer(2)]],
                         uint2 tile [[threadgroup_position_in_grid]],
                         uint2 position [[thread_position_in_threadgroup]]) {
    threadgroup half staged[kAneTile][kAneTile + 1];
    const uint row = tile.x * kAneTile, channel = tile.y * kAneTile;
    for (uint j = position.y; j < kAneTile; j += kAneTileRows)
        staged[j][position.x] = rotated[(row + j) * params.hidden + params.channel + channel + position.x];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = position.y; j < kAneTile; j += kAneTileRows)
        packed[(channel + j) * params.stride + row + position.x] =
            char(clamp(rint(float(staged[position.x][j])), -float(kAneInt8Peak), float(kAneInt8Peak)));
}

// The four values of `row` at inputs [input, input + 4) of an affine 4-bit
// group-64 weight: nibble j%8 of word j/8, restored as q * scale + bias, one
// BF16 pair per group of 64.
inline void ane_ffn_q4_values(thread float (&value)[4], device const uint *packed,
                              device const ushort *scales, device const ushort *biases,
                              uint words_per_row, uint groups_per_row, uint row, uint input) {
    for (uint e = 0; e < 4; ++e) {
        const uint j = input + e;
        const uint word = packed[row * words_per_row + (j >> 3)];
        const uint nibble = (word >> ((j & 7) * 4)) & 0xFu;
        const uint group = j >> 6;
        const float scale = ane_bf16_to_f32(scales[row * groups_per_row + group]);
        const float bias = ane_bf16_to_f32(biases[row * groups_per_row + group]);
        value[e] = fma(float(nibble), scale, bias);
    }
}

struct AneFfnStageParams {
    uint words_per_row;   // the packed tensor's full row width, in words
    uint groups_per_row;  // the scales' full row width, in groups of 64
    uint row;             // the source row (output channel) the surface holds
    uint input;           // the source column the surface segment starts at
    uint width;           // the segment's inputs
    uint stride;          // the int8 surface's row stride, in bytes
    uint scale_stride;    // the scale surface's row stride, in elements
    uint rows;            // the surface's rows (the ANE's channels)
};

// One simdgroup per weight row, kAneWeightRows rows x one rotation block of
// K * 128 inputs per threadgroup: the int8 rows under their shared scale,
// which the first block also copies into the ANE's scale surface.
template <uint K>
inline void ane_ffn_weight_rows(device const uint *packed, device const ushort *scales,
                                device const ushort *biases, device const half *row_scale,
                                device char *output, device half *scale_out, device const float *sign,
                                constant AneFfnStageParams &params, uint2 tile, uint simd_group,
                                uint lane) {
    const uint row = tile.x * kAneWeightRows + simd_group, block = tile.y * K * kAneInputBlock;
    // The weight reads at `source`, the packed tensor's own row; the scale
    // slice is the lane's own, one value per surface row, indexed from zero.
    const uint source = params.row + row;
    float value[K][4];
    for (uint k = 0; k < K; ++k)
        ane_ffn_q4_values(value[k], packed, scales, biases, params.words_per_row, params.groups_per_row,
                          source, params.input + block + k * kAneInputBlock + lane * 4);
    ane_ffn_rotate_block<K>(value, lane, sign);
    const float inverse = float(kAneInt8Unit) / float(row_scale[row]);
    for (uint k = 0; k < K; ++k)
        *(device char4 *)(output + ulong(row) * params.stride + block + k * kAneInputBlock + lane * 4) =
            char4(clamp(rint(float4(value[k][0], value[k][1], value[k][2], value[k][3]) * inverse),
                        -float(kAneInt8Peak), float(kAneInt8Peak)));
    if (tile.y == 0 && lane == 0) scale_out[ulong(row) * params.scale_stride] = row_scale[row];
}

// Each weight row's largest value over [input, input + width) rotated in
// blocks of K * 128, as the shared scale times the ANE's unit. This runs
// once per layer at install; the stage kernels read what it writes.
template <uint K>
inline void ane_ffn_row_scales(device const uint *packed, device const ushort *scales,
                               device const ushort *biases, device half *row_scale,
                               device const float *sign, constant AneFfnStageParams &params,
                               uint tile, uint simd_group, uint lane) {
    const uint row = tile * kAneWeightRows + simd_group;
    // The scale slice is the lane's own, indexed from zero; the weight reads
    // stay at `source`.
    const uint source = params.row + row;
    float peak = 0.0f;
    for (uint block = 0; block < params.width; block += K * kAneInputBlock) {
        float value[K][4];
        for (uint k = 0; k < K; ++k)
            ane_ffn_q4_values(value[k], packed, scales, biases, params.words_per_row,
                              params.groups_per_row, source,
                              params.input + block + k * kAneInputBlock + lane * 4);
        ane_ffn_rotate_block<K>(value, lane, sign);
        for (uint k = 0; k < K; ++k)
            for (uint e = 0; e < 4; ++e) peak = max(peak, fabs(value[k][e]));
    }
    peak = simd_max(peak);
    if (lane == 0) row_scale[row] = half(max(peak, kAnePeakFloor) / float(kAneInt8Peak) * float(kAneInt8Unit));
}

template <uint K>
kernel void ane_ffn_stage_q4(device const uint *packed [[buffer(0)]],
                             device const ushort *scales [[buffer(1)]],
                             device const ushort *biases [[buffer(2)]],
                             device const half *row_scale [[buffer(3)]],
                             device char *output [[buffer(4)]],
                             device half *scale_out [[buffer(5)]],
                             device const float *sign [[buffer(6)]],
                             constant AneFfnStageParams &params [[buffer(7)]],
                             uint2 tile [[threadgroup_position_in_grid]],
                             uint simd_group [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    ane_ffn_weight_rows<K>(packed, scales, biases, row_scale, output, scale_out, sign, params, tile,
                           simd_group, lane);
}

template <uint K>
kernel void ane_ffn_row_scale_q4(device const uint *packed [[buffer(0)]],
                                 device const ushort *scales [[buffer(1)]],
                                 device const ushort *biases [[buffer(2)]],
                                 device half *row_scale [[buffer(3)]],
                                 device const float *sign [[buffer(4)]],
                                 constant AneFfnStageParams &params [[buffer(5)]],
                                 uint tile [[threadgroup_position_in_grid]],
                                 uint simd_group [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    ane_ffn_row_scales<K>(packed, scales, biases, row_scale, sign, params, tile, simd_group, lane);
}

using AneFfnStageKernel = void(device const uint *, device const ushort *, device const ushort *,
                               device const half *, device char *, device half *,
                               device const float *, constant AneFfnStageParams &, uint2, uint, uint);
using AneFfnRowScaleKernel = void(device const uint *, device const ushort *, device const ushort *,
                                  device half *, device const float *, constant AneFfnStageParams &,
                                  uint, uint, uint);
// _inputs: gate's and up's rows over the hidden inputs; _intermediate: down's
// rows over the ANE's intermediate channels.
constant constexpr uint kAneInputUnits = kAneInputBlock / kAneInputBlock;
constant constexpr uint kAneIntermediateUnits = kAneIntermediateBlock / kAneInputBlock;
template [[host_name("ane_ffn_stage_q4_inputs")]] kernel AneFfnStageKernel ane_ffn_stage_q4<kAneInputUnits>;
template [[host_name("ane_ffn_stage_q4_intermediate")]] kernel AneFfnStageKernel ane_ffn_stage_q4<kAneIntermediateUnits>;
template [[host_name("ane_ffn_row_scale_q4_inputs")]] kernel AneFfnRowScaleKernel ane_ffn_row_scale_q4<kAneInputUnits>;
template [[host_name("ane_ffn_row_scale_q4_intermediate")]] kernel AneFfnRowScaleKernel ane_ffn_row_scale_q4<kAneIntermediateUnits>;

struct AneFfnDownParams {
    uint tokens;
    uint rows_out;       // the down projection's outputs (the hidden size)
    uint cols;           // this call's inputs (a segment of the activation)
    uint col_offset;     // where the segment starts in the packed weight
    uint words_per_row;  // the packed tensor's full row width, in words
    uint groups_per_row;
    uint x_stride;       // the activation's row stride, in values
    uint out_stride;     // the output's row stride, in values
};

// out = x @ dequant(weight[:, col_offset .. col_offset + cols))^T, one lane
// per (output row, token), folding that output's whole reduction in the lane
// in group order — the shipped `q4_matmul`'s own order, so the host reference
// is a plain loop. The ANE's join adds the rest of the reduction afterwards.
kernel void ane_ffn_down_gpu(device const float *x [[buffer(0)]],
                             device const uint *packed [[buffer(1)]],
                             device const ushort *scales [[buffer(2)]],
                             device const ushort *biases [[buffer(3)]],
                             device float *out [[buffer(4)]],
                             constant AneFfnDownParams &params [[buffer(5)]],
                             uint2 position [[thread_position_in_grid]]) {
    const uint n = position.x, t = position.y;
    if (n >= params.rows_out || t >= params.tokens) return;
    float total = 0.0f;
    for (uint jj = 0; jj < params.cols; ++jj) {
        const uint j = params.col_offset + jj;
        const uint word = packed[n * params.words_per_row + (j >> 3)];
        const uint nibble = (word >> ((j & 7) * 4)) & 0xFu;
        const uint group = j >> 6;
        const float scale = ane_bf16_to_f32(scales[n * params.groups_per_row + group]);
        const float bias = ane_bf16_to_f32(biases[n * params.groups_per_row + group]);
        total = fma(x[t * params.x_stride + jj], nibble * scale + bias, total);
    }
    out[t * params.out_stride + n] = total;
}

struct AneFfnJoinParams {
    uint hidden;
    uint stride; // the partial's row stride, in elements
    uint rows;
};

// Whether `value` is an infinity or a NaN, by its exponent bits: fast math
// may fold isfinite() to true.
inline bool ane_ffn_not_finite(half value) { return (as_type<ushort>(value) & 0x7c00) == 0x7c00; }

// kAneTile x kAneTile tiles of rows x channels, kAneTile x kAneTileRows
// threads. Each row's partial values take their token's intermediate scale
// (row `hidden` of the partial) and input scale in fp32. A partial value or
// token scale of a row of the chunk that is not finite sets `status`, which
// the host reads once the command completes.
kernel void ane_ffn_join(device float *output [[buffer(0)]],
                         device const half *partial [[buffer(1)]],
                         device const half *token_scale [[buffer(2)]],
                         device atomic_uint *status [[buffer(3)]],
                         constant AneFfnJoinParams &params [[buffer(4)]],
                         uint2 tile [[threadgroup_position_in_grid]],
                         uint2 position [[thread_position_in_threadgroup]]) {
    threadgroup float staged[kAneTile][kAneTile + 1];
    threadgroup float scale[kAneTile];
    const uint row = tile.x * kAneTile, channel = tile.y * kAneTile, token = row + position.x;
    const bool chunk = token < params.rows;
    bool finite = true;
    for (uint j = position.y; j < kAneTile; j += kAneTileRows) {
        const half value = partial[(channel + j) * params.stride + token];
        finite &= !(chunk && ane_ffn_not_finite(value));
        staged[j][position.x] = float(value);
    }
    if (position.y == 0) {
        const half intermediate = partial[params.hidden * params.stride + token],
                   input = token_scale[token];
        finite &= !(chunk && (ane_ffn_not_finite(intermediate) || ane_ffn_not_finite(input)));
        scale[position.x] = float(intermediate) * float(input);
    }
    if (!finite) atomic_store_explicit(status, 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = position.y; j < kAneTile; j += kAneTileRows) {
        if (row + j >= params.rows) continue;
        const uint index = (row + j) * params.hidden + channel + position.x;
        output[index] = float(output[index]) + staged[position.x][j] * scale[j];
    }
}
