// Generic per-block float32 <-> int8 / bfloat16 recurrent state codec kernels.
//
// Quantizes contiguous float32 state tensors into block-32 int8 codes with
// per-block RNE bfloat16 scales (34 bytes per 32 elements, ~3.76x smaller than
// fp32), and widens/packs bfloat16 or float32 state blobs across layers in one
// 2D dispatch.

#include <metal_stdlib>

using namespace metal;

constant constexpr uint STATE_CODEC_THREAD_VALUES = 16u;

struct StateCodecParams {
    ulong state_layer_bytes;
    ulong codes_layer_bytes;
    ulong scales_offset;
    uint threads_per_layer;
    uint padding;
};

// Bitwise magnitude orders finite floats monotonically and places Inf
// (0x7f800000) and NaN (> 0x7f800000) above all finite values even under
// Metal fast-math.
inline uint state_codec_magnitude(float value) {
    return as_type<uint>(value) & 0x7fffffffu;
}

// IEEE-754 f32 -> RNE bfloat16 bit pattern (matching host f32_to_bf16).
inline ushort state_codec_f32_to_bf16_bits(float value) {
    uint bits = as_type<uint>(value);
    if ((bits & 0x7F800000u) == 0x7F800000u) {
        return ushort((bits >> 16) | uint((bits & 0x007FFFFFu) != 0u));
    }
    uint rounding = 0x7FFFu + ((bits >> 16) & 1u);
    return ushort((bits + rounding) >> 16);
}

inline float state_codec_bf16_bits_to_f32(ushort bits) {
    return as_type<float>(uint(bits) << 16);
}

inline ushort state_codec_scale_bits(uint amax) {
    if (amax >= 0x7F800000u) {
        return 0x7FC0u;
    }
    return state_codec_f32_to_bf16_bits(as_type<float>(amax) * (1.0f / 127.0f));
}

inline char state_codec_quantize_elem(float value, float scale) {
    return scale > 0.0f
        ? char(clamp(precise::rint(precise::divide(value, scale)), -127.0f, 127.0f))
        : char(0);
}

// Quantize float32 state into block-32 int8 codes + bfloat16 scales.
// Two adjacent threads in the same simdgroup (16 values/thread) share one
// 32-value block via simd_shuffle_xor(amax, 1).
kernel void state_codec_quantize_f32_to_i8_b32(
    device const float* state [[buffer(0)]],
    device char* codes [[buffer(1)]],
    constant StateCodecParams& p [[buffer(2)]],
    uint2 position [[thread_position_in_grid]]) {
    uint index = position.x;
    uint layer = position.y;
    if (index >= p.threads_per_layer) {
        return;
    }

    device const float* values = reinterpret_cast<device const float*>(
        reinterpret_cast<device const char*>(state) + ulong(layer) * p.state_layer_bytes) +
        ulong(index) * STATE_CODEC_THREAD_VALUES;

    // Two-pass read avoids holding 16 values in registers across the shuffle.
    uint amax = 0u;
    for (uint i = 0u; i < STATE_CODEC_THREAD_VALUES; i += 4u) {
        float4 four = *reinterpret_cast<device const float4*>(values + i);
        amax = max(
            amax,
            max(
                max(state_codec_magnitude(four.x), state_codec_magnitude(four.y)),
                max(state_codec_magnitude(four.z), state_codec_magnitude(four.w))));
    }
    amax = max(amax, simd_shuffle_xor(amax, 1u));

    ushort scale_bits = state_codec_scale_bits(amax);
    float scale = state_codec_bf16_bits_to_f32(scale_bits);

    device char* layer_codes = codes + ulong(layer) * p.codes_layer_bytes;
    device char4* out =
        reinterpret_cast<device char4*>(layer_codes + ulong(index) * STATE_CODEC_THREAD_VALUES);
    for (uint i = 0u; i < STATE_CODEC_THREAD_VALUES; i += 4u) {
        float4 four = *reinterpret_cast<device const float4*>(values + i);
        out[i / 4u] = char4(
            state_codec_quantize_elem(four.x, scale),
            state_codec_quantize_elem(four.y, scale),
            state_codec_quantize_elem(four.z, scale),
            state_codec_quantize_elem(four.w, scale));
    }
    if ((index & 1u) == 0u) {
        reinterpret_cast<device ushort*>(layer_codes + p.scales_offset)[index >> 1u] = scale_bits;
    }
}

// Dequantize block-32 int8 codes + bfloat16 scales back into float32 state.
kernel void state_codec_dequantize_i8_to_f32_b32(
    device const char* codes [[buffer(0)]],
    device float* state [[buffer(1)]],
    constant StateCodecParams& p [[buffer(2)]],
    uint2 position [[thread_position_in_grid]]) {
    uint index = position.x;
    uint layer = position.y;
    if (index >= p.threads_per_layer) {
        return;
    }

    device const char* layer_codes = codes + ulong(layer) * p.codes_layer_bytes;
    ushort scale_bits =
        reinterpret_cast<device const ushort*>(layer_codes + p.scales_offset)[index >> 1u];
    float scale = state_codec_bf16_bits_to_f32(scale_bits);

    device const char4* in =
        reinterpret_cast<device const char4*>(layer_codes + ulong(index) * STATE_CODEC_THREAD_VALUES);
    device float* values = reinterpret_cast<device float*>(
        reinterpret_cast<device char*>(state) + ulong(layer) * p.state_layer_bytes) +
        ulong(index) * STATE_CODEC_THREAD_VALUES;

    for (uint i = 0u; i < STATE_CODEC_THREAD_VALUES; i += 4u) {
        char4 c = in[i / 4u];
        *reinterpret_cast<device float4*>(values + i) = float4(c) * scale;
    }
}

// Encode float32 state into RNE bfloat16 (4 elements per thread).
// `p.scales_offset` carries the element count per layer.
kernel void state_codec_encode_f32_to_bf16(
    device const float* state [[buffer(0)]],
    device ushort* encoded [[buffer(1)]],
    constant StateCodecParams& p [[buffer(2)]],
    uint2 position [[thread_position_in_grid]]) {
    uint index = position.x;
    uint layer = position.y;
    if (index >= p.threads_per_layer) {
        return;
    }

    uint elements = uint(p.scales_offset);
    uint base = index * 4u;
    device const float* src = reinterpret_cast<device const float*>(
        reinterpret_cast<device const char*>(state) + ulong(layer) * p.state_layer_bytes);
    device ushort* dst = reinterpret_cast<device ushort*>(
        reinterpret_cast<device char*>(encoded) + ulong(layer) * p.codes_layer_bytes);

    if (base + 4u <= elements) {
        float4 v = *reinterpret_cast<device const float4*>(src + base);
        *reinterpret_cast<device ushort4*>(dst + base) = ushort4(
            state_codec_f32_to_bf16_bits(v.x),
            state_codec_f32_to_bf16_bits(v.y),
            state_codec_f32_to_bf16_bits(v.z),
            state_codec_f32_to_bf16_bits(v.w));
    } else {
        for (uint i = base; i < elements && i < base + 4u; ++i) {
            dst[i] = state_codec_f32_to_bf16_bits(src[i]);
        }
    }
}

// Decode RNE bfloat16 state back into float32 (4 elements per thread).
// `p.scales_offset` carries the element count per layer.
kernel void state_codec_decode_bf16_to_f32(
    device const ushort* encoded [[buffer(0)]],
    device float* state [[buffer(1)]],
    constant StateCodecParams& p [[buffer(2)]],
    uint2 position [[thread_position_in_grid]]) {
    uint index = position.x;
    uint layer = position.y;
    if (index >= p.threads_per_layer) {
        return;
    }

    uint elements = uint(p.scales_offset);
    uint base = index * 4u;
    device const ushort* src = reinterpret_cast<device const ushort*>(
        reinterpret_cast<device const char*>(encoded) + ulong(layer) * p.codes_layer_bytes);
    device float* dst = reinterpret_cast<device float*>(
        reinterpret_cast<device char*>(state) + ulong(layer) * p.state_layer_bytes);

    if (base + 4u <= elements) {
        ushort4 b = *reinterpret_cast<device const ushort4*>(src + base);
        *reinterpret_cast<device float4*>(dst + base) = float4(
            state_codec_bf16_bits_to_f32(b.x),
            state_codec_bf16_bits_to_f32(b.y),
            state_codec_bf16_bits_to_f32(b.z),
            state_codec_bf16_bits_to_f32(b.w));
    } else {
        for (uint i = base; i < elements && i < base + 4u; ++i) {
            dst[i] = state_codec_bf16_bits_to_f32(src[i]);
        }
    }
}

// Copy float32 state layers across strided buffers (4 elements per thread).
// `p.scales_offset` carries the element count per layer.
kernel void state_codec_copy_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant StateCodecParams& p [[buffer(2)]],
    uint2 position [[thread_position_in_grid]]) {
    uint index = position.x;
    uint layer = position.y;
    if (index >= p.threads_per_layer) {
        return;
    }

    uint elements = uint(p.scales_offset);
    uint base = index * 4u;
    device const float* in = reinterpret_cast<device const float*>(
        reinterpret_cast<device const char*>(src) + ulong(layer) * p.state_layer_bytes);
    device float* out = reinterpret_cast<device float*>(
        reinterpret_cast<device char*>(dst) + ulong(layer) * p.codes_layer_bytes);

    if (base + 4u <= elements) {
        *reinterpret_cast<device float4*>(out + base) =
            *reinterpret_cast<device const float4*>(in + base);
    } else {
        for (uint i = base; i < elements && i < base + 4u; ++i) {
            out[i] = in[i];
        }
    }
}
