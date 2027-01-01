#include <metal_stdlib>

using namespace metal;

// Shape-generic FP32 operators for encoder-decoder audio models. The host
// owns tensor shapes and dispatch geometry; these kernels only implement the
// operator arithmetic and indexing.

constant uint AUDIO_ADD = 0u;
constant uint AUDIO_SUBTRACT = 1u;
constant uint AUDIO_MULTIPLY = 2u;
constant uint AUDIO_SCALE_COLUMNS = 3u;
constant uint AUDIO_ADD_BIAS = 4u;
constant uint AUDIO_RESIDUAL_SCALE = 5u;
constant uint AUDIO_SWOOSH_LEFT = 6u;
constant uint AUDIO_SWOOSH_RIGHT = 7u;
constant uint AUDIO_SIGMOID = 8u;
constant uint AUDIO_TANH = 9u;
constant uint AUDIO_GATED_TANH = 10u;
constant uint AUDIO_MUL_SIGMOID = 11u;
constant uint AUDIO_SCALE_SCALAR = 12u;
constant uint AUDIO_RELU = 13u;

static inline float audio_softplus(float value) {
    return max(value, 0.0f) + log(1.0f + exp(-fabs(value)));
}

static inline float audio_sigmoid(float value) {
    return 1.0f / (1.0f + exp(-value));
}

static inline float audio_tanh(float value) {
    if (fabs(value) >= 15.0f) {
        return copysign(1.0f, value);
    }
    return precise::tanh(value);
}

kernel void audio_elementwise_f32(device const float* a [[buffer(0)]],
                                  device const float* b [[buffer(1)]],
                                  device const float* c [[buffer(2)]],
                                  device float* out [[buffer(3)]],
                                  constant uint& count [[buffer(4)]],
                                  constant uint& cols [[buffer(5)]],
                                  constant uint& op [[buffer(6)]],
                                  constant float& scalar [[buffer(7)]],
                                  uint tid [[thread_position_in_grid]]) {
    if (tid >= count) {
        return;
    }
    const uint column = tid % cols;
    const float av = a[tid];
    const float bv = (op == AUDIO_SCALE_COLUMNS || op == AUDIO_ADD_BIAS)
        ? b[column]
        : b[tid];
    float value = 0.0f;
    switch (op) {
        case AUDIO_ADD:
            value = av + bv;
            break;
        case AUDIO_SUBTRACT:
            value = av - bv;
            break;
        case AUDIO_MULTIPLY:
            value = av * bv;
            break;
        case AUDIO_SCALE_COLUMNS:
            value = av * bv;
            break;
        case AUDIO_ADD_BIAS:
            value = av + bv;
            break;
        case AUDIO_RESIDUAL_SCALE:
            value = av + (bv - av) * c[column];
            break;
        case AUDIO_SWOOSH_LEFT:
            value = audio_softplus(av - 4.0f) - 0.08f * av - 0.035f;
            break;
        case AUDIO_SWOOSH_RIGHT:
            value = audio_softplus(av - 1.0f) - 0.08f * av - 0.313261709f;
            break;
        case AUDIO_SIGMOID:
            value = audio_sigmoid(av);
            break;
        case AUDIO_TANH:
            value = audio_tanh(av);
            break;
        case AUDIO_GATED_TANH:
            value = audio_tanh(av) * bv;
            break;
        case AUDIO_MUL_SIGMOID:
            value = av * audio_sigmoid(bv);
            break;
        case AUDIO_SCALE_SCALAR:
            value = av * scalar;
            break;
        case AUDIO_RELU:
            value = max(av, 0.0f);
            break;
        default:
            value = av;
            break;
    }
    out[tid] = value;
}

kernel void audio_select_columns_f32(device const float* input [[buffer(0)]],
                                     device float* out [[buffer(1)]],
                                     constant uint& rows [[buffer(2)]],
                                     constant uint& cols [[buffer(3)]],
                                     constant uint& start [[buffer(4)]],
                                     constant uint& width [[buffer(5)]],
                                     uint tid [[thread_position_in_grid]]) {
    const uint row = tid / width;
    const uint column = tid % width;
    if (row >= rows) {
        return;
    }
    out[tid] = input[ulong(row) * ulong(cols) + ulong(start) + ulong(column)];
}

kernel void audio_select_rows_f32(device const float* input [[buffer(0)]],
                                  device const uint* indices [[buffer(1)]],
                                  device float* out [[buffer(2)]],
                                  constant uint& rows [[buffer(3)]],
                                  constant uint& cols [[buffer(4)]],
                                  constant uint& count [[buffer(5)]],
                                  constant uint& vector [[buffer(6)]],
                                  uint tid [[thread_position_in_grid]]) {
    const uint output_cols = vector != 0u ? 1u : cols;
    const uint output_row = tid / output_cols;
    const uint column = tid % output_cols;
    if (output_row >= count) {
        return;
    }
    const uint source = indices[output_row];
    if (source >= rows) {
        out[tid] = 0.0f;
        return;
    }
    out[tid] = vector != 0u
        ? input[source]
        : input[ulong(source) * ulong(cols) + ulong(column)];
}

kernel void audio_concat_columns_f32(device const float* left [[buffer(0)]],
                                     device const float* right [[buffer(1)]],
                                     device float* out [[buffer(2)]],
                                     constant uint& rows [[buffer(3)]],
                                     constant uint& left_cols [[buffer(4)]],
                                     constant uint& right_cols [[buffer(5)]],
                                     uint tid [[thread_position_in_grid]]) {
    const uint output_cols = left_cols + right_cols;
    const uint row = tid / output_cols;
    const uint column = tid % output_cols;
    if (row >= rows) {
        return;
    }
    if (column < left_cols) {
        out[tid] = left[ulong(row) * ulong(left_cols) + ulong(column)];
    } else {
        out[tid] = right[ulong(row) * ulong(right_cols) + ulong(column - left_cols)];
    }
}

kernel void audio_pad_columns_f32(device const float* input [[buffer(0)]],
                                  device float* out [[buffer(1)]],
                                  constant uint& rows [[buffer(2)]],
                                  constant uint& cols [[buffer(3)]],
                                  constant uint& output_cols [[buffer(4)]],
                                  uint tid [[thread_position_in_grid]]) {
    const uint row = tid / output_cols;
    const uint column = tid % output_cols;
    if (row >= rows) {
        return;
    }
    out[tid] = column < cols
        ? input[ulong(row) * ulong(cols) + ulong(column)]
        : 0.0f;
}

kernel void audio_repeat_frames_f32(device const float* input [[buffer(0)]],
                                    device float* out [[buffer(1)]],
                                    constant uint& rows [[buffer(2)]],
                                    constant uint& cols [[buffer(3)]],
                                    constant uint& factor [[buffer(4)]],
                                    uint tid [[thread_position_in_grid]]) {
    const uint row = tid / cols;
    const uint column = tid % cols;
    if (row >= rows * factor) {
        return;
    }
    const uint source = row / factor;
    out[tid] = input[ulong(source) * ulong(cols) + ulong(column)];
}

kernel void audio_flatten_image_f32(device const float* input [[buffer(0)]],
                                    device float* out [[buffer(1)]],
                                    constant uint& height [[buffer(2)]],
                                    constant uint& width [[buffer(3)]],
                                    constant uint& channels [[buffer(4)]],
                                    uint tid [[thread_position_in_grid]]) {
    const uint output_width = width * channels;
    const uint time = tid / output_width;
    const uint remainder = tid % output_width;
    const uint channel = remainder / width;
    const uint x = remainder % width;
    if (time >= height) {
        return;
    }
    out[tid] = input[(ulong(time) * ulong(width) + ulong(x)) * ulong(channels) + ulong(channel)];
}

kernel void audio_downsample_f32(device const float* input [[buffer(0)]],
                                 device const float* weights [[buffer(1)]],
                                 device float* out [[buffer(2)]],
                                 constant uint& rows [[buffer(3)]],
                                 constant uint& cols [[buffer(4)]],
                                 constant uint& factor [[buffer(5)]],
                                 uint tid [[thread_position_in_grid]]) {
    const uint output_rows = (rows + factor - 1u) / factor;
    const uint row = tid / cols;
    const uint column = tid % cols;
    if (row >= output_rows) {
        return;
    }
    float value = 0.0f;
    for (uint index = 0u; index < factor; ++index) {
        const uint source = min(row * factor + index, rows - 1u);
        value += input[ulong(source) * ulong(cols) + ulong(column)] * weights[index];
    }
    out[tid] = value;
}

kernel void audio_softmax_f32(device const float* input [[buffer(0)]],
                              device float* out [[buffer(1)]],
                              constant uint& rows [[buffer(2)]],
                              constant uint& cols [[buffer(3)]],
                              uint row [[thread_position_in_grid]]) {
    if (row >= rows) {
        return;
    }
    device const float* source = input + ulong(row) * ulong(cols);
    device float* destination = out + ulong(row) * ulong(cols);
    float maximum = source[0];
    for (uint column = 1u; column < cols; ++column) {
        maximum = max(maximum, source[column]);
    }
    float sum = 0.0f;
    for (uint column = 0u; column < cols; ++column) {
        const float value = exp(source[column] - maximum);
        destination[column] = value;
        sum += value;
    }
    for (uint column = 0u; column < cols; ++column) {
        destination[column] /= sum;
    }
}

kernel void audio_bias_norm_f32(device const float* input [[buffer(0)]],
                                device const float* bias [[buffer(1)]],
                                device float* out [[buffer(2)]],
                                constant uint& rows [[buffer(3)]],
                                constant uint& cols [[buffer(4)]],
                                constant float& log_scale [[buffer(5)]],
                                uint row [[thread_position_in_grid]]) {
    if (row >= rows) {
        return;
    }
    device const float* source = input + ulong(row) * ulong(cols);
    device float* destination = out + ulong(row) * ulong(cols);
    float variance = 0.0f;
    for (uint column = 0u; column < cols; ++column) {
        const float difference = source[column] - bias[column];
        variance += difference * difference;
    }
    variance /= float(cols);
    const float multiplier = exp(log_scale) / sqrt(variance);
    for (uint column = 0u; column < cols; ++column) {
        destination[column] = source[column] * multiplier;
    }
}

kernel void audio_conv2d_f32(device const float* input [[buffer(0)]],
                             device const float* weight [[buffer(1)]],
                             device const float* bias [[buffer(2)]],
                             device float* out [[buffer(3)]],
                             constant uint& height [[buffer(4)]],
                             constant uint& width [[buffer(5)]],
                             constant uint& channels [[buffer(6)]],
                             constant uint& out_channels [[buffer(7)]],
                             constant uint& kernel_height [[buffer(8)]],
                             constant uint& kernel_width [[buffer(9)]],
                             constant uint& stride_height [[buffer(10)]],
                             constant uint& stride_width [[buffer(11)]],
                             constant uint& pad_height [[buffer(12)]],
                             constant uint& pad_width [[buffer(13)]],
                             constant uint& out_height [[buffer(14)]],
                             constant uint& out_width [[buffer(15)]],
                             constant uint& depthwise [[buffer(16)]],
                             constant uint& has_bias [[buffer(17)]],
                             uint tid [[thread_position_in_grid]]) {
    const uint output_channels_width = out_width * out_channels;
    const uint out_y = tid / output_channels_width;
    const uint remainder = tid % output_channels_width;
    const uint out_x = remainder / out_channels;
    const uint out_channel = remainder % out_channels;
    if (out_y >= out_height || out_x >= out_width) {
        return;
    }
    float value = has_bias != 0u ? bias[out_channel] : 0.0f;
    const uint input_channels = depthwise != 0u ? 1u : channels;
    for (uint kernel_y = 0u; kernel_y < kernel_height; ++kernel_y) {
        const int input_y = int(out_y) * int(stride_height) + int(kernel_y) - int(pad_height);
        if (input_y < 0 || input_y >= int(height)) {
            continue;
        }
        for (uint kernel_x = 0u; kernel_x < kernel_width; ++kernel_x) {
            const int input_x = int(out_x) * int(stride_width) + int(kernel_x) - int(pad_width);
            if (input_x < 0 || input_x >= int(width)) {
                continue;
            }
            for (uint input_channel = 0u; input_channel < input_channels; ++input_channel) {
                const uint source_channel = depthwise != 0u ? out_channel : input_channel;
                const uint weight_channel = depthwise != 0u ? 0u : input_channel;
                const ulong input_index =
                    (ulong(input_y) * ulong(width) + ulong(input_x)) * ulong(channels)
                    + ulong(source_channel);
                const ulong weight_index =
                    ((ulong(out_channel) * ulong(input_channels) + ulong(weight_channel))
                     * ulong(kernel_height) + ulong(kernel_y)) * ulong(kernel_width)
                    + ulong(kernel_x);
                value += input[input_index] * weight[weight_index];
            }
        }
    }
    out[tid] = value;
}

kernel void audio_depthwise_conv1d_f32(device const float* input [[buffer(0)]],
                                       device const float* weight [[buffer(1)]],
                                       device const float* bias [[buffer(2)]],
                                       device float* out [[buffer(3)]],
                                       constant uint& frames [[buffer(4)]],
                                       constant uint& channels [[buffer(5)]],
                                       constant uint& kernel_size [[buffer(6)]],
                                       constant uint& padding [[buffer(7)]],
                                       constant uint& has_bias [[buffer(8)]],
                                       uint tid [[thread_position_in_grid]]) {
    const uint frame = tid / channels;
    const uint channel = tid % channels;
    if (frame >= frames) {
        return;
    }
    float value = has_bias != 0u ? bias[channel] : 0.0f;
    for (uint tap = 0u; tap < kernel_size; ++tap) {
        const int source = int(frame) + int(tap) - int(padding);
        if (source < 0 || source >= int(frames)) {
            continue;
        }
        value += input[ulong(source) * ulong(channels) + ulong(channel)]
            * weight[ulong(channel) * ulong(kernel_size) + ulong(tap)];
    }
    out[tid] = value;
}

kernel void audio_relative_gather_f32(device const float* input [[buffer(0)]],
                                      device float* out [[buffer(1)]],
                                      constant uint& frames [[buffer(2)]],
                                      uint tid [[thread_position_in_grid]]) {
    const uint query = tid / frames;
    const uint key = tid % frames;
    if (query >= frames) {
        return;
    }
    const uint source = frames - 1u - query + key;
    out[tid] = input[ulong(query) * ulong(2u * frames - 1u) + ulong(source)];
}

static inline float audio_edge_value(device const float* edge, ulong side_stride,
                                     uint channel, uint kernel_size, uint side, uint index) {
    return edge[ulong(side) * side_stride + ulong(channel) * ulong(kernel_size) + ulong(index)];
}

kernel void audio_chunk_scale_f32(device const float* input [[buffer(0)]],
                                  device const float* edge [[buffer(1)]],
                                  device float* out [[buffer(2)]],
                                  constant uint& frames [[buffer(3)]],
                                  constant uint& channels [[buffer(4)]],
                                  constant uint& kernel_size [[buffer(5)]],
                                  uint tid [[thread_position_in_grid]]) {
    const uint frame = tid / channels;
    const uint channel = tid % channels;
    if (frame >= frames) {
        return;
    }
    const uint side_stride = ulong(channels) * ulong(kernel_size);
    float left = 0.0f;
    float right = 0.0f;
    if (frames <= kernel_size) {
        left = audio_edge_value(edge, side_stride, channel, kernel_size, 0u, frame);
        right = audio_edge_value(edge, side_stride, channel, kernel_size, 1u, kernel_size - frames + frame);
    } else {
        if (frame < kernel_size) {
            left = audio_edge_value(edge, side_stride, channel, kernel_size, 0u, frame);
        }
        if (frame >= frames - kernel_size) {
            right = audio_edge_value(edge, side_stride, channel, kernel_size, 1u, frame - (frames - kernel_size));
        }
    }
    out[tid] = input[tid] * (1.0f + left + right);
}

kernel void audio_matmul_f32(device const float* left [[buffer(0)]],
                             device const float* right [[buffer(1)]],
                             device const float* bias [[buffer(2)]],
                             device float* out [[buffer(3)]],
                             constant uint& rows [[buffer(4)]],
                             constant uint& inner [[buffer(5)]],
                             constant uint& columns [[buffer(6)]],
                             constant uint& transpose_right [[buffer(7)]],
                             constant uint& has_bias [[buffer(8)]],
                             uint tid [[thread_position_in_grid]]) {
    const uint row = tid / columns;
    const uint column = tid % columns;
    if (row >= rows) {
        return;
    }
    float value = has_bias != 0u ? bias[column] : 0.0f;
    for (uint index = 0u; index < inner; ++index) {
        const float right_value = transpose_right != 0u
            ? right[ulong(column) * ulong(inner) + ulong(index)]
            : right[ulong(index) * ulong(columns) + ulong(column)];
        value += left[ulong(row) * ulong(inner) + ulong(index)] * right_value;
    }
    out[tid] = value;
}

kernel void audio_grouped_decoder_conv_f32(device const float* input [[buffer(0)]],
                                           device const float* weight [[buffer(1)]],
                                           device float* out [[buffer(2)]],
                                           constant uint& context [[buffer(3)]],
                                           constant uint& channels [[buffer(4)]],
                                           uint channel [[thread_position_in_grid]]) {
    if (channel >= channels || context < 2u) {
        return;
    }
    const uint time = context - 2u;
    const uint group = channel / 4u;
    float value = 0.0f;
    for (uint input_channel = 0u; input_channel < 4u; ++input_channel) {
        for (uint tap = 0u; tap < 2u; ++tap) {
            value += input[ulong(time + tap) * ulong(channels) + ulong(group * 4u + input_channel)]
                * weight[(ulong(channel) * 4ul + ulong(input_channel)) * 2ul + ulong(tap)];
        }
    }
    out[channel] = max(value, 0.0f);
}
