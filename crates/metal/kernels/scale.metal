// Minimal compute kernel with a function constant.
//
// The result is `input[index] * kScale + 1.0`, so the host can compute the
// same value independently. CA-6 validates a captured pipeline against this
// host-side computation, and the five or more distinct pipeline keys CA-1
// requires are all derived from this kernel by changing `kScale`.

#include <metal_stdlib>

using namespace metal;

constant float kScale [[function_constant(0)]];

kernel void scale_add(device const float* input [[buffer(0)]],
                     device float* output [[buffer(1)]],
                     uint index [[thread_position_in_grid]]) {
    output[index] = input[index] * kScale + 1.0f;
}