#include <metal_stdlib>
using namespace metal;

inline float apple8_q4_dot8(uint bits, float4 lo, float4 hi, float acc) {
    const half2 q04 = as_type<half2>((bits & 0x000f000fu) | 0x64006400u) - half2(1024.0h);
    const half2 q15 = as_type<half2>((bits & 0x00f000f0u) | 0x54005400u) - half2(64.0h);
    const uint hi_bits = bits >> 8u;
    const half2 q26 = as_type<half2>((hi_bits & 0x000f000fu) | 0x64006400u) - half2(1024.0h);
    const half2 q37 = as_type<half2>((hi_bits & 0x00f000f0u) | 0x54005400u) - half2(64.0h);
    acc = fma(lo.x, float(q04.x), acc);
    acc = fma(lo.y, float(q15.x), acc);
    acc = fma(lo.z, float(q26.x), acc);
    acc = fma(lo.w, float(q37.x), acc);
    acc = fma(hi.x, float(q04.y), acc);
    acc = fma(hi.y, float(q15.y), acc);
    acc = fma(hi.z, float(q26.y), acc);
    acc = fma(hi.w, float(q37.y), acc);
    return acc;
}

// Frozen consolidated geometry, specialized to one token and four complete rows.
// All 32 weights read by a lane lie inside one 64-element scale/bias group, so
// scale and bias factor out of the inner dot product and `sum_x` is shared
// across all four output rows.
template <uint WIDTH>
inline float4 grouped(device const float *x, device const uint *packed,
                      device const ushort *scales, device const ushort *biases,
                      uint row, uint lane) {
    constexpr uint PACKED_STRIDE = WIDTH / 8u;
    constexpr uint GROUP_STRIDE = WIDTH / 64u;
    constexpr uint STEPS = WIDTH / 1024u;

    device const uint *p_ptr = packed + row * PACKED_STRIDE + 4u * lane;
    device const ushort *s_ptr = scales + row * GROUP_STRIDE + (lane >> 1u);
    device const ushort *b_ptr = biases + row * GROUP_STRIDE + (lane >> 1u);
    device const float *x_ptr = x + 32u * lane;

    float4 accum = 0.0f;
    for (uint step = 0u; step < STEPS; ++step) {
        uint4 words[4];
        float s[4], b[4];
        for (uint r = 0u; r < 4u; ++r) {
            words[r] = *reinterpret_cast<device const uint4 *>(p_ptr + r * PACKED_STRIDE);
            s[r] = as_type<float>(uint(s_ptr[r * GROUP_STRIDE]) << 16u);
            b[r] = as_type<float>(uint(b_ptr[r * GROUP_STRIDE]) << 16u);
        }

        float4 dot = 0.0f;
        float4 sum_x4 = 0.0f;
        for (uint w = 0u; w < 4u; ++w) {
            const float4 lo = *reinterpret_cast<device const float4 *>(x_ptr + 8u * w);
            const float4 hi = *reinterpret_cast<device const float4 *>(x_ptr + 8u * w + 4u);
            sum_x4 += lo + hi;
            dot.x = apple8_q4_dot8(words[0][w], lo, hi, dot.x);
            dot.y = apple8_q4_dot8(words[1][w], lo, hi, dot.y);
            dot.z = apple8_q4_dot8(words[2][w], lo, hi, dot.z);
            dot.w = apple8_q4_dot8(words[3][w], lo, hi, dot.w);
        }

        const float sum_x = (sum_x4.x + sum_x4.y) + (sum_x4.z + sum_x4.w);
        accum.x = fma(dot.x, s[0], fma(sum_x, b[0], accum.x));
        accum.y = fma(dot.y, s[1], fma(sum_x, b[1], accum.y));
        accum.z = fma(dot.z, s[2], fma(sum_x, b[2], accum.z));
        accum.w = fma(dot.w, s[3], fma(sum_x, b[3], accum.w));

        p_ptr += 128u;
        s_ptr += 16u;
        b_ptr += 16u;
        x_ptr += 1024u;
    }
    return simd_sum(accum);
}

kernel void gate_up_act(device const float *x [[buffer(0)]],
                        device const uint *gp [[buffer(1)]],
                        device const ushort *gs [[buffer(2)]],
                        device const ushort *gb [[buffer(3)]],
                        device const uint *up [[buffer(4)]],
                        device const ushort *us [[buffer(5)]],
                        device const ushort *ub [[buffer(6)]],
                        device float *act [[buffer(7)]],
                        uint g [[threadgroup_position_in_grid]],
                        uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float4 partial[2];
    float4 v = grouped<5120u>(x, sg ? up : gp, sg ? us : gs, sg ? ub : gb, 4u * g, lane);
    if (!lane) partial[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!sg && lane < 4u) {
        float gate = partial[0][lane];
        act[4u * g + lane] = (gate / (1.0f + exp(-gate))) * partial[1][lane];
    }
}

kernel void down_add(device const float *x [[buffer(0)]],
                     device const uint *p [[buffer(1)]],
                     device const ushort *s [[buffer(2)]],
                     device const ushort *b [[buffer(3)]],
                     device float *residual [[buffer(4)]],
                     uint g [[threadgroup_position_in_grid]],
                     uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]],
                     uint threads [[threads_per_threadgroup]]) {
    uint row = 4u * ((threads >> 5u) * g + sg);
    float4 projected = grouped<17408u>(x, p, s, b, row, lane);
    if (lane < 4u) residual[row + lane] = residual[row + lane] + projected[lane];
}
