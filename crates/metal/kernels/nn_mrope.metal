// Decoder M-RoPE: query and key rotations driven by a per-row `[t, h, w]`
// position table and an interleaved frequency selector.
//
// The geometry is the decoder's: head_dim 256, rotary_dim 64, 32 frequency
// pairs, `rope_theta` 1e7. Only the first 64 elements of each head rotate; the
// remaining 192 pass through unchanged.
//
// Element pairing follows MLX's non-traditional convention (`traditional=False`):
// the first `rotary_dim` elements split into two halves, and element `i` pairs
// with element `i + rotary_dim / 2`. The frequency for that pair is
// `theta^(-2i / rotary_dim)`. The pairing convention is shared with
// `rope_q` / `rope_k` in `nn_attn.metal`; this kernel only changes the per-pair
// angle source.
//
// # The angle source
//
// Each row carries three coordinates `(t, h, w)` as adjacent `uint` triples.
// For row `r` and frequency pair `i`, the kernel looks up the axis index in
// `selector[i]` (a flat `uchar` buffer of length `rotary_dim / 2` that the
// `interleaved_position_selector` produced) and reads the coordinate as
// `positions[r * 3 + selector[i]]`. That value is then multiplied by the
// frequency to form the angle.
//
// `t` (axis 0) is the default for any pair the selector does not assign to
// `h` or `w`. It is the temporal axis, and it is never the explicit choice of
// any frequency: the layout starts from an all-zero selector and only writes
// `h` and `w` at their stride-3 lattices. Text rows have `t = h = w`, so the
// per-pair choice of axis collapses to a scalar rotary angle and the kernel
// reproduces the existing scalar RoPE exactly. A visual row has distinct
// values, and the per-axis selection is what the kernel computes.
//
// # Pairing
//
// One thread per output element, mirroring the existing rope kernels. The
// upper half of the rotary region is written by its partner in the lower
// half, so threads with `i >= rotary_dim / 2` early-return without writing.
// Elements past `rotary_dim` pass through unchanged.
//
// The arithmetic matches `rope_q` / `rope_k` exactly: `cos` and `sin` are
// computed in fp32 inside the kernel, the same function calls, and the same
// `pow(theta, -2i / rotary_dim)` exponent. A device comparison against the
// host reference uses one bit pattern.

#include <metal_stdlib>

using namespace metal;

// Query-side rotation.
//
// `x` and `out` are `[tokens, heads, head_dim]`, where `tokens` is the number
// of rows being rotated now. `positions` is a flat `uint` buffer covering
// every row the request holds; the kernel only reads rows
// `offset .. offset + tokens`, so the buffer's row count must reach that far.
// `selector` is a flat `uchar` buffer of length `rotary_dim / 2`.
//
// `cfg2.y` is the cache start, the absolute row the first dispatched token
// occupies. The position table is read at `offset + t`, so the same table
// serves a batch at any cache position.
kernel void mrope_q(device const float* x [[buffer(0)]],         // [tokens, heads, head_dim]
                    device const uint* positions [[buffer(1)]],   // [positions_rows, 3]
                    device const uchar* selector [[buffer(2)]],   // [rotary_dim / 2]
                    device float* out [[buffer(3)]],              // [tokens, heads, head_dim]
                    constant uint3& cfg [[buffer(4)]],            // (heads, head_dim, tokens)
                    constant uint2& cfg2 [[buffer(5)]],           // (rotary_dim, offset)
                    constant float& theta_base [[buffer(6)]],
                    uint index [[thread_position_in_grid]]) {
    uint tokens = cfg.z;
    uint heads = cfg.x;
    uint head_dim = cfg.y;
    uint rotary_dim = cfg2.x;
    uint offset = cfg2.y;
    uint span = head_dim;
    if (index >= tokens * heads * span) {
        return;
    }
    uint i = index % span;
    uint rest = index / span;
    uint t = rest / heads;
    uint base = rest * span + i;

    uint rot_half = rotary_dim / 2;
    if (i >= rotary_dim) {
        out[base] = x[base];
        return;
    }
    if (i >= rot_half) {
        return;  // the upper half is written by its partner in the lower half
    }
    // `offset + t` is the absolute row, and the position table is read at
    // that row. For a text row `t = h = w`, so the per-axis selection collapses
    // and the angle matches the scalar rotary exactly.
    uint row = offset + t;
    uint axis = uint(selector[i]);
    float coordinate = float(positions[row * 3 + axis]);
    float freq = coordinate * pow(theta_base, -2.0f * float(i) / float(rotary_dim));
    float c = cos(freq);
    float s = sin(freq);
    float x0 = x[base];
    float x1 = x[base + rot_half];
    out[base] = x0 * c - x1 * s;
    out[base + rot_half] = x0 * s + x1 * c;
}

// Key-side rotation, writing straight into the cache at `offset`.
//
// The cache holds one row per (token, head) at `cache[abs_row * heads * head_dim + h * head_dim + i]`,
// where `abs_row = offset + t`. The position table is read at `abs_row`, the
// same row the cache write addresses, so the cache value carries the right
// angle for the row it lands in. Pairing follows `rope_k` exactly.
kernel void mrope_k(device const float* k [[buffer(0)]],          // [tokens, heads, head_dim]
                    device const uint* positions [[buffer(1)]],  // [positions_rows, 3]
                    device const uchar* selector [[buffer(2)]],  // [rotary_dim / 2]
                    device float* cache [[buffer(3)]],           // [capacity, heads, head_dim]
                    constant uint3& cfg [[buffer(4)]],           // (heads, head_dim, tokens)
                    constant uint2& cfg2 [[buffer(5)]],          // (rotary_dim, offset)
                    constant float& theta_base [[buffer(6)]],
                    uint index [[thread_position_in_grid]]) {
    uint tokens = cfg.z;
    uint heads = cfg.x;
    uint head_dim = cfg.y;
    uint rotary_dim = cfg2.x;
    uint offset = cfg2.y;
    uint span = head_dim;
    if (index >= tokens * heads * span) {
        return;
    }
    uint i = index % span;
    uint rest = index / span;
    uint h = rest % heads;
    uint t = rest / heads;

    uint src_base = rest * span + i;
    uint dst_base = (offset + t) * (heads * span) + h * span + i;

    uint rot_half = rotary_dim / 2;
    if (i >= rotary_dim) {
        cache[dst_base] = k[src_base];
        return;
    }
    if (i >= rot_half) {
        return;
    }
    uint row = offset + t;
    uint axis = uint(selector[i]);
    float coordinate = float(positions[row * 3 + axis]);
    float freq = coordinate * pow(theta_base, -2.0f * float(i) / float(rotary_dim));
    float c = cos(freq);
    float s = sin(freq);
    float x0 = k[src_base];
    float x1 = k[src_base + rot_half];
    cache[dst_base] = x0 * c - x1 * s;
    cache[dst_base + rot_half] = x0 * s + x1 * c;
}