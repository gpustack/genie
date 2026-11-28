// Writes a pattern derived from the iteration index.
//
// `iteration` is a runtime scalar bound at dispatch time, so two dispatches
// over the same grid carry different iteration values. Without it the written
// value is a function of the grid position alone, and every dispatch over a
// fixed grid produces a byte-identical buffer. A buffer left over from an
// earlier iteration would then still satisfy a per-iteration comparison, which
// is exactly the stale-as-fresh case this kernel exists to rule out.
//
// The value mixes the full 32-bit iteration, not a truncation of it. Truncating
// to the low 8 bits would repeat every 256 iterations and let stale data pass
// inside that window.
//
// The host computes the same value independently as
// `(position + iteration) * 0x9E3779B9`, wrapping at 32 bits. The multiplier
// is odd, so multiplication by it is a bijection modulo 2^32 and no two
// distinct iteration values produce the same value at the same position. Two
// different (position, iteration) pairs can still agree when their sums are
// congruent modulo 2^32, which is the only collision boundary.

#include <metal_stdlib>

using namespace metal;

kernel void write_pattern(device uint* output [[buffer(0)]],
                          constant uint& iteration [[buffer(1)]],
                          uint index [[thread_position_in_grid]]) {
    output[index] = (index + iteration) * 0x9E3779B9u;
}
