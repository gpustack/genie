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

// Independent Read-Only `uint4` streaming bandwidth probe (`64 KiB` / TG).
//
// Each 256-thread threadgroup streams `4096` coalesced `uint4` vectors (`64 KiB`)
// through 4 independent XOR accumulators to expose full memory-level parallelism
// without dead-code elimination, then writes one `uint` checksum (`4 B` / `64 KiB`)
// to `sink[tg_idx]` so write traffic stays below `0.01%` of DRAM reads.
kernel void stream_ro_uint4(device const uint4* src [[buffer(0)]],
                            device uint* sink [[buffer(1)]],
                            uint tg_idx [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint simd_idx [[simdgroup_index_in_threadgroup]],
                            uint simd_lane [[thread_index_in_simdgroup]]) {
    const ulong base = ulong(tg_idx) * 4096ul + ulong(tid);
    uint4 acc0 = uint4(0u);
    uint4 acc1 = uint4(0u);
    uint4 acc2 = uint4(0u);
    uint4 acc3 = uint4(0u);
    for (uint iter = 0u; iter < 16u; iter += 4u) {
        acc0 ^= src[base + ulong(iter) * 256ul];
        acc1 ^= src[base + ulong(iter + 1u) * 256ul];
        acc2 ^= src[base + ulong(iter + 2u) * 256ul];
        acc3 ^= src[base + ulong(iter + 3u) * 256ul];
    }
    const uint4 folded = (acc0 ^ acc1) ^ (acc2 ^ acc3);
    uint lane_xor = folded.x ^ folded.y ^ folded.z ^ folded.w;
    lane_xor = simd_xor(lane_xor);
    threadgroup uint tg_xor[8];
    if (simd_lane == 0u) {
        tg_xor[simd_idx] = lane_xor;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        sink[tg_idx] = tg_xor[0] ^ tg_xor[1] ^ tg_xor[2] ^ tg_xor[3] ^ tg_xor[4] ^ tg_xor[5] ^
                       tg_xor[6] ^ tg_xor[7];
    }
}
