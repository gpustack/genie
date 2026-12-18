// Sampling transforms over the logit row.
//
// Every kernel here is a map or a reduction over the vocabulary. None of them
// reads the row back to the host: the host binds a threshold, a parameter or
// a seed, and the device returns one token index.
//
// # The pipeline
//
//   sample_penalties    repetition, presence, frequency, then the banned mask
//   sample_temperature  divide by the temperature
//   sample_max_*        the largest surviving score, on the device
//   sample_prepare      the row itself, padded, for the sort to order
//   bitonic_step        one stage of a descending bitonic sort
//   sample_block_sums   the block totals the nucleus search scans
//   sample_rank_cutoff  the score at a rank, which is the top-k cutoff
//   sample_nucleus      the shortest sorted prefix whose mass reaches the threshold
//   sample_threshold    mask the scores below a cutoff
//   sample_minp         the relative floor
//   sample_draw         a Gumbel-maximum sample
//   sample_valid_*      how many candidates survived
//
// # Why a sort and not a search
//
// The top-k cutoff is the value at a rank and the top-p cutoff is the value at
// the rank where the cumulative mass first reaches the threshold. A bracketed
// bisection converges on a value but does not compute a rank, and on a row
// whose scores sit adjacent together it can stop on the wrong side of a
// boundary. Sorting the scores once makes both cutoffs a direct read of the
// sorted array, so the device computes the definition rather than approaching
// it.
//
// The array holds scores, not exponentials. The mass is accumulated in a
// separate kernel, which reads the sorted scores, and the cutoff is a score read
// back out of the sorted array, so no boundary is ever reconstructed from a
// weight that may have underflowed or rounded.
//
// The sort runs even when only one of the two filters is on. That is the
// price of the cutoff being exact rather than approximate, and this build
// pays it.

#include <metal_stdlib>

using namespace metal;

// ---------------------------------------------------------------------------
// Penalties and the banned mask
// ---------------------------------------------------------------------------

// Apply the three penalties, then mask the banned tokens.
//
// The mask runs after the penalties on purpose: a banned token becomes
// `-INFINITY` here, and multiplying or dividing a negative infinity by a
// penalty before masking it would be arithmetic on a value that is about to
// be discarded.
//
// `has_penalty` lets a request with neutral penalties skip the arithmetic
// entirely, which is the common case.
kernel void sample_penalties(device const float* logits   [[buffer(0)]],
                             device const uint* counts    [[buffer(1)]],
                             device const uint* banned    [[buffer(2)]],
                             device float* scores         [[buffer(3)]],
                             constant uint& vocab         [[buffer(4)]],
                             constant float3& penalties   [[buffer(5)]],
                             constant uint& has_penalty   [[buffer(6)]],
                             uint index [[thread_position_in_grid]]) {
    if (index >= vocab) {
        return;
    }
    float value = logits[index];
    if (has_penalty != 0u) {
        uint seen = counts[index];
        if (seen > 0u) {
            // A negative score is pulled towards zero by a penalty above one,
            // and a positive score is pushed down. The sign has to be read
            // before the update.
            value = value < 0.0f ? value * penalties.x : value / penalties.x;
            value -= penalties.y;
            value -= penalties.z * float(seen);
        }
    }
    if ((banned[index >> 5] >> (index & 31u)) & 1u) {
        value = -INFINITY;
    }
    scores[index] = value;
}

// Divide by the temperature. A temperature of one leaves the row alone, and a
// negative infinity survives the division.
kernel void sample_temperature(device float* scores        [[buffer(0)]],
                               constant uint& vocab        [[buffer(1)]],
                               constant float& temperature [[buffer(2)]],
                               uint index [[thread_position_in_grid]]) {
    if (index >= vocab) {
        return;
    }
    scores[index] = scores[index] / temperature;
}

// ---------------------------------------------------------------------------
// The maximum, on the device
// ---------------------------------------------------------------------------

// Multi-threadgroup tiled maximum over finite scores.
//
// Dispatched as `(tiles, 1, 1)` threadgroups of 256 threads (`shape = uint2(count, tiles)`).
// A masked score is negative infinity and is skipped rather than propagated,
// so a row that is entirely banned produces a maximum of negative infinity
// without any invalid arithmetic, and the caller sees that as no candidates.
kernel void sample_max_partial(device const float* scores [[buffer(0)]],
                               device float* partial      [[buffer(1)]],
                               constant uint2& shape      [[buffer(2)]],
                               uint tile                  [[threadgroup_position_in_grid]],
                               uint lane                  [[thread_index_in_threadgroup]]) {
    uint count = shape.x;
    uint tiles = shape.y;
    if (tile >= tiles || tiles == 0u || lane >= 256u) {
        return;
    }
    uint elems_per_tile = (count + tiles - 1u) / tiles;
    uint begin = min(tile * elems_per_tile, count);
    uint end = min(begin + elems_per_tile, count);
    float best = -INFINITY;
    uint i = begin + lane;
    for (; i + 3u * 256u < end; i += 4u * 256u) {
        float v0 = scores[i];
        float v1 = scores[i + 256u];
        float v2 = scores[i + 512u];
        float v3 = scores[i + 768u];
        if ((as_type<uint>(v0) & 0x7F800000u) != 0x7F800000u) {
            best = max(best, v0);
        }
        if ((as_type<uint>(v1) & 0x7F800000u) != 0x7F800000u) {
            best = max(best, v1);
        }
        if ((as_type<uint>(v2) & 0x7F800000u) != 0x7F800000u) {
            best = max(best, v2);
        }
        if ((as_type<uint>(v3) & 0x7F800000u) != 0x7F800000u) {
            best = max(best, v3);
        }
    }
    for (; i < end; i += 256u) {
        float value = scores[i];
        if ((as_type<uint>(value) & 0x7F800000u) != 0x7F800000u) {
            best = max(best, value);
        }
    }
    best = simd_max(best);
    threadgroup float sg_best[8];
    uint sg = lane >> 5u;
    uint sg_lane = lane & 31u;
    if (sg_lane == 0u) {
        sg_best[sg] = best;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = (sg_lane < 8u) ? sg_best[sg_lane] : -INFINITY;
        v = simd_max(v);
        if (sg_lane == 0u) {
            partial[tile] = v;
        }
    }
}

// A single lane over the partials of a maximum.
//
// The result is written to `largest` and read from there by every later
// kernel. Nothing reads it on the host, because the kernels that produce it
// have not run when the host would be looking.
kernel void sample_max_final(device const float* partial [[buffer(0)]],
                             device float* largest       [[buffer(1)]],
                             constant uint& lanes         [[buffer(2)]],
                             uint lane [[thread_position_in_grid]]) {
    if (lane != 0u) {
        return;
    }
    float best = -INFINITY;
    for (uint i = 0; i < lanes; ++i) {
        best = max(best, partial[i]);
    }
    largest[0] = best;
}

// ---------------------------------------------------------------------------
// Weights and the sort
// ---------------------------------------------------------------------------

// Put the row into the array the sort orders.
//
// The array holds the scores themselves, not their exponentials. Sorting
// exponentials would lose the ordering the cutoffs are defined over: with
// logits `0, -1000, -1001` the last two exponentiate to zero, the boundary
// can no longer be recovered from the weight by taking its logarithm, and a
// top-k of two would keep all three. A score also survives the round trip
// exactly, where an exponent and a logarithm do not: adjacent scores can
// collapse onto one another or round across the boundary they defined.
//
// A masked score is negative infinity, which sorts last without taking part in
// the order, and so does the padding from `vocab` to `n`.
kernel void sample_prepare(device const float* scores [[buffer(0)]],
                           device float* sorted         [[buffer(1)]],
                           constant uint& vocab         [[buffer(2)]],
                           constant uint& n             [[buffer(3)]],
                           uint index [[thread_position_in_grid]]) {
    if (index >= n) {
        return;
    }
    sorted[index] = index < vocab && isfinite(scores[index]) ? scores[index] : -INFINITY;
}

// One stage of a descending bitonic sort.
//
// Each thread owns one pair. The thread whose index is the larger of the pair
// returns, so exactly one thread of the pair writes both sides and no
// comparison happens twice.
//
// `k` is the size of the run being merged and `j` the distance between the
// two elements compared. The direction alternates with `k`, which is what
// makes the whole thing a bitonic network rather than a plain comparison.
kernel void bitonic_step(device const float* in  [[buffer(0)]],
                         device float* out        [[buffer(1)]],
                         constant uint& n         [[buffer(2)]],
                         constant uint& k         [[buffer(3)]],
                         constant uint& j         [[buffer(4)]],
                         uint index [[thread_position_in_grid]]) {
    uint partner = index ^ j;
    if (partner <= index || partner >= n) {
        return;
    }
    float left = in[index];
    float right = in[partner];
    bool ascending = (index & k) != 0u;
    bool exchange = ascending ? (left > right) : (left < right);
    out[index] = exchange ? right : left;
    out[partner] = exchange ? left : right;
}

// One lane per block, summing the probability mass it covers.
//
// The mass is the exponential of the sorted score, offset by the row's own
// maximum so it cannot overflow. The exponentials are used only to accumulate
// the mass; the cutoff itself is a score read back out of the sorted array, so
// no boundary is ever reconstructed from an exponent.
kernel void sample_block_sums(device const float* sorted   [[buffer(0)]],
                              device float* sums            [[buffer(1)]],
                              device const float* largest   [[buffer(2)]],
                              constant uint2& shape         [[buffer(3)]],
                              uint lane [[thread_position_in_grid]]) {
    uint n = shape.x;
    uint lanes = shape.y;
    if (lane >= lanes) {
        return;
    }
    float offset = largest[0];
    uint per = n / lanes;
    uint begin = lane * per;
    uint end = min(begin + per, n);
    float total = 0.0f;
    for (uint i = begin; i < end; ++i) {
        float value = sorted[i];
        total += isfinite(value) ? exp(value - offset) : 0.0f;
    }
    sums[lane] = total;
}

// The score at a rank, which is the top-k cutoff.
//
// `rank` is clamped to the array, so a `top_k` larger than the vocabulary
// keeps everything instead of reading past the end. The value is the score
// itself, so nothing has to be converted back from a weight.
kernel void sample_rank_cutoff(device const float* sorted [[buffer(0)]],
                               device float* cutoff      [[buffer(1)]],
                               constant uint& n          [[buffer(2)]],
                               constant uint& rank       [[buffer(3)]],
                               uint lane [[thread_position_in_grid]]) {
    if (lane != 0u) {
        return;
    }
    cutoff[0] = sorted[min(rank, n - 1u)];
}

// The score at the rank where the cumulative mass first reaches the
// threshold, which is the top-p cutoff.
//
// The array is sorted largest first, so the shortest prefix whose mass reaches
// `threshold` is found by accumulating from the front. The block totals let the
// search skip whole blocks, and the scan inside the chosen block costs one block
// rather than the whole array.
//
// What comes back is `sorted[rank]`, the score that defined the boundary, and
// not the mass that crossed it. Every score tied with it is inside the nucleus
// too, because the caller masks on the value.
kernel void sample_nucleus(device const float* sorted   [[buffer(0)]],
                           device const float* sums      [[buffer(1)]],
                           device float* cutoff          [[buffer(2)]],
                           device const float* largest   [[buffer(3)]],
                           constant float& threshold     [[buffer(4)]],
                           constant uint& n              [[buffer(5)]],
                           constant uint& lanes          [[buffer(6)]],
                           uint lane [[thread_position_in_grid]]) {
    if (lane != 0u) {
        return;
    }
    float total = 0.0f;
    for (uint i = 0; i < lanes; ++i) {
        total += sums[i];
    }
    float want = threshold * total;

    // The first block whose running total reaches the target.
    float carried = 0.0f;
    uint chosen = lanes;
    for (uint block = 0; block < lanes; ++block) {
        if (carried + sums[block] >= want) {
            chosen = block;
            break;
        }
        carried += sums[block];
    }

    uint per = n / lanes;
    uint begin = chosen * per;
    uint end = min(begin + per, n);
    for (uint i = begin; i < end; ++i) {
        float value = sorted[i];
        if (!isfinite(value)) {
            break;
        }
        carried += exp(value - largest[0]);
        if (carried >= want) {
            cutoff[0] = value;
            return;
        }
    }
    // The threshold was reached by no score, which happens when the whole row
    // is masked or when the block scan ran off the end. Negative infinity keeps
    // everything, and everything that is already masked stays masked, so this is
    // the reading that adds no candidate rather than removing them all.
    cutoff[0] = -INFINITY;
}

// ---------------------------------------------------------------------------
// Masking
// ---------------------------------------------------------------------------

// Send every score below the cutoff to negative infinity.
//
// The comparison is strict, so a score exactly at the cutoff survives. That is
// what makes a top-k or top-p cutoff a value rather than a rank: ties at the
// boundary all survive, and the surviving set can be slightly larger than the
// requested size. The rule is stated rather than hidden.
kernel void sample_threshold(device float* scores        [[buffer(0)]],
                             constant uint& vocab        [[buffer(1)]],
                             device const float* cutoff  [[buffer(2)]],
                             uint index [[thread_position_in_grid]]) {
    if (index >= vocab) {
        return;
    }
    if (scores[index] < cutoff[0]) {
        scores[index] = -INFINITY;
    }
}

// Drop everything below `min_p` times the largest probability.
//
// The comparison is done in the logit domain: the softmax is monotone, so
// `probability >= min_p * max_probability` holds exactly when
// `score >= max_score + ln(min_p)`. Working in scores avoids a second
// normalization and keeps the cutoff exact.
kernel void sample_minp(device float* scores         [[buffer(0)]],
                        constant uint& vocab         [[buffer(1)]],
                        device const float* largest  [[buffer(2)]],
                        constant float& min_p        [[buffer(3)]],
                        uint index [[thread_position_in_grid]]) {
    if (index >= vocab) {
        return;
    }
    float offset = largest[0];
    if (!isfinite(offset)) {
        return;
    }
    if (scores[index] < offset + log(min_p)) {
        scores[index] = -INFINITY;
    }
}

// ---------------------------------------------------------------------------
// Drawing
// ---------------------------------------------------------------------------

// Replace each surviving score with the score plus a Gumbel sample.
//
// The largest perturbed score is an exact draw from the softmax of the
// surviving scores, so no cumulative distribution and no host readback are
// needed. The sample is generated from a counter keyed on the seed, the step
// and the vocabulary index, so the same request and seed give the same token
// whatever order the dispatches run in.
kernel void sample_draw(device float* scores      [[buffer(0)]],
                        constant uint& vocab      [[buffer(1)]],
                        constant ulong& seed      [[buffer(2)]],
                        constant ulong& step      [[buffer(3)]],
                        uint index [[thread_position_in_grid]]) {
    if (index >= vocab) {
        return;
    }
    float score = scores[index];
    if (!isfinite(score)) {
        return;
    }
    ulong mixed = seed
        ^ (step * 0x9E3779B97F4A7C15ul)
        ^ (ulong(index) * 0xBF58476D1CE4E5B9ul);
    ulong z = mixed;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ul;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBul;
    z = z ^ (z >> 31);
    // Twenty-three bits, not fifty-two or fifty-three. The cast is to a float,
    // so keeping more bits does not keep more precision: a numerator at or
    // above `2^23` has no fractional part left in a float and the endpoint
    // rounds to exactly one, and `log(-log(1))` is then not a number. Twenty-three
    // bits plus a half is `2^23 - 0.5`, which is representable, and scales to
    // `1 - 2^-24`: strictly inside the open interval the two logarithms need.
    float unit = (float(z >> 41) + 0.5f) * 0x1.0p-23f;
    scores[index] = score - log(-log(unit));
}

// ---------------------------------------------------------------------------
// Survivors and history
// ---------------------------------------------------------------------------

// One lane per chunk, counting the candidates that are still finite.
kernel void sample_valid_partial(device const float* scores [[buffer(0)]],
                                 device uint* partial       [[buffer(1)]],
                                 constant uint2& shape      [[buffer(2)]],
                                 uint lane [[thread_position_in_grid]]) {
    uint count = shape.x;
    uint lanes = shape.y;
    if (lane >= lanes) {
        return;
    }
    uint per = (count + lanes - 1u) / lanes;
    uint begin = lane * per;
    uint end = min(begin + per, count);
    uint alive = 0u;
    for (uint i = begin; i < end; ++i) {
        if (isfinite(scores[i])) {
            alive += 1u;
        }
    }
    partial[lane] = alive;
}

// A single lane over the partial counts.
//
// The destination is a whole `uint`, and it is a different allocation from the
// partials it reduces. Aliasing them would have the last lane overwrite the
// count it is reading.
kernel void sample_valid_final(device const uint* partial [[buffer(0)]],
                               device uint* out          [[buffer(1)]],
                               constant uint& lanes       [[buffer(2)]],
                               uint lane [[thread_position_in_grid]]) {
    if (lane != 0u) {
        return;
    }
    uint total = 0u;
    for (uint i = 0; i < lanes; ++i) {
        total += partial[i];
    }
    out[0] = total;
}

// Move one token into the history window and, optionally, one out of it.
//
// The sampler keeps the counts on the host and this buffer in step with it.
// Sending the two indices keeps the vocabulary-sized histogram off the bus: a
// host write would move the whole window's counts every token to change two
// of them.
kernel void sample_count_update(device uint* counts       [[buffer(0)]],
                                constant uint& vocab       [[buffer(1)]],
                                constant uint& add_token   [[buffer(2)]],
                                constant uint& drop_token  [[buffer(3)]],
                                uint lane [[thread_position_in_grid]]) {
    if (lane != 0u) {
        return;
    }
    if (add_token < vocab) {
        counts[add_token] += 1u;
    }
    if (drop_token < vocab && counts[drop_token] > 0u) {
        counts[drop_token] -= 1u;
    }
}

// ---------------------------------------------------------------------------
// Batched coalesced finite-checked argmax (replaces double-scan argmax + valid)
// ---------------------------------------------------------------------------
//
// Two-pass reduction over `rows` consecutive `[rows, vocab]` logit/score rows:
// - `sample_argmax_rows_partial` dispatches `(tiles, rows)` threadgroups of 256
//   threads (`8` simdgroups). Each threadgroup scans its contiguous slice of
//   one row with coalesced 4x-unrolled loads, filtering to `isfinite(v)` (and
//   optionally skipping banned token bits when `has_banned != 0`), with
//   deterministic lowest-index tie-breaking.
// - `sample_argmax_rows_final` reduces the `tiles` partials per row and writes
//   both `chosen` and `valid` (`1` iff at least one finite unbanned candidate
//   existed, `0` otherwise), eliminating the separate `sample_valid_partial` +
//   `sample_valid_final` pass and (for unpenalized greedy) `sample_penalties`.
constant uint SAMPLE_ARGMAX_LANES = 256;
constant uint SAMPLE_ARGMAX_SIMDGROUPS = SAMPLE_ARGMAX_LANES / 32;

kernel void sample_argmax_rows_partial(device const float* scores [[buffer(0)]],
                                       device const uint* banned [[buffer(1)]],
                                       device float* partial_val [[buffer(2)]],
                                       device uint* partial_idx [[buffer(3)]],
                                       constant uint4& shape [[buffer(4)]], // (vocab, rows, tiles, has_banned)
                                       uint2 gid [[threadgroup_position_in_grid]],
                                       uint lane [[thread_index_in_threadgroup]]) {
    uint vocab = shape.x;
    uint rows = shape.y;
    uint tiles = shape.z;
    uint has_banned = shape.w;
    uint tile = gid.x;
    uint row_idx = gid.y;
    if (tile >= tiles || row_idx >= rows || vocab == 0u || tiles == 0u || lane >= SAMPLE_ARGMAX_LANES) {
        return;
    }

    uint elems_per_tile = (vocab + tiles - 1u) / tiles;
    uint begin = tile * elems_per_tile;
    uint end = min(begin + elems_per_tile, vocab);
    device const float* row = scores + ulong(row_idx) * ulong(vocab);

    float best = -INFINITY;
    uint best_idx = vocab;

    if (has_banned == 0u) {
        uint i = begin + lane;
        for (; i + 3u * SAMPLE_ARGMAX_LANES < end; i += 4u * SAMPLE_ARGMAX_LANES) {
            uint i0 = i;
            uint i1 = i + SAMPLE_ARGMAX_LANES;
            uint i2 = i + 2u * SAMPLE_ARGMAX_LANES;
            uint i3 = i + 3u * SAMPLE_ARGMAX_LANES;
            float v0 = row[i0];
            float v1 = row[i1];
            float v2 = row[i2];
            float v3 = row[i3];
            if (isfinite(v0) && (v0 > best || (v0 == best && i0 < best_idx))) {
                best = v0;
                best_idx = i0;
            }
            if (isfinite(v1) && (v1 > best || (v1 == best && i1 < best_idx))) {
                best = v1;
                best_idx = i1;
            }
            if (isfinite(v2) && (v2 > best || (v2 == best && i2 < best_idx))) {
                best = v2;
                best_idx = i2;
            }
            if (isfinite(v3) && (v3 > best || (v3 == best && i3 < best_idx))) {
                best = v3;
                best_idx = i3;
            }
        }
        for (; i < end; i += SAMPLE_ARGMAX_LANES) {
            float v = row[i];
            if (isfinite(v) && (v > best || (v == best && i < best_idx))) {
                best = v;
                best_idx = i;
            }
        }
    } else {
        for (uint i = begin + lane; i < end; i += SAMPLE_ARGMAX_LANES) {
            float v = row[i];
            if (isfinite(v)
                && (((banned[i >> 5u] >> (i & 31u)) & 1u) == 0u)
                && (v > best || (v == best && i < best_idx))) {
                best = v;
                best_idx = i;
            }
        }
    }

    for (uint offset = 16u; offset > 0u; offset >>= 1u) {
        float ov = simd_shuffle_xor(best, offset);
        uint oi = simd_shuffle_xor(best_idx, offset);
        if (ov > best || (ov == best && oi < best_idx)) {
            best = ov;
            best_idx = oi;
        }
    }

    threadgroup float sg_val[SAMPLE_ARGMAX_SIMDGROUPS];
    threadgroup uint sg_idx[SAMPLE_ARGMAX_SIMDGROUPS];
    uint sg = lane / 32u;
    uint sg_lane = lane % 32u;
    if (sg_lane == 0u) {
        sg_val[sg] = best;
        sg_idx[sg] = best_idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lane == 0u) {
        float win_val = -INFINITY;
        uint win_idx = vocab;
        for (uint s = 0u; s < SAMPLE_ARGMAX_SIMDGROUPS; ++s) {
            float cv = sg_val[s];
            uint ci = sg_idx[s];
            if (ci < vocab && (cv > win_val || (cv == win_val && ci < win_idx))) {
                win_val = cv;
                win_idx = ci;
            }
        }
        uint dst = row_idx * tiles + tile;
        partial_val[dst] = win_val;
        partial_idx[dst] = win_idx;
    }
}

kernel void sample_argmax_rows_final(device const float* partial_val [[buffer(0)]],
                                     device const uint* partial_idx [[buffer(1)]],
                                     device uint* chosen_out [[buffer(2)]],
                                     device uint* valid_out [[buffer(3)]],
                                     constant uint4& shape [[buffer(4)]], // (vocab, rows, tiles, out_stride_u32)
                                     uint row_idx [[thread_position_in_grid]]) {
    uint vocab = shape.x;
    uint rows = shape.y;
    uint tiles = shape.z;
    uint out_stride = shape.w;
    if (row_idx >= rows) {
        return;
    }
    uint base = row_idx * tiles;
    float best = -INFINITY;
    uint best_idx = vocab;
    for (uint t = 0u; t < tiles; ++t) {
        float cv = partial_val[base + t];
        uint ci = partial_idx[base + t];
        if (ci < vocab && (cv > best || (cv == best && ci < best_idx))) {
            best = cv;
            best_idx = ci;
        }
    }
    uint out_pos = row_idx * out_stride;
    if (best_idx < vocab) {
        chosen_out[out_pos] = best_idx;
        valid_out[out_pos] = 1u;
    } else {
        chosen_out[out_pos] = 0u;
        valid_out[out_pos] = 0u;
    }
}

// ---------------------------------------------------------------------------
// 4-pass MSB 8-bit Radix-Select for exact Top-K and Top-P cutoffs
// ---------------------------------------------------------------------------
//
// Replaces the O(V log^2 V) full-vocabulary bitonic sort (171 passes per
// filter at V = 248,320) with 4 coalesced 8-bit radix passes over the raw
// score row (Apple7-Apple10+ compatible, <= 2 KiB threadgroup SRAM):
//   - `sample_radix_topk_partial` + `sample_radix_topk_step`: exact k-th
//     largest finite FP32 score in 4 passes.
//   - `sample_radix_topp_partial` + `sample_radix_topp_step`: exact nucleus
//     score boundary using deterministic 64-bit fixed-point mass (`SCALE=2^30`)
//     accumulated with carry-safe 32-bit threadgroup atomics.

constant uint SAMPLE_RADIX_LANES = 256u;
constant uint SAMPLE_RADIX_SIMDGROUPS = SAMPLE_RADIX_LANES / 32u;

inline bool sample_is_finite(float f) {
    return (as_type<uint>(f) & 0x7F800000u) != 0x7F800000u;
}

// Order-preserving descending bijection from finite IEEE-754 float to uint32.
// Larger finite floats map to smaller uint32 keys so bucket 0 holds the largest
// scores. `-0.0f` is canonicalized to `+0.0f` in integer bit-space so Metal
// `-ffast-math` cannot fold away `(f == 0.0f) ? 0.0f : f`.
inline uint sample_float_to_desc_key(float f) {
    uint b = as_type<uint>(f);
    b = ((b & 0x7FFFFFFFu) == 0u) ? 0u : b;
    uint asc = b ^ ((b >> 31u) != 0u ? 0xFFFFFFFFu : 0x80000000u);
    return ~asc;
}

inline float sample_desc_key_to_float(uint desc_key) {
    uint asc = ~desc_key;
    uint b = asc ^ ((asc >> 31u) != 0u ? 0x80000000u : 0xFFFFFFFFu);
    return as_type<float>(b);
}

inline void sample_radix_topp_accumulate(threadgroup atomic_uint* tg_lo,
                                         threadgroup atomic_uint* tg_hi,
                                         uint bucket,
                                         float v,
                                         float offset) {
    float d = v - offset;
    if (!(d >= -21.5f)) {
        return;
    }
    float w = min(exp(d), 1.0f);
    uint q = uint(w * 0x1.0p30f + 0.5f);
    if (q == 0u) {
        return;
    }
    uint old_lo = atomic_fetch_add_explicit(&tg_lo[bucket], q, memory_order_relaxed);
    if (old_lo + q < old_lo) {
        atomic_fetch_add_explicit(&tg_hi[bucket], 1u, memory_order_relaxed);
    }
}

// Exact `ceil(total * top_p)` in 64-bit integer arithmetic without fp64.
// `top_p * 2^32` is an exact exponent shift in float32 for `top_p < 1.0f`.
inline ulong sample_mul_u64_q32_ceil(ulong total, float top_p) {
    if (top_p <= 0.0f) {
        return 1ul;
    }
    if (top_p >= 1.0f) {
        return total;
    }
    ulong p_q32 = ulong(top_p * 0x1.0p32f);
    ulong hi = (total >> 32u) * p_q32;
    ulong lo = (total & 0xFFFFFFFFul) * p_q32;
    ulong prod = hi + (lo >> 32u) + (((lo & 0xFFFFFFFFul) != 0ul) ? 1ul : 0ul);
    return clamp(prod, 1ul, total);
}

// Dispatched as `(tiles, 1, 1)` threadgroups of 256 threads.
// `shape = uint4(vocab, tiles, pass, 0)`.
// `state = [prefix_key, remaining_rank, active, 0]`.
kernel void sample_radix_topk_partial(device const float* scores [[buffer(0)]],
                                      device uint* hist_partial  [[buffer(1)]],
                                      device const uint* state   [[buffer(2)]],
                                      constant uint4& shape      [[buffer(3)]],
                                      uint tile                  [[threadgroup_position_in_grid]],
                                      uint lane                  [[thread_index_in_threadgroup]]) {
    uint vocab = shape.x;
    uint tiles = shape.y;
    uint pass = shape.z;
    if (tile >= tiles || tiles == 0u || lane >= SAMPLE_RADIX_LANES) {
        return;
    }
    if (pass > 0u && state[2] == 0u) {
        return;
    }

    threadgroup atomic_uint tg_hist[256];
    atomic_store_explicit(&tg_hist[lane], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint elems_per_tile = (vocab + tiles - 1u) / tiles;
    uint begin = tile * elems_per_tile;
    uint end = min(begin + elems_per_tile, vocab);
    uint shift = 24u - pass * 8u;

    if (pass == 0u) {
        uint i = begin + lane;
        for (; i + 3u * SAMPLE_RADIX_LANES < end; i += 4u * SAMPLE_RADIX_LANES) {
            float v0 = scores[i];
            float v1 = scores[i + SAMPLE_RADIX_LANES];
            float v2 = scores[i + 2u * SAMPLE_RADIX_LANES];
            float v3 = scores[i + 3u * SAMPLE_RADIX_LANES];
            if (sample_is_finite(v0)) {
                atomic_fetch_add_explicit(&tg_hist[(sample_float_to_desc_key(v0) >> 24u) & 0xFFu], 1u, memory_order_relaxed);
            }
            if (sample_is_finite(v1)) {
                atomic_fetch_add_explicit(&tg_hist[(sample_float_to_desc_key(v1) >> 24u) & 0xFFu], 1u, memory_order_relaxed);
            }
            if (sample_is_finite(v2)) {
                atomic_fetch_add_explicit(&tg_hist[(sample_float_to_desc_key(v2) >> 24u) & 0xFFu], 1u, memory_order_relaxed);
            }
            if (sample_is_finite(v3)) {
                atomic_fetch_add_explicit(&tg_hist[(sample_float_to_desc_key(v3) >> 24u) & 0xFFu], 1u, memory_order_relaxed);
            }
        }
        for (; i < end; i += SAMPLE_RADIX_LANES) {
            float v = scores[i];
            if (sample_is_finite(v)) {
                atomic_fetch_add_explicit(&tg_hist[(sample_float_to_desc_key(v) >> 24u) & 0xFFu], 1u, memory_order_relaxed);
            }
        }
    } else {
        uint prefix_key = state[0];
        uint prefix_mask = (~0u) << (32u - pass * 8u);
        uint i = begin + lane;
        for (; i + 3u * SAMPLE_RADIX_LANES < end; i += 4u * SAMPLE_RADIX_LANES) {
            float v0 = scores[i];
            float v1 = scores[i + SAMPLE_RADIX_LANES];
            float v2 = scores[i + 2u * SAMPLE_RADIX_LANES];
            float v3 = scores[i + 3u * SAMPLE_RADIX_LANES];
            if (sample_is_finite(v0)) {
                uint key = sample_float_to_desc_key(v0);
                if ((key & prefix_mask) == prefix_key) {
                    atomic_fetch_add_explicit(&tg_hist[(key >> shift) & 0xFFu], 1u, memory_order_relaxed);
                }
            }
            if (sample_is_finite(v1)) {
                uint key = sample_float_to_desc_key(v1);
                if ((key & prefix_mask) == prefix_key) {
                    atomic_fetch_add_explicit(&tg_hist[(key >> shift) & 0xFFu], 1u, memory_order_relaxed);
                }
            }
            if (sample_is_finite(v2)) {
                uint key = sample_float_to_desc_key(v2);
                if ((key & prefix_mask) == prefix_key) {
                    atomic_fetch_add_explicit(&tg_hist[(key >> shift) & 0xFFu], 1u, memory_order_relaxed);
                }
            }
            if (sample_is_finite(v3)) {
                uint key = sample_float_to_desc_key(v3);
                if ((key & prefix_mask) == prefix_key) {
                    atomic_fetch_add_explicit(&tg_hist[(key >> shift) & 0xFFu], 1u, memory_order_relaxed);
                }
            }
        }
        for (; i < end; i += SAMPLE_RADIX_LANES) {
            float v = scores[i];
            if (sample_is_finite(v)) {
                uint key = sample_float_to_desc_key(v);
                if ((key & prefix_mask) == prefix_key) {
                    atomic_fetch_add_explicit(&tg_hist[(key >> shift) & 0xFFu], 1u, memory_order_relaxed);
                }
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    hist_partial[tile * 256u + lane] = atomic_load_explicit(&tg_hist[lane], memory_order_relaxed);
}

// Dispatched as 1 threadgroup of 256 threads.
// `shape = uint4(tiles, pass, rank, 0)`.
kernel void sample_radix_topk_step(device const uint* hist_partial [[buffer(0)]],
                                   device uint* state              [[buffer(1)]],
                                   device float* cutoff            [[buffer(2)]],
                                   constant uint4& shape           [[buffer(3)]],
                                   uint lane                       [[thread_index_in_threadgroup]]) {
    uint tiles = shape.x;
    uint pass = shape.y;
    uint rank = shape.z;
    if (lane >= SAMPLE_RADIX_LANES) {
        return;
    }
    uint active = (pass == 0u) ? 1u : state[2];
    if (active == 0u) {
        return;
    }
    // Load prior pass state before the threadgroup barrier so no simdgroup can
    // observe the winning lane's update to `state` in this same pass.
    uint prev_prefix = (pass == 0u) ? 0u : state[0];
    uint target_rank = (pass == 0u) ? rank : state[1];

    uint count = 0u;
    for (uint t = 0u; t < tiles; ++t) {
        count += hist_partial[t * 256u + lane];
    }

    uint sg_incl = simd_prefix_inclusive_sum(count);
    threadgroup uint sg_totals[SAMPLE_RADIX_SIMDGROUPS];
    uint sg = lane >> 5u;
    uint sg_lane = lane & 31u;
    if (sg_lane == 31u) {
        sg_totals[sg] = sg_incl;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sg_offset = 0u;
    for (uint s = 0u; s < sg; ++s) {
        sg_offset += sg_totals[s];
    }
    uint total_all = 0u;
    for (uint s = 0u; s < SAMPLE_RADIX_SIMDGROUPS; ++s) {
        total_all += sg_totals[s];
    }

    uint incl = sg_offset + sg_incl;
    uint excl = incl - count;

    if (pass == 0u && (total_all == 0u || rank >= total_all)) {
        if (lane == 0u) {
            cutoff[0] = -INFINITY;
            state[2] = 0u;
        }
        return;
    }

    if (excl <= target_rank && target_rank < incl) {
        uint shift = 24u - pass * 8u;
        uint next_prefix = prev_prefix | (lane << shift);
        state[0] = next_prefix;
        state[1] = target_rank - excl;
        state[2] = 1u;
        if (pass == 3u) {
            cutoff[0] = sample_desc_key_to_float(next_prefix);
        }
    }
}

// Dispatched as `(tiles, 1, 1)` threadgroups of 256 threads.
// `shape = uint4(vocab, tiles, pass, 0)`.
// `state = [prefix_key, remaining_want_lo, remaining_want_hi, active]`.
kernel void sample_radix_topp_partial(device const float* scores   [[buffer(0)]],
                                      device const float* largest  [[buffer(1)]],
                                      device uint* mass_lo_partial [[buffer(2)]],
                                      device uint* mass_hi_partial [[buffer(3)]],
                                      device const uint* state     [[buffer(4)]],
                                      constant uint4& shape        [[buffer(5)]],
                                      uint tile                    [[threadgroup_position_in_grid]],
                                      uint lane                    [[thread_index_in_threadgroup]]) {
    uint vocab = shape.x;
    uint tiles = shape.y;
    uint pass = shape.z;
    if (tile >= tiles || tiles == 0u || lane >= SAMPLE_RADIX_LANES) {
        return;
    }
    if (pass > 0u && state[3] == 0u) {
        return;
    }

    threadgroup atomic_uint tg_lo[256];
    threadgroup atomic_uint tg_hi[256];
    atomic_store_explicit(&tg_lo[lane], 0u, memory_order_relaxed);
    atomic_store_explicit(&tg_hi[lane], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float offset = largest[0];
    if (sample_is_finite(offset)) {
        uint elems_per_tile = (vocab + tiles - 1u) / tiles;
        uint begin = tile * elems_per_tile;
        uint end = min(begin + elems_per_tile, vocab);
        uint shift = 24u - pass * 8u;

        if (pass == 0u) {
            uint i = begin + lane;
            for (; i + 3u * SAMPLE_RADIX_LANES < end; i += 4u * SAMPLE_RADIX_LANES) {
                float v0 = scores[i];
                float v1 = scores[i + SAMPLE_RADIX_LANES];
                float v2 = scores[i + 2u * SAMPLE_RADIX_LANES];
                float v3 = scores[i + 3u * SAMPLE_RADIX_LANES];
                if (sample_is_finite(v0)) {
                    sample_radix_topp_accumulate(tg_lo, tg_hi, (sample_float_to_desc_key(v0) >> 24u) & 0xFFu, v0, offset);
                }
                if (sample_is_finite(v1)) {
                    sample_radix_topp_accumulate(tg_lo, tg_hi, (sample_float_to_desc_key(v1) >> 24u) & 0xFFu, v1, offset);
                }
                if (sample_is_finite(v2)) {
                    sample_radix_topp_accumulate(tg_lo, tg_hi, (sample_float_to_desc_key(v2) >> 24u) & 0xFFu, v2, offset);
                }
                if (sample_is_finite(v3)) {
                    sample_radix_topp_accumulate(tg_lo, tg_hi, (sample_float_to_desc_key(v3) >> 24u) & 0xFFu, v3, offset);
                }
            }
            for (; i < end; i += SAMPLE_RADIX_LANES) {
                float v = scores[i];
                if (sample_is_finite(v)) {
                    sample_radix_topp_accumulate(tg_lo, tg_hi, (sample_float_to_desc_key(v) >> 24u) & 0xFFu, v, offset);
                }
            }
        } else {
            uint prefix_key = state[0];
            uint prefix_mask = (~0u) << (32u - pass * 8u);
            uint i = begin + lane;
            for (; i + 3u * SAMPLE_RADIX_LANES < end; i += 4u * SAMPLE_RADIX_LANES) {
                float v0 = scores[i];
                float v1 = scores[i + SAMPLE_RADIX_LANES];
                float v2 = scores[i + 2u * SAMPLE_RADIX_LANES];
                float v3 = scores[i + 3u * SAMPLE_RADIX_LANES];
                if (sample_is_finite(v0)) {
                    uint key = sample_float_to_desc_key(v0);
                    if ((key & prefix_mask) == prefix_key) {
                        sample_radix_topp_accumulate(tg_lo, tg_hi, (key >> shift) & 0xFFu, v0, offset);
                    }
                }
                if (sample_is_finite(v1)) {
                    uint key = sample_float_to_desc_key(v1);
                    if ((key & prefix_mask) == prefix_key) {
                        sample_radix_topp_accumulate(tg_lo, tg_hi, (key >> shift) & 0xFFu, v1, offset);
                    }
                }
                if (sample_is_finite(v2)) {
                    uint key = sample_float_to_desc_key(v2);
                    if ((key & prefix_mask) == prefix_key) {
                        sample_radix_topp_accumulate(tg_lo, tg_hi, (key >> shift) & 0xFFu, v2, offset);
                    }
                }
                if (sample_is_finite(v3)) {
                    uint key = sample_float_to_desc_key(v3);
                    if ((key & prefix_mask) == prefix_key) {
                        sample_radix_topp_accumulate(tg_lo, tg_hi, (key >> shift) & 0xFFu, v3, offset);
                    }
                }
            }
            for (; i < end; i += SAMPLE_RADIX_LANES) {
                float v = scores[i];
                if (sample_is_finite(v)) {
                    uint key = sample_float_to_desc_key(v);
                    if ((key & prefix_mask) == prefix_key) {
                        sample_radix_topp_accumulate(tg_lo, tg_hi, (key >> shift) & 0xFFu, v, offset);
                    }
                }
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint dst = tile * 256u + lane;
    mass_lo_partial[dst] = atomic_load_explicit(&tg_lo[lane], memory_order_relaxed);
    mass_hi_partial[dst] = atomic_load_explicit(&tg_hi[lane], memory_order_relaxed);
}

// Dispatched as 1 threadgroup of 256 threads.
// `shape = uint2(tiles, pass)`.
kernel void sample_radix_topp_step(device const uint* mass_lo_partial [[buffer(0)]],
                                   device const uint* mass_hi_partial [[buffer(1)]],
                                   device uint* state                 [[buffer(2)]],
                                   device float* cutoff               [[buffer(3)]],
                                   constant float& top_p              [[buffer(4)]],
                                   constant uint2& shape              [[buffer(5)]],
                                   uint lane                          [[thread_index_in_threadgroup]]) {
    uint tiles = shape.x;
    uint pass = shape.y;
    if (lane >= SAMPLE_RADIX_LANES) {
        return;
    }
    uint active = (pass == 0u) ? 1u : state[3];
    if (active == 0u) {
        return;
    }
    // Load prior pass state before the scan barriers so no simdgroup observes
    // the winning lane's write to `state` in this same pass.
    uint prev_prefix = (pass == 0u) ? 0u : state[0];
    ulong prev_want = (pass == 0u) ? 0ul : ((ulong(state[2]) << 32u) | ulong(state[1]));

    ulong bucket_mass = 0ul;
    for (uint t = 0u; t < tiles; ++t) {
        uint idx = t * 256u + lane;
        bucket_mass += (ulong(mass_hi_partial[idx]) << 32u) | ulong(mass_lo_partial[idx]);
    }

    threadgroup ulong tg_mass[256];
    tg_mass[lane] = bucket_mass;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint offset = 1u; offset < 256u; offset <<= 1u) {
        ulong addend = (lane >= offset) ? tg_mass[lane - offset] : 0ul;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tg_mass[lane] += addend;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    ulong incl = tg_mass[lane];
    ulong excl = incl - bucket_mass;
    ulong total_mass = tg_mass[255];

    if (pass == 0u && total_mass == 0ul) {
        if (lane == 0u) {
            cutoff[0] = -INFINITY;
            state[3] = 0u;
        }
        return;
    }

    ulong remaining_want = (pass == 0u) ? sample_mul_u64_q32_ceil(total_mass, top_p) : prev_want;
    if (excl < remaining_want && remaining_want <= incl) {
        uint shift = 24u - pass * 8u;
        uint next_prefix = prev_prefix | (lane << shift);
        ulong next_want = remaining_want - excl;
        state[0] = next_prefix;
        state[1] = uint(next_want & 0xFFFFFFFFul);
        state[2] = uint(next_want >> 32u);
        state[3] = 1u;
        if (pass == 3u) {
            cutoff[0] = sample_desc_key_to_float(next_prefix);
        }
    }
}

// ---------------------------------------------------------------------------
// Lossless speculative rejection sampling (Leviathan et al., ICML 2023)
// ---------------------------------------------------------------------------

// Multi-threadgroup tiled sum of `exp(scores[i] - largest[0])` over all finite
// surviving entries. Dispatched as `(tiles, 1, 1)` threadgroups of 256 threads
// (`shape = uint2(count, tiles)`), reusing `max_partial` (`tiles` floats).
kernel void sample_exp_sum_partial(device const float* scores  [[buffer(0)]],
                                   device const float* largest [[buffer(1)]],
                                   device float* partial       [[buffer(2)]],
                                   constant uint2& shape       [[buffer(3)]],
                                   uint tile                   [[threadgroup_position_in_grid]],
                                   uint lane                   [[thread_index_in_threadgroup]]) {
    uint count = shape.x;
    uint tiles = shape.y;
    if (tile >= tiles || tiles == 0u || lane >= 256u) {
        return;
    }
    float offset = largest[0];
    if ((as_type<uint>(offset) & 0x7F800000u) == 0x7F800000u) {
        if (lane == 0u) {
            partial[tile] = 0.0f;
        }
        return;
    }
    uint elems_per_tile = (count + tiles - 1u) / tiles;
    uint begin = min(tile * elems_per_tile, count);
    uint end = min(begin + elems_per_tile, count);
    float sum = 0.0f;
    uint i = begin + lane;
    for (; i + 3u * 256u < end; i += 4u * 256u) {
        float v0 = scores[i];
        float v1 = scores[i + 256u];
        float v2 = scores[i + 512u];
        float v3 = scores[i + 768u];
        if ((as_type<uint>(v0) & 0x7F800000u) != 0x7F800000u) {
            sum += exp(v0 - offset);
        }
        if ((as_type<uint>(v1) & 0x7F800000u) != 0x7F800000u) {
            sum += exp(v1 - offset);
        }
        if ((as_type<uint>(v2) & 0x7F800000u) != 0x7F800000u) {
            sum += exp(v2 - offset);
        }
        if ((as_type<uint>(v3) & 0x7F800000u) != 0x7F800000u) {
            sum += exp(v3 - offset);
        }
    }
    for (; i < end; i += 256u) {
        float value = scores[i];
        if ((as_type<uint>(value) & 0x7F800000u) != 0x7F800000u) {
            sum += exp(value - offset);
        }
    }
    sum = simd_sum(sum);
    threadgroup float sg_sum[8];
    uint sg = lane >> 5u;
    uint sg_lane = lane & 31u;
    if (sg_lane == 0u) {
        sg_sum[sg] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = (sg_lane < 8u) ? sg_sum[sg_lane] : 0.0f;
        v = simd_sum(v);
        if (sg_lane == 0u) {
            partial[tile] = v;
        }
    }
}

// Single-simdgroup Leviathan rejection test + sparse residual rewrite.
//
// `meta = uint4(vocab, lanes, draft_token, num_cands)`.
// Writes `accepted_out[0]`:
//   - `1u` if `draft_token` is accepted (`u * draft_prob <= p(draft_token)`).
//   - `0u` if rejected; rewrites `scores[c]` for the `<= 32` drafter candidates
//     to `largest[0] + log(max(0, exp(scores[c] - largest[0]) - Z * q(c)))`
//     (or `-INFINITY` when `<= 0`), leaving all non-candidate tokens (`q = 0`)
//     untouched so the subsequent `sample_draw + argmax` draws exactly from
//     `norm(max(0, p - q))`.
//   - `2u` if the target row has no finite surviving candidates (`NoCandidates`).
kernel void sample_spec_reject(device float* scores             [[buffer(0)]],
                               device const float* largest      [[buffer(1)]],
                               device const float* exp_partial  [[buffer(2)]],
                               device const uint* cand_ids      [[buffer(3)]],
                               device const float* cand_probs   [[buffer(4)]],
                               device uint* accepted_out        [[buffer(5)]],
                               constant uint4& meta             [[buffer(6)]],
                               constant float& draft_prob       [[buffer(7)]],
                               constant ulong& seed             [[buffer(8)]],
                               constant ulong& step             [[buffer(9)]],
                               uint lane                        [[thread_index_in_threadgroup]]) {
    uint vocab = meta.x;
    uint lanes = meta.y;
    uint draft_token = meta.z;
    uint num_cands = meta.w;

    float local_sum = 0.0f;
    for (uint i = lane; i < lanes; i += 32u) {
        local_sum += exp_partial[i];
    }
    float z_sum = simd_sum(local_sum);

    if (lane != 0u) {
        return;
    }

    float max_s = largest[0];
    bool max_finite = (as_type<uint>(max_s) & 0x7F800000u) != 0x7F800000u;
    if (!max_finite || !(z_sum > 0.0f)) {
        accepted_out[0] = 2u;
        return;
    }

    float p_draft = 0.0f;
    if (draft_token < vocab) {
        float s_draft = scores[draft_token];
        if ((as_type<uint>(s_draft) & 0x7F800000u) != 0x7F800000u) {
            p_draft = exp(s_draft - max_s) / z_sum;
        }
    }

    // Independent SplitMix64 uniform draw in `(0, 1)`.
    ulong mixed = seed
        ^ (step * 0x9E3779B97F4A7C15ul)
        ^ 0xA5A5A5A5A5A5A5A5ul;
    ulong z = mixed;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ul;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBul;
    z = z ^ (z >> 31);
    float u = (float(z >> 41) + 0.5f) * 0x1.0p-23f;

    if (p_draft > 0.0f && u * draft_prob <= p_draft) {
        accepted_out[0] = 1u;
        return;
    }

    accepted_out[0] = 0u;
    for (uint j = 0u; j < num_cands; ++j) {
        uint cid = cand_ids[j];
        float qc = cand_probs[j];
        if (cid >= vocab || !(qc > 0.0f)) {
            continue;
        }
        float sc = scores[cid];
        if ((as_type<uint>(sc) & 0x7F800000u) == 0x7F800000u) {
            continue;
        }
        float w = exp(sc - max_s);
        float res = w - z_sum * qc;
        scores[cid] = (res > 0.0f) ? (max_s + log(res)) : -INFINITY;
    }
}

// ---------------------------------------------------------------------------
// Lossless multi-child speculative tree rejection sampling
// (Miao et al., SpecInfer ASPLOS 2024 Theorem 4.1; Leviathan et al., ICML 2023)
// ---------------------------------------------------------------------------

constant uint SPEC_TREE_ALL_REJECTED = 0xFFFFFFFFu;
constant uint SPEC_TREE_NO_CANDIDATES = 0xFFFFFFFEu;

// Copy `scores[cand_ids[lane]]` into `saved_scores[lane]` and mask those
// candidate slots to `-INFINITY` in `scores` (`lane < 32`) so the subsequent
// `sample_exp_sum_partial` accumulates exact non-candidate mass `s_outside`
// without floating-point subtraction cancellation.
kernel void sample_tree_extract_cands(device float* scores            [[buffer(0)]],
                                      device const uint* cand_ids     [[buffer(1)]],
                                      device float* saved_scores      [[buffer(2)]],
                                      constant uint2& meta            [[buffer(3)]],
                                      uint lane                       [[thread_position_in_grid]]) {
    uint vocab = meta.x;
    uint num_cands = meta.y;
    if (lane >= 32u) {
        return;
    }
    float saved = -INFINITY;
    if (lane < num_cands) {
        uint cid = cand_ids[lane];
        if (cid < vocab) {
            saved = scores[cid];
            scores[cid] = -INFINITY;
        }
    }
    saved_scores[lane] = saved;
}

// Single-simdgroup sequential multi-child rejection test + sparse residual
// rewrite in unnormalized weight space (`w = exp(score - max_s)`).
//
// `meta = uint4(vocab, lanes, num_cands, num_children)`.
// `edge_meta[edge_offset + k] = uint2(child_row, child_cand_slot)`.
// `cand_probs[k * 32 + lane]` holds sibling-conditioned proposal probability
// `Q_k(cand_ids[lane])` at child step `k`.
//
// Writes `accepted_out[0]`:
//   - `child_row` when child `k` accepts (`u_k * (s_cur * q_child) <= w_child`).
//   - `SPEC_TREE_ALL_REJECTED` (`0xFFFFFFFFu`) when all proposed children
//     reject; restores `scores[cand_ids[lane]]` to `max_s + log(w_rem)` (or
//     `-INFINITY` when `w_rem <= 0`) so a subsequent `sample_draw + argmax`
//     draws from the exact normalized residual `p_rem` over the full vocabulary.
//   - `SPEC_TREE_NO_CANDIDATES` (`0xFFFFFFFEu`) when zero finite candidates
//     survived target filtering.
kernel void sample_tree_reject(device float* scores             [[buffer(0)]],
                               device const float* largest      [[buffer(1)]],
                               device const float* exp_partial  [[buffer(2)]],
                               device const uint* cand_ids      [[buffer(3)]],
                               device const float* saved_scores [[buffer(4)]],
                               device const float* cand_probs   [[buffer(5)]],
                               device const uint2* edge_meta    [[buffer(6)]],
                               device uint* accepted_out        [[buffer(7)]],
                               constant uint4& meta             [[buffer(8)]],
                               constant uint& edge_offset       [[buffer(9)]],
                               constant ulong& seed             [[buffer(10)]],
                               constant ulong& step             [[buffer(11)]],
                               uint lane                        [[thread_index_in_threadgroup]]) {
    uint vocab = meta.x;
    uint lanes = meta.y;
    uint num_cands = meta.z;
    uint num_children = meta.w;

    float local_sum = 0.0f;
    for (uint i = lane; i < lanes; i += 32u) {
        local_sum += exp_partial[i];
    }
    float s_outside = simd_sum(local_sum);

    float max_s = largest[0];
    bool max_finite = (as_type<uint>(max_s) & 0x7F800000u) != 0x7F800000u;
    if (!max_finite) {
        if (lane == 0u) {
            accepted_out[0] = SPEC_TREE_NO_CANDIDATES;
        }
        return;
    }

    float w_rem = 0.0f;
    uint cid = 0xFFFFFFFFu;
    if (lane < num_cands) {
        cid = cand_ids[lane];
        float sc = saved_scores[lane];
        if (cid < vocab && (as_type<uint>(sc) & 0x7F800000u) != 0x7F800000u) {
            w_rem = exp(sc - max_s);
        }
    }

    float s_init = s_outside + simd_sum(w_rem);
    if (!(s_init > 0.0f)) {
        if (lane == 0u) {
            accepted_out[0] = SPEC_TREE_NO_CANDIDATES;
        }
        return;
    }

    for (uint k = 0u; k < num_children; ++k) {
        float s_cur = s_outside + simd_sum(w_rem);
        if (!(s_cur > 0.0f)) {
            if (lane == 0u) {
                accepted_out[0] = edge_meta[edge_offset + k - 1u].x;
            }
            return;
        }

        uint2 edge = edge_meta[edge_offset + k];
        uint child_row = edge.x;
        uint child_slot = edge.y;
        float q_lane = (lane < num_cands) ? cand_probs[k * 32u + lane] : 0.0f;
        float w_child = simd_broadcast(w_rem, ushort(child_slot));
        float q_child = simd_broadcast(q_lane, ushort(child_slot));

        ulong mixed = seed
            ^ (step * 0x9E3779B97F4A7C15ul)
            ^ (ulong(k) * 0xBF58476D1CE4E5B9ul)
            ^ 0xA5A5A5A5A5A5A5A5ul;
        ulong z = mixed;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ul;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBul;
        z = z ^ (z >> 31);
        float u = (float(z >> 41) + 0.5f) * 0x1.0p-23f;

        if (w_child > 0.0f && q_child > 0.0f && u * (s_cur * q_child) <= w_child) {
            if (lane == 0u) {
                accepted_out[0] = child_row;
            }
            return;
        }

        if (lane < num_cands && q_lane > 0.0f) {
            w_rem = max(0.0f, w_rem - s_cur * q_lane);
        }
    }

    float s_final = s_outside + simd_sum(w_rem);
    if (!(s_final > 0.0f)) {
        if (lane == 0u && num_children > 0u) {
            accepted_out[0] = edge_meta[edge_offset + num_children - 1u].x;
        }
        return;
    }

    if (lane == 0u) {
        accepted_out[0] = SPEC_TREE_ALL_REJECTED;
    }
    if (lane < num_cands && cid < vocab) {
        scores[cid] = (w_rem > 0.0f) ? (max_s + log(w_rem)) : -INFINITY;
    }
}

// ---------------------------------------------------------------------------
// Fused batched top_k <= 32 sampling and multi-child tree rejection
// ---------------------------------------------------------------------------
//
// Two-dispatch batched path for `1 <= top_k <= 32`, `temperature > 0`, and
// neutral dynamic penalties across `rows <= 32` rows simultaneously:
//   1. `sample_topk32_partial`: dispatches `(tiles, rows)` threadgroups of 256
//      threads. Each threadgroup scans its slice of `logits[row, :]` once
//      (applying banned mask and temperature division), maintains a register-
//      resident 32-lane sorted top-K per simdgroup with fast threshold skip,
//      merges the 8 simdgroups, and emits `[rows, tiles, 32]` candidate pairs
//      plus `partial_excl_max[rows, tiles]`.
//   2. `sample_topk32_tree_reject`: dispatches `(1, rows)` threadgroups of 256
//      threads. Merges the `tiles` sorted lists per row into the exact global
//      top-K (`<= 32`). When no excluded score ties `cutoff = top[top_k - 1]`,
//      applies exact `top_p`, `min_p`, multi-child rejection sampling, and
//      Gumbel bonus/residual draw directly in simdgroup 0 without touching
//      global logits again. On a rare exact boundary tie (`excl_max >= cutoff`),
//      all 256 threads scan the row once in parallel to count and draw over all
//      tied tokens so output matches the full-vocabulary reference bit-for-bit.

constant uint SAMPLE_TOPK32_LANES = 256u;
constant uint SAMPLE_TOPK32_SIMDGROUPS = SAMPLE_TOPK32_LANES / 32u;

inline float sample_canonicalize_zero(float f) {
    uint b = as_type<uint>(f);
    return ((b & 0x7FFFFFFFu) == 0u) ? 0.0f : f;
}

inline uint sample_simd_ballot32(bool pred) {
    return uint(simd_vote::vote_t(simd_ballot(pred)));
}

inline float sample_draw_unit(ulong seed, ulong step, uint index) {
    ulong mixed = seed
        ^ (step * 0x9E3779B97F4A7C15ul)
        ^ (ulong(index) * 0xBF58476D1CE4E5B9ul);
    ulong z = mixed;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ul;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBul;
    z = z ^ (z >> 31);
    return (float(z >> 41) + 0.5f) * 0x1.0p-23f;
}

inline float sample_tree_reject_unit(ulong seed, ulong step, uint child_ord) {
    ulong mixed = seed
        ^ (step * 0x9E3779B97F4A7C15ul)
        ^ (ulong(child_ord) * 0xBF58476D1CE4E5B9ul)
        ^ 0xA5A5A5A5A5A5A5A5ul;
    ulong z = mixed;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ul;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBul;
    z = z ^ (z >> 31);
    return (float(z >> 41) + 0.5f) * 0x1.0p-23f;
}

inline void sample_simd_topk_insert(thread float& sg_val,
                                    thread uint& sg_idx,
                                    thread float& sg_excl_max,
                                    uint sg_lane,
                                    uint k,
                                    float cv,
                                    uint ci) {
    float last_val = simd_broadcast(sg_val, ushort(k - 1u));
    uint last_idx = simd_broadcast(sg_idx, ushort(k - 1u));
    bool beats_last = (cv > last_val) || (cv == last_val && ci < last_idx);
    if (!beats_last) {
        if (cv == last_val && cv > sg_excl_max) {
            sg_excl_max = cv;
        }
        return;
    }
    if (sample_is_finite(last_val) && last_val > sg_excl_max) {
        sg_excl_max = last_val;
    }
    bool goes_before = (cv > sg_val) || (cv == sg_val && ci < sg_idx);
    float up_val = simd_shuffle_up(sg_val, 1u);
    uint up_idx = simd_shuffle_up(sg_idx, 1u);
    uint prev_before_u = simd_shuffle_up(uint(goes_before), 1u);
    bool prev_before = (sg_lane > 0u) && (prev_before_u != 0u);
    if (goes_before) {
        if (!prev_before) {
            sg_val = cv;
            sg_idx = ci;
        } else {
            sg_val = up_val;
            sg_idx = up_idx;
        }
    }
}

inline void sample_simd_process_candidate(thread float& sg_val,
                                          thread uint& sg_idx,
                                          thread float& sg_excl_max,
                                          uint sg_lane,
                                          uint k,
                                          bool valid,
                                          float v,
                                          uint idx) {
    float thresh = simd_broadcast(sg_val, ushort(k - 1u));
    uint thresh_idx = simd_broadcast(sg_idx, ushort(k - 1u));
    bool need = valid && (v > thresh
        || (v == thresh && (idx < thresh_idx || v > sg_excl_max)));
    uint mask = sample_simd_ballot32(need);
    while (mask != 0u) {
        uint src = ctz(mask);
        mask &= mask - 1u;
        float cv = simd_broadcast(v, ushort(src));
        uint ci = simd_broadcast(idx, ushort(src));
        sample_simd_topk_insert(sg_val, sg_idx, sg_excl_max, sg_lane, k, cv, ci);
    }
}

inline void sample_simd_argmax(thread float& best_val, thread uint& best_idx) {
    for (uint offset = 16u; offset > 0u; offset >>= 1u) {
        float ov = simd_shuffle_xor(best_val, offset);
        uint oi = simd_shuffle_xor(best_idx, offset);
        if (ov > best_val || (ov == best_val && oi < best_idx)) {
            best_val = ov;
            best_idx = oi;
        }
    }
}

// Pass 1: batched per-tile top-K (`1 <= K <= 32`) extraction across `rows` rows.
// Dispatched as `(tiles, rows)` threadgroups of 256 threads.
// `meta0 = uint4(vocab, rows, tiles, top_k)`.
kernel void sample_topk32_partial(device const float* logits   [[buffer(0)]],
                                  device const uint* banned    [[buffer(1)]],
                                  device float* partial_val    [[buffer(2)]],
                                  device uint* partial_idx     [[buffer(3)]],
                                  device float* partial_excl   [[buffer(4)]],
                                  constant uint4& meta0        [[buffer(5)]],
                                  constant uint& has_banned    [[buffer(6)]],
                                  constant float& temperature  [[buffer(7)]],
                                  uint2 gid                    [[threadgroup_position_in_grid]],
                                  uint lane                    [[thread_index_in_threadgroup]]) {
    uint vocab = meta0.x;
    uint rows = meta0.y;
    uint tiles = meta0.z;
    uint k = meta0.w;
    uint tile = gid.x;
    uint row_idx = gid.y;
    if (tile >= tiles || row_idx >= rows || vocab == 0u || tiles == 0u
        || k == 0u || k > 32u || lane >= SAMPLE_TOPK32_LANES) {
        return;
    }

    uint elems_per_tile = (vocab + tiles - 1u) / tiles;
    uint begin = min(tile * elems_per_tile, vocab);
    uint end = min(begin + elems_per_tile, vocab);
    uint tile_len = end - begin;
    device const float* row = logits + ulong(row_idx) * ulong(vocab);

    uint sg = lane >> 5u;
    uint sg_lane = lane & 31u;
    float sg_val = -INFINITY;
    uint sg_idx = vocab;
    float sg_excl_max = -INFINITY;

    uint base = 0u;
    if (has_banned == 0u) {
        for (; base + 4u * SAMPLE_TOPK32_LANES <= tile_len; base += 4u * SAMPLE_TOPK32_LANES) {
            uint i0 = begin + base + lane;
            uint i1 = i0 + SAMPLE_TOPK32_LANES;
            uint i2 = i0 + 2u * SAMPLE_TOPK32_LANES;
            uint i3 = i0 + 3u * SAMPLE_TOPK32_LANES;
            float v0 = sample_canonicalize_zero(row[i0] / temperature);
            float v1 = sample_canonicalize_zero(row[i1] / temperature);
            float v2 = sample_canonicalize_zero(row[i2] / temperature);
            float v3 = sample_canonicalize_zero(row[i3] / temperature);
            sample_simd_process_candidate(sg_val, sg_idx, sg_excl_max, sg_lane, k, sample_is_finite(v0), v0, i0);
            sample_simd_process_candidate(sg_val, sg_idx, sg_excl_max, sg_lane, k, sample_is_finite(v1), v1, i1);
            sample_simd_process_candidate(sg_val, sg_idx, sg_excl_max, sg_lane, k, sample_is_finite(v2), v2, i2);
            sample_simd_process_candidate(sg_val, sg_idx, sg_excl_max, sg_lane, k, sample_is_finite(v3), v3, i3);
        }
        for (; base < tile_len; base += SAMPLE_TOPK32_LANES) {
            uint i = begin + base + lane;
            bool valid = false;
            float v = -INFINITY;
            if (i < end) {
                v = sample_canonicalize_zero(row[i] / temperature);
                valid = sample_is_finite(v);
            }
            sample_simd_process_candidate(sg_val, sg_idx, sg_excl_max, sg_lane, k, valid, v, i);
        }
    } else {
        for (; base + 4u * SAMPLE_TOPK32_LANES <= tile_len; base += 4u * SAMPLE_TOPK32_LANES) {
            uint i0 = begin + base + lane;
            uint i1 = i0 + SAMPLE_TOPK32_LANES;
            uint i2 = i0 + 2u * SAMPLE_TOPK32_LANES;
            uint i3 = i0 + 3u * SAMPLE_TOPK32_LANES;
            bool ok0 = (((banned[i0 >> 5u] >> (i0 & 31u)) & 1u) == 0u);
            bool ok1 = (((banned[i1 >> 5u] >> (i1 & 31u)) & 1u) == 0u);
            bool ok2 = (((banned[i2 >> 5u] >> (i2 & 31u)) & 1u) == 0u);
            bool ok3 = (((banned[i3 >> 5u] >> (i3 & 31u)) & 1u) == 0u);
            float v0 = ok0 ? sample_canonicalize_zero(row[i0] / temperature) : -INFINITY;
            float v1 = ok1 ? sample_canonicalize_zero(row[i1] / temperature) : -INFINITY;
            float v2 = ok2 ? sample_canonicalize_zero(row[i2] / temperature) : -INFINITY;
            float v3 = ok3 ? sample_canonicalize_zero(row[i3] / temperature) : -INFINITY;
            sample_simd_process_candidate(sg_val, sg_idx, sg_excl_max, sg_lane, k, ok0 && sample_is_finite(v0), v0, i0);
            sample_simd_process_candidate(sg_val, sg_idx, sg_excl_max, sg_lane, k, ok1 && sample_is_finite(v1), v1, i1);
            sample_simd_process_candidate(sg_val, sg_idx, sg_excl_max, sg_lane, k, ok2 && sample_is_finite(v2), v2, i2);
            sample_simd_process_candidate(sg_val, sg_idx, sg_excl_max, sg_lane, k, ok3 && sample_is_finite(v3), v3, i3);
        }
        for (; base < tile_len; base += SAMPLE_TOPK32_LANES) {
            uint i = begin + base + lane;
            bool valid = false;
            float v = -INFINITY;
            if (i < end && (((banned[i >> 5u] >> (i & 31u)) & 1u) == 0u)) {
                v = sample_canonicalize_zero(row[i] / temperature);
                valid = sample_is_finite(v);
            }
            sample_simd_process_candidate(sg_val, sg_idx, sg_excl_max, sg_lane, k, valid, v, i);
        }
    }

    threadgroup float tg_val[SAMPLE_TOPK32_SIMDGROUPS * 32u];
    threadgroup uint tg_idx[SAMPLE_TOPK32_SIMDGROUPS * 32u];
    threadgroup float tg_excl[SAMPLE_TOPK32_SIMDGROUPS];
    tg_val[sg * 32u + sg_lane] = sg_val;
    tg_idx[sg * 32u + sg_lane] = sg_idx;
    if (sg_lane == 0u) {
        tg_excl[sg] = sg_excl_max;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        for (uint s = 1u; s < SAMPLE_TOPK32_SIMDGROUPS; ++s) {
            float se = tg_excl[s];
            if (sample_is_finite(se) && se > sg_excl_max) {
                sg_excl_max = se;
            }
            uint s_base = s * 32u;
            for (uint j = 0u; j < k; ++j) {
                float cv = tg_val[s_base + j];
                uint ci = tg_idx[s_base + j];
                float thresh = simd_broadcast(sg_val, ushort(k - 1u));
                if (!sample_is_finite(cv) || cv < thresh) {
                    break;
                }
                sample_simd_topk_insert(sg_val, sg_idx, sg_excl_max, sg_lane, k, cv, ci);
            }
        }
        uint dst_slot = row_idx * tiles + tile;
        uint dst_base = dst_slot * 32u;
        partial_val[dst_base + sg_lane] = (sg_lane < k) ? sg_val : -INFINITY;
        partial_idx[dst_base + sg_lane] = (sg_lane < k) ? sg_idx : vocab;
        if (sg_lane == 0u) {
            partial_excl[dst_slot] = sg_excl_max;
        }
    }
}

// Pass 2: batched merge, exact `top_p` / `min_p`, multi-child tree rejection,
// and Gumbel residual/bonus draw across `rows` rows.
// Dispatched as `(1, rows)` threadgroups of 256 threads.
// `meta0 = uint4(vocab, rows, tiles, top_k)`.
// `meta1 = uint4(has_banned, out_stride_u32, mode_flags, 0)`:
//   - bit 0 of `mode_flags`: `1` = tree rejection mode, `0` = leaf-only draw
//   - bit 1 of `mode_flags`: `1` = read `row_steps[row_idx]`, `0` = `base_step + row_idx`
// `fparams = float3(temperature, top_p, min_p)`.
kernel void sample_topk32_tree_reject(device const float* logits      [[buffer(0)]],
                                      device const uint* banned       [[buffer(1)]],
                                      device const float* partial_val [[buffer(2)]],
                                      device const uint* partial_idx  [[buffer(3)]],
                                      device const float* partial_excl [[buffer(4)]],
                                      device const uint* cand_ids     [[buffer(5)]],
                                      device const float* cand_probs  [[buffer(6)]],
                                      device const uint2* edge_meta   [[buffer(7)]],
                                      device const uint4* row_meta    [[buffer(8)]],
                                      device const ulong* row_steps   [[buffer(9)]],
                                      device uint* chosen_out         [[buffer(10)]],
                                      device uint* valid_out          [[buffer(11)]],
                                      device uint* accepted_out       [[buffer(12)]],
                                      constant uint4& meta0           [[buffer(13)]],
                                      constant uint4& meta1           [[buffer(14)]],
                                      constant float3& fparams        [[buffer(15)]],
                                      constant ulong& seed            [[buffer(16)]],
                                      constant ulong& base_step       [[buffer(17)]],
                                      uint2 gid                       [[threadgroup_position_in_grid]],
                                      uint lane                       [[thread_index_in_threadgroup]]) {
    uint vocab = meta0.x;
    uint rows = meta0.y;
    uint tiles = meta0.z;
    uint k = meta0.w;
    uint row_idx = gid.y;
    if (row_idx >= rows || vocab == 0u || tiles == 0u || k == 0u || k > 32u
        || lane >= SAMPLE_TOPK32_LANES) {
        return;
    }

    uint has_banned = meta1.x;
    uint out_stride = meta1.y;
    uint mode_flags = meta1.z;
    bool is_tree_mode = (mode_flags & 1u) != 0u;
    bool use_step_buf = (mode_flags & 2u) != 0u;
    bool use_depth_step = (mode_flags & 4u) != 0u;
    float temperature = fparams.x;
    float top_p = fparams.y;
    float min_p = fparams.z;

    uint out_pos = row_idx * out_stride;

    uint num_cands = 0u;
    uint num_children = 0u;
    uint edge_offset = 0u;
    uint row_depth = 0u;
    if (is_tree_mode) {
        uint4 rm = row_meta[row_idx];
        num_cands = rm.x;
        num_children = rm.y;
        edge_offset = rm.z;
        row_depth = rm.w;
    }

    ulong step = (is_tree_mode && use_depth_step)
        ? (base_step + ulong(row_depth))
        : (use_step_buf ? row_steps[row_idx] : (base_step + ulong(row_idx)));

    uint sg = lane >> 5u;
    uint sg_lane = lane & 31u;

    threadgroup float tg_top_val[32];
    threadgroup uint tg_top_idx[32];
    threadgroup uint tg_cands[32];
    threadgroup uint tg_cand_is_tie[32];
    threadgroup uint tg_state[2];

    if (sg == 0u) {
        float sg_val = -INFINITY;
        uint sg_idx = vocab;
        float sg_excl_max = -INFINITY;

        for (uint t = 0u; t < tiles; ++t) {
            uint slot = row_idx * tiles + t;
            float te = partial_excl[slot];
            if (sample_is_finite(te) && te > sg_excl_max) {
                sg_excl_max = te;
            }
            uint p_base = slot * 32u;
            for (uint j = 0u; j < k; ++j) {
                float cv = partial_val[p_base + j];
                uint ci = partial_idx[p_base + j];
                float thresh = simd_broadcast(sg_val, ushort(k - 1u));
                if (!sample_is_finite(cv) || cv < thresh) {
                    break;
                }
                sample_simd_topk_insert(sg_val, sg_idx, sg_excl_max, sg_lane, k, cv, ci);
            }
        }

        uint finite_mask = sample_simd_ballot32(sg_lane < k && sample_is_finite(sg_val));
        uint n = popcount(finite_mask);
        float topk_cut = simd_broadcast(sg_val, ushort(k - 1u));
        uint tie_flag = (n == k && sample_is_finite(sg_excl_max) && sg_excl_max >= topk_cut) ? 1u : 0u;

        tg_top_val[sg_lane] = sg_val;
        tg_top_idx[sg_lane] = sg_idx;
        if (num_children > 0u) {
            tg_cands[sg_lane] = (sg_lane < num_cands) ? cand_ids[row_idx * 32u + sg_lane] : 0xFFFFFFFFu;
        }
        tg_cand_is_tie[sg_lane] = 0u;
        if (sg_lane == 0u) {
            tg_state[0] = n;
            tg_state[1] = tie_flag;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint n = tg_state[0];
    if (n == 0u) {
        if (lane == 0u) {
            chosen_out[out_pos] = 0u;
            valid_out[out_pos] = 0u;
            if (is_tree_mode) {
                accepted_out[out_pos] = SPEC_TREE_NO_CANDIDATES;
            }
        }
        return;
    }

    // Fast path: zero boundary ties outside the global top-K survivors.
    if (tg_state[1] == 0u) {
        if (sg != 0u) {
            return;
        }
        float val = (sg_lane < n) ? tg_top_val[sg_lane] : -INFINITY;
        uint tok = (sg_lane < n) ? tg_top_idx[sg_lane] : vocab;
        bool alive = (sg_lane < n);
        float largest = tg_top_val[0];

        // Exact top_p nucleus filter over sorted survivors `0..n`.
        float w = alive ? exp(val - largest) : 0.0f;
        if (top_p < 1.0f && n > 1u) {
            float total_w = simd_sum(w);
            if (total_w > 0.0f) {
                float want = top_p * total_w;
                float incl = simd_prefix_inclusive_sum(w);
                uint reach_mask = sample_simd_ballot32(alive && incl >= want);
                uint boundary = (reach_mask != 0u) ? ctz(reach_mask) : (n - 1u);
                float topp_cut = simd_broadcast(val, ushort(boundary));
                if (alive && val < topp_cut) {
                    alive = false;
                    val = -INFINITY;
                    w = 0.0f;
                }
            }
        }

        // Exact min_p filter in logit domain.
        if (min_p > 0.0f) {
            float floor_score = largest + log(min_p);
            if (alive && val < floor_score) {
                alive = false;
                val = -INFINITY;
                w = 0.0f;
            }
        }

        // Leaf node (or non-tree draw): direct Gumbel-max over alive lanes.
        if (num_children == 0u) {
            float g = alive ? (val - log(-log(sample_draw_unit(seed, step, tok)))) : -INFINITY;
            uint g_idx = alive ? tok : vocab;
            sample_simd_argmax(g, g_idx);
            if (sg_lane == 0u) {
                if (g_idx < vocab) {
                    chosen_out[out_pos] = g_idx;
                    valid_out[out_pos] = 1u;
                    if (is_tree_mode) {
                        accepted_out[out_pos] = SPEC_TREE_ALL_REJECTED;
                    }
                } else {
                    chosen_out[out_pos] = 0u;
                    valid_out[out_pos] = 0u;
                    if (is_tree_mode) {
                        accepted_out[out_pos] = SPEC_TREE_NO_CANDIDATES;
                    }
                }
            }
            return;
        }

        // Internal tree node: exact multi-child sequential rejection sampling.
        float w_rem = w;
        float s_init = simd_sum(w_rem);
        if (!(s_init > 0.0f)) {
            if (sg_lane == 0u) {
                accepted_out[out_pos] = SPEC_TREE_NO_CANDIDATES;
                chosen_out[out_pos] = 0u;
                valid_out[out_pos] = 0u;
            }
            return;
        }

        uint my_cand_slot = 0xFFFFFFFFu;
        if (alive) {
            for (uint c = 0u; c < num_cands; ++c) {
                if (tg_cands[c] == tok) {
                    my_cand_slot = c;
                    break;
                }
            }
        }

        for (uint ch = 0u; ch < num_children; ++ch) {
            float s_cur = simd_sum(w_rem);
            if (!(s_cur > 0.0f)) {
                if (sg_lane == 0u) {
                    accepted_out[out_pos] = edge_meta[edge_offset + ch - 1u].x;
                    chosen_out[out_pos] = 0u;
                    valid_out[out_pos] = 0u;
                }
                return;
            }

            uint2 edge = edge_meta[edge_offset + ch];
            uint child_row = edge.x;
            uint child_slot = edge.y;
            float q_child = cand_probs[(edge_offset + ch) * 32u + child_slot];
            float w_child = simd_sum((my_cand_slot == child_slot) ? w_rem : 0.0f);
            float u = sample_tree_reject_unit(seed, step, ch);
            if (w_child > 0.0f && q_child > 0.0f && u * (s_cur * q_child) <= w_child) {
                if (sg_lane == 0u) {
                    accepted_out[out_pos] = child_row;
                    chosen_out[out_pos] = 0u;
                    valid_out[out_pos] = 0u;
                }
                return;
            }

            if (my_cand_slot != 0xFFFFFFFFu) {
                float q_mine = cand_probs[(edge_offset + ch) * 32u + my_cand_slot];
                if (q_mine > 0.0f) {
                    w_rem = max(0.0f, w_rem - s_cur * q_mine);
                }
            }
        }

        float s_final = simd_sum(w_rem);
        if (!(s_final > 0.0f)) {
            if (sg_lane == 0u) {
                accepted_out[out_pos] = edge_meta[edge_offset + num_children - 1u].x;
                chosen_out[out_pos] = 0u;
                valid_out[out_pos] = 0u;
            }
            return;
        }

        bool res_alive = alive && (w_rem > 0.0f);
        float res_g = -INFINITY;
        uint res_idx = vocab;
        if (res_alive) {
            float base_score = (my_cand_slot != 0xFFFFFFFFu) ? (largest + log(w_rem)) : val;
            res_g = base_score - log(-log(sample_draw_unit(seed, step, tok)));
            res_idx = tok;
        }
        sample_simd_argmax(res_g, res_idx);
        if (sg_lane == 0u) {
            if (res_idx < vocab) {
                accepted_out[out_pos] = SPEC_TREE_ALL_REJECTED;
                chosen_out[out_pos] = res_idx;
                valid_out[out_pos] = 1u;
            } else {
                accepted_out[out_pos] = edge_meta[edge_offset + num_children - 1u].x;
                chosen_out[out_pos] = 0u;
                valid_out[out_pos] = 0u;
            }
        }
        return;
    }

    // Rare exact boundary-tie fallback (`excl_max >= top[k - 1]`):
    // Every surviving token after `top_k` either lies in the strict prefix
    // `tg_top_val[0..strict_count] > topk_cut` or equals `topk_cut` exactly.
    // All 256 threads scan the row once in parallel to count non-candidate ties,
    // mark candidate ties, and compute the exact Gumbel winner among non-candidate ties.
    float largest = tg_top_val[0];
    float topk_cut = tg_top_val[k - 1u];
    uint strict_count = 0u;
    while (strict_count < k && tg_top_val[strict_count] > topk_cut) {
        strict_count += 1u;
    }

    device const float* row = logits + ulong(row_idx) * ulong(vocab);
    uint local_non_cand_ties = 0u;
    float local_best_g = -INFINITY;
    uint local_best_idx = vocab;

    for (uint base = 0u; base < vocab; base += SAMPLE_TOPK32_LANES) {
        uint i = base + lane;
        if (i < vocab) {
            bool unbanned = (has_banned == 0u) || (((banned[i >> 5u] >> (i & 31u)) & 1u) == 0u);
            if (unbanned) {
                float v = sample_canonicalize_zero(row[i] / temperature);
                if (sample_is_finite(v) && v == topk_cut) {
                    bool is_cand = false;
                    if (num_children > 0u) {
                        for (uint c = 0u; c < num_cands; ++c) {
                            if (tg_cands[c] == i) {
                                tg_cand_is_tie[c] = 1u;
                                is_cand = true;
                                break;
                            }
                        }
                    }
                    if (!is_cand) {
                        local_non_cand_ties += 1u;
                        float g = topk_cut - log(-log(sample_draw_unit(seed, step, i)));
                        if (g > local_best_g || (g == local_best_g && i < local_best_idx)) {
                            local_best_g = g;
                            local_best_idx = i;
                        }
                    }
                }
            }
        }
    }

    uint sg_ties = simd_sum(local_non_cand_ties);
    sample_simd_argmax(local_best_g, local_best_idx);

    threadgroup uint tg_sg_ties[SAMPLE_TOPK32_SIMDGROUPS];
    threadgroup float tg_sg_g[SAMPLE_TOPK32_SIMDGROUPS];
    threadgroup uint tg_sg_idx[SAMPLE_TOPK32_SIMDGROUPS];
    if (sg_lane == 0u) {
        tg_sg_ties[sg] = sg_ties;
        tg_sg_g[sg] = local_best_g;
        tg_sg_idx[sg] = local_best_idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg != 0u) {
        return;
    }

    uint non_cand_ties = simd_sum((sg_lane < SAMPLE_TOPK32_SIMDGROUPS) ? tg_sg_ties[sg_lane] : 0u);
    float best_tie_g = (sg_lane < SAMPLE_TOPK32_SIMDGROUPS) ? tg_sg_g[sg_lane] : -INFINITY;
    uint best_tie_idx = (sg_lane < SAMPLE_TOPK32_SIMDGROUPS) ? tg_sg_idx[sg_lane] : vocab;
    sample_simd_argmax(best_tie_g, best_tie_idx);
    best_tie_g = simd_broadcast(best_tie_g, 0u);
    best_tie_idx = simd_broadcast(best_tie_idx, 0u);

    uint cand_tie_count = simd_sum((sg_lane < num_cands) ? tg_cand_is_tie[sg_lane] : 0u);

    float s_val = (sg_lane < strict_count) ? tg_top_val[sg_lane] : -INFINITY;
    uint s_tok = (sg_lane < strict_count) ? tg_top_idx[sg_lane] : vocab;
    float s_w = (sg_lane < strict_count) ? exp(s_val - largest) : 0.0f;
    float w_tie = exp(topk_cut - largest);
    float strict_sum = simd_sum(s_w);
    float total_w = strict_sum + float(non_cand_ties + cand_tie_count) * w_tie;

    float eff_cut = topk_cut;
    if (top_p < 1.0f && total_w > 0.0f && strict_count > 0u) {
        float want = top_p * total_w;
        float incl = simd_prefix_inclusive_sum(s_w);
        uint reach_mask = sample_simd_ballot32(sg_lane < strict_count && incl >= want);
        if (reach_mask != 0u) {
            uint boundary = ctz(reach_mask);
            eff_cut = simd_broadcast(s_val, ushort(boundary));
        }
    }
    if (min_p > 0.0f) {
        float floor_score = largest + log(min_p);
        eff_cut = max(eff_cut, floor_score);
    }

    bool ties_survive = !(topk_cut < eff_cut);
    bool s_alive = (sg_lane < strict_count) && !(s_val < eff_cut);

    if (num_children == 0u) {
        float g = s_alive ? (s_val - log(-log(sample_draw_unit(seed, step, s_tok)))) : -INFINITY;
        uint g_idx = s_alive ? s_tok : vocab;
        sample_simd_argmax(g, g_idx);
        if (sg_lane == 0u) {
            if (ties_survive && best_tie_idx < vocab
                && (best_tie_g > g || (best_tie_g == g && best_tie_idx < g_idx))) {
                g = best_tie_g;
                g_idx = best_tie_idx;
            }
            if (g_idx < vocab) {
                chosen_out[out_pos] = g_idx;
                valid_out[out_pos] = 1u;
                if (is_tree_mode) {
                    accepted_out[out_pos] = SPEC_TREE_ALL_REJECTED;
                }
            } else {
                chosen_out[out_pos] = 0u;
                valid_out[out_pos] = 0u;
                if (is_tree_mode) {
                    accepted_out[out_pos] = SPEC_TREE_NO_CANDIDATES;
                }
            }
        }
        return;
    }

    // Internal node under boundary tie: track `w_rem_cand` per candidate lane `c < num_cands`
    // and `s_outside` across all non-candidate surviving strict + tie tokens.
    bool s_is_cand = false;
    if (s_alive) {
        for (uint c = 0u; c < num_cands; ++c) {
            if (tg_cands[c] == s_tok) {
                s_is_cand = true;
                break;
            }
        }
    }
    float s_outside_strict = simd_sum((s_alive && !s_is_cand) ? s_w : 0.0f);
    float s_outside = s_outside_strict + (ties_survive ? (float(non_cand_ties) * w_tie) : 0.0f);

    float w_rem_cand = 0.0f;
    uint my_cid = (sg_lane < num_cands) ? tg_cands[sg_lane] : 0xFFFFFFFFu;
    if (sg_lane < num_cands && my_cid < vocab) {
        bool found_strict = false;
        for (uint j = 0u; j < strict_count; ++j) {
            if (tg_top_idx[j] == my_cid) {
                float sc = tg_top_val[j];
                if (!(sc < eff_cut)) {
                    w_rem_cand = exp(sc - largest);
                }
                found_strict = true;
                break;
            }
        }
        if (!found_strict && ties_survive && tg_cand_is_tie[sg_lane] != 0u) {
            w_rem_cand = w_tie;
        }
    }

    float s_init = s_outside + simd_sum(w_rem_cand);
    if (!(s_init > 0.0f)) {
        if (sg_lane == 0u) {
            accepted_out[out_pos] = SPEC_TREE_NO_CANDIDATES;
            chosen_out[out_pos] = 0u;
            valid_out[out_pos] = 0u;
        }
        return;
    }

    for (uint ch = 0u; ch < num_children; ++ch) {
        float s_cur = s_outside + simd_sum(w_rem_cand);
        if (!(s_cur > 0.0f)) {
            if (sg_lane == 0u) {
                accepted_out[out_pos] = edge_meta[edge_offset + ch - 1u].x;
                chosen_out[out_pos] = 0u;
                valid_out[out_pos] = 0u;
            }
            return;
        }

        uint2 edge = edge_meta[edge_offset + ch];
        uint child_row = edge.x;
        uint child_slot = edge.y;
        float q_lane = (sg_lane < num_cands) ? cand_probs[(edge_offset + ch) * 32u + sg_lane] : 0.0f;
        float w_child = simd_broadcast(w_rem_cand, ushort(child_slot));
        float q_child = simd_broadcast(q_lane, ushort(child_slot));
        float u = sample_tree_reject_unit(seed, step, ch);
        if (w_child > 0.0f && q_child > 0.0f && u * (s_cur * q_child) <= w_child) {
            if (sg_lane == 0u) {
                accepted_out[out_pos] = child_row;
                chosen_out[out_pos] = 0u;
                valid_out[out_pos] = 0u;
            }
            return;
        }

        if (sg_lane < num_cands && q_lane > 0.0f) {
            w_rem_cand = max(0.0f, w_rem_cand - s_cur * q_lane);
        }
    }

    float s_final = s_outside + simd_sum(w_rem_cand);
    if (!(s_final > 0.0f)) {
        if (sg_lane == 0u) {
            accepted_out[out_pos] = edge_meta[edge_offset + num_children - 1u].x;
            chosen_out[out_pos] = 0u;
            valid_out[out_pos] = 0u;
        }
        return;
    }

    // Compete residual candidates, non-candidate strict tokens, and non-candidate ties.
    float cand_g = -INFINITY;
    uint cand_idx = vocab;
    if (sg_lane < num_cands && my_cid < vocab && w_rem_cand > 0.0f) {
        cand_g = (largest + log(w_rem_cand)) - log(-log(sample_draw_unit(seed, step, my_cid)));
        cand_idx = my_cid;
    }
    sample_simd_argmax(cand_g, cand_idx);

    float out_g = (s_alive && !s_is_cand)
        ? (s_val - log(-log(sample_draw_unit(seed, step, s_tok))))
        : -INFINITY;
    uint out_idx = (s_alive && !s_is_cand) ? s_tok : vocab;
    sample_simd_argmax(out_g, out_idx);

    if (sg_lane == 0u) {
        float win_g = cand_g;
        uint win_idx = cand_idx;
        if (out_idx < vocab && (out_g > win_g || (out_g == win_g && out_idx < win_idx))) {
            win_g = out_g;
            win_idx = out_idx;
        }
        if (ties_survive && best_tie_idx < vocab
            && (best_tie_g > win_g || (best_tie_g == win_g && best_tie_idx < win_idx))) {
            win_g = best_tie_g;
            win_idx = best_tie_idx;
        }
        if (win_idx < vocab) {
            accepted_out[out_pos] = SPEC_TREE_ALL_REJECTED;
            chosen_out[out_pos] = win_idx;
            valid_out[out_pos] = 1u;
        } else {
            accepted_out[out_pos] = edge_meta[edge_offset + num_children - 1u].x;
            chosen_out[out_pos] = 0u;
            valid_out[out_pos] = 0u;
        }
    }
}

// ---------------------------------------------------------------------------
// Response-only penalties & single-pass online entropy/exact verify
// ---------------------------------------------------------------------------

constant uint SAMPLE_RESPONSE_MAX_ROWS = 32u;
constant uint SAMPLE_RESPONSE_MAX_STOP_TOKENS = 16u;
constant uint SAMPLE_VERIFY_MAX_ROWS = 16u;
constant uint SAMPLE_VERIFY_MAX_TILES = 64u;
constant uint SAMPLE_VERIFY_MODE_EXACT = 0u;
constant uint SAMPLE_VERIFY_MODE_ENTROPY = 1u;
constant uint SAMPLE_TOKEN_NONE = 0xFFFFFFFFu;

struct SampleResponsePenaltyParams {
    uint vocab_size;
    uint rows;
    uint has_counts;
    uint num_stop_tokens;
    float frequency_penalty;
    float presence_penalty;
    float repetition_penalty;
    uint think_end_token_id;
    uint banned_token_id;
    uint pad0;
    uint pad1;
    uint pad2;
    uint stop_token_ids[SAMPLE_RESPONSE_MAX_STOP_TOKENS];
    float row_stop_bias[SAMPLE_RESPONSE_MAX_ROWS];
    float row_think_bias[SAMPLE_RESPONSE_MAX_ROWS];
};

struct SampleVerifyEntropyParams {
    SampleResponsePenaltyParams penalty;
    uint num_tiles;
    uint draft_len;
    uint mode;
    float entropy_ratio;
    float entropy_delta;
    uint pad0;
    uint pad1;
    uint pad2;
    uint draft_tokens[SAMPLE_VERIFY_MAX_ROWS];
};

inline bool f32_is_nan_bits(float x) {
    const uint u = as_type<uint>(x);
    return ((u & 0x7F800000u) == 0x7F800000u) && ((u & 0x007FFFFFu) != 0u);
}

inline bool f32_is_neg_inf_bits(float x) {
    return as_type<uint>(x) == 0xFF800000u;
}

inline bool f32_is_finite_bits(float x) {
    return (as_type<uint>(x) & 0x7F800000u) != 0x7F800000u;
}

inline bool sample_is_stop_token(uint v, constant SampleResponsePenaltyParams& p) {
    const uint stop_cnt = min(p.num_stop_tokens, SAMPLE_RESPONSE_MAX_STOP_TOKENS);
    for (uint s = 0u; s < stop_cnt; ++s) {
        if (v == p.stop_token_ids[s]) {
            return true;
        }
    }
    return false;
}

inline float apply_response_penalty_core_f32(float raw,
                                             uint v,
                                             uint row,
                                             uint count,
                                             bool is_stop,
                                             constant SampleResponsePenaltyParams& p) {
    if (p.banned_token_id != SAMPLE_TOKEN_NONE && v == p.banned_token_id) {
        return as_type<float>(0xFF800000u);
    }
    if (!f32_is_finite_bits(raw)) {
        return f32_is_nan_bits(raw) ? as_type<float>(0xFF800000u) : raw;
    }
    float val = raw;
    if (count > 0u) {
        if (p.frequency_penalty != 0.0f) {
            val -= float(count) * p.frequency_penalty;
        }
        if (p.presence_penalty != 0.0f) {
            val -= p.presence_penalty;
        }
        if (p.repetition_penalty != 1.0f) {
            val = (val < 0.0f) ? (val * p.repetition_penalty) : (val / p.repetition_penalty);
        }
    }
    const float stop_b = p.row_stop_bias[row];
    if (stop_b != 0.0f && is_stop) {
        val += stop_b;
    }
    if (p.think_end_token_id != SAMPLE_TOKEN_NONE && v == p.think_end_token_id) {
        val += p.row_think_bias[row];
    }
    return val;
}

inline float apply_response_penalty_f32(float raw,
                                        uint v,
                                        uint row,
                                        uint count,
                                        constant SampleResponsePenaltyParams& p) {
    return apply_response_penalty_core_f32(raw, v, row, count, sample_is_stop_token(v, p), p);
}

// Vertical-tiled response-only penalty transform (`rows <= 32`), amortizing
// one `counts[v]` load across all rows and preserving exact upstream FP32
// order: frequency -> presence -> repetition -> stop_bias -> think_bias -> banned.
kernel void sample_response_penalties_f32(device const float* in_logits [[buffer(0)]],
                                          device const uint* counts [[buffer(1)]],
                                          device float* out_logits [[buffer(2)]],
                                          constant SampleResponsePenaltyParams& p [[buffer(3)]],
                                          uint v [[thread_position_in_grid]]) {
    if (v >= p.vocab_size || p.rows == 0u || p.rows > SAMPLE_RESPONSE_MAX_ROWS) {
        return;
    }
    const uint count = (p.has_counts != 0u) ? counts[v] : 0u;
    const bool is_stop = sample_is_stop_token(v, p);
    const ulong vocab = ulong(p.vocab_size);
    for (uint r = 0u; r < p.rows; ++r) {
        const ulong idx = ulong(r) * vocab + ulong(v);
        out_logits[idx] = apply_response_penalty_core_f32(in_logits[idx], v, r, count, is_stop, p);
    }
}

inline void verify_entropy_merge(thread float& m_a,
                                 thread uint& id_a,
                                 thread float& z_a,
                                 thread float& M_a,
                                 float m_b,
                                 uint id_b,
                                 float z_b,
                                 float M_b) {
    if (z_b == 0.0f) {
        if (z_a == 0.0f && id_b < id_a) {
            id_a = id_b;
        }
        return;
    }
    if (z_a == 0.0f) {
        m_a = m_b;
        id_a = id_b;
        z_a = z_b;
        M_a = M_b;
        return;
    }
    const float m_new = max(m_a, m_b);
    const uint id_new = (m_a > m_b || (m_a == m_b && id_a < id_b)) ? id_a : id_b;
    const float da = m_a - m_new;
    const float db = m_b - m_new;
    const float sa = (da == 0.0f) ? 1.0f : precise::exp(da);
    const float sb = (db == 0.0f) ? 1.0f : precise::exp(db);
    const float z_new = sa * z_a + sb * z_b;
    const float M_new = sa * (M_a + da * z_a) + sb * (M_b + db * z_b);
    m_a = m_new;
    id_a = id_new;
    z_a = z_new;
    M_a = M_new;
}

// Pass 1: Single-pass zero-writeback fused penalty + online `(m, id, Z, M)`
// reduction across `num_tiles <= 64` vocab tiles per row (`rows <= 16`).
kernel void sample_verify_entropy_partial_f32(device const float* logits [[buffer(0)]],
                                              device const uint* counts [[buffer(1)]],
                                              device float4* partial_stats [[buffer(2)]],
                                              constant SampleVerifyEntropyParams& p [[buffer(3)]],
                                              uint2 tgid [[threadgroup_position_in_grid]],
                                              uint tid [[thread_index_in_threadgroup]]) {
    const uint tile = tgid.x;
    const uint row = tgid.y;
    const uint tiles = p.num_tiles;
    if (tile >= tiles
        || row >= p.penalty.rows
        || p.penalty.rows == 0u
        || p.penalty.rows > SAMPLE_VERIFY_MAX_ROWS
        || tiles == 0u
        || tiles > SAMPLE_VERIFY_MAX_TILES) {
        return;
    }

    const uint vocab = p.penalty.vocab_size;
    const uint elems_per_tile = (vocab + tiles - 1u) / tiles;
    const uint begin = min(tile * elems_per_tile, vocab);
    const uint end = min(begin + elems_per_tile, vocab);
    device const float* row_logits = logits + ulong(row) * ulong(vocab);

    float m = as_type<float>(0xFF800000u);
    float z = 0.0f;
    float moment = 0.0f;
    uint best_id = 0xFFFFFFFFu;

    for (uint v = begin + tid; v < end; v += 256u) {
        const uint count = (p.penalty.has_counts != 0u) ? counts[v] : 0u;
        const float x = apply_response_penalty_f32(row_logits[v], v, row, count, p.penalty);
        if (!f32_is_finite_bits(x)) {
            if (z == 0.0f && v < best_id) {
                best_id = v;
            }
            continue;
        }
        if (z == 0.0f) {
            m = x;
            z = 1.0f;
            moment = 0.0f;
            best_id = v;
        } else if (x > m) {
            const float diff = m - x;
            const float scale = precise::exp(diff);
            moment = scale * (moment + diff * z);
            z = z * scale + 1.0f;
            m = x;
            best_id = v;
        } else {
            const float diff = x - m;
            const float w = precise::exp(diff);
            z += w;
            moment += diff * w;
            if (x == m && v < best_id) {
                best_id = v;
            }
        }
    }

    #pragma unroll
    for (ushort mask = 16u; mask >= 1u; mask >>= 1u) {
        const float om = simd_shuffle_xor(m, mask);
        const uint oid = simd_shuffle_xor(best_id, mask);
        const float oz = simd_shuffle_xor(z, mask);
        const float oM = simd_shuffle_xor(moment, mask);
        verify_entropy_merge(m, best_id, z, moment, om, oid, oz, oM);
    }

    threadgroup float tg_m[8];
    threadgroup uint tg_id[8];
    threadgroup float tg_z[8];
    threadgroup float tg_M[8];

    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    if (lane == 0u) {
        tg_m[sg] = m;
        tg_id[sg] = best_id;
        tg_z[sg] = z;
        tg_M[sg] = moment;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float fm = (lane < 8u) ? tg_m[lane] : as_type<float>(0xFF800000u);
        uint fid = (lane < 8u) ? tg_id[lane] : 0xFFFFFFFFu;
        float fz = (lane < 8u) ? tg_z[lane] : 0.0f;
        float fM = (lane < 8u) ? tg_M[lane] : 0.0f;
        #pragma unroll
        for (ushort mask = 4u; mask >= 1u; mask >>= 1u) {
            const float om = simd_shuffle_xor(fm, mask);
            const uint oid = simd_shuffle_xor(fid, mask);
            const float oz = simd_shuffle_xor(fz, mask);
            const float oM = simd_shuffle_xor(fM, mask);
            verify_entropy_merge(fm, fid, fz, fM, om, oid, oz, oM);
        }
        if (lane == 0u) {
            partial_stats[ulong(row) * ulong(tiles) + ulong(tile)] =
                float4(fm, fz, fM, as_type<float>(fid));
        }
    }
}

// Pass 2: Merge tile `(m, id, Z, M)` states per row, evaluate H = max(0, log(Z) - M/Z),
// verify candidate tokens under exact or entropy policy, and emit contiguous prefix length.
kernel void sample_verify_entropy_final_f32(device const float* logits [[buffer(0)]],
                                            device const uint* counts [[buffer(1)]],
                                            device const float4* partial_stats [[buffer(2)]],
                                            device uint* best_tokens_out [[buffer(3)]],
                                            device uint* summary_out [[buffer(4)]],
                                            device float4* row_stats_out [[buffer(5)]],
                                            constant SampleVerifyEntropyParams& p [[buffer(6)]],
                                            uint tid [[thread_index_in_threadgroup]]) {
    if (p.penalty.rows == 0u
        || p.penalty.rows > SAMPLE_VERIFY_MAX_ROWS
        || p.num_tiles == 0u
        || p.num_tiles > SAMPLE_VERIFY_MAX_TILES) {
        return;
    }

    threadgroup uint tg_best[SAMPLE_VERIFY_MAX_ROWS];
    threadgroup uint tg_ok[SAMPLE_VERIFY_MAX_ROWS];

    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const uint vocab = p.penalty.vocab_size;

    for (uint r = sg; r < p.penalty.rows; r += 8u) {
        float m = as_type<float>(0xFF800000u);
        uint best_id = 0xFFFFFFFFu;
        float z = 0.0f;
        float moment = 0.0f;

        for (uint t = lane; t < p.num_tiles; t += 32u) {
            const float4 st = partial_stats[ulong(r) * ulong(p.num_tiles) + ulong(t)];
            verify_entropy_merge(m, best_id, z, moment, st.x, as_type<uint>(st.w), st.y, st.z);
        }

        #pragma unroll
        for (ushort mask = 16u; mask >= 1u; mask >>= 1u) {
            const float om = simd_shuffle_xor(m, mask);
            const uint oid = simd_shuffle_xor(best_id, mask);
            const float oz = simd_shuffle_xor(z, mask);
            const float oM = simd_shuffle_xor(moment, mask);
            verify_entropy_merge(m, best_id, z, moment, om, oid, oz, oM);
        }

        if (lane == 0u) {
            const uint final_best = (best_id < vocab) ? best_id : 0u;
            const float entropy = (z > 0.0f) ? max(0.0f, precise::log(z) - (moment / z)) : 0.0f;
            const float threshold = min(p.entropy_ratio, p.entropy_delta * precise::exp(-entropy));
            float p_cand = 0.0f;
            bool ok = false;
            if (r < p.draft_len) {
                const uint cand = p.draft_tokens[r];
                if (cand < vocab) {
                    const uint count = (p.penalty.has_counts != 0u) ? counts[cand] : 0u;
                    const float raw_c = logits[ulong(r) * ulong(vocab) + ulong(cand)];
                    const float x_cand = apply_response_penalty_f32(raw_c, cand, r, count, p.penalty);
                    p_cand = (z > 0.0f && f32_is_finite_bits(x_cand))
                        ? (precise::exp(x_cand - m) / z)
                        : 0.0f;
                    ok = (p.mode == SAMPLE_VERIFY_MODE_ENTROPY)
                        ? (p_cand >= threshold)
                        : ((p.mode == SAMPLE_VERIFY_MODE_EXACT) && (cand == final_best));
                }
            }
            best_tokens_out[r] = final_best;
            row_stats_out[r] = float4(p_cand, entropy, threshold, m);
            tg_best[r] = final_best;
            tg_ok[r] = ok ? 1u : 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        const uint dlen = min(p.draft_len, p.penalty.rows);
        uint accepted = 0u;
        uint raw_mask = 0u;
        bool prefix_alive = true;
        for (uint r = 0u; r < dlen; ++r) {
            if (tg_ok[r] != 0u) {
                raw_mask |= (1u << r);
                if (prefix_alive) {
                    accepted += 1u;
                }
            } else {
                prefix_alive = false;
            }
        }
        const uint next_token =
            (accepted < p.penalty.rows) ? tg_best[accepted] : tg_best[p.penalty.rows - 1u];
        summary_out[0] = accepted;
        summary_out[1] = next_token;
        summary_out[2] = raw_mask;
        summary_out[3] = 0u;
    }
}
