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

// One lane per coalesced stride, each keeping the largest finite score it saw.
//
// A masked score is negative infinity and is skipped rather than propagated,
// so a row that is entirely banned produces a maximum of negative infinity
// without any invalid arithmetic, and the caller sees that as no candidates.
kernel void sample_max_partial(device const float* scores [[buffer(0)]],
                               device float* partial      [[buffer(1)]],
                               constant uint2& shape      [[buffer(2)]],
                               uint lane [[thread_position_in_grid]]) {
    uint count = shape.x;
    uint lanes = shape.y;
    if (lane >= lanes || lanes == 0u) {
        return;
    }
    float best = -INFINITY;
    for (uint i = lane; i < count; i += lanes) {
        float value = scores[i];
        if ((as_type<uint>(value) & 0x7F800000u) != 0x7F800000u) {
            best = max(best, value);
        }
    }
    partial[lane] = best;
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
