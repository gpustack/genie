//! The arithmetic of one prefill token, and the host models of the kernels
//! that serve it.
//!
//! # Why this module exists
//!
//! The prefill path is a set of dispatch shapes and a set of traffic figures,
//! and both are readable from the source without a device. The figures are
//! what a claim about the prefill's cost is made of, so they are stated here
//! once and pinned by the tests below rather than recomputed in a report.
//!
//! # What the host models are
//!
//! Each model is the arithmetic of one kernel, written on the host, in the
//! form the kernel runs it. The models come in two shapes: the **baseline**,
//! which is what the kernel did before, and the **candidate**, which is what
//! it does now. The candidate splits a reduction across a simdgroup, so the
//! two fold the same terms in a different order and agree to a tolerance
//! rather than bit for bit.
//!
//! The tolerance is the one the acceptance comparator already uses, and the
//! reason it exists is stated there: two f32 dot products of the same terms
//! over the same rows differ by the order of the sum and by nothing else.

/// The tolerance the candidate kernels are compared under.
///
/// It is the acceptance comparator's rule: a value passes when its difference
/// is within this bound of the larger magnitude, with a floor of one so that a
/// value near zero is judged by its absolute size rather than by a relative
/// one that is undefined there.
pub const PREFILL_TOLERANCE: f32 = 1.0e-3;

/// Whether two values agree under the prefill tolerance.
pub fn within_tolerance(expected: f32, actual: f32) -> bool {
    let scale = expected.abs().max(actual.abs()).max(1.0);
    (expected - actual).abs() <= PREFILL_TOLERANCE * scale
}

/// The largest difference two outputs carry, and the value it is largest at.
pub fn largest_difference(expected: &[f32], actual: &[f32]) -> (f32, usize) {
    let mut largest = 0.0f32;
    let mut at = 0usize;
    for (index, (left, right)) in expected.iter().zip(actual.iter()).enumerate() {
        let difference = (left - right).abs();
        if difference > largest {
            largest = difference;
            at = index;
        }
    }
    (largest, at)
}

/// The shape one prefill token runs through.
///
/// The fields are the ones the traffic arithmetic needs. Nothing here is a
/// measurement: every figure below is arithmetic over this shape and the
/// kernels' address arithmetic.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefillShape {
    /// The width of the residual stream.
    pub hidden: usize,
    /// The width of the feed-forward's inner dimension.
    pub intermediate: usize,
    /// How many gated delta layers the model has.
    pub delta_layers: usize,
    /// How many attention layers the model has.
    pub attention_layers: usize,
    /// How many query heads an attention layer has.
    pub attention_heads: usize,
    /// How many key-value heads an attention layer has.
    pub kv_heads: usize,
    /// How wide one attention head is.
    pub head_dim: usize,
    /// How many value heads a gated delta layer has.
    pub value_heads: usize,
    /// How many rows each value head has.
    pub value_head_dim: usize,
    /// How many key heads a gated delta layer has.
    pub key_heads: usize,
    /// How wide one key head is.
    pub key_head_dim: usize,
}

impl PrefillShape {
    /// The width of the key block of one convolution row.
    pub fn key_total(&self) -> usize {
        self.key_heads * self.key_head_dim
    }

    /// The width of the value block of one convolution row.
    pub fn value_total(&self) -> usize {
        self.value_heads * self.value_head_dim
    }

    /// The bytes one quantized projection of `out` by `input` holds.
    ///
    /// The weight is four bits per value, eight to a word, and one scale and
    /// one bias cover each group of sixty-four values. This is the same
    /// arithmetic the affine 4-bit path uses for its own traffic figures.
    pub fn projection_bytes(&self, input: usize, out: usize) -> u64 {
        (out * (input / 8) * 4) as u64 + (out * (input / 64) * 4) as u64
    }

    /// The bytes one token's projections read.
    ///
    /// The prefill feeds one token at a time, so every projection reads its
    /// whole weight for that one token. This is the figure that makes the
    /// prefill's cost a function of the number of tokens.
    pub fn projection_bytes_per_token(&self) -> u64 {
        let hidden = self.hidden;
        let key_total = self.key_total();
        let value_total = self.value_total();
        let q_width = self.attention_heads * self.head_dim;
        let kv_width = self.kv_heads * self.head_dim;

        let mut bytes = 0u64;
        for _ in 0..self.delta_layers {
            // The convolution's three projections, the gate's two, the
            // output projection, and the feed-forward's three.
            bytes += self.projection_bytes(hidden, 2 * key_total + value_total);
            bytes += self.projection_bytes(hidden, value_total);
            bytes += self.projection_bytes(hidden, self.value_heads);
            bytes += self.projection_bytes(hidden, self.value_heads);
            bytes += self.projection_bytes(value_total, hidden);
            bytes += self.projection_bytes(hidden, self.intermediate);
            bytes += self.projection_bytes(hidden, self.intermediate);
            bytes += self.projection_bytes(self.intermediate, hidden);
        }
        for _ in 0..self.attention_layers {
            bytes += self.projection_bytes(hidden, q_width);
            bytes += self.projection_bytes(hidden, kv_width);
            bytes += self.projection_bytes(hidden, kv_width);
            bytes += self.projection_bytes(q_width, hidden);
            bytes += self.projection_bytes(hidden, self.intermediate);
            bytes += self.projection_bytes(hidden, self.intermediate);
            bytes += self.projection_bytes(self.intermediate, hidden);
        }
        bytes
    }

    /// The bytes the recurrent state holds.
    ///
    /// The state is `value_heads` value heads of `value_head_dim` rows, each
    /// row `key_head_dim` wide. The key head's width is the state's width
    /// because a value head shares its key head with its neighbours.
    pub fn recurrent_state_bytes(&self) -> u64 {
        let elements = self.value_heads * self.value_head_dim * self.key_head_dim;
        (elements * 4) as u64
    }

    /// The bytes the key-value cache holds for `context` tokens.
    pub fn kv_cache_bytes(&self, context: usize) -> u64 {
        let elements = self.attention_layers * context * self.kv_heads * self.head_dim;
        (elements * 4 * 2) as u64
    }

    /// The multiply-accumulates one token's attention costs at `context`.
    ///
    /// The attention walks the visible cache twice per head: once for the
    /// running maximum and once for the weighted sum, and each walk costs one
    /// multiply-accumulate per column of the head.
    pub fn attention_work_per_token(&self, context: usize) -> u64 {
        let work = self.attention_layers * self.attention_heads * context * self.head_dim * 2 * 2;
        work as u64
    }

    /// The threads one attention layer's kernel runs on.
    ///
    /// The kernel gives one thread to each (token, query head) pair, so a
    /// prefill that feeds one token at a time runs the whole layer on
    /// `attention_heads` threads however long the context is.
    pub fn attention_threads_per_layer(&self) -> usize {
        self.attention_heads
    }

    /// The threads one gated delta layer's recurrence runs on.
    ///
    /// The kernel gives one thread to each state row, and a layer has
    /// `value_heads * value_head_dim` of them.
    pub fn gdn_threads_per_layer(&self) -> usize {
        self.value_heads * self.value_head_dim
    }
}

/// The attention the one-lane-per-head kernel computes.
///
/// The head's columns are walked by one lane, so the dot product is a plain
/// loop and the weighted sum accumulates into one accumulator per column.
///
/// `q` is `[rows, heads, head_dim]`, `keys` and `values` are
/// `[capacity, kv_heads, head_dim]`, and `out` is `[rows, heads, head_dim]`.
#[allow(clippy::too_many_arguments)]
pub fn attention_one_lane(
    q: &[f32],
    keys: &[f32],
    values: &[f32],
    out: &mut [f32],
    rows: usize,
    heads: usize,
    head_dim: usize,
    kv_heads: usize,
    offset: usize,
    scale: f32,
) {
    let repeat = heads / kv_heads;
    for t in 0..rows {
        for h in 0..heads {
            let kvh = h / repeat;
            let visible = offset + t + 1;
            let qrow = &q[(t * heads + h) * head_dim..(t * heads + h + 1) * head_dim];

            let mut running_max = f32::NEG_INFINITY;
            for j in 0..visible {
                let krow = &keys[(j * kv_heads + kvh) * head_dim..][..head_dim];
                let mut dot = 0.0f32;
                for d in 0..head_dim {
                    dot = qrow[d].mul_add(krow[d], dot);
                }
                running_max = running_max.max(dot * scale);
            }

            let mut accumulated = vec![0.0f32; head_dim];
            let mut denominator = 0.0f32;
            for j in 0..visible {
                let krow = &keys[(j * kv_heads + kvh) * head_dim..][..head_dim];
                let mut dot = 0.0f32;
                for d in 0..head_dim {
                    dot = qrow[d].mul_add(krow[d], dot);
                }
                let weight = (dot * scale - running_max).exp();
                denominator += weight;
                let vrow = &values[(j * kv_heads + kvh) * head_dim..][..head_dim];
                for d in 0..head_dim {
                    accumulated[d] = weight.mul_add(vrow[d], accumulated[d]);
                }
            }

            let inverse = if denominator > 0.0 {
                1.0 / denominator
            } else {
                0.0
            };
            let orow = &mut out[(t * heads + h) * head_dim..(t * heads + h + 1) * head_dim];
            for d in 0..head_dim {
                orow[d] = accumulated[d] * inverse;
            }
        }
    }
}

/// The attention the split kernel computes.
///
/// The head's columns are split across `split` lanes, each lane folding its
/// own columns and the simdgroup folding the lanes together. The host folds
/// them in lane order, which is not the order `simd_sum` uses on the device;
/// the two agree to a tolerance rather than bit for bit, and the tolerance is
/// the point of the comparison.
#[allow(clippy::too_many_arguments)]
pub fn attention_split(
    q: &[f32],
    keys: &[f32],
    values: &[f32],
    out: &mut [f32],
    rows: usize,
    heads: usize,
    head_dim: usize,
    kv_heads: usize,
    offset: usize,
    scale: f32,
    split: usize,
) {
    let repeat = heads / kv_heads;
    let per_lane = head_dim / split;
    assert!(
        split > 0 && head_dim.is_multiple_of(split),
        "the lanes must own a whole number of the head's columns each"
    );
    for t in 0..rows {
        for h in 0..heads {
            let kvh = h / repeat;
            let visible = offset + t + 1;
            let qrow = &q[(t * heads + h) * head_dim..(t * heads + h + 1) * head_dim];

            let mut running_max = f32::NEG_INFINITY;
            for j in 0..visible {
                let krow = &keys[(j * kv_heads + kvh) * head_dim..][..head_dim];
                let mut partials = vec![0.0f32; split];
                for (lane, slot) in partials.iter_mut().enumerate() {
                    let first = lane * per_lane;
                    let mut partial = 0.0f32;
                    for d in 0..per_lane {
                        partial = qrow[first + d].mul_add(krow[first + d], partial);
                    }
                    *slot = partial;
                }
                let dot = fold(&partials);
                running_max = running_max.max(dot * scale);
            }

            let mut accumulated = vec![0.0f32; head_dim];
            let mut denominator = 0.0f32;
            for j in 0..visible {
                let krow = &keys[(j * kv_heads + kvh) * head_dim..][..head_dim];
                let mut partials = vec![0.0f32; split];
                for (lane, slot) in partials.iter_mut().enumerate() {
                    let first = lane * per_lane;
                    let mut partial = 0.0f32;
                    for d in 0..per_lane {
                        partial = qrow[first + d].mul_add(krow[first + d], partial);
                    }
                    *slot = partial;
                }
                let dot = fold(&partials);
                let weight = (dot * scale - running_max).exp();
                denominator += weight;
                let vrow = &values[(j * kv_heads + kvh) * head_dim..][..head_dim];
                for (lane, chunk) in accumulated.chunks_mut(per_lane).enumerate() {
                    let first = lane * per_lane;
                    for (d, slot) in chunk.iter_mut().enumerate() {
                        *slot = weight.mul_add(vrow[first + d], *slot);
                    }
                }
            }

            let inverse = if denominator > 0.0 {
                1.0 / denominator
            } else {
                0.0
            };
            let orow = &mut out[(t * heads + h) * head_dim..(t * heads + h + 1) * head_dim];
            for d in 0..head_dim {
                orow[d] = accumulated[d] * inverse;
            }
        }
    }
}

/// The fold of a simdgroup's partial sums.
///
/// The lanes are folded pairwise, which is the shape of the reduction a
/// simdgroup performs. The host's fold is not the device's fold, and the
/// comparison is a tolerance because of it.
fn fold(partials: &[f32]) -> f32 {
    let mut current = partials.to_vec();
    while current.len() > 1 {
        let mut next = Vec::with_capacity(current.len() / 2);
        let mut index = 0;
        while index + 1 < current.len() {
            next.push(current[index] + current[index + 1]);
            index += 2;
        }
        if index < current.len() {
            next.push(current[index]);
        }
        current = next;
    }
    current.first().copied().unwrap_or(0.0)
}

/// The gated delta recurrence the one-lane-per-row kernel computes.
///
/// `conv` is `[tokens, q | k | v]`, `g` and `beta` are `[tokens, value_heads]`,
/// `state` is `[value_heads, value_dim, state_width]` and `out` is
/// `[tokens, value_heads, value_dim]`.
#[allow(clippy::too_many_arguments)]
pub fn gdn_step_one_lane(
    conv: &[f32],
    g: &[f32],
    beta: &[f32],
    state: &mut [f32],
    out: &mut [f32],
    tokens: usize,
    value_heads: usize,
    value_dim: usize,
    state_width: usize,
    key_heads: usize,
    key_total: usize,
) {
    let value_total = value_heads * value_dim;
    let key_repeat = value_heads / key_heads;
    for head in 0..value_heads {
        let key_head = head / key_repeat;
        for value_head in 0..value_dim {
            let row = head * value_dim + value_head;
            let srow = &mut state[row * state_width..(row + 1) * state_width];
            for t in 0..tokens {
                let base = t * (2 * key_total + value_total);
                let q = &conv[base + key_head * state_width..][..state_width];
                let k = &conv[base + key_total + key_head * state_width..][..state_width];
                let v = conv[base + 2 * key_total + row];

                let decay = g[t * value_heads + head];
                let write = beta[t * value_heads + head];

                let mut memory = 0.0f32;
                for d in 0..state_width {
                    let value = srow[d] * decay;
                    srow[d] = value;
                    memory = k[d].mul_add(value, memory);
                }

                let correction = (v - memory) * write;
                let mut y = 0.0f32;
                for d in 0..state_width {
                    srow[d] = k[d].mul_add(correction, srow[d]);
                    y = srow[d].mul_add(q[d], y);
                }
                out[(t * value_heads + head) * value_dim + value_head] = y;
            }
        }
    }
}

/// The gated delta recurrence the split kernel computes.
///
/// The row is walked in a strided pattern, so lane `l` takes the elements
/// `l`, `l + split`, and so on, and the lanes' partial sums are folded
/// together afterwards.
#[allow(clippy::too_many_arguments)]
pub fn gdn_step_split(
    conv: &[f32],
    g: &[f32],
    beta: &[f32],
    state: &mut [f32],
    out: &mut [f32],
    tokens: usize,
    value_heads: usize,
    value_dim: usize,
    state_width: usize,
    key_heads: usize,
    key_total: usize,
    split: usize,
) {
    let value_total = value_heads * value_dim;
    let key_repeat = value_heads / key_heads;
    for head in 0..value_heads {
        let key_head = head / key_repeat;
        for value_head in 0..value_dim {
            let row = head * value_dim + value_head;
            let srow = &mut state[row * state_width..(row + 1) * state_width];
            for t in 0..tokens {
                let base = t * (2 * key_total + value_total);
                let q = &conv[base + key_head * state_width..][..state_width];
                let k = &conv[base + key_total + key_head * state_width..][..state_width];
                let v = conv[base + 2 * key_total + row];

                let decay = g[t * value_heads + head];
                let write = beta[t * value_heads + head];

                let mut partials = vec![0.0f32; split];
                for (lane, slot) in partials.iter_mut().enumerate() {
                    let mut partial = 0.0f32;
                    let mut d = lane;
                    while d < state_width {
                        let value = srow[d] * decay;
                        srow[d] = value;
                        partial = k[d].mul_add(value, partial);
                        d += split;
                    }
                    *slot = partial;
                }
                let memory = fold(&partials);

                let correction = (v - memory) * write;
                let mut accumulated = vec![0.0f32; split];
                for (lane, slot) in accumulated.iter_mut().enumerate() {
                    let mut partial = 0.0f32;
                    let mut d = lane;
                    while d < state_width {
                        let value = k[d].mul_add(correction, srow[d]);
                        srow[d] = value;
                        partial = value.mul_add(q[d], partial);
                        d += split;
                    }
                    *slot = partial;
                }
                let y = fold(&accumulated);
                out[(t * value_heads + head) * value_dim + value_head] = y;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::{ATTENTION_LANES, GDN_LANES};

    /// A shape small enough to compute by hand and large enough to have a
    /// tail: the split has to divide the head and the row.
    fn shape() -> PrefillShape {
        PrefillShape {
            hidden: 64,
            intermediate: 96,
            delta_layers: 1,
            attention_layers: 1,
            attention_heads: 4,
            kv_heads: 2,
            head_dim: 32,
            value_heads: 3,
            value_head_dim: 2,
            key_heads: 3,
            key_head_dim: 8,
        }
    }

    fn values(count: usize, seed: u64) -> Vec<f32> {
        let mut state = seed;
        (0..count)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let unit = ((state >> 40) as f32) / ((1u32 << 24) as f32);
                unit * 4.0 - 2.0
            })
            .collect()
    }

    #[test]
    fn the_split_attention_agrees_with_the_one_lane_attention() {
        let rows = 2;
        let heads = 4;
        let head_dim = 32;
        let kv_heads = 2;
        let capacity = 6;
        let offset = 2;
        let scale = 0.25;

        let q = values(rows * heads * head_dim, 7);
        let keys = values(capacity * kv_heads * head_dim, 11);
        let cache_values = values(capacity * kv_heads * head_dim, 13);

        let mut baseline = vec![0.0f32; rows * heads * head_dim];
        attention_one_lane(
            &q,
            &keys,
            &cache_values,
            &mut baseline,
            rows,
            heads,
            head_dim,
            kv_heads,
            offset,
            scale,
        );

        let mut candidate = vec![0.0f32; rows * heads * head_dim];
        attention_split(
            &q,
            &keys,
            &cache_values,
            &mut candidate,
            rows,
            heads,
            head_dim,
            kv_heads,
            offset,
            scale,
            ATTENTION_LANES,
        );

        let (largest, at) = largest_difference(&baseline, &candidate);
        assert!(
            within_tolerance(baseline[at], candidate[at]),
            "the split attention differs from the one-lane attention by {largest} at {at}, which is \
             more than a reordered f32 sum over the same terms explains"
        );
    }

    #[test]
    fn the_split_recurrence_agrees_with_the_one_lane_recurrence() {
        let tokens = 3;
        let value_heads = 3;
        let value_dim = 2;
        let state_width = 8;
        let key_heads = 3;
        let key_total = key_heads * state_width;
        let value_total = value_heads * value_dim;

        let conv = values(tokens * (2 * key_total + value_total), 17);
        let g = values(tokens * value_heads, 19);
        let beta = values(tokens * value_heads, 23);
        let initial = values(value_heads * value_dim * state_width, 29);

        let mut baseline_state = initial.clone();
        let mut baseline_out = vec![0.0f32; tokens * value_heads * value_dim];
        gdn_step_one_lane(
            &conv,
            &g,
            &beta,
            &mut baseline_state,
            &mut baseline_out,
            tokens,
            value_heads,
            value_dim,
            state_width,
            key_heads,
            key_total,
        );

        let mut candidate_state = initial.clone();
        let mut candidate_out = vec![0.0f32; tokens * value_heads * value_dim];
        gdn_step_split(
            &conv,
            &g,
            &beta,
            &mut candidate_state,
            &mut candidate_out,
            tokens,
            value_heads,
            value_dim,
            state_width,
            key_heads,
            key_total,
            GDN_LANES,
        );

        let (largest, at) = largest_difference(&baseline_out, &candidate_out);
        assert!(
            within_tolerance(baseline_out[at], candidate_out[at]),
            "the split recurrence differs from the one-lane recurrence by {largest} at {at}, which is \
             more than a reordered f32 sum over the same terms explains"
        );

        let (largest, at) = largest_difference(&baseline_state, &candidate_state);
        assert!(
            within_tolerance(baseline_state[at], candidate_state[at]),
            "the state the split recurrence leaves differs from the one-lane state by {largest} at \
             {at}, which is more than a reordered f32 sum over the same terms explains"
        );
    }

    #[test]
    fn the_split_recurrence_leaves_the_same_state_as_the_one_lane_recurrence() {
        // The state is the same element by element when the recurrence's
        // correction does not move: a row whose key is zero has no memory and
        // no correction, so the two algorithms have to agree exactly.
        let tokens = 2;
        let value_heads = 1;
        let value_dim = 1;
        let state_width = 8;
        let key_heads = 1;
        let key_total = state_width;
        let value_total = value_dim;

        let conv = vec![0.0f32; tokens * (2 * key_total + value_total)];
        let g = vec![0.5f32; tokens * value_heads];
        let beta = vec![0.25f32; tokens * value_heads];
        let initial = values(value_heads * value_dim * state_width, 31);

        let mut baseline_state = initial.clone();
        let mut baseline_out = vec![0.0f32; tokens * value_heads * value_dim];
        gdn_step_one_lane(
            &conv,
            &g,
            &beta,
            &mut baseline_state,
            &mut baseline_out,
            tokens,
            value_heads,
            value_dim,
            state_width,
            key_heads,
            key_total,
        );

        let mut candidate_state = initial.clone();
        let mut candidate_out = vec![0.0f32; tokens * value_heads * value_dim];
        gdn_step_split(
            &conv,
            &g,
            &beta,
            &mut candidate_state,
            &mut candidate_out,
            tokens,
            value_heads,
            value_dim,
            state_width,
            key_heads,
            key_total,
            GDN_LANES,
        );

        assert_eq!(baseline_state, candidate_state);
        assert_eq!(baseline_out, candidate_out);
    }

    /// The recurrence the register-cached branch of `gdn_step` computes.
    ///
    /// Lane `l` hoists its own columns `l`, `l + lanes`, … into a register
    /// array before the token loop, walks the two passes against the
    /// registers, and writes the row back once after the loop. The fold is
    /// the simdgroup's pairwise tree, the one [`fold`] draws.
    #[allow(clippy::too_many_arguments)]
    fn gdn_step_register_cache(
        conv: &[f32],
        g: &[f32],
        beta: &[f32],
        state: &mut [f32],
        out: &mut [f32],
        tokens: usize,
        value_heads: usize,
        value_dim: usize,
        state_width: usize,
        key_heads: usize,
        key_total: usize,
        lanes: usize,
        reg_limit: usize,
    ) {
        debug_assert!(state_width <= reg_limit * lanes);
        debug_assert!(tokens > 1);
        let value_total = value_heads * value_dim;
        let key_repeat = value_heads / key_heads;
        for head in 0..value_heads {
            let key_head = head / key_repeat;
            for value_head in 0..value_dim {
                let row = head * value_dim + value_head;
                let srow = &mut state[row * state_width..(row + 1) * state_width];
                let mut registers: Vec<Vec<f32>> = Vec::with_capacity(lanes);
                for lane in 0..lanes {
                    let mut s = Vec::new();
                    let mut d = lane;
                    while d < state_width {
                        s.push(srow[d]);
                        d += lanes;
                    }
                    registers.push(s);
                }
                for t in 0..tokens {
                    let base = t * (2 * key_total + value_total);
                    let q = &conv[base + key_head * state_width..][..state_width];
                    let k = &conv[base + key_total + key_head * state_width..][..state_width];
                    let v = conv[base + 2 * key_total + row];

                    let decay = g[t * value_heads + head];
                    let write = beta[t * value_heads + head];

                    let mut partials = vec![0.0f32; lanes];
                    for (lane, s) in registers.iter_mut().enumerate() {
                        let mut partial = 0.0f32;
                        for (i, slot) in s.iter_mut().enumerate() {
                            let value = *slot * decay;
                            *slot = value;
                            partial = k[i * lanes + lane].mul_add(value, partial);
                        }
                        partials[lane] = partial;
                    }
                    let memory = fold(&partials);

                    let correction = (v - memory) * write;
                    let mut accumulateds = vec![0.0f32; lanes];
                    for (lane, s) in registers.iter_mut().enumerate() {
                        let mut accumulated = 0.0f32;
                        for (i, slot) in s.iter_mut().enumerate() {
                            *slot = k[i * lanes + lane].mul_add(correction, *slot);
                            accumulated = slot.mul_add(q[i * lanes + lane], accumulated);
                        }
                        accumulateds[lane] = accumulated;
                    }
                    let y = fold(&accumulateds);
                    out[(t * value_heads + head) * value_dim + value_head] = y;
                }
                for (lane, s) in registers.iter().enumerate() {
                    for (i, value) in s.iter().enumerate() {
                        srow[i * lanes + lane] = *value;
                    }
                }
            }
        }
    }

    #[test]
    fn the_register_cached_recurrence_agrees_bit_for_bit_with_the_split_recurrence() {
        // The kernel's register branch hoists the state row into registers
        // and touches device memory once either way. Its lane owns the same
        // columns as the split's, multiplies the same decay, and folds the
        // same two fma chains into the same two simd sums, so the state and
        // the outputs have to match every bit — a tolerance would hide a
        // reordered term the prefill's tokens cannot afford.
        //
        // The widths cover the committed shapes (32, 64, 128, 256: the last
        // is exactly the register limit), the remainders a width the lanes
        // do not divide, and the widest row below the limit.
        for state_width in [32usize, 33, 50, 64, 127, 128, 129, 255, 256] {
            for tokens in [2usize, 3, 5] {
                let value_heads = 3;
                let value_dim = 2;
                let key_heads = 3;
                let key_total = key_heads * state_width;
                let value_total = value_heads * value_dim;

                let conv = values(tokens * (2 * key_total + value_total), 17);
                let g = values(tokens * value_heads, 19);
                let beta = values(tokens * value_heads, 23);
                let initial = values(value_heads * value_dim * state_width, 29);

                let mut split_state = initial.clone();
                let mut split_out = vec![0.0f32; tokens * value_heads * value_dim];
                gdn_step_split(
                    &conv,
                    &g,
                    &beta,
                    &mut split_state,
                    &mut split_out,
                    tokens,
                    value_heads,
                    value_dim,
                    state_width,
                    key_heads,
                    key_total,
                    GDN_LANES,
                );

                let mut cached_state = initial.clone();
                let mut cached_out = vec![0.0f32; tokens * value_heads * value_dim];
                gdn_step_register_cache(
                    &conv,
                    &g,
                    &beta,
                    &mut cached_state,
                    &mut cached_out,
                    tokens,
                    value_heads,
                    value_dim,
                    state_width,
                    key_heads,
                    key_total,
                    GDN_LANES,
                    crate::nn::GDN_STATE_REG_LIMIT,
                );

                assert!(
                    split_state
                        .iter()
                        .zip(&cached_state)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "the register-cached recurrence's state differs in a bit from the split \
                     recurrence's at width {state_width} over {tokens} tokens"
                );
                assert!(
                    split_out
                        .iter()
                        .zip(&cached_out)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "the register-cached recurrence's output differs in a bit from the split \
                     recurrence's at width {state_width} over {tokens} tokens"
                );
            }
        }
    }

    #[test]
    fn the_prefill_reads_the_whole_projection_for_every_token() {
        let shape = shape();
        let per_token = shape.projection_bytes_per_token();
        // The delta layer's own projections: the convolution's three, the
        // gate's two, the output projection, and the feed-forward's three.
        let expected = shape
            .projection_bytes(shape.hidden, 2 * shape.key_total() + shape.value_total())
            + shape.projection_bytes(shape.hidden, shape.value_total())
            + 2 * shape.projection_bytes(shape.hidden, shape.value_heads)
            + shape.projection_bytes(shape.value_total(), shape.hidden)
            + 2 * shape.projection_bytes(shape.hidden, shape.intermediate)
            + shape.projection_bytes(shape.intermediate, shape.hidden)
            + shape.projection_bytes(shape.hidden, shape.attention_heads * shape.head_dim)
            + 2 * shape.projection_bytes(shape.hidden, shape.kv_heads * shape.head_dim)
            + shape.projection_bytes(shape.attention_heads * shape.head_dim, shape.hidden)
            + 2 * shape.projection_bytes(shape.hidden, shape.intermediate)
            + shape.projection_bytes(shape.intermediate, shape.hidden);
        assert_eq!(per_token, expected);
    }

    #[test]
    fn the_attention_work_grows_with_the_context() {
        let shape = shape();
        let short = shape.attention_work_per_token(16);
        let long = shape.attention_work_per_token(32);
        assert_eq!(long, short * 2);
    }

    #[test]
    fn the_attention_layer_runs_on_one_thread_per_head() {
        let shape = shape();
        assert_eq!(shape.attention_threads_per_layer(), shape.attention_heads);
        // The gated delta layer's recurrence runs on one thread per state row.
        assert_eq!(
            shape.gdn_threads_per_layer(),
            shape.value_heads * shape.value_head_dim
        );
    }
}

/// The device pins.
///
/// These dispatch the candidate kernels on the real device and compare what
/// they wrote against the host model above. The chain they close is the one
/// the numeric contract needs: the host model of the baseline agrees with the
/// host model of the candidate to a tolerance, and the device kernel agrees
/// with the host model of the candidate to a tolerance, so the device kernel
/// agrees with the device's old kernel to a tolerance.
///
/// They need a machine with a Metal device, so they are ignored by default
/// and the coordinator runs them with `--ignored`.
#[cfg(test)]
mod device_tests {
    use super::*;
    use crate::nn::{Buffer, Device, GpuError};
    use crate::nn::{ATTENTION_LANES, GDN_LANES};

    /// The kernels the pins dispatch.
    const KERNELS: &[&str] = &["attention", "gdn_step"];

    fn upload(device: &Device, values: &[f32]) -> Buffer {
        let mut buffer = device
            .buffer(values.len() * 4)
            .expect("the device allocates the buffer");
        buffer
            .write_f32(values)
            .expect("the buffer takes the values");
        buffer
    }

    /// Pack one logical row of 4-bit values, eight to a word, low nibble first.
    fn pack(values: &[u8]) -> Vec<u32> {
        values
            .chunks(8)
            .map(|chunk| {
                let mut word = 0u32;
                for (index, value) in chunk.iter().enumerate() {
                    word |= u32::from(*value & 0xF) << (index * 4);
                }
                word
            })
            .collect()
    }

    fn bf16(value: f32) -> u16 {
        (value.to_bits() >> 16) as u16
    }

    fn bytes_of_u32(values: &[u32]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect()
    }

    fn bytes_of_u16(values: &[u16]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect()
    }

    fn values(count: usize, seed: u64) -> Vec<f32> {
        let mut state = seed;
        (0..count)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let unit = ((state >> 40) as f32) / ((1u32 << 24) as f32);
                unit * 4.0 - 2.0
            })
            .collect()
    }

    /// The block affine 4-bit matmul has to agree with the one-row kernel
    /// bit for bit.
    ///
    /// The block kernel gives one lane to each (output row, block row) and
    /// stages the weight in threadgroup memory, and the one-row kernel gives
    /// a thread to each (output row, token). Both fold the same terms in the
    /// same order, so every bit of every output has to match. A tolerance
    /// would not be a contract here: the prefill's rows have to produce the
    /// same tokens as the one-token path, and a token is an argmax over the
    /// logits.
    ///
    /// The shapes are the ones the agreement has to hold at. The narrow one
    /// is cheap and reads like the arithmetic. The wide one is the production
    /// width, because the width changes the kernel's loop trip counts and
    /// therefore the code the compiler writes: a width the narrow shape does
    /// not reach is a width whose rounding has never been compared. The block
    /// size is the production block size, because the kernel's lanes are the
    /// product of the output rows and the block rows: at the ceiling the grid
    /// is the shape it was built for, and below it the lanes past the block's
    /// last row are idle. The ragged output is there so a short threadgroup is
    /// compared too.
    #[test]
    #[ignore = "needs a Metal device"]
    fn the_block_matmul_agrees_with_the_one_row_matmul_bit_for_bit() -> Result<(), GpuError> {
        let device = Device::open(&["q4_matmul", "q4_matmul_block"])?;
        // The key and value projections of the production model: a width of
        // 5120 and a block of the eight rows the text prefill carries.
        assert_block_matches_one_row(&device, 1024, 5120, 8)?;
        // The production block size: the engine's prefill carries sixteen
        // rows, and that is the block size the kernel's ceiling names.
        assert_block_matches_one_row(&device, 1024, 5120, 16)?;
        // The production projection at the production block size, so the
        // threadgroup count and the tile's width are the ones the forward
        // runs.
        assert_block_matches_one_row(&device, 5120, 5120, 16)?;
        // A narrow shape, so a failure says which of the two widths moved.
        assert_block_matches_one_row(&device, 6, 128, 4)?;
        // An output that does not divide by the threadgroup's output rows, so
        // the last threadgroup is short.
        assert_block_matches_one_row(&device, 1025, 128, 16)?;
        // One row, so the lanes past the block's last row are pinned too.
        assert_block_matches_one_row(&device, 1024, 5120, 1)?;
        Ok(())
    }

    /// Compare the two kernels on one shape, bit for bit.
    fn assert_block_matches_one_row(
        device: &Device,
        out_features: usize,
        in_features: usize,
        rows: usize,
    ) -> Result<(), GpuError> {
        let mut nibbles = Vec::with_capacity(out_features * in_features);
        let mut scales = Vec::new();
        let mut biases = Vec::new();
        for row in 0..out_features {
            for group in 0..in_features / 64 {
                // The device reads the scale and the bias as bfloat16, so the
                // values it sees are the ones the host names.
                scales.push(bf16(0.01 + (row as f32 + group as f32) * 0.001));
                biases.push(bf16(row as f32 * 0.01 - 0.05));
                for item in 0..64 {
                    nibbles.push(((row * 7 + group * 13 + item) % 16) as u8);
                }
            }
        }
        let packed = pack(&nibbles);
        let x = values(rows * in_features, 23);

        let x_buffer = upload(device, &x);
        let packed_buffer = device.buffer_from_bytes(&bytes_of_u32(&packed))?;
        let scale_buffer = device.buffer_from_bytes(&bytes_of_u16(&scales))?;
        let bias_buffer = device.buffer_from_bytes(&bytes_of_u16(&biases))?;
        let one_row_out = device.buffer(rows * out_features * 4)?;
        let block_out = device.buffer(rows * out_features * 4)?;

        // The one-row kernel: a thread per (output row, token).
        let encoder = device.encode()?;
        encoder.bind(0, &x_buffer);
        encoder.bind(1, &packed_buffer);
        encoder.bind(2, &scale_buffer);
        encoder.bind(3, &bias_buffer);
        encoder.bind(4, &one_row_out);
        encoder.set_u32x3(5, [rows as u32, out_features as u32, in_features as u32]);
        encoder.dispatch("q4_matmul", out_features, rows, 1)?;
        encoder.finish()?;

        // The block kernel: a lane per (output row, block row), with the
        // weight staged in threadgroup memory.
        let shape = crate::nn::BlockMatmulShape::new(rows, out_features, in_features)?;
        let encoder = device.encode()?;
        crate::nn::encode_q4_matmul_block(
            &encoder,
            shape,
            &x_buffer,
            &packed_buffer,
            &scale_buffer,
            &bias_buffer,
            &block_out,
        )?;
        encoder.finish()?;

        let one_row = one_row_out.read_f32()?;
        let block = block_out.read_f32()?;
        for (index, (left, right)) in one_row.iter().zip(block.iter()).enumerate() {
            assert_eq!(
                left.to_bits(),
                right.to_bits(),
                "the block matmul's output {index} is {right} and the one-row matmul's is {left} \
                 at {out_features} outputs of {in_features} inputs over {rows} rows"
            );
        }
        Ok(())
    }

    /// The tiled affine 4-bit matmul has to agree with the one-row kernel bit
    /// for bit.
    ///
    /// The tiled kernel stages the weight in threadgroup memory so that a
    /// warp's load reaches one cache line rather than thirty-two, and it folds
    /// the block's rows in chunks. Neither of those may change the arithmetic:
    /// the accumulator never leaves the lane, so the chain over the input's
    /// columns is the one-row kernel's chain, and every bit of every output has
    /// to match.
    ///
    /// The shapes are the ones the agreement has to hold at. The narrow one is
    /// cheap and reads like the arithmetic. The wide one is the production
    /// width, because the width changes the kernel's loop trip counts and
    /// therefore the code the compiler writes. The chunked ones are the shapes
    /// the kernel's own chunking has to get right: a block that is a whole
    /// number of chunks, and a block whose last chunk is short.
    #[test]
    #[ignore = "needs a Metal device"]
    fn the_tiled_matmul_agrees_with_the_one_row_matmul_bit_for_bit() -> Result<(), GpuError> {
        let device = Device::open(&["q4_matmul", "q4_matmul_tiled"])?;
        // The key and value projections of the production model: a width of
        // 5120 and a block of the eight rows the text prefill carries.
        assert_tiled_matches_one_row(&device, 1024, 5120, 8)?;
        // A narrow shape, so a failure says which of the two widths moved.
        assert_tiled_matches_one_row(&device, 6, 128, 4)?;
        // A whole number of chunks, so the chunk boundary is crossed.
        assert_tiled_matches_one_row(&device, 1024, 5120, 32)?;
        // A short last chunk, so the chunk boundary is crossed unevenly.
        assert_tiled_matches_one_row(&device, 1024, 5120, 20)?;
        // An output row count that does not divide by the threadgroup's width,
        // so the last threadgroup is short.
        assert_tiled_matches_one_row(&device, 70, 5120, 8)?;
        Ok(())
    }

    /// Compare the tiled kernel against the one-row kernel on one shape, bit
    /// for bit.
    fn assert_tiled_matches_one_row(
        device: &Device,
        out_features: usize,
        in_features: usize,
        rows: usize,
    ) -> Result<(), GpuError> {
        let mut nibbles = Vec::with_capacity(out_features * in_features);
        let mut scales = Vec::new();
        let mut biases = Vec::new();
        for row in 0..out_features {
            for group in 0..in_features / 64 {
                scales.push(bf16(0.01 + (row as f32 + group as f32) * 0.001));
                biases.push(bf16(row as f32 * 0.01 - 0.05));
                for item in 0..64 {
                    nibbles.push(((row * 7 + group * 13 + item) % 16) as u8);
                }
            }
        }
        let packed = pack(&nibbles);
        let x = values(rows * in_features, 23);

        let x_buffer = upload(device, &x);
        let packed_buffer = device.buffer_from_bytes(&bytes_of_u32(&packed))?;
        let scale_buffer = device.buffer_from_bytes(&bytes_of_u16(&scales))?;
        let bias_buffer = device.buffer_from_bytes(&bytes_of_u16(&biases))?;
        let one_row_out = device.buffer(rows * out_features * 4)?;
        let tiled_out = device.buffer(rows * out_features * 4)?;

        // The one-row kernel: a thread per (output row, token).
        let encoder = device.encode()?;
        encoder.bind(0, &x_buffer);
        encoder.bind(1, &packed_buffer);
        encoder.bind(2, &scale_buffer);
        encoder.bind(3, &bias_buffer);
        encoder.bind(4, &one_row_out);
        encoder.set_u32x3(5, [rows as u32, out_features as u32, in_features as u32]);
        encoder.dispatch("q4_matmul", out_features, rows, 1)?;
        encoder.finish()?;

        // The tiled kernel: a threadgroup per simdgroup of output rows, the
        // weight staged in threadgroup memory.
        let shape = crate::nn::TiledMatmulShape::new(rows, out_features, in_features)?;
        let encoder = device.encode()?;
        crate::nn::encode_q4_matmul_tiled(
            &encoder,
            shape,
            &x_buffer,
            &packed_buffer,
            &scale_buffer,
            &bias_buffer,
            &tiled_out,
        )?;
        encoder.finish()?;

        let one_row = one_row_out.read_f32()?;
        let tiled = tiled_out.read_f32()?;
        for (index, (left, right)) in one_row.iter().zip(tiled.iter()).enumerate() {
            assert_eq!(
                left.to_bits(),
                right.to_bits(),
                "the tiled matmul's output {index} is {right} and the one-row matmul's is {left} \
                 at {out_features} outputs of {in_features} inputs over {rows} rows"
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "needs a Metal device"]
    fn the_attention_kernel_agrees_with_its_host_model() -> Result<(), GpuError> {
        let device = Device::open(KERNELS)?;
        let rows = 2usize;
        let heads = 4usize;
        let head_dim = 32usize;
        let kv_heads = 2usize;
        let capacity = 8usize;
        let offset = 3usize;
        let scale = 0.25f32;

        let q = values(rows * heads * head_dim, 7);
        let keys = values(capacity * kv_heads * head_dim, 11);
        let cache_values = values(capacity * kv_heads * head_dim, 13);

        let q_buffer = upload(&device, &q);
        let key_buffer = upload(&device, &keys);
        let value_buffer = upload(&device, &cache_values);
        let out_buffer = device.buffer(rows * heads * head_dim * 4)?;

        let shape = crate::nn::AttentionShape::new(
            rows, heads, head_dim, kv_heads, offset, capacity, scale,
        )
        .expect("the shape is one the kernel can serve");
        let encoder = device.encode()?;
        crate::nn::encode_attention(
            &encoder,
            shape,
            &q_buffer,
            &key_buffer,
            &value_buffer,
            &out_buffer,
        )?;
        encoder.finish()?;

        let produced = out_buffer.read_f32()?;
        let mut expected = vec![0.0f32; rows * heads * head_dim];
        attention_split(
            &q,
            &keys,
            &cache_values,
            &mut expected,
            rows,
            heads,
            head_dim,
            kv_heads,
            offset,
            scale,
            ATTENTION_LANES,
        );

        let (largest, at) = largest_difference(&expected, &produced);
        assert!(
            within_tolerance(expected[at], produced[at]),
            "the device's attention differs from the host model by {largest} at {at}, which is more \
             than a reordered f32 sum over the same terms explains"
        );
        Ok(())
    }

    #[test]
    #[ignore = "needs a Metal device"]
    fn the_gdn_step_kernel_agrees_with_its_host_model() -> Result<(), GpuError> {
        let device = Device::open(KERNELS)?;
        let tokens = 3usize;
        let value_heads = 3usize;
        let value_dim = 2usize;
        let state_width = 64usize;
        let key_heads = 3usize;
        let key_total = key_heads * state_width;
        let value_total = value_heads * value_dim;

        let conv = values(tokens * (2 * key_total + value_total), 17);
        let g = values(tokens * value_heads, 19);
        let beta = values(tokens * value_heads, 23);
        let initial = values(value_heads * value_dim * state_width, 29);

        let conv_buffer = upload(&device, &conv);
        let g_buffer = upload(&device, &g);
        let beta_buffer = upload(&device, &beta);
        let state_buffer = upload(&device, &initial);
        let out_buffer = device.buffer(tokens * value_heads * value_dim * 4)?;

        let shape = crate::nn::GdnStepShape::new(
            tokens,
            value_heads,
            value_dim,
            state_width,
            key_heads,
            key_total,
        )
        .expect("the shape is one the kernel can serve");
        let encoder = device.encode()?;
        crate::nn::encode_gdn_step(
            &encoder,
            shape,
            &conv_buffer,
            &g_buffer,
            &beta_buffer,
            &state_buffer,
            &out_buffer,
        )?;
        encoder.finish()?;

        let produced = out_buffer.read_f32()?;
        let produced_state = state_buffer.read_f32()?;

        let mut expected = vec![0.0f32; tokens * value_heads * value_dim];
        let mut expected_state = initial.clone();
        gdn_step_split(
            &conv,
            &g,
            &beta,
            &mut expected_state,
            &mut expected,
            tokens,
            value_heads,
            value_dim,
            state_width,
            key_heads,
            key_total,
            GDN_LANES,
        );

        let (largest, at) = largest_difference(&expected, &produced);
        assert!(
            within_tolerance(expected[at], produced[at]),
            "the device's recurrence differs from the host model by {largest} at {at}, which is \
             more than a reordered f32 sum over the same terms explains"
        );

        let (largest, at) = largest_difference(&expected_state, &produced_state);
        assert!(
            within_tolerance(expected_state[at], produced_state[at]),
            "the state the device's recurrence leaves differs from the host model's by {largest} \
             at {at}, which is more than a reordered f32 sum over the same terms explains"
        );
        Ok(())
    }
}
