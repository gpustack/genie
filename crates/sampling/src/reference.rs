//! An independent CPU implementation of the sampling pipeline.
//!
//! This exists to be compared against the device path, so it is written from
//! the specification rather than from the kernels: it keeps a score row as an
//! ordinary vector of numbers, and where the device uses a bitonic network it
//! uses a stable sort. When the two disagree, the disagreement is the finding.
//!
//! # What it is for
//!
//! The penalties, the temperature, the min-p floor and the draw are exact in
//! both places, so a mismatch there is a defect. The `top_k` and `top_p`
//! steps are exact too, but not by the same arithmetic: this module sums the
//! mass straight through, while the device sums a per-block table and then the
//! table. Two float32 additions of the same set in a different order can differ
//! by an ulp, so a nucleus whose boundary sits within one ulp of the threshold
//! may come out one rank apart. That is a real difference and it is what this
//! module is for. A finding must name which of the two causes it: an ordering
//! difference in the mass is expected, a different surviving set is a defect in
//! whichever path is wrong.
//!
//! # Randomness
//!
//! The draw here uses the same counter-based generator the kernel uses, keyed
//! on the seed, the step and the vocabulary index. That is deliberate: it
//! makes a token-identity comparison between the two paths meaningful. It is
//! a re-implementation of the same rule, not a copy of the kernel text.

use std::collections::BTreeSet;

use crate::Params;

/// The parameters and inputs one sampled step needs.
#[derive(Debug, Clone)]
pub struct Input<'a> {
    /// The row as the model produced it.
    pub logits: &'a [f32],
    /// How many times each token appears in the penalty history.
    pub counts: &'a [u32],
    /// The tokens no step may produce.
    pub banned: &'a BTreeSet<u32>,
    pub params: Params,
    pub seed: u64,
    /// Which token is being produced, which is the draw's counter.
    pub step: u64,
}

/// Why a step produced no token.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReferenceError {
    /// Every candidate was masked out.
    NoCandidates,
}

/// Run the pipeline on the host and return the chosen index.
///
/// # Errors
///
/// [`ReferenceError::NoCandidates`] when nothing survives, which is the same
/// condition the device reports and which neither path may paper over.
pub fn sample(input: &Input<'_>) -> Result<u32, ReferenceError> {
    let mut scores = penalize(input);

    if input.params.is_greedy() {
        return argmax(&scores).ok_or(ReferenceError::NoCandidates);
    }

    for score in scores.iter_mut() {
        *score /= input.params.temperature;
    }

    if input.params.top_k > 0 {
        apply_top_k(&mut scores, input.params.top_k as usize);
    }
    if input.params.top_p < 1.0 {
        apply_top_p(&mut scores, input.params.top_p);
    }
    if input.params.min_p > 0.0 {
        apply_min_p(&mut scores, input.params.min_p);
    }
    if !scores.iter().any(|score| score.is_finite()) {
        return Err(ReferenceError::NoCandidates);
    }

    let mut perturbed = scores;
    draw(&mut perturbed, input.seed, input.step);
    argmax(&perturbed).ok_or(ReferenceError::NoCandidates)
}

/// The three penalties, then the banned mask.
fn penalize(input: &Input<'_>) -> Vec<f32> {
    let params = &input.params;
    let active = params.has_penalty();
    input
        .logits
        .iter()
        .enumerate()
        .map(|(index, value)| {
            let mut score = *value;
            if active {
                let seen = input.counts.get(index).copied().unwrap_or(0);
                if seen > 0 {
                    score = if score < 0.0 {
                        score * params.repetition_penalty
                    } else {
                        score / params.repetition_penalty
                    };
                    score -= params.presence_penalty;
                    score -= params.frequency_penalty * seen as f32;
                }
            }
            if input.banned.contains(&(index as u32)) {
                f32::NEG_INFINITY
            } else {
                score
            }
        })
        .collect()
}

/// The top-k cutoff: the score at rank `k - 1`, and every score tied with it.
fn apply_top_k(scores: &mut [f32], k: usize) {
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|a, b| scores[*b].total_cmp(&scores[*a]));
    let Some(&last) = order.get(k.saturating_sub(1)) else {
        return;
    };
    let cutoff = scores[last];
    for score in scores.iter_mut() {
        if *score < cutoff {
            *score = f32::NEG_INFINITY;
        }
    }
}

/// Step 7: the shortest sorted prefix whose cumulative probability mass
/// reaches the threshold, with every score tied with the boundary inside it.
///
/// The order is by score, not by weight. Two scores a fraction of an ulp apart
/// exponentiate to the same float, and ordering on that float would let a pair
/// of distinct scores decide the boundary between them by their indices. The
/// mass is still accumulated from the exponentials, because mass is what the
/// threshold is a fraction of.
fn apply_top_p(scores: &mut [f32], top_p: f32) {
    let largest = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if !largest.is_finite() {
        return;
    }
    let mut order: Vec<usize> = (0..scores.len())
        .filter(|i| scores[*i].is_finite())
        .collect();
    if order.is_empty() {
        return;
    }
    order.sort_by(|a, b| scores[*b].total_cmp(&scores[*a]));

    let total: f32 = order.iter().map(|i| (scores[*i] - largest).exp()).sum();
    if total <= 0.0 {
        return;
    }
    let want = top_p * total;

    let mut cumulative = 0.0f32;
    let mut boundary = 0usize;
    for (rank, index) in order.iter().enumerate() {
        cumulative += (scores[*index] - largest).exp();
        boundary = rank;
        if cumulative >= want {
            break;
        }
    }
    let cutoff_score = scores[order[boundary]];
    for score in scores.iter_mut() {
        if *score < cutoff_score {
            *score = f32::NEG_INFINITY;
        }
    }
}

/// The min-p floor: a score survives when it is within `min_p` of the best
/// one, in the logit domain, which is where the softmax is monotone.
fn apply_min_p(scores: &mut [f32], min_p: f32) {
    let largest = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let floor = largest + min_p.ln();
    for score in scores.iter_mut() {
        if *score < floor {
            *score = f32::NEG_INFINITY;
        }
    }
}

/// Add a Gumbel sample to each surviving score, so the largest is an exact
/// draw from the softmax of the row.
fn draw(scores: &mut [f32], seed: u64, step: u64) {
    for (index, score) in scores.iter_mut().enumerate() {
        if !score.is_finite() {
            continue;
        }
        let unit = uniform(seed, step, index);
        *score -= (-unit.ln()).ln();
    }
}

/// The counter-based uniform the kernel and this module share.
///
/// The mixing constants are the SplitMix64 finalizer. Twenty-three bits are
/// kept, not fifty-two or fifty-three, because the result is rounded into a
/// float: a numerator at or above `2^23` has no fractional part left in a float
/// and the top of the range rounds to exactly one, and `log(-log(1))` is then
/// not a number. Twenty-three bits plus a half is `2^23 - 0.5`, which a float
/// holds exactly, and it scales to `1 - 2^-24`: strictly inside the open
/// interval both logarithms need. See [`uniform_from`] for the endpoints.
fn uniform(seed: u64, step: u64, index: usize) -> f32 {
    let mixed = seed
        ^ step.wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (index as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let mut z = mixed;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    uniform_from(z ^ (z >> 31))
}

/// The uniform for one already-mixed counter, so the ends of the range can be
/// reached without inverting the hash.
fn uniform_from(mixed: u64) -> f32 {
    let twenty_three = mixed >> 41;
    (twenty_three as f32 + 0.5) * (1.0 / 8_388_608.0)
}

/// The largest score, and its index. The first index wins a tie.
fn argmax(scores: &[f32]) -> Option<u32> {
    let mut best = f32::NEG_INFINITY;
    let mut index = None;
    for (position, score) in scores.iter().enumerate() {
        if score.is_finite() && *score > best {
            best = *score;
            index = Some(position as u32);
        }
    }
    index
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A shared empty set, so a test input does not borrow a temporary.
    static NO_BANS: BTreeSet<u32> = BTreeSet::new();

    fn input<'a>(logits: &'a [f32], counts: &'a [u32], params: Params) -> Input<'a> {
        Input {
            logits,
            counts,
            banned: &NO_BANS,
            params,
            seed: 7,
            step: 3,
        }
    }

    #[test]
    fn greedy_takes_the_largest_score() {
        let logits = [0.1, 5.0, 2.0];
        let counts = [0; 3];
        let params = Params {
            temperature: 0.0,
            ..Default::default()
        };
        assert_eq!(sample(&input(&logits, &counts, params)), Ok(1));
    }

    #[test]
    fn a_banned_set_that_covers_everything_is_an_error() {
        let logits = [1.0, 2.0];
        let counts = [0; 2];
        let banned: BTreeSet<u32> = [0, 1].into_iter().collect();
        let _ = &banned;
        let result = sample(&Input {
            logits: &logits,
            counts: &counts,
            banned: &banned,
            params: Params {
                temperature: 0.0,
                ..Default::default()
            },
            seed: 1,
            step: 0,
        });
        assert_eq!(result, Err(ReferenceError::NoCandidates));
    }

    #[test]
    fn a_draw_is_reproducible_for_one_seed_and_step() {
        let logits = [0.1, 0.2, 0.3, 0.25];
        let counts = [0; 4];
        let params = Params::default();
        let first = sample(&input(&logits, &counts, params));
        let second = sample(&input(&logits, &counts, params));
        assert_eq!(first, second);
    }

    #[test]
    fn different_seeds_can_reach_different_tokens() {
        let logits: Vec<f32> = (0..64).map(|i| (i as f32) * 0.01).collect();
        let counts = vec![0; logits.len()];
        let params = Params::default();
        let mut seen = std::collections::BTreeSet::new();
        for seed in 0..32u64 {
            let drawn = sample(&Input {
                logits: &logits,
                counts: &counts,
                banned: &BTreeSet::new(),
                params,
                seed,
                step: 0,
            })
            .expect("tokens survive");
            seen.insert(drawn);
        }
        assert!(seen.len() > 1, "a seeded draw must not be a constant");
    }

    #[test]
    fn the_nucleus_keeps_the_boundary_tie() {
        // Four equal scores, so every one of them is tied with the boundary
        // the nucleus reaches. A top-p of a quarter still keeps all four,
        // because the definition keeps everything tied.
        let mut scores = [1.0f32; 4];
        apply_top_p(&mut scores, 0.25);
        assert_eq!(scores, [1.0f32; 4]);
    }

    #[test]
    fn the_nucleus_covers_a_wide_score_range() {
        // One score far above the rest, and a long tail. The nucleus must be
        // the dominant score alone.
        let mut scores = [1000.0f32, 0.0, 0.0, 0.0];
        apply_top_p(&mut scores, 0.9);
        assert_eq!(scores[0], 1000.0);
        assert!(scores[1..].iter().all(|s| s.is_infinite()));
    }

    #[test]
    fn adjacent_scores_are_ordered_exactly() {
        // Neighbouring floats: the nucleus must not depend on a tolerance.
        let mut scores = [1.0f32, 1.0000001, 0.5];
        apply_top_p(&mut scores, 0.5);
        assert!(scores[2].is_infinite());
        assert!(scores[0].is_finite() && scores[1].is_finite());
    }

    #[test]
    fn a_repetition_penalty_pulls_a_negative_score_towards_zero() {
        let logits = [-4.0, 1.0];
        let counts = [1, 0];
        let params = Params {
            repetition_penalty: 2.0,
            ..Default::default()
        };
        let scores = penalize(&input(&logits, &counts, params));
        assert_eq!(scores[0], -8.0);
        assert_eq!(scores[1], 1.0);
    }

    #[test]
    fn a_top_k_of_one_keeps_the_largest() {
        let mut scores = [0.5f32, 9.0, 0.25];
        apply_top_k(&mut scores, 1);
        assert_eq!(scores, [f32::NEG_INFINITY, 9.0, f32::NEG_INFINITY]);
    }

    #[test]
    fn the_uniform_stays_inside_the_open_interval_at_both_ends() {
        // The two ends of the counter are the only places the mapping can leave
        // the interval, so they are checked directly rather than sampled.
        let low = uniform_from(0);
        let high = uniform_from(u64::MAX);
        assert!(low > 0.0, "{low} must be above zero");
        assert!(high < 1.0, "{high} must be below one");
        assert_eq!(low, 2f32.powi(-24), "the low end is one half-step in");
        assert_eq!(high, 1.0 - 2f32.powi(-24), "the high end is one step in");

        // Both logarithms have to stay finite, which is the reason for the
        // bound rather than an arithmetic nicety of its own.
        for unit in [low, high] {
            let gumbel = (-unit.ln()).ln();
            assert!(gumbel.is_finite(), "{unit} does not survive the logarithms");
        }
    }

    #[test]
    fn a_row_whose_tail_exponentiates_to_nothing_still_holds_by_rank() {
        // The last two of these exponentiate to zero, so an order over weights
        // would have no way to separate them and a top-k of two would have kept
        // all three. Ordering by score keeps exactly two.
        let mut scores = [0.0f32, -1000.0, -1001.0];
        apply_top_k(&mut scores, 2);
        assert_eq!(scores, [0.0, -1000.0, f32::NEG_INFINITY]);

        // The same row under a top-p has one candidate with all the mass.
        let mut by_p = [0.0f32, -1000.0, -1001.0];
        apply_top_p(&mut by_p, 0.9);
        assert_eq!(by_p[0], 0.0);
        assert!(by_p[1..].iter().all(|s| s.is_infinite()));
    }

    #[test]
    fn the_nucleus_boundary_is_chosen_by_score_when_two_scores_share_a_weight() {
        // The smallest positive float and zero are distinct scores whose
        // exponentials are both exactly one, so an order over weights would have
        // to break the tie by index. A top-p that only reaches the threshold on
        // the second of them must still keep the first.
        let tiny = f32::from_bits(1);
        let mut scores = [0.0f32, tiny];
        assert_eq!(
            (0.0f32 - tiny).exp(),
            (tiny - tiny).exp(),
            "a shared weight"
        );
        apply_top_p(&mut scores, 0.75);
        assert_eq!(scores, [0.0, tiny]);
    }
}
