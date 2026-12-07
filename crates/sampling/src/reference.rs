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

/// One proposed child edge for independent CPU multi-child tree rejection
/// sampling (`SpecInfer` Theorem 4.1).
#[derive(Debug, Clone)]
pub struct TreeChildInput<'a> {
    /// Identifier of the proposed child node returned on acceptance.
    pub child_row: usize,
    /// Slot in `cand_ids` (`< cand_ids.len()`) holding this child's drafted token.
    pub cand_slot: usize,
    /// Normalized sibling-conditioned draft distribution `Q_k(c)` aligned with `cand_ids`.
    pub cand_probs: &'a [f32],
}

/// Outcome of independent CPU multi-child tree rejection sampling at one node.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TreeNodeOutcome {
    /// Proposed child edge accepted; holds `TreeChildInput::child_row`.
    AcceptedChild(usize),
    /// All proposed children rejected (or leaf node with 0 children); holds the
    /// exact residual bonus token drawn from `norm(p_rem)`.
    RejectedBonus(u32),
}

/// Run lossless multi-child sequential tree rejection sampling on the host
/// directly in normalized probability space (independent of the GPU's
/// unnormalized candidate-register implementation).
///
/// # Errors
///
/// [`ReferenceError::NoCandidates`] when zero finite candidates survive target
/// filtering.
pub fn sample_tree_reject_node(
    input: &Input<'_>,
    cand_ids: &[u32],
    children: &[TreeChildInput<'_>],
) -> Result<TreeNodeOutcome, ReferenceError> {
    if children.is_empty() {
        return sample(input).map(TreeNodeOutcome::RejectedBonus);
    }

    if input.params.is_greedy() {
        return greedy_argmax(input)
            .map(TreeNodeOutcome::RejectedBonus)
            .ok_or(ReferenceError::NoCandidates);
    }

    let mut scores = penalize(input);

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

    let largest = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if !largest.is_finite() {
        return Err(ReferenceError::NoCandidates);
    }

    let mut p_rem: Vec<f32> = scores
        .iter()
        .map(|&s| {
            if s.is_finite() {
                (s - largest).exp()
            } else {
                0.0
            }
        })
        .collect();
    let init_sum: f32 = p_rem.iter().sum();
    if init_sum <= 0.0 || !init_sum.is_finite() {
        return Err(ReferenceError::NoCandidates);
    }

    for (k, child) in children.iter().enumerate() {
        let cur_sum: f32 = p_rem.iter().sum();
        if cur_sum <= 0.0 || !cur_sum.is_finite() {
            return Ok(TreeNodeOutcome::AcceptedChild(children[k - 1].child_row));
        }
        for p in &mut p_rem {
            *p /= cur_sum;
        }

        let cid = cand_ids[child.cand_slot] as usize;
        let p_child = p_rem.get(cid).copied().unwrap_or(0.0);
        let q_child = child.cand_probs[child.cand_slot];
        let u = tree_reject_uniform(input.seed, input.step, k);
        if p_child > 0.0 && q_child > 0.0 && u * q_child <= p_child {
            return Ok(TreeNodeOutcome::AcceptedChild(child.child_row));
        }

        for (slot, &cand_id) in cand_ids.iter().enumerate() {
            let idx = cand_id as usize;
            let q = child.cand_probs.get(slot).copied().unwrap_or(0.0);
            if idx < p_rem.len() && q > 0.0 {
                p_rem[idx] = (p_rem[idx] - q).max(0.0);
            }
        }
    }

    let final_sum: f32 = p_rem.iter().sum();
    if final_sum <= 0.0 || !final_sum.is_finite() {
        return Ok(TreeNodeOutcome::AcceptedChild(
            children[children.len() - 1].child_row,
        ));
    }

    let mut residual_scores: Vec<f32> = p_rem
        .into_iter()
        .map(|p| {
            if p > 0.0 {
                (p / final_sum).ln()
            } else {
                f32::NEG_INFINITY
            }
        })
        .collect();
    draw(&mut residual_scores, input.seed, input.step);
    argmax(&residual_scores)
        .map(TreeNodeOutcome::RejectedBonus)
        .ok_or(ReferenceError::NoCandidates)
}

/// Run the pipeline on the host and return the chosen index.
///
/// # Errors
///
/// [`ReferenceError::NoCandidates`] when nothing survives, which is the same
/// condition the device reports and which neither path may paper over.
pub fn sample(input: &Input<'_>) -> Result<u32, ReferenceError> {
    if input.params.is_greedy() {
        return greedy_argmax(input).ok_or(ReferenceError::NoCandidates);
    }

    let mut scores = penalize(input);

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

/// Exact greedy argmax with optional penalties and banned-token masking,
/// avoiding intermediate `Vec<f32>` allocation and `O(V)` `BTreeSet` probes.
fn greedy_argmax(input: &Input<'_>) -> Option<u32> {
    let params = &input.params;
    if !params.has_penalty() && input.banned.is_empty() {
        return argmax(input.logits);
    }
    let active = params.has_penalty();
    let has_bans = !input.banned.is_empty();
    let mut best = f32::NEG_INFINITY;
    let mut best_idx = None;
    for (index, &value) in input.logits.iter().enumerate() {
        let mut score = value;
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
        if score.is_finite() && score > best {
            if has_bans && input.banned.contains(&(index as u32)) {
                continue;
            }
            best = score;
            best_idx = Some(index as u32);
        }
    }
    best_idx
}

/// The three penalties, then the banned mask.
fn penalize(input: &Input<'_>) -> Vec<f32> {
    let params = &input.params;
    let mut out = input.logits.to_vec();
    if params.has_penalty() {
        for (index, score) in out.iter_mut().enumerate() {
            let seen = input.counts.get(index).copied().unwrap_or(0);
            if seen > 0 {
                *score = if *score < 0.0 {
                    *score * params.repetition_penalty
                } else {
                    *score / params.repetition_penalty
                };
                *score -= params.presence_penalty;
                *score -= params.frequency_penalty * seen as f32;
            }
        }
    }
    for &banned_id in input.banned {
        if let Some(slot) = out.get_mut(banned_id as usize) {
            *slot = f32::NEG_INFINITY;
        }
    }
    out
}

/// The top-k cutoff: the score at rank `k - 1`, and every score tied with it.
fn apply_top_k(scores: &mut [f32], k: usize) {
    if k == 0 || k > scores.len() {
        return;
    }
    let mut scratch = scores.to_vec();
    let (_, &mut cutoff, _) = scratch.select_nth_unstable_by(k - 1, |a, b| b.total_cmp(a));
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

/// Independent counter-based uniform in `(0, 1)` for child rejection step `k`,
/// matching `sample_tree_reject` (and `sample_spec_reject` when `k == 0`).
fn tree_reject_uniform(seed: u64, step: u64, child_ord: usize) -> f32 {
    let mixed = seed
        ^ step.wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (child_ord as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
        ^ 0xA5A5_A5A5_A5A5_A5A5;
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

    #[test]
    fn cpu_multi_child_tree_reject_is_lossless_and_catches_biased_negative_control() {
        // Reference: Miao et al. (SpecInfer, ASPLOS 2024, Theorem 4.1) exact
        // sequential multi-child rejection sampling without replacement;
        // maximum absolute deviation tolerance `TOLERANCE_ABS = 0.015` across
        // `10,000` independent draws (`> 4 sigma` for multinomial SE <= 0.005).
        const TOLERANCE_ABS: f64 = 0.015;
        const DRAWS: u64 = 10_000;

        let vocab = 32usize;
        let mut logits = vec![-12.0f32; vocab];
        // Give tokens 0..10 non-trivial logits; ban token 1; let top_k=6,
        // top_p=0.92, min_p=0.05 filter the tail so multiple filters compose.
        logits[0] = 2.1;
        logits[1] = 2.4; // BANNED — drafter proposes this heavily, must have 0% leak!
        logits[2] = 1.6;
        logits[3] = 1.25;
        logits[4] = 0.9;
        logits[5] = 0.45;
        logits[6] = 0.05;
        logits[7] = -0.35; // Filtered out by top_k=6 (after banning token 1, surviving ranks are 0,2,3,4,5,6)
        logits[8] = -0.9;
        logits[9] = -1.5;

        let banned: BTreeSet<u32> = [1u32, 8u32].into_iter().collect();
        let params = Params {
            temperature: 0.7,
            top_k: 6,
            top_p: 0.92,
            min_p: 0.05,
            ..Default::default()
        };
        let empty_counts = vec![0u32; vocab];

        // Compute exact filtered target distribution `p_exact` using the same
        // filter rules (`penalize -> / temp -> top_k -> top_p -> min_p`).
        let mut filtered = penalize(&Input {
            logits: &logits,
            counts: &empty_counts,
            banned: &banned,
            params,
            seed: 0,
            step: 0,
        });
        for s in &mut filtered {
            *s /= params.temperature;
        }
        apply_top_k(&mut filtered, params.top_k as usize);
        apply_top_p(&mut filtered, params.top_p);
        apply_min_p(&mut filtered, params.min_p);
        let max_s = filtered.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let weights: Vec<f64> = filtered
            .iter()
            .map(|&s| {
                if s.is_finite() {
                    f64::from((s - max_s).exp())
                } else {
                    0.0
                }
            })
            .collect();
        let z_sum: f64 = weights.iter().sum();
        let p_exact: Vec<f64> = weights.iter().map(|&w| w / z_sum).collect();

        // Construct a skewed drafter distribution over 7 candidates including
        // banned token 1 and filtered token 7 (`q != p_exact`).
        let cand_ids = vec![1u32, 0, 2, 3, 4, 5, 7];
        let base_weights = [0.28f32, 0.14, 0.22, 0.12, 0.09, 0.05, 0.10];

        let mut emitted = vec![0u64; vocab];
        let mut biased_emitted = vec![0u64; vocab];
        let mut child_accepts = [0u64; 4];
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        let next_u01 = |state: &mut u64| -> f32 {
            *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = *state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            uniform_from(z ^ (z >> 31))
        };

        for draw_idx in 0..DRAWS {
            // Sample 4 siblings WITHOUT replacement from `base_weights`.
            let mut rem_w = base_weights;
            let mut child_slots = [0usize; 4];
            let mut child_q: [[f32; 7]; 4] = [[0.0; 7]; 4];
            for k in 0..4 {
                let sum_w: f32 = rem_w.iter().sum();
                for j in 0..7 {
                    child_q[k][j] = rem_w[j] / sum_w;
                }
                let u = next_u01(&mut rng);
                let mut acc = 0.0f32;
                let mut picked = 6usize;
                for (j, &q_val) in child_q[k].iter().enumerate() {
                    if q_val <= 0.0 {
                        continue;
                    }
                    acc += q_val;
                    picked = j;
                    if u <= acc {
                        break;
                    }
                }
                child_slots[k] = picked;
                rem_w[picked] = 0.0;
            }

            let children = [
                TreeChildInput {
                    child_row: 0,
                    cand_slot: child_slots[0],
                    cand_probs: &child_q[0],
                },
                TreeChildInput {
                    child_row: 1,
                    cand_slot: child_slots[1],
                    cand_probs: &child_q[1],
                },
                TreeChildInput {
                    child_row: 2,
                    cand_slot: child_slots[2],
                    cand_probs: &child_q[2],
                },
                TreeChildInput {
                    child_row: 3,
                    cand_slot: child_slots[3],
                    cand_probs: &child_q[3],
                },
            ];
            let inp = Input {
                logits: &logits,
                counts: &empty_counts,
                banned: &banned,
                params,
                seed: 0xC0FF_EE42_u64,
                step: draw_idx,
            };
            let outcome = sample_tree_reject_node(&inp, &cand_ids, &children).expect("valid draw");
            let tok = match outcome {
                TreeNodeOutcome::AcceptedChild(k) => {
                    child_accepts[k] += 1;
                    cand_ids[child_slots[k]]
                }
                TreeNodeOutcome::RejectedBonus(bonus) => bonus,
            };
            emitted[tok as usize] += 1;

            // Negative control: buggy verifier that falls back to unadjusted
            // target `sample(&inp)` instead of `norm(p_rem)` when all 4 children
            // reject. That double-counts drafted high-q tokens and MUST fail!
            let biased_tok = match outcome {
                TreeNodeOutcome::AcceptedChild(k) => cand_ids[child_slots[k]],
                TreeNodeOutcome::RejectedBonus(_) => sample(&inp).expect("fallback sample"),
            };
            biased_emitted[biased_tok as usize] += 1;
        }

        // 0% leakage on banned and filtered tokens.
        for (tok, &p) in p_exact.iter().enumerate() {
            if p == 0.0 {
                assert_eq!(
                    emitted[tok], 0,
                    "filtered/banned token {tok} leaked {} times",
                    emitted[tok]
                );
            }
        }
        assert!(
            child_accepts.iter().sum::<u64>() > 3_000
                && child_accepts[1] > 0
                && child_accepts[2] > 0,
            "multi-child tree must exercise later sibling acceptances: {child_accepts:?}"
        );

        let mut max_diff = 0.0f64;
        let mut max_biased_diff = 0.0f64;
        for (tok, &p) in p_exact.iter().enumerate() {
            let emp = emitted[tok] as f64 / DRAWS as f64;
            let diff = (emp - p).abs();
            max_diff = max_diff.max(diff);

            let biased_emp = biased_emitted[tok] as f64 / DRAWS as f64;
            max_biased_diff = max_biased_diff.max((biased_emp - p).abs());
        }
        assert!(
            max_diff < TOLERANCE_ABS,
            "multi-child rejection deviated from exact p: max_diff={max_diff:.4} >= {TOLERANCE_ABS}"
        );
        assert!(
            max_biased_diff > 0.04,
            "negative control failed to detect unadjusted residual bias: max_biased_diff={max_biased_diff:.4}"
        );
    }
}
