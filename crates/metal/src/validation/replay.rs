//! The multi-step logits replay.
//!
//! A single row of logits is a weak proof. A kernel that is wrong only after
//! the state has advanced produces a right first row and a wrong second one,
//! so the gate replays a whole sequence.
//!
//! The replay feeds the baseline's tokens back in, so both sides see the same
//! history. The candidate is not asked what it would have sampled; it is asked
//! for the logits it produces when it is given the sequence the baseline
//! actually ran.
//!
//! A divergence at any step fails the comparison, even when the aggregate
//! error over the whole sequence is small. The aggregate is reported too,
//! because a candidate that drifts slowly is a different failure from one
//! that breaks once, and the two need different fixes.

use serde::{Deserialize, Serialize};

use crate::validation::equivalence::{compare, Verdict};
use crate::validation::types::{NumericPolicy, Threshold};

/// One step of a replayed sequence.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReplayStep {
    token: u32,
    #[serde(with = "crate::validation::bits")]
    logits: Vec<f32>,
}

impl ReplayStep {
    /// A step with the token that was taken and the logits that produced it.
    pub fn new(token: u32, logits: Vec<f32>) -> Self {
        Self { token, logits }
    }

    /// The token that was taken at this step.
    pub fn token(&self) -> u32 {
        self.token
    }

    /// The logits this step produced.
    pub fn logits(&self) -> &[f32] {
        &self.logits
    }
}

/// A replayed sequence.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReplayTrace {
    steps: Vec<ReplayStep>,
}

impl ReplayTrace {
    /// A trace over the given steps.
    ///
    /// The trace is a durable artifact: it is written to disk, read back and
    /// compared. The logits travel as their bit patterns, so a trace that
    /// holds a NaN survives the round trip.
    pub fn new(steps: Vec<ReplayStep>) -> Self {
        Self { steps }
    }

    /// The steps of the trace.
    pub fn steps(&self) -> &[ReplayStep] {
        &self.steps
    }

    /// How many steps the trace holds.
    pub fn len(&self) -> usize {
        self.steps.len()
    }

    /// Whether the trace holds no steps.
    pub fn is_empty(&self) -> bool {
        self.steps.is_empty()
    }

    /// The tokens the trace took, in order.
    pub fn tokens(&self) -> Vec<u32> {
        self.steps.iter().map(ReplayStep::token).collect()
    }
}

/// A model the replay can drive.
///
/// The model turns the history it has been given into logits. It is a host
/// model, so it stands in for the engine's decode step rather than replacing
/// it: what it proves is that the replay protocol carries a divergence from
/// one step to the next.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReplayModel {
    name: String,
    vocabulary: usize,
    divergence: Option<usize>,
}

impl ReplayModel {
    /// A model that does what the frozen baseline does.
    pub fn reference(vocabulary: usize) -> Self {
        Self {
            name: "reference".to_owned(),
            vocabulary,
            divergence: None,
        }
    }

    /// A model that agrees with the baseline until `step` and then drifts.
    ///
    /// The drift is a fixed offset on the logits from that step on, so the
    /// comparison sees a sequence that starts right and goes wrong.
    pub fn diverging_at(vocabulary: usize, step: usize) -> Self {
        Self {
            name: format!("diverging-at-{step}"),
            vocabulary,
            divergence: Some(step),
        }
    }

    /// The model's name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The size of the vocabulary the model produces.
    pub fn vocabulary(&self) -> usize {
        self.vocabulary
    }

    /// The logits the model produces for a history.
    ///
    /// The history is hashed into a seed, so the same history always produces
    /// the same logits and a different history produces different ones.
    pub fn logits(&self, history: &[u32]) -> Vec<f32> {
        let mut seed = 0x9E37_79B9_7F4A_7C15_u64;
        for token in history {
            seed ^= u64::from(*token).wrapping_add(0x9E37_79B9_7F4A_7C15);
            seed = seed.rotate_left(31).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        }

        let mut random = crate::validation::case::SplitMix64::new(seed);
        let mut logits = Vec::with_capacity(self.vocabulary);
        for _ in 0..self.vocabulary {
            logits.push(random.next_signed());
        }

        if let Some(step) = self.divergence {
            if history.len() >= step {
                for logit in &mut logits {
                    *logit += 0.5;
                }
            }
        }

        logits
    }
}

/// Drive a model over a sequence of tokens and collect its logits.
///
/// The tokens are the ones the baseline took. Each step hands the model the
/// history so far, so the candidate sees exactly the sequence the baseline
/// saw.
pub fn replay(model: &ReplayModel, tokens: &[u32]) -> ReplayTrace {
    let mut history: Vec<u32> = Vec::with_capacity(tokens.len());
    let mut steps = Vec::with_capacity(tokens.len());

    for token in tokens {
        let logits = model.logits(&history);
        history.push(*token);
        steps.push(ReplayStep::new(*token, logits));
    }

    ReplayTrace::new(steps)
}

/// The comparison of two replayed sequences.
#[derive(Debug, Clone, PartialEq)]
pub struct ReplayComparison {
    /// How many steps were compared.
    pub steps_compared: usize,
    /// How many steps took the same token.
    pub token_agreements: usize,
    /// The largest absolute error over the whole sequence.
    pub max_abs: f32,
    /// The largest relative error over the whole sequence.
    pub max_rel: f32,
    /// The first step the two sequences disagreed at.
    pub first_divergence: Option<usize>,
    /// The decision.
    pub verdict: Verdict,
}

impl ReplayComparison {
    /// Whether the two sequences agree.
    pub fn is_pass(&self) -> bool {
        self.verdict.is_pass()
    }
}

/// Compare a candidate's replayed sequence against the frozen baseline's.
///
/// # Arguments
///
/// * `baseline` — the frozen baseline's sequence.
/// * `candidate` — the candidate's sequence.
/// * `threshold` — the operator's absolute and relative bounds.
/// * `policy` — the rule for NaN and for infinity.
pub fn compare_traces(
    baseline: &ReplayTrace,
    candidate: &ReplayTrace,
    threshold: Threshold,
    policy: NumericPolicy,
) -> ReplayComparison {
    let steps_compared = baseline.len().min(candidate.len());
    let mut token_agreements = 0usize;
    let mut max_abs = 0.0_f32;
    let mut max_rel = 0.0_f32;
    let mut first_divergence: Option<usize> = None;

    if baseline.len() != candidate.len() {
        first_divergence = Some(steps_compared);
    }

    for step in 0..steps_compared {
        let expected = &baseline.steps()[step];
        let actual = &candidate.steps()[step];

        if expected.token() != actual.token() {
            if first_divergence.is_none() {
                first_divergence = Some(step);
            }
            continue;
        }
        token_agreements += 1;

        let comparison = compare(expected.logits(), actual.logits(), threshold, policy);
        max_abs = max_abs.max(comparison.max_abs);
        max_rel = max_rel.max(comparison.max_rel);
        if !comparison.is_pass() && first_divergence.is_none() {
            first_divergence = Some(step);
        }
    }

    let verdict = if first_divergence.is_none() {
        Verdict::Pass
    } else {
        Verdict::Fail
    };

    ReplayComparison {
        steps_compared,
        token_agreements,
        max_abs,
        max_rel,
        first_divergence,
        verdict,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn threshold() -> Threshold {
        Threshold::new(1.0e-6, 1.0e-6)
    }

    #[test]
    fn an_identical_replay_passes() {
        let model = ReplayModel::reference(16);
        let tokens = vec![1, 2, 3, 4];
        let baseline = replay(&model, &tokens);
        let candidate = replay(&model, &tokens);
        let comparison =
            compare_traces(&baseline, &candidate, threshold(), NumericPolicy::strict());
        assert!(comparison.is_pass());
        assert_eq!(comparison.steps_compared, 4);
        assert_eq!(comparison.token_agreements, 4);
    }

    #[test]
    fn a_replay_that_diverges_fails_and_names_the_step() {
        let reference = ReplayModel::reference(16);
        let diverging = ReplayModel::diverging_at(16, 2);
        let tokens = vec![1, 2, 3, 4, 5];
        let baseline = replay(&reference, &tokens);
        let candidate = replay(&diverging, &tokens);
        let comparison =
            compare_traces(&baseline, &candidate, threshold(), NumericPolicy::strict());
        assert!(!comparison.is_pass());
        assert_eq!(comparison.first_divergence, Some(2));
    }

    #[test]
    fn a_replay_of_a_different_length_fails() {
        let model = ReplayModel::reference(16);
        let baseline = replay(&model, &[1, 2, 3]);
        let candidate = replay(&model, &[1, 2]);
        let comparison =
            compare_traces(&baseline, &candidate, threshold(), NumericPolicy::strict());
        assert!(!comparison.is_pass());
        assert_eq!(comparison.first_divergence, Some(2));
    }
}
