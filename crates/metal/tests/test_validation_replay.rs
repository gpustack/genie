//! The multi-step logits replay.
//!
//! A candidate that is wrong only after the state has advanced produces a
//! right first row and a wrong second one. The replay feeds the baseline's
//! tokens back in, so both sides see the same history, and the comparison is
//! made step by step.

use metal::validation::replay::{compare_traces, replay, ReplayModel};
use metal::validation::types::NumericPolicy;

fn threshold() -> metal::validation::types::Threshold {
    metal::validation::types::Threshold::new(1.0e-6, 1.0e-6)
}

/// The sequence the replay drives. It is long enough that a divergence has
/// somewhere to happen.
fn tokens() -> Vec<u32> {
    vec![11, 22, 33, 44, 55, 66, 77, 88]
}

#[test]
fn a_candidate_that_reproduces_the_baseline_passes() {
    let model = ReplayModel::reference(32);
    let baseline = replay(&model, &tokens());
    let candidate = replay(&model, &tokens());

    let comparison = compare_traces(&baseline, &candidate, threshold(), NumericPolicy::strict());
    assert!(
        comparison.is_pass(),
        "the identical replay failed: {comparison:?}"
    );
    assert_eq!(comparison.steps_compared, 8);
    assert_eq!(comparison.token_agreements, 8);
    assert_eq!(comparison.first_divergence, None);
}

#[test]
fn the_replay_feeds_the_baseline_tokens_back_to_the_candidate() {
    let model = ReplayModel::reference(32);
    let tokens = tokens();
    let baseline = replay(&model, &tokens);
    assert_eq!(baseline.tokens(), tokens);

    // The logits of a step depend on the history that came before it. The
    // first step has no history, so it is the same for every sequence, and
    // the second step differs as soon as the history does.
    let other = replay(&model, &[1, 2, 3]);
    assert_eq!(other.steps()[0].logits(), baseline.steps()[0].logits());
    assert_ne!(other.steps()[1].logits(), baseline.steps()[1].logits());
}

#[test]
fn a_candidate_that_diverges_at_one_step_fails_and_names_the_step() {
    let reference = ReplayModel::reference(32);
    let diverging = ReplayModel::diverging_at(32, 3);
    let baseline = replay(&reference, &tokens());
    let candidate = replay(&diverging, &tokens());

    let comparison = compare_traces(&baseline, &candidate, threshold(), NumericPolicy::strict());
    assert!(!comparison.is_pass(), "the diverging replay passed");
    assert_eq!(comparison.first_divergence, Some(3));
}

#[test]
fn a_replay_of_a_different_length_fails() {
    let model = ReplayModel::reference(32);
    let baseline = replay(&model, &tokens());
    let candidate = replay(&model, &tokens()[..4]);

    let comparison = compare_traces(&baseline, &candidate, threshold(), NumericPolicy::strict());
    assert!(!comparison.is_pass());
    assert_eq!(comparison.first_divergence, Some(4));
}

#[test]
fn a_replay_whose_tokens_differ_fails() {
    let model = ReplayModel::reference(32);
    let baseline = replay(&model, &tokens());
    let mut other = tokens();
    other[2] = 999;
    let candidate = replay(&model, &other);

    let comparison = compare_traces(&baseline, &candidate, threshold(), NumericPolicy::strict());
    assert!(!comparison.is_pass());
    assert_eq!(comparison.first_divergence, Some(2));
}
