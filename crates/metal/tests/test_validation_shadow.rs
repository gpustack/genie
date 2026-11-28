//! The shadow A/B timing.
//!
//! The candidate runs shadow-side with its own state. The load-bearing part
//! is the isolation: a write on the shadow side never reaches the buffer a
//! real request reads.

use std::time::Duration;

use metal::validation::shadow::{
    ShadowOutcome, ShadowSession, Throughput, TimingSample, TimingSummary,
};

#[test]
fn a_shadow_write_does_not_reach_the_live_state() {
    let mut session = ShadowSession::new(8);
    session.live_write(3, 1.0).expect("the index is inside");
    session.shadow_write(3, 2.0).expect("the index is inside");

    assert_eq!(session.live_values()[3], 1.0);
    assert_eq!(session.shadow_values()[3], 2.0);
}

#[test]
fn a_shadow_write_outside_the_buffer_is_refused() {
    let mut session = ShadowSession::new(4);
    assert!(session.shadow_write(4, 1.0).is_err());
    assert!(session.live_write(4, 1.0).is_err());
}

#[test]
fn the_outcome_reports_both_sides() {
    let outcome = ShadowOutcome {
        baseline_ttft: Duration::from_millis(10),
        candidate_ttft: Duration::from_millis(9),
        baseline_throughput: Throughput::new(100, Duration::from_secs(1)),
        candidate_throughput: Throughput::new(120, Duration::from_secs(1)),
    };
    assert_eq!(outcome.baseline_ttft, Duration::from_millis(10));
    assert_eq!(outcome.candidate_ttft, Duration::from_millis(9));
    assert_eq!(outcome.baseline_throughput.tokens_per_second(), Some(100.0));
    assert_eq!(
        outcome.candidate_throughput.tokens_per_second(),
        Some(120.0)
    );
    assert!(!outcome.is_regression());
}

#[test]
fn a_slower_candidate_is_reported_as_a_regression() {
    let outcome = ShadowOutcome {
        baseline_ttft: Duration::from_millis(10),
        candidate_ttft: Duration::from_millis(15),
        baseline_throughput: Throughput::new(100, Duration::from_secs(1)),
        candidate_throughput: Throughput::new(80, Duration::from_secs(1)),
    };
    assert!(outcome.is_regression());
    let ttft = outcome.ttft_regression().expect("the ratio is there");
    let throughput = outcome.throughput_regression().expect("the ratio is there");
    assert!((ttft - 0.5).abs() < 1.0e-9, "the ratio was {ttft}");
    assert!(
        (throughput + 0.2).abs() < 1.0e-9,
        "the ratio was {throughput}"
    );
}

#[test]
fn a_measurement_with_no_time_in_it_has_no_rate() {
    let throughput = Throughput::new(10, Duration::ZERO);
    assert_eq!(throughput.tokens_per_second(), None);
}

#[test]
fn the_summary_of_no_samples_says_nothing_was_measured() {
    let summary = TimingSummary::of(&[]);
    assert_eq!(summary.count, 0);
    assert_eq!(summary.mean, Duration::ZERO);
}

#[test]
fn the_summary_reports_the_median_and_the_tail() {
    let samples: Vec<TimingSample> = (1..=9)
        .map(|value| TimingSample::new(Duration::from_millis(value)))
        .collect();
    let summary = TimingSummary::of(&samples);
    assert_eq!(summary.count, 9);
    assert_eq!(summary.median, Duration::from_millis(5));
    assert_eq!(summary.p95, Duration::from_millis(9));
    assert_eq!(summary.fastest, Duration::from_millis(1));
    assert_eq!(summary.slowest, Duration::from_millis(9));
}
