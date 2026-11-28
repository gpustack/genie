//! The numeric comparison the gate decides on.
//!
//! A candidate's output is compared against the frozen reference under one
//! operator's thresholds. Two rules matter and both are stated here rather
//! than left to a reader.
//!
//! **A value passes on either bound.** The absolute error and the relative
//! error are both computed, and a value passes when either one is inside its
//! bound. Requiring both would fail every value whose expected magnitude is
//! near zero, which is exactly where the absolute error is the meaningful
//! measure.
//!
//! **The relative error is symmetric.** It is the absolute error over the
//! larger of the two magnitudes. The usual one-sided form divides by the
//! expected value, which is undefined when the expected value is zero and
//! needs an epsilon that then decides the case by itself.
//!
//! The non-finite values are not compared by magnitude, so they have their
//! own rule. Under a "must match" policy two NaNs are equal and two
//! infinities of the same sign are equal; anything else is a mismatch. Under
//! an "ignore" policy they are left out and counted, so a report says how
//! many were skipped rather than dropping them silently.

use crate::validation::types::{NonFinitePolicy, NumericPolicy, Threshold};

/// The decision a comparison reached.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    /// The candidate matched the reference.
    Pass,
    /// The candidate did not match the reference.
    Fail,
}

impl Verdict {
    /// Whether this verdict is a pass.
    pub fn is_pass(self) -> bool {
        matches!(self, Self::Pass)
    }
}

/// Why one value did not match.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MismatchReason {
    /// The value is finite and its error is outside both bounds.
    OutsideThreshold,
    /// One side is a NaN and the other is not.
    NotANumber,
    /// One side is infinite and the other is not.
    NotInfinite,
    /// Both sides are infinite but their signs differ.
    DifferentInfinity,
}

/// One value that did not match.
#[derive(Debug, Clone, PartialEq)]
pub struct Mismatch {
    /// Where in the output the value is.
    pub index: usize,
    /// What the reference holds.
    pub expected: f32,
    /// What the candidate produced.
    pub actual: f32,
    /// The absolute error.
    pub abs_error: f32,
    /// The relative error.
    pub rel_error: f32,
    /// Why the value did not match.
    pub reason: MismatchReason,
}

/// The result of comparing one candidate output against the reference.
#[derive(Debug, Clone, PartialEq)]
pub struct Comparison {
    /// How many values were compared.
    pub compared: usize,
    /// How many values did not match.
    pub mismatches: usize,
    /// How many values were left out by the policy.
    pub ignored: usize,
    /// The largest absolute error over the compared values.
    pub max_abs: f32,
    /// The largest relative error over the compared values.
    pub max_rel: f32,
    /// Whether the two outputs had different lengths.
    pub length_mismatch: bool,
    /// The first value that did not match.
    pub first_mismatch: Option<Mismatch>,
    /// The decision.
    pub verdict: Verdict,
}

impl Comparison {
    /// Whether the comparison passed.
    pub fn is_pass(&self) -> bool {
        self.verdict.is_pass()
    }
}

/// The relative error between two finite values.
///
/// The denominator is the larger of the two magnitudes, so the result stays
/// within one and never divides by zero. Two values that are both zero have
/// no relative error, and the answer is zero.
pub fn relative_error(expected: f32, actual: f32) -> f32 {
    let absolute = (expected - actual).abs();
    let scale = expected.abs().max(actual.abs());
    if scale == 0.0 {
        0.0
    } else {
        absolute / scale
    }
}

/// Compare a candidate's output against the frozen reference.
///
/// # Arguments
///
/// * `expected` — the reference's output.
/// * `actual` — the candidate's output.
/// * `threshold` — the operator's absolute and relative bounds.
/// * `policy` — the rule for NaN and for infinity.
pub fn compare(
    expected: &[f32],
    actual: &[f32],
    threshold: Threshold,
    policy: NumericPolicy,
) -> Comparison {
    let length_mismatch = expected.len() != actual.len();
    let shared = expected.len().min(actual.len());

    let mut compared = 0usize;
    let mut mismatches = 0usize;
    let mut ignored = 0usize;
    let mut max_abs = 0.0_f32;
    let mut max_rel = 0.0_f32;
    let mut first_mismatch: Option<Mismatch> = None;

    for index in 0..shared {
        let reference = expected[index];
        let candidate = actual[index];

        if reference.is_nan() || candidate.is_nan() {
            if policy.nan() == NonFinitePolicy::Ignore {
                ignored += 1;
                continue;
            }
            compared += 1;
            if reference.is_nan() && candidate.is_nan() {
                continue;
            }
            mismatches += 1;
            let mismatch = Mismatch {
                index,
                expected: reference,
                actual: candidate,
                abs_error: f32::INFINITY,
                rel_error: f32::INFINITY,
                reason: MismatchReason::NotANumber,
            };
            if first_mismatch.is_none() {
                first_mismatch = Some(mismatch);
            }
            continue;
        }

        if reference.is_infinite() || candidate.is_infinite() {
            if policy.infinity() == NonFinitePolicy::Ignore {
                ignored += 1;
                continue;
            }
            compared += 1;
            if reference == candidate {
                continue;
            }
            mismatches += 1;
            let reason = if reference.is_infinite() && candidate.is_infinite() {
                MismatchReason::DifferentInfinity
            } else {
                MismatchReason::NotInfinite
            };
            let mismatch = Mismatch {
                index,
                expected: reference,
                actual: candidate,
                abs_error: f32::INFINITY,
                rel_error: f32::INFINITY,
                reason,
            };
            if first_mismatch.is_none() {
                first_mismatch = Some(mismatch);
            }
            continue;
        }

        compared += 1;
        let abs_error = (reference - candidate).abs();
        let rel_error = relative_error(reference, candidate);
        max_abs = max_abs.max(abs_error);
        max_rel = max_rel.max(rel_error);

        if abs_error > threshold.max_abs() && rel_error > threshold.max_rel() {
            mismatches += 1;
            let mismatch = Mismatch {
                index,
                expected: reference,
                actual: candidate,
                abs_error,
                rel_error,
                reason: MismatchReason::OutsideThreshold,
            };
            if first_mismatch.is_none() {
                first_mismatch = Some(mismatch);
            }
        }
    }

    let verdict = if length_mismatch || mismatches > 0 {
        Verdict::Fail
    } else {
        Verdict::Pass
    };

    Comparison {
        compared,
        mismatches,
        ignored,
        max_abs,
        max_rel,
        length_mismatch,
        first_mismatch,
        verdict,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::validation::types::NonFinitePolicy;

    fn threshold() -> Threshold {
        Threshold::new(1.0e-6, 1.0e-6)
    }

    #[test]
    fn equal_values_pass() {
        let result = compare(
            &[1.0, 2.0],
            &[1.0, 2.0],
            threshold(),
            NumericPolicy::strict(),
        );
        assert!(result.is_pass());
        assert_eq!(result.compared, 2);
        assert_eq!(result.mismatches, 0);
    }

    #[test]
    fn a_value_outside_both_bounds_fails() {
        let result = compare(&[1.0], &[1.5], threshold(), NumericPolicy::strict());
        assert!(!result.is_pass());
        assert_eq!(result.mismatches, 1);
        let mismatch = result.first_mismatch.expect("the failure is reported");
        assert_eq!(mismatch.reason, MismatchReason::OutsideThreshold);
    }

    #[test]
    fn the_absolute_bound_alone_can_admit_a_value() {
        let result = compare(&[0.0], &[1.0e-9], threshold(), NumericPolicy::strict());
        assert!(result.is_pass());
    }

    #[test]
    fn two_nans_match_under_a_strict_policy() {
        let result = compare(
            &[f32::NAN],
            &[f32::NAN],
            threshold(),
            NumericPolicy::strict(),
        );
        assert!(result.is_pass());
    }

    #[test]
    fn a_nan_against_a_number_fails_under_a_strict_policy() {
        let result = compare(&[f32::NAN], &[1.0], threshold(), NumericPolicy::strict());
        assert!(!result.is_pass());
        let mismatch = result.first_mismatch.expect("the failure is reported");
        assert_eq!(mismatch.reason, MismatchReason::NotANumber);
    }

    #[test]
    fn a_nan_is_counted_and_skipped_under_an_ignoring_policy() {
        let policy = NumericPolicy::new(NonFinitePolicy::Ignore, NonFinitePolicy::Ignore);
        let result = compare(&[f32::NAN], &[1.0], threshold(), policy);
        assert!(result.is_pass());
        assert_eq!(result.ignored, 1);
    }

    #[test]
    fn infinities_of_different_signs_do_not_match() {
        let result = compare(
            &[f32::INFINITY],
            &[f32::NEG_INFINITY],
            threshold(),
            NumericPolicy::strict(),
        );
        assert!(!result.is_pass());
        let mismatch = result.first_mismatch.expect("the failure is reported");
        assert_eq!(mismatch.reason, MismatchReason::DifferentInfinity);
    }

    #[test]
    fn different_lengths_fail() {
        let result = compare(&[1.0, 2.0], &[1.0], threshold(), NumericPolicy::strict());
        assert!(!result.is_pass());
        assert!(result.length_mismatch);
    }
}
