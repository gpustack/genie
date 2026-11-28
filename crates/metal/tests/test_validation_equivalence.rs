//! The numeric equivalence and the coverage of the case set.
//!
//! The cases have to reach the places a kernel goes wrong: several shapes,
//! several dtypes, several strides, the edges of the float range, and the
//! trailing partial tile.

use std::collections::BTreeSet;

use metal::validation::canary::CanarySet;
use metal::validation::case::{CaseGenerator, CaseKind};
use metal::validation::equivalence::{compare, Verdict};
use metal::validation::operators::OperatorProfile;
use metal::validation::reference::FrozenReference;
use metal::validation::types::{KernelDtype, NonFinitePolicy, NumericPolicy, Operator, Threshold};

fn generator() -> CaseGenerator {
    CaseGenerator::new(0x5EED)
}

/// Every case the generator produces for one operator.
fn all_cases(operator: Operator) -> Vec<metal::validation::case::TestCase> {
    let generator = generator();
    generator
        .development_cases(operator)
        .into_iter()
        .chain(generator.canary_cases(operator))
        .collect()
}

#[test]
fn the_case_set_covers_several_shapes() {
    let shapes: BTreeSet<(usize, usize, usize)> = all_cases(Operator::ScaleAdd)
        .iter()
        .map(|case| {
            (
                case.shape().rows(),
                case.shape().cols(),
                case.shape().tile(),
            )
        })
        .collect();
    assert!(
        shapes.len() >= 4,
        "the case set covers {shapes:?} and needs more than one shape"
    );
}

#[test]
fn the_case_set_covers_several_dtypes() {
    let dtypes: BTreeSet<KernelDtype> = all_cases(Operator::ScaleAdd)
        .iter()
        .map(|case| case.dtype())
        .collect();
    assert!(dtypes.len() >= 4, "the case set covers {dtypes:?}");
}

#[test]
fn the_case_set_covers_the_quantized_layouts() {
    let dtypes: BTreeSet<KernelDtype> = all_cases(Operator::ScaleAdd)
        .iter()
        .map(|case| case.dtype())
        .collect();
    assert!(
        dtypes.contains(&KernelDtype::U4Group64),
        "the affine four-bit layout is not covered"
    );
    assert!(
        dtypes.contains(&KernelDtype::U8),
        "the byte layout the FP8 weights are stored as is not covered"
    );
    assert!(
        dtypes.contains(&KernelDtype::I8),
        "the quantized key-value layout is not covered"
    );
    assert!(KernelDtype::U4Group64.is_quantized());
    assert_eq!(KernelDtype::U4Group64.group_size(), 64);
}

#[test]
fn the_case_set_covers_several_strides() {
    let strides: BTreeSet<(usize, usize)> = all_cases(Operator::ScaleAdd)
        .iter()
        .map(|case| (case.stride().row(), case.stride().col()))
        .collect();
    assert!(strides.len() >= 2, "the case set covers {strides:?}");
}

#[test]
fn the_case_set_covers_a_trailing_partial_tile() {
    let tails = all_cases(Operator::ScaleAdd)
        .iter()
        .filter(|case| case.shape().has_tail())
        .count();
    assert!(tails > 0, "no case exercises a trailing partial tile");
    assert!(all_cases(Operator::ScaleAdd)
        .iter()
        .any(|case| case.kind() == CaseKind::Tail));
}

#[test]
fn a_boundary_case_carries_the_edges_of_the_float_range() {
    let boundary = all_cases(Operator::ScaleAdd)
        .into_iter()
        .find(|case| case.kind() == CaseKind::Boundary)
        .expect("the set holds a boundary case");
    let input = boundary.input();
    assert!(input.iter().any(|value| value.is_nan()));
    assert!(input.contains(&f32::INFINITY));
    assert!(input.contains(&f32::NEG_INFINITY));
    assert!(input.contains(&f32::MAX));
    assert!(input.contains(&0.0));
}

#[test]
fn a_padded_stride_leaves_a_gap_no_correct_program_can_produce() {
    let padded = all_cases(Operator::ScaleAdd)
        .into_iter()
        .find(|case| case.stride().row() > case.shape().cols())
        .expect("the set holds a padded case");
    let input = padded.input();
    let gap = padded.stride().offset(0, padded.shape().cols());
    assert!(input[gap].is_nan());
}

#[test]
fn the_canary_set_is_held_out_from_the_development_set() {
    let generator = generator();
    let canary = CanarySet::hold_out(&generator, Operator::ScaleAdd).expect("the seeds differ");
    assert!(!canary.is_empty());
    assert!(!canary.is_reachable_from(generator.seed()));

    let development = generator.development_cases(Operator::ScaleAdd);
    for case in canary.cases() {
        assert!(case.is_held_out());
        assert!(!development.contains(case));
    }
}

#[test]
fn the_canary_set_covers_a_trailing_partial_tile() {
    let generator = generator();
    let canary = CanarySet::hold_out(&generator, Operator::ScaleAdd).expect("the seeds differ");
    assert!(
        canary.cases().iter().any(|case| case.shape().has_tail()),
        "the held-out set reaches no trailing partial tile"
    );
}

#[test]
fn the_frozen_reference_keeps_the_canary_out_of_the_development_view() {
    let profile = OperatorProfile::for_operator(Operator::ScaleAdd);
    let reference = FrozenReference::freeze_from_cases(&profile, &generator(), 1);
    let development = reference.development_cases();
    let canary = reference.canary_cases();
    assert!(!canary.is_empty());
    assert!(!development.is_empty());
    for case in &canary {
        assert!(case.case().is_held_out());
        assert!(!development
            .iter()
            .any(|other| other.case().id() == case.case().id()));
    }
}

#[test]
fn each_operator_carries_its_own_thresholds() {
    let scale = OperatorProfile::for_operator(Operator::ScaleAdd);
    let convolution = OperatorProfile::for_operator(Operator::Conv1dSilu);
    assert_ne!(scale.threshold(), convolution.threshold());
    assert!(scale.threshold().max_abs() > 0.0);
    assert!(scale.threshold().max_rel() > 0.0);
}

#[test]
fn a_value_inside_the_threshold_passes_and_one_outside_fails() {
    let threshold = Threshold::new(1.0e-3, 1.0e-3);
    let inside = compare(&[1.0], &[1.0 + 1.0e-4], threshold, NumericPolicy::strict());
    assert!(inside.is_pass());

    let outside = compare(&[1.0], &[1.0 + 1.0], threshold, NumericPolicy::strict());
    assert!(!outside.is_pass());
    assert_eq!(outside.verdict, Verdict::Fail);
}

#[test]
fn a_nan_mismatch_is_a_failure_under_the_strict_policy() {
    let threshold = Threshold::new(1.0e-3, 1.0e-3);
    let result = compare(&[f32::NAN], &[0.0], threshold, NumericPolicy::strict());
    assert!(!result.is_pass());
}

#[test]
fn an_infinite_mismatch_is_a_failure_under_the_strict_policy() {
    let threshold = Threshold::new(1.0e-3, 1.0e-3);
    let result = compare(
        &[f32::INFINITY],
        &[f32::MAX],
        threshold,
        NumericPolicy::strict(),
    );
    assert!(!result.is_pass());
}

#[test]
fn a_non_finite_value_can_be_left_out_and_is_counted() {
    let threshold = Threshold::new(1.0e-3, 1.0e-3);
    let policy = NumericPolicy::new(NonFinitePolicy::Ignore, NonFinitePolicy::Ignore);
    let result = compare(&[f32::NAN, 1.0], &[0.0, 1.0], threshold, policy);
    assert!(result.is_pass());
    assert_eq!(result.ignored, 1);
    assert_eq!(result.compared, 1);
}

#[test]
fn a_length_mismatch_fails() {
    let threshold = Threshold::new(1.0e-3, 1.0e-3);
    let result = compare(&[1.0, 2.0], &[1.0], threshold, NumericPolicy::strict());
    assert!(!result.is_pass());
    assert!(result.length_mismatch);
}
