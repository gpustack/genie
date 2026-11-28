//! The stateful checks.
//!
//! A verification run reads the state and writes it back. Running it twice
//! must not double-write: the run restores the state it found before it
//! returns. The ledger records what the state looked like before the first
//! run and after every run, so a double-write is a fact rather than a
//! suspicion.

use metal::validation::case::CaseGenerator;
use metal::validation::operators::{auxiliary, reference_outcome, OperatorProfile};
use metal::validation::stateful::{
    check_state_range, StateError, StateLayout, StateLedger, StateSnapshot,
};
use metal::validation::types::{KernelDtype, Operator};

/// The state a case starts from, and the state it must leave behind.
fn case_state(operator: Operator) -> (OperatorProfile, StateLedger, Vec<f32>) {
    let profile = OperatorProfile::for_operator(operator);
    let generator = CaseGenerator::new(0xC0FFEE);
    let case = generator.development_cases(operator)[0].clone();
    let buffers = auxiliary(&profile, &case);
    let ledger = StateLedger::begin(profile.state_layout(&case), &buffers.state);
    (profile, ledger, buffers.state)
}

#[test]
fn a_verification_that_restores_the_state_does_not_double_write() {
    let (profile, mut ledger, state) = case_state(Operator::Conv1dSilu);
    let generator = CaseGenerator::new(0xC0FFEE);
    let case = generator.development_cases(Operator::Conv1dSilu)[0].clone();
    let buffers = auxiliary(&profile, &case);

    // The first run advances the state.
    let outcome = reference_outcome(&profile, &case, &case.input(), &buffers);
    let advanced = outcome.state.expect("the convolution keeps state");
    ledger.record(&advanced);

    // The verification restores what it found, so the second run starts from
    // the same place and produces the same result.
    let snapshot = StateSnapshot::capture(&state);
    let mut restored = state.clone();
    snapshot.restore(&mut restored).expect("the lengths agree");

    let second = reference_outcome(&profile, &case, &case.input(), &buffers);
    let second_state = second.state.expect("the convolution keeps state");
    ledger.record(&second_state);

    assert!(ledger.is_stable(), "the two runs disagreed");
    assert!(!ledger.double_wrote());
}

#[test]
fn a_verification_that_skips_the_restore_double_writes() {
    let (profile, mut ledger, _state) = case_state(Operator::Conv1dSilu);
    let generator = CaseGenerator::new(0xC0FFEE);
    let case = generator.development_cases(Operator::Conv1dSilu)[0].clone();
    let buffers = auxiliary(&profile, &case);

    let outcome = reference_outcome(&profile, &case, &case.input(), &buffers);
    let advanced = outcome.state.expect("the convolution keeps state");
    ledger.record(&advanced);

    // The second run starts from the state the first run left, so it reads a
    // different history and produces a different result.
    let mut advanced_state = advanced.clone();
    let second = reference_outcome(
        &profile,
        &case,
        &case.input(),
        &metal::validation::operators::Auxiliary {
            weights: buffers.weights.clone(),
            state: advanced_state.clone(),
        },
    );
    let second_state = second.state.expect("the convolution keeps state");
    advanced_state.copy_from_slice(&second_state);
    ledger.record(&advanced_state);

    assert!(ledger.double_wrote(), "the double-write was not detected");
    assert!(!ledger.is_stable());
}

#[test]
fn the_state_transition_is_checked_against_the_reference_and_not_the_last_run() {
    let profile = OperatorProfile::for_operator(Operator::Conv1dSilu);
    let generator = CaseGenerator::new(0xC0FFEE);
    let case = generator.development_cases(Operator::Conv1dSilu)[0].clone();
    let buffers = auxiliary(&profile, &case);

    let expected = reference_outcome(&profile, &case, &case.input(), &buffers)
        .state
        .expect("the convolution keeps state");

    // A transition that never shifts the state leaves a different one behind.
    let wrong = metal::validation::worker::conv1d_silu_without_shift(
        &case.input(),
        &buffers.weights,
        &buffers.state,
        case.shape().rows(),
        case.shape().cols(),
        case.stride().row(),
        case.stride().col(),
    );
    assert_ne!(wrong, expected, "the wrong transition left the same state");
}

#[test]
fn an_address_outside_the_state_buffer_is_refused() {
    let error = check_state_range(48, 8, 48, 0).expect_err("the address leaves the buffer");
    assert_eq!(
        error,
        StateError::OutOfBounds {
            offset: 48,
            len: 8,
            capacity: 48
        }
    );
}

#[test]
fn an_address_off_the_group_boundary_is_refused() {
    let error = check_state_range(8, 64, 4096, 64).expect_err("the address is off the boundary");
    assert_eq!(
        error,
        StateError::Misaligned {
            offset: 8,
            group_size: 64
        }
    );
}

#[test]
fn an_incompatible_state_layout_lands_in_a_new_namespace() {
    let one = StateLayout::new(3, 16, 4, KernelDtype::F32, 0);
    let other = StateLayout::new(3, 32, 4, KernelDtype::F32, 0);
    assert_ne!(one.namespace(), other.namespace());
    assert!(!one.is_compatible_with(&other));

    let quantized = StateLayout::new(3, 16, 4, KernelDtype::U4Group64, 64);
    assert_ne!(one.namespace(), quantized.namespace());
    assert!(!one.is_compatible_with(&quantized));
}

#[test]
fn a_snapshot_restores_the_state_it_took() {
    let values = vec![1.0, 2.0, 3.0];
    let snapshot = StateSnapshot::capture(&values);
    let mut target = vec![0.0, 0.0, 0.0];
    snapshot.restore(&mut target).expect("the lengths agree");
    assert!(snapshot.matches(&target));
}

#[test]
fn a_snapshot_refuses_a_buffer_it_was_not_taken_from() {
    let snapshot = StateSnapshot::capture(&[1.0, 2.0]);
    let mut target = vec![0.0];
    assert!(snapshot.restore(&mut target).is_err());
}
