//! The cache-key binding.
//!
//! A compiled pipeline may only be reused by a request that agrees with it on
//! every fact that changes the compiled program. Each test here changes one
//! fact and checks that the key changed with it.

use metal::identity::{ConstantValue, FunctionConstant, GpuFamily};
use metal::validation::key::{CandidateIdentity, CandidateOptions, SdkIdentity, ValidationKey};
use metal::validation::stateful::StateLayout;
use metal::validation::types::{KernelDtype, KernelShape};

fn identity() -> CandidateIdentity {
    CandidateIdentity::new(
        "scale_add_fast",
        "digest-1",
        "scale_add",
        CandidateOptions::new().with("threads", "64"),
        vec![KernelShape::new(4, 64, 32)],
        vec![KernelDtype::F32],
        vec![FunctionConstant::new(0, ConstantValue::Float(0.5))],
    )
}

fn key(candidate: CandidateIdentity) -> ValidationKey {
    ValidationKey::new(
        candidate,
        GpuFamily::Metal4,
        "Test Device",
        SdkIdentity::new("macosx", "15.5"),
        "24A335",
        StateLayout::none(),
    )
}

fn baseline() -> ValidationKey {
    key(identity())
}

#[test]
fn the_same_candidate_produces_the_same_digest() {
    assert_eq!(baseline().digest(), baseline().digest());
}

#[test]
fn a_changed_source_hash_changes_the_key() {
    let other = CandidateIdentity::new(
        "scale_add_fast",
        "digest-2",
        "scale_add",
        CandidateOptions::new().with("threads", "64"),
        vec![KernelShape::new(4, 64, 32)],
        vec![KernelDtype::F32],
        vec![FunctionConstant::new(0, ConstantValue::Float(0.5))],
    );
    assert_ne!(baseline().digest(), key(other).digest());
}

#[test]
fn a_changed_function_constant_changes_the_key() {
    let other = CandidateIdentity::new(
        "scale_add_fast",
        "digest-1",
        "scale_add",
        CandidateOptions::new().with("threads", "64"),
        vec![KernelShape::new(4, 64, 32)],
        vec![KernelDtype::F32],
        vec![FunctionConstant::new(0, ConstantValue::Float(0.25))],
    );
    assert_ne!(baseline().digest(), key(other).digest());
}

#[test]
fn a_changed_option_changes_the_key() {
    let other = CandidateIdentity::new(
        "scale_add_fast",
        "digest-1",
        "scale_add",
        CandidateOptions::new().with("threads", "128"),
        vec![KernelShape::new(4, 64, 32)],
        vec![KernelDtype::F32],
        vec![FunctionConstant::new(0, ConstantValue::Float(0.5))],
    );
    assert_ne!(baseline().digest(), key(other).digest());
}

#[test]
fn a_changed_shape_changes_the_key() {
    let other = CandidateIdentity::new(
        "scale_add_fast",
        "digest-1",
        "scale_add",
        CandidateOptions::new().with("threads", "64"),
        vec![KernelShape::new(4, 128, 32)],
        vec![KernelDtype::F32],
        vec![FunctionConstant::new(0, ConstantValue::Float(0.5))],
    );
    assert_ne!(baseline().digest(), key(other).digest());
}

#[test]
fn a_changed_dtype_changes_the_key() {
    let other = CandidateIdentity::new(
        "scale_add_fast",
        "digest-1",
        "scale_add",
        CandidateOptions::new().with("threads", "64"),
        vec![KernelShape::new(4, 64, 32)],
        vec![KernelDtype::U4Group64],
        vec![FunctionConstant::new(0, ConstantValue::Float(0.5))],
    );
    assert_ne!(baseline().digest(), key(other).digest());
}

#[test]
fn a_changed_gpu_family_changes_the_key() {
    let other = ValidationKey::new(
        identity(),
        GpuFamily::Metal3,
        "Test Device",
        SdkIdentity::new("macosx", "15.5"),
        "24A335",
        StateLayout::none(),
    );
    assert_ne!(baseline().digest(), other.digest());
}

#[test]
fn a_changed_sdk_changes_the_key() {
    let other = ValidationKey::new(
        identity(),
        GpuFamily::Metal4,
        "Test Device",
        SdkIdentity::new("macosx", "26.0"),
        "24A335",
        StateLayout::none(),
    );
    assert_ne!(baseline().digest(), other.digest());
}

#[test]
fn a_changed_state_layout_produces_a_new_namespace() {
    let other = ValidationKey::new(
        identity(),
        GpuFamily::Metal4,
        "Test Device",
        SdkIdentity::new("macosx", "15.5"),
        "24A335",
        StateLayout::new(3, 16, 4, KernelDtype::F32, 0),
    );
    assert_ne!(baseline().namespace(), other.namespace());
    assert!(!baseline()
        .namespace()
        .is_compatible_with(&other.namespace()));
    assert!(baseline()
        .namespace()
        .is_compatible_with(&baseline().namespace()));
}

#[test]
fn two_different_keys_cannot_produce_the_same_encoding() {
    let one = baseline().canonical_encoding();
    let two = key(CandidateIdentity::new(
        "scale_add_fast",
        "digest-2",
        "scale_add",
        CandidateOptions::new().with("threads", "64"),
        vec![KernelShape::new(4, 64, 32)],
        vec![KernelDtype::F32],
        vec![FunctionConstant::new(0, ConstantValue::Float(0.5))],
    ))
    .canonical_encoding();
    assert_ne!(one, two);
    // The encoding is length-prefixed, so the two strings differ inside a
    // field rather than by running past the end of one.
    assert_eq!(one.len(), two.len());
}

#[test]
fn the_options_do_not_depend_on_the_order_they_were_stated_in() {
    let one = CandidateOptions::new().with("a", "1").with("b", "2");
    let other = CandidateOptions::new().with("b", "2").with("a", "1");
    assert_eq!(one, other);
    assert_eq!(one.entries(), other.entries());
}

#[test]
fn the_key_names_every_fact_it_binds() {
    let key = baseline();
    assert_eq!(key.candidate().source_digest(), "digest-1");
    assert_eq!(key.candidate().function(), "scale_add");
    assert_eq!(key.candidate().constants().len(), 1);
    assert_eq!(key.candidate().shapes().len(), 1);
    assert_eq!(key.candidate().dtypes().len(), 1);
    assert_eq!(key.gpu_family(), GpuFamily::Metal4);
    assert_eq!(key.sdk().version(), "15.5");
    assert_eq!(key.os_build(), "24A335");
}
