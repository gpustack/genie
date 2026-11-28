//! The decode step on the committed fixture directory.
//!
//! The fixture is a tiny model with the same architecture as the real one:
//! gated delta layers, full attention every fourth layer, a gated query
//! projection, and a quantized embedding. Running a whole step against it
//! exercises the same kernel sequence as the 27B directory, in milliseconds,
//! so a fault here is the same fault a real run would take a hundred seconds
//! to reach.
//!
//! What this proves is that the chain runs end to end on the device: every
//! dispatch encodes, the command buffer completes, and the step returns a
//! token index inside the vocabulary. It does not prove the numbers match a
//! reference, because the fixture's weights are random.

// Every test in this file reaches a real Metal device, so the whole file is
// behind the device-test feature. A host without a device compiles it out
// rather than failing it.
#![cfg(feature = "device-tests")]
use std::path::{Path, PathBuf};

use qwen3_5::model::Model;

/// The committed fixture directory.
fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/fixture-q4")
}

#[test]
fn a_whole_decode_step_runs_on_the_device() {
    let mut model = Model::open(&fixture(), 16).expect("the fixture model opens");
    let config = model.config().clone();

    let first = model.step(7).expect("the first step completes");
    let second = model.step(first).expect("the second step completes");

    assert!(
        (first as usize) < config.vocab_size,
        "the step returns a token inside the vocabulary: {first}"
    );
    assert!(
        (second as usize) < config.vocab_size,
        "the step returns a token inside the vocabulary: {second}"
    );
    assert_eq!(model.position(), 2, "each step advances one position");
}

#[test]
fn a_step_walks_the_whole_layer_schedule() {
    // Four layers with an interval of four means one full-attention layer and
    // three gated delta layers, so this run touches both layer kinds.
    let mut model = Model::open(&fixture(), 16).expect("the fixture model opens");
    assert_eq!(model.config().full_attention_count(), 1);

    for _ in 0..4 {
        model.step(11).expect("each step completes");
    }
    assert_eq!(model.position(), 4);
}

#[test]
fn the_context_is_a_hard_bound() {
    let mut model = Model::open(&fixture(), 2).expect("the fixture model opens");
    model.step(3).expect("the first step completes");
    model.step(3).expect("the second step completes");
    let error = model
        .step(3)
        .expect_err("a full context refuses another step");
    assert!(
        error.to_string().contains("context"),
        "the error says why: {error}"
    );
}
