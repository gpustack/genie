//! The capture plan's lifecycle on the committed fixture directory.
//!
//! The engine re-arms the target's capture plan at the request boundary, and
//! the drafter's rings are committed from that plan. The plan's lifecycle is
//! therefore part of the request path, and it has three properties this file
//! pins:
//!
//! - the plan holds the rows it was given, and a block longer than that is
//!   refused by name rather than truncated;
//! - a reset drops the plan, so a plan whose contents belong to another
//!   request cannot be read;
//! - a plan can be re-armed after a reset, and it comes back with the same
//!   shape.
//!
//! The fixture is the tiny model with the real architecture, so the plan's
//! geometry is the geometry the 27B directory has.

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

/// The fixture's full-attention layer, which is the only kind the fixture has.
const ATTENTION_LAYER: usize = 0;

/// The block the plan is given.
const ROWS: usize = 4;

/// Open the fixture with a plan armed.
fn planned() -> Model {
    let mut model = Model::open(&fixture(), 16).expect("the fixture model opens");
    model
        .capture_hidden(&[ATTENTION_LAYER], ROWS)
        .expect("the capture is planned");
    model
}

#[test]
fn a_planned_capture_holds_the_rows_it_was_given() {
    let model = planned();
    let plan = model.captured().expect("the plan is live");
    assert_eq!(
        plan.rows(),
        ROWS,
        "the plan holds the rows the caller gave it"
    );
}

#[test]
fn a_block_no_longer_than_the_plan_runs() {
    let mut model = planned();
    model
        .forward_block(&[7, 8, 9], |_, _| Ok(()))
        .expect("a block inside the plan's rows runs");
}

#[test]
fn a_block_longer_than_the_plan_is_refused_by_name() {
    let mut model = planned();
    let error = model
        .forward_block(&[7, 8, 9, 10, 11], |_, _| Ok(()))
        .expect_err("a block longer than the plan is refused");
    assert!(
        matches!(
            error,
            qwen3_5::model::ModelError::Capture(qwen3_5::CaptureError::BlockTooLong { .. })
        ),
        "the refusal names the block that did not fit: {error}"
    );
}

#[test]
fn a_reset_drops_the_plan() {
    let mut model = planned();
    model.reset();
    assert!(
        model.captured().is_none(),
        "a plan whose contents belong to another request must not survive a reset"
    );
}

#[test]
fn a_plan_can_be_re_armed_after_a_reset() {
    let mut model = planned();
    model.reset();
    model
        .capture_hidden(&[ATTENTION_LAYER], ROWS)
        .expect("the capture is re-armed");
    let plan = model.captured().expect("the plan is live again");
    assert_eq!(
        plan.rows(),
        ROWS,
        "the re-armed plan has the session's shape, not a new one"
    );
    model
        .forward_block(&[7, 8, 9], |_, _| Ok(()))
        .expect("a block inside the re-armed plan's rows runs");
}
