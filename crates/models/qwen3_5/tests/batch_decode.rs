//! The batched decode against the serial decode.
//!
//! # What the contract is
//!
//! A batched decode runs N requests' decode steps through one model forward,
//! so the weights are read once for the batch instead of once per request. The
//! contract is that the batched path is the serial path: a request's row in a
//! batch is the row the serial decode writes for that request, bit for bit.
//!
//! A tolerance would not be a contract here. The batched decode has to be
//! indistinguishable from the serial one, so the comparison is on the bits.
//!
//! # What is compared
//!
//! The logits, which are the model's own output and the one thing every
//! request's row reaches. A request's row in the batch's logit buffer is at
//! `request * vocab_size`; a serial decode's row is at zero.
//!
//! The requests carry different tokens, so a batch that mixed two requests'
//! rows, or read one request's cache for another, shows up as a difference.
//!
//! # The counter
//!
//! The attention's visible range follows the rotary counter, so a serial run
//! and a batched run have to stand at the same counter for the comparison to
//! mean anything. Every request starts at zero and advances one token per
//! step, in the batch and on its own.
//!
//! # The model directory
//!
//! The directory is not committed. Point `GENIE_MODEL_DIR` at a converted directory.
//! A host that has one runs the comparison; a host that has none skips each
//! test and says why, so a run that could not compare reports the skip rather
//! than failing for want of a directory.
//!
//! The batched path's own kernel is pinned by
//! `crates/metal/tests/test_affine4_row_tokens.rs`, which checks that the
//! N-token matmul writes the one-token matmul's rows. This file does not
//! repeat that check; it checks the rest of the path around it.

// Every test in this file needs a converted model directory and a real Metal
// device, so the whole file is behind both features. A host that has neither
// compiles it out rather than failing it. With the features on, each test
// decides for itself: the directory is there, the comparison runs; the
// directory is absent, the test says why it did nothing.
#![cfg(all(feature = "device-tests", feature = "model-dir-tests"))]

use std::path::PathBuf;

use metal::nn::Buffer;
use qwen3_5::model::{Model, RequestState};

/// The converted model directory on this host, or the reason there is none.
///
/// The directory is not committed, so a host without one has nothing to
/// compare against. The reason names the variable rather than the path, so a
/// run's log holds no host path.
fn model_directory() -> Result<PathBuf, String> {
    let path = std::env::var("GENIE_MODEL_DIR").unwrap_or_default();
    if path.trim().is_empty() {
        return Err("GENIE_MODEL_DIR is not set".to_string());
    }
    let directory = PathBuf::from(path);
    if !directory.is_dir() {
        return Err("GENIE_MODEL_DIR does not name a directory".to_string());
    }
    Ok(directory)
}

/// The converted model directory, or `None` when this host has none.
///
/// The reason is printed, so a run's log says why a test did nothing rather
/// than leaving a silent pass behind.
fn model_directory_or_skip() -> Option<PathBuf> {
    match model_directory() {
        Ok(directory) => Some(directory),
        Err(reason) => {
            eprintln!("skipped: {reason}");
            None
        }
    }
}

/// How many tokens of context the model is opened with.
///
/// The context has to hold every step the long test runs, and the cache is
/// sized by it, so a small one keeps the test's memory down.
const CONTEXT: usize = 128;

/// The token a request feeds at a step.
///
/// The requests differ from each other and the steps differ from each other,
/// so a batch that read one request's row for another, or a step's row for
/// another step, shows up as a difference.
fn token_for(request: usize, step: usize) -> u32 {
    1000 + (request as u32) * 97 + (step as u32) * 13
}

/// Whether two logit rows are the same number, bit for bit.
///
/// The bits are compared rather than the values, because a tolerance would
/// hide exactly the fault this test looks for: a wrong row read at the right
/// offset.
fn same_bits(reference: &[f32], actual: &[f32]) -> bool {
    reference.len() == actual.len()
        && reference
            .iter()
            .zip(actual.iter())
            .all(|(left, right)| left.to_bits() == right.to_bits())
}

/// The first row that differs, and the two bit patterns that differ.
fn first_difference(reference: &[f32], actual: &[f32]) -> Option<(usize, u32, u32)> {
    reference
        .iter()
        .zip(actual.iter())
        .position(|(left, right)| left.to_bits() != right.to_bits())
        .map(|index| (index, reference[index].to_bits(), actual[index].to_bits()))
}

/// The steps the short comparison runs.
///
/// Four is enough for the batch's rows to be read at every offset of a batch,
/// and it keeps the run short.
const STEPS: usize = 4;

/// The steps the split-threshold comparison runs.
///
/// The attention splits the visible cache when it holds more rows than one
/// slice does, and a slice holds thirty-two rows. A request's visible cache
/// is its counter plus the token it is on, so the split starts at the
/// sixty-fourth step.
const SPLIT_STEPS: usize = 64;

/// The batched decode's logit buffer, read back after the step.
///
/// The callback receives the buffer, and the buffer is read after the forward
/// returns, so the read sees the committed step and not the buffer's
/// previous contents.
fn batch_logits(model: &mut Model, states: &mut [RequestState], tokens: &[u32]) -> Vec<f32> {
    let mut captured: Option<Buffer> = None;
    model
        .forward_batch(states, tokens, |_, logits| {
            captured = Some(logits.clone());
            Ok(())
        })
        .expect("the batched step completes");
    captured
        .expect("the callback ran")
        .read_f32()
        .expect("the logits read back")
}

#[test]
fn a_batched_decode_is_the_serial_decode_bit_for_bit() {
    let Some(directory) = model_directory_or_skip() else {
        return;
    };
    let mut model = Model::open(&directory, CONTEXT).expect("the model opens");
    let vocab = model.config().vocab_size;

    for requests in [2usize, 3, 4] {
        let mut states: Vec<RequestState> = (0..requests)
            .map(|_| model.new_request_state().expect("the state allocates"))
            .collect();

        // The serial reference: every request on its own, every step.
        //
        // The request's steps are replayed in order, so the reference's step
        // stands at the counter the batch's step stands at. A reference that
        // reset before every step would stand at zero throughout, and the
        // comparison would be against a different cache.
        let mut reference: Vec<Vec<Vec<f32>>> = Vec::with_capacity(requests);
        for request in 0..requests {
            model.reset();
            let mut steps = Vec::with_capacity(STEPS);
            for step in 0..STEPS {
                model
                    .forward(token_for(request, step), |_, _| Ok(()))
                    .expect("the serial step completes");
                steps.push(model.last_logits().expect("the logits read back"));
            }
            reference.push(steps);
        }

        // The batch: the same tokens, every request at once.
        for step in 0..STEPS {
            let tokens: Vec<u32> = (0..requests)
                .map(|request| token_for(request, step))
                .collect();
            let logits = batch_logits(&mut model, &mut states, &tokens);
            for (request, steps) in reference.iter().enumerate() {
                let expected = &steps[step];
                let row = &logits[request * vocab..(request + 1) * vocab];
                assert!(
                    same_bits(expected, row),
                    "a batch of {requests} requests, request {request} at step {step}: \
                     the batched row is not the serial row: {:?}",
                    first_difference(expected, row)
                );
            }
        }
    }
}

#[test]
fn a_batched_decode_past_the_split_threshold_is_the_serial_decode_bit_for_bit() {
    let Some(directory) = model_directory_or_skip() else {
        return;
    };
    let mut model = Model::open(&directory, CONTEXT).expect("the model opens");
    let vocab = model.config().vocab_size;
    let requests = 2;

    // The split attention cuts the visible cache into slices, and it starts
    // when the visible cache holds more rows than one slice does. A request
    // has to stand at that counter for the split path to run at all, so the
    // run has to be long enough to reach it.
    //
    // Only the last step's rows are compared. The run is long and a row is a
    // megabyte of logits, so keeping every step's rows would cost more memory
    // than the comparison is worth; the step that matters is the one the split
    // path runs on.
    let mut states: Vec<RequestState> = (0..requests)
        .map(|_| model.new_request_state().expect("the state allocates"))
        .collect();

    let mut batched: Vec<Vec<f32>> = Vec::with_capacity(requests);
    for step in 0..SPLIT_STEPS {
        let tokens: Vec<u32> = (0..requests)
            .map(|request| token_for(request, step))
            .collect();
        let logits = batch_logits(&mut model, &mut states, &tokens);
        if step + 1 == SPLIT_STEPS {
            batched = (0..requests)
                .map(|request| logits[request * vocab..(request + 1) * vocab].to_vec())
                .collect();
        }
    }

    for (request, expected) in batched.iter().enumerate() {
        model.reset();
        for step in 0..SPLIT_STEPS {
            model
                .forward(token_for(request, step), |_, _| Ok(()))
                .expect("the serial step completes");
        }
        let serial = model.last_logits().expect("the logits read back");
        assert!(
            same_bits(&serial, expected),
            "request {request} past the split threshold: the batched row is not the serial row: {:?}",
            first_difference(&serial, expected)
        );
    }
}

/// Every value of the model's own state, layer by layer.
///
/// The state is the attention layers' key and value caches and the gated delta
/// layers' convolution and recurrent buffers. A request that leaves the model
/// and comes back has to bring the same values back, or the caches it sees
/// are not the ones it wrote.
fn state_of(model: &Model) -> Vec<Vec<f32>> {
    let mut state = Vec::new();
    for layer in 0..model.config().num_hidden_layers {
        if let Some((keys, values)) = model.read_attention_kv_f32(layer) {
            state.push(keys);
            state.push(values);
        }
        if let Some((conv, recurrent)) = model.gated_delta_cache(layer) {
            state.push(conv.read_f32().expect("the convolution reads back"));
            state.push(recurrent.read_f32().expect("the recurrence reads back"));
        }
    }
    state
}

#[test]
fn a_batch_refuses_a_shape_it_cannot_serve() {
    let Some(directory) = model_directory_or_skip() else {
        return;
    };
    let mut model = Model::open(&directory, CONTEXT).expect("the model opens");

    let mut states = vec![model.new_request_state().expect("the state allocates")];

    let error = model
        .forward_batch(&mut states, &[], |_, _| Ok(()))
        .expect_err("a batch with no token for its request is refused");
    assert!(
        error.to_string().contains("token"),
        "the error says why: {error}"
    );

    let error = model
        .forward_batch(&mut [], &[], |_, _| Ok(()))
        .expect_err("an empty batch is refused");
    assert!(
        error.to_string().contains("request"),
        "the error says why: {error}"
    );
}

#[test]
fn a_fresh_request_state_is_the_same_request_as_the_model_itself() {
    let Some(directory) = model_directory_or_skip() else {
        return;
    };
    let mut model = Model::open(&directory, CONTEXT).expect("the model opens");
    let vocab = model.config().vocab_size;

    // The model runs the request on its own state.
    model
        .forward(token_for(0, 0), |_, _| Ok(()))
        .expect("the serial step completes");
    let serial = model.last_logits().expect("the logits read back");

    // A fresh request state runs the same request in a batch of one.
    model.reset();
    let mut states = vec![model.new_request_state().expect("the state allocates")];
    let logits = batch_logits(&mut model, &mut states, &[token_for(0, 0)]);
    assert!(
        same_bits(&serial, &logits[0..vocab]),
        "a fresh request state is not the same request as the model's own state: {:?}",
        first_difference(&serial, &logits[0..vocab])
    );

    // The state carries the request's position, and the step advanced it.
    assert_eq!(states[0].position(), 1, "the step advanced the counter");
    assert_eq!(
        states[0].rotary_offset(),
        0,
        "a text-only request carries no rotary offset"
    );

    // The position is the caller's to move, and both halves move together.
    states[0].restore_position(5, -2);
    assert_eq!(states[0].position(), 5, "the counter moved");
    assert_eq!(states[0].rotary_offset(), -2, "the offset moved");

    // A reset empties the caches and puts the position back to zero.
    states[0].reset();
    assert_eq!(states[0].position(), 0, "the reset put the counter back");
    assert_eq!(
        states[0].rotary_offset(),
        0,
        "the reset put the offset back"
    );
}

#[test]
fn a_request_that_leaves_the_model_and_comes_back_is_the_same_request() {
    let Some(directory) = model_directory_or_skip() else {
        return;
    };
    let mut model = Model::open(&directory, CONTEXT).expect("the model opens");
    let vocab = model.config().vocab_size;

    // The reference: the request never leaves the model. Every step runs
    // against the model's own state.
    let mut reference = Vec::with_capacity(STEPS);
    for step in 0..STEPS {
        model
            .forward(token_for(0, step), |_, _| Ok(()))
            .expect("the serial step completes");
        reference.push(model.last_logits().expect("the logits read back"));
    }
    let reference_state = state_of(&model);

    // The request under test: it leaves the model before its last step, runs
    // that step through the batch, and comes back.
    model.reset();
    for step in 0..STEPS - 1 {
        model
            .forward(token_for(0, step), |_, _| Ok(()))
            .expect("the serial step completes");
    }
    let state = model.take_state();
    let mut states = vec![state];
    let logits = batch_logits(&mut model, &mut states, &[token_for(0, STEPS - 1)]);
    let state = states.remove(0);
    model.put_state(state);

    let expected = &reference[STEPS - 1];
    let row = &logits[0..vocab];
    assert!(
        same_bits(expected, row),
        "a request that left the model and came back is not the same request: {:?}",
        first_difference(expected, row)
    );
    assert_eq!(
        model.position(),
        STEPS,
        "the request's counter came back with its state"
    );
    let restored = state_of(&model);
    assert_eq!(
        restored.len(),
        reference_state.len(),
        "the restored state holds the same buffers"
    );
    for (index, (reference, restored)) in reference_state.iter().zip(restored.iter()).enumerate() {
        assert!(
            same_bits(reference, restored),
            "the restored buffer {index} is not the buffer the request wrote: {:?}",
            first_difference(reference, restored)
        );
    }
}

#[test]
fn a_model_with_no_state_refuses_a_single_request() {
    let Some(directory) = model_directory_or_skip() else {
        return;
    };
    let mut model = Model::open(&directory, CONTEXT).expect("the model opens");

    let state = model.take_state();
    let error = model
        .forward(7, |_, _| Ok(()))
        .expect_err("a model whose state is out refuses a single request");
    assert!(
        error.to_string().contains("state"),
        "the error says why: {error}"
    );
    model.put_state(state);
    model
        .forward(7, |_, _| Ok(()))
        .expect("the model runs again once the state is back");
}
