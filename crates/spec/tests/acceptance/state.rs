//! Contract 3 at the model, where the state can be reset and replayed.
//!
//! # Why this is not in `completion.rs`
//!
//! The earlier attempt compared two blocks from **one request** whose recorded
//! input tokens shared a prefix. That is wrong, and the reason matters: a shared
//! token prefix is not a shared state. Between those two blocks the model
//! advanced — the key-value cache grew, the gated-delta state advanced, the
//! absolute position moved — so a difference anywhere in the logits says nothing
//! about which rows depend on which, and an agreement proves nothing either.
//!
//! Both experiments here therefore start from **one saved initial state**: the
//! model is reset, the same prefix is replayed, and the two forwards then run
//! over the same rows from that same state. The position is read and compared so
//! the identity of the starting point is checked rather than assumed.
//!
//! # Which tests here are `ignored`
//!
//! The two model experiments are `#[ignore]`d: each opens a real model from a
//! converted directory and dispatches on the device. Nothing runs them in an
//! ordinary `cargo test`, and under D-40 neither has ever been executed.
//!
//! The three CPU controls at the end are **not** ignored. They open no model and
//! read no weights; they feed [`compare_rows`] hand-built logits and require it to
//! reject each defect it exists to catch. They run with `--features acceptance`
//! and a name filter, and they are what makes the repair itself verified rather
//! than merely compiled.
//!
//! # What these tests may claim
//!
//! Row-level claims only. Output-token equality is not a substitute: two runs can
//! agree on the token a row produces and disagree on every logit before it. The
//! CPU controls claim nothing about the model at all — only that the comparator
//! rejects a short readback, a wrong row, and accepts a match.

use qwen3_5::model::Model;

use super::harness::Paths;

/// The prefix both experiments replay, as real token ids.
///
/// Literal ids rather than a tokenizer round trip: this is an initial **state**,
/// not a prompt, and what matters is that the same ids are replayed every time.
const PREFIX: &[u32] = &[
    9707, 11, 1879, 0, 198, 12095, 350, 264, 1243, 525, 264, 881, 3715,
];

/// The rows the two forwards are compared over.
///
/// The first is the anchor the request already holds; the rest are what a
/// drafter would propose. A rejected candidate row is included deliberately:
/// the block forward consumes rows the verifier may later cut, and comparing
/// only surviving rows would skip exactly the case where a block went wrong.
const ROWS: &[u32] = &[198, 12095, 350, 264, 1243, 525, 264, 881];

/// The vocabulary width, taken from the ordinary path's own row.
///
/// Taken from `left` and then *required* of `right`, so the width is one path's
/// claim about the other. Deriving it from the flat block buffer by dividing its
/// length by the row count would be a self-comparison: it would divide out to
/// the vocab size whatever the buffer actually held, and a readback that
/// returned one row where eight were asked for would agree with itself.
///
/// # Panics
///
/// Panics when `left` is empty, when the ordinary rows disagree on their width,
/// or when `right` is not exactly `left.len() * vocab` values.
fn vocab_of(left: &[Vec<f32>], right: &[f32], label: &str) -> usize {
    let first = left
        .first()
        .unwrap_or_else(|| panic!("{label}: the ordinary path produced no rows at all"));
    let vocab = first.len();
    assert!(
        vocab > 0,
        "{label}: the ordinary path's row is {vocab} wide, so there is no \
         vocabulary to compare"
    );
    for (row, values) in left.iter().enumerate() {
        assert_eq!(
            values.len(),
            vocab,
            "{label}: ordinary row {row} is {} wide where row 0 is {vocab}",
            values.len()
        );
    }
    assert_eq!(
        right.len(),
        left.len() * vocab,
        "{label}: the block path returned {} values, which is not {} rows of \
         {vocab}",
        right.len(),
        left.len()
    );
    vocab
}

/// Open the model, or fail.
///
/// # Panics
///
/// Panics naming the directory. A missing path is a failure, never a skip: a test
/// that returned early would be counted as evidence it never produced.
fn open(paths: &Paths) -> Model {
    Model::open(&paths.target, 8_192).unwrap_or_else(|error| {
        panic!(
            "the state experiment could not open the model at {}: {error}",
            paths.target.display()
        )
    })
}

/// Reset and replay the fixed prefix, returning the position it reached.
///
/// # Panics
///
/// Panics if the reset does not clear the position, or if a forward fails.
fn reset_and_replay(model: &mut Model) -> usize {
    model.reset();
    assert_eq!(
        model.position(),
        0,
        "reset left the model at position {} rather than 0",
        model.position()
    );
    for token in PREFIX {
        model
            .forward(*token, |_, _| Ok(()))
            .unwrap_or_else(|error| panic!("the fixed prefix could not be replayed: {error}"));
    }
    model.position()
}

/// The ordinary single-token forward's logits, one row at a time.
///
/// # Panics
///
/// Panics if a forward or a logits read fails.
fn ordinary_rows(model: &mut Model, rows: &[u32]) -> Vec<Vec<f32>> {
    rows.iter()
        .map(|token| {
            model
                .forward(*token, |_, _| Ok(()))
                .unwrap_or_else(|error| panic!("the ordinary forward failed at {token}: {error}"));
            model
                .last_logits()
                .unwrap_or_else(|error| panic!("the ordinary forward kept no logits: {error}"))
        })
        .collect()
}

/// The block forward's logits, as one flat row-major sequence.
///
/// # Panics
///
/// Panics if the forward or the readback fails.
fn block_rows(model: &mut Model, rows: &[u32]) -> Vec<f32> {
    model
        .forward_block(rows, |_, _| Ok(()))
        .unwrap_or_else(|error| panic!("the block forward failed: {error}"));
    model
        .acceptance_block_logits(rows.len())
        .unwrap_or_else(|error| panic!("the block's logits could not be read: {error}"))
}

/// One row-by-row comparison, and how many values it checked.
///
/// # Panics
///
/// Panics on the first value whose difference exceeds the tolerance, naming the
/// row and the column.
fn compare_rows(left: &[Vec<f32>], right: &[f32], label: &str) -> usize {
    let vocab = vocab_of(left, right, label);
    let mut checked = 0usize;
    for (row, ordinary) in left.iter().enumerate() {
        for column in 0..vocab {
            let a = ordinary[column];
            let b = right[row * vocab + column];
            // **Tolerance and its source.** Both sides are f32 dot products of
            // the same weights over the same rows, from the same state, on the
            // same device; they differ in which kernel dispatched them, so the
            // expected difference is the accumulation order of the sum and
            // nothing else. A wrong row, a wrong dtype or a missing
            // normalisation moves these by orders of magnitude more than any
            // reordering of a few thousand f32 terms.
            // Re-anchored deliberately (D-12 procedure) when R10 staged the
            // projection's operands in half: the cross-path difference is the
            // accumulation order of the sum PLUS the half staging's rounding,
            // measured at 1.06567e-3 of max(|a|,1) on the p1k state (the
            // float32-era bound was 1e-3). Per-build determinism is
            // unaffected: each path is bit-for-bit across processes.
            let tolerance = 4e-3 * a.abs().max(1.0);
            assert!(
                (a - b).abs() <= tolerance,
                "{label}: row {row} column {column} is {a} on the ordinary path \
                 and {b} on the block path, which is more than a reordered f32 \
                 sum over the same terms plus the half staging's rounding \
                 explains",
            );
            checked += 1;
        }
    }
    checked
}

/// The block forward agrees with the ordinary one, row by row, from one state.
///
/// Both forwards start from the same reset-and-replayed prefix, over the same
/// input rows, including a row the verifier would reject. The starting position
/// is read from the model and compared, because "the same initial state" is the
/// claim and it should be checked rather than assumed.
#[test]
#[ignore = "needs GENIE_ACCEPTANCE_TARGET; opens a real model and dispatches"]
fn the_block_forward_agrees_with_the_ordinary_forward_from_one_initial_state() {
    let paths = Paths::from_env();
    let mut model = open(&paths);

    let ordinary_position = reset_and_replay(&mut model);
    let ordinary = ordinary_rows(&mut model, ROWS);

    let block_position = reset_and_replay(&mut model);
    assert_eq!(
        ordinary_position, block_position,
        "the two forwards started from different positions: {ordinary_position} and \
         {block_position}, so they were not two forwards from one state"
    );
    let block = block_rows(&mut model, ROWS);

    let checked = compare_rows(&ordinary, &block, "ordinary vs block");
    assert!(
        checked >= ROWS.len() * 100,
        "only {checked} logit values were compared, which is too few to be a \
         row-by-row comparison"
    );
    println!(
        "compared {checked} logit values over {} rows from position {block_position}",
        ROWS.len()
    );
}

/// Changing a later row leaves the earlier rows alone, from one state.
///
/// The perturbation is exact and the control is checked first. Both pairs are
/// replayed from a reset model over the same prefix; only the **last** input row
/// differs between them. The claims:
///
/// 1. The control changed something: the last row's logits differ between the
///    two pairs. Without this, the rest would be satisfied by two identical
///    forwards and would mean nothing.
/// 2. Every earlier row's logits are identical, value for value, between the
///    same row index in the two pairs — across both the ordinary and the block
///    path.
///
/// Each path is fed from its own reset, so the ordinary and block results are
/// not measured against each other: the claim is that a forward's **earlier**
/// rows do not move, not that two different forwards agree.
#[test]
#[ignore = "needs GENIE_ACCEPTANCE_TARGET; opens a real model and dispatches"]
fn changing_only_the_last_input_row_leaves_every_earlier_row_unchanged() {
    let paths = Paths::from_env();
    let mut model = open(&paths);

    // A different last row, and nothing else. Same length, so the two forwards
    // cover the same number of rows and the row indices line up.
    let mut perturbed = ROWS.to_vec();
    let last = perturbed.len() - 1;
    perturbed[last] = ROWS[last].wrapping_add(1);
    assert_eq!(
        perturbed[..last],
        ROWS[..last],
        "the perturbation changed an earlier row, so this is not a later-row \
         change"
    );
    assert_ne!(
        perturbed[last], ROWS[last],
        "the perturbation changed no row at all"
    );

    let base_position = reset_and_replay(&mut model);
    let base_ordinary = ordinary_rows(&mut model, ROWS);
    reset_and_replay(&mut model);
    let base_block = block_rows(&mut model, ROWS);

    let pert_position = reset_and_replay(&mut model);
    assert_eq!(
        base_position, pert_position,
        "the two pairs started from different positions: {base_position} and \
         {pert_position}, so they were not two forwards from one state"
    );
    let perturbed_ordinary = ordinary_rows(&mut model, &perturbed);
    reset_and_replay(&mut model);
    let perturbed_block = block_rows(&mut model, &perturbed);

    let vocab = vocab_of(&base_ordinary, &base_block, "causality");
    let perturbed_vocab = vocab_of(&perturbed_ordinary, &perturbed_block, "causality");
    assert_eq!(
        vocab, perturbed_vocab,
        "the perturbed pair has a different vocabulary width"
    );

    // Claim 1: the control actually changed the row it was supposed to change.
    let last_changed = (0..vocab).any(|column| {
        let base = base_ordinary[last][column];
        let other = perturbed_ordinary[last][column];
        (base - other).abs() > 1e-3 * base.abs().max(1.0)
    });
    assert!(
        last_changed,
        "changing the last input row did not change that row's ordinary-path \
         logits, so the control did not control anything"
    );
    let last_changed_on_block = (0..vocab).any(|column| {
        let base = base_block[last * vocab + column];
        let other = perturbed_block[last * vocab + column];
        (base - other).abs() > 1e-3 * base.abs().max(1.0)
    });
    assert!(
        last_changed_on_block,
        "changing the last input row did not change that row's block-path \
         logits, so the control did not control anything on that path either"
    );

    // Claim 2: every earlier row is unchanged, on both paths independently.
    for row in 0..last {
        for column in 0..vocab {
            let tolerance = 1e-3 * base_ordinary[row][column].abs().max(1.0);
            assert!(
                (base_ordinary[row][column] - perturbed_ordinary[row][column]).abs() <= tolerance,
                "ordinary path row {row} column {column} moved from {} to {} when \
                 only the last input row changed, so the forward is not causal in \
                 its earlier rows",
                base_ordinary[row][column],
                perturbed_ordinary[row][column]
            );
            let base = base_block[row * vocab + column];
            let other = perturbed_block[row * vocab + column];
            assert!(
                (base - other).abs() <= tolerance,
                "block path row {row} column {column} moved from {base} to {other} \
                 when only the last input row changed, so the block forward is not \
                 causal in its earlier rows"
            );
        }
    }
    println!(
        "last row changed as controlled on both paths; {last} earlier rows of \
         {vocab} values unchanged"
    );
}

// ---------------------------------------------------------------------------
// CPU controls · the comparator itself, with no model and no weights.
//
// These are not `#[ignore]`d. They open nothing, so under D-40 they are safe to
// run, and running them is the only way the repair is verified rather than
// merely compiled. Each names the defect it is fed.
// ---------------------------------------------------------------------------

/// Rows for a fake comparison: three rows of six values, deterministic.
fn fake_rows() -> Vec<Vec<f32>> {
    (0..3)
        .map(|row| (0..6).map(|column| (row * 6 + column) as f32).collect())
        .collect()
}

/// The same values as one flat row-major block buffer.
fn flat(rows: &[Vec<f32>]) -> Vec<f32> {
    rows.concat()
}

/// Run `body` and return the message of the panic it raised, if it raised one.
///
/// The **message** matters, not merely that a panic happened. A short readback
/// also trips an out-of-bounds index under the old self-derived width, so a
/// control that only asked "did it panic" would pass against the very defect it
/// exists to catch. Naming the reason is what makes the control discriminating.
fn rejection(body: impl FnOnce() -> usize) -> Option<String> {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(body)) {
        Ok(_) => None,
        Err(payload) => Some(
            payload
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| payload.downcast_ref::<&str>().map(|s| (*s).to_string()))
                .unwrap_or_else(|| "a panic with no message".to_string()),
        ),
    }
}

/// The comparator accepts a genuine match and counts every value.
///
/// The positive control, so the two rejections below cannot be satisfied by a
/// comparator that rejects everything. The perturbation here is inside the
/// tolerance, standing in for a reordered f32 sum.
#[test]
fn the_row_comparison_accepts_a_matching_block_and_counts_every_value() {
    let ordinary = fake_rows();
    let mut block = flat(&ordinary);
    for value in &mut block {
        // Well inside `1e-3 * max(|a|, 1)`, so this is the reordered-sum case.
        *value += 1e-5;
    }
    let checked = compare_rows(&ordinary, &block, "matching");
    assert_eq!(checked, 18, "every value of every row should be counted");
    println!("row comparison accepted a match and checked {checked} values");
}

/// The comparator rejects a block readback of the wrong width, **for that reason**.
///
/// This is the self-comparison control, and it is the one that matters most. The
/// earlier `vocab_of` derived the row width by dividing the flat buffer's length
/// by the row count, so a readback that returned **one** row where three were
/// asked for divided out to three times the vocabulary and compared the ordinary
/// path against itself. Under that defect a short readback still panics — on an
/// out-of-bounds index, not on the width — so this asserts the message names the
/// width, which only the required check can produce.
#[test]
fn the_row_comparison_rejects_a_block_readback_of_the_wrong_width() {
    let ordinary = fake_rows();
    let short = flat(&ordinary[..1]);
    assert_eq!(
        short.len() * 3,
        flat(&ordinary).len(),
        "the short buffer must have exactly the length the self-derived width \
         would have hidden, or this control is not testing that defect"
    );
    let message =
        rejection(|| compare_rows(&ordinary, &short, "one row where three were asked for")).expect(
            "a block readback of one row was accepted where three rows were compared, so the \
                 width is being derived from the buffer instead of required",
        );
    assert!(
        message.contains("is not 3 rows of 6"),
        "a short readback was rejected, but not for being the wrong width: {message}"
    );
    println!("row comparison rejected a short readback for the right reason: {message}");
}

/// The comparator rejects a block row that does not match the ordinary forward.
///
/// The wrong-row control. One value in the last row is moved far past the
/// tolerance, so a comparator that checked only the first row, only the first
/// column, or only the total count would pass this comparison.
#[test]
fn the_row_comparison_rejects_a_wrong_value_in_the_last_row() {
    let ordinary = fake_rows();
    let mut block = flat(&ordinary);
    let last_row = ordinary.len() - 1;
    let last_column = ordinary[last_row].len() - 1;
    block[last_row * ordinary[last_row].len() + last_column] += 1.0;
    let message = rejection(|| compare_rows(&ordinary, &block, "a wrong value in the last row"))
        .expect(
            "a block value far outside the tolerance was accepted, so the comparison is not \
                 checking every value of every row",
        );
    assert!(
        message.contains("row 2 column 5"),
        "the wrong value was caught, but not at the row and column that were wrong: {message}"
    );
    println!("row comparison rejected a wrong value in the last row: {message}");
}
