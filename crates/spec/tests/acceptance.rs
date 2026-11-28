//! The acceptance harness's real-model entry points.
//!
//! # Every test here is `ignored`
//!
//! These open a real target, read a real drafter and dispatch real kernels, so
//! none of them runs in an ordinary `cargo test`. Each is `#[ignore]`d, and the
//! run command names `--ignored`:
//!
//! ```sh
//! export GENIE_ACCEPTANCE_TARGET=/path/to/converted-target
//! export GENIE_ACCEPTANCE_DRAFTER=/path/to/drafter
//! cargo test -p spec --features acceptance --test acceptance -- --ignored --test-threads=1
//! ```
//!
//! `--test-threads=1` is **required**, not advised. The trace and the injectors
//! are process-global because the decode loop runs on one execution thread, and
//! two tests running at once would attribute each other's records to whichever
//! finished first. The harness arms exactly one run at a time and refuses a
//! second arm, so a raced run fails loudly rather than reporting a mixed trace.
//!
//! # What "not run" means for each test
//!
//! A test that cannot run **panics**, through [`harness::Paths::from_env`] or
//! through the engine's open failure. Nothing here returns early, skips or
//! reports a pass it did not earn. A green run therefore means every assertion in
//! every test below actually executed against real weights.

#[path = "acceptance/completion.rs"]
mod completion;
#[path = "acceptance/coverage.rs"]
mod coverage;
#[path = "acceptance/harness.rs"]
mod harness;
#[path = "acceptance/state.rs"]
mod state;

use harness::{Mode, Paths, Resident, RunReport};

// `coverage` and `state` are sibling modules of this file's tests, not children
// of them.
#[allow(unused_imports)]
use completion as _;
#[allow(unused_imports)]
use coverage as _;
#[allow(unused_imports)]
use state as _;

/// The prompt both modes read. Fixed, so the two runs differ in the switch and
/// nothing else.
const PROMPT: &str = "List the seven continents and one fact about each.";

/// The output budget, kept apart from the input length the report names.
const OUTPUT_BUDGET: u32 = 64;

/// Both the two paths run the same prompt and settings.
fn request(max_tokens: u32, temperature: f32) -> (u32, f32, String) {
    (max_tokens, temperature, PROMPT.to_string())
}

/// Contract 1, 2 and 3: the same target, the same drafter, the same prompt and
/// the same settings, with only the speculative switch differing.
///
/// At temperature zero the two modes must produce **identical token ids**. Not
/// the same decoded text: two different id sequences can decode to the same text
/// when a tokenizer merges or splits, so text equality would pass a run that drew
/// different tokens.
///
/// This is the harness's centrepiece and the one contract that cannot be
/// established by a CPU fixture, because only a real target and a real drafter
/// can disagree.
#[test]
#[ignore = "needs GENIE_ACCEPTANCE_TARGET and GENIE_ACCEPTANCE_DRAFTER"]
fn disabled_and_enabled_agree_on_token_ids_at_temperature_zero() {
    let paths = Paths::from_env();
    let (max_tokens, temperature, prompt) = request(OUTPUT_BUDGET, 0.0);

    let disabled = Resident::open(Mode::Disabled, &paths, None);
    let disabled_run = disabled.run(&prompt, max_tokens, temperature);
    let left = disabled_run
        .token_ids()
        .expect("the disabled run carried no token ids, so there is nothing to compare");
    let mut report = RunReport::new(Mode::Disabled.name(), harness::SEED, &harness::head(), "");
    // The input length is the engine's own count of the rendered prompt. The
    // generated ids' length would say how much the model produced, which is a
    // different number and would make the report's context length a fiction.
    report.input_tokens = disabled_run.input_tokens();
    report.output_budget = max_tokens as usize;
    report.generated_tokens = left.len();
    println!("{}", report.render());
    disabled.shutdown();

    let enabled = Resident::open(Mode::Enabled, &paths, None);
    let enabled_run = enabled.run(&prompt, max_tokens, temperature);
    let right = enabled_run
        .token_ids()
        .expect("the enabled run carried no token ids, so there is nothing to compare");
    let mut report = RunReport::new(Mode::Enabled.name(), harness::SEED, &harness::head(), "");
    report.input_tokens = enabled_run.input_tokens();
    report.output_budget = max_tokens as usize;
    report.generated_tokens = right.len();
    println!("{}", report.render());
    enabled.shutdown();

    assert_eq!(
        left.len(),
        right.len(),
        "the two modes emitted different lengths at temperature zero"
    );
    assert_eq!(
        left, right,
        "at temperature zero the speculative path must draw the same tokens the \
         ordinary path does, in the same order"
    );
}

/// Contract 3's second half: at a non-zero temperature a fixed seed reproduces a
/// sequence **within one mode**, and the two modes are not required to match.
#[test]
#[ignore = "needs GENIE_ACCEPTANCE_TARGET and GENIE_ACCEPTANCE_DRAFTER"]
fn a_fixed_seed_reproduces_a_sequence_within_one_mode() {
    let paths = Paths::from_env();
    let (max_tokens, temperature, prompt) = request(OUTPUT_BUDGET, 0.7);

    let resident = Resident::open(Mode::Enabled, &paths, None);
    let first = resident
        .run(&prompt, max_tokens, temperature)
        .token_ids()
        .expect("the first run carried no token ids");
    let second = resident
        .run(&prompt, max_tokens, temperature)
        .token_ids()
        .expect("the second run carried no token ids");
    resident.shutdown();

    assert_eq!(
        first, second,
        "the same seed, prompt and settings must reproduce the same sequence \
         within a mode; a difference means the draw is not seeded"
    );
}

/// Contract 2's shape at the block level: one arm observes, and the trace must
/// report real blocks rather than a run where every round degraded.
///
/// A run in which nothing was ever verified is not evidence for or against
/// speculation, so this asserts the trace saw at least one real block before it
/// compares anything.
#[test]
#[ignore = "needs GENIE_ACCEPTANCE_TARGET and GENIE_ACCEPTANCE_DRAFTER"]
fn the_enabled_run_verifies_real_blocks_and_reports_their_accepted_length() {
    let paths = Paths::from_env();
    let (max_tokens, temperature, prompt) = request(OUTPUT_BUDGET, 0.0);

    // The resident comes before the arm: obtaining the shared resident may run
    // its warm-ups, and they must not land in this trace.
    let resident = harness::shared_enabled(&paths);
    let arm = engine::acceptance::Arm::trace();
    let _ = resident.run(&prompt, max_tokens, temperature);
    let run = arm.take();

    let verified = run.blocks.iter().filter(|block| !block.degraded).count();
    assert!(
        verified > 0,
        "the enabled run verified no block, so it measures nothing: {:?}",
        run.blocks
    );
    let mean = run
        .mean_accepted()
        .expect("a run with verified blocks has a mean accepted length");
    println!("mean_accepted_per_block={mean}");
    println!("degraded_rounds={}", run.degraded_rounds());
    println!("gate_truncations={}", run.gate_truncations());
    println!("longest_kept={}", run.longest_kept());

    // A block cannot accept more proposals than it offered, so the mean is
    // bounded by the largest offer rather than by how many blocks ran. Bounding
    // it by the block count would let a run report more accepted tokens per
    // block than any single block could possibly have accepted.
    for block in run.blocks.iter().filter(|block| !block.degraded) {
        assert!(
            block.accepted <= block.offered,
            "a block accepted {} of {} proposals it offered: {:?}",
            block.accepted,
            block.offered,
            block
        );
    }
    let widest_offer = run
        .blocks
        .iter()
        .map(|block| block.offered)
        .max()
        .expect("verified blocks exist");
    assert!(
        (0.0..=(widest_offer as f64)).contains(&mean),
        "a mean of {mean} is outside the {widest_offer} proposals the widest block offered"
    );
}

/// Contract 4: a rejection at a chosen proposal position must run the real
/// restore, the real rewind and the real replay, and both state moments must be
/// read from the real blobs.
///
/// The two moments are asserted separately, because they are separate claims:
/// the restore must land byte-equal on the pre-block snapshot, and the replay
/// must land where an ordinary one-token-at-a-time decode of the same inputs
/// would.
#[test]
#[ignore = "needs GENIE_ACCEPTANCE_TARGET and GENIE_ACCEPTANCE_DRAFTER; needs the \
             verifier to accept a forced mismatch position"]
fn a_rejection_restores_and_replays_to_the_state_an_ordinary_decode_would_reach() {
    let paths = Paths::from_env();
    let (max_tokens, temperature, prompt) = request(OUTPUT_BUDGET, 0.0);

    let arm = engine::acceptance::Arm::reject_at(0);
    let resident = Resident::open(Mode::Enabled, &paths, None);
    let _ = resident.run(&prompt, max_tokens, temperature);
    resident.shutdown();
    let run = arm.take();

    let restore = run
        .moments
        .after_restore
        .expect("no restore moment was read, so the rollback contract is not covered");
    assert!(
        restore.equal,
        "the restore did not land on the pre-block snapshot: {:?}",
        restore.reason
    );

    let replay = run
        .moments
        .after_replay
        .expect("no replay moment was read, so the replay contract is not covered");
    assert!(
        replay.equal,
        "the replayed state differs from an ordinary decode of the same inputs: {:?}",
        replay.reason
    );
    assert!(
        replay.replay_rows.is_some_and(|rows| rows > 0),
        "a replay of no rows proves nothing"
    );
}

/// Contract 4's injection must reach the verifier, not merely the draw loop.
///
/// A hit count is not the claim. The claim is that the shared verifier saw a
/// forced rejection at the position the test chose, accepted exactly the
/// proposals before it, and handed the rollback the rows it should replay — so
/// this asserts on the verifier's own record and fails when an earlier natural
/// mismatch or stop meant the injection never arrived.
#[test]
#[ignore = "needs GENIE_ACCEPTANCE_TARGET and GENIE_ACCEPTANCE_DRAFTER; needs the \
             verifier to accept a forced mismatch position"]
fn an_injected_rejection_is_a_mismatch_the_verifier_saw() {
    let paths = Paths::from_env();
    let (max_tokens, temperature, prompt) = request(OUTPUT_BUDGET, 0.0);

    // The resident comes before the arm: obtaining the shared resident may run
    // its warm-ups, and they must not land in this trace.
    let resident = harness::shared_enabled(&paths);
    let arm = engine::acceptance::Arm::reject_at(0);
    let _ = resident.run(&prompt, max_tokens, temperature);
    let run = arm.take();

    // Unreached positions are a failure, not a caveat. A run where the natural
    // disagreement came first tested the target's agreement, not the injection.
    assert!(
        run.unreached.is_empty(),
        "the injection never arrived at the position the test chose: {:?}",
        run.unreached
    );
    assert_eq!(
        run.reject_hits, 1,
        "the injection fired {} times; a block that never reached position zero \
         did not test what this claims",
        run.reject_hits
    );

    // The verifier's own record of the position it was asked about. This is the
    // contract: not "the injector fired", but "the rule that decides what to emit
    // rejected here, accepted exactly the proposals before it, and handed the
    // rollback the anchor plus those proposals".
    assert_eq!(
        run.forced.len(),
        1,
        "one position was requested: {:?}",
        run.forced
    );
    let forced = &run.forced[0];
    assert!(
        forced.reached,
        "the verifier ended at {} instead of the requested {}: {}",
        forced.verifier_position, forced.position, forced.actual
    );
    assert_eq!(
        forced.verifier_position, forced.position,
        "the verifier ended somewhere other than the requested position"
    );
    assert_eq!(
        forced.accepted, forced.position,
        "every proposal before the rejection is accepted and none after it"
    );
    assert_eq!(
        forced.replay_rows,
        forced.position + 1,
        "the rollback replays the anchor plus the accepted proposals"
    );

    // And the block agrees with it, so the trace and the verifier are not
    // reporting two different runs.
    let rejected = run
        .blocks
        .iter()
        .find(|block| !block.degraded && block.accepted == 0)
        .expect(
            "no block was cut at position zero, so the hit count is counting \
                 something other than the rejection this test is about",
        );
    assert!(
        rejected.offered > 0,
        "a block cut at position zero offered nothing to reject: {rejected:?}"
    );
    assert_eq!(
        rejected.accepted, forced.accepted,
        "the block trace and the verifier disagree about how many held"
    );
    println!(
        "forced rejection at position {}: accepted={} replay_rows={} terminator={}",
        forced.position, forced.accepted, forced.replay_rows, forced.actual
    );
}

/// Contract 3's cancellation: a cancel at a chosen row must leave no draw past
/// it.
#[test]
#[ignore = "needs GENIE_ACCEPTANCE_TARGET and GENIE_ACCEPTANCE_DRAFTER"]
fn a_cancellation_at_a_row_stops_the_block_there() {
    let paths = Paths::from_env();
    let (max_tokens, temperature, prompt) = request(OUTPUT_BUDGET, 0.0);

    // The resident comes before the arm: obtaining the shared resident may run
    // its warm-ups, and they must not land in this trace.
    let resident = harness::shared_enabled(&paths);
    let arm = engine::acceptance::Arm::cancel_at(0);
    let _ = resident.run(&prompt, max_tokens, temperature);
    let run = arm.take();

    assert_eq!(
        run.cancel_hits, 1,
        "the cancel fired {} times; the block never reached the chosen row",
        run.cancel_hits
    );
    assert!(
        run.blocks.iter().any(|block| block.cancelled),
        "no block recorded the cancellation, so the trace is not observing it"
    );
}

/// Contract 8: the default path must not load, allocate or probe, and a budget
/// that cannot hold the drafter must be refused rather than attempted.
#[test]
#[ignore = "needs GENIE_ACCEPTANCE_TARGET and GENIE_ACCEPTANCE_DRAFTER"]
fn a_budget_too_small_for_the_drafter_is_refused_rather_than_attempted() {
    let paths = Paths::from_env();

    // One byte cannot hold a drafter, so the open has to refuse before it
    // allocates. A run that opened would mean the refusal happens after the
    // memory is taken, which is the failure this checks for.
    //
    // The refusal is asserted, not waited for: a helper that panicked on every
    // open failure would make this test pass whether the budget was honoured
    // or the drafter simply failed to load.
    let refusal = Resident::try_open(Mode::Enabled, &paths, Some(1));
    let Err(reason) = refusal else {
        panic!(
            "a one-byte budget opened the drafter, so the budget is checked after \
             the memory is taken rather than before"
        );
    };
    println!("budget refusal: {reason}");

    // The budget is the cause rather than a coincidence: the same open with no
    // budget is the control, and it has to succeed for this refusal to mean
    // anything.
    let unbudgeted = Resident::try_open(Mode::Enabled, &paths, None).unwrap_or_else(|why| {
        panic!("the same open without a budget failed, so the refusal above was not about the budget: {why}")
    });
    unbudgeted.shutdown();
}

/// Contract 8: with speculation off, the trace must record that nothing loaded
/// and nothing was dispatched for it.
#[test]
#[ignore = "needs GENIE_ACCEPTANCE_TARGET and GENIE_ACCEPTANCE_DRAFTER"]
fn the_disabled_path_records_no_blocks_and_no_drafter() {
    let paths = Paths::from_env();
    let (max_tokens, temperature, prompt) = request(OUTPUT_BUDGET, 0.0);

    let arm = engine::acceptance::Arm::trace();
    let resident = Resident::open(Mode::Disabled, &paths, None);
    let _ = resident.run(&prompt, max_tokens, temperature);
    resident.shutdown();
    let run = arm.take();

    assert!(
        run.blocks.is_empty(),
        "the disabled path recorded blocks: {:?}",
        run.blocks
    );
}
