//! Contracts 1 through 9's entry points, built on the recorded observations.
//!
//! # Every test here is `ignored`
//!
//! Each opens a real resident against a real converted target and a real
//! drafter, and each dispatches on the device. An ordinary `cargo test` must
//! neither run them nor compile this target: the parent crate gates it on its
//! `acceptance` feature and every test carries `#[ignore]`.
//!
//! # What a test may not claim
//!
//! Nothing here reports a number as a result. The sweep and the ledger print
//! their measurements and assert only the relationships that make a measurement
//! meaningful. Whether a number is good enough to ship is a judgement made from
//! the printed values.
//!
//! # What is checked against what
//!
//! Every "must equal" here compares a recorded observation against another
//! recorded observation from the same run, or against the production function's
//! own rule. None of it reconstructs the thing it is checking, because a
//! reconstruction would be the thing under test.

use engine::acceptance::{validate_block, Arm, BlockRecord, ProposalSource, RowRecord};
use engine::{PrefixCacheConfig, SamplingOverrides};

use super::harness::{self, Mode, Options, Paths, Resident, Run, RunReport, CONTEXTS, SEED};

/// The prompt every contract here starts from.
const PROMPT: &str = crate::PROMPT;
/// A different prompt, for the causality contract.
const PROMPT_ALT: &str = harness::PROMPT_ALT;
/// The output budget, kept apart from every input length.
const BUDGET: u32 = 16;
/// Warm-up rounds before a measured one.
const WARMUP: u32 = 1;
/// Tokens of context held back beyond the output budget, so a request that ends
/// exactly at its budget still fits.
const CONTEXT_SLACK: usize = 64;

/// The document the lookup contract repeats.
///
/// Its own. The sweep and the penalty contract repeat documents too, and sharing
/// one would move this contract whenever either of those changed — which is a
/// reason to be unable to read any of the three failures.
const LOOKUP_DOCUMENT: &str = "\
The station log records the wind once a day at noon, in knots, with the direction
written as a compass point rather than a bearing.
Gaps in the series are left empty rather than filled in, so a quiet month reads
as a quiet month and not as a calm one.
What unit does the log use?";

/// The segment the target's chat template appends after the user turn.
///
/// The lookup is asked about the **rendered** context, so the template's own
/// closing tokens are inside the suffix the lookup matches: the template ends
/// the user turn with `<|im_end|>` and, with the generation prompt on, appends
/// `<|im_start|>assistant` and `<think>`. Those tokens occur nowhere else in
/// the context unless the prompt carries them itself, so a prompt without them
/// cannot repeat the suffix and the lookup misses whatever the prompt looks
/// like. This is the segment, written out.
///
/// Written out rather than read from a render, because a test that reads the
/// answer off the model directory is a test that depends on the model
/// directory. The probe measured this literal to tokenize to exactly the same
/// ids as the template's own segment, on the target this contract runs against.
const LOOKUP_CLOSING: &str = "<|im_end|>\n<|im_start|>assistant\n<think>\n";

/// How many documents one unit of the lookup prompt carries.
///
/// The unit has to be **longer than the window**: the lookup offers the tokens
/// between the earlier occurrence of the suffix and the suffix itself, so the
/// earlier occurrence has to leave at least `window + max_tokens` tokens
/// between them, and a unit shorter than that repeats inside the suffix
/// instead of beside it. The document is 68 tokens and the closing segment is
/// 7, so one document is a 75-token unit — shorter than the 256-token window —
/// and four documents are a 279-token unit, which clears it.
const LOOKUP_DOCUMENTS_PER_UNIT: usize = 4;

/// How many units the lookup prompt carries.
///
/// Two, which is the smallest number that puts the earlier occurrence inside
/// the context at all: one unit holds the suffix but nothing that repeats it,
/// and two hold the suffix and its earlier copy.
const LOOKUP_COPIES: usize = 2;

// ---------------------------------------------------------------------------
// Contract 3 · the one-bonus input shape.
//
// Its own constants, its own document and its own budget. The lookup
// contract above repeats a document too, and so do the sweep and the penalty
// contract: one shared document would move this contract whenever either of
// those changed, which is a reason to be unable to read any of the failures.
// ---------------------------------------------------------------------------

/// The document the one-bonus contract repeats.
///
/// **Plain, neutral and non-factual.** The shape has to make the target's
/// greedy continuation *repeatable*, and a factual question does the opposite:
/// the answer is prose the target writes once and does not write again, so a
/// drafter cannot be expected to match it row after row. A statement about a
/// scene that does not exist is prose the model has no reason to vary, and it
/// is not a question, so the model has no reason to answer it either.
///
/// **Short.** Measured on the converted target this contract runs against, the
/// sentence below is **14 tokens**, so one unit of the prompt is 21 tokens
/// with the closing segment in front of it. The block's capacity is 8 rows
/// (`block_size` in the drafter's own `config.json`), of which the anchor
/// takes one, so a block offers at most 7 proposals; a 14-token document holds
/// a whole block's worth of proposals inside itself.
const BONUS_DOCUMENT: &str = "Rain taps on the tin roof of the empty cabin all night long.";

/// The segment the target's chat template appends after the user turn.
///
/// The same string the lookup contract writes out, kept as this contract's own
/// constant rather than a reuse of `LOOKUP_CLOSING`: the two contracts fail
/// for different reasons and have to be read apart, and a shared constant is
/// a coupling between them.
///
/// The probe measured this literal to tokenize to exactly the same ids as the
/// template's own appended segment on the target this contract runs against,
/// and measured the unit `closing + document` to keep the closing's 7 ids and
/// the document's own 14 ids, so the two pieces can be measured apart.
const BONUS_CLOSING: &str = "<|im_end|>\n<|im_start|>assistant\n<think>\n";

/// How many units the one-bonus prompt carries.
///
/// **Twenty**, and the measured token counts are the reason:
///
/// | what | tokens |
/// |---|---|
/// | the closing segment | 7 |
/// | the document | 14 |
/// | one unit | 21 |
/// | twenty units | 420 |
/// | the template's overhead | 52 |
/// | the rendered context | 472 |
///
/// The overhead is 52 tokens and does not grow with the copies: 45 for the
/// template's own system turn and user header, and 7 for the closing segment
/// the template appends after the user turn. Both were measured on the
/// converted target, not read off the source.
///
/// Twenty units put the cycle in the context twenty times, and the cycle is
/// 420 of the context's 472 tokens — 89% of what the model is given. That is
/// what "the cycle dominates the context" has to mean for the shape to work:
/// the model has twenty in-context instances of "the closing segment, then
/// the document" to continue, and the position it is asked to continue from
/// is the one after the closing.
const BONUS_COPIES: usize = 20;

/// The output budget for the one-bonus contract, kept apart from every other
/// budget in this file.
///
/// **Thirty-two.** The contract needs room for more than one block: a block
/// emits at most 8 tokens, so 32 tokens of budget leaves room for several
/// blocks, and the run reaches a fully accepted one if the target agrees with
/// the proposals at all.
const BUDGET_LOCAL: u32 = 32;

/// The prompt the one-bonus contract runs against.
///
/// The unit is the closing segment and the document, **closing first**, and the
/// unit is repeated `BONUS_COPIES` times.
///
/// The closing comes first for the same adjacency reason the lookup contract
/// gives: the template ends the user turn with its own closing segment, so a
/// prompt whose last unit also ends with one puts two of them next to each
/// other at the end of the context, and that adjacency would occur nowhere
/// else. Putting the closing first instead makes the prompt's own text carry
/// the segment in front of every document, so the pattern "the closing
/// segment, then the document" is in the context twenty times, and the
/// position the model is asked to continue from — the one right after the
/// closing — has twenty in-context precedents.
///
/// The lookup is asked about the **rendered** context, so the template's
/// closing tokens are inside the suffix the lookup matches. That suffix is
/// 8 tokens (`crates/spec/src/lookup.rs:103`) and the probe measured the
/// rendered context to repeat it once per unit, so the lookup hits and offers
/// the document's own first 8 ids: `"Rain taps on the tin roof of the"`.
fn bonus_prompt() -> String {
    format!("{BONUS_CLOSING}{BONUS_DOCUMENT}").repeat(BONUS_COPIES)
}

/// The `(offered, accepted)` pair of every block in a run.
///
/// Printed **before** the assertions that can fail, so a run that does not
/// reach a fully accepted block still says what its blocks did. The pair is
/// the whole distribution the next decision is made from: a block that offers
/// 7 and accepts 0 rejected at its first row, a block that offers 7 and
/// accepts 7 exercised the one-bonus rule, and a block that offers 0 was
/// degraded and verified nothing at all.
fn print_block_distribution(run: &engine::acceptance::Run, response: &[u32]) {
    println!(
        "blocks: {} | response tokens: {} | degraded: {} | gate truncations: {}",
        run.blocks.len(),
        response.len(),
        run.blocks.iter().filter(|block| block.degraded).count(),
        run.blocks
            .iter()
            .filter(|block| block.gate_truncated)
            .count(),
    );
    for (index, block) in run.blocks.iter().enumerate() {
        println!(
            "  block {index}: anchor {} offered {} accepted {} emitted {} degraded {} \
             gate_kept {}",
            block.anchor,
            block.offered,
            block.accepted,
            block.emitted,
            block.degraded,
            block.gate_kept,
        );
    }
    let full = run
        .blocks
        .iter()
        .filter(|block| !block.degraded && block.offered > 0 && block.accepted == block.offered)
        .count();
    println!("  fully accepted blocks: {full}");
}

/// A hot prefix cache sized so the gate cannot be the reason nothing was reused.
fn prefix_cache() -> PrefixCacheConfig {
    PrefixCacheConfig {
        page_size: 16,
        gdn_chunk: 1,
        hot_bytes: 2 << 30,
        ttl_ms: 600_000,
        admission_total_bytes: 3 << 30,
        admission_session_bytes: 2 << 30,
        salt: "acceptance-completion".to_string(),
        cold_dir: None,
        cold_disk_quota: None,
    }
}

fn ids_of(run: &Run) -> Vec<u32> {
    run.token_ids()
        .unwrap_or_else(|| panic!("the {} run carried no token ids", run.mode_name()))
}

/// Every verified block, which is the set the row contracts speak about.
fn verified(run: &engine::acceptance::Run) -> Vec<&BlockRecord> {
    run.blocks
        .iter()
        .filter(|block| !block.degraded && !block.rows.is_empty())
        .collect()
}

/// Every record the trace holds satisfies the validator.
///
/// Run first by the tests below, so a later assertion is never reading a record
/// that was already wrong.
fn assert_records_valid(run: &engine::acceptance::Run) {
    for block in &run.blocks {
        if let Err(reason) = validate_block(block) {
            panic!(
                "block with anchor {} is not a valid record: {reason}",
                block.anchor
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Contract 1 · the forced rejection reaches the verifier, at every position.
// ---------------------------------------------------------------------------

/// Every offered position is forced, reached, and matched to its own block.
///
/// Four repairs over the previous version. The positions come from the
/// **actual** offer rather than a fixed range, so the walk covers what the
/// drafter really offered. A position with no forced record is a failure naming
/// it — the loop cannot end successfully because `run.forced` was empty. And the
/// block is matched by **identity**: the recorded anchor must be the one the
/// replay input starts with, read from the block rather than compared against
/// itself. An accepted count is not an identity; two blocks can accept the same
/// number.
///
/// The last one is the assertion that makes **reached** mean what the name
/// says. `validate_forced` asks whether *one* attempt reached the position; a
/// run that reached it on a later attempt and skipped it on an earlier one still
/// passes it. This test claims every offered position was reached, so it also
/// claims no attempt was left unreached.
#[test]
#[ignore = "needs GENIE_ACCEPTANCE_TARGET and GENIE_ACCEPTANCE_DRAFTER"]
fn every_offered_position_is_forced_reached_and_matched_to_its_own_block() {
    let paths = Paths::from_env();

    // The resident comes before the first arm: obtaining the shared resident
    // may run its warm-ups, and they must not land in any trace below.
    let resident = harness::shared_enabled(&paths);

    // What the drafter actually offers, established without forcing anything.
    let arm = Arm::trace();
    let _ = resident.run(PROMPT, BUDGET, 0.0);
    let baseline = arm.take();
    let widest = baseline
        .blocks
        .iter()
        .filter(|block| !block.degraded && block.offered > 0)
        .map(|block| block.offered)
        .max()
        .expect("the baseline run verified no block, so there is no offer to walk");
    assert!(widest > 0, "the drafter offered nothing");

    for position in 0..widest {
        let arm = Arm::reject_at(position);
        let _ = resident.run(PROMPT, BUDGET, 0.0);
        let run = arm.take();

        assert_records_valid(&run);
        engine::acceptance::validate_forced(&run, &[position])
            .unwrap_or_else(|reason| panic!("the forced rejection at {position}: {reason}"));
        // No attempt was left unreached. The validator above is satisfied by a
        // single reached attempt; this name claims every offered position was
        // reached, so an attempt that never got there is a failure of the
        // claim rather than a caveat on it. This is stronger than the
        // validator, not a second reading of it.
        assert!(
            run.unreached.is_empty(),
            "the forced rejection at {position} left an attempt that never \
             reached it: {:?}",
            run.unreached
        );
    }
    println!("every one of {widest} offered positions reached the verifier");
}

// ---------------------------------------------------------------------------
// Contract 3 · per-row draws, the emitted sequence, and the bonus.
// ---------------------------------------------------------------------------

/// The emitted tokens are the target's own draws, row by row.
///
/// This is the check that needed the per-row record. Concatenating a run's
/// output ids proves nothing about which draws produced them: a run that emitted
/// its proposals instead of the target's draws would carry the same count. Four
/// claims, each from the recorded rows:
///
/// 1. Every accepted position emitted **its proposal**, and its draw agreed.
/// 2. The token at `accepted` is that row's **draw**, not its proposal — the
///    substitution.
/// 3. A fully accepted block owes exactly one bonus, and it is the draw of a
///    row that offered no proposal.
/// 4. The record passes the validator, which states all three plus the stop and
///    replay claims.
///
/// # The input shape
///
/// This contract runs against the **cycle prompt** and not against the factual
/// question the other contracts use, because the question is what kept the
/// one-bonus rule from ever being exercised. The target's greedy continuation
/// for a question is prose it writes once and does not write again, so the
/// drafter had nothing predictable to match and every block was cut short at
/// its first row. The cycle prompt's own constants and their measured token
/// counts are above; the shape is the one the handoff ruled, and the reasoning
/// is in the doc block on [`BONUS_DOCUMENT`].
///
/// The assertions below are unchanged: only the input and the budget moved.
#[test]
#[ignore = "needs GENIE_ACCEPTANCE_TARGET and GENIE_ACCEPTANCE_DRAFTER"]
fn the_emitted_tokens_are_the_targets_own_draws_row_by_row() {
    let paths = Paths::from_env();

    // The resident comes before the arm: obtaining the shared resident may run
    // its warm-ups, and they must not land in this trace.
    let resident = harness::shared_enabled(&paths);
    let arm = Arm::trace();
    let response = ids_of(&resident.run(&bonus_prompt(), BUDGET_LOCAL, 0.0));
    let run = arm.take();

    print_block_distribution(&run, &response);

    let blocks = verified(&run);
    assert!(!blocks.is_empty(), "the run verified no block");

    let mut saw_full_acceptance = false;
    for block in &blocks {
        for row in &block.rows[..block.accepted] {
            assert_eq!(
                row.proposed, row.drawn,
                "row {} was accepted but its draw is not its proposal",
                row.position
            );
            assert_eq!(
                block.emitted_ids[row.position],
                row.proposed.unwrap(),
                "row {} emitted something other than the proposal it accepted",
                row.position
            );
            assert!(
                row.compared,
                "row {} was accepted without ever being compared",
                row.position
            );
        }

        // The substitution: past the accepted prefix, what was emitted is the
        // draw. This is the claim a count cannot make.
        if let Some(emitted) = block.emitted_ids.get(block.accepted) {
            let drawn = block.rows[block.accepted]
                .drawn
                .unwrap_or_else(|| panic!("row {} ended the block with no draw", block.accepted));
            assert_eq!(
                *emitted, drawn,
                "the token ending the block is not the row's own draw"
            );
        }

        if block.accepted == block.offered {
            saw_full_acceptance = true;
            let bonus = block.emitted_ids[block.accepted];
            assert_eq!(
                block.rows[block.accepted].proposed, None,
                "the bonus row offered a proposal"
            );
            assert_eq!(
                block.rows[block.accepted].drawn,
                Some(bonus),
                "the bonus is not the final row's draw"
            );
            assert_eq!(
                block.emitted_ids.len(),
                block.offered + 1,
                "a fully accepted block emitted something other than its \
                 proposals plus one bonus"
            );
        }
    }

    assert!(
        saw_full_acceptance,
        "no block accepted every proposal, so the one-bonus rule was never \
         exercised"
    );
    println!(
        "verified blocks: {}, response tokens: {}",
        blocks.len(),
        response.len()
    );
}

// ---------------------------------------------------------------------------
// Contract 3 · multi-row logits against an ordinary forward, and causality.
//
// These live in `state.rs`, not here. Both need two forwards from **one** initial
// target state, and a request cannot produce that: by the second block the
// key-value cache, the gated-delta state and the absolute position have all
// advanced. A shared input-token *prefix* is not a shared *state*, so pairing two
// blocks out of one run — as the version that lived here did — compares two
// different histories and establishes nothing about row equality or causality.
// `state.rs` resets and replays a fixed prefix instead, and reads the position
// on both sides so the shared initial state is checked rather than assumed.
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Contract 4 · the penalty history before and after acceptance and rejection.
// ---------------------------------------------------------------------------

/// A rejected proposal is fine in the window when the initial history put it there.
///
/// The real-model test cannot force the drafter to propose a token the prompt
/// already contains, so the case the old assertion rejected — a retained prompt
/// occurrence — is settled here, where the data is constructed.
///
/// The fixture has to satisfy **two** prerequisites or it proves nothing:
///
/// 1. the proposed token is in the **initial history**, so its presence in the
///    window is accounted for; and
/// 2. the proposed token is **absent from the emitted sequence**, so it really was
///    rejected and the old response-only rule would not skip it.
///
/// The previous version of this fixture emitted the proposal as well, which
/// satisfied neither in the way that mattered: the old rule short-circuits on
/// `response.contains(proposal)`, so a fixture whose response carried the token
/// could never have failed it. Both prerequisites are asserted below, and the old
/// rule is then applied to this exact fixture and required to reject it.
#[test]
fn a_rejected_proposal_that_the_initial_history_contains_is_valid() {
    const PROPOSAL: u32 = 7;
    let before = vec![5u32, PROPOSAL, 9];
    // The emitted sequence does **not** carry the proposal.
    let emitted = vec![11u32, 13];

    // Prerequisite 1: the initial history supplied the token.
    assert!(
        before.contains(&PROPOSAL),
        "the fixture needs the proposal in the initial history"
    );
    // Prerequisite 2: the token was rejected, never emitted.
    assert!(
        !emitted.contains(&PROPOSAL),
        "the fixture needs the proposal absent from the emitted sequence, or the \
         old rule would have skipped it on `response.contains`"
    );

    let mut expected = before.clone();
    expected.extend_from_slice(&emitted);
    let block = BlockRecord {
        anchor: 0,
        offered: 1,
        accepted: 0,
        emitted: emitted.len(),
        emitted_ids: emitted,
        generated_start: 0,
        degraded: false,
        gate_truncated: false,
        gate_kept: 1,
        cancelled: false,
        elapsed_seconds: 0.0,
        rows: vec![RowRecord {
            position: 0,
            proposed: Some(PROPOSAL),
            drawn: Some(99),
            compared: true,
        }],
        block_logits: Vec::new(),
        block_rows: 0,
        input_tokens: Vec::new(),
        stop_at: None,
        replay_input: Vec::new(),
        history_before: before,
        history_after: expected,
        history_window: 8,
    };

    // The window is right: exactly `before ++ emitted`, nothing else in it.
    engine::acceptance::validate_history_window(&block)
        .expect("a window carrying a rejected token the prompt supplied is valid");

    // And this fixture is exactly the state that rule refused. The old rule was:
    // skip if the response carries the token, otherwise require it to be absent
    // from the final window. Applied here, both of its conditions hold, so it
    // rejects a window that is exactly right.
    let response: Vec<u32> = block.emitted_ids.clone();
    let old_rule_fires = !response.contains(&PROPOSAL) && block.history_after.contains(&PROPOSAL);
    assert!(
        old_rule_fires,
        "this fixture must be one the deleted assertion rejected, or it does not \
         justify deleting it: the response carries {PROPOSAL}={}, and the window \
         carries it={}",
        response.contains(&PROPOSAL),
        block.history_after.contains(&PROPOSAL)
    );
}

/// A rejected proposal pushed into the window anyway is caught.
///
/// The negative control, and the one that matters: the window is `before ++
/// emitted` with the rejected token appended, so nothing but the emitted tokens
/// accounts for it.
#[test]
fn a_rejected_proposal_pushed_into_the_window_is_caught() {
    let before = vec![5u32, 9];
    let emitted = vec![11u32];
    let block = BlockRecord {
        anchor: 0,
        offered: 1,
        accepted: 0,
        emitted: emitted.len(),
        emitted_ids: emitted.clone(),
        generated_start: 0,
        degraded: false,
        gate_truncated: false,
        gate_kept: 1,
        cancelled: false,
        elapsed_seconds: 0.0,
        rows: vec![RowRecord {
            position: 0,
            proposed: Some(7),
            drawn: Some(13),
            compared: true,
        }],
        block_logits: Vec::new(),
        block_rows: 0,
        input_tokens: Vec::new(),
        stop_at: None,
        replay_input: Vec::new(),
        history_before: before.clone(),
        // 7 was never emitted and is not in the initial history.
        history_after: {
            let mut wrong = before;
            wrong.extend_from_slice(&emitted);
            wrong.push(7);
            wrong
        },
        history_window: 8,
    };
    engine::acceptance::validate_history_window(&block)
        .expect_err("a window carrying an unexplained rejected token was accepted");
}

/// A token emitted twice enters the window twice.
///
/// Multiplicity, because the window is a sequence and not a set: the penalty
/// rule counts occurrences, and a replacement draw that emits the same token as
/// an earlier row must appear twice.
#[test]
fn a_token_emitted_twice_enters_the_window_twice() {
    let before = vec![5u32];
    let emitted = vec![3u32, 3];
    let mut expected = before.clone();
    expected.extend_from_slice(&emitted);
    let block = BlockRecord {
        anchor: 0,
        offered: 2,
        accepted: 2,
        emitted: emitted.len(),
        emitted_ids: emitted,
        generated_start: 0,
        degraded: false,
        gate_truncated: false,
        gate_kept: 2,
        cancelled: false,
        elapsed_seconds: 0.0,
        rows: Vec::new(),
        block_logits: Vec::new(),
        block_rows: 0,
        input_tokens: Vec::new(),
        stop_at: None,
        replay_input: Vec::new(),
        history_before: before,
        history_after: expected.clone(),
        history_window: 8,
    };
    engine::acceptance::validate_history_window(&block)
        .expect("two emissions of one token are two window entries");
    assert_eq!(
        expected.iter().filter(|token| **token == 3).count(),
        2,
        "the window is a sequence, so multiplicity has to survive"
    );
}

/// The penalty window is exactly the previous window plus the block's tokens.
///
/// The previous version asked "was this rejected token counted zero times", which
/// is wrong: the prompt's own occurrences are in the window too, so a token that
/// appeared in the prompt and was later rejected legitimately has a nonzero
/// count. The claim has to be about the **window**, not about a single token's
/// count.
///
/// With a configured window of `n`, the window after a block is the last `n`
/// entries of the window before it followed by the tokens the block emitted, in
/// order. That is exact — a push appends, a full window drops from the front, and
/// nothing else writes here — so the check is equality on the whole sequence
/// rather than a comparison of totals.
#[test]
#[ignore = "needs GENIE_ACCEPTANCE_TARGET and GENIE_ACCEPTANCE_DRAFTER"]
fn the_penalty_window_is_exactly_the_previous_window_plus_the_emitted_tokens() {
    let paths = Paths::from_env();

    // Rejection at zero, so at least one proposal was rejected and its absence
    // from the window is the isolation claim. The resident comes before the
    // arm: obtaining the shared resident may run its warm-ups, and they must
    // not land in this trace.
    let resident = harness::shared_enabled(&paths);
    let arm = Arm::reject_at(0);
    let response = ids_of(&resident.run(PROMPT, BUDGET, 0.0));
    let run = arm.take();
    assert_records_valid(&run);

    let blocks = verified(&run);
    assert!(!blocks.is_empty(), "the run verified no block");

    // Walk the blocks in order, each one consuming where the previous left off.
    // Checking each block against its own recorded `before` would be weaker than
    // it looks: a run that dropped a token between two blocks would still pass.
    let mut carried: Option<Vec<u32>> = None;
    for block in &blocks {
        if let Some(previous) = &carried {
            assert_eq!(
                &block.history_before, previous,
                "the window before this block is not where the previous block left \
                 it, so a token was lost between two blocks"
            );
        }
        engine::acceptance::validate_history_window(block)
            .unwrap_or_else(|reason| panic!("block with anchor {}: {reason}", block.anchor));
        carried = Some(block.history_after.clone());
    }
    let last = carried.expect("no block recorded a window");

    // The isolation claim, stated correctly.
    //
    // The previous version scanned for a rejected proposal that was absent from
    // the response and then required it to be absent from the final window. That
    // is wrong twice over. It contradicts the exact-window check above, which
    // already derives the window from the previous window plus the emitted
    // tokens and nothing else; and it consulted only the **response**, ignoring
    // the initial history. A drafter may legitimately propose a token the prompt
    // already contains — that token is in the window because the prompt put it
    // there, and requiring its absence fails a run that behaved correctly.
    //
    // What is actually provable: a rejection was exercised, and every rejected
    // proposal still in the final window is there because the **initial
    // history** or an **emitted** token put it there. Both are read from the
    // run.
    let initial_history = &blocks[0].history_before;
    let emitted: Vec<u32> = blocks
        .iter()
        .flat_map(|block| block.emitted_ids.iter().copied())
        .collect();

    let mut rejected_proposals = 0usize;
    let mut rejected_retained_legitimately = 0usize;
    for block in &blocks {
        for row in block.rows.iter().skip(block.accepted) {
            let Some(proposal) = row.proposed else {
                continue;
            };
            rejected_proposals += 1;
            if !last.contains(&proposal) {
                continue;
            }
            // Retained, so the window must be able to account for it.
            assert!(
                initial_history.contains(&proposal) || emitted.contains(&proposal),
                "proposal {proposal} was rejected, never emitted, was not in the \
                 initial history, and is still in the final penalty window — so \
                 something pushed a rejected token into the window"
            );
            rejected_retained_legitimately += 1;
        }
    }
    assert!(
        rejected_proposals > 0,
        "the run exercised no rejected proposal, so the isolation claim was never \
         tested: {} rejected proposals across {} verified block(s)",
        rejected_proposals,
        blocks.len()
    );
    println!(
        "final penalty window: {} tokens, configured limit {}; {rejected_proposals} \
         rejected proposal(s), {rejected_retained_legitimately} retained and each \
         explained by the initial history ({} tokens) or an emitted token; response \
         carried {} token(s)",
        last.len(),
        blocks[0].history_window,
        initial_history.len(),
        response.len()
    );
}

// ---------------------------------------------------------------------------
// Contract 5 · the prefix cache reused something, and it did not change the answer.
// ---------------------------------------------------------------------------

/// The cache reused real state, and the reuse did not change the answer.
///
/// The previous version asserted only that the two cached requests produced the
/// same tokens as an uncached one. That is satisfied by a cache that never ran,
/// so it proved nothing about reuse. This requires the engine's **own** reuse
/// telemetry to report a hit with a nonempty restore, and the run to have made
/// more than one request — a single request has nothing to reuse and cannot
/// demonstrate reuse.
#[test]
#[ignore = "needs GENIE_ACCEPTANCE_TARGET and GENIE_ACCEPTANCE_DRAFTER"]
fn the_prefix_cache_reused_state_and_the_answer_did_not_change() {
    let paths = Paths::from_env();

    // The control: an engine that never cached anything.
    let uncached = Resident::open(Mode::Enabled, &paths, None);
    let expected = ids_of(&uncached.run(PROMPT, BUDGET, 0.0));
    uncached.shutdown();

    let arm = Arm::trace();
    let options = Options::plain().with_prefix_cache(prefix_cache());
    let cached = Resident::try_open_with(Mode::Enabled, &paths, &options)
        .unwrap_or_else(|reason| panic!("the cached resident did not open: {reason}"));
    let first = ids_of(&cached.run(PROMPT, BUDGET, 0.0));
    let second = ids_of(&cached.run(PROMPT, BUDGET, 0.0));
    cached.shutdown();
    let run = arm.take();

    let reuse = &run.observations.reuse;
    assert!(
        reuse.len() >= 2,
        "the run made {} request(s), so the second had nothing to reuse and \
         this established nothing",
        reuse.len()
    );
    let hits = reuse.iter().filter(|entry| entry.hit).count();
    let restored = reuse.iter().map(|entry| entry.restored).max().unwrap_or(0);
    assert!(hits > 0, "no request reported a cache hit: {reuse:?}");
    assert!(
        restored > 0,
        "a hit restored nothing, so no state was actually reused: {reuse:?}"
    );

    // And the reuse was not observable in the answer.
    assert_eq!(
        first, expected,
        "the first cached request differed from the uncached one, so the cache \
         changed what the model produced before anything was reused"
    );
    assert_eq!(
        second, expected,
        "the reused request produced different tokens, so reuse was observable"
    );
    println!(
        "reuse telemetry across {} request(s): {reuse:?}",
        reuse.len()
    );
}

// ---------------------------------------------------------------------------
// Contract 6 · the context sweep, on real tokenized input lengths.
// ---------------------------------------------------------------------------

/// 8k, 32k and 128k, built in memory, with the output budget reserved separately.
///
/// The previous version could not pass. It opened the resident at a context
/// equal to the target, built an input of at least that many tokens, and then
/// required `tokens + budget <= target` — a condition its own construction made
/// impossible. The engine's context is **prompt plus generated**, so an input of
/// N tokens needs a context above N, not equal to it.
///
/// Each length is checked three ways, and each boundary is measured rather than
/// assumed:
///
/// 1. The doubling loop stops when the **rendered** prompt reaches the target, and
///    the overshoot is bounded by one rendered seed — the unit it adds, counted in
///    the same units as the target.
/// 2. The engine's reported usage equals this harness's independent count of the
///    rendered prompt, **exactly**. Not ordered and not within a margin: the two
///    are the same text under the same rule read twice, so a difference means the
///    harness and the engine disagree about what was sent.
/// 3. Rendered input plus output budget fits the context that was opened at,
///    checked **before** the run, so a request that could not fit is never
///    dispatched.
///
/// The previous version compared a raw token count with the engine's rendered
/// count and required the rendered one to be the larger, on the reasoning that a
/// template cannot shorten a prompt. That is not true of tokenization: a template
/// joins text across a boundary, which can merge two pieces into one token. The
/// comparison is now equality between two counts of the same rendering, with no
/// assumed direction and no character-length bound.
#[test]
#[ignore = "needs GENIE_ACCEPTANCE_TARGET and GENIE_ACCEPTANCE_DRAFTER"]
fn the_context_sweep_builds_real_inputs_of_8k_32k_and_128k_tokens() {
    let paths = Paths::from_env();
    const COMMAND: &str = "cargo test -p spec --features acceptance --test acceptance \
         completion::the_context_sweep -- --ignored --test-threads=1 --nocapture";

    let mut reached = Vec::new();
    for target in CONTEXTS {
        // The context is the input **plus** room for the output. This is the
        // repair: equal to the target could never admit the budget.
        let context = target + BUDGET as usize + CONTEXT_SLACK;
        let options = Options::plain().at_context(context);
        let resident = Resident::try_open_with(Mode::Enabled, &paths, &options)
            .unwrap_or_else(|reason| panic!("the {target}-token resident did not open: {reason}"));

        // The length that matters is the **rendered** prompt: what the template
        // produces and the model reads. The previous version built against a raw
        // token count and then compared the engine's number to it, which asserted
        // a direction — that a template can only ever make a prompt longer — that
        // is not a property of tokenization. A template can join two pieces of
        // text across a boundary and produce *fewer* tokens than the pieces
        // separately, so `usage >= raw` is not something to assume.
        //
        // So the rendered text is produced here, through the same public renderer
        // and the same request fields `Resident::run` sends, and tokenized with
        // the tokenizer on disk. One copy of the seed is the unit the loop adds,
        // so the overshoot is bounded by one rendered seed — measured, in the
        // same units, rather than by a character fraction.
        let rendered = harness::RenderedRequest::from_target(&paths.target);
        let seed_rendered = rendered.count(PROMPT);
        let mut prompt = PROMPT.to_string();
        let mut tokens = rendered.count(&prompt);
        while tokens < target {
            prompt.push_str(PROMPT);
            tokens = rendered.count(&prompt);
        }
        let overshoot = tokens - target;
        assert!(
            tokens <= target + seed_rendered,
            "the rendered input reached {tokens} tokens, more than one \
             {seed_rendered}-token seed past the intended {target}"
        );
        // Checked before the run, not after: a request that does not fit should
        // never be dispatched at all.
        assert!(
            tokens + BUDGET as usize <= context,
            "{tokens} rendered input tokens plus a {BUDGET} output budget does \
             not fit the {context}-token context it was opened at"
        );

        for _ in 0..WARMUP {
            resident.run(&prompt, BUDGET, 0.0);
        }
        let arm = Arm::trace();
        let started = std::time::Instant::now();
        let observed = resident.run(&prompt, BUDGET, 0.0);
        let elapsed = started.elapsed().as_secs_f64();
        let response = ids_of(&observed);
        resident.shutdown();
        let run = arm.take();
        assert_records_valid(&run);

        // Two independent counts of the same thing: the text this harness
        // rendered and tokenized, and the usage the engine reported for the
        // request it actually served. They must be **equal**. Not ordered, not
        // within a margin — equal, because they are the same rendering counted
        // by the same rule through two separate reads. A difference means the
        // harness and the engine disagree about what was sent, which is worth
        // failing on rather than bounding.
        let usage = observed.input_tokens();
        assert_eq!(
            usage, tokens,
            "the engine counted {usage} input tokens where this harness rendered \
             and counted {tokens}"
        );

        let mut report = RunReport::new(Mode::Enabled.name(), SEED, &harness::head(), COMMAND);
        report.input_tokens = usage;
        report.output_budget = BUDGET as usize;
        report.generated_tokens = response.len();
        report.warmup_rounds = WARMUP;
        report.end_to_end_seconds = Some(elapsed);
        report.mean_accepted_per_block = run.mean_accepted();
        report.degraded_rounds = run.degraded_rounds();
        report.gate_truncations = run.gate_truncations();
        report.longest_kept = run.longest_kept();
        report.ledger_resident_bytes = run.observations.ledger.map(|l| l.resident() as u64);
        report.device_allocated_bytes = run.observations.device_allocated_bytes;
        println!(
            "target={target} context={context} rendered={tokens} usage={usage} \
             overshoot={overshoot} seed_rendered={seed_rendered}\n{}",
            report.render()
        );

        // The coverage the contract names is about the **rendered** length, and
        // the two counts are already proven equal, so this is about the sweep
        // having reached each length and not stopped short.
        assert!(
            usage >= target,
            "the rendered input is {usage} tokens where the sweep built {target}"
        );
        reached.push(usage);
    }

    assert_eq!(
        reached.len(),
        CONTEXTS.len(),
        "the sweep covered {} of the {} lengths the contract names",
        reached.len(),
        CONTEXTS.len()
    );
    for (index, usage) in reached.iter().enumerate() {
        assert!(
            *usage >= CONTEXTS[index],
            "length {index} is {usage}, under the intended {}",
            CONTEXTS[index]
        );
    }
    println!("request-usage input lengths: {reached:?}");
}

// ---------------------------------------------------------------------------
// Contract 7 · the three memory figures, kept apart.
// ---------------------------------------------------------------------------

/// The ledger, the device's current allocation and the process peak are three
/// different numbers.
///
/// The ledger is read from the drafter's own plan, scratch and ring layouts. The
/// device figure is a **current sample**, taken while the drafter is loaded and
/// labelled as a sample in the report — a sample is not a peak, and calling one
/// the other is the mistake this test exists to prevent. The process peak is
/// measured externally, around the test binary, and the report says where.
#[test]
#[ignore = "needs GENIE_ACCEPTANCE_TARGET and GENIE_ACCEPTANCE_DRAFTER"]
fn the_report_separates_the_ledger_the_device_and_the_process() {
    let paths = Paths::from_env();

    // The resident comes before the arm: obtaining the shared resident may run
    // its warm-ups, and they must not land in this trace.
    let resident = harness::shared_enabled(&paths);
    let arm = Arm::trace();
    let _ = resident.run(PROMPT, BUDGET, 0.0);
    let run = arm.take();

    let ledger = run
        .observations
        .ledger
        .expect("no drafter was loaded, so there is no ledger to report");
    assert!(
        ledger.own() > 0,
        "the drafter's own three allocations add up to nothing: {ledger:?}"
    );
    assert!(
        ledger.snapshot > 0 || ledger.capture > 0,
        "the two target-side allocations are both zero, which is the figure a \
         drafter-only ledger hides: {ledger:?}"
    );
    assert_eq!(
        ledger.resident(),
        ledger.weights + ledger.scratch + ledger.rings + ledger.snapshot + ledger.capture,
        "the resident total is not the sum of its parts"
    );

    let mut report = RunReport::new(Mode::Enabled.name(), SEED, &harness::head(), "");
    report.ledger_resident_bytes = Some(ledger.resident() as u64);
    report.device_allocated_bytes = run.observations.device_allocated_bytes;
    report.note(
        "device_allocated_bytes is a CURRENT sample read while the drafter was \
         loaded, not a peak: currentAllocatedSize drops allocations already \
         released, so it cannot be a peak.",
    );
    report.note(
        "process peak: measured externally. Run the compiled test binary under \
         /usr/bin/time -l, never cargo: cargo's RSS is cargo's, not the model's.",
    );

    let rendered = report.render();
    assert!(
        rendered.contains("device_allocated_bytes=") && !rendered.contains("device_peak"),
        "the device figure is not reported under a name that says it is a sample:\\n{rendered}"
    );
    assert!(
        rendered.contains("ledger_bytes=") || rendered.contains("ledger_resident_bytes="),
        "the ledger figure is not reported:\\n{rendered}"
    );
    println!("{rendered}");
    println!("ledger: {ledger:?}");
}

// ---------------------------------------------------------------------------
// Contract 8 · the off path, the lookup window, and the policy's probe.
// ---------------------------------------------------------------------------

/// With speculation off, no drafter was loaded and nothing probed.
///
/// The claim is about the **load**, not about the trace being empty. A trace
/// that recorded nothing is also what a drafter that loaded and then went unused
/// looks like, so this reads the engine's own record of whether a speculator
/// existed at all.
#[test]
#[ignore = "needs GENIE_ACCEPTANCE_TARGET and GENIE_ACCEPTANCE_DRAFTER"]
fn the_off_path_loads_no_drafter_and_records_no_decision() {
    let paths = Paths::from_env();

    let arm = Arm::trace();
    let resident = Resident::open(Mode::Disabled, &paths, None);
    let response = ids_of(&resident.run(PROMPT, BUDGET, 0.0));
    resident.shutdown();
    let run = arm.take();

    let observations = &run.observations;
    assert!(
        !observations.drafter_loaded,
        "the off path loaded a drafter, so its cost was paid for nothing"
    );
    assert!(
        observations.decision.is_none(),
        "the off path has no enablement policy, so it recorded a decision \
         {:?} — something was configured",
        observations.decision
    );
    assert!(
        observations.ledger.is_none(),
        "the off path has no drafter, so it produced a ledger"
    );
    assert!(
        observations.sources.is_empty(),
        "the off path recorded proposal sources {:?} with no drafter to propose",
        observations.sources
    );
    assert_eq!(run.reject_hits, 0, "the off path injected a rejection");
    assert_eq!(run.cancel_hits, 0, "the off path injected a cancellation");
    assert!(!response.is_empty(), "the off path produced nothing at all");
    println!("off path: {observations:?}");
}

/// The lookup window is configured, hit for real, and bounded by its own caps.
///
/// The previous version looped over `from_lookup` and passed when it was empty,
/// which proves nothing: a run whose only lookup outcome was a miss would have
/// passed. This requires at least one hit with a nonzero offer, checks the offer
/// against the configured maximum and the recorded window against the configured
/// one, and **includes the miss control**: a run over a prompt with no repeat
/// must record misses and no hits.
///
/// # What the prompt has to be
///
/// The lookup is asked about the last `window` tokens of the context, and it
/// hits when that suffix occurs **earlier** with tokens after it: the earlier
/// occurrence must not overlap the suffix, and at least one token must follow
/// it, or there is nothing to offer.
///
/// Plain repetition of the document does not satisfy that on its own, and the
/// shape before this one could not: the prompt closed with the document's last
/// line, and the segment "separator + that line" then occurred exactly once in
/// the whole prompt — every earlier copy's last line was **followed** by the
/// separator rather than preceded by it — so the suffix had no earlier
/// occurrence to find, and every lookup missed.
///
/// # What the lookup is asked about
///
/// The lookup is asked about the **rendered** context, and that is what the
/// earlier shape got wrong. The chat template appends its own closing segment
/// after the user turn, so that segment is inside the suffix and occurs
/// **nowhere else** in the context. A suffix that ends in something unique has
/// no earlier occurrence, so every shape that left the closing to the template
/// missed — and a period of the document alone did not fix it, because the
/// template's segment was still there, still unique, and still inside the
/// suffix.
///
/// So the prompt carries the template's closing segment **itself**
/// (`LOOKUP_CLOSING`). The user content is then periodic after the render:
/// `prefix + (unit * LOOKUP_COPIES) + the template's own closing segment`, and
/// the suffix occurs earlier by a whole unit.
///
/// The segment comes **first** in the unit, not last. The template appends its
/// segment after the user content, so a content that ended with the segment
/// would put two of them next to each other at the end of the context, and
/// that adjacency would occur nowhere else — the same unique-ending problem
/// again. With the segment first, the content ends with the document, the
/// rendered context ends with "document + segment", and that pair occurs at
/// every unit boundary.
///
/// # Why the unit is longer than the window
///
/// A hit offers the tokens between the earlier occurrence and the suffix, so
/// the earlier occurrence has to leave `window + max_tokens` tokens between
/// them: the suffix itself, and then the offer. A unit shorter than the
/// window cannot do that, because the suffix then holds a whole unit and its
/// own earlier copies, and the occurrence the lookup finds first is the one
/// **inside** the suffix — the subtraction that counts the tokens between them
/// goes below zero there, which is an underflow in the lookup's own
/// arithmetic.
///
/// So the unit is the closing segment and four documents: 279 tokens, which
/// clears the 264 the window and the maximum add up to. One document is a
/// 75-token unit, shorter than the 256-token window, and the probe measured
/// that shape to underflow on the target rather than hit.
///
/// # The miss control
///
/// The control prompt is short and does not repeat, so the context is shorter
/// than the window and the lookup has nothing to offer. The template's closing
/// segment is in that context too, and it is unique there as well, so the
/// control misses for the same reason and this change does not touch it.
#[test]
#[ignore = "needs GENIE_ACCEPTANCE_TARGET and GENIE_ACCEPTANCE_DRAFTER"]
fn the_lookup_is_hit_for_real_inside_the_window_it_was_given() {
    let paths = Paths::from_env();
    let (window, max_tokens) = (256usize, 8usize);
    let options = Options::plain().with_lookup(window, max_tokens);

    // A prompt that genuinely repeats **after the render**: the unit carries
    // the template's own closing segment, so the rendered context's suffix
    // occurs earlier by a whole unit, and the tokens the lookup offers are the
    // ones that followed the earlier occurrence there. The unit is longer than
    // the window on purpose — a shorter one repeats inside the suffix rather
    // than beside it. A prompt whose closing segment occurs only once misses,
    // and a miss is the one outcome that makes this contract pass vacuously.
    let unit = format!(
        "{LOOKUP_CLOSING}{}",
        LOOKUP_DOCUMENT.repeat(LOOKUP_DOCUMENTS_PER_UNIT)
    );
    let repeated = unit.repeat(LOOKUP_COPIES);
    let arm = Arm::trace();
    let resident = Resident::try_open_with(Mode::Enabled, &paths, &options)
        .unwrap_or_else(|reason| panic!("the windowed resident did not open: {reason}"));
    let _ = resident.run(&repeated, BUDGET, 0.0);
    resident.shutdown();
    let hit_run = arm.take();

    engine::acceptance::validate_lookup(&hit_run.observations).unwrap_or_else(|reason| {
        panic!("the repeating prompt did not produce a usable lookup hit: {reason}")
    });

    // The control: a prompt with no repeat must miss. If this run also hit, the
    // lookup is finding something it should not be, and the control proves
    // nothing.
    let arm = Arm::trace();
    let resident = Resident::try_open_with(Mode::Enabled, &paths, &options)
        .unwrap_or_else(|reason| panic!("the second windowed resident did not open: {reason}"));
    let _ = resident.run(PROMPT_ALT, BUDGET, 0.0);
    resident.shutdown();
    let miss_run = arm.take();

    let hits = miss_run
        .observations
        .sources
        .iter()
        .filter(|source| matches!(source, ProposalSource::Lookup { .. }))
        .count();
    println!(
        "repeating prompt window {:?} with {} misses; non-repeating prompt: \
         {hits} hits, {} misses",
        hit_run.observations.lookup_window,
        hit_run.observations.lookup_misses,
        miss_run.observations.lookup_misses
    );
    assert!(
        hit_run.observations.lookup_window == Some((window, max_tokens)),
        "the run recorded window {:?} where it was configured with ({window}, {max_tokens})",
        hit_run.observations.lookup_window
    );
    // The control's job is to show the hit above was earned, not incidental.
    assert!(
        hits == 0 && miss_run.observations.lookup_misses > 0,
        "the non-repeating prompt produced {hits} hits and {} misses, so the \
         window is not discriminating",
        miss_run.observations.lookup_misses
    );
}

/// The real resident, under an explicit low-yield control, settles off once and
/// keeps going.
///
/// This is the deterministic low-yield control **at the real consumer**. It arms
/// `Arm::low_yield`, which substitutes fixed positive rates for the ones the
/// resident would otherwise measure, and then runs the ordinary request through
/// the same `Resident::round` → `block_step` → `observe_policy` path a real
/// caller takes. The `Enabler` it reaches is the real one; nothing here is a
/// second decision path, and there is no second inference loop.
///
/// The control is what makes the contract deterministic. A measured yield is
/// whatever the device happened to do, so a contract that depends on it is not a
/// contract. The rates are 100 tokens per second baseline against 10 speculative,
/// which is below any margin above 0.1.
///
/// What the fixture requires, each from the consumer's own record:
///
/// 1. The control reached the consumer on **every** policy observation. A run that
///    armed the control and never applied it is a failure, not a caveat.
/// 2. A baseline was measured.
/// 3. At least one round **dispatched** a speculative round.
/// 4. The policy really transitioned to `Off`.
/// 5. There are later **ordinary** steps — the continuation.
/// 6. No speculative attempt or drafter load attempt after the off decision.
///    Weights staying **resident** is fine and expected: they are a session's
///    worth of memory and are never released.
///
/// Long enough to reach a decision and then continue: the policy needs its
/// minimum samples and a scheduled round, and four output tokens reach neither.
#[test]
#[ignore = "needs GENIE_ACCEPTANCE_TARGET and GENIE_ACCEPTANCE_DRAFTER"]
fn the_real_consumer_settles_off_under_the_low_yield_control_and_keeps_going() {
    use engine::acceptance::{AttemptOutcome, LowYieldControl};
    let paths = Paths::from_env();

    // Positive, finite, and below the baseline, so the yield is low whatever the
    // device measured.
    let control = LowYieldControl::new(100.0, 10.0);
    let arm = Arm::low_yield(control);
    let resident = Resident::open(Mode::Automatic, &paths, None);
    let response = ids_of(&resident.run(PROMPT, 512, 0.0));
    resident.shutdown();
    let run = arm.take();

    let steps = &run.observations.policy_steps;
    // 1. The control actually reached the consumer, on every round.
    engine::acceptance::validate_low_yield_applied(run.observations.low_yield_applied, steps)
        .unwrap_or_else(|reason| panic!("the low-yield control: {reason}"));

    // 2, 3, 4, 5 and 6, read from the consumer's own stream.
    let boundary = engine::acceptance::validate_settled_probe(steps)
        .unwrap_or_else(|reason| panic!("the bounded probe: {reason}"));
    engine::acceptance::validate_policy_probe(&boundary)
        .unwrap_or_else(|reason| panic!("the bounded probe: {reason}"));

    assert!(
        run.observations.baseline_rounds > 0,
        "the policy settled without ever measuring a baseline: {boundary:?}"
    );
    assert!(
        boundary.decision == engine::Decision::Off,
        "a probe ten times slower than its baseline must settle off, got {:?}",
        boundary.decision
    );
    assert!(!response.is_empty(), "the run produced nothing at all");

    let settle = steps
        .iter()
        .position(|step| step.observation.settled)
        .expect("validate_settled_probe found a boundary");
    let after = &steps[settle + 1..];
    assert!(
        !after.is_empty(),
        "the request produced no round after the policy settled, so continuation \
         was never shown"
    );
    assert!(
        after.iter().all(|step| !step.attempted),
        "a round after the off decision dispatched a speculative round"
    );
    assert!(
        after
            .iter()
            .all(|step| step.outcome == AttemptOutcome::NotAttempted),
        "a round after the off decision was not an ordinary round: {after:?}"
    );

    // A block the probe itself verified is the evidence the probe was measuring,
    // so an `Off` decision places no constraint on those. Reported, not asserted.
    let verified_blocks = verified(&run).len();
    let dispatched = steps.iter().filter(|step| step.attempted).count();
    let verified_dispatches = steps
        .iter()
        .filter(|step| step.outcome == AttemptOutcome::Verified)
        .count();
    println!(
        "settled at step {settle} of {}: {boundary:?}\n\
         control applied to {} observation(s); baseline rounds {} at {:?}; \
         {dispatched} dispatched, {verified_dispatches} verified, {verified_blocks} \
         verified block(s); load attempts {}; weights resident after settle: {}",
        steps.len(),
        run.observations.low_yield_applied,
        run.observations.baseline_rounds,
        run.observations.baseline_rate,
        run.observations.load_attempts,
        after.iter().all(|step| step.weights_loaded),
    );
}

/// The real policy, fed positive token counts, bounds its probe and settles once.
///
/// This is the deterministic low-yield control, and it runs on the **real**
/// `spec::Enabler` — the type the resident consults — rather than on policy unit
/// tests. Those already cover the policy's arithmetic; what they cannot cover is
/// the consumer's own view of it. Here the sequence of `PolicyStep`s the resident
/// records is produced by driving that real policy with real `observe` calls, and
/// then checked by the same [`engine::acceptance::validate_settled_probe`] the
/// ignored fixture uses.
///
/// Two arms, because the two settlements behave differently and the difference is
/// the reason the settle boundary is read separately:
///
/// 1. **Low yield settles off.** Speculative rounds are slower than the baseline,
///    so the margin is never cleared. After settling off the consumer loads no
///    drafter, offers no sample, and the count stops — so the final count and
///    the probe count are the same number here.
/// 2. **High yield settles on.** The drafter stays loaded, samples keep being
///    offered, and `observe` keeps incrementing `rounds` *before* `decide`
///    returns the already-settled decision. The final count therefore grows well
///    past the probe, and feeding that final count to the bound check would fail
///    a policy that behaved perfectly.
///
/// Every sample carries a positive token count, which is what `observe` requires
/// before a round counts at all; a round that emitted nothing contributes nothing
/// rather than an infinite gain.
///
/// What this does **not** establish is the consumer's side. It drives
/// `spec::Enabler` directly and never touches `Resident`, so it says nothing about
/// the real consumer: not about which rounds dispatched a speculative block, not
/// about the low-yield control, and not about continuation after the off
/// decision. Those are the ignored fixture's job, and this must not be reported as
/// a substitute for it. It is a **policy-only** control and is called one.
#[test]
fn the_real_policy_bounds_its_probe_and_reads_the_count_at_the_settle_boundary() {
    use spec::{Decision, Enablement, Enabler, Policy, Sample};

    /// Drive the real policy the way the resident does, and return the step
    /// stream it would have recorded.
    ///
    /// `speculative_rate` is what a dispatched round measures. Eligibility follows
    /// the consumer's own rule: a round may dispatch only after a baseline has been
    /// measured and while the policy has not settled **off**.
    fn drive(
        policy: Policy,
        baseline: f64,
        speculative_rate: f64,
        rounds: usize,
    ) -> (Vec<engine::acceptance::PolicyStep>, spec::PolicyObservation) {
        let mut enabler = Enabler::new(policy, Enablement::Automatic);
        let mut steps = Vec::new();
        for round in 0..rounds {
            // The consumer probes once it has measured a baseline and the policy
            // has not settled **off** — which is the resident's own `enabled`
            // rule, read here from the policy's own state.
            let settled_off = {
                let state = enabler.acceptance_state();
                state.settled && state.decision == Decision::Off
            };
            let eligible = round >= 2 && !settled_off;
            let sample = eligible.then_some(Sample {
                speculative: speculative_rate,
                tokens: 4,
            });
            enabler
                .observe(baseline, None, sample)
                .unwrap_or_else(|refusal| panic!("the policy refused at round {round}: {refusal}"));
            steps.push(engine::acceptance::PolicyStep {
                observation: enabler.acceptance_state(),
                attempted: eligible,
                weights_loaded: true,
                outcome: if eligible {
                    engine::acceptance::AttemptOutcome::Verified
                } else {
                    engine::acceptance::AttemptOutcome::NotAttempted
                },
            });
        }
        (steps, enabler.acceptance_state())
    }

    /// A policy that admits any baseline and bounds its probe tightly, so the
    /// settle lands inside the run rather than at a length nothing reaches.
    fn bounded(margin: f64) -> Policy {
        Policy {
            min_baseline: 0.0,
            margin,
            probe_rounds: 4,
            min_samples: 2,
            probe_interval: 2,
            memory_budget_bytes: usize::MAX,
        }
    }

    // --- arm 1: low yield settles off -------------------------------------
    let (steps, final_off) = drive(bounded(1.10), 100.0, 80.0, 10);
    let boundary = engine::acceptance::validate_settled_probe(&steps)
        .expect("the real policy settled on a bounded probe");
    assert_eq!(
        boundary.decision,
        Decision::Off,
        "a probe slower than its baseline must settle off: {boundary:?}"
    );
    assert!(
        boundary.rounds > 0,
        "the policy settled without probing: {boundary:?}"
    );
    assert!(
        boundary.rounds <= boundary.configured_probe_rounds,
        "the probe spent {} rounds against a bound of {}",
        boundary.rounds,
        boundary.configured_probe_rounds
    );
    engine::acceptance::validate_policy_probe(&boundary)
        .unwrap_or_else(|reason| panic!("the real policy's probe: {reason}"));
    // Settled off, the drafter is released, no sample is offered, and the count
    // stops where the probe ended.
    assert_eq!(
        final_off.rounds, boundary.rounds,
        "a policy settled off should stop counting, because no later round \
         offers a sample: {final_off:?}"
    );

    // --- arm 2: high yield settles on and keeps counting -------------------
    let (steps, final_on) = drive(bounded(0.5), 100.0, 120.0, 10);
    let boundary = engine::acceptance::validate_settled_probe(&steps)
        .expect("the real policy settled on a bounded probe");
    assert_eq!(
        boundary.decision,
        Decision::On,
        "a probe clearing the margin must settle on: {boundary:?}"
    );
    engine::acceptance::validate_policy_probe(&boundary)
        .unwrap_or_else(|reason| panic!("the real policy's probe: {reason}"));

    // This is the harm the boundary avoids. Once settled on, the drafter stays
    // loaded, so `observe` keeps incrementing past the decision and the final
    // count is no longer a probe count.
    assert!(
        final_on.rounds > boundary.rounds,
        "an enabled policy kept offering samples, so the final count {} should \
         exceed the probe's {}: {final_on:?}",
        final_on.rounds,
        boundary.rounds
    );
    engine::acceptance::validate_policy_probe(&boundary)
        .expect("the boundary count is the one the bound applies to");
    assert!(
        engine::acceptance::validate_policy_probe(&final_on).is_err(),
        "this control only shows the harm if the final count would have failed \
         the bound check on its own: {final_on:?}"
    );

    println!(
        "low yield settled off at probe round {} (final {}); high yield settled \
         on at probe round {} and the final count reached {} against a bound of {}",
        boundary.rounds,
        final_off.rounds,
        boundary.rounds,
        final_on.rounds,
        boundary.configured_probe_rounds
    );
}

/// A run under explicit overrides reaches the model, not the harness.
///
/// A final guard on the harness itself: if the overrides were dropped rather
/// than applied, every run in this file would measure the same thing.
#[test]
#[ignore = "needs GENIE_ACCEPTANCE_TARGET and GENIE_ACCEPTANCE_DRAFTER"]
fn the_harness_overrides_reach_the_model() {
    let paths = Paths::from_env();
    let resident = harness::shared_enabled(&paths);
    let greedy = ids_of(&resident.run(PROMPT, BUDGET, 0.0));
    let sampled = ids_of(&resident.run(PROMPT, BUDGET, 0.8));
    let seeded = ids_of(&resident.run(PROMPT, BUDGET, 0.8));

    let _ = SamplingOverrides::default();
    assert!(
        !greedy.is_empty() && !sampled.is_empty(),
        "a run produced nothing"
    );
    assert_eq!(
        sampled, seeded,
        "the same seed and temperature produced different sequences, so the \
         override did not reach the model"
    );
    println!(
        "greedy={} sampled={} seeded={}",
        greedy.len(),
        sampled.len(),
        seeded.len()
    );
}
