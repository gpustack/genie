//! The block loop: what one round does, and when state has to be rewound.
//!
//! # The decision this module exists to make
//!
//! A block is a speculative bet. The target runs the whole block at once, which
//! advances its recurrent state past the point where a rejection may cut the
//! block short. So a block that is only partly accepted leaves the target's
//! state describing tokens the user never saw, and emitting from it would carry
//! that into every token after it.
//!
//! The loop therefore decides, before anything is emitted, whether the block is
//! whole or has to be rewound. That decision is made here, from the
//! verification result alone, so the engine's decode loop has one branch to take
//! rather than a rule it has to re-derive.
//!
//! # Why the rewind is a plan and not an action
//!
//! Restoring the captured state, rewinding the position and replaying the
//! accepted rows are device operations on the model, which this crate does not
//! own. What the loop produces is therefore a [`Rewind`]: which snapshot to
//! restore, how many rows survived, and how far to rewind. The engine performs
//! it with the same forward ordinary decode uses.
//!
//! # The two rollback moments are not one
//!
//! After the restore, and before any replay, the captured blobs are byte-equal
//! to the ones taken before the block's forward. That proves the restore was
//! exact. After the replay they are **not** expected to be equal, because the
//! replay has legitimately advanced the state again; they are compared against a
//! control run instead. Conflating the two would make a correct replay look like
//! a failed restore.

use std::fmt;

use sampling::verify_match::Verification;

/// What the loop decided to do with one block.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Outcome {
    /// The whole block survived, so its state is already correct.
    ///
    /// No restore is needed and no replay is needed: the target advanced its own
    /// state over exactly the tokens that were emitted.
    Whole,
    /// The block was cut short and the state must be rewound before emitting.
    Rewind(Rewind),
    /// The block produced nothing, so the round falls back.
    ///
    /// This is distinct from a block that was verified and rejected at position
    /// zero: that one emitted the target's own draw and needs no fallback, while
    /// this one produced no token at all.
    Fallback,
}

/// What a rewind consists of.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rewind {
    /// How many proposals survived, and so how many rows are replayed.
    pub accepted: usize,
    /// The position the block started at, which the replay returns to.
    ///
    /// Rows are addressed by absolute position, so a lower position stops
    /// referencing the rows the block wrote past the accepted point and the next
    /// write overwrites them. That is why the key-value cache needs no copy.
    pub position: u64,
}

impl Rewind {
    /// The number of rows to replay: the anchor plus every accepted proposal.
    ///
    /// The anchor is included because the replay re-runs the ordinary forward
    /// from the block's starting position, and the target's state before the
    /// block did not include the anchor either.
    pub fn replay_rows(&self) -> usize {
        self.accepted + 1
    }
}

impl fmt::Display for Rewind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "rewind to position {} and replay {} row(s)",
            self.position,
            self.replay_rows()
        )
    }
}

/// Decide what one block's verification means for the target's state.
///
/// `position` is where the block's forward started, which is the position a
/// replay returns to, and `block_rows` is how many rows the block's forward
/// advanced the target over.
///
/// The decision is a count and not a reason. The target advanced `block_rows`
/// rows whatever the block turned out to be, so the state it left behind
/// describes exactly this token sequence only when that many tokens were
/// emitted. A full acceptance, a stop token and a bonus are therefore all
/// decided by how many tokens they emitted, and a rejection at any position
/// before the last row is decided the same way.
pub fn decide(verification: &Verification, position: u64, block_rows: usize) -> Outcome {
    if verification.emitted.is_empty() {
        return Outcome::Fallback;
    }
    if verification.emitted.len() >= block_rows {
        return Outcome::Whole;
    }
    // The block ran past the tokens that survived, so the rows after the cut
    // have to be replayed over the captured state.
    Outcome::Rewind(Rewind {
        accepted: verification.accepted,
        position,
    })
}

/// Why a block could not even start.
///
/// The check runs before the block's forward on the device, so a refusal here
/// never reaches the device and the drafter's state is untouched. The position
/// is the model's absolute position at the block's anchor and `block_rows` is
/// the number of rows the forward would advance the target over; `context_size`
/// is the model's full context length.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BlockError {
    /// `position + block_rows` overflows u64. Defensive: a u64 position and a
    /// u32-sized block should not overflow together, but a misuse path
    /// (block_size = usize::MAX, etc.) is reported rather than panicking.
    PositionOverflow { position: u64, block_rows: usize },
    /// The block's forward would overrun the context.
    ///
    /// The position is **the model's real position, not the generated count**:
    /// a prefix reused from the cache leaves the position well ahead of the
    /// count, so the bound is taken on `position + block_rows`, not on
    /// `count + block_rows`. A refused block has no `Rewind` because it never
    /// ran.
    DoesNotFitContext {
        position: u64,
        block_rows: usize,
        context_size: usize,
        end: u64,
    },
}

impl fmt::Display for BlockError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PositionOverflow {
                position,
                block_rows,
            } => write!(
                formatter,
                "position {position} + block_rows {block_rows} overflows u64"
            ),
            Self::DoesNotFitContext {
                position,
                block_rows,
                context_size,
                end,
            } => write!(
                formatter,
                "block does not fit context: end {end} > context_size {context_size} \
                 (position {position}, block_rows {block_rows})"
            ),
        }
    }
}

impl std::error::Error for BlockError {}

/// Refuse a block before it starts if it cannot fit the context.
///
/// Called **before** the block's forward runs, so the rejection never reaches
/// the device: no kernel dispatched, no buffer written, no ring touched. The
/// drafter's context is held by [`crate::policy::Enabler`] until this check
/// passes, and only then does the round move on to `decide`.
///
/// `position` is the model's absolute position (NOT the generated count — a
/// prefix reused from the cache puts the position well ahead), `block_rows`
/// is the number of rows the block's forward would advance the target over,
/// and `context_size` is the model's full context length.
pub fn check_context_fit(
    position: u64,
    block_rows: usize,
    context_size: usize,
) -> Result<(), BlockError> {
    let end = position
        .checked_add(block_rows as u64)
        .ok_or(BlockError::PositionOverflow {
            position,
            block_rows,
        })?;
    if end > context_size as u64 {
        return Err(BlockError::DoesNotFitContext {
            position,
            block_rows,
            context_size,
            end,
        });
    }
    Ok(())
}

/// What one round contributes to the response.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Round {
    /// The tokens this round emits, in order.
    pub emitted: Vec<u32>,
    /// What the loop decided, which the engine's decode loop branches on.
    pub outcome: Outcome,
    /// How many proposals were accepted.
    pub accepted: usize,
}

impl Round {
    /// The tokens to push into the penalty history and the next round's input.
    ///
    /// This is the emitted list and nothing else. A rejected proposal is not in
    /// it, so counting it is not something a caller has to remember not to do,
    /// and the target's draw is in it, because it is a real emitted token.
    pub fn history(&self) -> &[u32] {
        &self.emitted
    }

    /// Whether this round needs no restore.
    pub fn is_whole(&self) -> bool {
        matches!(self.outcome, Outcome::Whole)
    }

    /// Whether this round produced nothing and the caller must fall back.
    pub fn is_fallback(&self) -> bool {
        matches!(self.outcome, Outcome::Fallback)
    }
}

/// Fold one verified block into a round.
///
/// This is the whole round. It does not touch a device, and it is where the
/// loop's one rule lives: what was emitted, and what the state has to be done
/// about, from the verification and the block's position.
/// `position` is where the block started and `block_rows` is how many rows its
/// forward advanced the target over.
pub fn round(verification: &Verification, position: u64, block_rows: usize) -> Round {
    Round {
        emitted: verification.emitted.clone(),
        outcome: decide(verification, position, block_rows),
        accepted: verification.accepted,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sampling::verify_match::{verify_match, RowDraw, StopIds};
    use std::collections::BTreeSet;

    /// This checkpoint's block: eight rows, so seven proposals and one bonus.
    const BLOCK_ROWS: usize = 8;

    fn stops(ids: &[u32]) -> BTreeSet<u32> {
        ids.iter().copied().collect()
    }

    /// A block whose first `accepted` proposals match and whose next draw does not.
    fn mismatch_at(accepted: usize) -> Verification {
        let stop = stops(&[]);
        let proposals: Vec<u32> = (0..BLOCK_ROWS as u32 - 1).collect();
        let mut draws: Vec<RowDraw> = (0..accepted as u32).map(RowDraw::argmax).collect();
        draws.push(RowDraw::argmax(900));
        while draws.len() <= proposals.len() {
            draws.push(RowDraw::argmax(0));
        }
        verify_match(
            &proposals,
            &draws,
            StopIds::new(&stop),
            #[cfg(feature = "acceptance")]
            None,
        )
    }

    #[test]
    fn a_block_rejected_at_position_zero_rewinds_one_row() {
        let verification = mismatch_at(0);
        assert_eq!(verification.accepted, 0);
        assert_eq!(verification.emitted, vec![900], "the target's own draw");

        let Outcome::Rewind(rewind) = decide(&verification, 100, BLOCK_ROWS) else {
            panic!("the target advanced eight rows and emitted one");
        };
        assert_eq!(
            rewind.replay_rows(),
            1,
            "the anchor row is the one that was emitted, so one row is replayed"
        );
        assert_eq!(rewind.position, 100);
    }

    #[test]
    fn a_block_rejected_at_position_three_rewinds_and_replays() {
        let verification = mismatch_at(3);
        assert_eq!(verification.accepted, 3);

        let Outcome::Rewind(rewind) = decide(&verification, 100, BLOCK_ROWS) else {
            panic!("a partly accepted block rewinds");
        };
        assert_eq!(rewind.accepted, 3);
        assert_eq!(
            rewind.replay_rows(),
            4,
            "the anchor and the three accepted proposals"
        );
    }

    #[test]
    fn a_block_rejected_on_its_last_proposal_still_rewinds() {
        let verification = mismatch_at(BLOCK_ROWS - 2);
        assert_eq!(verification.accepted, BLOCK_ROWS - 2);
        let Outcome::Rewind(rewind) = decide(&verification, 100, BLOCK_ROWS) else {
            panic!("seven rows were emitted and the block advanced eight");
        };
        assert_eq!(rewind.replay_rows(), BLOCK_ROWS - 1);
    }

    #[test]
    fn a_fully_accepted_block_needs_no_restore() {
        let stop = stops(&[]);
        let proposals: Vec<u32> = (0..BLOCK_ROWS as u32 - 1).collect();
        let mut draws: Vec<RowDraw> = proposals.iter().map(|t| RowDraw::argmax(*t)).collect();
        draws.push(RowDraw::argmax(77));
        let verification = verify_match(
            &proposals,
            &draws,
            StopIds::new(&stop),
            #[cfg(feature = "acceptance")]
            None,
        );

        assert_eq!(verification.emitted.len(), BLOCK_ROWS);
        assert_eq!(
            decide(&verification, 100, BLOCK_ROWS),
            Outcome::Whole,
            "every row the target advanced was emitted"
        );
    }

    #[test]
    fn a_stop_truncated_block_rewinds_when_it_ended_early() {
        let stop = stops(&[99]);
        let proposals: Vec<u32> = (0..BLOCK_ROWS as u32 - 1).collect();
        let draws = vec![
            RowDraw::argmax(0),
            RowDraw::argmax(1),
            RowDraw::argmax(2),
            RowDraw::argmax(99),
        ];
        let verification = verify_match(
            &proposals,
            &draws,
            StopIds::new(&stop),
            #[cfg(feature = "acceptance")]
            None,
        );
        assert_eq!(verification.emitted, vec![0, 1, 2, 99]);

        let Outcome::Rewind(rewind) = decide(&verification, 100, BLOCK_ROWS) else {
            panic!("four tokens were emitted and the block advanced eight");
        };
        assert_eq!(
            rewind.accepted, 3,
            "three proposals held before the stop token ended the block"
        );
    }

    #[test]
    fn an_empty_block_falls_back_rather_than_rewinding() {
        let stop = stops(&[]);
        let verification = verify_match(
            &[],
            &[],
            StopIds::new(&stop),
            #[cfg(feature = "acceptance")]
            None,
        );
        assert_eq!(decide(&verification, 100, BLOCK_ROWS), Outcome::Fallback);
    }

    #[test]
    fn a_block_with_nothing_to_replay_falls_back() {
        let stop = stops(&[]);
        // A draw is missing before the first proposal, so nothing was emitted.
        let verification = verify_match(
            &[1, 2],
            &[],
            StopIds::new(&stop),
            #[cfg(feature = "acceptance")]
            None,
        );
        assert!(verification.is_empty());
        assert_eq!(decide(&verification, 100, BLOCK_ROWS), Outcome::Fallback);
    }

    #[test]
    fn the_round_history_never_carries_a_rejected_proposal() {
        let verification = mismatch_at(2);
        let round = round(&verification, 100, BLOCK_ROWS);

        assert_eq!(round.accepted, 2);
        assert_eq!(round.history(), &[0, 1, 900]);
        assert!(
            !round.history().contains(&2),
            "the rejected proposal is not in the history a caller pushes"
        );
        assert!(
            round.history().contains(&900),
            "the drawn token is a real emitted token"
        );
    }

    #[test]
    fn the_same_block_verified_twice_produces_the_same_round() {
        let verification = mismatch_at(3);
        let first = round(&verification, 55, BLOCK_ROWS);
        let second = round(&verification, 55, BLOCK_ROWS);
        assert_eq!(first, second);
        assert_eq!(first.outcome, second.outcome);
    }

    #[test]
    fn a_rewind_returns_to_the_blocks_own_position() {
        let verification = mismatch_at(3);
        let Outcome::Rewind(rewind) = decide(&verification, 4096, BLOCK_ROWS) else {
            panic!("a partly accepted block rewinds");
        };
        assert_eq!(
            rewind.position, 4096,
            "rows are addressed absolutely, so a lower position stops referencing the rows the block wrote past the cut"
        );
    }

    #[test]
    fn a_two_row_block_that_misses_rewinds_the_second_row() {
        // Two rows advanced, one token emitted. The second row's advance is past
        // the cut, so it has to be replayed over the captured state even though
        // only one token came out.
        let stop = stops(&[]);
        let verification = verify_match(
            &[7],
            &[RowDraw::argmax(8), RowDraw::argmax(9)],
            StopIds::new(&stop),
            #[cfg(feature = "acceptance")]
            None,
        );
        assert_eq!(verification.emitted, vec![8], "a mismatch emits one token");
        assert_eq!(verification.accepted, 0);

        let Outcome::Rewind(rewind) = decide(&verification, 0, 2) else {
            panic!("the block advanced two rows and emitted one");
        };
        assert_eq!(rewind.replay_rows(), 1);
    }

    #[test]
    fn a_one_row_block_proposes_nothing_and_falls_back() {
        // One row is the anchor alone. There is no proposal and no bonus draw,
        // which is why the single-row degradation has to exist: progress cannot
        // come from a block of one.
        let stop = stops(&[]);
        let verification = verify_match(
            &[],
            &[],
            StopIds::new(&stop),
            #[cfg(feature = "acceptance")]
            None,
        );
        assert_eq!(
            verification.terminator,
            sampling::verify_match::Terminator::Empty
        );
        assert_eq!(decide(&verification, 0, 1), Outcome::Fallback);
    }

    // ====== T6 rollback contract tests ======
    //
    // The verify filter (`cargo test -p spec -p engine rollback`) is the
    // canonical handshake for the T6 contract. Each test below covers one
    // sentence in the spec T6 acceptance paragraph; together they pin the
    // CPU-only contract the GPU-side test (T10) measures against.
    //
    // **First red → then green.** A property added below that fails to
    // cover a real concern surfaces here first; the implementation that
    // turns it green lands in the same patch.

    /// The rollback plan carries the block's own position, not the
    /// emitted count. This is what keeps a reused prefix from rewriting
    /// already-cached rows.
    #[test]
    fn a_rollback_plan_carries_the_blocks_own_position_not_the_count() {
        let verification = mismatch_at(3);
        let Outcome::Rewind(rewind) = decide(&verification, 4096, BLOCK_ROWS) else {
            panic!("a partly accepted block rewinds");
        };
        assert_eq!(
            rewind.position, 4096,
            "the rollback address is the absolute position the block started at"
        );
    }

    /// A rollback replays exactly the anchor plus the accepted
    /// proposals. One more row than the accepted count; the anchor is the
    /// surviving first row, not a re-decoded one.
    #[test]
    fn a_rollback_replays_exactly_the_anchor_plus_the_accepted_proposals() {
        let verification = mismatch_at(3);
        let Outcome::Rewind(rewind) = decide(&verification, 100, BLOCK_ROWS) else {
            panic!("a partly accepted block rewinds");
        };
        assert_eq!(
            rewind.replay_rows(),
            verification.accepted + 1,
            "the anchor row is replayed plus one forward per accepted proposal"
        );
    }

    /// A block rejected in full (at position 0) replays just the
    /// anchor. The drafter's proposals are all discarded, but the
    /// anchor's row stays because the rejected token will draw to a
    /// real emitted one.
    #[test]
    fn a_block_rejected_in_full_rolls_back_to_the_anchor_only() {
        let verification = mismatch_at(0);
        let Outcome::Rewind(rewind) = decide(&verification, 0, BLOCK_ROWS) else {
            panic!("a fully rejected block rewinds");
        };
        assert_eq!(
            rewind.replay_rows(),
            1,
            "the rejected proposals are discarded; only the anchor replays"
        );
    }

    /// A block rejected at row 3 (after three accepted proposals)
    /// replays four rows: the anchor plus three accepted.
    #[test]
    fn a_block_rejected_at_three_rolls_back_four_rows() {
        let verification = mismatch_at(3);
        let Outcome::Rewind(rewind) = decide(&verification, 0, BLOCK_ROWS) else {
            panic!("a partly accepted block rewinds");
        };
        assert_eq!(rewind.replay_rows(), 4);
    }

    /// A block whose anchor + size would overrun the context is
    /// refused before the forward starts. The drafter's context is
    /// held untouched — no kernel is dispatched.
    #[test]
    fn a_block_that_does_not_fit_the_context_is_refused_before_it_starts() {
        let context_size = 4096usize;
        let block_rows = BLOCK_ROWS;
        let err = check_context_fit(
            (context_size - block_rows + 1) as u64,
            block_rows,
            context_size,
        )
        .unwrap_err();
        assert_eq!(
            err,
            BlockError::DoesNotFitContext {
                position: (context_size - block_rows + 1) as u64,
                block_rows,
                context_size,
                end: (context_size + 1) as u64,
            },
            "the refusal names position, block_rows, context_size and end"
        );
    }

    /// A block that fits the context passes the gate. The check is
    /// before the device call, so a passing check is what allows the
    /// round to move to `decide`.
    #[test]
    fn a_block_that_fits_the_context_passes_the_gate() {
        let result = check_context_fit(100, BLOCK_ROWS, 4096);
        assert_eq!(result, Ok(()));
    }

    /// `position + block_rows` overflowing u64 is reported, not
    /// panicking. The position is u64 and block_rows is usize (u32 on
    /// 32-bit, u64 on 64-bit), so on a 64-bit host a malicious
    /// `block_rows = usize::MAX` would overflow.
    #[test]
    fn a_block_with_overflowing_position_is_refused_not_panicked() {
        let err = check_context_fit(u64::MAX - 1, usize::MAX, 4096).unwrap_err();
        assert!(
            matches!(err, BlockError::PositionOverflow { .. }),
            "an overflow refusal names the offending numbers: {err}"
        );
    }

    /// A disabled enabler never speculates. The feature is dark by
    /// default, and the disabled path is the one the common
    /// non-speculative engine takes.
    #[test]
    fn a_disabled_enabler_never_speculates_or_records() {
        use crate::policy::{Decision, Enablement, Enabler, Policy, Sample};
        let mut enabler = Enabler::new(Policy::default(), Enablement::Disabled);
        assert!(!enabler.is_enabled(), "disabled enabler is not enabled");
        assert!(
            !enabler.can_speculate(100.0),
            "disabled enabler refuses to speculate even on a great baseline"
        );
        // Disabled records nothing: an `observe` call must not change the
        // sample count, otherwise the disabled path would still allocate
        // buffers under the gate.
        enabler
            .observe(
                100.0,
                Some(0),
                Some(Sample {
                    speculative: 5.0,
                    tokens: 4,
                }),
            )
            .expect("disabled observe is infallible");
        assert_eq!(enabler.samples().len(), 0);
        assert_eq!(enabler.decision(), Decision::Off);
    }

    /// The default policy ships with a zero-byte drafter budget, so a
    /// default-constructed engine cannot enable a drafter without the
    /// caller explicitly granting the bytes.
    #[test]
    fn a_default_policy_does_not_grant_a_drafter_memory_budget() {
        use crate::policy::Policy;
        assert_eq!(
            Policy::default().memory_budget_bytes,
            0,
            "the default policy grants zero bytes; enabling requires an explicit budget"
        );
    }
}
