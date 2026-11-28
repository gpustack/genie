//! The selector's outcome as the block loop sees it.
//!
//! The drafter's `selector` module owns the walk and the confidence gate; this
//! module owns the translation into what the loop branches on. Keeping them
//! apart means the arithmetic has one home and the loop has one shape to match
//! on, and neither has to know about the other.

use dflash2::selector::{Selection, Walk};

use crate::draft::{BlockProposal, DiscardReason, DraftBlock, DraftError};

/// The loop's view of one selector outcome.
///
/// This is the compact result: ids and counts. It is what a readback produces
/// and what the policy's acceptance counters read.
#[derive(Debug, Clone, PartialEq)]
pub struct Proposal {
    /// The block, proposed or dropped.
    pub block: DraftBlock,
    /// How many proposals the walk produced before the minimum was applied.
    pub walked: usize,
    /// The smallest confidence the walk saw.
    pub weakest_confidence: f32,
}

impl Proposal {
    /// The block's proposed tokens, or an empty slice when it was dropped.
    pub fn tokens(&self) -> &[u32] {
        match &self.block {
            DraftBlock::Proposed(block) => block.proposals(),
            DraftBlock::Discarded { .. } => &[],
        }
    }

    /// Whether the block survived.
    pub fn is_proposed(&self) -> bool {
        matches!(self.block, DraftBlock::Proposed(_))
    }
}

/// Turn one walk result into the loop's view.
///
/// `block_size` and `vocab_size` come from the drafter's own configuration, and
/// `threshold` is the gate's setting. `minimum` is the floor below which a
/// block is dropped whole rather than shortened.
pub fn from_selection(
    selection: &Selection,
    anchor: u32,
    block_size: usize,
    vocab_size: usize,
    minimum: usize,
    threshold: Option<f32>,
) -> Result<Proposal, DraftError> {
    let walked = selection.proposals.len();
    if walked < minimum {
        let reason = match threshold {
            // The gate stopped the walk, so the block ended for confidence
            // rather than for running out of positions. Only a gate that was
            // actually armed can be the reason, which is why this is a function
            // of `threshold` being present rather than of a flag the walk sets.
            Some(value) => DiscardReason::BelowConfidence {
                observed: selection.weakest_confidence,
                threshold: value,
            },
            None => DiscardReason::TooShort {
                proposed: walked,
                minimum,
            },
        };
        return Ok(Proposal {
            block: DraftBlock::Discarded { reason },
            walked,
            weakest_confidence: selection.weakest_confidence,
        });
    }
    let block = BlockProposal::new(anchor, selection.proposals.clone(), vocab_size, block_size)?;
    Ok(Proposal {
        block: DraftBlock::Proposed(block),
        walked,
        weakest_confidence: selection.weakest_confidence,
    })
}

/// Run a walk over already-scored candidates and return the loop's view.
///
/// This is the single entry point the block loop uses. It takes the compact
/// per-position scores the device produced and returns ids and counts; it never
/// sees a logits row or a hidden row, so there is nothing for it to move to the
/// host by accident.
pub fn propose(
    walk: &Walk,
    anchor: u32,
    positions: &[dflash2::selector::PositionCandidates],
    block_size: usize,
    vocab_size: usize,
    minimum: usize,
    threshold: Option<f32>,
) -> Result<Proposal, DraftError> {
    let selection = walk.run(anchor, positions)?;
    from_selection(
        &selection, anchor, block_size, vocab_size, minimum, threshold,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use dflash2::selector::{ConfidenceGate, PositionCandidates, SelectorGeometry};

    fn geometry() -> SelectorGeometry {
        SelectorGeometry {
            positions: 4,
            candidates: 3,
            rank: 2,
            vocab_size: 100,
        }
    }

    fn flat(ids: &[u32]) -> PositionCandidates {
        PositionCandidates {
            ids: ids.to_vec(),
            unary: vec![0.0; ids.len()],
            pairs: vec![0.0; ids.len() * ids.len()],
        }
    }

    #[test]
    fn a_walk_over_the_floor_becomes_a_proposed_block() {
        let walk = Walk::ungated(geometry(), 1).expect("the floor fits");
        let positions: Vec<PositionCandidates> = (0..4)
            .map(|index| flat(&[10 + index as u32, 11, 12]))
            .collect();
        let proposal =
            propose(&walk, 99, &positions, 8, 1000, 1, None).expect("the rows are well formed");
        assert!(proposal.is_proposed());
        assert_eq!(proposal.tokens(), &[10, 11, 12, 13]);
        assert_eq!(proposal.walked, 4);
    }

    #[test]
    fn a_walk_under_the_floor_is_dropped_whole() {
        let walk = Walk::ungated(geometry(), 3).expect("the floor fits");
        let positions: Vec<PositionCandidates> = (0..4)
            .map(|index| flat(&[10 + index as u32, 11, 12]))
            .collect();
        // A floor of five cannot be met by a four-position walk.
        let proposal = propose(&walk, 99, &positions, 8, 1000, 5, None)
            .expect("the floor cannot be filled but that is not an error");
        assert!(!proposal.is_proposed());
        assert!(
            proposal.tokens().is_empty(),
            "a dropped block carries no tokens rather than partial ones"
        );
        assert!(matches!(
            proposal.block,
            DraftBlock::Discarded {
                reason: DiscardReason::TooShort { .. }
            }
        ));
    }

    #[test]
    fn a_confidence_stop_is_reported_as_confidence_not_as_a_short_walk() {
        // A gate that stops at the first position, against a floor the block
        // could otherwise have met. The policy counts the two differently, so
        // mistaking one for the other would misreport the acceptance rate.
        let walk =
            Walk::gated(geometry(), 1, ConfidenceGate::stopping_at(0.5)).expect("the gate fits");
        let positions: Vec<PositionCandidates> = (0..4)
            .map(|index| flat(&[10 + index as u32, 11, 12]))
            .collect();
        let proposal = propose(&walk, 99, &positions, 8, 1000, 3, Some(0.5)).expect("well formed");
        assert!(!proposal.is_proposed());
        match proposal.block {
            DraftBlock::Discarded { reason } => {
                assert!(reason.is_confidence(), "got {reason:?}");
                assert_eq!(
                    reason,
                    DiscardReason::BelowConfidence {
                        observed: proposal.weakest_confidence,
                        threshold: 0.5,
                    }
                );
            }
            DraftBlock::Proposed(_) => panic!("the floor was not met"),
        }
    }

    #[test]
    fn the_gate_never_moves_a_token_the_loop_can_see() {
        // Both runs produce the same ids; the gate can only change how many
        // survive, which is what the two proposal lists show.
        let positions: Vec<PositionCandidates> = (0..4)
            .map(|index| {
                let mut row = flat(&[10 + index as u32, 11, 12]);
                row.unary = vec![5.0, 0.0, 0.0];
                row
            })
            .collect();
        let ungated = Walk::ungated(geometry(), 1).expect("the floor fits");
        let gated = Walk::gated(geometry(), 1, ConfidenceGate::stopping_at(0.0))
            .expect("a zero threshold never fires");

        let with = propose(&gated, 99, &positions, 8, 1000, 1, Some(0.0)).expect("well formed");
        let without = propose(&ungated, 99, &positions, 8, 1000, 1, None).expect("well formed");
        assert_eq!(with.tokens(), without.tokens());
        assert_eq!(with.walked, without.walked);
    }

    #[test]
    fn a_block_that_names_a_token_outside_the_vocabulary_is_refused() {
        let walk = Walk::ungated(geometry(), 1).expect("the floor fits");
        // Candidate index 2 carries id 12, and it is made the winner so the
        // walk actually chooses it: a tie would resolve to index 0 and this test
        // would pass without ever proposing an out-of-range token.
        let mut row = flat(&[10, 11, 12]);
        row.unary = vec![0.0, 0.0, 5.0];
        let positions = vec![row; 4];
        // Vocabulary 11, and an anchor that is inside it so the proposal is what
        // fails. An anchor outside the vocabulary would be refused first, and
        // that ordering is itself deliberate.
        let error = propose(&walk, 5, &positions, 8, 11, 1, None)
            .expect_err("12 is outside a vocabulary of 11");
        assert_eq!(
            error,
            DraftError::TokenOutOfRange {
                token: 12,
                vocab_size: 11
            }
        );
        // The anchor is checked before the proposals and reports its own error.
        // The walk validates the anchor against the drafter's own vocabulary
        // first, and 99 is inside that one, so it is the block's narrower
        // vocabulary of 11 that refuses it here.
        let error = propose(&walk, 99, &positions, 8, 11, 1, None)
            .expect_err("the anchor 99 is outside the block's vocabulary of 11");
        assert_eq!(
            error,
            DraftError::AnchorOutOfRange {
                anchor: 99,
                vocab_size: 11
            }
        );
    }
}
