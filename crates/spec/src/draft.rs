//! The compact result one drafter block produces.
//!
//! This is the whole readback. It is a token id, up to `block_size - 1` more
//! token ids, and the counts the loop branches on. Nothing here is vocabulary
//! sized, and that is the point: the drafter scores a 248,320-wide table on the
//! device and what crosses back is seven integers.

use std::fmt;

/// Why a block could not be formed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DraftError {
    /// The configuration leaves the block no row to produce.
    EmptyBlock { block_size: usize },
    /// A proposed token id is outside the vocabulary.
    TokenOutOfRange {
        /// The offending token.
        token: u32,
        /// The vocabulary it must fit in.
        vocab_size: usize,
    },
    /// The anchor is outside the vocabulary.
    AnchorOutOfRange { anchor: u32, vocab_size: usize },
    /// The block would carry more proposals than it can hold.
    TooManyProposals {
        /// How many were offered.
        offered: usize,
        /// How many the block can hold.
        capacity: usize,
    },
    /// The walk could not run over the scores it was handed.
    MalformedWalk(String),
}

impl fmt::Display for DraftError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyBlock { block_size } => {
                write!(
                    formatter,
                    "a block size of {block_size} leaves no row to propose"
                )
            }
            Self::TokenOutOfRange { token, vocab_size } => write!(
                formatter,
                "proposal {token} is outside a vocabulary of {vocab_size}"
            ),
            Self::AnchorOutOfRange { anchor, vocab_size } => write!(
                formatter,
                "anchor {anchor} is outside a vocabulary of {vocab_size}"
            ),
            Self::TooManyProposals { offered, capacity } => write!(
                formatter,
                "{offered} proposals were offered to a block that holds {capacity}"
            ),
            Self::MalformedWalk(reason) => {
                write!(formatter, "the walk could not run: {reason}")
            }
        }
    }
}

impl std::error::Error for DraftError {}

impl From<dflash2::selector::SelectorError> for DraftError {
    fn from(error: dflash2::selector::SelectorError) -> Self {
        // A walk that cannot run at all is a malformed block, and the caller
        // needs the selector's own numbers to see why. The reason is carried
        // rather than flattened so nothing is lost in the translation.
        Self::MalformedWalk(error.to_string())
    }
}

/// One block's compact proposal.
///
/// The anchor is the token the block starts from and is always present. The
/// proposals follow it in order. Together they are the target's verify input:
/// the anchor first, then the proposals, which is the sequence
/// [`BlockProposal::verify_input`] is what exists to guarantee.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlockProposal {
    anchor: u32,
    proposals: Vec<u32>,
    vocab_size: usize,
}

impl BlockProposal {
    /// Build a block, refusing what could not have come off a device.
    pub fn new(
        anchor: u32,
        proposals: Vec<u32>,
        vocab_size: usize,
        block_size: usize,
    ) -> Result<Self, DraftError> {
        if block_size == 0 {
            return Err(DraftError::EmptyBlock { block_size });
        }
        if anchor as usize >= vocab_size {
            return Err(DraftError::AnchorOutOfRange { anchor, vocab_size });
        }
        let capacity = block_size.saturating_sub(1);
        if proposals.len() > capacity {
            return Err(DraftError::TooManyProposals {
                offered: proposals.len(),
                capacity,
            });
        }
        for token in &proposals {
            if *token as usize >= vocab_size {
                return Err(DraftError::TokenOutOfRange {
                    token: *token,
                    vocab_size,
                });
            }
        }
        Ok(Self {
            anchor,
            proposals,
            vocab_size,
        })
    }

    /// The token the block starts from.
    pub fn anchor(&self) -> u32 {
        self.anchor
    }

    /// The proposed tokens, in order.
    pub fn proposals(&self) -> &[u32] {
        &self.proposals
    }

    /// How many rows the target verifies for this block: the anchor plus the
    /// proposals.
    pub fn verify_rows(&self) -> usize {
        self.proposals.len() + 1
    }

    /// The sequence the target verifies, in order.
    ///
    /// The anchor comes first and the proposals follow in walk order. The order
    /// is the point: the target scores a block as one forward, and row `i` of
    /// that block has to be the token the block proposed at position `i`.
    pub fn verify_input(&self) -> Vec<u32> {
        let mut rows = Vec::with_capacity(self.verify_rows());
        rows.push(self.anchor);
        rows.extend_from_slice(&self.proposals);
        rows
    }

    /// The vocabulary this block's ids index into.
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }
}

/// A block the loop either accepts or drops.
///
/// `None` is a dropped block, not an empty one. A block with no proposals still
/// has its anchor, and dropping it is a decision the walk's floor made.
#[derive(Debug, Clone, PartialEq)]
pub enum DraftBlock {
    /// The block proposes at least the configured minimum.
    Proposed(BlockProposal),
    /// The block was dropped, and the loop falls back to ordinary decode.
    Discarded {
        /// Why it was dropped, for the policy's counters.
        reason: DiscardReason,
    },
}

/// Why a block was dropped.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DiscardReason {
    /// The walk's confidence fell below the gate before the minimum was met.
    BelowConfidence {
        /// The confidence the walk ended on.
        observed: f32,
        /// The threshold it had to clear.
        threshold: f32,
    },
    /// The walk ran out of positions before the minimum was met.
    TooShort {
        /// How many proposals the walk produced.
        proposed: usize,
        /// How many the block needed.
        minimum: usize,
    },
}

impl DiscardReason {
    /// Whether this drop was the confidence gate rather than an exhausted walk.
    pub fn is_confidence(&self) -> bool {
        matches!(self, Self::BelowConfidence { .. })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_block_is_its_anchor_then_its_proposals_in_order() {
        let block =
            BlockProposal::new(7, vec![11, 12, 13], 1000, 8).expect("within the vocabulary");
        assert_eq!(block.verify_input(), vec![7, 11, 12, 13]);
        assert_eq!(block.verify_rows(), 4);
    }

    #[test]
    fn a_block_holds_at_most_block_size_minus_one_proposals() {
        let block = BlockProposal::new(0, vec![1, 2, 3], 100, 4).expect("three fits four");
        assert_eq!(block.verify_rows(), 4);

        let error = BlockProposal::new(0, vec![1, 2, 3, 4], 100, 4)
            .expect_err("four does not fit a block of four rows");
        assert_eq!(
            error,
            DraftError::TooManyProposals {
                offered: 4,
                capacity: 3
            }
        );
    }

    #[test]
    fn a_block_of_one_row_is_the_anchor_alone() {
        let block = BlockProposal::new(5, Vec::new(), 100, 1).expect("a block of one");
        assert_eq!(block.verify_input(), vec![5]);
        assert_eq!(block.verify_rows(), 1);
    }

    #[test]
    fn a_token_outside_the_vocabulary_is_refused_by_name() {
        assert_eq!(
            BlockProposal::new(0, vec![1, 999], 100, 4).expect_err("999 is past 100"),
            DraftError::TokenOutOfRange {
                token: 999,
                vocab_size: 100
            }
        );
        assert_eq!(
            BlockProposal::new(999, vec![1], 100, 4).expect_err("the anchor is checked too"),
            DraftError::AnchorOutOfRange {
                anchor: 999,
                vocab_size: 100
            }
        );
    }

    #[test]
    fn a_zero_block_size_is_refused() {
        assert_eq!(
            BlockProposal::new(0, Vec::new(), 100, 0).expect_err("no rows"),
            DraftError::EmptyBlock { block_size: 0 }
        );
    }

    #[test]
    fn a_discarded_block_carries_no_proposals_at_all() {
        // The distinction that keeps a failed round from looking productive: a
        // discarded block is not a block with fewer rows.
        let discarded = DraftBlock::Discarded {
            reason: DiscardReason::TooShort {
                proposed: 2,
                minimum: 4,
            },
        };
        let DraftBlock::Discarded { reason } = discarded else {
            panic!("a discarded block must not be a proposal");
        };
        assert!(!reason.is_confidence());
        assert!(matches!(
            reason,
            DiscardReason::TooShort {
                proposed: 2,
                minimum: 4
            }
        ));
    }

    #[test]
    fn a_confidence_drop_is_distinguishable_from_a_short_walk() {
        // The policy counts these differently: one means the gate is closing,
        // the other means the block size is too small for the minimum.
        let confidence = DiscardReason::BelowConfidence {
            observed: 0.2,
            threshold: 0.5,
        };
        let short = DiscardReason::TooShort {
            proposed: 1,
            minimum: 3,
        };
        assert!(confidence.is_confidence());
        assert!(!short.is_confidence());
        assert_ne!(confidence, short);
    }
}
