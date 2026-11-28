//! Draw-and-match verification of a drafted block.
//!
//! # Why this is a decision and not a distribution
//!
//! The drafter proposes by a deterministic greedy walk, so there is no
//! probability ratio to compare against: a proposal is either the token the
//! target's own sampling chain would have drawn, or it is not. That makes
//! verification a comparison, and it makes the mismatch case free. The token the
//! target drew **is** the token to emit, so no correction distribution is
//! consulted — there is none, and inventing one would change the emitted
//! distribution away from the target's own.
//!
//! # What crosses the device boundary
//!
//! One token id per block row, and nothing else. The logits stay on the device:
//! a block is eight rows over a 248,320-entry vocabulary, so reading them back
//! would make verification cost the vocabulary rather than the block. Every
//! transform the target would apply — penalties, temperature, the rank filters,
//! the minimum-p floor, the grammar — is applied on the device by
//! [`crate::Sampler`] before the draw arrives here. This module therefore cannot
//! change the emitted distribution, only decide what to do with the draws it is
//! given.
//!
//! # The history a rejection leaves behind
//!
//! A rejected proposal reaches neither the penalty counts nor the repetition
//! counts nor the next round's input, because it was never emitted. The drawn
//! token is counted instead, because it is a real emitted token. The returned
//! [`Verification::emitted`] is therefore exactly the sequence a caller pushes
//! into its history: pushing anything else would penalise a token the user never
//! saw.

use std::fmt;

/// One block row's draw, as the target's own chain produced it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RowDraw {
    /// The token the target drew for this row.
    pub token: u32,
    /// Whether this draw was the row's argmax rather than a sample.
    ///
    /// This is recorded rather than recomputed so a caller can tell a greedy run
    /// from a seeded one in its own accounting without re-deriving the mode.
    pub greedy: bool,
}

impl RowDraw {
    /// A draw from a greedy row.
    pub fn argmax(token: u32) -> Self {
        Self {
            token,
            greedy: true,
        }
    }

    /// A draw from a sampled row.
    pub fn sampled(token: u32) -> Self {
        Self {
            token,
            greedy: false,
        }
    }
}

/// What ended the block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Terminator {
    /// Every proposal was accepted and one bonus token followed it.
    ///
    /// The bonus is drawn from the final row's own distribution, so it is the
    /// token the target would have produced next had the block not ended. There
    /// is exactly one, and it is not a proposal.
    Bonus,
    /// A row's draw differed from the proposal at that position.
    ///
    /// The drawn token is emitted and the block ends: every later proposal is
    /// conditioned on a row the target did not produce, so none of them is
    /// checkable.
    Mismatch {
        /// The position the mismatch happened at.
        position: usize,
        /// The proposal that was rejected.
        proposed: u32,
        /// The draw that is emitted instead.
        drawn: u32,
    },
    /// A stop token was drawn, which ends the block at once.
    Stop {
        /// The position the stop token was drawn at.
        position: usize,
        /// The stop token, which is emitted.
        token: u32,
    },
    /// Acceptance asked for this position to be rejected.
    ///
    /// **Acceptance only, and only under the `acceptance` feature.** Kept apart
    /// from [`Terminator::Mismatch`] on purpose: a natural mismatch says the
    /// target disagreed, while a forced one says the test asked. A test that
    /// conflated them could pass on a run where the injection never arrived and
    /// the target happened to disagree anyway.
    #[cfg(feature = "acceptance")]
    Forced {
        /// The position the rejection was asked for.
        position: usize,
        /// The proposal that was rejected.
        proposed: u32,
        /// The draw that is emitted instead.
        drawn: u32,
    },
    /// The block proposed nothing, so there was nothing to verify.
    ///
    /// This is distinct from a block that was verified and produced nothing: a
    /// caller that sees it must fall back rather than treat a round with no
    /// proposals as a productive round.
    Empty,
    /// Fewer draws arrived than the block has rows, so verification stopped
    /// where the draws ran out.
    ///
    /// This is not a mismatch. A mismatch says the target disagreed with a
    /// proposal; this says the block could not be checked that far, which is a
    /// caller that ran out of work rather than a target that disagreed.
    Incomplete {
        /// The position the draws stopped at.
        position: usize,
        /// How many draws the block needed: one per proposal plus the bonus.
        wanted: usize,
    },
}

impl fmt::Display for Terminator {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Bonus => write!(formatter, "every proposal was accepted"),
            // Acceptance asked for this one; the wording says so, so a failure
            // message cannot be read as the target having disagreed.
            #[cfg(feature = "acceptance")]
            Self::Forced {
                position,
                proposed,
                drawn,
            } => write!(
                formatter,
                "position {position} was forced to reject: it drew {drawn} where \
                 it was proposed {proposed}"
            ),
            Self::Mismatch {
                position,
                proposed,
                drawn,
            } => write!(
                formatter,
                "position {position} drew {drawn} where it was proposed {proposed}"
            ),
            Self::Stop { position, token } => {
                write!(formatter, "position {position} drew the stop token {token}")
            }
            Self::Empty => write!(formatter, "the block proposed nothing"),
            Self::Incomplete { position, wanted } => write!(
                formatter,
                "the draws ran out at position {position}; the block needed {wanted}"
            ),
        }
    }
}

/// What one block's verification produced.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Verification {
    /// The tokens to emit, in order.
    ///
    /// This is the whole history a caller records: accepted proposals, then
    /// either the mismatching draw, the stop token, or the single bonus. A
    /// rejected proposal is absent from it by construction.
    pub emitted: Vec<u32>,
    /// How many proposals were accepted before the block ended.
    pub accepted: usize,
    /// What ended the block.
    pub terminator: Terminator,
}

impl Verification {
    /// Whether the block ended because a draw disagreed with its proposal.
    pub fn is_mismatched(&self) -> bool {
        matches!(self.terminator, Terminator::Mismatch { .. })
    }

    /// Whether every proposal was accepted.
    pub fn is_fully_accepted(&self) -> bool {
        matches!(self.terminator, Terminator::Bonus)
    }

    /// How many tokens the block contributes to the response.
    pub fn len(&self) -> usize {
        self.emitted.len()
    }

    /// Whether the block emitted nothing.
    pub fn is_empty(&self) -> bool {
        self.emitted.is_empty()
    }
}

/// The stop ids a request runs with.
///
/// This is a borrowed set rather than a value so the caller keeps one source of
/// truth for it: a verification that decided whether a token stops from a copy
/// could disagree with the decode path's own answer for the same token.
#[derive(Debug, Clone, Copy)]
pub struct StopIds<'a> {
    ids: &'a std::collections::BTreeSet<u32>,
}

impl<'a> StopIds<'a> {
    /// The stop ids to end a block on.
    pub fn new(ids: &'a std::collections::BTreeSet<u32>) -> Self {
        Self { ids }
    }

    /// Whether a token ends the block.
    pub fn contains(&self, token: u32) -> bool {
        self.ids.contains(&token)
    }
}

/// Verify one block's proposals against the draws the target produced.
///
/// `proposals` is the drafter's or the prompt-lookup fallback's, in order, and
/// `draws` holds one [`RowDraw`] per **block row**: a block of eight rows
/// verifies seven proposals and keeps the eighth row's draw for the bonus, so
/// `draws` is one longer than `proposals`.
///
/// The mapping is `draws[i]` verifies `proposals[i]`. That is what makes the
/// bonus possible without a second pass: the final row's own distribution is
/// already in hand, and it is the distribution the next token would have come
/// from had the block not ended.
///
/// The walk is in order and stops at the first disagreement, so a draw past the
/// stop is never consulted: it was conditioned on a row the target did not
/// produce, and reading it would let a rejection's effect leak into the result.
///
/// # What a partial `draws` means
///
/// Fewer draws than positions is a caller that could not finish, not a
/// mismatch. The verifiable prefix is reported and the block ends there; naming
/// it a mismatch would emit a token nobody drew.
/// # Acceptance: a forced mismatch position
///
/// `forced_mismatch` names a position the walk must reject whether or not its
/// draw agreed with its proposal, so the rollback, rewind and replay can be
/// exercised at a chosen position instead of wherever the target happened to
/// disagree. It takes **the original mismatch branch**: the same `emitted.push`
/// and the same `accepted = position`, so the emitted sequence and the replay
/// input are exactly what a natural disagreement there would produce.
///
/// It changes no draw, no proposal and no emitted token: the proposal and the
/// draw at the position are the real ones, and the emitted token is the real
/// draw. It is decided first so an acceptance run cannot be short-circuited by
/// a natural disagreement at the same position.
///
/// The parameter does not exist unless the `acceptance` feature is on, so a
/// default build keeps this function's signature, its allocation and its
/// behaviour exactly as they were.
pub fn verify_match(
    proposals: &[u32],
    draws: &[RowDraw],
    stops: StopIds<'_>,
    #[cfg(feature = "acceptance")] forced_mismatch: Option<usize>,
) -> Verification {
    let count = proposals.len();
    if count == 0 {
        return Verification {
            emitted: Vec::new(),
            accepted: 0,
            terminator: Terminator::Empty,
        };
    }

    let mut emitted = Vec::with_capacity(count + 1);
    for (position, proposal) in proposals.iter().enumerate() {
        let Some(draw) = draws.get(position) else {
            // Out of draws. The prefix verified so far stands; no token is
            // invented for the position that could not be checked.
            return Verification {
                emitted,
                accepted: position,
                terminator: Terminator::Incomplete {
                    position,
                    wanted: count + 1,
                },
            };
        };
        let drawn = draw.token;
        if stops.contains(drawn) {
            // A stop token ends the block whether or not it was proposed: a
            // fallback can offer one and the drafter never does.
            emitted.push(drawn);
            return Verification {
                emitted,
                accepted: position,
                terminator: Terminator::Stop {
                    position,
                    token: drawn,
                },
            };
        }
        // One branch, two reasons, and one emit.
        #[cfg(feature = "acceptance")]
        let forced = forced_mismatch == Some(position);
        #[cfg(not(feature = "acceptance"))]
        let forced = false;
        if forced || drawn != *proposal {
            emitted.push(drawn);
            #[cfg(feature = "acceptance")]
            let terminator = if forced {
                Terminator::Forced {
                    position,
                    proposed: *proposal,
                    drawn,
                }
            } else {
                Terminator::Mismatch {
                    position,
                    proposed: *proposal,
                    drawn,
                }
            };
            #[cfg(not(feature = "acceptance"))]
            let terminator = Terminator::Mismatch {
                position,
                proposed: *proposal,
                drawn,
            };
            return Verification {
                emitted,
                accepted: position,
                terminator,
            };
        }
        emitted.push(*proposal);
    }

    // Every proposal held. The bonus comes from the final row's own draw, which
    // is the distribution the next token would have come from had the block not
    // ended. There is exactly one, and it is not a proposal.
    match draws.get(count) {
        Some(final_row) => {
            emitted.push(bonus_from(*final_row));
            Verification {
                emitted,
                accepted: count,
                terminator: Terminator::Bonus,
            }
        }
        None => Verification {
            emitted,
            accepted: count,
            terminator: Terminator::Incomplete {
                position: count,
                wanted: count + 1,
            },
        },
    }
}

/// The bonus token a fully accepted block draws from its final row.
///
/// This is its own function so the rule is named once: the bonus is the final
/// row's draw, unchanged, and it is never re-drawn or filtered.
pub fn bonus_from(final_row: RowDraw) -> u32 {
    final_row.token
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    /// A block verifies `proposals.len()` proposals and needs one more draw for
    /// the bonus, so a fixture builds the bonus draw explicitly rather than
    /// letting an off-by-one hide in the test data.
    fn draws_for(proposals: &[u32], mut tail: Vec<u32>) -> Vec<RowDraw> {
        tail.push(999);
        proposals
            .iter()
            .map(|token| RowDraw::argmax(*token))
            .chain(tail.into_iter().map(RowDraw::argmax))
            .collect()
    }

    fn set(ids: &[u32]) -> BTreeSet<u32> {
        ids.iter().copied().collect()
    }

    #[test]
    fn a_mismatch_emits_the_draw_and_not_the_proposal() {
        let stops = set(&[]);
        let proposals = [10, 11, 12, 13];
        let draws = draws_for(&[10, 11], vec![99, 12, 13]);
        let result = verify_match(
            &proposals,
            &draws,
            StopIds::new(&stops),
            #[cfg(feature = "acceptance")]
            None,
        );

        assert_eq!(result.emitted, vec![10, 11, 99]);
        assert_eq!(result.accepted, 2);
        assert_eq!(
            result.terminator,
            Terminator::Mismatch {
                position: 2,
                proposed: 12,
                drawn: 99
            }
        );
        assert!(
            !result.emitted.contains(&12),
            "the rejected proposal is never emitted"
        );
        assert!(
            !result.emitted.contains(&13),
            "a position after the rejection is never emitted"
        );
        assert!(result.is_mismatched());
        assert!(!result.is_fully_accepted());
    }

    #[test]
    fn a_full_acceptance_emits_exactly_one_bonus() {
        let stops = set(&[]);
        let proposals = [10, 11, 12];
        let draws = draws_for(&proposals, vec![77]);
        let result = verify_match(
            &proposals,
            &draws,
            StopIds::new(&stops),
            #[cfg(feature = "acceptance")]
            None,
        );

        assert_eq!(result.emitted, vec![10, 11, 12, 77]);
        assert_eq!(result.accepted, 3);
        assert_eq!(result.terminator, Terminator::Bonus);
        assert!(result.is_fully_accepted());
        assert_eq!(
            result.emitted.len(),
            proposals.len() + 1,
            "one bonus, not one per row"
        );
    }

    #[test]
    fn a_single_proposal_block_still_draws_one_bonus() {
        let stops = set(&[]);
        let draws = vec![RowDraw::argmax(5), RowDraw::argmax(6)];
        let result = verify_match(
            &[5],
            &draws,
            StopIds::new(&stops),
            #[cfg(feature = "acceptance")]
            None,
        );
        assert_eq!(result.emitted, vec![5, 6]);
        assert_eq!(result.accepted, 1);
        assert_eq!(result.terminator, Terminator::Bonus);
    }

    #[test]
    fn a_stop_token_truncates_the_block() {
        let stops = set(&[11]);
        let proposals = [10, 11, 12];
        let draws = draws_for(&[10], vec![11, 12]);
        let result = verify_match(
            &proposals,
            &draws,
            StopIds::new(&stops),
            #[cfg(feature = "acceptance")]
            None,
        );

        assert_eq!(result.emitted, vec![10, 11]);
        assert_eq!(result.accepted, 1);
        assert_eq!(
            result.terminator,
            Terminator::Stop {
                position: 1,
                token: 11
            }
        );
    }

    #[test]
    fn a_stop_token_ends_the_block_even_when_it_was_proposed() {
        // A prompt-lookup fallback can offer a token that stops; the drafter
        // never does. Either way the block ends there rather than continuing.
        let stops = set(&[11]);
        let draws = draws_for(&[10, 11], vec![12]);
        let result = verify_match(
            &[10, 11],
            &draws,
            StopIds::new(&stops),
            #[cfg(feature = "acceptance")]
            None,
        );

        assert_eq!(result.emitted, vec![10, 11]);
        assert_eq!(result.accepted, 1);
        assert_eq!(
            result.terminator,
            Terminator::Stop {
                position: 1,
                token: 11
            }
        );
    }

    #[test]
    fn a_stop_bonus_ends_the_block_after_every_proposal() {
        // The final row's own draw is a stop token. Every proposal held, so the
        // bonus is emitted and then the block is over.
        let stops = set(&[77]);
        let proposals = [10, 11];
        let draws = draws_for(&proposals, vec![77]);
        let result = verify_match(
            &proposals,
            &draws,
            StopIds::new(&stops),
            #[cfg(feature = "acceptance")]
            None,
        );

        assert_eq!(result.emitted, vec![10, 11, 77]);
        assert_eq!(result.accepted, 2);
        assert_eq!(result.terminator, Terminator::Bonus);
    }

    #[test]
    fn an_empty_block_produces_nothing_and_says_so() {
        let stops = set(&[]);
        let result = verify_match(
            &[],
            &[],
            StopIds::new(&stops),
            #[cfg(feature = "acceptance")]
            None,
        );
        assert!(result.is_empty());
        assert_eq!(result.terminator, Terminator::Empty);
        assert_eq!(result.accepted, 0);
    }

    #[test]
    fn a_draw_past_a_rejection_is_never_consulted() {
        // The last row's draw is a stop token, and the block already ended. It
        // must not become a truncating stop, because nothing after the rejection
        // is checkable.
        let stops = set(&[40]);
        let proposals = [10, 11, 12];
        let draws = vec![
            RowDraw::argmax(10),
            RowDraw::argmax(11),
            RowDraw::argmax(77),
            RowDraw::argmax(40),
        ];
        let result = verify_match(
            &proposals,
            &draws,
            StopIds::new(&stops),
            #[cfg(feature = "acceptance")]
            None,
        );
        assert_eq!(
            result.terminator,
            Terminator::Mismatch {
                position: 2,
                proposed: 12,
                drawn: 77
            }
        );
        assert!(!matches!(result.terminator, Terminator::Stop { .. }));
    }

    #[test]
    fn a_missing_draw_is_incomplete_and_invents_nothing() {
        let stops = set(&[]);
        let proposals = [10, 11, 12];
        let draws = vec![RowDraw::argmax(10)];
        let result = verify_match(
            &proposals,
            &draws,
            StopIds::new(&stops),
            #[cfg(feature = "acceptance")]
            None,
        );

        assert_eq!(result.emitted, vec![10]);
        assert_eq!(result.accepted, 1);
        assert_eq!(
            result.terminator,
            Terminator::Incomplete {
                position: 1,
                wanted: 4
            }
        );
        assert!(
            !result.is_mismatched(),
            "a block that ran out of draws did not disagree with the target"
        );
    }

    #[test]
    fn a_full_acceptance_with_no_final_row_draw_emits_no_bonus() {
        // Every proposal held but the bonus draw is absent. Emitting a bonus
        // nobody drew would be worse than emitting none.
        let stops = set(&[]);
        let proposals = [10, 11];
        let draws = vec![RowDraw::argmax(10), RowDraw::argmax(11)];
        let result = verify_match(
            &proposals,
            &draws,
            StopIds::new(&stops),
            #[cfg(feature = "acceptance")]
            None,
        );

        assert_eq!(result.emitted, vec![10, 11]);
        assert_eq!(
            result.terminator,
            Terminator::Incomplete {
                position: 2,
                wanted: 3
            }
        );
    }

    #[test]
    fn greedy_and_sampled_agree_when_the_greedy_draw_matches() {
        let stops = set(&[]);
        let proposals = [10, 11];
        let greedy = verify_match(
            &proposals,
            &[
                RowDraw::argmax(10),
                RowDraw::argmax(11),
                RowDraw::argmax(12),
            ],
            StopIds::new(&stops),
            #[cfg(feature = "acceptance")]
            None,
        );
        let sampled = verify_match(
            &proposals,
            &[
                RowDraw::sampled(10),
                RowDraw::sampled(11),
                RowDraw::sampled(12),
            ],
            StopIds::new(&stops),
            #[cfg(feature = "acceptance")]
            None,
        );
        assert_eq!(
            greedy.emitted, sampled.emitted,
            "the mode changes how a row is drawn, not what a match decides"
        );
        assert_eq!(greedy.terminator, sampled.terminator);
    }

    #[test]
    fn the_same_inputs_verify_the_same_way_twice() {
        let stops = set(&[50]);
        let proposals = [1, 2, 3];
        let draws = vec![
            RowDraw::sampled(1),
            RowDraw::sampled(2),
            RowDraw::sampled(3),
            RowDraw::sampled(50),
        ];
        let first = verify_match(
            &proposals,
            &draws,
            StopIds::new(&stops),
            #[cfg(feature = "acceptance")]
            None,
        );
        let second = verify_match(
            &proposals,
            &draws,
            StopIds::new(&stops),
            #[cfg(feature = "acceptance")]
            None,
        );
        assert_eq!(
            first, second,
            "the decision is a pure function of its inputs"
        );
    }

    #[test]
    fn the_emitted_sequence_is_exactly_what_a_caller_counts() {
        // A rejected proposal must reach neither the penalty counts nor the next
        // round's input, and the drawn token must be counted. The emitted list is
        // that sequence, so a caller that pushes it is correct by construction.
        let stops = set(&[7]);
        let proposals = [1, 2, 3];

        let mismatch = verify_match(
            &proposals,
            &[
                RowDraw::sampled(1),
                RowDraw::sampled(2),
                RowDraw::sampled(9),
                RowDraw::sampled(4),
            ],
            StopIds::new(&stops),
            #[cfg(feature = "acceptance")]
            None,
        );
        assert_eq!(mismatch.emitted, vec![1, 2, 9]);
        assert!(
            !mismatch.emitted.contains(&3),
            "the proposal is not counted"
        );

        let truncated = verify_match(
            &proposals,
            &[
                RowDraw::sampled(1),
                RowDraw::sampled(2),
                RowDraw::sampled(7),
                RowDraw::sampled(4),
            ],
            StopIds::new(&stops),
            #[cfg(feature = "acceptance")]
            None,
        );
        assert_eq!(truncated.emitted, vec![1, 2, 7]);
        assert!(!truncated.emitted.contains(&3));
    }

    #[test]
    fn a_rejected_proposal_would_change_the_next_row_and_does_not() {
        // The rejected proposal is 3. Had it been pushed into the history, the
        // next row's penalties would have seen it. It is absent from the emitted
        // list, so a caller pushing the list cannot have counted it.
        let stops = set(&[]);
        let proposals = [1, 2, 3, 4];
        let draws = vec![
            RowDraw::sampled(1),
            RowDraw::sampled(2),
            RowDraw::sampled(9),
            RowDraw::sampled(4),
        ];
        let result = verify_match(
            &proposals,
            &draws,
            StopIds::new(&stops),
            #[cfg(feature = "acceptance")]
            None,
        );
        let history: Vec<u32> = result.emitted.clone();
        assert!(!history.contains(&3));
        assert!(
            history.contains(&9),
            "the drawn token is a real emitted token"
        );
    }

    // The controls below are acceptance-only. They exist because a forced
    // rejection can fail quietly: a seam that stopped the draw loop instead of
    // reaching this verifier would still produce tokens, still produce a count,
    // and never once look wrong.
    #[cfg(feature = "acceptance")]
    mod forced {
        use super::*;

        fn set(ids: &[u32]) -> BTreeSet<u32> {
            ids.iter().copied().collect()
        }

        /// Four proposals that all agree with their draws, plus the bonus row.
        /// Every draw here agrees, so the block is productive unless something
        /// rejects it on purpose.
        fn agreeing_block() -> (Vec<u32>, Vec<RowDraw>) {
            let proposals = vec![10, 11, 12, 13];
            let draws = proposals
                .iter()
                .copied()
                .chain([99])
                .map(RowDraw::argmax)
                .collect();
            (proposals, draws)
        }

        /// The draw that replaces a proposal at `position`.
        fn draw_at(draws: &[RowDraw], position: usize) -> u32 {
            draws[position].token
        }

        #[test]
        fn a_forced_rejection_replaces_what_an_agreeing_row_would_have_been() {
            // The negative control for the old break-only injection. Breaking the
            // draw loop without rejecting here leaves every row agreeing, so the
            // verifier reports a productive block and the rejection never
            // happened. The forced run must differ from the unforced one on the
            // same inputs, and it must differ by ending the block.
            let stops = set(&[]);
            let (proposals, draws) = agreeing_block();

            let unforced = verify_match(&proposals, &draws, StopIds::new(&stops), None);
            assert_eq!(
                unforced.terminator,
                Terminator::Bonus,
                "an agreeing block is productive, so this fixture is only meaningful \
                 while it stays productive"
            );
            assert_eq!(unforced.accepted, proposals.len());

            let forced = verify_match(&proposals, &draws, StopIds::new(&stops), Some(2));

            assert_eq!(
                forced.terminator,
                Terminator::Forced {
                    position: 2,
                    proposed: 12,
                    drawn: draw_at(&draws, 2),
                },
                "the rejection is recorded as forced, so a failure cannot be read \
                 as the target having disagreed"
            );
            assert_ne!(
                forced.terminator, unforced.terminator,
                "a break-only injection would have left the terminator at Bonus"
            );
        }

        #[test]
        fn a_forced_rejection_counts_the_proposals_that_precede_it() {
            // The negative control for a wrong accepted count. The count is what
            // a caller keeps as its prefix, so off by one here either loses a
            // token or replays one that was rejected.
            let stops = set(&[]);
            let (proposals, draws) = agreeing_block();

            let forced = verify_match(&proposals, &draws, StopIds::new(&stops), Some(2));

            assert_eq!(
                forced.accepted, 2,
                "accepted is the number of proposals before the forced position"
            );
            assert_ne!(
                forced.accepted,
                proposals.len(),
                "the block did not survive the rejection"
            );
            assert_ne!(
                forced.accepted, 0,
                "the prefix before the position still held"
            );
        }

        #[test]
        fn a_forced_rejection_emits_the_draw_and_drops_the_tail() {
            // The negative control for a wrong replay record. `emitted` is the
            // sequence a caller records and later replays, so it must be the
            // accepted prefix plus the real draw, with nothing past the
            // rejection. The draw equals the proposal here on purpose: the token
            // is right only because the branch pushed the draw.
            let stops = set(&[]);
            let (proposals, draws) = agreeing_block();

            let forced = verify_match(&proposals, &draws, StopIds::new(&stops), Some(2));

            assert_eq!(
                forced.emitted,
                vec![10, 11, draw_at(&draws, 2)],
                "the record is the accepted prefix and the draw, nothing else"
            );
            assert_eq!(
                forced.emitted.len(),
                forced.accepted + 1,
                "a rejected row contributes its draw and nothing more"
            );
            assert_eq!(
                forced.emitted[2], draws[2].token,
                "the recorded token came from the draw, not from the proposal"
            );
            assert!(
                !forced.emitted.contains(&proposals[3]),
                "the proposal past the rejection was never verified"
            );
            assert!(
                !forced.emitted.contains(&99),
                "a block that ended in a rejection has no bonus row"
            );
        }

        #[test]
        fn a_forced_rejection_wins_over_a_natural_disagreement_at_the_same_row() {
            // If the natural disagreement won the tie, the row would look
            // untargeted and an acceptance run could not tell a forced
            // rejection from ordinary sampling.
            let stops = set(&[]);
            let proposals = vec![10, 11, 12];
            let draws = vec![
                RowDraw::argmax(10),
                RowDraw::argmax(99),
                RowDraw::argmax(12),
                RowDraw::argmax(98),
            ];

            let forced = verify_match(&proposals, &draws, StopIds::new(&stops), Some(1));

            assert_eq!(
                forced.terminator,
                Terminator::Forced {
                    position: 1,
                    proposed: 11,
                    drawn: 99,
                },
                "the requested position is decided before the draw is compared"
            );
        }

        #[test]
        fn a_forced_position_the_walk_never_reaches_is_visible_as_a_mismatch() {
            // An acceptance run asks for a position the walk may never get to.
            // The engine has to be able to see that, so the requested position
            // must not appear as reached, and the terminator must be the natural
            // one.
            let stops = set(&[]);
            let proposals = vec![10, 11, 12];
            let draws = vec![
                RowDraw::argmax(10),
                RowDraw::argmax(99),
                RowDraw::argmax(12),
                RowDraw::argmax(98),
            ];

            let forced = verify_match(&proposals, &draws, StopIds::new(&stops), Some(2));

            assert_eq!(
                forced.terminator,
                Terminator::Mismatch {
                    position: 1,
                    proposed: 11,
                    drawn: 99,
                },
                "the walk ended at the natural disagreement before the request"
            );
            assert_eq!(forced.accepted, 1);
            assert!(
                !matches!(forced.terminator, Terminator::Forced { position: 2, .. }),
                "a position that was never reached must not read as reached"
            );
        }

        #[test]
        fn a_stop_token_before_the_forced_position_leaves_it_unreached() {
            // The other way a position goes unreached is a stop token, and a stop
            // is checked before the forced decision.
            let stops = set(&[7]);
            let proposals = vec![10, 11, 12];
            let draws = vec![
                RowDraw::argmax(10),
                RowDraw::argmax(7),
                RowDraw::argmax(12),
                RowDraw::argmax(98),
            ];

            let forced = verify_match(&proposals, &draws, StopIds::new(&stops), Some(2));

            assert_eq!(
                forced.terminator,
                Terminator::Stop {
                    position: 1,
                    token: 7
                }
            );
            assert!(
                !matches!(forced.terminator, Terminator::Forced { position: 2, .. }),
                "the stop ended the block, so the forced position was not reached"
            );
        }
    }
}
