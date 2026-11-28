//! Lossless greedy verification over an equal-width best-first draft tree.
//!
//! A [`DraftTree`] shares the same target verify width `W` as a linear chain
//! (root anchor at row `0`, up to `block_size - 1` drafted nodes in topological
//! order). Because every node computes the exact causal forward along its own
//! root-to-node path and siblings carry distinct token ids, greedy verification
//! walks down from row `0` matching at most one child per step and emits the
//! first unmatched target prediction as the lossless bonus token.

use dflash2::selector::DraftTree;
use sampling::verify_match::StopIds;

/// Result of greedy tree verification for one verify round.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TreeVerifyOutcome {
    /// Accepted tree row indices from root `0` down to the final accepted node.
    ///
    /// Always starts with `0` and has length `>= 1` (`1 + accepted_drafts`).
    /// Indices are strictly increasing because `DraftTree` is topologically
    /// ordered, so they can be fed directly to `gdn_compact_tree_pending` and
    /// `gdn_gather_rows_f32` (including in-place compaction).
    pub accepted_rows: Vec<usize>,
    /// Tokens emitted by this round, in order: the accepted draft tokens
    /// (`accepted_rows[1..]`) followed by `bonus_token`.
    pub emitted_tokens: Vec<u32>,
    /// The lossless bonus / mismatch / stop token drawn from the final
    /// accepted row.
    pub bonus_token: u32,
    /// Whether the verified tree had no side branches (`tree.is_chain()`).
    pub is_chain: bool,
}

impl TreeVerifyOutcome {
    /// How many drafted tokens (excluding the root anchor) were accepted.
    pub fn accepted_drafts(&self) -> usize {
        self.accepted_rows.len().saturating_sub(1)
    }

    /// Accepted tree row indices as `i32` for GPU compaction kernels.
    pub fn accepted_rows_i32(&self) -> Vec<i32> {
        self.accepted_rows.iter().map(|&r| r as i32).collect()
    }

    /// Whether the entire verify block was accepted as a contiguous linear chain.
    ///
    /// Only a fully accepted chain leaves the linear target state identical to
    /// sequential decoding without row compaction.
    pub fn is_whole(&self, tree_width: usize) -> bool {
        self.is_chain && self.emitted_tokens.len() >= tree_width
    }
}

/// Greedily verify `tree` against per-row target argmax predictions.
///
/// `target_next[r]` is the target model's greedy next-token prediction after
/// processing the path from root `0` to row `r`.
pub fn verify_tree_greedy(tree: &DraftTree, target_next: &[u32]) -> TreeVerifyOutcome {
    let (accepted_rows, bonus_token) = tree.walk_greedy(target_next);
    let mut emitted_tokens = Vec::with_capacity(accepted_rows.len());
    for &row in &accepted_rows[1..] {
        emitted_tokens.push(tree.tokens[row]);
    }
    emitted_tokens.push(bonus_token);
    TreeVerifyOutcome {
        accepted_rows,
        emitted_tokens,
        bonus_token,
        is_chain: tree.is_chain(),
    }
}

/// Greedily verify `tree` with stop-token truncation matching linear
/// [`sampling::verify_match::verify_match`].
///
/// If `target_next[cur]` is in `stops`, verification ends immediately, emitting
/// that stop token as `bonus_token` without advancing into a matching child
/// node (matching linear `verify_match` where a stop token terminates at
/// `accepted = position`).
pub fn verify_tree_greedy_with_stops(
    tree: &DraftTree,
    target_next: &[u32],
    stops: StopIds<'_>,
) -> TreeVerifyOutcome {
    assert!(
        !tree.tokens.is_empty(),
        "a DraftTree must contain at least the root anchor"
    );
    assert!(
        target_next.len() >= tree.tokens.len(),
        "target_next length {} is shorter than tree width {}",
        target_next.len(),
        tree.tokens.len()
    );

    let mut cur = 0usize;
    let mut accepted_rows = vec![0usize];
    let mut emitted_tokens = Vec::with_capacity(tree.tokens.len());

    loop {
        let want = target_next[cur];
        if stops.contains(want) {
            emitted_tokens.push(want);
            return TreeVerifyOutcome {
                accepted_rows,
                emitted_tokens,
                bonus_token: want,
                is_chain: tree.is_chain(),
            };
        }
        if let Some(&child) = tree.children[cur]
            .iter()
            .find(|&&child| tree.tokens[child] == want)
        {
            accepted_rows.push(child);
            emitted_tokens.push(want);
            cur = child;
        } else {
            emitted_tokens.push(want);
            return TreeVerifyOutcome {
                accepted_rows,
                emitted_tokens,
                bonus_token: want,
                is_chain: tree.is_chain(),
            };
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use dflash2::selector::{best_first_tree, DraftTree};
    use sampling::verify_match::{verify_match, RowDraw, StopIds};

    use super::*;

    fn set(ids: &[u32]) -> BTreeSet<u32> {
        ids.iter().copied().collect()
    }

    fn chain_tree(anchor: u32, proposals: &[u32]) -> DraftTree {
        let width = 1 + proposals.len();
        let mut tokens = Vec::with_capacity(width);
        tokens.push(anchor);
        tokens.extend_from_slice(proposals);
        let parent: Vec<i32> = (0..width).map(|i| i as i32 - 1).collect();
        let depths: Vec<u32> = (0..width).map(|i| i as u32).collect();
        let mut children = vec![Vec::new(); width];
        for r in 1..width {
            children[r - 1].push(r);
        }
        DraftTree {
            tokens,
            parent,
            depths,
            children,
        }
    }

    /// Build a branching tree of width 8:
    ///   0 (anchor 100)
    ///   ├── 1 (tok 10) -> 2 (tok 20) -> 3 (tok 30) -> 4 (tok 40)  [main spine]
    ///   │                 └── 6 (tok 25)                          [side branch from 2]
    ///   └── 5 (tok 11) -> 7 (tok 21)                              [side branch from 0]
    fn branching_tree() -> DraftTree {
        DraftTree {
            tokens: vec![100, 10, 20, 30, 40, 11, 25, 21],
            parent: vec![-1, 0, 1, 2, 3, 0, 2, 5],
            depths: vec![0, 1, 2, 3, 4, 1, 3, 2],
            children: vec![
                vec![1, 5],
                vec![2],
                vec![3, 6],
                vec![4],
                vec![],
                vec![7],
                vec![],
                vec![],
            ],
        }
    }

    #[test]
    fn chain_tree_matches_linear_verify_match_for_every_cut_position() {
        let proposals = [10u32, 20, 30, 40, 50, 60, 70];
        let tree = chain_tree(1, &proposals);
        assert!(tree.is_chain());
        let empty_stops = set(&[]);

        // Sweep every possible mismatch position 0..=7 (7 = full acceptance + bonus).
        for cut in 0..=proposals.len() {
            let mut target_next = vec![999u32; tree.width()];
            target_next[..cut].copy_from_slice(&proposals[..cut]);
            target_next[cut] = 777 + cut as u32;

            let draws: Vec<RowDraw> = target_next.iter().map(|&t| RowDraw::argmax(t)).collect();
            let linear = verify_match(
                &proposals,
                &draws,
                StopIds::new(&empty_stops),
                #[cfg(feature = "acceptance")]
                None,
            );
            let outcome = verify_tree_greedy(&tree, &target_next);
            let outcome_stops =
                verify_tree_greedy_with_stops(&tree, &target_next, StopIds::new(&empty_stops));

            assert_eq!(outcome, outcome_stops);
            assert!(outcome.is_chain);
            assert_eq!(
                outcome.emitted_tokens, linear.emitted,
                "cut {cut}: emitted tokens must match linear verify_match"
            );
            assert_eq!(
                outcome.accepted_drafts(),
                linear.accepted,
                "cut {cut}: accepted count must match linear verify_match"
            );
            assert_eq!(outcome.bonus_token, 777 + cut as u32);
            let expected_rows: Vec<usize> = (0..=cut).collect();
            assert_eq!(outcome.accepted_rows, expected_rows);
            assert_eq!(outcome.is_whole(tree.width()), cut == proposals.len());
        }
    }

    #[test]
    fn chain_tree_with_stops_matches_linear_verify_match() {
        let proposals = [10u32, 20, 30, 40];
        let tree = chain_tree(1, &proposals);
        let stops = set(&[20, 888]);

        // Case 1: Stop token was proposed at position 1 (token 20).
        let target_next = [10, 20, 30, 40, 99];
        let draws: Vec<RowDraw> = target_next.iter().map(|&t| RowDraw::argmax(t)).collect();
        let linear = verify_match(
            &proposals,
            &draws,
            StopIds::new(&stops),
            #[cfg(feature = "acceptance")]
            None,
        );
        let outcome = verify_tree_greedy_with_stops(&tree, &target_next, StopIds::new(&stops));
        assert_eq!(outcome.emitted_tokens, linear.emitted);
        assert_eq!(outcome.accepted_drafts(), linear.accepted);
        assert_eq!(outcome.accepted_rows, vec![0, 1]);
        assert_eq!(outcome.bonus_token, 20);

        // Case 2: Stop token is drawn as the bonus after full acceptance.
        let stops_bonus = set(&[888]);
        let target_next_bonus = [10, 20, 30, 40, 888];
        let draws_bonus: Vec<RowDraw> = target_next_bonus
            .iter()
            .map(|&t| RowDraw::argmax(t))
            .collect();
        let linear_bonus = verify_match(
            &proposals,
            &draws_bonus,
            StopIds::new(&stops_bonus),
            #[cfg(feature = "acceptance")]
            None,
        );
        let outcome_bonus =
            verify_tree_greedy_with_stops(&tree, &target_next_bonus, StopIds::new(&stops_bonus));
        assert_eq!(outcome_bonus.emitted_tokens, linear_bonus.emitted);
        assert_eq!(outcome_bonus.accepted_drafts(), linear_bonus.accepted);
        assert_eq!(outcome_bonus.accepted_rows, vec![0, 1, 2, 3, 4]);
        assert_eq!(outcome_bonus.bonus_token, 888);
    }

    #[test]
    fn branching_tree_selects_side_branch_from_root() {
        let tree = branching_tree();
        assert!(!tree.is_chain());

        // Row 0 predicts 11 (matches side child row 5),
        // row 5 predicts 21 (matches row 7),
        // row 7 predicts 555 (bonus token at leaf).
        let target_next = [11, 900, 901, 902, 903, 21, 904, 555];
        let outcome = verify_tree_greedy(&tree, &target_next);

        assert!(!outcome.is_chain);
        assert_eq!(outcome.accepted_rows, vec![0, 5, 7]);
        assert_eq!(outcome.accepted_rows_i32(), vec![0, 5, 7]);
        assert_eq!(outcome.accepted_drafts(), 2);
        assert_eq!(outcome.emitted_tokens, vec![11, 21, 555]);
        assert_eq!(outcome.bonus_token, 555);
        assert!(!outcome.is_whole(tree.width()));
    }

    #[test]
    fn branching_tree_selects_mid_depth_side_branch() {
        let tree = branching_tree();
        // Row 0 -> 1 (10) -> 2 (20) -> 6 (25), then bonus 777 at row 6.
        let target_next = [10, 20, 25, 900, 901, 902, 777, 903];
        let outcome = verify_tree_greedy(&tree, &target_next);

        assert_eq!(outcome.accepted_rows, vec![0, 1, 2, 6]);
        assert_eq!(outcome.accepted_drafts(), 3);
        assert_eq!(outcome.emitted_tokens, vec![10, 20, 25, 777]);
        assert_eq!(outcome.bonus_token, 777);
    }

    #[test]
    fn branching_tree_stops_on_stop_token_along_side_branch() {
        let tree = branching_tree();
        let stops = set(&[21]);
        // Row 0 -> 5 (11), row 5 draws stop token 21 (even though row 7 has 21).
        let target_next = [11, 900, 901, 902, 903, 21, 904, 555];
        let outcome = verify_tree_greedy_with_stops(&tree, &target_next, StopIds::new(&stops));

        assert_eq!(outcome.accepted_rows, vec![0, 5]);
        assert_eq!(outcome.accepted_drafts(), 1);
        assert_eq!(outcome.emitted_tokens, vec![11, 21]);
        assert_eq!(outcome.bonus_token, 21);
    }

    #[test]
    fn best_first_tree_end_to_end_recovers_side_branch_tokens_losslessly() {
        // Synthetic 3-slot, top_k=2 lattice where slot 0 has a near-tie so
        // best_first_tree drafts both candidates at depth 1.
        let cand = [
            10, 11, // slot 0
            20, 21, // slot 1
            30, 31, // slot 2
        ];
        let scores = [
            // slot 0 (parent row 0 = anchor): near tie between 10 and 11
            1.0, 0.95, 0.0, 0.0,
            // slot 1: from cand 0 -> 20 strong; from cand 1 -> 21 strong
            4.0, -4.0, -4.0, 4.0,
            // slot 2: from cand 0 -> 30 strong; from cand 1 -> 31 strong
            4.0, -4.0, -4.0, 4.0,
        ];
        let tree = best_first_tree(100, &cand, &scores, 3, 2, 5);
        assert!(!tree.is_chain());
        assert_eq!(tree.width(), 6);

        // Locate the side branch child under root 0 (token 11).
        let side_child = *tree.children[0]
            .iter()
            .find(|&&r| tree.tokens[r] == 11)
            .expect("near-tie at slot 0 must draft side branch 11");
        let side_grandchild = *tree.children[side_child]
            .iter()
            .find(|&&r| tree.tokens[r] == 21)
            .expect("side branch 11 must expand 21");

        let mut target_next = vec![999u32; tree.width()];
        target_next[0] = 11;
        target_next[side_child] = 21;
        target_next[side_grandchild] = 888;

        let outcome = verify_tree_greedy(&tree, &target_next);
        assert_eq!(outcome.accepted_rows, vec![0, side_child, side_grandchild]);
        assert_eq!(outcome.emitted_tokens, vec![11, 21, 888]);
        assert_eq!(outcome.bonus_token, 888);
    }
}
