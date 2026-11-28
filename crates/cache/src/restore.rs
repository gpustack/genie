//! The second track: gated-delta state and the restore it makes possible.
//!
//! A key-value hit alone is not a restore. The target model interleaves
//! full-attention layers, whose state is pages, with gated-delta layers, whose
//! state is a short causal convolution window plus a recurrent state. The
//! recurrent part is a summary of everything it has seen, so it cannot be
//! reconstructed by slicing pages. It is saved whole at a checkpoint and
//! restored whole from one.
//!
//! ## Where the bytes come from, and what this layer cannot check
//!
//! The source is the model's own per-layer gated-delta state, which holds
//! exactly these two tensors for every gated-delta layer. This crate moves
//! those bytes; it does not produce them and it does not interpret them.
//!
//! The completeness flag is a **caller assertion**. This crate has no model, no
//! device, and no way to tell a whole recurrent state from a plausible buffer of
//! the wrong length. A check here proves the cache routes and counts snapshots
//! correctly. It proves nothing about whether the bytes a caller handed over
//! are a real model state, and that verification belongs to the model wiring,
//! where a restored prefix is compared against an unreused run on real weights.

use std::error::Error;
use std::fmt;
use std::sync::Arc;

use crate::namespace::Namespace;
use crate::page::PageRef;
use crate::tree::Tree;

/// Both halves of one gated-delta layer's state.
///
/// A snapshot missing either one is not a gated-delta state, so both are
/// required and neither defaults to empty.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GatedDelta {
    /// The causal convolution window.
    pub convolution: Vec<u8>,
    /// The recurrent state.
    pub recurrent: Vec<u8>,
}

impl GatedDelta {
    /// Both tensors, or the one that is missing.
    pub fn new(convolution: Vec<u8>, recurrent: Vec<u8>) -> Result<Self, SnapshotError> {
        if convolution.is_empty() {
            return Err(SnapshotError::MissingPart {
                part: Part::Convolution,
            });
        }
        if recurrent.is_empty() {
            return Err(SnapshotError::MissingPart {
                part: Part::Recurrent,
            });
        }
        Ok(Self {
            convolution,
            recurrent,
        })
    }

    /// The total bytes this state holds, which is what the cache budgets.
    pub fn bytes(&self) -> u64 {
        (self.convolution.len() + self.recurrent.len()) as u64
    }
}

/// Which half of the gated-delta state a refusal is about.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    /// The causal convolution window.
    Convolution,
    /// The recurrent state.
    Recurrent,
}

impl fmt::Display for Part {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self {
            Self::Convolution => "convolution",
            Self::Recurrent => "recurrent",
        };
        formatter.write_str(name)
    }
}

/// Why a snapshot cannot be recorded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SnapshotError {
    /// One half of the gated-delta state was absent.
    MissingPart {
        /// Which half was missing.
        part: Part,
    },
    /// The depth is not a multiple of the checkpoint grid.
    ///
    /// Page alignment alone is not enough: a depth that is a whole number of
    /// pages can still fall inside a gated-delta chunk, and a snapshot taken
    /// there is a restore point the model cannot reconstruct.
    Misaligned {
        /// The depth offered.
        depth: usize,
        /// The checkpoint grid.
        grid: usize,
    },
    /// The depth is deeper than the tokens being stored.
    BeyondStored {
        /// The depth offered.
        depth: usize,
        /// Tokens stored, floored to whole pages.
        stored: usize,
    },
    /// No segment on the path ends at this depth, so a snapshot stored here
    /// would sit somewhere the restore rule cannot reach.
    NotASegmentEnd {
        /// The depth offered.
        depth: usize,
    },
}

impl fmt::Display for SnapshotError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingPart { part } => write!(
                formatter,
                "the snapshot has no {part} half, and one half is not a gated-delta state"
            ),
            Self::Misaligned { depth, grid } => write!(
                formatter,
                "a snapshot at depth {depth} is off the checkpoint grid of {grid}"
            ),
            Self::BeyondStored { depth, stored } => write!(
                formatter,
                "a snapshot at depth {depth} is deeper than the {stored} stored tokens"
            ),
            Self::NotASegmentEnd { depth } => write!(
                formatter,
                "no stored segment ends at depth {depth}, so a snapshot there would be unreachable"
            ),
        }
    }
}

impl Error for SnapshotError {}

/// A gated-delta state captured at one depth.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Snapshot {
    depth: usize,
    /// Shared, so that an answer pointing at this checkpoint does not copy both
    /// tensors, and so that the tree's accounting can see who else holds them.
    state: Arc<GatedDelta>,
    complete: bool,
}

impl Snapshot {
    /// A snapshot the caller states is whole.
    ///
    /// The flag is an assertion, recorded as given. Nothing in this crate can
    /// confirm it.
    pub fn complete(depth: usize, state: GatedDelta) -> Self {
        Self {
            depth,
            state: Arc::new(state),
            complete: true,
        }
    }

    /// A snapshot the caller states is not whole.
    ///
    /// It stays visible for accounting and is skipped by the restore rule, so
    /// an incomplete checkpoint cannot shorten the replay count incorrectly.
    pub fn partial(depth: usize, state: GatedDelta) -> Self {
        Self {
            depth,
            state: Arc::new(state),
            complete: false,
        }
    }

    /// The depth this state was captured at.
    pub fn depth(&self) -> usize {
        self.depth
    }

    /// The bytes behind it.
    pub fn state(&self) -> &GatedDelta {
        self.state.as_ref()
    }

    /// The shared state allocation behind this checkpoint.
    ///
    /// The allocation, not the wrapper, is what the budget counts. Two
    /// `Snapshot` values can wrap one state — a caller that clones the value it
    /// was handed gets a second wrapper over the same tensors — and counting
    /// wrappers would charge one state twice and report two owners of one.
    pub(crate) fn state_arc(&self) -> &Arc<GatedDelta> {
        &self.state
    }

    /// Whether the caller stated this state is whole.
    pub fn is_complete(&self) -> bool {
        self.complete
    }

    /// The bytes this snapshot holds, which is what the cache budgets.
    pub fn bytes(&self) -> u64 {
        self.state.bytes()
    }

    /// Whether `depth` is a legal checkpoint depth on this grid.
    pub fn check_depth(depth: usize, grid: usize, stored: usize) -> Result<(), SnapshotError> {
        if !depth.is_multiple_of(grid) {
            return Err(SnapshotError::Misaligned { depth, grid });
        }
        if depth > stored {
            return Err(SnapshotError::BeyondStored { depth, stored });
        }
        Ok(())
    }
}

/// What a caller must do to bring the model back to a matched prefix.
///
/// The four fields answer four different questions. `matched_tokens` is how much
/// key-value state is available. `pages` is that state's carrier. `snapshot_depth`
/// is how far the **other** track comes back. `replay_tokens` is the price of the
/// gap between them.
#[derive(Clone, Debug)]
pub struct Restore {
    matched_tokens: usize,
    lcp_tokens: usize,
    pages: Vec<PageRef>,
    /// The tree's own checkpoint, shared rather than copied.
    snapshot: Option<Arc<Snapshot>>,
    replay_tokens: usize,
    path: Vec<crate::tree::NodeId>,
    namespace: Namespace,
}

impl Restore {
    /// Page-aligned tokens matched. This is the key-value track's reach.
    pub fn matched_tokens(&self) -> usize {
        self.matched_tokens
    }

    /// Exact longest common token prefix length in the radix tree (may exceed
    /// `matched_tokens` by up to `page_size - 1` tokens and may exceed
    /// `snapshot_depth`).
    pub fn lcp_tokens(&self) -> usize {
        self.lcp_tokens
    }

    /// The pages covering those tokens, in order.
    pub fn pages(&self) -> &[PageRef] {
        &self.pages
    }

    /// The newest complete checkpoint at or before the match, if there is one.
    ///
    /// `None` means the gated-delta track contributes nothing and everything
    /// matched has to run.
    pub fn snapshot_depth(&self) -> Option<usize> {
        self.snapshot.as_deref().map(Snapshot::depth)
    }

    /// The complete checkpoint itself, when there is one.
    pub fn snapshot(&self) -> Option<&Snapshot> {
        self.snapshot.as_deref()
    }

    /// Tokens the caller must run before the matched prefix is usable.
    ///
    /// This is not the number of tokens with no page. It is the distance from
    /// the newest complete checkpoint to the end of the match, because the
    /// recurrent state only advances by running tokens.
    pub fn replay_tokens(&self) -> usize {
        self.replay_tokens
    }

    /// Whether anything at all was matched.
    pub fn is_hit(&self) -> bool {
        self.matched_tokens > 0
    }

    /// The namespace this match was made under.
    pub fn namespace(&self) -> &Namespace {
        &self.namespace
    }

    /// The segments this match runs through.
    ///
    /// The cache locks and pins along this path; a caller does not name it.
    pub(crate) fn path(&self) -> &[crate::tree::NodeId] {
        &self.path
    }

    /// The deepest segment this match reached.
    pub(crate) fn terminal(&self) -> Option<crate::tree::NodeId> {
        self.path.last().copied()
    }
}

/// Build the restore answer for a matched path.
///
/// The rule is the **nearest complete checkpoint**, not the key-value depth. A
/// key-value hit deeper than the newest complete checkpoint is not a deeper
/// restore point, and reporting it as one would have the caller trust a
/// recurrent state that is shallower than the pages beside it.
pub fn restore_for(tree: &Tree, namespace: &Namespace, query: &[u32]) -> Restore {
    let path = tree.matched_path(namespace, query);
    let matched = tree.matched_tokens(namespace, query);
    let lcp = tree.lcp_tokens(namespace, query);
    let pages = tree.matched_pages(namespace, query);
    let mut chosen: Option<Arc<Snapshot>> = None;
    for id in &path {
        let node = tree.node(*id);
        if let Some(handle) = node.snapshot_handle() {
            // The path runs in depth order, so the last complete checkpoint at
            // or before the match is the nearest one. The handle is joined, not
            // cloned out: walking past several checkpoints must not allocate a
            // state for each one, and every intermediate one is thrown away.
            if handle.is_complete() && handle.depth() <= matched {
                chosen = Some(Arc::clone(handle));
            }
        }
    }
    let replay = chosen
        .as_deref()
        .map_or(matched, |snapshot| matched - snapshot.depth());
    Restore {
        matched_tokens: matched,
        lcp_tokens: lcp,
        pages,
        snapshot: chosen,
        replay_tokens: replay,
        path,
        namespace: namespace.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::{GatedDelta, Part, Restore, Snapshot, SnapshotError};
    use crate::namespace::Namespace;
    use crate::page::Page;
    use crate::tree::Tree;

    const PAGE: usize = 8;
    const CHUNK: usize = 12;
    /// The grid these tests sit on. Checked against the crate's own arithmetic
    /// below, so the fixture cannot drift away from the rule it exercises.
    const GRID: usize = 24;

    fn namespace() -> Namespace {
        Namespace::new("qwen3.5-27b", "affine4-g64", "gdn48-full16").with_salt("agent-a")
    }

    fn pages(from: u64, count: usize) -> Vec<crate::page::PageRef> {
        (from..from + count as u64)
            .map(|index| Page::new(index, vec![index as u8; 64]))
            .collect()
    }

    fn tokens(start: u32, count: usize) -> Vec<u32> {
        (0..count as u32).map(|offset| start + offset).collect()
    }

    fn state() -> GatedDelta {
        GatedDelta {
            convolution: vec![1; 8],
            recurrent: vec![2; 24],
        }
    }

    fn restore(cache: &Tree, query: &[u32]) -> Restore {
        super::restore_for(cache, &namespace(), query)
    }

    /// Insert `tokens`, then hang `snapshot` at its own depth.
    fn insert_with(
        cache: &mut Tree,
        tokens: &[u32],
        pages: &[crate::page::PageRef],
        snapshot: Option<Snapshot>,
    ) {
        cache
            .insert(&namespace(), tokens, pages)
            .expect("whole pages");
        let Some(snapshot) = snapshot else { return };
        Snapshot::check_depth(
            snapshot.depth(),
            GRID,
            cache.matched_tokens(&namespace(), tokens),
        )
        .expect("an on-grid depth within the stored tokens");
        let path = cache.matched_path(&namespace(), &tokens[..snapshot.depth()]);
        cache
            .attach_snapshot(&path, snapshot)
            .expect("a segment ends there");
    }

    #[test]
    fn a_snapshot_missing_its_convolution_is_refused_by_name() {
        assert_eq!(
            GatedDelta::new(Vec::new(), vec![2; 24]).unwrap_err(),
            SnapshotError::MissingPart {
                part: Part::Convolution
            }
        );
        assert!(SnapshotError::MissingPart {
            part: Part::Convolution
        }
        .to_string()
        .contains("no convolution half"));
    }

    #[test]
    fn a_snapshot_missing_its_recurrent_part_is_refused_by_name() {
        assert_eq!(
            GatedDelta::new(vec![1; 8], Vec::new()).unwrap_err(),
            SnapshotError::MissingPart {
                part: Part::Recurrent
            }
        );
        assert!(SnapshotError::MissingPart {
            part: Part::Recurrent
        }
        .to_string()
        .contains("no recurrent half"));
    }

    #[test]
    fn both_tensors_are_readable_back_apart() {
        let state = GatedDelta::new(vec![1; 8], vec![2; 24]).expect("both halves present");
        assert_eq!(state.convolution.len(), 8);
        assert_eq!(state.recurrent.len(), 24);
        assert_eq!(state.bytes(), 32);
    }

    #[test]
    fn a_snapshot_off_the_checkpoint_grid_is_refused_by_name() {
        // Depth 16 is a whole number of pages but falls inside a chunk.
        assert_eq!(
            Snapshot::check_depth(16, GRID, 48).unwrap_err(),
            SnapshotError::Misaligned {
                depth: 16,
                grid: GRID
            }
        );
        assert!(SnapshotError::Misaligned {
            depth: 16,
            grid: GRID
        }
        .to_string()
        .contains("off the checkpoint grid of 24"));
    }

    #[test]
    fn a_snapshot_deeper_than_the_stored_tokens_is_refused_by_name() {
        assert_eq!(
            Snapshot::check_depth(48, GRID, 24).unwrap_err(),
            SnapshotError::BeyondStored {
                depth: 48,
                stored: 24
            }
        );
        assert!(SnapshotError::BeyondStored {
            depth: 48,
            stored: 24
        }
        .to_string()
        .contains("deeper than the 24 stored tokens"));
    }

    #[test]
    fn this_fixture_sits_on_the_crates_own_checkpoint_grid() {
        assert_eq!(
            crate::checkpoint_grid(PAGE, CHUNK).expect("a legal pair"),
            GRID,
            "the fixtures must sit on the grid the crate actually computes"
        );
    }

    #[test]
    fn a_grid_aligned_depth_within_the_stored_tokens_is_accepted() {
        Snapshot::check_depth(24, GRID, 48).expect("24 is on the grid and stored");
        Snapshot::check_depth(0, GRID, 48).expect("zero is on the grid");
    }

    #[test]
    fn a_deep_key_value_hit_is_not_a_deeper_restore_point() {
        // The contract this whole module exists for. Six pages are stored and a
        // key-value hit reaches all six, but the newest **complete** checkpoint
        // is at depth 24 and the one at 48 is incomplete, so the recurrent track
        // only comes back to 24 and 24 tokens have to run.
        let mut cache = Tree::new(PAGE, GRID);
        insert_with(
            &mut cache,
            &tokens(0, 24),
            &pages(0, 3),
            Some(Snapshot::complete(24, state())),
        );
        insert_with(
            &mut cache,
            &tokens(0, 48),
            &pages(0, 6),
            Some(Snapshot::partial(48, state())),
        );

        let query = tokens(0, 48);
        let answer = restore(&cache, &query);

        assert_eq!(
            answer.matched_tokens(),
            48,
            "the key-value track reaches 48"
        );
        assert_eq!(
            answer.snapshot_depth(),
            Some(24),
            "the other track reaches 24"
        );
        assert_eq!(
            answer.replay_tokens(),
            24,
            "the gap between the tracks has to run"
        );
    }

    #[test]
    fn the_nearest_complete_checkpoint_wins_over_an_older_one() {
        let mut cache = Tree::new(PAGE, GRID);
        insert_with(
            &mut cache,
            &tokens(0, 24),
            &pages(0, 3),
            Some(Snapshot::complete(24, state())),
        );
        insert_with(
            &mut cache,
            &tokens(0, 48),
            &pages(0, 6),
            Some(Snapshot::complete(48, state())),
        );

        let answer = restore(&cache, &tokens(0, 48));
        assert_eq!(answer.snapshot_depth(), Some(48));
        assert_eq!(answer.replay_tokens(), 0, "both tracks reach 48");
    }

    #[test]
    fn an_incomplete_checkpoint_is_skipped_for_the_older_complete_one() {
        let mut cache = Tree::new(PAGE, GRID);
        insert_with(
            &mut cache,
            &tokens(0, 24),
            &pages(0, 3),
            Some(Snapshot::complete(24, state())),
        );
        insert_with(
            &mut cache,
            &tokens(0, 48),
            &pages(0, 6),
            Some(Snapshot::partial(48, state())),
        );

        let answer = restore(&cache, &tokens(0, 48));
        assert_eq!(
            answer.snapshot_depth(),
            Some(24),
            "the partial one is skipped"
        );
        assert_eq!(answer.replay_tokens(), 24);
    }

    #[test]
    fn a_match_with_no_snapshot_replays_every_matched_token() {
        let mut cache = Tree::new(PAGE, GRID);
        cache
            .insert(&namespace(), &tokens(0, 48), &pages(0, 6))
            .expect("six whole pages");

        let answer = restore(&cache, &tokens(0, 48));
        assert_eq!(answer.matched_tokens(), 48);
        assert_eq!(answer.snapshot_depth(), None);
        assert_eq!(
            answer.replay_tokens(),
            48,
            "no gated-delta state means everything matched has to run"
        );
    }

    #[test]
    fn a_checkpoint_deeper_than_the_match_is_not_used() {
        let mut cache = Tree::new(PAGE, GRID);
        insert_with(
            &mut cache,
            &tokens(0, 48),
            &pages(0, 6),
            Some(Snapshot::complete(48, state())),
        );

        // A query that shares only the first page cannot use a checkpoint that
        // lives forty tokens deeper.
        let answer = restore(&cache, &tokens(0, 8));
        assert_eq!(answer.matched_tokens(), 8);
        assert_eq!(answer.snapshot_depth(), None);
        assert_eq!(answer.replay_tokens(), 8);
    }

    #[test]
    fn a_completeness_flag_is_recorded_as_the_caller_stated_it() {
        // This crate cannot verify a real model state, so the flag is carried
        // and nothing more. A test that implied otherwise would be claiming a
        // guarantee this layer does not make.
        let whole = Snapshot::complete(24, state());
        let torn = Snapshot::partial(24, state());
        assert!(whole.is_complete());
        assert!(!torn.is_complete());
        assert_eq!(whole.depth(), torn.depth());
        assert_eq!(whole.state(), torn.state());
        assert_eq!(whole.bytes(), 32);
    }

    #[test]
    fn a_restore_answers_the_four_questions_separately() {
        let mut cache = Tree::new(PAGE, GRID);
        insert_with(
            &mut cache,
            &tokens(0, 24),
            &pages(0, 3),
            Some(Snapshot::complete(24, state())),
        );
        insert_with(
            &mut cache,
            &tokens(0, 48),
            &pages(0, 6),
            Some(Snapshot::partial(48, state())),
        );

        let answer = restore(&cache, &tokens(0, 48));
        assert_eq!(answer.matched_tokens(), 48);
        assert_eq!(answer.snapshot_depth(), Some(24));
        assert_eq!(answer.replay_tokens(), 24);
        assert!(answer.is_hit());
        assert!(answer.snapshot().is_some());
        assert_eq!(
            answer.pages().len(),
            6,
            "the key-value track comes back whole"
        );
    }

    #[test]
    fn a_snapshot_at_a_depth_no_segment_ends_on_is_refused_by_name() {
        // Two pages stored as one segment means there is no segment end at
        // depth eight, so a snapshot there would sit where the restore rule
        // cannot reach it.
        let mut cache = Tree::new(PAGE, GRID);
        cache
            .insert(&namespace(), &tokens(0, 16), &pages(0, 2))
            .expect("two whole pages");
        let path = cache.matched_path(&namespace(), &tokens(0, 16));
        assert_eq!(
            cache
                .attach_snapshot(&path, Snapshot::complete(8, state()))
                .unwrap_err(),
            SnapshotError::NotASegmentEnd { depth: 8 }
        );
        assert!(SnapshotError::NotASegmentEnd { depth: 8 }
            .to_string()
            .contains("no stored segment ends at depth 8"));
    }

    #[test]
    fn an_empty_match_restores_nothing() {
        let cache = Tree::new(PAGE, GRID);
        let answer = restore(&cache, &tokens(0, 48));
        assert!(!answer.is_hit());
        assert_eq!(answer.matched_tokens(), 0);
        assert_eq!(answer.replay_tokens(), 0);
        assert_eq!(answer.snapshot_depth(), None);
    }
}
