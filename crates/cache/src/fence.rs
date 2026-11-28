//! Cancellation fences: the difference between stopping and finishing.
//!
//! A cancellation releases what a request **holds logically**. It does not
//! finish what the device or the disk is **doing**. Those are different events,
//! and conflating them is a use-after-free that only reproduces under load: the
//! pages go back to the pool, the next request is handed them, and the command
//! the cancelled request left in flight writes over them.
//!
//! So the two are separate, and neither is implied by the other:
//!
//! - `cancel` ends the logical hold only.
//! - `complete` is the only event that ends the underlying operation.
//! - `Drop` ends neither.
//!
//! A pin set records which segments an unfinished operation is touching. A
//! cancelled fence still pins. A completed fence stops pinning, and the set
//! reclaims it on the next sweep, so the caller needs no second call to hand the
//! pages back.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use crate::tree::NodeId;

/// A completion fence.
///
/// The fence is the only thing that can say an operation is finished, and it is
/// finished exactly once, by `complete`.
#[derive(Clone, Debug)]
pub struct Fence {
    state: Arc<FenceState>,
}

#[derive(Debug, Default)]
struct FenceState {
    cancelled: AtomicBool,
    completed: AtomicBool,
}

impl Fence {
    /// A fence for an operation that has started and is not finished.
    pub fn new() -> Self {
        Self {
            state: Arc::new(FenceState::default()),
        }
    }

    /// Ask the operation to stop. This ends the logical hold and nothing else.
    ///
    /// The pin it carries stays. A command already encoded still runs.
    pub fn cancel(&self) {
        self.state.cancelled.store(true, Ordering::Release);
    }

    /// Report that the operation finished. This is the only event that frees it.
    ///
    /// Idempotent, because the device can report completion more than once and
    /// a second report must not unpin something else.
    pub fn complete(&self) {
        self.state.completed.store(true, Ordering::Release);
    }

    /// Whether a stop was asked for.
    pub fn is_cancelled(&self) -> bool {
        self.state.cancelled.load(Ordering::Acquire)
    }

    /// Whether the operation is finished.
    pub fn is_complete(&self) -> bool {
        self.state.completed.load(Ordering::Acquire)
    }

    /// Whether two handles name the same operation.
    ///
    /// Two clones do; two calls to [`Fence::new`] do not, even though they are
    /// the same kind of thing. This is what lets a pin set tell "the same
    /// operation registered twice" from "two operations at once".
    pub fn is_same_operation(&self, other: &Fence) -> bool {
        Arc::ptr_eq(&self.state, &other.state)
    }
}

impl Default for Fence {
    fn default() -> Self {
        Self::new()
    }
}

// This type deliberately has no `Drop` implementation. Completing on drop would
// make a dropped handle claim its device operation finished, and it has not.

/// Which segments an unfinished operation is touching.
///
/// A segment is pinned while **any** operation on it is unfinished, so one
/// segment carries a list of fences rather than one. Two requests can hold the
/// same prefix at once, and the segment must survive until the slower one has
/// finished; keeping only the first fence would hand its pages to collection
/// while the second was still writing them.
///
/// A segment stays pinned until all of its fences complete. Reclamation is a
/// sweep the caller runs, and it only ever removes fences that are already
/// complete, so no call can free a page the device is still writing.
#[derive(Debug, Default)]
pub struct Pins {
    pins: BTreeMap<NodeId, Vec<Fence>>,
    reclaimed: u64,
}

impl Pins {
    /// An empty pin set.
    pub fn new() -> Self {
        Self::default()
    }

    /// Pin every segment in `ids` against `fence`.
    ///
    /// Registering the same fence twice on one segment is idempotent, so a
    /// caller that pins a path and then pins it again does not create a
    /// registration that outlives the operation. A **different** fence always
    /// joins the list, because it is a different operation that has to finish.
    pub fn pin(&mut self, ids: &[NodeId], fence: Fence) {
        for id in ids {
            let holders = self.pins.entry(*id).or_default();
            if holders.iter().any(|held| held.is_same_operation(&fence)) {
                continue;
            }
            holders.push(fence.clone());
        }
    }

    /// Whether `id` is held by at least one operation that has not finished.
    ///
    /// A completed fence stops counting the moment it completes, without
    /// waiting for a sweep. The entries are left in place for the sweep, which
    /// is what lets collection ask this question without a mutable borrow and
    /// without a second call from the caller.
    pub fn is_pinned(&self, id: NodeId) -> bool {
        self.pins
            .get(&id)
            .is_some_and(|holders| holders.iter().any(|fence| !fence.is_complete()))
    }

    /// How many segments are pinned right now.
    pub fn pinned_nodes(&self) -> usize {
        self.pins
            .iter()
            .filter(|(_, holders)| holders.iter().any(|fence| !fence.is_complete()))
            .count()
    }

    /// How many unfinished operations are holding `id`.
    ///
    /// Zero means the segment is free, one means a single operation holds it,
    /// and two or more means the caller has to wait for all of them.
    pub fn holders(&self, id: NodeId) -> usize {
        self.pins.get(&id).map_or(0, |holders| {
            holders.iter().filter(|fence| !fence.is_complete()).count()
        })
    }

    /// Every segment currently pinned, whatever its fences say.
    pub fn pinned_ids(&self) -> Vec<NodeId> {
        self.pins
            .iter()
            .filter(|(_, holders)| holders.iter().any(|fence| !fence.is_complete()))
            .map(|(id, _)| *id)
            .collect()
    }

    /// How many segments have been reclaimed over this pin set's life.
    pub fn reclaimed(&self) -> u64 {
        self.reclaimed
    }

    /// Drop every fence that has completed, and every segment left empty.
    ///
    /// This is the whole reclamation path. A caller runs it as part of a sweep
    /// and needs no separate "release" call of its own. The count is segments,
    /// because a segment is what collection acts on.
    pub fn reclaim(&mut self) -> usize {
        let mut dropped = 0;
        self.pins.retain(|_, holders| {
            holders.retain(|fence| !fence.is_complete());
            if holders.is_empty() {
                dropped += 1;
                return false;
            }
            true
        });
        self.reclaimed += dropped as u64;
        dropped
    }
}

impl fmt::Display for Pins {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{} pinned, {} reclaimed",
            self.pinned_nodes(),
            self.reclaimed
        )
    }
}

#[cfg(test)]
mod tests {
    use super::{Fence, Pins};
    use crate::evict::{collect, stats};
    use crate::namespace::Namespace;
    use crate::page::Page;
    use crate::tree::{NodeId, Tree, TreeError};

    const PAGE: usize = 8;
    /// The checkpoint grid these fixtures sit on.
    const GRID: usize = 24;
    const ROOM: u64 = 1 << 20;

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

    #[test]
    fn a_fence_starts_neither_cancelled_nor_complete() {
        let fence = Fence::new();
        assert!(!fence.is_cancelled());
        assert!(!fence.is_complete());
    }

    #[test]
    fn cancel_does_not_complete() {
        let fence = Fence::new();
        fence.cancel();
        assert!(fence.is_cancelled());
        assert!(
            !fence.is_complete(),
            "a stop is not a finished device operation"
        );
    }

    #[test]
    fn cancel_and_complete_are_both_idempotent() {
        let fence = Fence::new();
        fence.cancel();
        fence.cancel();
        assert!(fence.is_cancelled());
        fence.complete();
        fence.complete();
        assert!(fence.is_complete());
    }

    #[test]
    fn a_clone_shares_one_fence() {
        let fence = Fence::new();
        let clone = fence.clone();
        clone.complete();
        assert!(fence.is_complete(), "one fence, one state");
    }

    #[test]
    fn dropping_an_unfinished_fence_does_not_complete_it() {
        // The pin set keeps a handle, so the operation is still tracked. What
        // the drop must not do is claim the device finished.
        let mut pins = Pins::new();
        let fence = Fence::new();
        pins.pin(&[NodeId::new(1)], fence.clone());
        fence.cancel();
        drop(fence);

        assert!(pins.is_pinned(NodeId::new(1)), "a drop is not completion");
        assert_eq!(pins.reclaim(), 0, "nothing came back");
    }

    #[test]
    fn a_dropped_operation_keeps_its_pages_for_good() {
        // Nothing will ever complete this fence, so the pages are not handed
        // back. That is the safe direction to leak in: the cost is memory a
        // caller can account for, not a page handed to a request that is
        // already running.
        let mut pins = Pins::new();
        let owner = Fence::new();
        pins.pin(&[NodeId::new(1)], owner.clone());
        drop(owner);
        assert!(pins.is_pinned(NodeId::new(1)));
        assert_eq!(pins.reclaim(), 0);
    }

    #[test]
    fn a_cancelled_fence_still_pins() {
        let mut pins = Pins::new();
        let fence = Fence::new();
        pins.pin(&[NodeId::new(1)], fence.clone());
        fence.cancel();

        assert!(pins.is_pinned(NodeId::new(1)), "a stop does not unpin");
        assert_eq!(pins.pinned_nodes(), 1);
        assert_eq!(pins.reclaim(), 0, "nothing is reclaimable yet");
    }

    #[test]
    fn a_completed_fence_stops_pinning_with_no_second_call() {
        let mut pins = Pins::new();
        let fence = Fence::new();
        pins.pin(&[NodeId::new(1)], fence.clone());
        assert!(pins.is_pinned(NodeId::new(1)));

        fence.complete();

        assert!(
            !pins.is_pinned(NodeId::new(1)),
            "completion alone stops the pin"
        );
        assert_eq!(pins.pinned_nodes(), 0);
        assert_eq!(pins.reclaim(), 1, "the sweep clears it");
        assert_eq!(pins.reclaimed(), 1);
    }

    #[test]
    fn the_first_pin_is_the_one_that_has_to_finish() {
        let mut pins = Pins::new();
        let first = Fence::new();
        let second = Fence::new();
        pins.pin(&[NodeId::new(1)], first.clone());
        pins.pin(&[NodeId::new(1)], second.clone());

        second.complete();
        assert!(
            pins.is_pinned(NodeId::new(1)),
            "one holder finishing is not the operation finishing"
        );
        first.complete();
        assert!(!pins.is_pinned(NodeId::new(1)));
    }

    #[test]
    fn an_unpinned_segment_is_not_pinned() {
        let pins = Pins::new();
        assert!(!pins.is_pinned(NodeId::new(7)));
        assert_eq!(pins.pinned_nodes(), 0);
    }

    #[test]
    fn a_pinned_leaf_survives_collection_after_its_lease_is_gone() {
        // The contract in one test: the lease is released, every count is zero,
        // and the pages are still retained because the device has not finished.
        let mut tree = Tree::new(PAGE, GRID);
        tree.insert(&namespace(), &tokens(0, 8), &pages(0, 1))
            .expect("one whole page");
        let root = tree.root_of(&namespace()).expect("a root");
        let leaf = tree.matched_path(&namespace(), &tokens(0, 8))[0];

        let mut pins = Pins::new();
        let fence = Fence::new();
        pins.pin(&[leaf], fence.clone());
        tree.lock(root, &[leaf]);
        tree.unlock(root, leaf).expect("the lease is gone");
        assert_eq!(tree.node(leaf).lock_ref(), 0, "nothing holds a lease");

        // Budget zero would take everything that is not pinned.
        fence.cancel();
        let held = collect(&mut tree, 0, ROOM, 0, |id| pins.is_pinned(id)).expect("a pass");
        assert!(tree.node(leaf).is_live(), "the pin held the pages");
        assert_eq!(held.evicted, 0);
        assert_eq!(
            stats(&tree).pinned_pages,
            0,
            "the tree reports none; the pin set holds them"
        );
    }

    #[test]
    fn completing_the_fence_makes_the_leaf_collectable_on_the_next_sweep() {
        let mut tree = Tree::new(PAGE, GRID);
        tree.insert(&namespace(), &tokens(0, 8), &pages(0, 1))
            .expect("one whole page");
        let leaf = tree.matched_path(&namespace(), &tokens(0, 8))[0];

        let mut pins = Pins::new();
        let fence = Fence::new();
        pins.pin(&[leaf], fence.clone());

        fence.complete();
        pins.reclaim();

        let report = collect(&mut tree, 0, ROOM, 0, |id| pins.is_pinned(id)).expect("a pass");
        assert_eq!(report.evicted, 1, "no extra call was needed to free it");
        assert!(!tree.node(leaf).is_live());
    }

    #[test]
    fn a_pin_set_prints_what_it_is_holding() {
        let mut pins = Pins::new();
        let fence = Fence::new();
        pins.pin(&[NodeId::new(1), NodeId::new(2)], fence.clone());
        assert_eq!(pins.to_string(), "2 pinned, 0 reclaimed");
        fence.complete();
        pins.reclaim();
        assert_eq!(pins.to_string(), "0 pinned, 2 reclaimed");
    }

    #[test]
    fn collecting_an_empty_pin_set_reports_nothing_held() {
        let mut pins = Pins::new();
        assert_eq!(pins.pinned_nodes(), 0);
        assert_eq!(pins.reclaimed(), 0);
        assert_eq!(pins.reclaim(), 0);
    }

    #[test]
    fn a_pinned_leaf_is_skipped_rather_than_silently_dropped() {
        let mut tree = Tree::new(PAGE, GRID);
        tree.insert(&namespace(), &tokens(0, 8), &pages(0, 1))
            .expect("one whole page");
        let leaf = tree.matched_path(&namespace(), &tokens(0, 8))[0];
        let mut pins = Pins::new();
        let fence = Fence::new();
        pins.pin(&[leaf], fence);

        let report = collect(&mut tree, 0, ROOM, 0, |id| pins.is_pinned(id)).expect("a pass");
        assert_eq!(report.evicted, 0);
        assert_eq!(report.skipped, 1, "the report names what it could not take");
        assert!(report.is_over_budget(0));
    }

    #[test]
    fn a_fence_left_over_from_a_finished_operation_never_reappears() {
        // A completed fence stays completed, so a sweep can never unpin and
        // then re-pin the same segment.
        let mut pins = Pins::new();
        let fence = Fence::new();
        fence.complete();
        pins.pin(&[NodeId::new(1)], fence.clone());
        assert!(!pins.is_pinned(NodeId::new(1)));
        assert_eq!(pins.reclaim(), 1);
    }

    #[test]
    fn a_collection_past_a_pinned_leaf_is_still_reported_as_over_budget() {
        let mut tree = Tree::new(PAGE, GRID);
        tree.insert(&namespace(), &tokens(0, 8), &pages(0, 1))
            .expect("one whole page");
        let leaf = tree.matched_path(&namespace(), &tokens(0, 8))[0];
        let mut pins = Pins::new();
        pins.pin(&[leaf], Fence::new());
        let report = collect(&mut tree, 0, ROOM, 0, |id| pins.is_pinned(id)).expect("a pass");
        assert!(report.is_over_budget(0));
        assert_eq!(report.live_bytes, 64);
    }

    #[test]
    fn a_default_fence_is_a_new_unfinished_fence() {
        let fence = Fence::default();
        assert!(!fence.is_complete());
        assert!(!fence.is_cancelled());
    }

    #[test]
    fn a_stale_handle_naming_a_collected_leaf_reports_the_error() {
        // Pins are keyed by handle, so a handle to a collected leaf is simply
        // never queried again rather than corrupting anything.
        let mut tree = Tree::new(PAGE, GRID);
        tree.insert(&namespace(), &tokens(0, 8), &pages(0, 1))
            .expect("one whole page");
        let leaf = tree.matched_path(&namespace(), &tokens(0, 8))[0];
        let mut pins = Pins::new();
        let fence = Fence::new();
        pins.pin(&[leaf], fence.clone());
        fence.complete();
        collect(&mut tree, 0, ROOM, 0, |id| pins.is_pinned(id)).expect("a pass");
        assert!(!tree.node(leaf).is_live());
        assert!(matches!(
            tree.remove_leaf(leaf),
            Err(TreeError::NotALiveLeaf { .. })
        ));
    }

    #[test]
    fn two_operations_on_one_segment_stay_pinned_until_both_complete() {
        let mut pins = Pins::new();
        let first = Fence::new();
        let second = Fence::new();
        pins.pin(&[NodeId::new(1)], first.clone());
        pins.pin(&[NodeId::new(1)], second.clone());

        first.complete();

        assert!(
            pins.is_pinned(NodeId::new(1)),
            "the second operation has not finished, so the pages must stay pinned"
        );
        assert_eq!(pins.reclaim(), 0);
        second.complete();
        assert_eq!(pins.reclaim(), 1, "now, and only now, the node is free");
        assert!(!pins.is_pinned(NodeId::new(1)));
    }

    #[test]
    fn the_same_fence_registered_twice_is_one_registration_and_still_reclaims() {
        let mut pins = Pins::new();
        let fence = Fence::new();
        pins.pin(&[NodeId::new(1)], fence.clone());
        pins.pin(&[NodeId::new(1)], fence.clone());
        fence.complete();
        assert_eq!(
            pins.reclaim(),
            1,
            "one node is one entry however many times the same fence registered"
        );
        assert!(!pins.is_pinned(NodeId::new(1)));
    }
}
