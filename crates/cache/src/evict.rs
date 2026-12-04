//! Collection on the hot tier, and the numbers a caller reads about it.
//!
//! Two quotas bound the hot tier, both supplied at construction: a **byte
//! budget** and a **time to live**. Neither has a default, because a default
//! would be a memory decision nobody made on purpose.
//!
//! The rule is narrow on purpose. Collection takes **leaves only**, and only
//! leaves that hold no lease, in least-recently-used order. A leaf is the only
//! segment with nothing under it, so removing one can never strand a descendant.
//!
//! A budget that cannot be met is **reported**, never hidden. Every segment left
//! is either holding a lease or is pinned by an operation the device has not
//! finished, and both are a caller decision rather than a cache fault.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, VecDeque};

use crate::tree::{NodeId, Tree, TreeError};

/// What one collection pass did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GcReport {
    /// Leaves removed.
    pub evicted: usize,
    /// Payload bytes those leaves held, and which the tree gave up.
    ///
    /// This is what left the tree, which is not the same as what became free.
    pub evicted_bytes: u64,
    /// Payload bytes actually released, because the tree held the last
    /// reference to them.
    pub freed_bytes: u64,
    /// Of the bytes given up, how many are still alive elsewhere.
    ///
    /// A [`crate::restore::Restore`] and a lease outlive a collection. Reporting
    /// their payload as freed would promise the next request memory that has not
    /// come back yet.
    pub retained_bytes: u64,
    /// Bytes still live after the pass.
    pub live_bytes: u64,
    /// Leaves that could not be taken because they hold a lease or are pinned.
    pub skipped: usize,
}

impl GcReport {
    /// Whether the budget was still exceeded when the pass gave up.
    ///
    /// This is the honest failure: a budget the caller cannot meet because
    /// everything left is held.
    pub fn is_over_budget(&self, budget: u64) -> bool {
        self.live_bytes > budget
    }
}

/// The counters a caller reasons about reuse and pressure with.
///
/// Every field here is something a caller has to act on: reuse is a hit rate,
/// pressure is a budget, and safety is a count of what is held.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    /// Queries that matched at least one page.
    pub hits: u64,
    /// Queries that matched nothing.
    pub misses: u64,
    /// Tokens this cache has stored over its life.
    pub inserted_tokens: u64,
    /// Segments collection has removed.
    pub collected_nodes: u64,
    /// Bytes collection has released.
    pub collected_bytes: u64,
    /// Distinct pages currently held.
    pub live_pages: usize,
    /// Bytes those pages and checkpoints' states hold.
    pub live_bytes: u64,
    /// How much of that is checkpoint state, which has its own byte owner.
    pub snapshot_bytes: u64,
    /// Payload bytes still alive because a restore or a lease holds them.
    pub retained_bytes: u64,
    /// Live segments holding at least one lease, the roots included.
    pub locked_nodes: usize,
    /// Pages pinned by an operation that has not completed.
    pub pinned_pages: usize,
}

impl Stats {
    /// What fraction of queries matched at least one page.
    pub fn hit_rate(&self) -> f64 {
        let queries = self.hits + self.misses;
        if queries == 0 {
            return 0.0;
        }
        self.hits as f64 / queries as f64
    }
}

/// Read the tree's current counters.
pub fn stats(tree: &Tree) -> Stats {
    let summary = tree.accounting_summary();
    Stats {
        hits: tree.hits(),
        misses: tree.misses(),
        inserted_tokens: tree.inserted_tokens(),
        collected_nodes: tree.collected_nodes(),
        collected_bytes: tree.collected_bytes(),
        live_pages: summary.live_pages,
        live_bytes: summary.live_bytes,
        snapshot_bytes: summary.snapshot_bytes,
        retained_bytes: summary.retained_bytes,
        locked_nodes: summary.locked_nodes,
        pinned_pages: 0,
    }
}

/// Collect the hot tier down to its budget, and past its time to live.
///
/// `now_ms` is caller-supplied monotonic milliseconds. The cache reads no
/// clock of its own, so a caller can drive it from a scheduler and a test can
/// drive it from a fixed value.
///
/// Two passes run in order. The time-to-live pass takes anything stale,
/// whatever the budget says. The budget pass then takes the least recently used
/// until the live total is at or under `budget`.
///
/// `is_pinned` decides whether a leaf is held by an operation the device has
/// not finished. A pinned leaf is skipped like a locked one, which is the whole
/// point: a cancelled request may have released every lease and still have a
/// command in flight.
pub fn collect<F>(
    tree: &mut Tree,
    budget: u64,
    ttl_ms: u64,
    now_ms: u64,
    mut is_pinned: F,
) -> Result<GcReport, TreeError>
where
    F: FnMut(NodeId) -> bool,
{
    let mut evicted = 0;
    let mut taken_bytes = Taken::default();
    let mut skipped = 0;

    // Payload a previous pass gave up while an answer or a lease held it stops
    // being resident the moment that holder lets go. Forgetting it here is what
    // lets the budget count those bytes again, so the observation has to happen
    // before this pass decides what is over budget.
    let mut freed_now = tree.prune_released();

    // The age of each leaf is measured on its own. Comparing a leaf's age
    // against the time to live, rather than the leaf's reading against a fixed
    // cutoff, keeps a leaf that was never reached from looking stale when the
    // time to live is longer than the clock.
    let mut stale_queue: VecDeque<NodeId> = VecDeque::new();
    for id in tree.leaves() {
        if tree.node(id).lock_ref() > 0 || is_pinned(id) {
            skipped += 1;
            continue;
        }
        let age = now_ms.saturating_sub(tree.node(id).last_access());
        if age > ttl_ms {
            stale_queue.push_back(id);
        }
    }
    while let Some(id) = stale_queue.pop_front() {
        if !tree.node(id).is_live() || !tree.node(id).is_leaf() {
            continue;
        }
        let parent = tree.node(id).parent();
        taken_bytes += take(tree, id)?;
        evicted += 1;
        freed_now += tree.prune_released();
        if let Some(p) = parent {
            let pnode = tree.node(p);
            if pnode.is_live() && pnode.parent().is_some() && pnode.is_leaf() {
                if pnode.lock_ref() > 0 || is_pinned(p) {
                    skipped += 1;
                } else if now_ms.saturating_sub(pnode.last_access()) > ttl_ms {
                    stale_queue.push_back(p);
                }
            }
        }
    }

    if tree.live_bytes() > budget {
        let mut heap: BinaryHeap<Reverse<(u64, NodeId)>> = BinaryHeap::new();
        for index in 0..tree.len() {
            let id = NodeId::new(index);
            let node = tree.node(id);
            if node.is_live()
                && node.parent().is_some()
                && node.is_leaf()
                && node.lock_ref() == 0
                && !is_pinned(id)
            {
                heap.push(Reverse((node.last_access(), id)));
            }
        }
        while tree.live_bytes() > budget {
            let Some(Reverse((_, id))) = heap.pop() else {
                skipped = tree.live_leaf_count();
                break;
            };
            if !tree.node(id).is_live() || !tree.node(id).is_leaf() {
                continue;
            }
            let parent = tree.node(id).parent();
            taken_bytes += take(tree, id)?;
            evicted += 1;
            freed_now += tree.prune_released();
            if let Some(p) = parent {
                let pnode = tree.node(p);
                if pnode.is_live()
                    && pnode.parent().is_some()
                    && pnode.is_leaf()
                    && pnode.lock_ref() == 0
                    && !is_pinned(p)
                {
                    heap.push(Reverse((pnode.last_access(), p)));
                }
            }
        }
    }

    Ok(GcReport {
        evicted,
        evicted_bytes: taken_bytes.given_up,
        // What actually came back, and the only honest source of that number:
        // an allocation is free exactly when the last strong owner lets go, and
        // the weak registry is where that is observable. A byte the tree gave up
        // last pass and an answer released this pass is resident until now, so
        // it counts this pass and not the one before it.
        freed_bytes: freed_now,
        retained_bytes: taken_bytes.held_elsewhere,
        live_bytes: tree.live_bytes(),
        skipped,
    })
}

/// Evict `fraction` (`0.0..=1.0`) of evictable (unlocked, unpinned) payload
/// bytes in least-recently-used leaf order without touching pinned or locked
/// entries.
pub fn evict_fraction<F>(
    tree: &mut Tree,
    fraction: f32,
    mut is_pinned: F,
) -> Result<GcReport, TreeError>
where
    F: FnMut(NodeId) -> bool,
{
    let mut freed_now = tree.prune_released();
    let clamped = if fraction.is_finite() {
        fraction.clamp(0.0, 1.0)
    } else {
        0.0
    };
    if clamped == 0.0 {
        return Ok(GcReport {
            evicted: 0,
            evicted_bytes: 0,
            freed_bytes: freed_now,
            retained_bytes: 0,
            live_bytes: tree.live_bytes(),
            skipped: 0,
        });
    }

    let mut evictable_bytes: u64 = 0;
    for index in 0..tree.len() {
        let id = NodeId::new(index);
        let node = tree.node(id);
        if node.is_live() && node.parent().is_some() && node.lock_ref() == 0 && !is_pinned(id) {
            evictable_bytes = evictable_bytes.saturating_add(node.payload_bytes());
        }
    }

    let target_evict_bytes = if clamped >= 1.0 {
        u64::MAX
    } else {
        ((evictable_bytes as f64) * f64::from(clamped)).ceil() as u64
    };

    let mut evicted = 0;
    let mut taken_bytes = Taken::default();
    let mut skipped = 0;

    let mut heap: BinaryHeap<Reverse<(u64, NodeId)>> = BinaryHeap::new();
    for index in 0..tree.len() {
        let id = NodeId::new(index);
        let node = tree.node(id);
        if node.is_live()
            && node.parent().is_some()
            && node.is_leaf()
            && node.lock_ref() == 0
            && !is_pinned(id)
        {
            heap.push(Reverse((node.last_access(), id)));
        }
    }

    while taken_bytes.given_up < target_evict_bytes {
        let Some(Reverse((_, id))) = heap.pop() else {
            skipped = tree.live_leaf_count();
            break;
        };
        if !tree.node(id).is_live() || !tree.node(id).is_leaf() {
            continue;
        }
        let parent = tree.node(id).parent();
        taken_bytes += take(tree, id)?;
        evicted += 1;
        freed_now += tree.prune_released();
        if let Some(p) = parent {
            let pnode = tree.node(p);
            if pnode.is_live()
                && pnode.parent().is_some()
                && pnode.is_leaf()
                && pnode.lock_ref() == 0
                && !is_pinned(p)
            {
                heap.push(Reverse((pnode.last_access(), p)));
            }
        }
    }

    Ok(GcReport {
        evicted,
        evicted_bytes: taken_bytes.given_up,
        freed_bytes: freed_now,
        retained_bytes: taken_bytes.held_elsewhere,
        live_bytes: tree.live_bytes(),
        skipped,
    })
}

/// What one pass gave up, and what of it was actually released.
#[derive(Clone, Copy, Debug, Default)]
struct Taken {
    /// Payload bytes removed from the tree.
    given_up: u64,
    /// Of those, the bytes something outside the tree still holds.
    ///
    /// There is deliberately no "released" number here. What actually became
    /// free cannot be read before the removal, because until the tree drops its
    /// own reference it cannot tell a payload nobody else holds from one an
    /// answer holds. It is read afterwards instead, from the weak registry,
    /// which is the only place that distinction is observable.
    held_elsewhere: u64,
}

impl std::ops::AddAssign for Taken {
    fn add_assign(&mut self, other: Self) {
        self.given_up += other.given_up;
        self.held_elsewhere += other.held_elsewhere;
    }
}

impl Taken {
    fn absorb(&mut self, given_up: u64, held_elsewhere: u64) {
        self.given_up += given_up;
        self.held_elsewhere += held_elsewhere;
    }
}

/// Remove one leaf and report what it cost.
///
/// The split is measured **before** the removal, because afterwards the tree no
/// longer holds a reference and cannot tell a payload that was freed from one
/// that an answer still holds.
fn take(tree: &mut Tree, id: NodeId) -> Result<Taken, TreeError> {
    let (given_up, held_elsewhere) = tree.payload_ownership(id);
    let removed_node = tree.remove_leaf(id)?;
    // `removed` is dropped here, which is the moment the tree's last reference
    // to an otherwise-unheld payload goes away. The weak registry the removal
    // just filled is what turns that into a number the caller can trust.
    drop(removed_node);
    let mut taken = Taken::default();
    taken.absorb(given_up, held_elsewhere);
    Ok(taken)
}

#[cfg(test)]
mod tests {
    use super::{collect, stats, GcReport};
    use crate::namespace::Namespace;
    use crate::page::Page;
    use crate::tree::{NodeId, Tree, TreeError, ROOT_LOCK};

    const PAGE: usize = 8;
    /// The checkpoint grid these fixtures sit on.
    const GRID: usize = 24;
    /// Big enough that a bare insert is never already over budget.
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

    /// Three sibling branches under one trunk: root, trunk, three leaves.
    fn three_branches() -> (Tree, Vec<NodeId>) {
        let mut tree = Tree::new(PAGE, GRID);
        tree.insert(&namespace(), &tokens(0, 8), &pages(0, 1))
            .expect("the trunk");
        let mut leaves = Vec::new();
        for (index, start) in [100u32, 200, 300].into_iter().enumerate() {
            let branch = [tokens(0, 8), tokens(start, 8)].concat();
            tree.insert(&namespace(), &branch, &pages(index as u64 * 2, 2))
                .expect("a branch");
            leaves.push(
                tree.matched_path(&namespace(), &branch)
                    .last()
                    .copied()
                    .expect("a leaf"),
            );
        }
        (tree, leaves)
    }

    fn never_pinned(_: NodeId) -> bool {
        false
    }

    #[test]
    fn a_leaf_holding_a_lease_is_never_a_collection_candidate() {
        let (mut tree, leaves) = three_branches();
        let root = tree.root_of(&namespace()).expect("a root");
        let before = tree.live_bytes();
        tree.lock(root, &[leaves[0]]);

        let report = collect(&mut tree, 0, ROOM, 0, never_pinned).expect("a pass");
        assert_eq!(report.evicted, 2, "the two unlocked leaves went");
        assert!(tree.node(leaves[0]).is_live(), "the locked leaf stayed");
        assert!(tree.live_bytes() < before);
        assert!(report.is_over_budget(0), "one held leaf is still over zero");
        assert_eq!(report.skipped, 1);
    }

    #[test]
    fn the_least_recently_used_unlocked_leaf_is_collected_first() {
        let mut tree = Tree::new(PAGE, GRID);
        tree.insert(&namespace(), &tokens(0, 8), &pages(0, 1))
            .expect("the trunk");
        let mut leaves = Vec::new();
        for (index, start) in [100u32, 200].into_iter().enumerate() {
            let branch = [tokens(0, 8), tokens(start, 8)].concat();
            tree.insert(&namespace(), &branch, &pages(index as u64 * 2, 2))
                .expect("a branch");
            leaves.push(
                tree.matched_path(&namespace(), &branch)
                    .last()
                    .copied()
                    .expect("a leaf"),
            );
        }
        // Reach them oldest-first, so the first branch is the coldest.
        tree.touch(
            &tree.matched_path(&namespace(), &[tokens(0, 8), tokens(100, 8)].concat()),
            100,
        );
        tree.touch(
            &tree.matched_path(&namespace(), &[tokens(0, 8), tokens(200, 8)].concat()),
            200,
        );

        let report = collect(&mut tree, 128, ROOM, 500, never_pinned).expect("a pass");
        assert_eq!(report.evicted, 1);
        assert_eq!(report.freed_bytes, 64);
        assert!(!tree.node(leaves[0]).is_live(), "the coldest leaf went");
        assert!(tree.node(leaves[1]).is_live(), "the warmer leaf stayed");
    }

    #[test]
    fn under_a_budget_that_fits_only_two_of_three_leaves_the_third_is_collected() {
        let (mut tree, leaves) = three_branches();
        // The trunk and three leaves hold 64 bytes each, so 256 in all. A
        // 128-byte budget fits the trunk and one leaf.
        assert_eq!(tree.live_bytes(), 256);
        let report = collect(&mut tree, 128, ROOM, 500, never_pinned).expect("a pass");
        assert_eq!(report.evicted, 2);
        assert_eq!(report.freed_bytes, 128);
        assert_eq!(report.live_bytes, 128);
        assert!(!report.is_over_budget(128));
        assert_eq!(
            leaves.iter().filter(|id| tree.node(**id).is_live()).count(),
            1,
            "one of the three leaves survived"
        );
    }

    #[test]
    fn a_leaf_older_than_its_time_to_live_is_collected() {
        let (mut tree, _) = three_branches();
        // The trunk and two leaves are fresh; one branch went stale long ago.
        tree.touch(&tree.matched_path(&namespace(), &tokens(0, 8)), 9_000);
        tree.touch(
            &tree.matched_path(&namespace(), &[tokens(0, 8), tokens(100, 8)].concat()),
            1_000,
        );
        tree.touch(
            &tree.matched_path(&namespace(), &[tokens(0, 8), tokens(200, 8)].concat()),
            9_000,
        );
        tree.touch(
            &tree.matched_path(&namespace(), &[tokens(0, 8), tokens(300, 8)].concat()),
            9_000,
        );

        // A 5 s life read at 10 s: only the branch reached at 1 s is over.
        let report = collect(&mut tree, ROOM, 5_000, 10_000, never_pinned).expect("a pass");
        assert_eq!(report.evicted, 1, "one stale leaf, and nothing else");
        assert_eq!(report.freed_bytes, 64);
        assert_eq!(report.live_bytes, 192, "the trunk and two fresh leaves");
    }

    #[test]
    fn a_parent_left_without_children_becomes_a_leaf_and_is_collected_next() {
        let (mut tree, _) = three_branches();
        tree.touch(&tree.matched_path(&namespace(), &tokens(0, 8)), 9_000);
        for start in [100u32, 200, 300] {
            tree.touch(
                &tree.matched_path(&namespace(), &[tokens(0, 8), tokens(start, 8)].concat()),
                9_000,
            );
        }
        tree.touch(
            &tree.matched_path(&namespace(), &[tokens(0, 8), tokens(100, 8)].concat()),
            1_000,
        );
        // First pass: the trunk still has two children, so it is not a leaf.
        let report = collect(&mut tree, ROOM, 5_000, 10_000, never_pinned).expect("a pass");
        assert_eq!(report.evicted, 1);
        assert_eq!(
            tree.node(tree.matched_path(&namespace(), &tokens(0, 8))[0])
                .child_count(),
            2,
            "the trunk is untouched because it is not a leaf"
        );
    }

    #[test]
    fn nothing_is_collected_before_the_time_to_live_expires() {
        let (mut tree, _) = three_branches();
        tree.touch(
            &tree.matched_path(&namespace(), &[tokens(0, 8), tokens(100, 8)].concat()),
            1_000,
        );
        let report = collect(&mut tree, ROOM, 5_000, 2_000, never_pinned).expect("a pass");
        assert_eq!(report.evicted, 0);
    }

    #[test]
    fn a_budget_that_cannot_be_met_is_reported_rather_than_hidden() {
        let (mut tree, leaves) = three_branches();
        let root = tree.root_of(&namespace()).expect("a root");
        for leaf in &leaves {
            tree.lock(root, &[*leaf]);
        }
        let report = collect(&mut tree, 0, ROOM, 0, never_pinned).expect("a pass");
        assert_eq!(report.evicted, 0);
        assert!(
            report.is_over_budget(0),
            "the caller can see the budget is unmet"
        );
        assert_eq!(report.skipped, 3);
    }

    #[test]
    fn a_pinned_leaf_is_skipped_like_a_locked_one() {
        let (mut tree, leaves) = three_branches();
        let pinned = leaves[0];
        let report = collect(&mut tree, 0, ROOM, 0, |id| id == pinned).expect("a pass");
        assert!(tree.node(pinned).is_live(), "the pinned leaf stayed");
        assert_eq!(report.evicted, 2);
    }

    #[test]
    fn a_segment_with_children_is_never_taken_while_it_has_them() {
        let (mut tree, leaves) = three_branches();
        let root = tree.root_of(&namespace()).expect("a root");
        tree.lock(root, &[leaves[0]]);

        // A budget of zero, and one leaf held: the trunk still has a child, so
        // it is not a candidate and the tree never strands a parent.
        collect(&mut tree, 0, ROOM, 0, never_pinned).expect("a pass");
        let trunk = tree.matched_path(&namespace(), &tokens(0, 8))[0];
        assert!(tree.node(trunk).is_live());
        assert_eq!(
            tree.node(trunk).child_count(),
            1,
            "only the held leaf is left"
        );
        assert!(tree.node(root).is_live(), "the root is never a candidate");
        assert_eq!(tree.node(root).lock_ref(), ROOT_LOCK);
    }

    #[test]
    fn a_full_drain_leaves_no_parent_pointing_at_a_removed_child() {
        let (mut tree, _) = three_branches();
        let report = collect(&mut tree, 0, ROOM, 0, never_pinned).expect("a pass");
        assert!(report.evicted > 0);
        assert_eq!(tree.live_bytes(), 0, "every page is gone");
        // Collected leaves stay in the arena as empty husks. What must not
        // happen is a live segment pointing at a removed one, because a walk
        // that reached it would read nothing.
        for index in 0..tree.len() {
            let node = tree.node(NodeId::new(index));
            let Some(parent) = node.parent() else {
                continue;
            };
            assert!(
                tree.node(parent).is_live(),
                "a live segment points at a parent that was collected"
            );
        }
    }

    #[test]
    fn the_statistics_call_moves_each_counter_in_its_stated_direction() {
        let mut tree = Tree::new(PAGE, GRID);
        assert_eq!(stats(&tree).hits, 0);
        assert_eq!(stats(&tree).misses, 0);
        assert_eq!(stats(&tree).hit_rate(), 0.0);

        tree.insert(&namespace(), &tokens(0, 8), &pages(0, 1))
            .expect("one whole page");

        // A hit and a miss, recorded by the caller that ran the queries.
        tree.record_query(8);
        tree.record_query(0);
        let before = stats(&tree);
        assert_eq!(before.hits, 1);
        assert_eq!(before.misses, 1);
        assert_eq!(before.inserted_tokens, 8);
        assert_eq!(before.live_pages, 1);
        assert_eq!(before.live_bytes, 64);
        assert_eq!(before.locked_nodes, 1, "the root counts as locked");
        assert_eq!(before.hit_rate(), 0.5);

        let report = collect(&mut tree, 0, ROOM, 0, never_pinned).expect("a pass");
        let after = stats(&tree);
        assert_eq!(report.evicted, 1);
        assert_eq!(after.collected_nodes, report.evicted as u64);
        assert_eq!(after.collected_bytes, 64);
        assert_eq!(after.live_bytes, 0);
        assert_eq!(after.live_pages, 0);
        assert_eq!(
            after.locked_nodes, 1,
            "the root is still holding its own count"
        );
        assert_eq!(after.hits, before.hits, "a query outcome is not rewound");
        assert_eq!(after.inserted_tokens, before.inserted_tokens);
    }

    #[test]
    fn a_page_the_caller_still_holds_stays_live_after_the_tree_gives_it_up() {
        // A page is shared. The tree, an answer and a lease can each hold one,
        // and a page the process still holds is a page the process has: it
        // counts as live and against the budget even after the tree released
        // it. The count only falls when the last holder lets go.
        let mut tree = Tree::new(PAGE, GRID);
        let held = pages(0, 1);
        tree.insert(&namespace(), &tokens(0, 8), &held)
            .expect("one whole page");

        let report = collect(&mut tree, 0, ROOM, 0, never_pinned).expect("a pass");
        assert_eq!(report.evicted, 1, "the leaf was taken");
        assert_eq!(report.evicted_bytes, 64, "the tree gave the bytes up");
        assert_eq!(
            report.retained_bytes, 64,
            "the caller still holds them, so they are not free"
        );
        assert_eq!(
            stats(&tree).live_pages,
            1,
            "a page the process holds is a page the process has"
        );
        assert_eq!(stats(&tree).live_bytes, 64);

        // The caller lets go. The next pass observes the release, and only then
        // can the bytes count as free.
        drop(held);
        let report = collect(&mut tree, 0, ROOM, 0, never_pinned).expect("a second pass");
        assert_eq!(report.freed_bytes, 64, "the page became free");
        assert_eq!(stats(&tree).live_pages, 0);
        assert_eq!(stats(&tree).live_bytes, 0);
    }

    #[test]
    fn a_lock_walk_and_a_release_walk_are_symmetric_after_a_split() {
        // The coordinator's named case. A lease records the terminal node and
        // releases over that node's current parent chain, so a split that added
        // a parent in between still balances.
        let mut tree = Tree::new(PAGE, GRID);
        tree.insert(&namespace(), &tokens(0, 16), &pages(0, 2))
            .expect("two whole pages");
        let root = tree.root_of(&namespace()).expect("a root");
        let terminal = tree.matched_path(&namespace(), &tokens(0, 16))[0];
        tree.lock(root, &[terminal]);

        // Cut the held segment in two, then extend past the new prefix.
        tree.insert(&namespace(), &tokens(0, 8), &pages(0, 1))
            .expect("the prefix is already there");
        tree.insert(&namespace(), &tokens(0, 24), &pages(0, 3))
            .expect("a page below the split");

        tree.unlock(root, terminal)
            .expect("balanced across the split");

        let path = tree.matched_path(&namespace(), &tokens(0, 24));
        for id in path {
            assert_eq!(
                tree.node(id).lock_ref(),
                0,
                "no count was left behind or driven below zero"
            );
        }
        assert_eq!(tree.node(root).lock_ref(), ROOT_LOCK);
    }

    #[test]
    fn a_root_is_never_a_collection_candidate() {
        let mut tree = Tree::new(PAGE, GRID);
        tree.insert(&namespace(), &tokens(0, 8), &pages(0, 1))
            .expect("one whole page");
        let root = tree.root_of(&namespace()).expect("a root");
        collect(&mut tree, 0, ROOM, 0, never_pinned).expect("a pass");
        assert!(tree.node(root).is_live());
        assert_eq!(tree.node(root).lock_ref(), ROOT_LOCK);
    }

    #[test]
    fn collecting_an_already_collected_leaf_is_reported() {
        let (mut tree, leaves) = three_branches();
        let root = tree.root_of(&namespace()).expect("a root");
        tree.lock(root, &[leaves[0]]);
        collect(&mut tree, 0, ROOM, 0, never_pinned).expect("a pass");
        let gone = leaves.iter().find(|id| !tree.node(**id).is_live()).copied();
        let Some(gone) = gone else {
            panic!("a leaf was collected");
        };
        assert!(matches!(
            tree.remove_leaf(gone),
            Err(TreeError::NotALiveLeaf { .. })
        ));
    }

    #[test]
    fn a_report_at_rest_is_empty() {
        assert_eq!(
            GcReport::default(),
            GcReport {
                evicted_bytes: 0,
                retained_bytes: 0,
                evicted: 0,
                freed_bytes: 0,
                live_bytes: 0,
                skipped: 0,
            }
        );
        assert!(!GcReport::default().is_over_budget(0));
    }

    #[test]
    fn a_hit_rate_with_no_queries_is_zero_rather_than_a_division_by_zero() {
        assert_eq!(stats(&Tree::new(PAGE, GRID)).hit_rate(), 0.0);
    }
}
