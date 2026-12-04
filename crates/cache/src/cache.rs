//! The one surface a caller codes against.
//!
//! [`PrefixCache`] is the whole cycle in order: admit, fill, store, match,
//! lock, resume, release, collect. Every part below is a thin binding over a
//! policy that lives in its own module and is tested on its own; this file only
//! decides what a caller may do and in what order.

use crate::admission::{AdmissionError, PeakRequest, Reservation};
use crate::cold::{ColdError, ColdEvent, ColdRestore, ColdTier, RestorePoint};
use crate::evict::{self, GcReport, Stats};
use crate::fence::{Fence, Pins};
use crate::namespace::Namespace;
use crate::page::PageRef;
use crate::restore::{restore_for, Restore, Snapshot, SnapshotError};
use crate::tree::{Inserted, NodeId, Tree, TreeError};
use crate::CacheConfig;

/// Why an operation on the cache could not be served.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CacheError {
    /// The tree refused. A page count that does not cover the tokens, a run
    /// under one page, or a release with no count to drop.
    Tree(TreeError),
    /// A snapshot could not be recorded. An off-grid depth, a missing half of
    /// the gated-delta state, or a depth no stored segment ends on.
    Snapshot(SnapshotError),
    /// A request was refused admission.
    Admission(AdmissionError),
}

impl std::fmt::Display for CacheError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Tree(error) => write!(formatter, "tree: {error}"),
            Self::Snapshot(error) => write!(formatter, "snapshot: {error}"),
            Self::Admission(error) => write!(formatter, "admission: {error}"),
        }
    }
}

impl std::error::Error for CacheError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Tree(error) => Some(error),
            Self::Snapshot(error) => Some(error),
            Self::Admission(error) => Some(error),
        }
    }
}

impl From<TreeError> for CacheError {
    fn from(error: TreeError) -> Self {
        Self::Tree(error)
    }
}

impl From<SnapshotError> for CacheError {
    fn from(error: SnapshotError) -> Self {
        Self::Snapshot(error)
    }
}

impl From<AdmissionError> for CacheError {
    fn from(error: AdmissionError) -> Self {
        Self::Admission(error)
    }
}

/// The cache.
///
/// One namespace-partitioned radix tree, the pinned segments its unfinished
/// operations are touching, and the two quotas that bound it. Nothing here
/// touches a device, a disk or a model.
#[derive(Debug)]
pub struct PrefixCache {
    config: CacheConfig,
    tree: Tree,
    pins: Pins,
    next_lease: u64,
}

/// A held prefix.
///
/// This handle is **move-only**. [`PrefixCache::release`] takes it by value and
/// the type deliberately derives neither `Clone` nor `Copy`, because a copyable
/// handle would let one hold be released twice: the first release would drop
/// the count, and the second would drop a count that some *other* live lease on
/// the same segment is still relying on. Making the handle move-only turns that
/// from a lock that leaks or frees early into a question that does not compile.
///
/// Two distinct leases on the same segment are still two holds, and each is
/// released exactly once.
#[derive(Debug, PartialEq, Eq)]
pub struct PrefixLease {
    id: u64,
    root: NodeId,
    terminal: NodeId,
}

impl PrefixLease {
    /// This lease's number.
    pub fn id(&self) -> u64 {
        self.id
    }
}

impl PrefixCache {
    /// A cache shaped by `config`.
    ///
    /// # Errors
    ///
    /// Returns [`crate::ConfigError`] when the configuration has no checkpoint
    /// grid, which is the one thing that has to be settled before any tree can
    /// hold a snapshot.
    pub fn new(config: CacheConfig) -> Result<Self, crate::ConfigError> {
        Ok(Self {
            tree: Tree::new(config.page_size(), config.grid()),
            config,
            pins: Pins::new(),
            next_lease: 0,
        })
    }

    /// The configuration this cache was built with.
    pub fn config(&self) -> &CacheConfig {
        &self.config
    }

    /// Reserve the worst-case peak for a request.
    ///
    /// Kept here so a caller has one object to hold, but the gate itself is
    /// independent of the tree: a reservation does not need a cache to exist.
    pub fn admit(
        admission: &mut crate::admission::Admission,
        session: crate::admission::SessionId,
        request: PeakRequest,
    ) -> Result<Reservation, AdmissionError> {
        admission.reserve(session, request)
    }

    /// Store `tokens` and their pages, with an optional gated-delta snapshot.
    ///
    /// The snapshot's depth is checked against the checkpoint grid **before**
    /// anything is written, so a refused snapshot leaves the tree untouched.
    ///
    /// # Errors
    ///
    /// Returns [`CacheError::Tree`] when the pages do not cover the tokens, and
    /// [`CacheError::Snapshot`] when a snapshot is off the grid, deeper than the
    /// stored tokens, or lands where no segment ends.
    pub fn insert(
        &mut self,
        namespace: &Namespace,
        tokens: &[u32],
        pages: &[PageRef],
        snapshot: Option<Snapshot>,
    ) -> Result<Inserted, CacheError> {
        let page_size = self.config.page_size();
        let storeable = tokens.len() / page_size * page_size;
        if let Some(snapshot) = &snapshot {
            Snapshot::check_depth(snapshot.depth(), self.config.grid(), storeable)?;
            // No segment ever ends at the root's own depth, so a checkpoint
            // there could not be attached however the tree was built. Refusing it
            // here keeps the tree unchanged; attaching after the insert reports
            // the same error on a tree that has already moved.
            if snapshot.depth() == 0 {
                return Err(CacheError::Snapshot(SnapshotError::NotASegmentEnd {
                    depth: 0,
                }));
            }
        }

        let inserted = self.tree.insert(namespace, tokens, pages)?;
        if let Some(snapshot) = snapshot {
            let path = self
                .tree
                .matched_path(namespace, &tokens[..snapshot.depth()]);
            self.tree.attach_snapshot(&path, snapshot)?;
        }
        Ok(inserted)
    }

    /// Attach an additional intermediate recurrent snapshot along an already
    /// stored token run, splitting the segment at `snapshot.depth()` if needed.
    ///
    /// Returns `Ok(true)` when the snapshot was attached, or `Ok(false)` when
    /// that boundary already held a snapshot (leaving the existing snapshot
    /// intact).
    ///
    /// # Errors
    ///
    /// Returns [`CacheError::Snapshot`] when the depth is off the grid, is `0`,
    /// exceeds `tokens`, or when `tokens[..snapshot.depth()]` is not currently
    /// stored under `namespace`.
    pub fn attach_checkpoint(
        &mut self,
        namespace: &Namespace,
        tokens: &[u32],
        snapshot: Snapshot,
    ) -> Result<bool, CacheError> {
        let page_size = self.config.page_size();
        let storeable = tokens.len() / page_size * page_size;
        let depth = snapshot.depth();
        Snapshot::check_depth(depth, self.config.grid(), storeable)?;
        if depth == 0 {
            return Err(CacheError::Snapshot(SnapshotError::NotASegmentEnd {
                depth: 0,
            }));
        }
        if self.tree.matched_tokens(namespace, &tokens[..depth]) < depth {
            return Err(CacheError::Snapshot(SnapshotError::NotASegmentEnd {
                depth,
            }));
        }
        self.tree.split_at_match(namespace, &tokens[..depth]);
        let path = self.tree.matched_path(namespace, &tokens[..depth]);
        if path.last().is_some_and(|id| {
            self.tree.node(*id).depth() == depth && self.tree.node(*id).snapshot().is_some()
        }) {
            return Ok(false);
        }
        self.tree.attach_snapshot(&path, snapshot)?;
        Ok(true)
    }

    /// Read-only count of cached prefix tokens matching `tokens`, for
    /// cache-aware request scheduling without mutating tree state or stats.
    pub fn match_depth_hint(&self, namespace: &Namespace, tokens: &[u32]) -> usize {
        self.tree.matched_tokens(namespace, tokens)
    }

    /// Stamp `now_ms` on every stored segment along `tokens` so newly inserted
    /// branches are not treated as expired (`last_access == 0`) by subsequent
    /// [`PrefixCache::gc`] passes.
    pub fn touch(&mut self, namespace: &Namespace, tokens: &[u32], now_ms: u64) {
        let path = self.tree.matched_path(namespace, tokens);
        self.tree.touch(&path, now_ms);
    }

    /// Read-only exact longest common token prefix length in the radix tree
    /// for `tokens` under `namespace`.
    pub fn lcp_tokens(&self, namespace: &Namespace, tokens: &[u32]) -> usize {
        self.tree.lcp_tokens(namespace, tokens)
    }

    /// Find the longest stored prefix of `tokens`.
    ///
    /// The answer states four separate things: how far the key-value track
    /// reaches, which pages carry it, how far the gated-delta track reaches,
    /// and how many tokens have to run to close the gap.
    ///
    /// `now_ms` is caller-supplied monotonic milliseconds, stamped on the path
    /// so collection can order it. The same clock [`PrefixCache::gc`] reads.
    pub fn match_prefix(&mut self, namespace: &Namespace, tokens: &[u32], now_ms: u64) -> Restore {
        // A match ending inside a segment splits it, so the segment the answer
        // names really ends where the answer says. The split shares page
        // ownership and inherits the lock count, so this changes the shape of the
        // tree by one segment and nothing else.
        self.tree.split_at_match(namespace, tokens);
        let restore = restore_for(&self.tree, namespace, tokens);
        self.tree.record_query(restore.matched_tokens());
        self.tree.touch(restore.path(), now_ms);
        restore
    }

    /// Hold `matched` against collection.
    ///
    /// The lease records the deepest segment of the match. A release walks that
    /// segment's **current** parent chain, so a split that happened in between is
    /// counted correctly.
    pub fn lock(&mut self, matched: &Restore) -> PrefixLease {
        let Some(root) = self.tree.root_of(matched.namespace()) else {
            // A restore that matched nothing still names its namespace, and an
            // empty path has nothing to lock.
            return PrefixLease {
                id: self.next_lease,
                root: NodeId::new(0),
                terminal: NodeId::new(0),
            };
        };
        let terminal = matched.terminal().unwrap_or(root);
        self.tree.lock(root, matched.path());
        self.next_lease += 1;
        PrefixLease {
            id: self.next_lease,
            root,
            terminal,
        }
    }

    /// Let `matched` go, against an operation the device has not finished.
    ///
    /// The returned fence is the only thing that can end the operation. Dropping
    /// it does not, which is the point: a cancelled request can still have a
    /// command in flight.
    pub fn begin_operation(&mut self, matched: &Restore) -> Fence {
        let fence = Fence::new();
        self.pins.pin(matched.path(), fence.clone());
        fence
    }

    /// Drop the hold `lease` took.
    ///
    /// # Errors
    ///
    /// Returns [`CacheError::Tree`] when a segment on the walk was not holding
    /// a count, which would mean the counts had already drifted.
    pub fn release(&mut self, lease: PrefixLease) -> Result<(), CacheError> {
        self.tree.unlock(lease.root, lease.terminal)?;
        Ok(())
    }

    /// Collect down to the budget, and past the time to live.
    ///
    /// Reclaims completed fences first, so pages whose device operation has
    /// finished are collectable in this same pass. `now_ms` is caller-supplied
    /// monotonic milliseconds; this cache reads no clock of its own.
    ///
    /// # Errors
    ///
    /// Returns [`CacheError::Tree`] when the tree refused a removal.
    pub fn gc(&mut self, now_ms: u64) -> Result<GcReport, CacheError> {
        self.gc_with_headroom(now_ms, 0)
    }

    /// Collect down to `hot_bytes.saturating_sub(headroom_bytes)`, and past
    /// the time to live, so an incoming payload of `headroom_bytes` fits within
    /// `hot_bytes`.
    pub fn gc_with_headroom(
        &mut self,
        now_ms: u64,
        headroom_bytes: u64,
    ) -> Result<GcReport, CacheError> {
        self.pins.reclaim();
        let target_budget = self.config.hot_bytes().saturating_sub(headroom_bytes);
        evict::collect(
            &mut self.tree,
            target_budget,
            self.config.ttl_ms(),
            now_ms,
            |id| self.pins.is_pinned(id),
        )
        .map_err(CacheError::Tree)
    }

    /// Collect down to `hot_bytes.saturating_sub(headroom_bytes)`, and past
    /// the time to live, while preserving every segment along
    /// `self.tree.matched_path(namespace, tokens)` so extending or checkpointing
    /// a prefix never evicts its own ancestor chain.
    pub fn gc_with_headroom_preserving(
        &mut self,
        now_ms: u64,
        headroom_bytes: u64,
        namespace: &Namespace,
        tokens: &[u32],
    ) -> Result<GcReport, CacheError> {
        self.pins.reclaim();
        let preserved = self.tree.matched_path(namespace, tokens);
        let target_budget = self.config.hot_bytes().saturating_sub(headroom_bytes);
        evict::collect(
            &mut self.tree,
            target_budget,
            self.config.ttl_ms(),
            now_ms,
            |id| self.pins.is_pinned(id) || preserved.contains(&id),
        )
        .map_err(CacheError::Tree)
    }

    /// Proactively evict `fraction` (`0.0..=1.0`) of evictable (unpinned,
    /// unlocked) hot cache entries in LRU order.
    pub fn evict_fraction(&mut self, fraction: f32) -> Result<GcReport, CacheError> {
        self.pins.reclaim();
        evict::evict_fraction(&mut self.tree, fraction, |id| self.pins.is_pinned(id))
            .map_err(CacheError::Tree)
    }

    /// The counters a caller reasons about reuse and pressure with.
    pub fn stats(&self) -> Stats {
        let mut reported = evict::stats(&self.tree);
        reported.pinned_pages = self
            .pins
            .pinned_ids()
            .iter()
            .map(|id| self.tree.node(*id).pages().len())
            .sum();
        reported
    }

    /// The pinned segments an unfinished operation is touching.
    pub fn pinned(&self) -> &Pins {
        &self.pins
    }

    // -- the cold tier ------------------------------------------------------
    //
    // Both of these are bindings, in the same sense as everything above: the
    // reliability lives in `cold`, and these only decide what a caller may hand
    // it and in what order. Neither performs a disk operation. Both hand work to
    // the cold worker, and the scheduler's `tick` is where results arrive, so
    // nothing a decode step does blocks on the disk.

    /// Offer a match for persistence to the cold tier.
    ///
    /// The disk quota is reserved **before** the restore point is built, from
    /// the parts this match already holds, so a tier that cannot afford the
    /// write never allocates one.
    ///
    /// Returns a ticket the caller matches against the events
    /// [`ColdTier::tick`] delivers.
    ///
    /// # Errors
    ///
    /// Propagates whatever the cold tier refused by: a point below its minimum
    /// restore depth, a reservation the quota cannot cover, or a queue already
    /// full. A refusal here disturbs nothing: the match and its pages are the
    /// caller's and stay exactly as they were.
    /// `tokens` is the query the match came from, which the caller already has:
    /// a [`Restore`] holds the matched token **count** and its pages, not the
    /// token ids, because the hot tier never needs to re-read them.
    ///
    /// # Errors
    ///
    /// Propagates [`ColdError::TokensDiffer`] when the count does not fit the
    /// query the caller passed, so a mismatch is named rather than sliced.
    pub fn persist_cold(
        &self,
        cold: &mut ColdTier,
        matched: &Restore,
        tokens: &[u32],
        now_ms: u64,
    ) -> Result<u64, ColdError> {
        let depth = matched.matched_tokens();
        if depth > tokens.len() {
            return Err(ColdError::TokensDiffer { depth });
        }
        let matched_tokens = &tokens[..depth];
        let pages = matched.pages();
        // The payload and the record that names it are both this tier's files,
        // so the quota has to cover both.
        let demand = RestorePoint::disk_demand_of(
            matched.namespace(),
            matched_tokens.len(),
            pages,
            matched.snapshot(),
        );
        let reservation = cold.reserve(demand)?;
        let point = RestorePoint::new(
            matched.namespace(),
            matched_tokens,
            pages,
            matched.snapshot().cloned(),
            self.config.page_size(),
            self.config.grid(),
        )?;
        cold.submit(point, reservation, now_ms)
    }

    /// Ask the cold tier whether a deeper prefix of `tokens` survives on disk.
    ///
    /// Returns a ticket for the adoption. The answer arrives through
    /// [`ColdTier::tick`] as a [`ColdRestore`] this cache's own types speak, so a
    /// caller does not re-implement the verification or the fallback.
    ///
    /// # Errors
    ///
    /// Propagates whatever the cold tier refused by: an off tier, or a queue
    /// already full.
    pub fn adopt_cold(
        &self,
        cold: &mut ColdTier,
        namespace: &Namespace,
        tokens: &[u32],
        now_ms: u64,
    ) -> Result<u64, ColdError> {
        cold.adopt(namespace, tokens, now_ms)
    }

    /// The cold tier's answer to a request, if one has arrived.
    ///
    /// A convenience for a caller that holds one outstanding adoption and wants
    /// the answer rather than the ticket.
    pub fn take_cold_restore(events: &[ColdEvent]) -> Option<&ColdRestore> {
        events.iter().rev().find_map(|event| match event {
            ColdEvent::Adopted { restore, .. } => Some(restore.as_ref()),
            _ => None,
        })
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64 as Seq, Ordering as SeqOrder};

    use super::{CacheError, ColdError, ColdEvent, PrefixCache};
    use crate::cold::ColdConfig;
    use crate::namespace::Namespace;
    use crate::page::Page;
    use crate::restore::{GatedDelta, Snapshot, SnapshotError};
    use crate::CacheConfig;

    const PAGE: usize = 8;
    const CHUNK: usize = 12;
    const GRID: usize = 24;
    const NOW: u64 = 1_000;

    fn namespace() -> Namespace {
        Namespace::new("qwen3.5-27b", "affine4-g64", "gdn48-full16").with_salt("agent-a")
    }

    fn pages(count: usize) -> Vec<crate::page::PageRef> {
        (0..count as u64)
            .map(|id| Page::new(id, vec![id as u8; 64]))
            .collect()
    }

    fn tokens(count: usize) -> Vec<u32> {
        (0..count as u32).map(|offset| 1000 + offset).collect()
    }

    fn state() -> GatedDelta {
        GatedDelta {
            convolution: vec![1; 8],
            recurrent: vec![2; 24],
        }
    }

    fn cache() -> PrefixCache {
        PrefixCache::new(CacheConfig::new(PAGE, CHUNK, 1 << 20, 60_000).expect("legal"))
            .expect("built")
    }

    #[test]
    fn an_off_grid_snapshot_is_refused_before_the_tree_is_touched() {
        let mut cache = cache();
        // Depth 16 is a whole number of pages but falls inside a chunk.
        let refused = cache.insert(
            &namespace(),
            &tokens(24),
            &pages(3),
            Some(Snapshot::complete(16, state())),
        );
        assert_eq!(
            refused.unwrap_err(),
            CacheError::Snapshot(SnapshotError::Misaligned {
                depth: 16,
                grid: GRID
            })
        );
        assert_eq!(
            cache
                .match_prefix(&namespace(), &tokens(24), NOW)
                .matched_tokens(),
            0,
            "a refused snapshot must not have stored the tokens either"
        );
    }

    #[test]
    fn a_snapshot_deeper_than_the_stored_run_is_refused() {
        let mut cache = cache();
        let refused = cache.insert(
            &namespace(),
            &tokens(24),
            &pages(3),
            Some(Snapshot::complete(48, state())),
        );
        assert!(matches!(
            refused,
            Err(CacheError::Snapshot(SnapshotError::BeyondStored { .. }))
        ));
    }

    #[test]
    fn a_snapshot_on_the_grid_is_accepted_and_answered() {
        let mut cache = cache();
        cache
            .insert(
                &namespace(),
                &tokens(48),
                &pages(6),
                Some(Snapshot::complete(24, state())),
            )
            .expect("twenty-four is on the grid");
        let matched = cache.match_prefix(&namespace(), &tokens(48), NOW);
        assert_eq!(matched.snapshot_depth(), Some(24));
        assert_eq!(matched.replay_tokens(), 24);
    }

    #[test]
    fn locking_and_releasing_an_empty_match_is_safe() {
        let mut cache = cache();
        let matched = cache.match_prefix(&namespace(), &tokens(16), NOW);
        assert!(!matched.is_hit());
        let lease = cache.lock(&matched);
        cache.release(lease).expect("an empty match holds nothing");
    }

    #[test]
    fn a_lease_is_move_only_so_it_cannot_be_released_twice() {
        // There is no runtime assertion here on purpose. `PrefixLease` derives
        // neither `Clone` nor `Copy`, so releasing the same handle twice is a
        // move-after-use and does not compile. This pins what remains: one
        // lock, one release, and a lease that carries its own identity.
        let mut cache = cache();
        cache
            .insert(&namespace(), &tokens(8), &pages(1), None)
            .expect("one page");
        let matched = cache.match_prefix(&namespace(), &tokens(8), NOW);
        let lease = cache.lock(&matched);
        assert_ne!(lease.id(), 0, "a lease has an identity");
        cache.release(lease).expect("balanced");
    }

    #[test]
    fn a_different_salt_sees_nothing_through_the_surface() {
        let mut cache = cache();
        cache
            .insert(&namespace(), &tokens(24), &pages(3), None)
            .expect("stored");
        let other =
            Namespace::new("qwen3.5-27b", "affine4-g64", "gdn48-full16").with_salt("agent-b");
        let matched = cache.match_prefix(&other, &tokens(24), NOW);
        assert!(!matched.is_hit());
        assert_eq!(matched.matched_tokens(), 0);
    }

    #[test]
    fn a_query_and_a_miss_are_counted_separately_at_the_surface() {
        let mut cache = cache();
        cache
            .insert(&namespace(), &tokens(8), &pages(1), None)
            .expect("stored");
        cache.match_prefix(&namespace(), &tokens(8), NOW);
        // A run that shares no first page with what is stored.
        let elsewhere: Vec<u32> = (0..8u32).map(|offset| 50_000 + offset).collect();
        cache.match_prefix(&namespace(), &elsewhere, NOW);
        let reported = cache.stats();
        assert_eq!(reported.hits, 1);
        assert_eq!(reported.misses, 1);
        assert_eq!(reported.hit_rate(), 0.5);
    }

    #[test]
    fn a_matched_prefix_is_reported_as_live_bytes_and_pages() {
        let mut cache = cache();
        cache
            .insert(&namespace(), &tokens(48), &pages(6), None)
            .expect("stored");
        let reported = cache.stats();
        assert_eq!(reported.live_pages, 6);
        assert_eq!(reported.live_bytes, 384);
        assert_eq!(reported.inserted_tokens, 48);
    }

    #[test]
    fn a_fence_pins_the_pages_of_the_match_it_came_from() {
        let mut cache = cache();
        cache
            .insert(&namespace(), &tokens(48), &pages(6), None)
            .expect("stored");
        let matched = cache.match_prefix(&namespace(), &tokens(48), NOW);
        let fence = cache.begin_operation(&matched);
        assert_eq!(cache.stats().pinned_pages, 6);

        fence.complete();
        cache.gc(NOW).expect("a pass");
        assert_eq!(cache.stats().pinned_pages, 0, "the sweep reclaimed it");
    }

    #[test]
    fn a_cancelled_fence_keeps_reporting_its_pages_as_pinned() {
        let mut cache = cache();
        cache
            .insert(&namespace(), &tokens(48), &pages(6), None)
            .expect("stored");
        let matched = cache.match_prefix(&namespace(), &tokens(48), NOW);
        let fence = cache.begin_operation(&matched);
        fence.cancel();
        cache.gc(NOW).expect("a pass");
        assert_eq!(cache.stats().pinned_pages, 6, "a cancel is not completion");
    }

    #[test]
    fn the_cache_reports_the_configuration_it_was_built_with() {
        let cache = cache();
        assert_eq!(cache.config().page_size(), PAGE);
        assert_eq!(cache.config().gdn_chunk(), CHUNK);
        assert_eq!(cache.config().grid(), GRID);
    }

    #[test]
    fn two_leases_on_one_segment_release_independently() {
        // Two requests holding the same prefix is two holds on one segment.
        // Releasing one must leave the other's count alone, which is what a
        // copied handle used to break.
        let mut cache = cache();
        cache
            .insert(&namespace(), &tokens(8), &pages(1), None)
            .expect("stored");
        let matched = cache.match_prefix(&namespace(), &tokens(8), NOW);

        let first = cache.lock(&matched);
        let second = cache.lock(&matched);

        cache.release(first).expect("the first hold is gone");
        cache
            .release(second)
            .expect("the second hold is still there and balances");
    }

    #[test]
    fn an_in_segment_partial_match_is_floored_and_answers_its_pages() {
        let mut cache = cache();
        cache
            .insert(&namespace(), &tokens(16), &pages(2), None)
            .expect("two whole pages");
        // One page of a two-page segment.
        let matched = cache.match_prefix(&namespace(), &tokens(8), NOW);
        assert_eq!(matched.matched_tokens(), 8, "floored to the page boundary");
        assert_eq!(matched.pages().len(), 1, "and it answers only that page");
        assert_eq!(matched.replay_tokens(), 8, "no snapshot, so all of it runs");
    }

    #[test]
    fn a_match_under_one_page_reports_nothing() {
        let mut cache = cache();
        cache
            .insert(&namespace(), &tokens(16), &pages(2), None)
            .expect("two whole pages");
        let matched = cache.match_prefix(&namespace(), &tokens(7), NOW);
        assert!(!matched.is_hit());
        assert_eq!(matched.matched_tokens(), 0);
        assert!(matched.pages().is_empty());
    }

    #[test]
    fn a_split_on_insert_keeps_the_lock_and_release_symmetric() {
        let mut cache = cache();
        cache
            .insert(&namespace(), &tokens(16), &pages(2), None)
            .expect("two whole pages");
        let deep = cache.match_prefix(&namespace(), &tokens(16), NOW);
        let lease = cache.lock(&deep);

        // An insert that stops inside the held segment splits it.
        cache
            .insert(&namespace(), &tokens(8), &pages(1), None)
            .expect("the shorter prefix is already there");
        cache
            .insert(&namespace(), &tokens(24), &pages(3), None)
            .expect("a page below the split");

        cache.release(lease).expect("balanced across the split");
        assert_eq!(
            cache
                .match_prefix(&namespace(), &tokens(24), NOW)
                .matched_tokens(),
            24
        );
    }

    #[test]
    fn a_snapshot_boundary_is_answered_from_complete_checkpoints_only() {
        let mut cache = cache();
        cache
            .insert(
                &namespace(),
                &tokens(48),
                &pages(6),
                Some(Snapshot::complete(24, state())),
            )
            .expect("a complete checkpoint at 24");
        cache
            .insert(
                &namespace(),
                &tokens(48),
                &pages(6),
                Some(Snapshot::partial(48, state())),
            )
            .expect("an incomplete checkpoint at 48");

        let matched = cache.match_prefix(&namespace(), &tokens(48), NOW);
        assert_eq!(matched.matched_tokens(), 48, "the key-value track");
        assert_eq!(matched.pages().len(), 6);
        assert_eq!(matched.snapshot_depth(), Some(24), "the gated-delta track");
        assert_eq!(matched.replay_tokens(), 24, "the gap between them");
    }

    #[test]
    fn a_query_sharing_no_first_page_reports_nothing() {
        let mut cache = cache();
        cache
            .insert(&namespace(), &tokens(8), &pages(1), None)
            .expect("one whole page");
        let elsewhere: Vec<u32> = (0..8u32).map(|offset| 50_000 + offset).collect();
        let matched = cache.match_prefix(&namespace(), &elsewhere, NOW);
        assert!(!matched.is_hit());
        assert_eq!(matched.matched_tokens(), 0);
    }

    // -- the R1 contracts ---------------------------------------------------

    /// The specification requires a split when a **match** ends inside a
    /// segment, not only when an insert does.
    #[test]
    fn a_match_ending_inside_a_segment_splits_it() {
        let mut cache = cache();
        // Sixteen tokens is two pages and less than the twenty-four token grid,
        // so this lands as one segment of sixteen.
        cache
            .insert(&namespace(), &tokens(16), &pages(2), None)
            .expect("an insert");
        assert_eq!(cache.stats().collected_nodes, 0);
        let before_nodes = cache.tree.len();
        let before_bytes = cache.stats().live_bytes;

        // Hold the segment, then match only its first eight tokens.
        let whole = cache.match_prefix(&namespace(), &tokens(16), NOW);
        assert_eq!(whole.matched_tokens(), 16);
        let lease = cache.lock(&whole);
        let suffix = whole.terminal().expect("a matched path");

        let short = cache.match_prefix(&namespace(), &tokens(8), NOW);
        assert_eq!(short.matched_tokens(), 8);
        assert!(
            cache.tree.len() > before_nodes,
            "a match ending inside a segment must split it"
        );

        // The suffix keeps its identity and its depth.
        assert!(
            cache.tree.node(suffix).is_live(),
            "the suffix is still there"
        );
        assert_eq!(cache.tree.node(suffix).depth(), 16);
        // The new prefix sits above it and inherits the lock count, which is
        // what keeps the release walk symmetric.
        let prefix = cache.tree.node(suffix).parent().expect("a parent");
        assert_eq!(cache.tree.node(prefix).depth(), 8);
        assert_eq!(cache.tree.node(prefix).lock_ref(), 1, "the prefix inherits");
        assert_eq!(cache.tree.node(suffix).lock_ref(), 1);

        // A split shares page ownership: the same allocations, not copies.
        assert_eq!(
            cache.tree.live_pages(),
            2,
            "no page payload was copied by the split"
        );
        assert_eq!(
            cache.stats().live_bytes,
            before_bytes,
            "a split does not change what is resident"
        );

        // The parent-chain release still balances after a split under a lock.
        cache.release(lease).expect("a release");
        assert_eq!(cache.tree.node(prefix).lock_ref(), 0);
        assert_eq!(cache.tree.node(suffix).lock_ref(), 0);
    }

    /// A restore answer must share the tree's snapshot payload rather than
    /// copying it, so a match does not allocate a state per checkpoint.
    #[test]
    fn a_restore_shares_the_trees_snapshot_payload() {
        let mut cache = cache();
        cache
            .insert(
                &namespace(),
                &tokens(48),
                &pages(6),
                Some(Snapshot::complete(24, state())),
            )
            .expect("a first insert");
        cache
            .insert(
                &namespace(),
                &tokens(48),
                &pages(6),
                Some(Snapshot::complete(48, state())),
            )
            .expect("a second checkpoint");

        let matched = cache.match_prefix(&namespace(), &tokens(48), NOW);
        let snapshot = matched.snapshot().expect("a checkpoint");
        // The nearest complete checkpoint is chosen, not merely the last node's.
        assert_eq!(snapshot.depth(), 48);

        // The payload is the tree's, checked by allocation rather than content:
        // a copy would have the same bytes and a different address.
        let stored = cache
            .tree
            .matched_path(&namespace(), &tokens(48))
            .into_iter()
            .filter_map(|id| cache.tree.node(id).snapshot())
            .find(|held| held.depth() == 48)
            .expect("a checkpoint at forty-eight");
        assert_eq!(
            snapshot.state().convolution.as_ptr(),
            stored.state().convolution.as_ptr(),
            "the restore shares the tree's convolution allocation"
        );
        assert_eq!(
            snapshot.state().recurrent.as_ptr(),
            stored.state().recurrent.as_ptr(),
            "the restore shares the tree's recurrent allocation"
        );
    }

    /// A snapshot at a depth no segment ends on must be refused **before** the
    /// tree is mutated, with the same named error as before.
    #[test]
    fn a_snapshot_at_depth_zero_is_refused_before_the_tree_changes() {
        let mut cache = cache();
        let before_nodes = cache.tree.len();
        let before_bytes = cache.stats().live_bytes;

        let refused = cache
            .insert(
                &namespace(),
                &tokens(24),
                &pages(3),
                Some(Snapshot::complete(0, state())),
            )
            .expect_err("a depth of zero is not a segment end");

        assert_eq!(
            refused,
            CacheError::Snapshot(SnapshotError::NotASegmentEnd { depth: 0 }),
            "the named refusal is unchanged"
        );
        assert_eq!(
            cache.tree.len(),
            before_nodes,
            "the tree was not mutated by the refusal"
        );
        assert_eq!(cache.stats().live_bytes, before_bytes);
        assert_eq!(cache.stats().inserted_tokens, 0);
    }

    /// Bytes that leave the tree while a restore still holds them are not free,
    /// and the report must not call them free.
    #[test]
    fn bytes_held_by_a_restore_are_not_reported_as_freed() {
        // A budget of one byte, so the pass has to take everything it can.
        let mut cache = PrefixCache::new(CacheConfig::new(PAGE, CHUNK, 1, 60_000).expect("legal"))
            .expect("built");
        cache
            .insert(
                &namespace(),
                &tokens(48),
                &pages(6),
                Some(Snapshot::complete(24, state())),
            )
            .expect("an insert");
        // Two segments of three pages, plus the checkpoint state on the first.
        let page_bytes = 6u64 * 64;
        let snapshot_bytes = (8 + 24) as u64;
        let total = page_bytes + snapshot_bytes;

        // The checkpoint's state is resident memory with its own byte owner, so
        // it counts against the hot budget rather than hiding beside it.
        assert_eq!(
            cache.stats().live_bytes,
            total,
            "the budget sees the checkpoint state, not only pages"
        );
        assert_eq!(cache.stats().snapshot_bytes, snapshot_bytes);

        // The answer holds the pages and the state, so the tree names payloads
        // something outside it also holds.
        let matched = cache.match_prefix(&namespace(), &tokens(48), NOW);
        assert_eq!(
            cache.stats().retained_bytes,
            total,
            "the answer's own references are named apart from the tree's"
        );

        // Collect with no lease: both leaves are collectable, and the answer
        // still points at every byte of them.
        let report = cache.gc(NOW + 1).expect("a collection");
        assert_eq!(report.evicted, 2, "both leaves left the tree");
        assert_eq!(
            report.evicted_bytes, total,
            "the tree gave up every payload byte it held"
        );
        assert_eq!(
            report.freed_bytes, 0,
            "nothing was actually freed while the answer holds it"
        );
        assert_eq!(
            report.retained_bytes, report.evicted_bytes,
            "removed from the tree and actually released are different numbers"
        );

        // The tree gave the payload up, but the process still holds every byte
        // of it. Reporting zero here is what would let the next request be
        // promised memory that has not come back, so the budget keeps counting
        // the bytes until the last holder lets go.
        assert_eq!(
            cache.stats().live_bytes,
            total,
            "bytes an answer still holds stay live after a collection"
        );
        assert_eq!(
            report.live_bytes, total,
            "and the report says so rather than claiming the budget is met"
        );
        assert!(
            report.is_over_budget(0),
            "a budget of zero cannot be met while an answer holds every byte"
        );
        assert_eq!(cache.stats().collected_bytes, 0, "nothing is free yet");

        // Dropping the answer is what actually frees them. The next pass sees
        // the last strong owner go, and only then may the budget count them.
        drop(matched);
        let after = cache.gc(NOW + 2).expect("a second pass");
        assert_eq!(after.freed_bytes, total, "now they are free");
        assert_eq!(cache.stats().live_bytes, 0);
        assert_eq!(cache.stats().retained_bytes, 0, "nothing is held any more");
        assert_eq!(
            cache.stats().collected_bytes,
            total,
            "the running total counts the release, and counted it once"
        );
    }

    /// Two checkpoint wrappers over one state are one allocation, not two.
    ///
    /// The tree hands a snapshot to an answer as a shared handle, and a caller
    /// that clones the value it was given ends up with a second wrapper over the
    /// same tensors. Charging by wrapper would double the state's bytes; charging
    /// by neither would miss an owner.
    #[test]
    fn two_wrappers_over_one_state_are_one_allocation() {
        let mut cache =
            PrefixCache::new(CacheConfig::new(PAGE, CHUNK, 1 << 20, 60_000).expect("legal"))
                .expect("built");
        let state_bytes = (8 + 24) as u64;

        // The tree takes one wrapper. The caller keeps a second wrapper over the
        // very same tensors, with nothing else involved: no answer, no lease.
        // Counting by wrapper would charge this state twice and report an owner
        // the tree cannot see under a name it has never heard of.
        let stored = Snapshot::complete(24, state());
        let second_wrapper = stored.clone();
        cache
            .insert(&namespace(), &tokens(24), &pages(3), Some(stored))
            .expect("an insert");

        let before = cache.stats();
        assert_eq!(
            before.snapshot_bytes, state_bytes,
            "two wrappers over one state are one state, charged once"
        );
        assert_eq!(
            before.retained_bytes - state_bytes,
            0,
            "nothing is retained but the state the second wrapper holds"
        );
        assert_eq!(
            before.live_bytes,
            3 * 64 + state_bytes,
            "the bytes are what one state and three pages hold, not two states"
        );

        // Dropping the second wrapper leaves the tree's own wrapper alone, so
        // the state stops being retained without ever changing what is resident.
        drop(second_wrapper);
        assert_eq!(
            cache.stats().snapshot_bytes,
            state_bytes,
            "the tree's own checkpoint is unaffected"
        );
    }

    /// A checkpoint the tree no longer names at all, because the only thing left
    /// holding its state is a caller's own wrapper.
    ///
    /// This is where counting by the **wrapper** would go wrong: the tree's
    /// wrapper is dropped with the segment, and a caller who cloned the value
    /// holds a different wrapper over the same tensors. A weak handle on the
    /// tree's wrapper would read as dead and under-count, so the registry keys on
    /// the state allocation inside it instead.
    #[test]
    fn a_state_only_a_callers_own_wrapper_holds_is_still_counted() {
        // A budget of one byte, so the pass has to take everything it can.
        let mut cache = PrefixCache::new(CacheConfig::new(PAGE, CHUNK, 1, 60_000).expect("legal"))
            .expect("built");

        // The tree takes one wrapper; the caller keeps a second over the same
        // tensors and never hands the first back.
        let stored = Snapshot::complete(24, state());
        let callers_copy = stored.clone();
        cache
            .insert(&namespace(), &tokens(24), &pages(3), Some(stored))
            .expect("an insert");

        let state_bytes = (8 + 24) as u64;
        let total = 3 * 64 + state_bytes;
        assert_eq!(cache.stats().live_bytes, total);

        let report = cache.gc(NOW + 1).expect("a collection");
        assert!(report.evicted > 0, "the segment left the tree");

        assert_eq!(
            cache.stats().snapshot_bytes,
            state_bytes,
            "the caller's own wrapper is still a state the process occupies"
        );
        // Nothing else holds the pages, so they really are gone; only the state
        // survives, because the caller's wrapper survives.
        assert_eq!(
            cache.stats().live_bytes,
            state_bytes,
            "the pages were freed and the state was not"
        );
        assert!(
            report.is_over_budget(0),
            "a budget of zero cannot be met while those bytes are resident"
        );
        assert_eq!(
            report.evicted_bytes - report.retained_bytes,
            3 * 64,
            "the pages were free, so the whole of them counts as freed"
        );
        assert_eq!(
            report.retained_bytes, state_bytes,
            "and the state the caller's wrapper holds is retained, not freed"
        );

        // Letting go of the caller's wrapper is what finally frees the state.
        drop(callers_copy);
        let after = cache.gc(NOW + 2).expect("a second pass");
        assert_eq!(
            after.freed_bytes, state_bytes,
            "letting go of the wrapper is what freed the state"
        );
        assert_eq!(cache.stats().live_bytes, 0);
        assert_eq!(cache.stats().snapshot_bytes, 0);
    }

    /// A checkpoint whose only owner left the tree is still counted, because the
    /// state it wraps is still resident.
    ///
    /// This is the shape the weak registry exists for: the segment is gone, so
    /// nothing in the tree names the state any more, and a pass that only walked
    /// the tree would report zero while the process still held the tensors.
    #[test]
    fn a_state_only_the_answer_holds_is_still_counted_after_collection() {
        // A budget of one byte, so the pass has to take everything it can.
        let mut cache = PrefixCache::new(CacheConfig::new(PAGE, CHUNK, 1, 60_000).expect("legal"))
            .expect("built");
        cache
            .insert(
                &namespace(),
                &tokens(48),
                &pages(6),
                Some(Snapshot::complete(24, state())),
            )
            .expect("an insert");

        let total = cache.stats().live_bytes;
        let matched = cache.match_prefix(&namespace(), &tokens(48), NOW);
        let report = cache.gc(NOW + 1).expect("a collection");
        assert_eq!(report.evicted, 2, "both leaves left the tree");

        assert_eq!(
            cache.stats().snapshot_bytes,
            (8 + 24) as u64,
            "the state the answer holds is still a state the cache occupies"
        );
        assert_eq!(
            cache.stats().live_bytes,
            total,
            "leaving the tree is not the same as being released"
        );
        assert!(report.is_over_budget(0));

        drop(matched);
        cache.gc(NOW + 2).expect("a second pass");
        assert_eq!(cache.stats().snapshot_bytes, 0);
        assert_eq!(cache.stats().live_bytes, 0);
    }

    // -- the cold binding ---------------------------------------------------

    /// A cold root this test owns, removed when the test ends.
    static COLD_ROOTS: Seq = Seq::new(0);

    struct ColdRoot(PathBuf);

    impl ColdRoot {
        fn new(name: &str) -> Self {
            let mut root = std::env::temp_dir();
            root.push(format!(
                "cache-cold-binding-{}-{name}-{}",
                std::process::id(),
                COLD_ROOTS.fetch_add(1, SeqOrder::Relaxed)
            ));
            let _ = fs::remove_dir_all(&root);
            fs::create_dir_all(&root).expect("a root this test owns");
            Self(root)
        }

        fn config(&self, min_tokens: usize) -> ColdConfig {
            ColdConfig::builder()
                .persistent_restore()
                .root(self.0.clone())
                .disk_quota(1 << 20)
                .page_size(PAGE)
                .grid(GRID)
                .min_tokens(min_tokens)
                .build()
                .expect("a legal configuration")
        }
    }

    impl Drop for ColdRoot {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    /// The binding a T9 caller codes against: match in the hot tier, offer to
    /// the cold tier, then read it back after a restart.
    #[test]
    fn a_match_offered_through_the_binding_survives_a_restart() {
        let root = ColdRoot::new("round-trip");
        let tokens: Vec<u32> = (0..24u32).map(|offset| 700 + offset).collect();
        let state = GatedDelta {
            convolution: vec![1; 4],
            recurrent: vec![2; 8],
        };

        {
            let mut cache = cache();
            let mut cold = crate::cold::ColdTier::open(root.config(PAGE)).expect("opens");
            cache
                .insert(
                    &namespace(),
                    &tokens,
                    &pages(3),
                    Some(Snapshot::complete(GRID, state)),
                )
                .expect("an insert");
            let matched = cache.match_prefix(&namespace(), &tokens, 0);
            assert_eq!(matched.matched_tokens(), tokens.len());

            let reservation = cold.reserve(1_024).expect("a reservation");
            assert_eq!(
                cold.reserved_bytes(),
                1_024,
                "the quota is held before the point is built"
            );
            drop(reservation);

            cache
                .persist_cold(&mut cold, &matched, &tokens, 0)
                .expect("the queue has room");

            // Poll the way the scheduler would, until the write answers.
            let mut persisted = false;
            for _ in 0..500 {
                for event in cold.tick(10_000) {
                    if matches!(event, ColdEvent::Persisted { .. }) {
                        persisted = true;
                    }
                }
                if persisted {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
            assert!(persisted, "the offer reached the disk");
            cold.shutdown();
        }

        // A fresh process would see this. The record survives a clean exit, and
        // the adoption answers in this cache's own types.
        let mut cold = crate::cold::ColdTier::open(root.config(PAGE)).expect("reopens");
        let cache = cache();
        cache
            .adopt_cold(&mut cold, &namespace(), &tokens, 0)
            .expect("the queue has room");
        let mut answer = None;
        for _ in 0..500 {
            let events = cold.tick(10_000);
            if let Some(restore) = PrefixCache::take_cold_restore(&events) {
                answer = Some(restore.clone());
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        let restore = answer.expect("an adoption answered");
        assert!(restore.is_hit(), "a clean exit keeps its records");
        assert!(restore.is_verified(), "and the payload verified");
        assert_eq!(restore.depth(), tokens.len());
        assert_eq!(restore.tokens(), tokens.as_slice());
        assert_eq!(restore.pages().len(), 3);
        let snapshot = restore.snapshot().expect("both gated-delta halves");
        assert_eq!(snapshot.state().convolution, vec![1; 4]);
        assert_eq!(snapshot.state().recurrent, vec![2; 8]);
        cold.shutdown();
    }

    #[test]
    fn the_binding_refuses_a_query_shorter_than_its_own_match() {
        let root = ColdRoot::new("short-query");
        let mut cold = crate::cold::ColdTier::open(root.config(PAGE)).expect("opens");
        let mut cache = cache();
        let tokens: Vec<u32> = (0..24u32).collect();
        cache
            .insert(&namespace(), &tokens, &pages(3), None)
            .expect("an insert");
        let matched = cache.match_prefix(&namespace(), &tokens, 0);

        // A caller that passes a query shorter than the match it is holding gets
        // a refusal naming the depth, not a slice out of bounds.
        assert_eq!(
            cache
                .persist_cold(&mut cold, &matched, &tokens[..4], 0)
                .unwrap_err(),
            ColdError::TokensDiffer { depth: 24 }
        );
        cold.shutdown();
    }

    #[test]
    fn lcp_tokens_reports_exact_uncheckpointed_common_prefix() {
        let mut cache = cache();
        let ns = namespace();
        let seq_a: Vec<u32> = (0..48u32).collect();
        cache
            .insert(
                &ns,
                &seq_a,
                &pages(6),
                Some(Snapshot::complete(24, state())),
            )
            .expect("insert A");

        // Query diverges at token 37 (between page boundary 32 and 40, past snapshot 24).
        let mut seq_b: Vec<u32> = (0..37u32).collect();
        seq_b.extend(900..920);
        assert_eq!(cache.lcp_tokens(&ns, &seq_b), 37);

        let restore = cache.match_prefix(&ns, &seq_b, 1_000);
        assert_eq!(restore.matched_tokens(), 32);
        assert_eq!(restore.lcp_tokens(), 37);
        assert_eq!(restore.snapshot_depth(), Some(24));
    }

    #[test]
    fn evict_fraction_trims_unpinned_lru_and_preserves_pinned_and_locked() {
        let mut cache = PrefixCache::new(
            crate::CacheConfig::new(PAGE, CHUNK, 1024 * 1024, 60_000).expect("cfg"),
        )
        .expect("cache");
        let ns = namespace();

        // Insert 4 independent 1-page branches with distinct timestamps.
        for i in 0..4u32 {
            let base = (i + 1) * 100;
            let toks: Vec<u32> = (base..base + PAGE as u32).collect();
            let pgs: Vec<_> = vec![Page::new(u64::from(i), vec![i as u8; 64])];
            cache.insert(&ns, &toks, &pgs, None).expect("insert branch");
            cache.match_prefix(&ns, &toks, u64::from(i + 1) * 1_000);
        }

        // Lock branch 0 (oldest!) and fence-pin branch 1.
        let b0: Vec<u32> = (100..100 + PAGE as u32).collect();
        let m0 = cache.match_prefix(&ns, &b0, 100);
        let _lease0 = cache.lock(&m0);

        let b1: Vec<u32> = (200..200 + PAGE as u32).collect();
        let m1 = cache.match_prefix(&ns, &b1, 200);
        let fence1 = cache.begin_operation(&m1);

        // Unpinned branches are b2 (t=3000) and b3 (t=4000).
        // Warn (0.5) should evict ~50% of unpinned -> 1 leaf (b2, oldest unpinned).
        let warn_report = cache.evict_fraction(0.5).expect("warn evict");
        assert_eq!(warn_report.evicted, 1);
        assert_eq!(
            cache.match_depth_hint(&ns, &(300..300 + PAGE as u32).collect::<Vec<_>>()),
            0
        );
        assert_eq!(
            cache.match_depth_hint(&ns, &(400..400 + PAGE as u32).collect::<Vec<_>>()),
            PAGE
        );

        // Critical (1.0) evicts remaining unpinned (b3) while keeping locked b0 and fenced b1.
        let crit_report = cache.evict_fraction(1.0).expect("critical evict");
        assert_eq!(crit_report.evicted, 1);
        assert_eq!(
            cache.match_depth_hint(&ns, &(400..400 + PAGE as u32).collect::<Vec<_>>()),
            0
        );
        assert_eq!(cache.match_depth_hint(&ns, &b0), PAGE);
        assert_eq!(cache.match_depth_hint(&ns, &b1), PAGE);

        fence1.complete();
    }

    #[test]
    fn attach_checkpoint_splits_existing_segment_and_serves_prefix_hit() {
        let mut cache = PrefixCache::new(
            crate::CacheConfig::new(PAGE, CHUNK, 1024 * 1024, 60_000).expect("cfg"),
        )
        .expect("cache");
        let ns = namespace();
        let seq_a: Vec<u32> = (0..48u32).collect();

        // Store full 48 tokens with only the deepest checkpoint at 48.
        cache
            .insert(
                &ns,
                &seq_a,
                &pages(6),
                Some(Snapshot::complete(48, state())),
            )
            .expect("insert deepest");

        // Attach an intermediate checkpoint at depth 24 along the stored segment.
        assert!(cache
            .attach_checkpoint(&ns, &seq_a, Snapshot::complete(24, state()))
            .expect("attach depth 24"));
        // Attaching again at the same boundary is a no-op returning false.
        assert!(!cache
            .attach_checkpoint(&ns, &seq_a, Snapshot::complete(24, state()))
            .expect("duplicate depth 24"));

        // A second query diverging at token 26 matches 24 tokens (3 pages) and restores snapshot 24.
        let mut seq_b: Vec<u32> = (0..26u32).collect();
        seq_b.extend(900..920);
        let restore = cache.match_prefix(&ns, &seq_b, 2_000);
        assert_eq!(restore.matched_tokens(), 24);
        assert_eq!(restore.snapshot_depth(), Some(24));
    }

    #[test]
    fn gc_with_headroom_preserving_never_self_evicts_ancestor_prefix() {
        // Budget holds 4 pages (4 * 64 = 256 bytes).
        let mut cache =
            PrefixCache::new(crate::CacheConfig::new(PAGE, CHUNK, 256, 60_000).expect("cfg"))
                .expect("cache");
        let ns = namespace();

        // Branch A (2 pages = 128 bytes), pinned by an active in-flight lane.
        let branch_a: Vec<u32> = (100..100 + 2 * PAGE as u32).collect();
        let pages_a = vec![Page::new(1, vec![0x11; 64]), Page::new(2, vec![0x12; 64])];
        cache.insert(&ns, &branch_a, &pages_a, None).expect("ins a");
        let match_a = cache.match_prefix(&ns, &branch_a, 1_000);
        let fence_a = cache.begin_operation(&match_a);

        // Branch B ancestor (1 page = 64 bytes), unpinned and older than C.
        let branch_b_anc: Vec<u32> = (200..200 + PAGE as u32).collect();
        let pages_b_anc = vec![Page::new(3, vec![0x21; 64])];
        cache
            .insert(&ns, &branch_b_anc, &pages_b_anc, None)
            .expect("ins b ancestor");
        cache.match_prefix(&ns, &branch_b_anc, 2_000);

        // Unrelated Branch C (1 page = 64 bytes), unpinned and more recent than B.
        let branch_c: Vec<u32> = (300..300 + PAGE as u32).collect();
        let pages_c = vec![Page::new(4, vec![0x31; 64])];
        cache.insert(&ns, &branch_c, &pages_c, None).expect("ins c");
        cache.match_prefix(&ns, &branch_c, 3_000);
        assert_eq!(cache.stats().live_bytes, 256);

        // Extending Branch B by 1 page (64 bytes) needs 64 bytes of headroom.
        // Without ancestor preservation, LRU would evict B's own ancestor (t=2000) before C (t=3000);
        // with preservation, C is evicted while B's ancestor stays resident!
        let mut branch_b_ext = branch_b_anc.clone();
        branch_b_ext.extend(250..250 + PAGE as u32);
        let report = cache
            .gc_with_headroom_preserving(4_000, 64, &ns, &branch_b_ext)
            .expect("preserving gc");
        assert_eq!(report.evicted, 1);
        assert_eq!(cache.match_depth_hint(&ns, &branch_c), 0);
        assert_eq!(
            cache.match_depth_hint(&ns, &branch_b_ext),
            PAGE,
            "ancestor prefix must remain resident after headroom GC"
        );

        // Even when headroom exceeds all evictable unrelated leaves (only pinned A + ancestor B left),
        // B's ancestor is STILL preserved rather than self-evicted into a full cold miss.
        let over_report = cache
            .gc_with_headroom_preserving(5_000, 192, &ns, &branch_b_ext)
            .expect("over-budget preserving gc");
        assert_eq!(over_report.evicted, 0);
        assert_eq!(
            cache.match_depth_hint(&ns, &branch_b_ext),
            PAGE,
            "ancestor prefix must not self-evict when pinned sibling holds remaining budget"
        );

        fence_a.complete();
    }
}
