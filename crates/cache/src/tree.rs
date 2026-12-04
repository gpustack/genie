//! The radix tree: an arena of segments over token sequences.
//!
//! A segment owns a non-empty, page-aligned run of tokens and exactly one page
//! per page-sized block of those tokens. The tree is an arena, not a graph of
//! reference-counted boxes: a node is an index, so there is no interior
//! mutability, no cycle, and no borrow check on a lookup.
//!
//! Four rules shape everything here.
//!
//! **Namespaces are separate roots.** A namespace maps to its own root handle,
//! so two namespaces cannot reach each other's segments even by accident. A
//! query under the wrong salt finds no root and stops at nothing.
//!
//! **Segments are page-aligned.** A match is floored to a whole number of pages
//! before it is reported, so the cache never promises a token it cannot
//! reconstruct. The cost is up to `page_size - 1` recomputed tokens per request.
//!
//! **A child is keyed by its whole first page.** Not by its first token. Two
//! branches can share a first token and differ later inside that same first page,
//! and a first-token key would let one of them shadow the other and strand its
//! pages. A whole first page cannot collide: two siblings agreeing on it are
//! sharing those tokens and therefore sharing that page, so they are one child
//! until they diverge later.
//!
//! **A split shares pages.** Splitting a segment into a prefix and a suffix
//! hands each half the pages it already owned, so the payload is never copied
//! and the live byte total does not move.

use std::collections::{BTreeMap, HashMap};
use std::error::Error;
use std::fmt;
use std::sync::{Arc, Weak};

use crate::namespace::Namespace;
use crate::page::{Page, PageRef};
use crate::restore::{GatedDelta, Snapshot, SnapshotError};

/// A handle onto one node in the arena.
///
/// Handles stay valid for the life of the node. A split keeps the suffix's
/// handle and gives the new prefix a fresh one, which is what lets a lease keep
/// naming the segment it ended on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct NodeId(usize);

impl NodeId {
    /// The handle for the node at `index` in the arena.
    pub const fn new(index: usize) -> Self {
        Self(index)
    }

    fn index(self) -> usize {
        self.0
    }
}

/// One segment of the tree.
#[derive(Debug)]
pub struct Node {
    /// This segment's tokens. Its length is always a non-zero multiple of the
    /// page size.
    key: Vec<u32>,
    /// One page per page-sized block of `key`.
    pages: Vec<PageRef>,
    /// Children, keyed by the whole first page of their own segment.
    children: BTreeMap<Vec<u32>, NodeId>,
    /// This node's parent. A root has none.
    parent: Option<NodeId>,
    /// How many leases hold this segment.
    lock_ref: usize,
    /// The depth of this segment's **end**, in tokens from its root.
    depth: usize,
    /// The gated-delta state captured at this segment's end, when one was
    /// offered. Only a grid-aligned depth can hold one.
    ///
    /// Shared, not owned outright: an answer that reports this checkpoint
    /// points at the same state rather than copying two tensors per answer.
    snapshot: Option<Arc<Snapshot>>,
    /// The logical clock reading when this segment was last reached.
    last_access: u64,
    /// Whether this segment is still in the tree. A collected leaf stays in
    /// the arena as an empty husk so that no handle can name a reused slot.
    live: bool,
}

impl Node {
    /// An empty root: no tokens, no pages, and a count that never moves.
    fn empty_root() -> Self {
        Self {
            key: Vec::new(),
            pages: Vec::new(),
            children: BTreeMap::new(),
            parent: None,
            lock_ref: ROOT_LOCK,
            depth: 0,
            snapshot: None,
            last_access: 0,
            live: true,
        }
    }

    /// This segment's tokens.
    pub fn key(&self) -> &[u32] {
        &self.key
    }

    /// This segment's pages.
    pub fn pages(&self) -> &[PageRef] {
        &self.pages
    }

    /// This segment's depth, in tokens from its root.
    pub fn depth(&self) -> usize {
        self.depth
    }

    /// How many leases hold this segment.
    pub fn lock_ref(&self) -> usize {
        self.lock_ref
    }

    /// This segment's parent.
    pub fn parent(&self) -> Option<NodeId> {
        self.parent
    }

    /// The gated-delta state captured at this segment's end, if any.
    pub fn snapshot(&self) -> Option<&Snapshot> {
        self.snapshot.as_deref()
    }

    /// The shared handle behind [`Node::snapshot`], so an answer can join the
    /// tree's allocation rather than copying the state out of it.
    pub(crate) fn snapshot_handle(&self) -> Option<&Arc<Snapshot>> {
        self.snapshot.as_ref()
    }

    /// Whether this segment is still in the tree.
    pub fn is_live(&self) -> bool {
        self.live
    }

    /// The last time this segment was reached, on the tree's logical clock.
    pub fn last_access(&self) -> u64 {
        self.last_access
    }

    /// This segment's children.
    pub fn children(&self) -> impl Iterator<Item = NodeId> + '_ {
        self.children.values().copied()
    }

    /// How many children hang below this segment.
    pub fn child_count(&self) -> usize {
        self.children.len()
    }

    /// Whether this segment can be collected: a leaf, holding no lease.
    pub fn is_leaf(&self) -> bool {
        self.children.is_empty()
    }

    /// How many bytes this segment's pages hold.
    pub fn page_bytes(&self) -> u64 {
        self.pages.iter().map(|page| page.bytes() as u64).sum()
    }

    /// How many bytes this segment's checkpoint state holds.
    pub fn snapshot_bytes(&self) -> u64 {
        self.snapshot.as_deref().map_or(0, Snapshot::bytes)
    }

    /// Every payload byte this segment holds: its pages and its state.
    ///
    /// A checkpoint's state is resident memory like any page, so leaving it out
    /// of a segment's weight would let a tree pass its budget while holding
    /// more than the budget.
    pub fn payload_bytes(&self) -> u64 {
        self.page_bytes() + self.snapshot_bytes()
    }

    fn add_lock(&mut self) {
        self.lock_ref += 1;
    }

    /// Drop one count, or report that this node was not holding one.
    fn drop_lock(&mut self) -> Result<(), TreeError> {
        self.lock_ref = self
            .lock_ref
            .checked_sub(1)
            .ok_or(TreeError::LockUnderflow)?;
        Ok(())
    }
}

/// The root's own lock count. It starts at one and never moves, because a root
/// is never a collection candidate and no walk includes it.
pub const ROOT_LOCK: usize = 1;

/// Why an operation on the tree cannot be served.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TreeError {
    /// The page handles do not cover the tokens. One page per page-sized block
    /// of tokens, or the cache would promise a page it does not have.
    PageCount {
        /// Tokens offered.
        tokens: usize,
        /// Pages offered.
        pages: usize,
        /// Pages the tokens need.
        expected: usize,
    },
    /// The token run is shorter than one page, so there is nothing to store.
    NoWholePage {
        /// Tokens offered.
        tokens: usize,
        /// Tokens one page holds.
        page_size: usize,
    },
    /// A release tried to drop a count this segment was not holding.
    LockUnderflow,
    /// The segment to collect is not a live leaf. Collection takes leaves only.
    NotALiveLeaf {
        /// The depth of the segment that was named.
        depth: usize,
    },
}

impl fmt::Display for TreeError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PageCount {
                tokens,
                pages,
                expected,
            } => write!(
                formatter,
                "{tokens} tokens need {expected} pages but {pages} were offered"
            ),
            Self::NoWholePage { tokens, page_size } => write!(
                formatter,
                "{tokens} tokens is under the {page_size} of a page, so there is nothing to store"
            ),
            Self::LockUnderflow => {
                formatter.write_str("this segment was not holding a lock to release")
            }
            Self::NotALiveLeaf { depth } => write!(
                formatter,
                "the segment at depth {depth} is not a live leaf, and collection takes leaves only"
            ),
        }
    }
}

impl Error for TreeError {}

/// What one insert added.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Inserted {
    tokens: usize,
    added: usize,
}

impl Inserted {
    /// Tokens now stored on this path.
    pub fn tokens(&self) -> usize {
        self.tokens
    }

    /// Tokens this insert added, which is zero when the path was already there.
    pub fn added(&self) -> usize {
        self.added
    }
}

/// Where a query's stored prefix ends.
#[derive(Clone, Debug, Default)]
struct Walked {
    /// The segments reached, in order from the root.
    path: Vec<NodeId>,
    /// Page-aligned tokens matched in total.
    tokens: usize,
    /// Pages taken from the **last** segment on the path. This is fewer than
    /// that segment's own page count when the query ran out part-way through
    /// it, which is why a match needs no split to report a partial segment.
    tail_pages: usize,
}

/// Resident payload bytes, split by who holds them.
///
/// `live` is what the process holds, `retained` is the part of that an answer or
/// a lease still holds after the tree let go of its own reference, and
/// `snapshots` is the checkpoint state inside `live`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct PayloadSplit {
    live: u64,
    retained: u64,
    snapshots: u64,
}

/// One tree, holding every segment of every namespace.
#[derive(Debug)]
pub struct Tree {
    page_size: usize,
    grid: usize,
    nodes: Vec<Node>,
    roots: BTreeMap<Namespace, NodeId>,
    counters: Counters,
    /// Payload this tree has given up that something outside it may still hold.
    ///
    /// A weak handle observes an allocation without keeping it alive, which is
    /// the whole point: the budget has to keep counting bytes the process is
    /// still holding after an answer or a lease outlives a collection, and it
    /// has to stop counting them the moment the last strong owner lets go. A
    /// strong handle would answer neither half, and forgetting the allocation
    /// outright would hand the same bytes to a later request while they are
    /// still resident.
    ///
    /// Keyed by the allocation's own address, which is the identity that
    /// matters: a page and a checkpoint state are both counted once no matter
    /// how many segments, answers or wrappers name them.
    released_pages: BTreeMap<usize, (Weak<Page>, u64)>,
    /// The same, for the gated-delta state inside a checkpoint. The key is the
    /// **state** allocation rather than the snapshot wrapper, so two wrappers
    /// over one state are one allocation and one owner count.
    released_states: BTreeMap<usize, (Weak<GatedDelta>, u64)>,
    /// Incremental reference counts per distinct `Page` allocation currently in `nodes`.
    tree_pages: HashMap<usize, TreePageRef>,
    /// Sum of `bytes` across all distinct allocations in `tree_pages`.
    tree_page_bytes: u64,
    /// Incremental reference counts per distinct `Arc<Snapshot>` wrapper in `nodes`.
    tree_wrappers: HashMap<usize, TreeWrapperRef>,
    /// Incremental reference counts per distinct `Arc<GatedDelta>` state in `nodes`.
    tree_states: HashMap<usize, TreeStateRef>,
    /// Sum of `bytes` across all distinct allocations in `tree_states`.
    tree_state_bytes: u64,
    /// Count of live nodes in `nodes` with `lock_ref > 0` (roots included).
    locked_node_count: usize,
}

#[derive(Clone, Debug)]
struct TreePageRef {
    bytes: u64,
    tree_refs: usize,
    weak: Weak<Page>,
}

#[derive(Clone, Debug)]
struct TreeWrapperRef {
    state_addr: usize,
    tree_refs: usize,
    weak: Weak<Snapshot>,
}

#[derive(Clone, Debug)]
struct TreeStateRef {
    bytes: u64,
    distinct_wrappers: usize,
    total_node_refs: usize,
    weak: Weak<GatedDelta>,
}

/// The raw tallies a caller turns into a reported statistic.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Counters {
    hits: u64,
    misses: u64,
    inserted_tokens: u64,
    collected_nodes: u64,
    collected_bytes: u64,
}

/// The weak handles and byte counts one pass took from a segment it removed.
///
/// The generic parameter is the allocation observed, so a page and a checkpoint
/// state can share one shape without either being spelled out twice.
type Released<T> = Vec<(usize, Weak<T>, u64)>;

/// Summary of resident payload counts and bytes read in a single pass.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct AccountingSummary {
    pub live_pages: usize,
    pub live_bytes: u64,
    pub snapshot_bytes: u64,
    pub retained_bytes: u64,
    pub locked_nodes: usize,
}

impl Tree {
    /// An empty tree whose segments are `page_size` tokens long and which is
    /// cut at every `grid` tokens.
    ///
    /// Both numbers are taken here rather than per insert, so that a tree cannot
    /// hold segments of two different lengths. A page would then mean two
    /// things, and a checkpoint could land somewhere the tree has no boundary.
    pub fn new(page_size: usize, grid: usize) -> Self {
        Self {
            page_size,
            grid,
            nodes: Vec::new(),
            roots: BTreeMap::new(),
            counters: Counters::default(),
            released_pages: BTreeMap::new(),
            released_states: BTreeMap::new(),
            tree_pages: HashMap::new(),
            tree_page_bytes: 0,
            tree_wrappers: HashMap::new(),
            tree_states: HashMap::new(),
            tree_state_bytes: 0,
            locked_node_count: 0,
        }
    }

    fn track_page_insert(&mut self, page: &PageRef) {
        let addr = Arc::as_ptr(page) as usize;
        let bytes = page.bytes() as u64;
        if let Some(entry) = self.tree_pages.get_mut(&addr) {
            entry.tree_refs += 1;
        } else {
            self.tree_page_bytes += bytes;
            self.tree_pages.insert(
                addr,
                TreePageRef {
                    bytes,
                    tree_refs: 1,
                    weak: Arc::downgrade(page),
                },
            );
        }
    }

    fn track_page_remove(&mut self, page: &PageRef) -> Option<(usize, Weak<Page>, u64)> {
        let addr = Arc::as_ptr(page) as usize;
        let entry = self.tree_pages.get_mut(&addr)?;
        if entry.tree_refs > 1 {
            entry.tree_refs -= 1;
            None
        } else {
            let removed = self.tree_pages.remove(&addr)?;
            self.tree_page_bytes = self.tree_page_bytes.saturating_sub(removed.bytes);
            Some((addr, removed.weak, removed.bytes))
        }
    }

    fn track_snapshot_insert(&mut self, snapshot: &Arc<Snapshot>) {
        let wrapper_addr = Arc::as_ptr(snapshot) as usize;
        let state = snapshot.state_arc();
        let state_addr = Arc::as_ptr(state) as usize;
        let bytes = state.bytes();
        let is_new_wrapper = if let Some(w) = self.tree_wrappers.get_mut(&wrapper_addr) {
            w.tree_refs += 1;
            false
        } else {
            self.tree_wrappers.insert(
                wrapper_addr,
                TreeWrapperRef {
                    state_addr,
                    tree_refs: 1,
                    weak: Arc::downgrade(snapshot),
                },
            );
            true
        };
        if let Some(s) = self.tree_states.get_mut(&state_addr) {
            s.total_node_refs += 1;
            if is_new_wrapper {
                s.distinct_wrappers += 1;
            }
        } else {
            self.tree_state_bytes += bytes;
            self.tree_states.insert(
                state_addr,
                TreeStateRef {
                    bytes,
                    distinct_wrappers: 1,
                    total_node_refs: 1,
                    weak: Arc::downgrade(state),
                },
            );
        }
    }

    fn track_snapshot_remove(
        &mut self,
        snapshot: &Arc<Snapshot>,
    ) -> Option<(usize, Weak<GatedDelta>, u64)> {
        let wrapper_addr = Arc::as_ptr(snapshot) as usize;
        let mut wrapper_gone = false;
        if let Some(w) = self.tree_wrappers.get_mut(&wrapper_addr) {
            if w.tree_refs > 1 {
                w.tree_refs -= 1;
            } else {
                self.tree_wrappers.remove(&wrapper_addr);
                wrapper_gone = true;
            }
        }
        let state_addr = Arc::as_ptr(snapshot.state_arc()) as usize;
        let s = self.tree_states.get_mut(&state_addr)?;
        if wrapper_gone {
            s.distinct_wrappers = s.distinct_wrappers.saturating_sub(1);
        }
        if s.total_node_refs > 1 {
            s.total_node_refs -= 1;
            None
        } else {
            let removed = self.tree_states.remove(&state_addr)?;
            self.tree_state_bytes = self.tree_state_bytes.saturating_sub(removed.bytes);
            Some((state_addr, removed.weak, removed.bytes))
        }
    }

    /// The checkpoint grid this tree is cut at.
    pub fn grid(&self) -> usize {
        self.grid
    }

    /// Queries that matched at least one page.
    pub fn hits(&self) -> u64 {
        self.counters.hits
    }

    /// Queries that matched nothing.
    pub fn misses(&self) -> u64 {
        self.counters.misses
    }

    /// Tokens this tree has stored over its life.
    pub fn inserted_tokens(&self) -> u64 {
        self.counters.inserted_tokens
    }

    /// Segments collection has removed.
    pub fn collected_nodes(&self) -> u64 {
        self.counters.collected_nodes
    }

    /// Bytes collection has released.
    pub fn collected_bytes(&self) -> u64 {
        self.counters.collected_bytes
    }

    /// Tokens per page.
    pub fn page_size(&self) -> usize {
        self.page_size
    }

    /// How many pages the whole tree holds, counted once per allocation.
    ///
    /// Counting is by allocation rather than by identity number, because two
    /// distinct pages can carry the same number and a merge would undercount.
    pub fn live_pages(&self) -> usize {
        let mut count = self.tree_pages.len();
        for (address, (weak, _)) in &self.released_pages {
            if !self.tree_pages.contains_key(address) && weak.strong_count() > 0 {
                count += 1;
            }
        }
        count
    }

    /// Every payload byte the tree holds: its pages and its checkpoints' states.
    ///
    /// A checkpoint's state is resident memory like any page. Leaving it out
    /// would let a tree report itself under budget while holding more than the
    /// budget, and would make a collection report have freed state it never
    /// counted.
    pub fn live_bytes(&self) -> u64 {
        let mut live = self.tree_page_bytes + self.tree_state_bytes;
        for (address, (weak, bytes)) in &self.released_pages {
            if !self.tree_pages.contains_key(address) && weak.strong_count() > 0 {
                live += bytes;
            }
        }
        for (address, (weak, bytes)) in &self.released_states {
            if !self.tree_states.contains_key(address) && weak.strong_count() > 0 {
                live += bytes;
            }
        }
        live
    }

    /// How much of that is checkpoint state, which has its own byte owner.
    pub fn snapshot_bytes(&self) -> u64 {
        let mut snapshots = self.tree_state_bytes;
        for (address, (weak, bytes)) in &self.released_states {
            if !self.tree_states.contains_key(address) && weak.strong_count() > 0 {
                snapshots += bytes;
            }
        }
        snapshots
    }

    /// Payload bytes still alive because something outside the tree holds them.
    ///
    /// A [`crate::restore::Restore`] and a lease outlive a collection, so a
    /// payload that left the tree under them is not free. This counts the
    /// references the tree does not own, which is the honest way to keep
    /// "resident" and "mine to reuse" apart.
    pub fn retained_bytes(&self) -> u64 {
        self.payload_split().retained
    }

    /// Read all accounting fields in one pass without rebuilding per-node maps.
    pub(crate) fn accounting_summary(&self) -> AccountingSummary {
        let split = self.payload_split();
        let mut live_pages = self.tree_pages.len();
        for (address, (weak, _)) in &self.released_pages {
            if !self.tree_pages.contains_key(address) && weak.strong_count() > 0 {
                live_pages += 1;
            }
        }
        AccountingSummary {
            live_pages,
            live_bytes: split.live,
            snapshot_bytes: split.snapshots,
            retained_bytes: split.retained,
            locked_nodes: self.locked_node_count,
        }
    }

    /// Resident payload bytes, split by who holds them.
    fn payload_split(&self) -> PayloadSplit {
        let mut split = PayloadSplit {
            live: self.tree_page_bytes + self.tree_state_bytes,
            retained: 0,
            snapshots: self.tree_state_bytes,
        };

        for (&address, entry) in &self.tree_pages {
            if address != 0 && entry.weak.strong_count() > entry.tree_refs {
                split.retained += entry.bytes;
            }
        }

        // Checkpoints: a state is externally held if either one of the tree's
        // `Arc<Snapshot>` wrappers has an external clone (`strong_count > tree_refs`)
        // or the underlying `Arc<GatedDelta>` has a holder beyond the tree's
        // distinct wrappers (`strong_count > distinct_wrappers`).
        let mut ext_states: HashMap<usize, ()> = HashMap::new();
        for wrapper in self.tree_wrappers.values() {
            if wrapper.weak.strong_count() > wrapper.tree_refs {
                ext_states.insert(wrapper.state_addr, ());
            }
        }
        for (&state_addr, state) in &self.tree_states {
            if ext_states.contains_key(&state_addr)
                || state.weak.strong_count() > state.distinct_wrappers
            {
                split.retained += state.bytes;
            }
        }

        for (address, (weak, bytes)) in &self.released_pages {
            if self.tree_pages.contains_key(address) {
                continue;
            }
            if weak.strong_count() > 0 {
                split.live += bytes;
                split.retained += bytes;
            }
        }
        for (address, (weak, bytes)) in &self.released_states {
            if self.tree_states.contains_key(address) {
                continue;
            }
            if weak.strong_count() > 0 {
                split.live += bytes;
                split.snapshots += bytes;
                split.retained += bytes;
            }
        }

        split
    }

    /// Add bytes the process has actually given back to its running total.
    pub(crate) fn add_collected_bytes(&mut self, bytes: u64) {
        self.counters.collected_bytes += bytes;
    }

    /// Forget the released payload no strong owner holds any more.
    ///
    /// Returns the bytes that have just stopped being resident, which is the
    /// only moment the budget may count them as free again. Called from a
    /// collection, which is the point at which a caller is asking what is still
    /// held.
    pub(crate) fn prune_released(&mut self) -> u64 {
        let mut released = 0u64;
        self.released_pages.retain(|_, (weak, bytes)| {
            if weak.strong_count() > 0 {
                true
            } else {
                released += *bytes;
                false
            }
        });
        self.released_states.retain(|_, (weak, bytes)| {
            if weak.strong_count() > 0 {
                true
            } else {
                released += *bytes;
                false
            }
        });
        // The running total follows the same event: bytes the process gave
        // back, counted at the moment the last owner let go rather than at the
        // moment the tree stopped naming them.
        self.add_collected_bytes(released);
        released
    }

    /// Record payload the tree gave up, without keeping it alive.
    fn record_released(&mut self, pages: Released<Page>, states: Released<GatedDelta>) {
        for (address, weak, bytes) in pages {
            self.released_pages.insert(address, (weak, bytes));
        }
        for (address, weak, bytes) in states {
            self.released_states.insert(address, (weak, bytes));
        }
    }

    /// What one segment's payloads are worth, and how much of it is also held
    /// somewhere the tree cannot see.
    ///
    /// Read before the segment is removed, so the caller can tell "the tree gave
    /// this up" from "this is actually free".
    pub(crate) fn payload_ownership(&self, id: NodeId) -> (u64, u64) {
        let node = self.node(id);
        let mut total = 0;
        let mut external = 0;
        for page in &node.pages {
            let bytes = page.bytes() as u64;
            total += bytes;
            let address = Arc::as_ptr(page) as usize;
            let owned = self.tree_pages.get(&address).map_or(0, |e| e.tree_refs);
            if Arc::strong_count(page) > owned {
                external += bytes;
            }
        }
        if let Some(snapshot) = &node.snapshot {
            let state = snapshot.state_arc();
            let bytes = state.bytes();
            total += bytes;

            let wrapper_address = Arc::as_ptr(snapshot) as usize;
            let wrappers_held = self
                .tree_wrappers
                .get(&wrapper_address)
                .map_or(0, |w| w.tree_refs);
            let state_address = Arc::as_ptr(state) as usize;
            let distinct_wrappers = self
                .tree_states
                .get(&state_address)
                .map_or(0, |s| s.distinct_wrappers);

            let held_as_wrapper = Arc::strong_count(snapshot) > wrappers_held;
            let held_as_state = Arc::strong_count(state) > distinct_wrappers;
            if held_as_wrapper || held_as_state {
                external += bytes;
            }
        }
        (total, external)
    }

    /// How many segments this tree holds, every namespace together.
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Whether this tree holds nothing at all, roots included.
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// One node by handle.
    pub fn node(&self, id: NodeId) -> &Node {
        &self.nodes[id.index()]
    }

    /// One node by handle, mutably.
    pub(crate) fn node_mut(&mut self, id: NodeId) -> &mut Node {
        &mut self.nodes[id.index()]
    }

    /// The root of `namespace`, if it has ever stored anything.
    pub fn root_of(&self, namespace: &Namespace) -> Option<NodeId> {
        self.roots.get(namespace).copied()
    }

    /// Every live leaf in the tree, every namespace together.
    pub fn leaves(&self) -> Vec<NodeId> {
        let mut leaves: Vec<NodeId> = self
            .nodes
            .iter()
            .enumerate()
            .filter(|(_, node)| node.live && node.is_leaf() && !node.key.is_empty())
            .map(|(index, _)| NodeId(index))
            .collect();
        leaves.sort_by_key(|id| self.node(*id).last_access);
        leaves
    }

    /// Count of live non-root leaves currently in the tree.
    pub(crate) fn live_leaf_count(&self) -> usize {
        self.nodes
            .iter()
            .filter(|node| node.live && node.is_leaf() && !node.key.is_empty())
            .count()
    }

    /// Every live segment holding at least one lease, the roots included.
    pub fn locked_nodes(&self) -> usize {
        self.locked_node_count
    }

    /// Note that every segment on `path` was just reached, at logical time
    /// `now`. Collection orders by this reading.
    pub fn touch(&mut self, path: &[NodeId], now: u64) {
        for id in path {
            let node = self.node_mut(*id);
            if node.live {
                node.last_access = now;
            }
        }
    }

    /// Detach the leaf `id` from the tree and empty it.
    ///
    /// The slot stays in the arena as an empty husk. A handle to a collected
    /// segment therefore keeps naming that segment and never names a slot the
    /// tree has since reused, which is what keeps a stale handle harmless.
    pub fn remove_leaf(&mut self, id: NodeId) -> Result<Node, TreeError> {
        if !self.node(id).live {
            return Err(TreeError::NotALiveLeaf {
                depth: self.node(id).depth,
            });
        }
        if self.node(id).parent().is_none() {
            return Err(TreeError::NotALiveLeaf {
                depth: self.node(id).depth,
            });
        }
        if !self.node(id).is_leaf() {
            return Err(TreeError::NotALiveLeaf {
                depth: self.node(id).depth,
            });
        }
        let parent = self.node(id).parent().expect("checked above");
        let page = self.page_size;
        if let Some(first_key) = first_page_slice(self.node(id).key(), page) {
            let first_owned = first_key.to_vec();
            self.node_mut(parent)
                .children
                .remove(first_owned.as_slice());
        }
        self.counters.collected_nodes += 1;
        let removed = std::mem::replace(
            &mut self.nodes[id.index()],
            Node {
                key: Vec::new(),
                pages: Vec::new(),
                children: BTreeMap::new(),
                parent: None,
                lock_ref: 0,
                depth: 0,
                snapshot: None,
                last_access: 0,
                live: false,
            },
        );
        if removed.live && removed.lock_ref > 0 {
            self.locked_node_count = self.locked_node_count.saturating_sub(1);
        }
        let mut released_pages = Released::new();
        for page_ref in &removed.pages {
            if let Some(rel) = self.track_page_remove(page_ref) {
                released_pages.push(rel);
            }
        }
        let mut released_states = Released::new();
        if let Some(snapshot) = &removed.snapshot {
            if let Some(rel) = self.track_snapshot_remove(snapshot) {
                released_states.push(rel);
            }
        }
        self.record_released(released_pages, released_states);
        Ok(removed)
    }

    /// Every segment on the path from `id` down to the root, `id` included.
    pub fn ancestry(&self, id: NodeId) -> Vec<NodeId> {
        let mut chain = vec![id];
        let mut cursor = id;
        while let Some(parent) = self.node(cursor).parent() {
            chain.push(parent);
            cursor = parent;
        }
        chain.reverse();
        chain
    }

    /// How long a prefix of `tokens` is stored, floored to a whole page.
    pub fn matched_tokens(&self, namespace: &Namespace, tokens: &[u32]) -> usize {
        self.walk(namespace, tokens).tokens
    }

    /// Exact longest common token prefix length between `tokens` and any stored
    /// branch in `namespace` (not floored to a page or gated on a snapshot).
    pub fn lcp_tokens(&self, namespace: &Namespace, tokens: &[u32]) -> usize {
        let Some(mut cursor) = self.roots.get(namespace).copied() else {
            return 0;
        };
        let mut total = 0usize;
        while let Some(child_key) = first_page_slice(&tokens[total..], self.page_size) {
            let Some(child) = self.node(cursor).children.get(child_key).copied() else {
                break;
            };
            let node = self.node(child);
            let common = common_prefix_len(node.key(), &tokens[total..]);
            total += common;
            if common < node.key().len() {
                return total;
            }
            cursor = child;
        }
        if total < tokens.len() {
            let best_tail = self
                .node(cursor)
                .children
                .values()
                .map(|&child| common_prefix_len(self.node(child).key(), &tokens[total..]))
                .max()
                .unwrap_or(0);
            total += best_tail;
        }
        total
    }

    /// Record one query's outcome.
    ///
    /// Counting is separate from matching on purpose: a lookup is an
    /// observation and must not need an exclusive borrow to be made, while the
    /// tallies the caller reports on do.
    pub fn record_query(&mut self, matched_tokens: usize) {
        if matched_tokens > 0 {
            self.counters.hits += 1;
        } else {
            self.counters.misses += 1;
        }
    }

    /// The segments the stored prefix of `tokens` runs through.
    pub fn matched_path(&self, namespace: &Namespace, tokens: &[u32]) -> Vec<NodeId> {
        self.walk(namespace, tokens).path
    }

    /// The pages covering the stored prefix of `tokens`, in order.
    pub fn matched_pages(&self, namespace: &Namespace, tokens: &[u32]) -> Vec<PageRef> {
        let walked = self.walk(namespace, tokens);
        let mut pages = Vec::with_capacity(walked.tokens / self.page_size);
        for (index, id) in walked.path.iter().enumerate() {
            let node = self.node(*id);
            let take = if index + 1 == walked.path.len() {
                walked.tail_pages
            } else {
                node.pages().len()
            };
            pages.extend(node.pages()[..take].iter().cloned());
        }
        pages
    }

    /// Store `tokens` and their pages on the path for `namespace`.
    ///
    /// The tokens are floored to a whole page first. Whatever is already on the
    /// path is kept, and only the remainder is added, so inserting a longer
    /// prefix extends the tree instead of rewriting it.
    pub fn insert(
        &mut self,
        namespace: &Namespace,
        tokens: &[u32],
        pages: &[PageRef],
    ) -> Result<Inserted, TreeError> {
        let storeable = self.page_size * (tokens.len() / self.page_size);
        if storeable == 0 {
            return Err(TreeError::NoWholePage {
                tokens: tokens.len(),
                page_size: self.page_size,
            });
        }
        let needed = storeable / self.page_size;
        if pages.len() < needed {
            return Err(TreeError::PageCount {
                tokens: storeable,
                pages: pages.len(),
                expected: needed,
            });
        }

        let head = &tokens[..storeable];
        let root = self.root_for(namespace);
        let mut cursor = root;
        let mut consumed = 0;

        while let Some(child_key) = first_page_slice(&head[consumed..], self.page_size) {
            let Some(child) = self.node(cursor).children.get(child_key).copied() else {
                break;
            };
            let key_len = self.node(child).key().len();
            let taken =
                self.page_floor(common_prefix_len(self.node(child).key(), &head[consumed..]));
            // The lookup key is the child's own first page, so a taken of zero
            // is unreachable; treat it as "no descent" rather than trusting it.
            if taken == 0 {
                break;
            }
            if taken < key_len {
                // The query stops inside this segment. Cut it in two and hang
                // whatever is left of the query under the new prefix.
                cursor = self.split(child, taken);
                consumed += taken;
                break;
            }
            consumed += taken;
            cursor = child;
        }

        // A checkpoint may only be recorded where a segment ends, so a run is
        // cut at every grid boundary inside it. Without that, a snapshot at a
        // grid-aligned depth would have no segment to land on whenever the
        // caller stored its whole prompt in one call.
        let mut added = 0;
        let mut start = consumed;
        let mut parent = cursor;
        while storeable - start >= self.page_size {
            let boundary = start + (self.grid - start % self.grid);
            let take = if boundary < storeable {
                boundary - start
            } else {
                storeable - start
            };
            let key = head[start..start + take].to_vec();
            let owned = pages[start / self.page_size..(start + take) / self.page_size].to_vec();
            for page_ref in &owned {
                self.track_page_insert(page_ref);
            }
            let child_key = first_page(&key, self.page_size).unwrap_or_default();
            let depth = start + take;
            let id = NodeId(self.nodes.len());
            self.nodes.push(Node {
                key,
                pages: owned,
                children: BTreeMap::new(),
                parent: Some(parent),
                lock_ref: 0,
                depth,
                snapshot: None,
                last_access: 0,
                live: true,
            });
            self.node_mut(parent).children.insert(child_key, id);
            parent = id;
            start += take;
            added += take;
        }

        self.counters.inserted_tokens += added as u64;
        Ok(Inserted {
            tokens: storeable,
            added,
        })
    }

    /// Take one lock on every segment of `path`, the root excluded.
    pub fn lock(&mut self, root: NodeId, path: &[NodeId]) {
        for id in path {
            if *id == root {
                continue;
            }
            let was_unlocked = {
                let node = self.node_mut(*id);
                let u = node.live && node.lock_ref == 0;
                node.add_lock();
                u
            };
            if was_unlocked {
                self.locked_node_count += 1;
            }
        }
    }

    /// Drop one lock from `id` and from every ancestor below `root`.
    ///
    /// The walk is over the node's **current** parent chain rather than a
    /// recorded list, so a split that happened between the lock and this
    /// release is counted correctly. The new prefix a split inserted inherits
    /// the count it needs, which is what keeps that walk symmetric.
    pub fn unlock(&mut self, root: NodeId, terminal: NodeId) -> Result<(), TreeError> {
        let mut cursor = Some(terminal);
        while let Some(id) = cursor {
            if id == root {
                break;
            }
            let became_unlocked = {
                let node = self.node_mut(id);
                node.drop_lock()?;
                node.live && node.lock_ref == 0
            };
            if became_unlocked {
                self.locked_node_count = self.locked_node_count.saturating_sub(1);
            }
            cursor = self.node(id).parent();
        }
        Ok(())
    }

    /// The root for `namespace`, creating an empty one on first use.
    fn root_for(&mut self, namespace: &Namespace) -> NodeId {
        if let Some(id) = self.roots.get(namespace).copied() {
            return id;
        }
        let id = NodeId(self.nodes.len());
        self.nodes.push(Node::empty_root());
        self.locked_node_count += 1;
        self.roots.insert(namespace.clone(), id);
        id
    }

    /// Hang `snapshot` on the segment of `path` that ends at its depth.
    ///
    /// The caller has already checked the depth against the checkpoint grid.
    /// This checks the other half of that promise: that the depth really is a
    /// segment end, so a snapshot is never stored somewhere the restore rule
    /// cannot reach.
    pub fn attach_snapshot(
        &mut self,
        path: &[NodeId],
        snapshot: Snapshot,
    ) -> Result<(), SnapshotError> {
        let depth = snapshot.depth();
        let Some(id) = path
            .iter()
            .copied()
            .find(|id| self.node(*id).depth() == depth)
        else {
            return Err(SnapshotError::NotASegmentEnd { depth });
        };
        let new_arc = Arc::new(snapshot);
        let old = self.node_mut(id).snapshot.replace(Arc::clone(&new_arc));
        if let Some(old_arc) = old {
            if let Some(rel) = self.track_snapshot_remove(&old_arc) {
                self.record_released(Released::new(), vec![rel]);
            }
        }
        self.track_snapshot_insert(&new_arc);
        Ok(())
    }

    /// Walk `tokens` down `namespace`'s tree.
    ///
    /// A namespace with no root walks nothing. The walk stops at the first
    /// segment that disagrees, and at a query that runs out mid-segment.
    fn walk(&self, namespace: &Namespace, tokens: &[u32]) -> Walked {
        let Some(mut cursor) = self.roots.get(namespace).copied() else {
            return Walked::default();
        };
        let mut walked = Walked::default();

        while let Some(child_key) = first_page_slice(&tokens[walked.tokens..], self.page_size) {
            let Some(child) = self.node(cursor).children.get(child_key).copied() else {
                break;
            };
            let node = self.node(child);
            let taken = self.page_floor(common_prefix_len(node.key(), &tokens[walked.tokens..]));
            if taken == 0 {
                break;
            }
            walked.tokens += taken;
            walked.path.push(child);
            if taken < node.key().len() {
                walked.tail_pages = taken / self.page_size;
                return walked;
            }
            walked.tail_pages = node.pages().len();
            cursor = child;
        }
        walked
    }

    /// Where a match would end inside a segment, and how far in.
    ///
    /// Mirrors [`Tree::walk`] step for step, so a split and a match can never
    /// disagree about where one segment ends and the next begins.
    fn split_point(&self, namespace: &Namespace, tokens: &[u32]) -> Option<(NodeId, usize)> {
        let mut cursor = self.roots.get(namespace).copied()?;
        let mut consumed = 0usize;
        while let Some(child_key) = first_page_slice(&tokens[consumed..], self.page_size) {
            let Some(child) = self.node(cursor).children.get(child_key).copied() else {
                break;
            };
            let node = self.node(child);
            let taken = self.page_floor(common_prefix_len(node.key(), &tokens[consumed..]));
            if taken == 0 {
                break;
            }
            if taken < node.key().len() {
                return Some((child, taken));
            }
            consumed += taken;
            cursor = child;
        }
        None
    }

    /// Cut the segment a match ends inside, so the match runs through a real
    /// segment end.
    ///
    /// A match is a reading, and reading is not supposed to change a tree. This
    /// is the one case where it does, and the specification asks for it: a
    /// match ending inside a segment splits it, so that the segment the answer
    /// names ends where the answer says it does. The split shares pages and
    /// inherits the lock count, so it changes what the tree holds by one segment
    /// and nothing else.
    ///
    /// Splitting under a lease is safe because release walks a node's **current**
    /// parent chain, and the new prefix starts with the count it must match.
    pub(crate) fn split_at_match(
        &mut self,
        namespace: &Namespace,
        tokens: &[u32],
    ) -> Option<NodeId> {
        let (child, taken) = self.split_point(namespace, tokens)?;
        Some(self.split(child, taken))
    }

    /// Cut `child` after `taken` tokens, returning the new prefix's handle.
    ///
    /// The suffix keeps its identity, its children, its depth and its lock
    /// count. The new prefix inherits that count.
    fn split(&mut self, child: NodeId, taken: usize) -> NodeId {
        let parent = self
            .node(child)
            .parent()
            .expect("a split segment always hangs below a node");
        let pages_to_prefix = taken / self.page_size;
        let prefix_key = self.node(child).key()[..taken].to_vec();
        let prefix_pages = self.node(child).pages()[..pages_to_prefix].to_vec();

        let inherited_lock = self.node(child).lock_ref;
        let prefix_id = NodeId(self.nodes.len());
        self.nodes.push(Node {
            key: prefix_key,
            pages: prefix_pages,
            children: BTreeMap::new(),
            parent: Some(parent),
            lock_ref: inherited_lock,
            depth: self.parent_depth_of(child) + taken,
            snapshot: None,
            last_access: self.node(child).last_access,
            live: true,
        });
        if inherited_lock > 0 {
            self.locked_node_count += 1;
        }

        let suffix = self.node_mut(child);
        suffix.pages.drain(..pages_to_prefix);
        suffix.key.drain(..taken);
        suffix.parent = Some(prefix_id);

        let page = self.page_size;
        let prefix_key = self.node(prefix_id).key().to_vec();
        let suffix_key_now = self.node(child).key().to_vec();
        self.node_mut(parent)
            .children
            .insert(first_page(&prefix_key, page).unwrap_or_default(), prefix_id);
        self.node_mut(prefix_id)
            .children
            .insert(first_page(&suffix_key_now, page).unwrap_or_default(), child);
        prefix_id
    }

    /// Floor a token count to a whole number of pages.
    fn page_floor(&self, tokens: usize) -> usize {
        tokens / self.page_size * self.page_size
    }

    /// The depth of `id`'s parent ends at.
    fn parent_depth_of(&self, id: NodeId) -> usize {
        self.node(id).depth - self.node(id).key().len()
    }
}

/// Borrowed slice of the first page of `tokens`, avoiding heap allocation on lookups.
fn first_page_slice(tokens: &[u32], page_size: usize) -> Option<&[u32]> {
    if tokens.len() < page_size {
        return None;
    }
    Some(&tokens[..page_size])
}

/// The whole first page of `tokens`, or `None` when no whole page is left.
fn first_page(tokens: &[u32], page_size: usize) -> Option<Vec<u32>> {
    first_page_slice(tokens, page_size).map(<[u32]>::to_vec)
}

/// How many leading tokens two runs agree on.
fn common_prefix_len(left: &[u32], right: &[u32]) -> usize {
    left.iter().zip(right).take_while(|(a, b)| a == b).count()
}

#[cfg(test)]
mod tests {
    use super::{Node, Tree, TreeError, ROOT_LOCK};
    use crate::namespace::Namespace;
    use crate::page::Page;

    const PAGE: usize = 8;
    /// The checkpoint grid these fixtures sit on.
    const GRID: usize = 24;

    fn namespace() -> Namespace {
        Namespace::new("qwen3.5-27b", "affine4-g64", "gdn48-full16").with_salt("agent-a")
    }

    /// A page payload whose first byte is its own index, so a test can tell one
    /// page from another without comparing whole buffers.
    fn pages(count: usize) -> Vec<crate::page::PageRef> {
        (0..count)
            .map(|index| Page::new(index as u64, vec![index as u8; 64]))
            .collect()
    }

    fn tokens(start: u32, count: usize) -> Vec<u32> {
        (0..count as u32).map(|offset| start + offset).collect()
    }

    fn tree() -> Tree {
        Tree::new(PAGE, GRID)
    }

    #[test]
    fn a_run_under_one_page_is_refused_by_name() {
        let mut tree = tree();
        assert_eq!(
            tree.insert(&namespace(), &tokens(0, 7), &pages(1))
                .unwrap_err(),
            TreeError::NoWholePage {
                tokens: 7,
                page_size: PAGE
            }
        );
        assert!(TreeError::NoWholePage {
            tokens: 7,
            page_size: PAGE
        }
        .to_string()
        .contains("under the 8 of a page"));
    }

    #[test]
    fn too_few_pages_for_the_tokens_is_refused_by_name() {
        let mut tree = tree();
        assert_eq!(
            tree.insert(&namespace(), &tokens(0, 16), &pages(1))
                .unwrap_err(),
            TreeError::PageCount {
                tokens: 16,
                pages: 1,
                expected: 2
            }
        );
        assert!(TreeError::PageCount {
            tokens: 16,
            pages: 1,
            expected: 2
        }
        .to_string()
        .contains("16 tokens need 2 pages but 1 were offered"));
    }

    #[test]
    fn an_unaligned_tail_is_not_stored() {
        let mut tree = tree();
        // Ten tokens over a page of eight is one whole page. The tenth token is
        // not promised because no partial page exists.
        let inserted = tree
            .insert(&namespace(), &tokens(0, 10), &pages(2))
            .expect("one whole page is offerable");
        assert_eq!(inserted.tokens(), 8);
        assert_eq!(inserted.added(), 8);
        assert_eq!(tree.matched_tokens(&namespace(), &tokens(0, 10)), 8);
    }

    #[test]
    fn insert_then_match_returns_the_whole_stored_prefix() {
        let mut tree = tree();
        let stored = tokens(0, 24);
        let inserted = tree
            .insert(&namespace(), &stored, &pages(3))
            .expect("three whole pages");
        assert_eq!(inserted.tokens(), 24);
        assert_eq!(tree.matched_tokens(&namespace(), &stored), 24);
        assert_eq!(tree.matched_pages(&namespace(), &stored).len(), 3);
    }

    #[test]
    fn a_match_is_floored_to_a_whole_page() {
        let mut tree = tree();
        let stored = tokens(0, 24);
        tree.insert(&namespace(), &stored, &pages(3))
            .expect("three whole pages");

        assert_eq!(tree.matched_tokens(&namespace(), &tokens(0, 32)), 24);
        assert_eq!(tree.matched_tokens(&namespace(), &tokens(0, 25)), 24);
        assert_eq!(tree.matched_tokens(&namespace(), &tokens(0, 24)), 24);
        // Under a page, and diverging at the first token: nothing.
        assert_eq!(tree.matched_tokens(&namespace(), &tokens(0, 7)), 0);
        assert_eq!(tree.matched_tokens(&namespace(), &tokens(900, 8)), 0);
    }

    #[test]
    fn a_query_shorter_than_a_stored_segment_takes_only_its_pages() {
        let mut tree = tree();
        let stored = tokens(0, 24);
        tree.insert(&namespace(), &stored, &pages(3))
            .expect("three whole pages");

        // The match reports eight tokens, so it reports one page, even though
        // the segment it landed in owns three.
        assert_eq!(tree.matched_tokens(&namespace(), &tokens(0, 8)), 8);
        let matched = tree.matched_pages(&namespace(), &tokens(0, 8));
        assert_eq!(matched.len(), 1);
        assert_eq!(matched[0].bytes(), 64);
    }

    #[test]
    fn a_match_ending_inside_a_segment_splits_it() {
        let mut tree = tree();
        let stored = tokens(0, 16);
        tree.insert(&namespace(), &stored, &pages(2))
            .expect("two whole pages");
        assert_eq!(tree.len(), 2, "one root and one segment");

        // Eight tokens stops inside the sixteen-token segment.
        tree.insert(&namespace(), &tokens(0, 8), &pages(1))
            .expect("the prefix is already there");

        assert_eq!(tree.len(), 3, "the segment was cut in two");
        assert_eq!(tree.matched_tokens(&namespace(), &tokens(0, 8)), 8);
        assert_eq!(tree.matched_tokens(&namespace(), &tokens(0, 16)), 16);
    }

    #[test]
    fn a_split_keeps_the_suffix_identity_and_inherits_its_count() {
        let mut tree = tree();
        tree.insert(&namespace(), &tokens(0, 16), &pages(2))
            .expect("two whole pages");
        let root = tree.root_of(&namespace()).expect("a root");
        let suffix = tree.matched_path(&namespace(), &tokens(0, 16))[0];

        // Hold the suffix, then split it.
        tree.lock(root, &[suffix]);
        assert_eq!(tree.node(suffix).lock_ref(), 1);

        tree.insert(&namespace(), &tokens(0, 8), &pages(1))
            .expect("the prefix is already there");

        // The suffix kept its handle and its count; the new prefix inherited it.
        let path = tree.matched_path(&namespace(), &tokens(0, 16));
        assert_eq!(path.len(), 2);
        assert_eq!(path[1], suffix, "the suffix kept its identity");
        assert_eq!(
            tree.node(suffix).lock_ref(),
            1,
            "the suffix keeps its count"
        );
        assert_eq!(
            tree.node(path[0]).lock_ref(),
            1,
            "the new prefix inherits the count, so a release walk stays symmetric"
        );
    }

    #[test]
    fn a_split_keeps_the_page_identities_and_the_byte_total() {
        let mut tree = tree();
        tree.insert(&namespace(), &tokens(0, 16), &pages(2))
            .expect("two whole pages");
        let before_pages = tree.live_pages();
        let before_bytes = tree.live_bytes();
        assert_eq!((before_pages, before_bytes), (2, 128));

        tree.insert(&namespace(), &tokens(0, 8), &pages(1))
            .expect("the prefix is already there");

        assert_eq!(tree.live_pages(), before_pages, "no page was added");
        assert_eq!(tree.live_bytes(), before_bytes, "no byte was copied");

        // The two halves together hold the pages the one segment held.
        let prefix = tree.matched_pages(&namespace(), &tokens(0, 8));
        let suffix = tree.matched_pages(&namespace(), &tokens(0, 16));
        assert_eq!(prefix.len(), 1);
        assert_eq!(suffix.len(), 2, "one on the prefix, one on the suffix");
        let distinct: std::collections::BTreeSet<_> = suffix.iter().map(|page| page.id()).collect();
        assert_eq!(distinct.len(), 2, "two identities, not four handles");
    }

    #[test]
    fn two_branches_sharing_a_first_token_are_both_findable() {
        // The negative case a first-token child key fails. Both branches start
        // with the same token and differ on the seventh, inside the first page.
        let mut tree = tree();
        let left = vec![10, 11, 12, 13, 14, 15, 16, 17];
        let right = vec![10, 11, 12, 13, 14, 15, 99, 17];

        tree.insert(&namespace(), &left, &pages(1))
            .expect("the left branch");
        let right_pages: Vec<_> = (100..101u64)
            .map(|index| Page::new(index, vec![7u8; 64]))
            .collect();
        tree.insert(&namespace(), &right, &right_pages)
            .expect("the right branch");

        assert_eq!(tree.matched_tokens(&namespace(), &left), 8);
        assert_eq!(tree.matched_tokens(&namespace(), &right), 8);

        let root = tree.root_of(&namespace()).expect("a root");
        assert_eq!(
            tree.node(root).children().count(),
            2,
            "a first-token key would have shadowed one of these branches"
        );
        // Each branch names its own first page.
        let left_matched = tree.matched_pages(&namespace(), &left);
        let right_matched = tree.matched_pages(&namespace(), &right);
        assert_eq!(left_matched.len(), 1);
        assert_eq!(right_matched.len(), 1);
        assert_ne!(
            left_matched[0].id(),
            right_matched[0].id(),
            "the two branches hold different pages"
        );
    }

    #[test]
    fn a_branch_reports_the_longest_match_on_that_branch() {
        let mut tree = tree();
        let trunk = tokens(0, 8);
        let left = [trunk.clone(), tokens(100, 8)].concat();
        let right = [trunk.clone(), tokens(200, 8)].concat();

        tree.insert(&namespace(), &left, &pages(3))
            .expect("the left branch");
        tree.insert(&namespace(), &right, &pages(3))
            .expect("the right branch");

        // The shared trunk plus the left branch's own page is sixteen; the
        // right branch's page does not extend that match.
        assert_eq!(tree.matched_tokens(&namespace(), &left), 16);
        assert_eq!(tree.matched_tokens(&namespace(), &right), 16);
        assert_eq!(tree.matched_tokens(&namespace(), &tokens(100, 8)), 0);
        assert_eq!(tree.matched_tokens(&namespace(), &tokens(0, 8)), 8);
    }

    #[test]
    fn a_different_salt_sees_nothing() {
        let mut tree = tree();
        let stored = tokens(0, 16);
        tree.insert(&namespace(), &stored, &pages(2))
            .expect("two whole pages");

        let other =
            Namespace::new("qwen3.5-27b", "affine4-g64", "gdn48-full16").with_salt("agent-b");
        assert_eq!(tree.matched_tokens(&other, &stored), 0);
        assert!(tree.matched_pages(&other, &stored).is_empty());
        assert!(tree.root_of(&other).is_none());
    }

    #[test]
    fn a_different_model_sees_nothing() {
        let mut tree = tree();
        let stored = tokens(0, 16);
        tree.insert(&namespace(), &stored, &pages(2))
            .expect("two whole pages");

        let other =
            Namespace::new("qwen3.5-27b-draft", "affine4-g64", "gdn48-full16").with_salt("agent-a");
        assert_eq!(tree.matched_tokens(&other, &stored), 0);
    }

    #[test]
    fn an_empty_query_matches_nothing() {
        let mut tree = tree();
        tree.insert(&namespace(), &tokens(0, 16), &pages(2))
            .expect("two whole pages");
        assert_eq!(tree.matched_tokens(&namespace(), &[]), 0);
        assert!(tree.matched_path(&namespace(), &[]).is_empty());
    }

    #[test]
    fn a_namespace_the_tree_has_never_seen_matches_nothing() {
        let tree = tree();
        assert_eq!(tree.matched_tokens(&namespace(), &tokens(0, 16)), 0);
        assert!(tree.is_empty());
    }

    #[test]
    fn reinserting_a_stored_prefix_adds_nothing() {
        let mut tree = tree();
        let stored = tokens(0, 24);
        tree.insert(&namespace(), &stored, &pages(3))
            .expect("three whole pages");
        let again = tree
            .insert(&namespace(), &stored, &pages(3))
            .expect("the same prefix again");
        assert_eq!(again.tokens(), 24);
        assert_eq!(again.added(), 0);
        assert_eq!(tree.live_pages(), 3);
    }

    #[test]
    fn extending_a_stored_prefix_adds_only_the_remainder() {
        let mut tree = tree();
        tree.insert(&namespace(), &tokens(0, 16), &pages(2))
            .expect("two whole pages");
        let longer = tree
            .insert(&namespace(), &tokens(0, 32), &pages(4))
            .expect("four whole pages");
        assert_eq!(longer.tokens(), 32);
        assert_eq!(longer.added(), 16, "only the second half was new");
        assert_eq!(tree.live_pages(), 4);
        assert_eq!(tree.matched_tokens(&namespace(), &tokens(0, 32)), 32);
    }

    #[test]
    fn a_run_is_cut_at_every_grid_boundary_inside_it() {
        // A checkpoint can only be recorded where a segment ends, so a run
        // stored in one call still has to leave a boundary wherever a snapshot
        // could legitimately land.
        let mut tree = Tree::new(PAGE, GRID);
        tree.insert(&namespace(), &tokens(0, 48), &pages(6))
            .expect("six whole pages");
        let path = tree.matched_path(&namespace(), &tokens(0, 48));
        assert_eq!(path.len(), 2, "cut once, at depth 24");
        assert_eq!(tree.node(path[0]).depth(), 24);
        assert_eq!(tree.node(path[1]).depth(), 48);
        assert_eq!(tree.live_bytes(), 384, "cutting moved no page");
        assert_eq!(tree.live_pages(), 6);
    }

    #[test]
    fn a_run_shorter_than_the_grid_stays_one_segment() {
        let mut tree = Tree::new(PAGE, GRID);
        tree.insert(&namespace(), &tokens(0, 16), &pages(2))
            .expect("two whole pages");
        assert_eq!(tree.matched_path(&namespace(), &tokens(0, 16)).len(), 1);
    }

    #[test]
    fn a_run_that_lands_exactly_on_a_boundary_is_cut_there_and_not_short() {
        let mut tree = Tree::new(PAGE, GRID);
        tree.insert(&namespace(), &tokens(0, 24), &pages(3))
            .expect("three whole pages");
        let path = tree.matched_path(&namespace(), &tokens(0, 24));
        assert_eq!(path.len(), 1, "no empty segment after the boundary");
        assert_eq!(tree.node(path[0]).depth(), 24);
    }

    #[test]
    fn every_grid_depth_up_to_the_stored_run_has_a_segment_ending_on_it() {
        // This is the property a snapshot depends on: wherever a checkpoint may
        // legitimately be recorded, the tree has somewhere to put it.
        let mut tree = Tree::new(PAGE, GRID);
        tree.insert(&namespace(), &tokens(0, 72), &pages(9))
            .expect("nine whole pages");
        let path = tree.matched_path(&namespace(), &tokens(0, 72));
        let ends: Vec<usize> = path.iter().map(|id| tree.node(*id).depth()).collect();
        for depth in (GRID..=72).step_by(GRID) {
            assert!(
                ends.contains(&depth),
                "no segment ends at {depth}, so a snapshot there would be unreachable"
            );
        }
    }

    #[test]
    fn a_root_starts_at_one_and_holds_no_tokens() {
        let mut tree = tree();
        tree.insert(&namespace(), &tokens(0, 8), &pages(1))
            .expect("one whole page");
        let root = tree.root_of(&namespace()).expect("a root");
        let node: &Node = tree.node(root);
        assert_eq!(node.lock_ref(), ROOT_LOCK);
        assert!(node.key().is_empty());
        assert!(node.pages().is_empty());
        assert!(!node.is_leaf(), "a root with one child is not a leaf");
        assert_eq!(node.child_count(), 1);
    }

    #[test]
    fn a_segment_reports_its_depth_in_tokens() {
        let mut tree = tree();
        tree.insert(&namespace(), &tokens(0, 24), &pages(3))
            .expect("three whole pages");
        let path = tree.matched_path(&namespace(), &tokens(0, 24));
        assert_eq!(path.len(), 1);
        assert_eq!(tree.node(path[0]).depth(), 24);
        assert_eq!(tree.node(path[0]).page_bytes(), 192);
    }

    #[test]
    fn the_ancestry_runs_from_the_root_down_to_the_node() {
        let mut tree = tree();
        let trunk = tokens(0, 8);
        let left = [trunk.clone(), tokens(100, 8)].concat();
        // Two inserts, so the tree holds a trunk segment and a leaf below it
        // rather than one long segment.
        tree.insert(&namespace(), &trunk, &pages(1))
            .expect("the trunk");
        tree.insert(&namespace(), &left, &pages(2))
            .expect("the left branch");
        let root = tree.root_of(&namespace()).expect("a root");
        let path = tree.matched_path(&namespace(), &left);
        assert_eq!(path.len(), 2, "a trunk and a leaf");
        let leaf = path[1];

        let chain = tree.ancestry(leaf);
        assert_eq!(chain.first().copied(), Some(root));
        assert_eq!(chain.last().copied(), Some(leaf));
    }

    #[test]
    fn an_unlock_below_an_unlockable_count_is_reported() {
        let mut tree = tree();
        tree.insert(&namespace(), &tokens(0, 8), &pages(1))
            .expect("one whole page");
        let root = tree.root_of(&namespace()).expect("a root");
        let leaf = tree.matched_path(&namespace(), &tokens(0, 8))[0];
        // Nothing holds this segment, so one release is one too many.
        assert_eq!(tree.unlock(root, leaf), Err(TreeError::LockUnderflow));
    }

    #[test]
    fn a_lock_and_a_release_walk_stop_before_the_root() {
        let mut tree = tree();
        let trunk = tokens(0, 8);
        let left = [trunk.clone(), tokens(100, 8)].concat();
        tree.insert(&namespace(), &trunk, &pages(1))
            .expect("the trunk");
        tree.insert(&namespace(), &left, &pages(2))
            .expect("the left branch");
        let root = tree.root_of(&namespace()).expect("a root");
        let path = tree.matched_path(&namespace(), &left);
        assert_eq!(path.len(), 2, "a trunk and a leaf");

        tree.lock(root, &path);
        for id in &path {
            assert_eq!(tree.node(*id).lock_ref(), 1);
        }
        assert_eq!(
            tree.node(root).lock_ref(),
            ROOT_LOCK,
            "the root never moves"
        );

        tree.unlock(root, *path.last().expect("a leaf"))
            .expect("balanced");
        for id in &path {
            assert_eq!(tree.node(*id).lock_ref(), 0);
        }
        assert_eq!(tree.node(root).lock_ref(), ROOT_LOCK);
    }
}
