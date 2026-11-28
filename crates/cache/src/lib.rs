#![forbid(unsafe_code)]

//! The engine's prefix cache.
//!
//! A paged radix tree over token sequences, with the gated-delta state a hybrid
//! model needs, a byte budget, a memory admission gate, and cancellation fences
//! that keep an unfinished operation's pages out of the pool.
//!
//! # What this crate is not
//!
//! This crate is **not** wired to the engine, the model or the device. It is a
//! callable, tested policy surface on its own, proven with small synthetic
//! payloads. Two things follow from that and are stated here rather than left
//! for a reader to infer:
//!
//! - A passing check here is not a real-model cache result. Nothing in this
//!   crate has run a prompt through real weights.
//! - This crate does not measure a device peak. Its reservation arithmetic is
//!   over caller-declared bytes, so the 64 GB bound is only measured on the
//!   target machine with real weights and real resident state.
//!
//! The cold SSD tier is off by default and is built here: `cold::ColdTier` owns
//! the files, the quota and the worker, and the engine's prefix cache can hold
//! one behind it. The read method it uses, and the latency it reaches, are
//! questions for the target machine rather than for this crate.
//!
//! # The whole cycle
//!
//! Small synthetic payloads, and every step asserted. This runs.
//!
//! ```
//! use cache::{
//!     Admission, CacheConfig, GatedDelta, Namespace, Page, PeakRequest, PrefixCache,
//!     SessionId, Snapshot,
//! };
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let namespace = Namespace::new("qwen3.5-27b", "affine4-g64", "gdn48-full16")
//!     .with_salt("agent-a");
//!
//! // The budget covers the checkpoint's state as well as its pages. Both are
//! // resident memory, and admission above already counted the gated-delta half;
// // a budget that counted only pages would promise reusability the cache does
//! // not have.
//! let config = CacheConfig::new(8, 12, 6 * 64 + 32, 60_000)?;
//! assert_eq!(config.grid(), 24, "the least common multiple of 8 and 12");
//! let mut cache = PrefixCache::new(config)?;
//!
//! // Admission comes first. The reservation is taken before a byte of payload
//! // exists, and it is held for as long as the payload lives.
//! let mut admission = Admission::new(1 << 30, 1 << 28)?;
//! let peak = PeakRequest { kv: 6 * 64, gdn: 32, ..Default::default() };
//! let reservation = admission.reserve(SessionId(1), peak)?;
//! assert_eq!(reservation.bytes(), peak.total()?);
//!
//! // Only now does the caller fill pages.
//! let tokens: Vec<u32> = (0..48u32).map(|offset| 1000 + offset).collect();
//! let pages: Vec<_> = (0..6u64).map(|id| Page::new(id, vec![id as u8; 64])).collect();
//! let snapshot = Snapshot::complete(
//!     24,
//!     GatedDelta { convolution: vec![1; 8], recurrent: vec![2; 24] },
//! );
//! let inserted = cache.insert(&namespace, &tokens, &pages, Some(snapshot))?;
//! assert_eq!(inserted.tokens(), 48);
//!
//! // The answer states what to restore and what to replay.
//! let now_ms = 1_000;
//! let matched = cache.match_prefix(&namespace, &tokens, now_ms);
//! assert_eq!(matched.matched_tokens(), 48);          // the key-value track
//! assert_eq!(matched.pages().len(), 6);
//! assert_eq!(matched.snapshot_depth(), Some(24));   // the gated-delta track
//! assert_eq!(matched.replay_tokens(), 24);          // the rest must run
//!
//! // A lease keeps the prefix out of collection. A fence keeps its pages out
//! // even after the lease is gone, until the device finishes with them.
//! let lease = cache.lock(&matched);
//! let fence = cache.begin_operation(&matched);
//! cache.release(lease);
//! assert!(cache.stats().pinned_pages > 0);
//!
//! assert_eq!(cache.stats().live_bytes, 6 * 64 + 32, "state is resident too");
//! assert_eq!(cache.stats().snapshot_bytes, 32);
//!
//! // Completing the fence returns the pages to the pool with no further call.
//! fence.complete();
//! assert_eq!(cache.gc(now_ms)?.evicted, 0, "the budget is exactly the live set");
//!
//! // A budget below the live set collects on the next sweep. The 48-token run
//! // was cut at the grid into two segments, because a checkpoint can only be
//! // recorded where a segment ends.
//! //
//! // The tight cache gets its own pages and lets go of its handle before the
//! // sweep. A page is shared: the tree, an answer and a lease can each hold
//! // one, and a page that left the tree while somebody still holds it is a
//! // page the process still has, so it counts as live and against the budget.
//! // Sharing the first cache's pages would leave the first cache holding them,
//! // and the sweep would give up both segments without freeing anything.
//! let mut tight = PrefixCache::new(config.with_hot_budget(64))?;
//! let tight_pages: Vec<_> = (0..6u64).map(|id| Page::new(id, vec![id as u8; 64])).collect();
//! tight.insert(&namespace, &tokens, &tight_pages, None)?;
//! drop(tight_pages);
//! assert_eq!(tight.stats().live_pages, 6, "cutting moved no page");
//! assert_eq!(tight.gc(now_ms)?.evicted, 2);
//! assert_eq!(tight.stats().live_pages, 0);
//!
//! admission.complete(&reservation);
//! # Ok(())
//! # }
//! ```

pub mod admission;
pub mod cache;
pub mod cold;
pub mod evict;
pub mod fence;
pub mod namespace;
pub mod page;
pub mod restore;
pub mod tree;
pub mod visual;

pub use admission::{Admission, AdmissionError, PeakRequest, Reservation, SessionId};
pub use cache::{CacheError, PrefixCache, PrefixLease};
pub use cold::{
    crc32c, ColdConfig, ColdConfigBuilder, ColdConfigError, ColdCounters, ColdError, ColdEvent,
    ColdRestore, ColdTier, Crc32c, DiskReservation, NamespaceDigest, RestorePoint,
};
pub use evict::{GcReport, Stats};
pub use fence::{Fence, Pins};
pub use namespace::{Namespace, NamespaceIdentity};
pub use page::{Page, PageBacking, PageId, PageRef};
pub use restore::{GatedDelta, Part, Restore, Snapshot, SnapshotError};
pub use tree::{Inserted, Node, NodeId, Tree, TreeError};

use std::error::Error;
use std::fmt;

/// The hot tier's shape and its two quotas.
///
/// Both quotas are explicit. A byte budget bounds retention and a time-to-live
/// bounds staleness, and neither has a default, because a default here would be
/// a memory decision nobody made on purpose.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CacheConfig {
    page_size: usize,
    gdn_chunk: usize,
    hot_bytes: u64,
    ttl_ms: u64,
}

impl CacheConfig {
    /// A configuration, or the reason this one cannot work.
    ///
    /// This is the only way to build one. The fields are private precisely so a
    /// struct literal cannot produce a configuration whose grid overflows, and
    /// the three refusals land here rather than at the first checkpoint.
    pub fn new(
        page_size: usize,
        gdn_chunk: usize,
        hot_bytes: u64,
        ttl_ms: u64,
    ) -> Result<Self, ConfigError> {
        // Checked first, so nothing is ever built from a pair that has no grid.
        checkpoint_grid(page_size, gdn_chunk)?;
        Ok(Self {
            page_size,
            gdn_chunk,
            hot_bytes,
            ttl_ms,
        })
    }

    /// The same configuration under a different byte budget.
    ///
    /// A budget is a decision a caller makes per cache, so it gets its own
    /// constructor rather than a field it could also get wrong at the call
    /// site.
    pub fn with_hot_budget(self, hot_bytes: u64) -> Self {
        Self { hot_bytes, ..self }
    }

    /// Tokens per key-value page. Only a non-zero value is required; no source
    /// contract asks for a power of two, so none is imposed.
    pub fn page_size(&self) -> usize {
        self.page_size
    }

    /// Tokens per gated-delta chunk.
    pub fn gdn_chunk(&self) -> usize {
        self.gdn_chunk
    }

    /// The hot tier's byte budget.
    pub fn hot_bytes(&self) -> u64 {
        self.hot_bytes
    }

    /// How long an unaccessed leaf survives, in milliseconds.
    pub fn ttl_ms(&self) -> u64 {
        self.ttl_ms
    }

    /// The checkpoint grid: the least common multiple of the page size and the
    /// gated-delta chunk size.
    ///
    /// Infallible, because [`CacheConfig::new`] already proved the arithmetic
    /// holds for this pair.
    pub fn grid(&self) -> usize {
        let grid = checkpoint_grid(self.page_size, self.gdn_chunk);
        debug_assert!(grid.is_ok(), "a validated configuration keeps its grid");
        // The pair was checked in `new`, so this cannot fail.
        grid.unwrap_or(self.page_size)
    }
}

/// The depth a checkpoint must land on: the least common multiple of the page
/// size and the gated-delta chunk size.
///
/// Page alignment alone is not enough. A depth that is a whole number of pages
/// can still fall inside a gated-delta chunk, and a snapshot taken there is a
/// restore point the model cannot reconstruct. The arithmetic is checked, so a
/// configuration that overflows is refused rather than silently wrapped into a
/// small and wrong grid.
pub fn checkpoint_grid(page_size: usize, gdn_chunk: usize) -> Result<usize, ConfigError> {
    if page_size == 0 {
        return Err(ConfigError::ZeroPageSize);
    }
    if gdn_chunk == 0 {
        return Err(ConfigError::ZeroChunkSize);
    }
    let divisor = gcd(page_size, gdn_chunk);
    let factor = gdn_chunk / divisor;
    page_size
        .checked_mul(factor)
        .ok_or(ConfigError::GridOverflow {
            page_size,
            gdn_chunk,
        })
}

/// The greatest common divisor, by the subtraction form so the crate needs no
/// numeric dependency for it.
fn gcd(mut left: usize, mut right: usize) -> usize {
    while right != 0 {
        let remainder = left % right;
        left = right;
        right = remainder;
    }
    left
}

/// Why a configuration cannot be used.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConfigError {
    /// A page size of zero. Every other number is measured in pages.
    ZeroPageSize,
    /// A gated-delta chunk size of zero. There would be no chunk to align to.
    ZeroChunkSize,
    /// The least common multiple does not fit in a `usize`.
    GridOverflow {
        /// The page size that was asked for.
        page_size: usize,
        /// The chunk size that was asked for.
        gdn_chunk: usize,
    },
}

impl fmt::Display for ConfigError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroPageSize => {
                formatter.write_str("the page size is zero and every length is measured in pages")
            }
            Self::ZeroChunkSize => {
                formatter.write_str("the gated-delta chunk size is zero and there is no chunk")
            }
            Self::GridOverflow {
                page_size,
                gdn_chunk,
            } => write!(
                formatter,
                "a page size of {page_size} and a gated-delta chunk size of {gdn_chunk} \
                 have a least common multiple too large to hold"
            ),
        }
    }
}

impl Error for ConfigError {}

#[cfg(test)]
mod tests {
    use super::{checkpoint_grid, CacheConfig, ConfigError};

    #[test]
    fn a_zero_page_size_is_refused_by_name() {
        assert_eq!(
            CacheConfig::new(0, 12, 1 << 20, 60_000).unwrap_err(),
            ConfigError::ZeroPageSize
        );
        assert!(ConfigError::ZeroPageSize
            .to_string()
            .contains("page size is zero"));
    }

    #[test]
    fn a_zero_chunk_size_is_refused_by_name() {
        assert_eq!(
            CacheConfig::new(8, 0, 1 << 20, 60_000).unwrap_err(),
            ConfigError::ZeroChunkSize
        );
        assert!(ConfigError::ZeroChunkSize
            .to_string()
            .contains("chunk size is zero"));
    }

    #[test]
    fn a_zero_size_is_refused_before_anything_is_allocated() {
        // The refusal has to come from the constructor, not from the first
        // insert. A configuration with a zero page size has no correct
        // behaviour to fall back to later.
        let refused = CacheConfig::new(0, 12, 0, 0);
        assert!(refused.is_err());
    }

    #[test]
    fn an_overflowing_grid_is_refused_rather_than_wrapped() {
        // A wrapped grid would be a small, plausible and wrong grid: every
        // checkpoint would be refused and no error would ever be seen.
        let big = usize::MAX;
        assert_eq!(
            checkpoint_grid(big, big - 1).unwrap_err(),
            ConfigError::GridOverflow {
                page_size: big,
                gdn_chunk: big - 1,
            }
        );
        assert!(checkpoint_grid(usize::MAX, usize::MAX - 1)
            .unwrap_err()
            .to_string()
            .contains("too large to hold"));
    }

    #[test]
    fn a_page_size_that_is_not_a_power_of_two_is_accepted() {
        // No source contract asks for a power of two, so imposing one would be
        // a restriction with nothing behind it.
        let config = CacheConfig::new(12, 5, 1 << 20, 60_000).expect("12 is a legal page size");
        assert_eq!(config.page_size(), 12);
        assert_eq!(config.grid(), 60);
    }

    #[test]
    fn the_grid_is_the_least_common_multiple() {
        assert_eq!(checkpoint_grid(8, 12).unwrap(), 24);
        assert_eq!(checkpoint_grid(7, 13).unwrap(), 91);
        assert_eq!(checkpoint_grid(16, 16).unwrap(), 16);
        assert_eq!(checkpoint_grid(1, 9).unwrap(), 9);
    }

    #[test]
    fn the_grid_is_a_multiple_of_both_sizes() {
        // The property the grid exists for: a checkpoint on it is on a page
        // boundary and on a chunk boundary at the same time.
        for (page_size, gdn_chunk) in [(8, 12), (12, 5), (64, 64), (16, 24)] {
            let grid = checkpoint_grid(page_size, gdn_chunk).unwrap();
            assert_eq!(
                grid % page_size,
                0,
                "{grid} must be a multiple of {page_size}"
            );
            assert_eq!(
                grid % gdn_chunk,
                0,
                "{grid} must be a multiple of {gdn_chunk}"
            );
        }
    }

    #[test]
    fn a_page_size_larger_than_the_chunk_is_still_accepted() {
        // The grid is a common multiple, not a maximum.
        let config = CacheConfig::new(64, 8, 1 << 20, 60_000).expect("a large page is legal");
        assert_eq!(config.grid(), 64);
    }

    #[test]
    fn a_configuration_carries_both_quotas() {
        let config = CacheConfig::new(8, 12, 4096, 30_000).expect("legal");
        assert_eq!(config.hot_bytes(), 4096);
        assert_eq!(config.ttl_ms(), 30_000);
    }

    #[test]
    fn a_budget_can_be_lowered_without_revalidating() {
        // Lowering a budget is the pressure case, and it must not be the
        // caller's job to restate the page and chunk sizes to do it.
        let config = CacheConfig::new(8, 12, 4096, 30_000)
            .expect("legal")
            .with_hot_budget(64);
        assert_eq!(config.hot_bytes(), 64);
        assert_eq!(config.grid(), 24);
        assert_eq!(config.page_size(), 8);
    }

    #[test]
    fn a_zero_budget_is_a_legal_choice_not_a_mistake() {
        // Retaining nothing is a decision, and the budget is where a caller
        // makes it. Refusing this would remove an option rather than catch a
        // fault.
        let config = CacheConfig::new(8, 12, 0, 0).expect("a zero budget is legal");
        assert_eq!(config.hot_bytes(), 0);
        assert_eq!(config.ttl_ms(), 0);
    }
}
