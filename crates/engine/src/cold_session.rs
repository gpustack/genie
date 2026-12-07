//! The cold-restore session: the verification kit for the cold tier's wiring.
//!
//! The tier is consulted by the engine's restore path, and that claim is worth
//! nothing unless three things hold at once:
//!
//! 1. **The tier is consulted.** A run whose tree cannot serve the prompt
//!    asks the tier, and the tier's own counters say it answered.
//! 2. **The restore is correct.** The pages that come back hold the bytes
//!    that went in, not merely the right number of pages.
//! 3. **The admission accounting is honest.** The tier's disk bytes are not
//!    charged to the memory gate, and the bytes a promotion brings into the
//!    tree are covered by the standing reservation like any other page.
//!
//! **The session.** The first run stores a prefix and offers it to the tier.
//! The second run opens a cache whose tree is empty, asks the tier, and takes
//! its answer. [`prepare`] is the first run and [`replay`] is the second, and
//! [`replay`] reports the three claims as named verdicts.
//!
//! **On the device.** The same session with real weights is the coordinator's
//! run: the commands are named in the receipt, and the procedure is the one
//! this module describes.

use std::time::Duration;

use crate::prefix_cache::{PrefixCache, PrefixCacheError};
use cache::namespace::Namespace;
use cache::page::PageRef;
use cache::restore::{Restore, Snapshot};

/// How long the kit waits for the tier to answer, and how often it looks.
const POLL_INTERVAL: Duration = Duration::from_millis(2);
const POLLS: usize = 500;

/// What a replayed session found.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionOutcome {
    /// Whether the tier was asked, and answered.
    pub tier_consulted: bool,
    /// Whether the pages that came back hold the bytes that went in.
    pub restore_correct: bool,
    /// Whether the gate holds the tree's reservation and not the tier's disk.
    pub accounting_honest: bool,
    /// How deep the restore was.
    pub restored_depth: usize,
    /// The bytes the tier holds on disk.
    pub cold_disk_bytes: u64,
    /// The bytes the gate holds.
    pub committed_bytes: u64,
}

impl SessionOutcome {
    /// Whether the session proved all three claims.
    pub fn proved_everything(&self) -> bool {
        self.tier_consulted && self.restore_correct && self.accounting_honest
    }

    /// The three claims and what became of them, by name.
    pub fn claims(&self) -> [(&'static str, bool); 3] {
        [
            ("tier_consulted", self.tier_consulted),
            ("restore_correct", self.restore_correct),
            ("accounting_honest", self.accounting_honest),
        ]
    }
}

/// The first run of a session: store a prefix and offer it to the tier.
///
/// The tier waits out its publication delay before it writes, and the clock
/// is the one the caller passes, so the kit advances the clock rather than
/// waiting on the wall.
///
/// # Errors
///
/// Returns the cache's own error when the store is refused, and the tier's
/// when the tier refuses the prefix for a reason that is not back-pressure.
pub fn prepare(
    cache: &mut PrefixCache,
    namespace: &Namespace,
    tokens: &[u32],
    pages: &[PageRef],
    snapshot: Option<Snapshot>,
    now_ms: u64,
) -> Result<(), PrefixCacheError> {
    cache.store(namespace, tokens, pages, snapshot, now_ms)?;
    cache.persist_to_cold(namespace, tokens, now_ms)?;
    if !wait_for_persist(cache, now_ms) {
        return Err(PrefixCacheError::Cold(
            cache::cold::ColdError::PayloadUnreadable,
        ));
    }
    Ok(())
}

/// The second run of a session: a cache whose tree is empty asks the tier.
///
/// The answer arrives on the tier's own worker, so the kit polls until it
/// does. The three claims are reported rather than asserted, so a caller can
/// say which one failed.
///
/// `expected` is the pages that were stored. The restore is correct when the
/// pages that come back hold the same bytes, which is a stronger claim than
/// the right number of pages.
pub fn replay(
    cache: &mut PrefixCache,
    namespace: &Namespace,
    tokens: &[u32],
    expected: &[PageRef],
    now_ms: u64,
) -> SessionOutcome {
    let asked_before = cache.cold_counters().adopted;
    let mut restored: Option<Restore> = None;
    for _ in 0..POLLS {
        let found = cache.match_with_cold(namespace, tokens, now_ms);
        if found.matched_tokens() > 0 {
            restored = Some(found);
            break;
        }
        std::thread::sleep(POLL_INTERVAL);
    }
    let asked_after = cache.cold_counters().adopted;

    let tier_consulted = asked_after > asked_before;
    let restore_correct = restored
        .as_ref()
        .is_some_and(|found| pages_hold_the_same_bytes(found.pages(), expected));
    let cold_disk_bytes = cache.cold_disk_bytes();
    let committed_bytes = cache.committed_bytes();
    // The gate holds the tree's standing reservation and nothing else. The
    // tier's disk bytes are disk, and a promotion's pages are the tree's, so
    // the standing reservation is what has to cover them.
    let accounting_honest =
        cache.standing_covers_live() && committed_bytes >= cache.hot_bytes() && cold_disk_bytes > 0;

    SessionOutcome {
        tier_consulted,
        restore_correct,
        accounting_honest,
        restored_depth: restored.as_ref().map_or(0, |found| found.matched_tokens()),
        cold_disk_bytes,
        committed_bytes,
    }
}

/// Wait for the tier to publish what was offered to it.
///
/// The clock moves forward rather than the wall, because the delay the tier
/// waits out is measured against the clock the caller passes.
fn wait_for_persist(cache: &mut PrefixCache, now_ms: u64) -> bool {
    let mut clock = now_ms;
    for _ in 0..POLLS {
        cache.poll_cold(clock);
        if cache.cold_counters().persisted > 0 {
            return true;
        }
        clock = clock.saturating_add(1_000);
        std::thread::sleep(POLL_INTERVAL);
    }
    false
}

/// Whether two sets of pages hold the same bytes.
///
/// The identity of a page is not compared. A page that travelled through the
/// disk is a different allocation from the one that was written, and what has
/// to be the same is what it holds.
fn pages_hold_the_same_bytes(restored: &[PageRef], expected: &[PageRef]) -> bool {
    restored.len() == expected.len()
        && restored
            .iter()
            .zip(expected.iter())
            .all(|(left, right)| left.bytes() == right.bytes())
}

#[cfg(test)]
mod tests {
    use super::{prepare, replay};
    use crate::qwen3_5_test_support::{cache_with_cold, facts, layout, Root};
    use cache::page::{Page, PageRef};
    use cache::restore::{GatedDelta, Snapshot};

    /// The pages the fixture's layout describes.
    fn pages(count: usize) -> Vec<PageRef> {
        let page_bytes = layout(32).page_bytes();
        (0..count)
            .map(|index| Page::new(index as u64, vec![9u8; page_bytes]))
            .collect()
    }

    /// The snapshot the fixture's gated-delta layers describe.
    fn snapshot(depth: usize) -> Snapshot {
        Snapshot::complete(
            depth,
            GatedDelta {
                convolution: vec![1u8; 3 * 1536],
                recurrent: vec![2u8; 3 * 4096],
            },
        )
    }

    /// The session replays through the engine and proves its three claims.
    ///
    /// The first run stores a prefix and offers it to the tier. The second
    /// run opens a cache whose tree is empty, so the only thing that can
    /// serve the prompt is the tier's answer.
    #[test]
    fn the_session_replays_through_the_engine_and_proves_its_three_claims() {
        let root = Root::new("session");
        let namespace = facts().namespace(&layout(32), "genie");
        // The tier's minimum restore depth is the product's, so the prefix
        // has to reach it.
        let depth = 2048usize;
        let tokens: Vec<u32> = (0..depth as u32).collect();
        let stored = pages(depth / 32);

        // The first run.
        let mut first = cache_with_cold(&root, 8 << 20);
        prepare(
            &mut first,
            &namespace,
            &tokens,
            &stored,
            Some(snapshot(depth)),
            0,
        )
        .expect("the first run stores the prefix and offers it to the tier");
        first.shutdown_cold();
        drop(first);

        // The second run: a cache whose tree is empty.
        let mut second = cache_with_cold(&root, 8 << 20);
        let outcome = replay(&mut second, &namespace, &tokens, &stored, 0);

        assert!(
            outcome.tier_consulted,
            "the tier was asked, and its own counters say it answered"
        );
        assert!(
            outcome.restore_correct,
            "the pages that came back hold the bytes that went in"
        );
        assert!(
            outcome.accounting_honest,
            "the gate holds the tree's reservation and not the tier's disk"
        );
        assert_eq!(outcome.restored_depth, depth, "the whole prefix came back");
        assert!(
            outcome.cold_disk_bytes > 0,
            "and the tier is the one holding it on disk"
        );
        assert_eq!(
            outcome.committed_bytes,
            second.hot_bytes(),
            "the gate's bytes are the tree's standing reservation alone"
        );
        assert_eq!(
            outcome.claims(),
            [
                ("tier_consulted", true),
                ("restore_correct", true),
                ("accounting_honest", true),
            ]
        );
    }
}
