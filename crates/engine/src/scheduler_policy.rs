//! Prefill chunking and queue-ordering policies shared across resident loops.
//!
//! Two policies live here:
//! - [`PrefillLatencyTracker`] + [`plan_prefill_chunk_rows`]: dynamically sizes
//!   interleaved prefill chunks from an EWMA of observed `ms/row` so active
//!   decode streams stay within a bounded inter-token pause, and splits
//!   uncontended cold prefills evenly whenever a fixed-size chunk would leave a
//!   sub-saturation tail spill (`1..BALANCED_TAIL_THRESHOLD_ROWS`).
//! - [`select_next_prefill_slot`]: orders runnable prefill slots by Shortest
//!   Remaining Prefill First (SRPT) with aging anti-starvation and visual
//!   checkpoint-leader precedence.

use std::time::{Duration, Instant};

/// Target maximum decode inter-token latency pause (in ms) caused by one
/// interleaved prefill chunk while decode requests are streaming.
pub const DEFAULT_DECODE_GAP_TARGET_MS: f64 = 120.0;

/// Lower bound on dynamic interleaved prefill chunk rows so GPU matrix tiles
/// remain well-utilized even on slower hardware.
pub const MIN_INTERLEAVED_CHUNK_ROWS: usize = 64;

/// Tile-friendly alignment step for dynamic and balanced chunk sizes.
pub const CHUNK_ALIGNMENT_ROWS: usize = 64;

/// Minimum row count required for a chunk timing sample to update the latency
/// EWMA (smaller chunks are launch-bound rather than throughput-representative).
pub const MIN_OBSERVATION_ROWS: usize = 16;

/// Tail remainder strictly below this threshold triggers balanced chunk
/// splitting on uncontended prefills to avoid a low-reuse memory-bound tail
/// launch (for example `1024 + 1024 + 31` -> `704 + 704 + 671`).
pub const BALANCED_TAIL_THRESHOLD_ROWS: usize = 128;

/// Smoothing factor (`alpha`) for the prefill `ms/row` EWMA.
const EWMA_ALPHA: f64 = 0.25;

/// Wait duration after which a queued prefill overrides SRPT to prevent
/// starvation behind repeated short arrivals.
pub const DEFAULT_SRPT_AGING_WINDOW: Duration = Duration::from_secs(2);

/// Tracks an exponentially weighted moving average of GPU prefill latency per
/// token row and derives a time-budgeted interleaved chunk size.
#[derive(Debug, Clone)]
pub struct PrefillLatencyTracker {
    ewma_ms_per_row: Option<f64>,
    decode_gap_target_ms: f64,
}

impl Default for PrefillLatencyTracker {
    fn default() -> Self {
        Self::new(DEFAULT_DECODE_GAP_TARGET_MS)
    }
}

impl PrefillLatencyTracker {
    /// Create a tracker targeting at most `decode_gap_target_ms` per
    /// interleaved prefill chunk.
    pub fn new(decode_gap_target_ms: f64) -> Self {
        let target = if decode_gap_target_ms.is_finite() && decode_gap_target_ms > 0.0 {
            decode_gap_target_ms
        } else {
            DEFAULT_DECODE_GAP_TARGET_MS
        };
        Self {
            ewma_ms_per_row: None,
            decode_gap_target_ms: target,
        }
    }

    /// Record one completed prefill chunk (`rows` tokens taking `elapsed_ms`).
    pub fn observe(&mut self, rows: usize, elapsed_ms: f64) {
        if rows < MIN_OBSERVATION_ROWS || !elapsed_ms.is_finite() || elapsed_ms <= 0.0 {
            return;
        }
        let sample = elapsed_ms / rows as f64;
        if !sample.is_finite() || sample <= 0.0 {
            return;
        }
        self.ewma_ms_per_row = Some(match self.ewma_ms_per_row {
            Some(prev) => EWMA_ALPHA * sample + (1.0 - EWMA_ALPHA) * prev,
            None => sample,
        });
    }

    /// Current smoothed `ms/row` estimate, if at least one valid chunk has
    /// been observed.
    #[cfg(test)]
    pub fn ewma_ms_per_row(&self) -> Option<f64> {
        self.ewma_ms_per_row
    }

    /// Compute the interleaved prefill chunk limit in rows, bounded by
    /// `[MIN_INTERLEAVED_CHUNK_ROWS.min(max_rows), max_rows]`.
    ///
    /// Returns `max_rows` before the first observation so cold-start behavior
    /// matches the static baseline.
    pub fn interleaved_chunk_limit(&self, max_rows: usize) -> usize {
        if max_rows == 0 {
            return 0;
        }
        let Some(ms_per_row) = self.ewma_ms_per_row else {
            return max_rows;
        };
        let min_rows = MIN_INTERLEAVED_CHUNK_ROWS.min(max_rows);
        let raw_budget = (self.decode_gap_target_ms / ms_per_row).floor();
        if !raw_budget.is_finite() || raw_budget <= 0.0 {
            return min_rows;
        }
        let raw_rows = (raw_budget as usize).min(max_rows);
        let aligned = (raw_rows / CHUNK_ALIGNMENT_ROWS) * CHUNK_ALIGNMENT_ROWS;
        aligned.clamp(min_rows, max_rows)
    }
}

/// Choose the row count for the next prefill chunk starting at `index` toward
/// `last`, respecting `block_limit`, optional `capture_depth`, and optional
/// `capture_plan_rows`.
///
/// When `balanced` is true (uncontended cold prefill) and neither
/// `capture_depth` nor `capture_plan_rows` clamps the chunk below
/// `block_limit`, any remainder that would leave a sub-saturation tail spill
/// (`0 < remaining % block_limit < BALANCED_TAIL_THRESHOLD_ROWS`) is split
/// evenly across the same number of chunks, rounded up to
/// [`CHUNK_ALIGNMENT_ROWS`].
pub fn plan_prefill_chunk_rows(
    index: usize,
    last: usize,
    capture_depth: Option<usize>,
    capture_plan_rows: Option<usize>,
    block_limit: usize,
    balanced: bool,
) -> usize {
    let remaining = last.saturating_sub(index);
    if remaining == 0 {
        return 1;
    }
    let mut hard_limit = block_limit.max(1);
    let mut clamped_by_hard_cap = false;
    if let Some(depth) = capture_depth {
        if depth > index {
            let cap = depth - index;
            if cap < hard_limit {
                hard_limit = cap;
                clamped_by_hard_cap = true;
            }
        }
    }
    if let Some(plan_rows) = capture_plan_rows {
        if plan_rows < hard_limit {
            hard_limit = plan_rows;
            clamped_by_hard_cap = true;
        }
    }
    if hard_limit == 0 {
        return 1;
    }
    if remaining <= hard_limit {
        return remaining.max(1);
    }
    if balanced && !clamped_by_hard_cap && hard_limit >= BALANCED_TAIL_THRESHOLD_ROWS * 2 {
        let tail = remaining % hard_limit;
        if tail > 0 && tail < BALANCED_TAIL_THRESHOLD_ROWS {
            let chunks = remaining.div_ceil(hard_limit);
            let even = remaining.div_ceil(chunks);
            let aligned = even.div_ceil(CHUNK_ALIGNMENT_ROWS) * CHUNK_ALIGNMENT_ROWS;
            return aligned.clamp(1, hard_limit);
        }
    }
    hard_limit.max(1)
}

/// Runnable prefill slot descriptor used by [`select_next_prefill_slot`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefillCandidate {
    /// Position of this slot in the resident's `prefilling` queue.
    pub slot_index: usize,
    /// Remaining prefill rows (`0` for unstarted `Pending` slots that should
    /// be inspected immediately for prefix-cache hits and exact row counts).
    pub remaining_rows: usize,
    /// Timestamp when this prefill entered scheduling.
    pub enqueued_at: Instant,
    /// True when this slot is a visual checkpoint leader currently blocking
    /// same-image sibling requests.
    pub is_visual_leader: bool,
}

/// Select the next runnable prefill slot index using:
/// 1. Visual checkpoint leaders blocking same-image siblings (earliest FIFO),
/// 2. Aging anti-starvation override (`waited >= aging_window`, oldest first),
/// 3. Shortest Remaining Prefill First (smallest `remaining_rows`, breaking
///    ties by oldest `enqueued_at`, then `slot_index`).
pub fn select_next_prefill_slot(
    candidates: &[PrefillCandidate],
    now: Instant,
    aging_window: Duration,
) -> Option<usize> {
    if candidates.is_empty() {
        return None;
    }

    if let Some(leader) = candidates
        .iter()
        .filter(|c| c.is_visual_leader)
        .min_by_key(|c| (c.enqueued_at, c.slot_index))
    {
        return Some(leader.slot_index);
    }

    if let Some(aged) = candidates
        .iter()
        .filter(|c| now.saturating_duration_since(c.enqueued_at) >= aging_window)
        .min_by_key(|c| (c.enqueued_at, c.slot_index))
    {
        return Some(aged.slot_index);
    }

    candidates
        .iter()
        .min_by_key(|c| (c.remaining_rows, c.enqueued_at, c.slot_index))
        .map(|c| c.slot_index)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tracker_returns_max_rows_before_first_observation_and_adapts_after() {
        let mut tracker = PrefillLatencyTracker::new(120.0);
        assert_eq!(tracker.ewma_ms_per_row(), None);
        assert_eq!(tracker.interleaved_chunk_limit(512), 512);

        // Ignore small launch-bound chunks and invalid timings.
        tracker.observe(8, 20.0);
        tracker.observe(64, 0.0);
        tracker.observe(64, f64::NAN);
        assert_eq!(tracker.ewma_ms_per_row(), None);

        // Fast GPU (~0.625 ms/row -> 120 / 0.625 = 192 rows).
        tracker.observe(512, 320.0);
        assert!((tracker.ewma_ms_per_row().unwrap() - 0.625).abs() < 1e-9);
        assert_eq!(tracker.interleaved_chunk_limit(512), 192);

        // Very fast small model (~0.1 ms/row -> budget 1200 -> clamped to 512).
        let mut fast = PrefillLatencyTracker::new(120.0);
        fast.observe(256, 25.6);
        assert_eq!(fast.interleaved_chunk_limit(512), 512);

        // Slow heavy model (~3.0 ms/row -> budget 40 -> clamped up to 64).
        let mut slow = PrefillLatencyTracker::new(120.0);
        slow.observe(256, 768.0);
        assert_eq!(slow.interleaved_chunk_limit(512), 64);
    }

    #[test]
    fn tracker_ewma_converges_smoothly_on_regime_shift() {
        let mut tracker = PrefillLatencyTracker::new(120.0);
        tracker.observe(512, 256.0); // 0.5 ms/row -> 192 (240 floored to 64 -> 192)
        assert_eq!(tracker.interleaved_chunk_limit(512), 192);

        // Sustained slower chunks (0.85 ms/row) gradually reduce chunk size toward 128
        // (120 / 0.85 = 141 -> floored to 64-alignment = 128).
        for _ in 0..8 {
            tracker.observe(512, 435.2);
        }
        assert!(tracker.ewma_ms_per_row().unwrap() > 0.8);
        assert_eq!(tracker.interleaved_chunk_limit(512), 128);
    }

    #[test]
    fn balanced_splitting_eliminates_tiny_tail_spills_without_shrinking_healthy_tails() {
        // 1024 + 1024 + 31 (tail=31 < 128): first chunk shrinks to 704, leaving 1375
        // (tail=351 >= 128) which completes as 1024 + 351 (min chunk 351, no tiny tail).
        let c1 = plan_prefill_chunk_rows(0, 2079, None, None, 1024, true);
        let c2 = plan_prefill_chunk_rows(c1, 2079, None, None, 1024, true);
        let c3 = plan_prefill_chunk_rows(c1 + c2, 2079, None, None, 1024, true);
        assert_eq!((c1, c2, c3), (704, 1024, 351));
        assert_eq!(c1 + c2 + c3, 2079);

        // 1024 + 64 (tail=64 < 128) splits into 576 + 512.
        let a1 = plan_prefill_chunk_rows(0, 1088, None, None, 1024, true);
        let a2 = plan_prefill_chunk_rows(a1, 1088, None, None, 1024, true);
        assert_eq!((a1, a2), (576, 512));

        // Exact multiples and healthy tails (>= 128) preserve full 1024-row chunks.
        assert_eq!(
            plan_prefill_chunk_rows(0, 2048, None, None, 1024, true),
            1024
        );
        assert_eq!(
            plan_prefill_chunk_rows(0, 1200, None, None, 1024, true),
            1024
        );
        assert_eq!(
            plan_prefill_chunk_rows(0, 2500, None, None, 1024, true),
            1024
        );

        // Interleaved mode (`balanced = false`) keeps exact block_limit.
        assert_eq!(
            plan_prefill_chunk_rows(0, 1055, None, None, 512, false),
            512
        );

        // Hard checkpoint / capture caps still clamp unconditionally.
        assert_eq!(
            plan_prefill_chunk_rows(0, 2079, Some(768), None, 1024, true),
            768
        );
        assert_eq!(
            plan_prefill_chunk_rows(0, 2079, None, Some(256), 1024, true),
            256
        );
        assert_eq!(
            plan_prefill_chunk_rows(0, 2079, None, Some(0), 1024, true),
            1
        );
    }

    #[test]
    fn srpt_prioritizes_short_prefills_and_aging_prevents_starvation() {
        let t0 = Instant::now();
        let t1 = t0 + Duration::from_millis(200);
        let t2 = t0 + Duration::from_secs(3);

        let candidates = vec![
            PrefillCandidate {
                slot_index: 0,
                remaining_rows: 4096,
                enqueued_at: t0,
                is_visual_leader: false,
            },
            PrefillCandidate {
                slot_index: 1,
                remaining_rows: 128,
                enqueued_at: t1,
                is_visual_leader: false,
            },
            PrefillCandidate {
                slot_index: 2,
                remaining_rows: 512,
                enqueued_at: t1,
                is_visual_leader: false,
            },
        ];

        // Before aging window elapses: SRPT picks shortest remaining (slot 1: 128 rows).
        assert_eq!(
            select_next_prefill_slot(&candidates, t1, Duration::from_secs(2)),
            Some(1)
        );

        // After aging window elapses for slot 0: aging overrides SRPT to prevent starvation.
        assert_eq!(
            select_next_prefill_slot(&candidates, t2, Duration::from_secs(2)),
            Some(0)
        );

        // Visual leader blocking same-image siblings takes precedence over SRPT/aging.
        let mut with_leader = candidates.clone();
        with_leader[2].is_visual_leader = true;
        assert_eq!(
            select_next_prefill_slot(&with_leader, t2, Duration::from_secs(2)),
            Some(2)
        );
    }
}
