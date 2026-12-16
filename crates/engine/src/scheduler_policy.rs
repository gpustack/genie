//! Prefill chunking, time-debt decode interleaving, non-blocking suffix-index
//! construction, and queue-ordering policies shared across resident loops.
//!
//! Policies in this module:
//! - [`PrefillLatencyTracker`] + [`TimeDebtController`] +
//!   [`plan_contended_prefill_chunk_rows`]: sizes contended prefill chunks from
//!   online measured latency around [`DEFAULT_DECODE_GAP_TARGET_MS`] (`150 ms`)
//!   within `[MIN_CONTENDED_CHUNK_ROWS, MAX_CONTENDED_CHUNK_ROWS]` without
//!   blind KV-floor overrides, and accumulates `decode_share * prefill_ms` into
//!   `decode_debt_ms` so active decode lanes work off owed time cleanly.
//! - [`AsyncLookupIndex`]: builds prompt suffix indices synchronously below
//!   [`MIN_ASYNC_LOOKUP_TOKENS`] and on a background worker at or above that
//!   threshold, buffering interim generated tokens until the index lands.
//! - [`select_next_prefill_slot`]: orders runnable prefill slots by Shortest
//!   Remaining Prefill First (SRPT) with request-completion bounded-overtake
//!   anti-starvation and visual checkpoint-leader precedence.

use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::sync::OnceLock;

use spec::LookupIndex;

/// Default share of contended prefill wall time owed back to active decode lanes.
pub const DEFAULT_DECODE_SHARE: f64 = 0.5;

/// Target maximum prefill chunk duration (in ms) while decode lanes are active.
/// Sized to keep total inter-token gaps strictly below `200 ms` after decode
/// and scheduling overhead while still amortizing KV scans when `ms/row` is fast.
pub const DEFAULT_DECODE_GAP_TARGET_MS: f64 = 150.0;

/// Cold-start floor (in ms) for the contended prefill chunk duration at long KV
/// (`kv_tokens >= SHORT_KV_MAX_TOKENS`) before decode rounds are observed.
/// Once decode rounds are measured via [`PrefillLatencyTracker::observe_decode_round_ms`],
/// the long-KV gap target scales dynamically as
/// `LONG_KV_CONTENDED_DECODE_ROUND_MULTIPLIER * ewma_decode_round_ms`, clamped to
/// `[floor_ms, decode_gap_target_ms]`.
pub const LONG_KV_CONTENDED_DECODE_GAP_MS: f64 = 65.0;

/// Target ratio of one long-KV contended prefill chunk to one measured decode round
/// (`3.0x` decode round time keeps amortized ITL overhead bounded across Apple Silicon
/// SKUs and weight precisions without pinning slower devices to the minimum row floor).
pub const LONG_KV_CONTENDED_DECODE_ROUND_MULTIPLIER: f64 = 3.0;

/// Upper bound on accumulated decode time debt (in ms) so outlier pauses never
/// create unbounded decode bursts.
pub const MAX_DECODE_DEBT_MS: f64 = 2_000.0;

/// Minimum tile-aligned contended prefill chunk rows so dense matrix tiles
/// remain efficient without forcing slow long-KV chunks over the ITL budget.
pub const MIN_CONTENDED_CHUNK_ROWS: usize = 64;

/// Conservative cold-start contended chunk rows used before the first measured
/// prefill latency observation arrives.
pub const UNCALIBRATED_CONTENDED_CHUNK_ROWS: usize = 256;

/// Maximum contended prefill chunk rows across resident models.
pub const MAX_CONTENDED_CHUNK_ROWS: usize = 2_048;

/// Prompt token count threshold at and above which [`AsyncLookupIndex`] builds
/// the suffix automaton on a background worker thread.
pub const MIN_ASYNC_LOOKUP_TOKENS: usize = 4_096;

/// Lower bound on explicit short-gap dynamic interleaved prefill chunk rows.
#[cfg_attr(not(test), allow(dead_code))]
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

/// Cached KV prefix ceiling (`16K` tokens) below which interleaved prefill
/// chunking uses the pure short-context decode-gap target (`120 ms`, minimum
/// `64` rows) with zero change to short-context latency.
pub const SHORT_KV_MAX_TOKENS: usize = 16_384;

/// Cached KV prefix threshold (`32K` tokens) at and above which interleaved
/// prefills also apply balanced tail-splitting so sub-128-row tail spills do
/// not trigger an extra multi-gigabyte KV + weight re-scan.
#[allow(dead_code)]
pub const LONG_KV_BALANCED_THRESHOLD_TOKENS: usize = 32_768;

/// Safe tile-aligned lower bound for long-KV interleaved prefill chunks when
/// measured latency is high. Never overrides measured ITL pacing into multi-
/// hundred-millisecond stalls.
#[allow(dead_code)]
pub const LONG_KV_MIN_INTERLEAVED_CHUNK_ROWS: usize = MIN_INTERLEAVED_CHUNK_ROWS;

/// Smoothing factor (`alpha`) when observed `ms/row` improves (decreases).
const EWMA_ALPHA_DOWN: f64 = 0.25;

/// Faster smoothing factor (`alpha`) when observed `ms/row` increases, avoiding
/// multi-chunk lag during long-KV regime shifts.
const EWMA_ALPHA_UP: f64 = 0.65;

/// Tracks an online KV-aware latency model of GPU prefill cost per token row
/// and derives a time-budgeted interleaved chunk size.
///
/// Short-context (`< 16K` KV) and long-context (`>= 16K` KV) observations are
/// tracked separately so heavy long-KV scans never poison short-context chunk
/// limits, while an online KV-slope term prices unseen deeper KV lengths from
/// measured projection + attention scaling.
#[derive(Debug, Clone)]
pub struct PrefillLatencyTracker {
    ewma_ms_per_row: Option<f64>,
    ewma_long_kv_ms_per_row: Option<f64>,
    ewma_long_kv_tokens: Option<f64>,
    ewma_kv_slope_ms_per_row_per_k: Option<f64>,
    ewma_decode_round_ms: Option<f64>,
    decode_gap_target_ms: f64,
    long_kv_decode_gap_target_ms: Option<f64>,
    min_contended_rows: usize,
    long_kv_min_contended_rows: Option<usize>,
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
            ewma_long_kv_ms_per_row: None,
            ewma_long_kv_tokens: None,
            ewma_kv_slope_ms_per_row_per_k: None,
            ewma_decode_round_ms: None,
            decode_gap_target_ms: target,
            long_kv_decode_gap_target_ms: None,
            min_contended_rows: MIN_CONTENDED_CHUNK_ROWS,
            long_kv_min_contended_rows: None,
        }
    }

    /// Set the architecture-specific minimum contended prefill chunk size (e.g.
    /// `128` for dense `M128` MXU tiles or `256` for 128-expert sparse MoE so
    /// fixed expert-loading cost cannot trigger a small-chunk positive-feedback
    /// slowdown spiral).
    pub fn with_min_contended_rows(mut self, min_rows: usize) -> Self {
        self.min_contended_rows =
            min_rows.clamp(MIN_CONTENDED_CHUNK_ROWS, MAX_CONTENDED_CHUNK_ROWS);
        self
    }

    /// Override the contended decode-gap target (in ms) specifically at long KV
    /// (`kv_tokens >= SHORT_KV_MAX_TOKENS`) so long-context prefills never stall
    /// co-running decode lanes for hundreds of milliseconds while preserving
    /// short-context chunk amortization.
    pub fn with_long_kv_decode_gap_target_ms(mut self, target_ms: f64) -> Self {
        if target_ms.is_finite() && target_ms > 0.0 {
            self.long_kv_decode_gap_target_ms = Some(target_ms);
        }
        self
    }

    /// Override the minimum contended prefill chunk floor specifically at long KV
    /// (`kv_tokens >= SHORT_KV_MAX_TOKENS`), for example `256` rows (`4 x BM=64`
    /// dense tiles) so long-KV chunks stay within the tighter decode-gap target.
    pub fn with_long_kv_min_contended_rows(mut self, min_rows: usize) -> Self {
        self.long_kv_min_contended_rows =
            Some(min_rows.clamp(MIN_CONTENDED_CHUNK_ROWS, MAX_CONTENDED_CHUNK_ROWS));
        self
    }

    /// Record one completed decode round's wall-clock duration (in ms) so the
    /// long-KV contended prefill gap target adapts to live hardware decode
    /// cadence across Apple Silicon tiers and quantization precisions.
    pub fn observe_decode_round_ms(&mut self, round_ms: f64) {
        if !round_ms.is_finite() || round_ms <= 0.0 {
            return;
        }
        self.ewma_decode_round_ms = Some(match self.ewma_decode_round_ms {
            None => round_ms,
            Some(prev) => EWMA_ALPHA_DOWN * round_ms + (1.0 - EWMA_ALPHA_DOWN) * prev,
        });
    }

    fn gap_target_for_kv(&self, kv_tokens: usize) -> f64 {
        if kv_tokens >= SHORT_KV_MAX_TOKENS {
            let Some(floor_ms) = self.long_kv_decode_gap_target_ms else {
                return self.decode_gap_target_ms;
            };
            let upper_ms = self.decode_gap_target_ms.max(floor_ms);
            match self.ewma_decode_round_ms {
                Some(round_ms) => {
                    (round_ms * LONG_KV_CONTENDED_DECODE_ROUND_MULTIPLIER).clamp(floor_ms, upper_ms)
                }
                None => floor_ms,
            }
        } else {
            self.decode_gap_target_ms
        }
    }

    fn min_contended_rows_for_kv(&self, kv_tokens: usize) -> usize {
        if kv_tokens >= SHORT_KV_MAX_TOKENS {
            self.long_kv_min_contended_rows
                .unwrap_or(self.min_contended_rows)
        } else {
            self.min_contended_rows
        }
    }

    /// Asymmetric EWMA update: recovers smoothly when latency improves, adapts
    /// rapidly upward on latency spikes, and lifts immediately to `sample`
    /// whenever an observed chunk exceeds the decode-gap budget.
    fn update_ewma(prev: Option<f64>, sample: f64, exceeded_budget: bool) -> f64 {
        match prev {
            None => sample,
            Some(p) if sample > p => {
                if exceeded_budget {
                    sample
                } else {
                    EWMA_ALPHA_UP * sample + (1.0 - EWMA_ALPHA_UP) * p
                }
            }
            Some(p) => EWMA_ALPHA_DOWN * sample + (1.0 - EWMA_ALPHA_DOWN) * p,
        }
    }

    /// Record one completed short-context prefill chunk (`rows` tokens taking
    /// `elapsed_ms`). Equivalent to `observe_at_kv(rows, 0, elapsed_ms)`.
    #[cfg(test)]
    pub fn observe(&mut self, rows: usize, elapsed_ms: f64) {
        self.observe_at_kv(rows, 0, elapsed_ms);
    }

    /// Record one completed prefill chunk (`rows` tokens starting at cached
    /// `kv_tokens` taking `elapsed_ms`).
    ///
    /// Observations at `kv_tokens >= SHORT_KV_MAX_TOKENS` update the long-KV
    /// estimate and marginal KV-scan slope without mutating the short-context
    /// EWMA.
    pub fn observe_at_kv(&mut self, rows: usize, kv_tokens: usize, elapsed_ms: f64) {
        if rows < MIN_OBSERVATION_ROWS || !elapsed_ms.is_finite() || elapsed_ms <= 0.0 {
            return;
        }
        let sample = elapsed_ms / rows as f64;
        if !sample.is_finite() || sample <= 0.0 {
            return;
        }
        let exceeded_budget = elapsed_ms > self.gap_target_for_kv(kv_tokens);
        if kv_tokens < SHORT_KV_MAX_TOKENS {
            self.ewma_ms_per_row = Some(Self::update_ewma(
                self.ewma_ms_per_row,
                sample,
                exceeded_budget,
            ));
        } else {
            let next_long =
                Self::update_ewma(self.ewma_long_kv_ms_per_row, sample, exceeded_budget);
            self.ewma_long_kv_ms_per_row = Some(next_long);
            let kv_f = kv_tokens as f64;
            let kv_alpha = if exceeded_budget {
                1.0
            } else {
                EWMA_ALPHA_DOWN
            };
            self.ewma_long_kv_tokens = Some(match self.ewma_long_kv_tokens {
                Some(prev) => kv_alpha * kv_f + (1.0 - kv_alpha) * prev,
                None => kv_f,
            });
            if let Some(base) = self.ewma_ms_per_row {
                if sample > base {
                    let kv_k = (kv_f / 1_024.0).max(1.0);
                    let slope_sample = (sample - base) / kv_k;
                    self.ewma_kv_slope_ms_per_row_per_k = Some(Self::update_ewma(
                        self.ewma_kv_slope_ms_per_row_per_k,
                        slope_sample,
                        exceeded_budget,
                    ));
                }
            }
        }
    }

    /// Current smoothed short-context `ms/row` estimate, if at least one valid
    /// short-context chunk has been observed.
    #[cfg(test)]
    pub fn ewma_ms_per_row(&self) -> Option<f64> {
        self.ewma_ms_per_row
    }

    /// Current smoothed long-KV `ms/row` estimate (`kv_tokens >= 16K`), if any.
    #[cfg(test)]
    pub fn ewma_long_kv_ms_per_row(&self) -> Option<f64> {
        self.ewma_long_kv_ms_per_row
    }

    /// Predict per-row prefill cost in milliseconds at `kv_tokens` from online
    /// observations.
    ///
    /// Short-context (`< 16K`) queries read only the short-context EWMA.
    /// Long-context (`>= 16K`) queries combine the measured projection baseline
    /// with the online marginal KV-scan slope when available, or scale the
    /// long-KV EWMA by KV ratio when no short-context baseline exists.
    pub fn predicted_ms_per_row(&self, kv_tokens: usize) -> Option<f64> {
        if kv_tokens < SHORT_KV_MAX_TOKENS {
            return self.ewma_ms_per_row;
        }
        if let Some(long_ms) = self.ewma_long_kv_ms_per_row {
            let ref_kv = self
                .ewma_long_kv_tokens
                .unwrap_or(kv_tokens as f64)
                .max(1.0);
            let ratio = (kv_tokens as f64 / ref_kv).clamp(0.5, 3.0);
            let scaled_long = long_ms * (0.45 + 0.55 * ratio);
            if let (Some(base), Some(slope)) =
                (self.ewma_ms_per_row, self.ewma_kv_slope_ms_per_row_per_k)
            {
                if long_ms > base {
                    let kv_k = kv_tokens as f64 / 1_024.0;
                    return Some(base + slope * kv_k);
                }
            }
            return Some(scaled_long);
        }
        self.ewma_ms_per_row
    }

    /// Convert a predicted `ms_per_row` cost into the largest
    /// [`CHUNK_ALIGNMENT_ROWS`]-aligned row count fitting `target_ms`,
    /// bounded by `[min_rows.min(max_rows), max_rows]`.
    fn aligned_budget_rows_for_target(
        target_ms: f64,
        ms_per_row: f64,
        min_rows: usize,
        max_rows: usize,
    ) -> usize {
        if max_rows == 0 {
            return 0;
        }
        let floor = min_rows.min(max_rows);
        let raw_budget = (target_ms / ms_per_row).floor();
        if !raw_budget.is_finite() || raw_budget <= 0.0 {
            return floor;
        }
        let raw_rows = (raw_budget as usize).min(max_rows);
        let aligned = (raw_rows / CHUNK_ALIGNMENT_ROWS) * CHUNK_ALIGNMENT_ROWS;
        aligned.clamp(floor, max_rows)
    }

    /// Compute the interleaved prefill chunk limit in rows for short-context
    /// requests (`kv_tokens < SHORT_KV_MAX_TOKENS`), bounded by
    /// `[MIN_INTERLEAVED_CHUNK_ROWS.min(max_rows), max_rows]`.
    ///
    /// Returns `max_rows` before the first observation so cold-start behavior
    /// matches the static baseline.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn interleaved_chunk_limit(&self, max_rows: usize) -> usize {
        if max_rows == 0 {
            return 0;
        }
        let Some(ms_per_row) = self.ewma_ms_per_row else {
            return max_rows;
        };
        Self::aligned_budget_rows_for_target(
            self.decode_gap_target_ms,
            ms_per_row,
            MIN_INTERLEAVED_CHUNK_ROWS,
            max_rows,
        )
    }

    /// Compute a KV-length-aware interleaved prefill chunk limit at `kv_tokens`
    /// driven strictly by the online measured latency budget.
    ///
    /// - For `kv_tokens < SHORT_KV_MAX_TOKENS` (`16K`), delegates directly to
    ///   [`Self::interleaved_chunk_limit`].
    /// - For `kv_tokens >= SHORT_KV_MAX_TOKENS`, sizes rows to the largest
    ///   `CHUNK_ALIGNMENT_ROWS` multiple fitting `gap_target_for_kv(kv_tokens)`
    ///   using [`Self::predicted_ms_per_row`], floored only at
    ///   [`MIN_INTERLEAVED_CHUNK_ROWS`] (`64`). Fast hardware automatically
    ///   scales up to `max_rows` for KV-scan amortization without forcing slow
    ///   long-KV chunks into multi-hundred-millisecond decode stalls.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn interleaved_chunk_limit_for_kv(&self, max_rows: usize, kv_tokens: usize) -> usize {
        if max_rows == 0 {
            return 0;
        }
        if kv_tokens < SHORT_KV_MAX_TOKENS {
            return self.interleaved_chunk_limit(max_rows);
        }
        let Some(ms_per_row) = self.predicted_ms_per_row(kv_tokens) else {
            return max_rows;
        };
        let min_rows = kv_interleaved_floor_rows(kv_tokens, max_rows);
        Self::aligned_budget_rows_for_target(
            self.gap_target_for_kv(kv_tokens),
            ms_per_row,
            min_rows,
            max_rows,
        )
    }

    /// Compute contended prefill chunk rows targeting `gap_target_for_kv(kv_tokens)`
    /// from online measured `ms/row`, bounded by
    /// `[min_contended_rows_for_kv.min(ceiling), min(max_chunk_rows, MAX_CONTENDED_CHUNK_ROWS)]`.
    ///
    /// Before the first prefill observation, starts conservatively at
    /// [`UNCALIBRATED_CONTENDED_CHUNK_ROWS`] (`256`, capped by `ceiling`) so an
    /// uncalibrated first chunk does not stall concurrent decode lanes. Once
    /// calibrated, `min_unit_rows` never overrides the measured latency budget
    /// into exceeding `gap_target_for_kv(kv_tokens)`.
    pub fn contended_chunk_rows(
        &self,
        remaining_rows: usize,
        kv_tokens: usize,
        min_unit_rows: usize,
        max_chunk_rows: usize,
    ) -> usize {
        if remaining_rows == 0 || max_chunk_rows == 0 {
            return 0;
        }
        let ceiling = max_chunk_rows.clamp(1, MAX_CONTENDED_CHUNK_ROWS);
        let hard_floor = self.min_contended_rows_for_kv(kv_tokens).min(ceiling);
        let rows = match self.predicted_ms_per_row(kv_tokens) {
            None => {
                let uncalibrated = UNCALIBRATED_CONTENDED_CHUNK_ROWS.min(ceiling);
                if min_unit_rows > hard_floor {
                    min_unit_rows.min(uncalibrated).max(hard_floor)
                } else {
                    uncalibrated.max(hard_floor)
                }
            }
            Some(ms_per_row) => Self::aligned_budget_rows_for_target(
                self.gap_target_for_kv(kv_tokens),
                ms_per_row,
                hard_floor,
                ceiling,
            ),
        };
        remaining_rows.min(rows)
    }
}

/// Tracks decode time owed by contended prefill chunks (`decode_share * wall_ms`)
/// and works that debt off across back-to-back decode rounds.
#[derive(Debug, Clone)]
pub struct TimeDebtController {
    decode_share: f64,
    decode_debt_ms: f64,
    max_debt_ms: f64,
}

impl Default for TimeDebtController {
    fn default() -> Self {
        Self::new(DEFAULT_DECODE_SHARE)
    }
}

impl TimeDebtController {
    /// Create a time-debt controller with `decode_share` and [`MAX_DECODE_DEBT_MS`].
    pub fn new(decode_share: f64) -> Self {
        let share = if decode_share.is_finite() && decode_share >= 0.0 {
            decode_share
        } else {
            DEFAULT_DECODE_SHARE
        };
        Self {
            decode_share: share,
            decode_debt_ms: 0.0,
            max_debt_ms: MAX_DECODE_DEBT_MS,
        }
    }

    /// Configured decode time share per millisecond of contended prefill work.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn decode_share(&self) -> f64 {
        self.decode_share
    }

    /// Current decode time debt in milliseconds.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn decode_debt_ms(&self) -> f64 {
        self.decode_debt_ms
    }

    /// Whether active decode lanes are currently owed back-to-back decode time.
    pub fn owes_decode(&self) -> bool {
        self.decode_debt_ms > 0.0
    }

    /// Add `decode_share * prefill_wall_ms` after a contended prefill chunk,
    /// capped at `max_debt_ms`.
    pub fn record_contended_prefill(&mut self, prefill_wall_ms: f64) {
        if !prefill_wall_ms.is_finite() || prefill_wall_ms <= 0.0 || self.decode_share <= 0.0 {
            return;
        }
        self.decode_debt_ms =
            (self.decode_debt_ms + self.decode_share * prefill_wall_ms).min(self.max_debt_ms);
    }

    /// Subtract `decode_wall_ms` after one completed decode round, floored at `0.0`.
    pub fn record_decode_round(&mut self, decode_wall_ms: f64) {
        if !decode_wall_ms.is_finite() || decode_wall_ms <= 0.0 {
            return;
        }
        self.decode_debt_ms = (self.decode_debt_ms - decode_wall_ms).max(0.0);
    }

    /// Clear stale decode debt whenever no active decode lanes remain.
    pub fn drop_if_uncontended(&mut self, has_active_decode: bool) {
        if !has_active_decode {
            self.decode_debt_ms = 0.0;
        }
    }
}

/// Plan chunk rows under time-debt contended interleaving when `has_active_decode`
/// is true, or full `cold_block_limit` with balanced tail-splitting when uncontended.
#[allow(clippy::too_many_arguments)]
pub fn plan_contended_prefill_chunk_rows(
    tracker: &PrefillLatencyTracker,
    index: usize,
    last: usize,
    capture_depth: Option<usize>,
    capture_plan_rows: Option<usize>,
    min_unit_rows: usize,
    cold_block_limit: usize,
    has_active_decode: bool,
) -> usize {
    let remaining = last.saturating_sub(index);
    if has_active_decode {
        let contended_limit =
            tracker.contended_chunk_rows(remaining, index, min_unit_rows, cold_block_limit);
        plan_prefill_chunk_rows(
            index,
            last,
            capture_depth,
            capture_plan_rows,
            contended_limit.max(1),
            false,
        )
    } else {
        plan_prefill_chunk_rows(
            index,
            last,
            capture_depth,
            capture_plan_rows,
            cold_block_limit,
            true,
        )
    }
}

/// Non-blocking wrapper around [`LookupIndex`] for per-request suffix lookup.
///
/// Prompts shorter than [`MIN_ASYNC_LOOKUP_TOKENS`] build synchronously with zero
/// thread overhead; longer prompts build on a background thread while active
/// decode rounds proceed immediately and buffer generated tokens for catch-up.
#[derive(Debug)]
pub enum AsyncLookupIndex {
    /// Suffix index is ready for immediate query and incremental token pushes.
    Ready(LookupIndex),
    /// Background thread is building the prompt index while `interim_tokens`
    /// records tokens generated since request promotion.
    Building {
        rx: Receiver<LookupIndex>,
        interim_tokens: Vec<u32>,
        empty_fallback: LookupIndex,
    },
}

impl AsyncLookupIndex {
    /// Construct a synchronous or background-building suffix index according to
    /// `prompt_tokens.len()`, `max_tokens`, and `lookup_window`.
    pub fn new(prompt_tokens: &[u32], max_tokens: Option<usize>, lookup_window: usize) -> Self {
        if lookup_window == 0 || max_tokens.is_some_and(|m| m <= 1) {
            return Self::Ready(LookupIndex::with_window(0));
        }
        if prompt_tokens.len() < MIN_ASYNC_LOOKUP_TOKENS {
            return Self::Ready(LookupIndex::from_tokens_with_window(
                prompt_tokens,
                lookup_window,
            ));
        }
        let tail = if prompt_tokens.len() > lookup_window {
            prompt_tokens[prompt_tokens.len() - lookup_window..].to_vec()
        } else {
            prompt_tokens.to_vec()
        };
        let (tx, rx) = mpsc::channel();
        let spawned = std::thread::Builder::new()
            .name("genie-sam-build".to_string())
            .spawn(move || {
                let built = LookupIndex::from_tokens_with_window(&tail, lookup_window);
                let _ = tx.send(built);
            });
        match spawned {
            Ok(_) => Self::Building {
                rx,
                interim_tokens: Vec::new(),
                empty_fallback: LookupIndex::with_window(0),
            },
            Err(_) => Self::Ready(LookupIndex::from_tokens_with_window(
                prompt_tokens,
                lookup_window,
            )),
        }
    }

    /// Wrap an already-constructed [`LookupIndex`] as immediately ready.
    pub fn from_ready(index: LookupIndex) -> Self {
        Self::Ready(index)
    }

    /// Build a deterministic `Building` state from an explicit receiver for unit tests.
    #[cfg(test)]
    pub fn from_receiver_for_test(rx: Receiver<LookupIndex>) -> Self {
        Self::Building {
            rx,
            interim_tokens: Vec::new(),
            empty_fallback: LookupIndex::with_window(0),
        }
    }

    /// Clone the underlying [`LookupIndex`] if it is already ready and non-empty.
    pub fn try_clone_ready(&mut self) -> Option<LookupIndex> {
        let _ = self.poll_ready();
        match self {
            Self::Ready(index) if !index.is_empty() => Some(index.clone()),
            _ => None,
        }
    }

    /// Whether the background build has completed (or was synchronous from the start).
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn is_ready(&self) -> bool {
        matches!(self, Self::Ready(_))
    }

    /// Poll `try_recv()` without blocking; if the background index has arrived,
    /// append all `interim_tokens` in generation order and transition to `Ready`.
    pub fn poll_ready(&mut self) -> &LookupIndex {
        if let Self::Building {
            rx, interim_tokens, ..
        } = self
        {
            match rx.try_recv() {
                Ok(mut built) => {
                    for &tok in interim_tokens.iter() {
                        built.push_token(tok);
                    }
                    *self = Self::Ready(built);
                }
                Err(TryRecvError::Empty) => {}
                Err(TryRecvError::Disconnected) => {
                    *self = Self::Ready(LookupIndex::with_window(0));
                }
            }
        }
        self.as_ready_or_empty()
    }

    /// Borrow the ready [`LookupIndex`], or a zero-allocation disabled fallback
    /// while the background build is still in flight.
    pub fn as_ready_or_empty(&self) -> &LookupIndex {
        match self {
            Self::Ready(index) => index,
            Self::Building { empty_fallback, .. } => empty_fallback,
        }
    }

    /// Record one newly generated token, catching up immediately if ready or
    /// buffering into `interim_tokens` while background construction is running.
    pub fn push_token(&mut self, token: u32) {
        let _ = self.poll_ready();
        match self {
            Self::Ready(index) => index.push_token(token),
            Self::Building { interim_tokens, .. } => interim_tokens.push(token),
        }
    }
}

/// Safe tile-aligned lower bound for interleaved prefill chunks.
///
/// Always stays at [`MIN_INTERLEAVED_CHUNK_ROWS`] (`64`, capped by `max_rows`)
/// so static KV thresholds never override online measured latency pacing into
/// multi-hundred-millisecond decode stalls.
#[cfg_attr(not(test), allow(dead_code))]
pub fn kv_interleaved_floor_rows(_kv_tokens: usize, max_rows: usize) -> usize {
    MIN_INTERLEAVED_CHUNK_ROWS.min(max_rows)
}

/// KV-length-aware wrapper around [`plan_prefill_chunk_rows`] for resident loops.
///
/// Combines [`PrefillLatencyTracker::interleaved_chunk_limit_for_kv`] (when
/// `has_active_decode` is `true`) with balanced tail-splitting both on
/// uncontended cold prefills (`!has_active_decode`) and on long-KV (`>= 32K`)
/// prefills so sub-128-row tails never force an extra full-KV + weight scan.
#[cfg_attr(not(test), allow(dead_code))]
#[allow(clippy::too_many_arguments)]
pub fn plan_kv_aware_prefill_chunk_rows(
    tracker: &PrefillLatencyTracker,
    index: usize,
    last: usize,
    capture_depth: Option<usize>,
    capture_plan_rows: Option<usize>,
    cold_block_limit: usize,
    interleaved_max_rows: usize,
    has_active_decode: bool,
) -> usize {
    let block_limit = if has_active_decode {
        tracker.interleaved_chunk_limit_for_kv(interleaved_max_rows, index)
    } else {
        cold_block_limit
    };
    let balanced = !has_active_decode || index >= LONG_KV_BALANCED_THRESHOLD_TOKENS;
    plan_prefill_chunk_rows(
        index,
        last,
        capture_depth,
        capture_plan_rows,
        block_limit,
        balanced,
    )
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

/// Environment variable enabling compact per-request speculative summary telemetry on stderr.
pub const SPEC_STATS_ENV: &str = "GENIE_SPEC_STATS";

/// Return whether `GENIE_SPEC_STATS=1` (or `true`/`on`) is set (cached once per process).
#[inline]
pub fn spec_stats_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var(SPEC_STATS_ENV)
            .ok()
            .is_some_and(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "on" | "ON"))
    })
}

/// Lightweight per-request speculative decoding telemetry accumulator.
#[derive(Debug, Default, Clone, Copy)]
pub struct SpecRunStats {
    rounds_1sync: u64,
    rounds_2sync: u64,
    rounds_fallback: u64,
    total_width: u64,
    total_emitted: u64,
    total_round_us: f64,
    width_buckets: [u64; 4], // [<=8, 9..=10, 11..=16, >=17]
}

impl SpecRunStats {
    /// Record one completed decode/verify round for this request.
    #[inline]
    pub fn record_round(
        &mut self,
        is_1sync: bool,
        is_2sync: bool,
        width: usize,
        emitted: usize,
        round_us: f64,
    ) {
        if !spec_stats_enabled() {
            return;
        }
        if is_1sync {
            self.rounds_1sync += 1;
        } else if is_2sync {
            self.rounds_2sync += 1;
        } else {
            self.rounds_fallback += 1;
        }
        self.total_width += width as u64;
        self.total_emitted += emitted as u64;
        if round_us.is_finite() && round_us >= 0.0 {
            self.total_round_us += round_us;
        }
        let bucket = match width {
            0..=8 => 0,
            9..=10 => 1,
            11..=16 => 2,
            _ => 3,
        };
        self.width_buckets[bucket] += 1;
    }

    /// Emit one compact summary line to stderr when `GENIE_SPEC_STATS=1`.
    pub fn emit_summary(&self, model: &str, kv_tokens: usize, out_tokens: usize) {
        if !spec_stats_enabled() {
            return;
        }
        let total_rounds = self.rounds_1sync + self.rounds_2sync + self.rounds_fallback;
        if total_rounds == 0 {
            return;
        }
        let rf = total_rounds as f64;
        let mean_w = self.total_width as f64 / rf;
        let mean_emitted = self.total_emitted as f64 / rf;
        let mean_round_ms = (self.total_round_us / rf) / 1_000.0;
        let eff_tok_s = if self.total_round_us > 0.0 {
            (self.total_emitted as f64) / (self.total_round_us / 1.0e6)
        } else {
            0.0
        };
        metal::log_debug!(
            metal::log::LogDomain::Speculative,
            model = model,
            "stats kv={kv_tokens} out={out_tokens} rounds={total_rounds} \
             1sync={} 2sync={} fb={} mean_w={mean_w:.2} mean_emit={mean_emitted:.2} \
             mean_ms={mean_round_ms:.2} eff_tok_s={eff_tok_s:.1} \
             w_hist=[<=8:{},9-10:{},11-16:{},17+:{}]",
            self.rounds_1sync,
            self.rounds_2sync,
            self.rounds_fallback,
            self.width_buckets[0],
            self.width_buckets[1],
            self.width_buckets[2],
            self.width_buckets[3],
        );
    }
}

/// Runnable prefill slot descriptor used by [`select_next_prefill_slot`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefillCandidate {
    /// Position of this slot in the resident's `prefilling` queue.
    pub slot_index: usize,
    /// Remaining prefill rows (`0` for unstarted `Pending` slots that should
    /// be inspected immediately for prefix-cache hits and exact row counts).
    pub remaining_rows: usize,
    /// Monotonic admission order (smaller means earlier arrival; used for FIFO
    /// tie-breaking and strict arrival-order anti-starvation).
    pub enqueue_seq: u64,
    /// Number of strictly later-arriving requests that have completed their
    /// prefill ahead of this waiting slot.
    pub overtaken_count: usize,
    /// True when this slot is a visual checkpoint leader currently blocking
    /// same-image sibling requests.
    pub is_visual_leader: bool,
}

/// Select the next runnable prefill slot index using:
/// 1. Visual checkpoint leaders blocking same-image siblings (earliest FIFO),
/// 2. Request-completion bounded-overtake anti-starvation (`max_overtakes > 0`
///    and `overtaken_count >= max_overtakes`, oldest arrival first),
/// 3. Shortest Remaining Prefill First (smallest `remaining_rows`, breaking
///    ties by oldest `enqueue_seq`, then `slot_index`).
///
/// Wall-clock aging is intentionally absent: two concurrent long prefills must
/// never mid-flight preempt each other based on chunk duration.
pub fn select_next_prefill_slot(
    candidates: &[PrefillCandidate],
    max_overtakes: usize,
) -> Option<usize> {
    if candidates.is_empty() {
        return None;
    }

    if let Some(leader) = candidates
        .iter()
        .filter(|c| c.is_visual_leader)
        .min_by_key(|c| (c.enqueue_seq, c.slot_index))
    {
        return Some(leader.slot_index);
    }

    if max_overtakes > 0 {
        if let Some(overdue) = candidates
            .iter()
            .filter(|c| c.overtaken_count >= max_overtakes)
            .min_by_key(|c| (c.enqueue_seq, c.slot_index))
        {
            return Some(overdue.slot_index);
        }
    }

    candidates
        .iter()
        .min_by_key(|c| (c.remaining_rows, c.enqueue_seq, c.slot_index))
        .map(|c| c.slot_index)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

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
    fn srpt_prioritizes_short_prefills_and_bounded_overtakes_prevent_starvation() {
        let mut candidates = vec![
            PrefillCandidate {
                slot_index: 0,
                remaining_rows: 4096,
                enqueue_seq: 0,
                overtaken_count: 0,
                is_visual_leader: false,
            },
            PrefillCandidate {
                slot_index: 1,
                remaining_rows: 128,
                enqueue_seq: 1,
                overtaken_count: 0,
                is_visual_leader: false,
            },
            PrefillCandidate {
                slot_index: 2,
                remaining_rows: 512,
                enqueue_seq: 2,
                overtaken_count: 0,
                is_visual_leader: false,
            },
        ];

        // Below overtake cap: SRPT picks shortest remaining (slot 1: 128 rows).
        assert_eq!(select_next_prefill_slot(&candidates, 4), Some(1));

        // Once 4 strictly-later requests have completed ahead of slot 0,
        // bounded-overtake anti-starvation promotes slot 0 ahead of short turns.
        candidates[0].overtaken_count = 4;
        assert_eq!(select_next_prefill_slot(&candidates, 4), Some(0));

        // Visual leader blocking same-image siblings takes precedence over SRPT/overtakes.
        let mut with_leader = candidates.clone();
        with_leader[2].is_visual_leader = true;
        assert_eq!(select_next_prefill_slot(&with_leader, 4), Some(2));
    }

    #[test]
    fn two_long_prefills_never_mid_flight_split_and_short_stream_bounds_starvation() {
        // Two long prefills (`req[0]` = 49K, `req[1]` = 65.7K): regardless of
        // how many 2048-row chunks `req[0]` runs, `req[1]` never preempts it.
        let mut req0_rem = 49_152usize;
        let req1_rem = 65_700usize;
        for _ in 0..24 {
            let candidates = [
                PrefillCandidate {
                    slot_index: 0,
                    remaining_rows: req0_rem,
                    enqueue_seq: 0,
                    overtaken_count: 0,
                    is_visual_leader: false,
                },
                PrefillCandidate {
                    slot_index: 1,
                    remaining_rows: req1_rem,
                    enqueue_seq: 1,
                    overtaken_count: 0,
                    is_visual_leader: false,
                },
            ];
            assert_eq!(select_next_prefill_slot(&candidates, 4), Some(0));
            req0_rem = req0_rem.saturating_sub(2_048);
        }

        // Reversed arrival (`req[0]` = 65.7K arrives before `req[1]` = 49K):
        // `req[1]` runs all chunks to completion without mid-flight 2:1 splitting,
        // because `overtaken_count` only increments when a request completes.
        let mut req1_rem = 49_152usize;
        let mut req0_overtaken = 0usize;
        while req1_rem > 0 {
            let candidates = [
                PrefillCandidate {
                    slot_index: 0,
                    remaining_rows: 65_700,
                    enqueue_seq: 0,
                    overtaken_count: req0_overtaken,
                    is_visual_leader: false,
                },
                PrefillCandidate {
                    slot_index: 1,
                    remaining_rows: req1_rem,
                    enqueue_seq: 1,
                    overtaken_count: 0,
                    is_visual_leader: false,
                },
            ];
            assert_eq!(select_next_prefill_slot(&candidates, 4), Some(1));
            req1_rem = req1_rem.saturating_sub(2_048);
        }
        // `req[1]` completed strictly later than `req[0]` -> 1 overtake.
        req0_overtaken += 1;
        assert_eq!(req0_overtaken, 1);

        // Stream of arriving short requests: after 3 more complete (total 4 == MAX),
        // the 5th short request must yield to `req[0]`.
        for seq in 2u64..=4 {
            let candidates = [
                PrefillCandidate {
                    slot_index: 0,
                    remaining_rows: 65_700,
                    enqueue_seq: 0,
                    overtaken_count: req0_overtaken,
                    is_visual_leader: false,
                },
                PrefillCandidate {
                    slot_index: 1,
                    remaining_rows: 512,
                    enqueue_seq: seq,
                    overtaken_count: 0,
                    is_visual_leader: false,
                },
            ];
            assert_eq!(select_next_prefill_slot(&candidates, 4), Some(1));
            req0_overtaken += 1;
        }
        assert_eq!(req0_overtaken, 4);
        let candidates = [
            PrefillCandidate {
                slot_index: 0,
                remaining_rows: 65_700,
                enqueue_seq: 0,
                overtaken_count: req0_overtaken,
                is_visual_leader: false,
            },
            PrefillCandidate {
                slot_index: 1,
                remaining_rows: 512,
                enqueue_seq: 5,
                overtaken_count: 0,
                is_visual_leader: false,
            },
        ];
        assert_eq!(select_next_prefill_slot(&candidates, 4), Some(0));
    }

    #[test]
    fn kv_aware_chunking_isolates_short_context_and_paces_long_kv_by_measured_budget() {
        let mut tracker = PrefillLatencyTracker::new(150.0);

        // Short-KV observation (0.625 ms/row at kv=4096): short-KV budget is 150 / 0.625 = 240 -> 192 rows.
        tracker.observe_at_kv(512, 4_096, 320.0);
        assert_eq!(tracker.interleaved_chunk_limit_for_kv(512, 0), 192);
        assert_eq!(tracker.interleaved_chunk_limit_for_kv(512, 4_096), 192);
        assert_eq!(tracker.interleaved_chunk_limit_for_kv(512, 8_192), 192);

        // Heavy long-KV chunks (1.25 ms/row at 70K KV) must NEVER poison short-context chunk sizing,
        // and must NOT be overridden by a static 512-row floor into a 640+ ms decode stall.
        tracker.observe_at_kv(512, 70_016, 640.0);
        assert!((tracker.ewma_long_kv_ms_per_row().unwrap() - 1.25).abs() < 1e-9);
        assert_eq!(
            tracker.interleaved_chunk_limit_for_kv(512, 4_096),
            192,
            "long-KV observations must never poison short-context chunk sizing"
        );
        assert_eq!(tracker.interleaved_chunk_limit(512), 192);

        // Measured 1.25 ms/row at 70K KV: 150 / 1.25 = 120 -> 64 rows (80 ms <= 150 ms budget).
        // Online KV slope also scales across 32K (~0.91 ms/row -> 128 rows) and 106K (~1.57 ms/row -> 64 rows).
        for &(kv, expected_rows) in &[
            (4_096usize, 192usize),
            (32_768, 128),
            (70_016, 64),
            (108_544, 64),
        ] {
            let rows = tracker.interleaved_chunk_limit_for_kv(512, kv);
            assert_eq!(rows, expected_rows, "unexpected budget rows at kv={kv}");
            let est_ms = rows as f64 * tracker.predicted_ms_per_row(kv).unwrap();
            assert!(
                est_ms <= 160.0,
                "contended chunk at kv={kv} must stay within ITL budget (got {est_ms:.1} ms for {rows} rows)"
            );
        }

        // Fast GPU / small model (0.20 ms/row across 4K..106K KV) naturally amortizes
        // full 512-row KV scans because 512 * 0.20 = 102.4 ms fits inside the 150 ms budget.
        let mut fast = PrefillLatencyTracker::new(150.0);
        fast.observe_at_kv(512, 4_096, 102.4);
        fast.observe_at_kv(512, 70_016, 102.4);
        for kv in [4_096usize, 32_768, 70_016, 108_544] {
            assert_eq!(fast.interleaved_chunk_limit_for_kv(512, kv), 512);
        }

        // Uncontended long-KV prefill (`!has_active_decode`): full 1024-row block (zero TTFT regression).
        assert_eq!(
            plan_kv_aware_prefill_chunk_rows(
                &tracker, 70_016, 71_040, None, None, 1024, 512, false
            ),
            1024
        );
        // Contended fast long-KV prefill with 544 delta rows (`512 + 32` spill): balanced
        // splitting produces `320 + 224` instead of a wasteful 32-row full-KV tail scan.
        let first =
            plan_kv_aware_prefill_chunk_rows(&fast, 70_016, 70_560, None, None, 1024, 512, true);
        let second = plan_kv_aware_prefill_chunk_rows(
            &fast,
            70_016 + first,
            70_560,
            None,
            None,
            1024,
            512,
            true,
        );
        assert_eq!((first, second), (320, 224));

        // Negative control: at short KV (`kv = 4096`), `has_active_decode = true`
        // keeps strict 192-row decode-gap capping (`544 -> 192`, NOT balanced 320).
        assert_eq!(
            plan_kv_aware_prefill_chunk_rows(&tracker, 4_096, 4_640, None, None, 1024, 512, true),
            192
        );
        assert_eq!(tracker.interleaved_chunk_limit_for_kv(0, 70_016), 0);
    }

    #[test]
    fn time_debt_controller_accumulates_half_prefill_burst_and_caps_cleanly() {
        let mut debt = TimeDebtController::default();
        assert!((debt.decode_share() - 0.5).abs() < 1e-9);
        assert!((debt.decode_debt_ms() - 0.0).abs() < 1e-9);
        assert!(!debt.owes_decode());

        // Ignore non-positive or non-finite prefill samples.
        debt.record_contended_prefill(0.0);
        debt.record_contended_prefill(-10.0);
        debt.record_contended_prefill(f64::NAN);
        assert!(!debt.owes_decode());

        // Contended prefill chunk taking 480 ms adds `0.5 * 480 = 240 ms` decode debt,
        // driving three back-to-back 90 ms decode rounds before yielding back to prefill.
        debt.record_contended_prefill(480.0);
        assert!((debt.decode_debt_ms() - 240.0).abs() < 1e-9);
        assert!(debt.owes_decode());

        debt.record_decode_round(90.0);
        assert!((debt.decode_debt_ms() - 150.0).abs() < 1e-9);
        assert!(debt.owes_decode());

        debt.record_decode_round(90.0);
        assert!((debt.decode_debt_ms() - 60.0).abs() < 1e-9);
        assert!(debt.owes_decode());

        debt.record_decode_round(90.0);
        assert!((debt.decode_debt_ms() - 0.0).abs() < 1e-9);
        assert!(!debt.owes_decode());

        // Outlier pauses cap at `MAX_DECODE_DEBT_MS`, and settling the last decode lane
        // drops stale debt immediately so subsequent uncontended prefills never stall.
        debt.record_contended_prefill(10_000.0);
        assert!((debt.decode_debt_ms() - MAX_DECODE_DEBT_MS).abs() < 1e-9);
        debt.drop_if_uncontended(true);
        assert!(debt.owes_decode());
        debt.drop_if_uncontended(false);
        assert!((debt.decode_debt_ms() - 0.0).abs() < 1e-9);
        assert!(!debt.owes_decode());
    }

    #[test]
    fn contended_chunk_rows_paces_by_measured_itl_budget_without_blind_512_override() {
        let mut tracker = PrefillLatencyTracker::default();

        // Uncalibrated cold start uses conservative `UNCALIBRATED_CONTENDED_CHUNK_ROWS` (256),
        // never forcing an uncalibrated 512-row stall even if caller passes `min_unit_rows = 512`.
        assert_eq!(tracker.contended_chunk_rows(4_096, 0, 1, 2_048), 256);
        assert_eq!(tracker.contended_chunk_rows(4_096, 70_016, 512, 1_024), 256);

        // Slow long-KV prefill (`1.0 ms/row` at 70K KV -> `150 / 1.0 = 150` -> `128` rows = 128 ms;
        // `1.5 ms/row` at 106K KV -> `150 / 1.5 = 100` -> `64` rows = 96 ms): `min_unit_rows = 512`
        // must NOT override the measured ITL budget into a 512..768 ms stall.
        tracker.observe_at_kv(512, 70_016, 512.0); // 1.0 ms/row
        assert_eq!(
            plan_contended_prefill_chunk_rows(
                &tracker, 70_016, 74_112, None, None, 512, 1_024, true
            ),
            128
        );
        let mut heavy = PrefillLatencyTracker::default();
        heavy.observe_at_kv(512, 108_544, 768.0); // 1.5 ms/row
        assert_eq!(
            plan_contended_prefill_chunk_rows(
                &heavy, 108_544, 112_640, None, None, 512, 1_024, true
            ),
            64
        );

        // Uncontended single-stream prefill (`has_active_decode = false`) keeps full 1024-row
        // throughput regardless of slow long-KV observations.
        assert_eq!(
            plan_contended_prefill_chunk_rows(
                &heavy, 108_544, 112_640, None, None, 512, 1_024, false
            ),
            1_024
        );

        // Fast prefill (`0.20 ms/row` -> `150 / 0.20 = 750` -> `704` rows) amortizes large
        // chunks cleanly inside budget while respecting model `max_chunk_rows`.
        let mut fast = PrefillLatencyTracker::default();
        fast.observe_at_kv(512, 70_016, 102.4);
        assert_eq!(fast.contended_chunk_rows(4_096, 70_016, 512, 2_048), 704);
        assert_eq!(fast.contended_chunk_rows(4_096, 70_016, 512, 512), 512);
        // Ultra-fast (`0.05 ms/row` -> `3000` rows) clamps to `MAX_CONTENDED_CHUNK_ROWS = 2048`.
        let mut ultra = PrefillLatencyTracker::default();
        ultra.observe_at_kv(512, 0, 25.6);
        assert_eq!(ultra.contended_chunk_rows(8_192, 0, 1, 4_096), 2_048);

        // Final prompt tail shorter than budgeted rows completes in a single tail pass.
        assert_eq!(fast.contended_chunk_rows(384, 70_016, 1, 2_048), 384);
    }

    #[test]
    fn tracker_adapts_immediately_on_over_budget_latency_spike_and_recovers_smoothly() {
        let mut tracker = PrefillLatencyTracker::new(150.0);

        // Warm fast long-KV regime (0.20 ms/row at 20K KV -> 704 rows fits in 150 ms).
        tracker.observe_at_kv(512, 20_480, 102.4);
        assert_eq!(tracker.contended_chunk_rows(4_096, 20_480, 512, 1_024), 704);

        // Single over-budget spike at 106K KV (1.40 ms/row, 256 rows taking 358.4 ms > 150 ms):
        // tracker must lift immediately on chunk #1 (no multi-second EWMA lag) so the very next
        // chunk drops straight to 64 rows (~90 ms <= 150 ms).
        tracker.observe_at_kv(256, 108_544, 358.4);
        assert!((tracker.ewma_long_kv_ms_per_row().unwrap() - 1.40).abs() < 1e-9);
        assert_eq!(
            tracker.contended_chunk_rows(4_096, 108_544, 512, 1_024),
            64,
            "one over-budget spike must immediately bound the very next chunk"
        );

        // A single lucky fast sample does not prematurely blow the budget back up;
        // downward recovery smooths gradually with EWMA_ALPHA_DOWN = 0.25.
        tracker.observe_at_kv(64, 108_544, 12.8); // 0.20 ms/row
        assert!(
            tracker.ewma_long_kv_ms_per_row().unwrap() > 1.0,
            "downward recovery must remain smoothed"
        );
        assert!(tracker.contended_chunk_rows(4_096, 108_544, 512, 1_024) <= 128);
    }

    #[test]
    fn async_lookup_index_builds_short_synchronously_and_catches_up_interim_tokens() {
        // 1. Prompts `< 4096` tokens build synchronously on the caller without spawning.
        let short_prompt = vec![11u32, 22, 33, 44, 90, 91, 92, 11, 22, 33, 44];
        let mut sync_idx = AsyncLookupIndex::new(&short_prompt, Some(64), 4_096);
        assert!(sync_idx.is_ready());
        let m = sync_idx
            .poll_ready()
            .longest_suffix_match(8)
            .expect("short prompt suffix match");
        assert_eq!(m.proposals[..3], [90, 91, 92]);

        // 2. Disabled (`lookup_window == 0` or `max_tokens == Some(1)`) is immediately `Ready`
        //    with zero heap or thread overhead even for long prompts.
        let long_prompt: Vec<u32> = (0..6_000u32).map(|i| i % 257).collect();
        let disabled_win = AsyncLookupIndex::new(&long_prompt, Some(64), 0);
        let disabled_one = AsyncLookupIndex::new(&long_prompt, Some(1), 8_192);
        assert!(disabled_win.is_ready());
        assert!(disabled_one.is_ready());
        assert!(disabled_win.as_ready_or_empty().is_disabled());
        assert!(disabled_one.as_ready_or_empty().is_disabled());

        // 3. Deterministic background catch-up: tokens generated before `rx` resolves
        //    are buffered in order and appended to the completed `LookupIndex`.
        let (tx, rx) = mpsc::channel();
        let mut pending = AsyncLookupIndex::from_receiver_for_test(rx);
        assert!(!pending.is_ready());
        assert!(pending.poll_ready().is_disabled());

        // Interim tokens generated during prefill->decode before SAM finishes:
        for &tok in &[500u32, 501, 502, 700, 701, 500, 501, 502] {
            pending.push_token(tok);
        }
        assert!(!pending.is_ready());

        // Deliver background-built prompt index; next `poll_ready()` replays all interim tokens.
        let base_prompt: Vec<u32> = (1..=4_096u32).collect();
        tx.send(LookupIndex::from_tokens_with_window(&base_prompt, 8_192))
            .expect("send built index");
        let caught_up = pending.poll_ready();
        assert_eq!(caught_up.len(), 4_096 + 8);
        let interim_match = caught_up
            .longest_suffix_match(8)
            .expect("interim generated pattern matched after catch-up");
        assert_eq!(interim_match.match_tokens, 3);
        assert_eq!(interim_match.proposals[..2], [700, 701]);
        assert!(pending.is_ready());

        // 4. End-to-end `>= 4096` background thread spawn + interim push.
        let mut bg = AsyncLookupIndex::new(&base_prompt, Some(128), 8_192);
        bg.push_token(801);
        bg.push_token(802);
        let deadline = Instant::now() + Duration::from_secs(2);
        while !bg.is_ready() && Instant::now() < deadline {
            let _ = bg.poll_ready();
            if !bg.is_ready() {
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        assert!(bg.is_ready());
        assert_eq!(bg.as_ready_or_empty().len(), 4_096 + 2);
        assert_eq!(
            &bg.as_ready_or_empty().tokens()[4_094..],
            &[4_095, 4_096, 801, 802]
        );
    }

    #[test]
    fn long_kv_contended_override_uses_65ms_gap_and_256_floor_without_altering_short_kv() {
        let mut tracker = PrefillLatencyTracker::new(500.0)
            .with_min_contended_rows(512)
            .with_long_kv_decode_gap_target_ms(LONG_KV_CONTENDED_DECODE_GAP_MS)
            .with_long_kv_min_contended_rows(256);

        // Short-KV observation (`0.25 ms/row` at kv=4,096): keeps 500 ms target and 512 floor.
        tracker.observe_at_kv(512, 4_096, 128.0);
        assert_eq!(
            plan_contended_prefill_chunk_rows(&tracker, 4_096, 8_192, None, None, 512, 2_048, true),
            1_984
        );

        // Long-KV observation (`0.35 ms/row` at kv=70,016): `65 / 0.35 = 185` -> floored to 256
        // rows (`~89.6 ms` instead of 512 rows = `~179 ms`).
        tracker.observe_at_kv(256, 70_016, 89.6);
        assert_eq!(
            plan_contended_prefill_chunk_rows(
                &tracker, 70_016, 74_112, None, None, 256, 2_048, true
            ),
            256
        );

        // Faster long-KV (`0.15 ms/row`): `65 / 0.15 = 433` -> 384 rows (`~57.6 ms`).
        let mut fast_long = PrefillLatencyTracker::new(500.0)
            .with_min_contended_rows(512)
            .with_long_kv_decode_gap_target_ms(LONG_KV_CONTENDED_DECODE_GAP_MS)
            .with_long_kv_min_contended_rows(256);
        fast_long.observe_at_kv(512, 70_016, 76.8);
        assert_eq!(
            plan_contended_prefill_chunk_rows(
                &fast_long, 70_016, 74_112, None, None, 256, 2_048, true
            ),
            384
        );

        // Uncontended long-KV prefill keeps full 2,048-row chunk throughput.
        assert_eq!(
            plan_contended_prefill_chunk_rows(
                &tracker, 70_016, 74_112, None, None, 256, 2_048, false
            ),
            2_048
        );

        // Hardware-sensed scaling: slower decode rounds (`45 ms` on wider/higher-bit SKUs)
        // scale the long-KV gap target to `3 * 45 = 135 ms` (`135 / 0.35 = 385` -> 384 rows)
        // instead of pinning slower hardware to the 256-row floor.
        tracker.observe_decode_round_ms(45.0);
        assert_eq!(
            plan_contended_prefill_chunk_rows(
                &tracker, 70_016, 74_112, None, None, 256, 2_048, true
            ),
            384
        );
    }
}
