//! Sampling on the device.
//!
//! A decode step produces one logit row. This crate turns that row into one
//! token index without the row ever crossing the bus: the host binds
//! parameters, cutoffs and a seed, and the device does the rest. The only
//! values that come back are the chosen index and the count of candidates that
//! survived.
//!
//! # The pipeline
//!
//! The order is fixed and each stage is a kernel:
//!
//! 1. `sample_penalties` — repetition, presence and frequency, then the
//!    banned mask. Fused, because a token that is masked out should never be
//!    penalized: multiplying a negative infinity is arithmetic on a value that
//!    is about to be discarded.
//! 2. `sample_temperature` — one division. A request with temperature zero
//!    skips to the greedy argmax and runs none of the rest.
//! 3. 4-pass MSB 8-bit radix selection (`sample_radix_topk_*` and
//!    `sample_radix_topp_*`) — finds exact rank and nucleus score cutoffs
//!    directly over the vocabulary in 4 coalesced passes without sorting the
//!    full vocabulary.
//! 4. `sample_threshold` — masks scores strictly below the top-k / top-p
//!    cutoff.
//! 5. `sample_minp` — the relative floor, in the logit domain.
//! 6. `sample_draw` — a Gumbel-maximum sample, then a coalesced argmax over
//!    the perturbed row.
//!
//! # Why MSB radix selection
//!
//! The top-k cutoff is the exact IEEE-754 score at rank `k - 1`, and the top-p
//! cutoff is the exact score where cumulative probability mass first reaches
//! the threshold. An 8-bit MSB radix select narrows the 32-bit order-preserving
//! descending key by 8 bits per pass (4 passes total), producing the exact
//! score boundary without bitonic-sorting `262,144` entries (which took 171
//! passes per filter). Operating in score bit-space rather than exponentials
//! preserves exact rank ordering even when tail scores underflow (`0, -1000,
//! -1001`) or share an exponential (`0.0` and `f32::from_bits(1)`).
//!
//! Both cutoffs mask on the value with a strict `<`, so a score exactly at
//! the cutoff survives and every score tied with the boundary survives too.
//! The surviving set can therefore be larger than the requested size. That is
//! the rule, and it is the one the independent CPU reference implements.
//!
//! # No stored device
//!
//! The sampler owns its buffers and borrows no device. A resident that owns
//! both a mutable model and a sampler cannot hold a sampler that borrows the
//! model's own device, and nothing here needs it to: [`Sampler::encode`] works
//! against the encoder the decode step already has open.
//!
//! # Reproducibility
//!
//! The draw is a counter-based generator keyed on the seed, the step and the
//! vocabulary index, so the same seed and request give the same token whatever
//! order the dispatches run in.

pub mod reference;
pub mod verify_match;

use std::collections::BTreeSet;

use metal::nn::{Buffer, Device, Encoder, GpuError};

const SAMPLE_RADIX_TOPK_PARTIAL_KERNEL: &str = "sample_radix_topk_partial";
const SAMPLE_RADIX_TOPK_STEP_KERNEL: &str = "sample_radix_topk_step";
const SAMPLE_RADIX_TOPP_PARTIAL_KERNEL: &str = "sample_radix_topp_partial";
const SAMPLE_RADIX_TOPP_STEP_KERNEL: &str = "sample_radix_topp_step";

/// Every kernel the sampling path dispatches.
///
/// The device must have compiled all of them. They are not part of the model's
/// own kernel set, because a model opened for greedy decoding never runs them.
/// A resident that samples opens its model with
/// [`sampling::KERNELS`](crate::KERNELS) added, so the sampling pipelines live
/// on the same device and the same queue as the decode step.
pub const KERNELS: &[&str] = &[
    "sample_penalties",
    "sample_temperature",
    "sample_max_partial",
    "sample_max_final",
    "sample_prepare",
    "bitonic_step",
    "sample_block_sums",
    "sample_rank_cutoff",
    "sample_nucleus",
    "sample_threshold",
    "sample_minp",
    "sample_draw",
    "sample_valid_partial",
    "sample_valid_final",
    "sample_count_update",
    "sample_argmax_rows_partial",
    "sample_argmax_rows_final",
    SAMPLE_RADIX_TOPK_PARTIAL_KERNEL,
    SAMPLE_RADIX_TOPK_STEP_KERNEL,
    SAMPLE_RADIX_TOPP_PARTIAL_KERNEL,
    SAMPLE_RADIX_TOPP_STEP_KERNEL,
];

/// The argmax kernels the final draw reduces with. They come from the model's
/// own kernel set rather than this crate's, so a resident that samples does
/// not compile a second copy of them.
pub const ARGMAX_KERNELS: &[&str] = &["argmax_partial", "argmax_final"];

/// The lanes each reduction splits the vocabulary across.
const LANES: usize = 256;

/// Threads per threadgroup for `sample_argmax_rows_partial` (`8` simdgroups).
const SAMPLE_ARGMAX_LANES: usize = 256;

/// Parallel column tiles per row for `sample_argmax_rows_partial`.
const SAMPLE_ARGMAX_TILES: usize = 8;

/// Threads per threadgroup for 8-bit MSB radix selection (`256` buckets).
const SAMPLE_RADIX_LANES: usize = 256;

/// Maximum parallel tiles for 8-bit MSB radix histograms (`64 KiB` partial table).
const SAMPLE_RADIX_MAX_TILES: usize = 64;

/// Target elements per radix histogram tile before scaling up threadgroup count.
const SAMPLE_RADIX_ELEMS_PER_TILE: usize = 2048;

const _: () = assert!(BATCH_DRAW_CAPACITY * SAMPLE_ARGMAX_TILES <= LANES);

/// Number of parallel histogram tiles to launch for a given vocabulary size.
fn radix_tiles(vocab: usize) -> usize {
    vocab
        .div_ceil(SAMPLE_RADIX_ELEMS_PER_TILE)
        .clamp(1, SAMPLE_RADIX_MAX_TILES)
}

/// The window value that means "count the whole request".
pub const WHOLE_REQUEST: usize = usize::MAX;

/// The smallest padded length the legacy bitonic sort works on.
#[cfg(test)]
fn padded(vocab: usize) -> usize {
    let mut length = LANES.max(2);
    while length < vocab {
        length *= 2;
    }
    length
}

/// How many compare-exchange passes a descending bitonic network runs.
#[cfg(test)]
fn sort_passes(sorted_len: usize) -> usize {
    let levels = sorted_len.trailing_zeros() as usize;
    levels * (levels + 1) / 2
}

/// Whether that many passes leave the sorted scores in `sort_a`.
#[cfg(test)]
fn sorted_lands_in_a(passes: usize) -> bool {
    passes.is_multiple_of(2)
}

/// Which of the two sort buffers holds the data between passes.
#[cfg(test)]
#[derive(Debug)]
struct PingPong {
    in_a: bool,
}

#[cfg(test)]
impl PingPong {
    fn new() -> Self {
        Self { in_a: true }
    }

    fn next_stage(&mut self) -> (bool, bool) {
        let read = self.in_a;
        self.in_a = !read;
        (read, !read)
    }

    fn result_is_a(&self) -> bool {
        self.in_a
    }
}

/// The per-request sampling values, resolved by precedence elsewhere.
///
/// These are bound at dispatch. They are never compiled into a pipeline key,
/// because a pipeline keyed on a temperature would have to be rebuilt per
/// request.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Params {
    /// Zero selects greedy decoding.
    pub temperature: f32,
    /// Zero disables the filter.
    pub top_k: i32,
    /// One disables the filter.
    pub top_p: f32,
    /// Zero disables the filter.
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    /// The penalty history window over the prompt and the generated tokens.
    /// Zero counts nothing, [`WHOLE_REQUEST`] counts all of them, and `n`
    /// counts the most recent `n`.
    pub suffix_repetition_length: usize,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            suffix_repetition_length: WHOLE_REQUEST,
        }
    }
}

impl Params {
    /// Whether this request runs greedy.
    pub fn is_greedy(&self) -> bool {
        self.temperature <= 0.0
    }

    /// Whether either rank filter is on, and so whether the scores have to be
    /// put in order at all.
    fn needs_order(&self) -> bool {
        self.top_k > 0 || self.top_p < 1.0
    }

    /// Whether anything downstream reads the largest score.
    ///
    /// This is not the same question as [`Params::needs_order`]. The min-p
    /// floor is relative to the best score on the row and the nucleus sums the
    /// mass from it, so both read it; only the rank filters need the array
    /// sorted. Guarding the maximum on the sort alone left a `min_p`-only
    /// request reading a buffer nothing had written to, which on the first
    /// request of a session is whatever the allocator handed back.
    ///
    /// This predicate is what the test below pins, because no test in this
    /// crate can observe the call that uses it: `encode` needs a device, and
    /// none runs here. Guarding the dispatch on a narrower condition than this
    /// one is therefore a defect no unit test will catch, and the static audit
    /// beside this batch's evidence checks the call site for exactly that.
    fn needs_maximum(&self) -> bool {
        self.needs_order() || self.min_p > 0.0
    }

    /// Whether any penalty would change a score.
    fn has_penalty(&self) -> bool {
        self.suffix_repetition_length != 0
            && (self.repetition_penalty != 1.0
                || self.presence_penalty != 0.0
                || self.frequency_penalty != 0.0)
    }
}

pub const MAX_BATCH_ROWS: usize = BATCH_DRAW_CAPACITY;
const BATCH_DRAW_CAPACITY: usize = 32;
const BATCH_DRAW_STRIDE_BYTES: usize = 256;

/// Every buffer the sampler owns.
///
/// The partials and their finals are separate allocations. Aliasing a partial
/// array with the single word its own reduction writes is a defect that shows
/// up only when the lanes disagree.
struct Scratch {
    scores: Buffer,
    counts: Buffer,
    banned: Buffer,

    /// One word per lane.
    max_partial: Buffer,
    /// One word in total.
    largest: Buffer,
    /// Per-tile 256-bin radix histogram (top-k) or 64-bit mass low words (top-p).
    radix_partial_lo: Buffer,
    /// Per-tile 256-bin 64-bit mass high words (top-p).
    radix_partial_hi: Buffer,
    /// 4-word device-resident radix search state `[prefix, rem_lo, rem_hi, active]`.
    radix_state: Buffer,
    cutoff: Buffer,
    chosen: Buffer,
    valid: Buffer,
    /// 256-byte-strided destination slots so a penalty-neutral block draw can
    /// encode all rows into one command buffer and sync once.
    chosen_batch: Buffer,
    valid_batch: Buffer,
    /// Partial values for `sample_argmax_rows_partial` (`BATCH_DRAW_CAPACITY * SAMPLE_ARGMAX_TILES`).
    argmax_value_partial: Buffer,
    /// Partial indices for `sample_argmax_rows_partial` (`BATCH_DRAW_CAPACITY * SAMPLE_ARGMAX_TILES`).
    argmax_index_partial: Buffer,
}

impl Scratch {
    fn new(device: &Device, vocab: usize) -> Result<Self, GpuError> {
        let floats = |count: usize| -> Result<Buffer, GpuError> { device.buffer(count * 4) };
        let words = vocab.div_ceil(32).max(1);
        let tiles = radix_tiles(vocab);
        let radix_partial_bytes = tiles * SAMPLE_RADIX_LANES * 4;
        let batch_bytes = BATCH_DRAW_CAPACITY * BATCH_DRAW_STRIDE_BYTES;
        Ok(Self {
            scores: floats(vocab)?,
            counts: device.buffer(vocab * 4)?,
            banned: device.buffer(words * 4)?,
            max_partial: floats(LANES)?,
            largest: floats(1)?,
            radix_partial_lo: device.buffer(radix_partial_bytes)?,
            radix_partial_hi: device.buffer(radix_partial_bytes)?,
            radix_state: device.buffer(4 * 4)?,
            cutoff: floats(1)?,
            chosen: device.buffer(4)?,
            valid: device.buffer(4)?,
            chosen_batch: device.buffer(batch_bytes)?,
            valid_batch: device.buffer(batch_bytes)?,
            argmax_value_partial: floats(LANES)?,
            argmax_index_partial: device.buffer(LANES * 4)?,
        })
    }
}

/// A sampler for one vocabulary.
///
/// It borrows no device and owns no model, so a resident may hold one beside a
/// mutable model without the two referring to each other.
pub struct Sampler {
    scratch: Scratch,
    params: Params,
    vocab: usize,
    radix_tiles: usize,
    seed: u64,
    /// Whether at least one in-range token is currently masked in `scratch.banned`.
    has_banned: bool,

    /// The host mirror of the device histogram.
    history: History,
}

/// How the device histogram has to be brought into step with the host's.
///
/// The host is the truth — the counts the penalties are computed from live
/// there — and the device is told in the cheapest way that is still correct,
/// which is not always a dispatch.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Sync {
    /// The device already agrees, so there is nothing to encode.
    Nothing,
    /// One index to add and one to drop, which is what the count kernel takes.
    Delta {
        /// The token to add, if any.
        added: Option<u32>,
        /// The token to drop, if any.
        removed: Option<u32>,
    },
    /// The whole histogram as `u32`, which is what a rewrite costs.
    Whole(Vec<u32>),
}

/// One undoable group of pushes.
///
/// A batch is opened before a block's rows are pushed and closed once the caller
/// knows whether they were all emitted. What it records is enough to put both the
/// counts and the window back, which is more than the pushes themselves are: with
/// a bounded window the batch evicts tokens from the front, and no pop of the tail
/// would restore those.
#[derive(Debug, Clone, Default)]
struct Batch {
    open: bool,
    /// The window as it stood when the batch opened.
    window: Vec<u32>,
    /// Every count the batch changed, paired with the value it held before.
    ///
    /// Appended before each modification, so walking it backwards restores every
    /// count even when the batch changed the same token more than once. Bounded by
    /// the batch: one entry per token pushed and one per token evicted.
    touched: Vec<(u32, u32)>,
}

/// The host mirror of the device histogram.
///
/// A block's verification pushes several tokens between two encodes, because
/// row `i` has to be drawn under the proposals accepted before it. The device's
/// count kernel takes one added index and one dropped index, so this decides
/// which of the two other ways of syncing a batch needs — and records when the
/// two are no longer enough at all.
#[cfg(feature = "acceptance")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HistorySnapshot {
    /// How many times each token id has been counted, indexed by token.
    pub counts: Vec<u32>,
    /// The tokens currently inside the window, in order.
    pub window: Vec<u32>,
}

#[cfg(feature = "acceptance")]
impl HistorySnapshot {
    /// How many times `token` has been counted, or zero for an id past the end.
    pub fn count_of(&self, token: u32) -> u32 {
        self.counts.get(token as usize).copied().unwrap_or(0)
    }

    /// The sum of every count.
    ///
    /// The history's own size, which is not the window's length when a
    /// suffix-repetition window is in force.
    pub fn total(&self) -> u64 {
        self.counts.iter().map(|count| u64::from(*count)).sum()
    }
}

#[derive(Debug, Clone)]
struct History {
    /// How many times each token has appeared, over the whole request.
    counts: Vec<u32>,
    /// The tokens currently inside the window, in order.
    window: Vec<u32>,
    /// How many pushes the device has not seen yet.
    pending: usize,
    /// The token to add on the next sync.
    pending_added: Option<u32>,
    /// The token to drop on the next sync.
    pending_removed: Option<u32>,
    /// Whether the mirror can no longer be described by a delta.
    ///
    /// Set by [`Self::undo`], which retracts tokens the kernel has no way to
    /// retract.
    dirty: bool,
    /// The open batch, if one is open.
    batch: Batch,
}

impl History {
    fn new(vocab: usize) -> Self {
        Self {
            counts: vec![0; vocab],
            window: Vec::new(),
            pending: 0,
            pending_added: None,
            pending_removed: None,
            dirty: false,
            batch: Batch::default(),
        }
    }

    /// Forget everything, at a request boundary.
    fn reset(&mut self) {
        self.counts.iter_mut().for_each(|count| *count = 0);
        self.window.clear();
        self.pending = 0;
        self.pending_added = None;
        self.pending_removed = None;
        self.dirty = false;
        self.batch = Batch::default();
    }

    /// Add one token to the penalty history.
    ///
    /// The counts are the host's own arithmetic; the device learns of the push on
    /// the next sync, not here. An open batch records what this changed so it can
    /// be taken back.
    fn push(&mut self, token: u32, params: &Params, vocab: usize) {
        if params.suffix_repetition_length == 0 || token as usize >= vocab {
            return;
        }
        let index = token as usize;
        self.record(index, self.counts[index]);
        self.counts[index] += 1;
        self.window.push(token);
        if params.suffix_repetition_length != WHOLE_REQUEST
            && self.window.len() > params.suffix_repetition_length
        {
            let dropped = self.window.remove(0) as usize;
            if self.counts[dropped] > 0 {
                self.record(dropped, self.counts[dropped]);
                self.counts[dropped] -= 1;
            }
            self.pending_removed = Some(dropped as u32);
        } else {
            self.pending_removed = None;
        }
        self.pending_added = Some(token);
        self.pending += 1;
    }

    /// Remember a count the open batch is about to change.
    fn record(&mut self, index: usize, before: u32) {
        if self.batch.open {
            self.batch.touched.push((index as u32, before));
        }
    }

    /// Start recording a group of pushes that may have to be taken back.
    fn begin(&mut self) {
        self.batch.window.clear();
        self.batch.window.extend_from_slice(&self.window);
        self.batch.touched.clear();
        self.batch.open = true;
    }

    /// Keep an open batch's pushes: they were all emitted.
    ///
    /// A no-op when no batch is open, so a caller that reaches a decision without
    /// having opened one does not have to know that.
    fn commit(&mut self) {
        self.batch.open = false;
        self.batch.touched.clear();
    }

    /// Put an open batch's pushes back.
    ///
    /// The counts come back from the record in reverse, so a token the batch
    /// counted twice is uncounted twice. The window comes back whole rather than
    /// truncated, because the batch may have evicted from the front.
    ///
    /// The device cannot be told this happened. Its kernel adds one index and
    /// drops one, and a batch retracts several, so the mirror is marked for a
    /// whole rewrite: the next sync pays one host write rather than a dispatch per
    /// retracted row, and stays correct either way.
    fn undo(&mut self) {
        if !self.batch.open {
            return;
        }
        for (token, count) in self.batch.touched.iter().rev() {
            self.counts[*token as usize] = *count;
        }
        self.batch.touched.clear();
        self.batch.open = false;
        self.window.clear();
        self.window.extend_from_slice(&self.batch.window);
        self.pending = 0;
        self.pending_added = None;
        self.pending_removed = None;
        self.dirty = true;
    }

    /// What the device needs, clearing the outstanding work as it goes.
    fn take_sync(&mut self) -> Sync {
        let sync = if self.dirty || self.pending > 1 {
            // A retraction, or a batch: neither is one two-index update.
            Sync::Whole(self.counts.clone())
        } else if self.pending == 1 {
            Sync::Delta {
                added: self.pending_added,
                removed: self.pending_removed,
            }
        } else {
            Sync::Nothing
        };
        self.pending = 0;
        self.pending_added = None;
        self.pending_removed = None;
        self.dirty = false;
        sync
    }
}

impl Sampler {
    /// Build a sampler over `vocab` entries.
    ///
    /// `device` is used once, to allocate the buffers. Nothing is retained.
    pub fn new(device: &Device, vocab: usize) -> Result<Self, GpuError> {
        if vocab == 0 {
            return Err(GpuError::Encode(
                "a sampler needs at least one vocabulary entry".to_string(),
            ));
        }
        Ok(Self {
            scratch: Scratch::new(device, vocab)?,
            params: Params::default(),
            vocab,
            radix_tiles: radix_tiles(vocab),
            seed: 0,
            has_banned: false,
            history: History::new(vocab),
        })
    }

    /// The vocabulary this sampler covers.
    pub fn vocab_size(&self) -> usize {
        self.vocab
    }

    /// Clear every piece of per-request state and adopt new parameters.
    ///
    /// The masks and the histogram are rewritten from the host, which is a
    /// vocabulary-sized write once per request rather than once per token.
    pub fn reset(
        &mut self,
        params: Params,
        banned: &BTreeSet<u32>,
        seed: u64,
    ) -> Result<(), GpuError> {
        self.params = params;
        self.seed = seed;
        self.history.reset();

        let mut mask = vec![0u32; self.vocab.div_ceil(32)];
        let mut has_banned = false;
        for token in banned {
            let index = *token as usize;
            if index < self.vocab {
                mask[index / 32] |= 1u32 << (index % 32);
                has_banned = true;
            }
        }
        self.has_banned = has_banned;
        self.scratch.banned.write_u32(&mask)?;
        self.scratch.counts.write_u32(&self.history.counts)?;
        Ok(())
    }

    /// Add one token to the penalty history.
    ///
    /// The host keeps the window and the counts; the device is updated on the
    /// next encode, one index at a time.
    pub fn push_history(&mut self, token: u32) {
        let (params, vocab) = (&self.params, self.vocab);
        self.history.push(token, params, vocab);
    }

    /// What the penalty history currently holds: the counts, and the window.
    ///
    /// **Acceptance only.** The counts are the whole vocabulary, so this is a
    /// per-token array, and it exists so a test reads the real state the penalty
    /// kernel is given rather than a token list it assembled itself. With the
    /// feature off this does not exist and nothing calls it.
    #[cfg(feature = "acceptance")]
    pub fn acceptance_history(&self) -> HistorySnapshot {
        HistorySnapshot {
            counts: self.history.counts.clone(),
            window: self.history.window.clone(),
        }
    }

    /// The penalty window, and how long it is configured to be.
    ///
    /// **Acceptance only.** The window is what makes a count computable: with a
    /// window of `n`, the count of a token after a block is how many times it
    /// appears in the last `n` entries of the previous window followed by the
    /// block's emitted tokens. A test needs both halves to state that exactly.
    #[cfg(feature = "acceptance")]
    pub fn acceptance_window(&self) -> (Vec<u32>, usize) {
        let limit = self.params.suffix_repetition_length;
        // `WHOLE_REQUEST` is the sentinel for "no window", so the limit a test
        // must compute against is the length the window actually reached.
        let effective = if limit == WHOLE_REQUEST {
            usize::MAX
        } else {
            limit
        };
        (self.history.window.clone(), effective)
    }

    /// Start recording the penalty history, so a group of pushes can be taken
    /// back.
    ///
    /// A block counts its own rows as it accepts them, because row `i` has to be
    /// drawn under the proposals accepted before it — that is the whole reason the
    /// block counts for itself. A round then cut short, by a stop string or a
    /// cancel, has counted tokens the response never carries. This is what lets
    /// the loop put the history back in step with the sequence rather than leaving
    /// it describing an answer that was never sent.
    ///
    /// The mirror cannot simply be popped, so what is recorded is every count the
    /// group changes and the window it starts from. Close it with exactly one of
    /// [`Self::commit_history_batch`] or [`Self::undo_history_batch`].
    pub fn begin_history_batch(&mut self) {
        self.history.begin();
    }

    /// Keep an open group's pushes: every one of them was emitted.
    pub fn commit_history_batch(&mut self) {
        self.history.commit();
    }

    /// Take an open group's pushes back: the round was cut short before it emitted
    /// all of them.
    pub fn undo_history_batch(&mut self) {
        self.history.undo();
    }

    /// Sample one token from a logit row, in its own command buffer.
    ///
    /// This is the entry point for a caller that has no open encoder. The
    /// decode path calls [`Sampler::encode`] instead so the sample joins the
    /// step's single commit.
    pub fn sample(&mut self, device: &Device, logits: &Buffer, step: u64) -> Result<u32, GpuError> {
        let encoder = device.encode()?;
        self.encode(&encoder, logits, step)?;
        encoder.finish()?;
        self.chosen()
    }

    /// The index the last sample produced.
    ///
    /// # Errors
    ///
    /// [`GpuError::NoCandidates`] when nothing survived, which the caller
    /// must report rather than paper over.
    pub fn chosen(&self) -> Result<u32, GpuError> {
        if self.scratch.valid.read_u32()?[0] == 0 {
            return Err(GpuError::NoCandidates);
        }
        Ok(self.scratch.chosen.read_u32()?[0])
    }

    /// Whether this sampler is running greedy.
    ///
    /// Reported rather than left for the caller to re-derive from the resolved
    /// temperature, because the resolution is a layered override and a caller
    /// that re-derived it would have to repeat the layering. A block verification
    /// records this per draw so its own accounting can tell a greedy run from a
    /// seeded one.
    pub fn is_greedy(&self) -> bool {
        self.params.is_greedy()
    }

    /// Whether a multi-row verify block can encode every row's draw into one
    /// command buffer without sequential per-row host token feedback.
    ///
    /// True whenever dynamic repetition/presence/frequency penalties are
    /// inactive (`!has_penalty()`), covering both greedy decoding and seeded
    /// temperature / top-k / top-p / min-p sampling with static banned sets.
    pub fn can_batch_rows(&self) -> bool {
        !self.params.has_penalty()
    }

    /// Encode drawing `rows` consecutive rows (`<= BATCH_DRAW_CAPACITY`) of
    /// `[*, vocab]` `logits` starting at row `offset` onto a caller-owned
    /// command buffer. Pair with [`Self::read_draw_rows_outcomes`] after the
    /// encoder finishes.
    pub fn encode_draw_rows(
        &mut self,
        encoder: &Encoder<'_>,
        logits: &Buffer,
        offset: usize,
        rows: usize,
        step_base: u64,
    ) -> Result<(), GpuError> {
        if rows == 0 {
            return Ok(());
        }
        if !self.can_batch_rows() {
            return Err(GpuError::Encode(
                "cannot batch-draw rows when dynamic history penalties are active".to_string(),
            ));
        }
        if rows > BATCH_DRAW_CAPACITY {
            return Err(GpuError::Encode(format!(
                "batch draw requested {rows} rows, exceeding capacity {BATCH_DRAW_CAPACITY}"
            )));
        }
        if self.params.is_greedy() {
            self.encode_argmax_rows(
                encoder,
                logits,
                offset,
                rows,
                self.has_banned,
                &self.scratch.chosen_batch,
                0,
                &self.scratch.valid_batch,
                0,
                BATCH_DRAW_STRIDE_BYTES / 4,
            )?;
        } else {
            for local in 0..rows {
                let row = offset + local;
                self.encode_row_batch_slot(
                    encoder,
                    logits,
                    row,
                    step_base + row as u64,
                    local * BATCH_DRAW_STRIDE_BYTES,
                )?;
            }
        }
        Ok(())
    }

    /// Read back per-row draw outcomes encoded by [`Self::encode_draw_rows`].
    pub fn read_draw_rows_outcomes(
        &self,
        rows: usize,
    ) -> Result<Vec<Result<u32, GpuError>>, GpuError> {
        if rows == 0 {
            return Ok(Vec::new());
        }
        if rows > BATCH_DRAW_CAPACITY {
            return Err(GpuError::Encode(format!(
                "batch draw readback requested {rows} rows, exceeding capacity {BATCH_DRAW_CAPACITY}"
            )));
        }
        let valid_bytes = self
            .scratch
            .valid_batch
            .read_range(0, rows * BATCH_DRAW_STRIDE_BYTES)?;
        let chosen_bytes = self
            .scratch
            .chosen_batch
            .read_range(0, rows * BATCH_DRAW_STRIDE_BYTES)?;
        let mut results = Vec::with_capacity(rows);
        for local in 0..rows {
            let base = local * BATCH_DRAW_STRIDE_BYTES;
            let valid = u32::from_le_bytes([
                valid_bytes[base],
                valid_bytes[base + 1],
                valid_bytes[base + 2],
                valid_bytes[base + 3],
            ]);
            if valid == 0 {
                results.push(Err(GpuError::NoCandidates));
            } else {
                let chosen = u32::from_le_bytes([
                    chosen_bytes[base],
                    chosen_bytes[base + 1],
                    chosen_bytes[base + 2],
                    chosen_bytes[base + 3],
                ]);
                results.push(Ok(chosen));
            }
        }
        Ok(results)
    }

    /// Draw `rows` consecutive rows of `[rows, vocab]` `logits` in one command
    /// buffer per chunk (`<= 32` rows), returning per-row `Ok(token)` or
    /// `Err(GpuError::NoCandidates)` so a caller that stops early on mismatch
    /// or EOS observes the exact same outcome as sequential per-row draws.
    pub fn draw_rows_outcomes(
        &mut self,
        device: &Device,
        logits: &Buffer,
        rows: usize,
        step_base: u64,
    ) -> Result<Vec<Result<u32, GpuError>>, GpuError> {
        if rows == 0 {
            return Ok(Vec::new());
        }
        if !self.can_batch_rows() {
            return Err(GpuError::Encode(
                "cannot batch-draw rows when dynamic history penalties are active".to_string(),
            ));
        }
        let mut results = Vec::with_capacity(rows);
        let mut offset = 0usize;
        while offset < rows {
            let chunk = (rows - offset).min(BATCH_DRAW_CAPACITY);
            let encoder = device.encode()?;
            let encode_result = self.encode_draw_rows(&encoder, logits, offset, chunk, step_base);
            let finish_result = encoder.finish();
            encode_result?;
            finish_result?;
            results.extend(self.read_draw_rows_outcomes(chunk)?);
            offset += chunk;
        }
        Ok(results)
    }

    /// Draw `rows` consecutive rows of `[rows, vocab]` `logits` in one command
    /// buffer and return the chosen token IDs.
    pub fn draw_rows(
        &mut self,
        device: &Device,
        logits: &Buffer,
        rows: usize,
        step_base: u64,
    ) -> Result<Vec<u32>, GpuError> {
        self.draw_rows_outcomes(device, logits, rows, step_base)?
            .into_iter()
            .collect()
    }

    /// Encode the sampling tail into an encoder the caller already has open.
    ///
    /// Nothing here reads the logit row back, and nothing reads a value the
    /// kernels in this same command buffer have not yet produced.
    pub fn encode(
        &mut self,
        encoder: &Encoder,
        logits: &Buffer,
        step: u64,
    ) -> Result<(), GpuError> {
        self.encode_row(encoder, logits, 0, step)
    }

    /// Encode the chain over row `row` of a `[rows, vocab]` logit block.
    ///
    /// This is what block verification needs: every row of a block goes through
    /// the same chain the single-row path uses, differing only in which row of
    /// the block's logits it reads. The row is bound at its own offset rather
    /// than copied out, so a block costs `rows` dispatches and not a block-sized
    /// staging copy per row.
    ///
    /// The penalties are whatever the history holds at the call, so a caller
    /// that pushes an accepted token before the next row is scoring that row
    /// under the prefix it really has.
    pub fn encode_row(
        &mut self,
        encoder: &Encoder,
        logits: &Buffer,
        row: usize,
        step: u64,
    ) -> Result<(), GpuError> {
        self.encode_history(encoder)?;
        if self.params.is_greedy() && !self.params.has_penalty() {
            return self.encode_argmax_rows(
                encoder,
                logits,
                row,
                1,
                self.has_banned,
                &self.scratch.chosen,
                0,
                &self.scratch.valid,
                0,
                1,
            );
        }
        self.encode_penalties_at(encoder, logits, row)?;

        if self.params.is_greedy() {
            return self.encode_argmax(encoder);
        }
        self.encode_temperature(encoder)?;
        if self.params.needs_maximum() {
            self.encode_maximum(encoder)?;
        }
        if self.params.needs_order() {
            if self.params.top_k > 0 {
                self.encode_top_k(encoder)?;
            }
            if self.params.top_p < 1.0 {
                self.encode_top_p(encoder)?;
            }
        }
        if self.params.min_p > 0.0 {
            self.encode_min_p(encoder)?;
        }
        self.encode_draw(encoder, step)?;
        self.encode_argmax(encoder)
    }

    /// Bring the device histogram in step with the host's.
    ///
    /// The host mirror decides which of the three syncs this is, and it has
    /// already cleared its outstanding work by the time it answers. One pending
    /// push is one two-index dispatch; a batch or a retraction is one host write
    /// of the whole histogram.
    fn encode_history(&mut self, encoder: &Encoder) -> Result<(), GpuError> {
        match self.history.take_sync() {
            Sync::Nothing => Ok(()),
            Sync::Delta { added, removed } => {
                // `u32::MAX` is the kernel's "no index here", which is why the
                // options are flattened here rather than in the mirror.
                encoder.bind(0, &self.scratch.counts);
                encoder.set_u32(1, self.vocab as u32);
                encoder.set_u32(2, added.unwrap_or(u32::MAX));
                encoder.set_u32(3, removed.unwrap_or(u32::MAX));
                encoder.dispatch("sample_count_update", 1, 1, 1)
            }
            Sync::Whole(counts) => self.scratch.counts.write_u32(&counts),
        }
    }

    /// `sample_penalties(logits, counts, banned, scores, vocab, penalties, has)`
    ///
    /// The row offset lets one block's logits be sampled a row at a time without
    /// copying each row out of the block first.
    fn encode_penalties_at(
        &mut self,
        encoder: &Encoder,
        logits: &Buffer,
        row: usize,
    ) -> Result<(), GpuError> {
        let offset = row * self.vocab * 4;
        if offset > 0 {
            encoder.bind_at(0, logits, offset);
        } else {
            encoder.bind(0, logits);
        }
        encoder.bind(1, &self.scratch.counts);
        encoder.bind(2, &self.scratch.banned);
        encoder.bind(3, &self.scratch.scores);
        encoder.set_u32(4, self.vocab as u32);
        encoder.set_f32x3(
            5,
            [
                self.params.repetition_penalty,
                self.params.presence_penalty,
                self.params.frequency_penalty,
            ],
        );
        encoder.set_u32(6, u32::from(self.params.has_penalty()));
        encoder.dispatch("sample_penalties", self.vocab, 1, 1)
    }

    /// `sample_temperature(scores, vocab, temperature)`
    fn encode_temperature(&self, encoder: &Encoder) -> Result<(), GpuError> {
        encoder.bind(0, &self.scratch.scores);
        encoder.set_u32(1, self.vocab as u32);
        encoder.set_f32(2, self.params.temperature);
        encoder.dispatch("sample_temperature", self.vocab, 1, 1)
    }

    /// `sample_max_partial(scores, partial, shape)` then
    /// `sample_max_final(partial, largest, lanes)`.
    ///
    /// The maximum lands in a device buffer and is read from there. Reading it
    /// on the host would observe nothing, because the kernels that produce it
    /// have not run.
    fn encode_maximum(&self, encoder: &Encoder) -> Result<(), GpuError> {
        encoder.bind(0, &self.scratch.scores);
        encoder.bind(1, &self.scratch.max_partial);
        encoder.set_u32x2(2, [self.vocab as u32, LANES as u32]);
        encoder.dispatch("sample_max_partial", LANES, 1, 1)?;

        encoder.bind(0, &self.scratch.max_partial);
        encoder.bind(1, &self.scratch.largest);
        encoder.set_u32(2, LANES as u32);
        encoder.dispatch("sample_max_final", 1, 1, 1)
    }

    /// 4-pass MSB 8-bit radix selection for exact top-k cutoff, followed by
    /// `sample_threshold(scores, vocab, cutoff)`.
    fn encode_top_k(&mut self, encoder: &Encoder) -> Result<(), GpuError> {
        let rank = self.params.top_k.saturating_sub(1).max(0) as u32;
        let tiles = self.radix_tiles;
        for pass in 0..4u32 {
            encoder.bind(0, &self.scratch.scores);
            encoder.bind(1, &self.scratch.radix_partial_lo);
            encoder.bind(2, &self.scratch.radix_state);
            encoder.set_u32x4(3, [self.vocab as u32, tiles as u32, pass, 0]);
            encoder.dispatch_threadgroups(
                SAMPLE_RADIX_TOPK_PARTIAL_KERNEL,
                tiles,
                1,
                SAMPLE_RADIX_LANES,
            )?;

            encoder.bind(0, &self.scratch.radix_partial_lo);
            encoder.bind(1, &self.scratch.radix_state);
            encoder.bind(2, &self.scratch.cutoff);
            encoder.set_u32x4(3, [tiles as u32, pass, rank, 0]);
            encoder.dispatch_threadgroups(
                SAMPLE_RADIX_TOPK_STEP_KERNEL,
                1,
                1,
                SAMPLE_RADIX_LANES,
            )?;
        }
        self.encode_threshold(encoder)
    }

    /// 4-pass MSB 8-bit radix selection with 64-bit fixed-point probability
    /// mass (`SCALE = 2^30`) for exact top-p nucleus cutoff, followed by
    /// `sample_threshold(scores, vocab, cutoff)`.
    fn encode_top_p(&mut self, encoder: &Encoder) -> Result<(), GpuError> {
        let tiles = self.radix_tiles;
        for pass in 0..4u32 {
            encoder.bind(0, &self.scratch.scores);
            encoder.bind(1, &self.scratch.largest);
            encoder.bind(2, &self.scratch.radix_partial_lo);
            encoder.bind(3, &self.scratch.radix_partial_hi);
            encoder.bind(4, &self.scratch.radix_state);
            encoder.set_u32x4(5, [self.vocab as u32, tiles as u32, pass, 0]);
            encoder.dispatch_threadgroups(
                SAMPLE_RADIX_TOPP_PARTIAL_KERNEL,
                tiles,
                1,
                SAMPLE_RADIX_LANES,
            )?;

            encoder.bind(0, &self.scratch.radix_partial_lo);
            encoder.bind(1, &self.scratch.radix_partial_hi);
            encoder.bind(2, &self.scratch.radix_state);
            encoder.bind(3, &self.scratch.cutoff);
            encoder.set_f32(4, self.params.top_p);
            encoder.set_u32x2(5, [tiles as u32, pass]);
            encoder.dispatch_threadgroups(
                SAMPLE_RADIX_TOPP_STEP_KERNEL,
                1,
                1,
                SAMPLE_RADIX_LANES,
            )?;
        }
        self.encode_threshold(encoder)
    }

    /// `sample_threshold(scores, vocab, cutoff)`.
    ///
    /// Both rank filters leave their boundary in `cutoff` as the score that
    /// defined it, so both mask through this one call and neither converts a
    /// weight back into a score on the way.
    fn encode_threshold(&self, encoder: &Encoder) -> Result<(), GpuError> {
        encoder.bind(0, &self.scratch.scores);
        encoder.set_u32(1, self.vocab as u32);
        encoder.bind(2, &self.scratch.cutoff);
        encoder.dispatch("sample_threshold", self.vocab, 1, 1)
    }

    /// `sample_minp(scores, vocab, largest, min_p)`
    fn encode_min_p(&self, encoder: &Encoder) -> Result<(), GpuError> {
        encoder.bind(0, &self.scratch.scores);
        encoder.set_u32(1, self.vocab as u32);
        encoder.bind(2, &self.scratch.largest);
        encoder.set_f32(3, self.params.min_p);
        encoder.dispatch("sample_minp", self.vocab, 1, 1)
    }

    /// `sample_draw(scores, vocab, seed, step)`
    fn encode_draw(&self, encoder: &Encoder, step: u64) -> Result<(), GpuError> {
        encoder.bind(0, &self.scratch.scores);
        encoder.set_u32(1, self.vocab as u32);
        encoder.set_u64(2, self.seed);
        encoder.set_u64(3, step);
        encoder.dispatch("sample_draw", self.vocab, 1, 1)
    }

    /// The coalesced finite-checked argmax + validity reduction.
    ///
    /// `sample_argmax_rows_partial` and `sample_argmax_rows_final` fuse the
    /// argmax and surviving-candidate check into a single coalesced pass,
    /// avoiding the redundant `sample_valid_partial` / `sample_valid_final`
    /// scan over the vocabulary.
    fn encode_argmax(&self, encoder: &Encoder) -> Result<(), GpuError> {
        self.encode_argmax_into(encoder, &self.scratch.chosen, 0, &self.scratch.valid, 0)
    }

    fn encode_row_batch_slot(
        &mut self,
        encoder: &Encoder,
        logits: &Buffer,
        row: usize,
        step: u64,
        slot_byte_offset: usize,
    ) -> Result<(), GpuError> {
        self.encode_penalties_at(encoder, logits, row)?;

        if self.params.is_greedy() {
            return self.encode_argmax_into(
                encoder,
                &self.scratch.chosen_batch,
                slot_byte_offset,
                &self.scratch.valid_batch,
                slot_byte_offset,
            );
        }
        self.encode_temperature(encoder)?;
        if self.params.needs_maximum() {
            self.encode_maximum(encoder)?;
        }
        if self.params.needs_order() {
            if self.params.top_k > 0 {
                self.encode_top_k(encoder)?;
            }
            if self.params.top_p < 1.0 {
                self.encode_top_p(encoder)?;
            }
        }
        if self.params.min_p > 0.0 {
            self.encode_min_p(encoder)?;
        }
        self.encode_draw(encoder, step)?;
        self.encode_argmax_into(
            encoder,
            &self.scratch.chosen_batch,
            slot_byte_offset,
            &self.scratch.valid_batch,
            slot_byte_offset,
        )
    }

    fn encode_argmax_into(
        &self,
        encoder: &Encoder,
        chosen_out: &Buffer,
        chosen_offset: usize,
        valid_out: &Buffer,
        valid_offset: usize,
    ) -> Result<(), GpuError> {
        self.encode_argmax_rows(
            encoder,
            &self.scratch.scores,
            0,
            1,
            false,
            chosen_out,
            chosen_offset,
            valid_out,
            valid_offset,
            1,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_argmax_rows(
        &self,
        encoder: &Encoder,
        scores: &Buffer,
        first_row: usize,
        rows: usize,
        apply_banned: bool,
        chosen_out: &Buffer,
        chosen_offset: usize,
        valid_out: &Buffer,
        valid_offset: usize,
        out_stride_u32: usize,
    ) -> Result<(), GpuError> {
        let byte_offset = first_row * self.vocab * 4;
        if byte_offset > 0 {
            encoder.bind_at(0, scores, byte_offset);
        } else {
            encoder.bind(0, scores);
        }
        encoder.bind(1, &self.scratch.banned);
        encoder.bind(2, &self.scratch.argmax_value_partial);
        encoder.bind(3, &self.scratch.argmax_index_partial);
        encoder.set_u32x4(
            4,
            [
                self.vocab as u32,
                rows as u32,
                SAMPLE_ARGMAX_TILES as u32,
                u32::from(apply_banned),
            ],
        );
        encoder.dispatch_threadgroups(
            "sample_argmax_rows_partial",
            SAMPLE_ARGMAX_TILES,
            rows,
            SAMPLE_ARGMAX_LANES,
        )?;

        encoder.bind(0, &self.scratch.argmax_value_partial);
        encoder.bind(1, &self.scratch.argmax_index_partial);
        encoder.bind_at(2, chosen_out, chosen_offset);
        encoder.bind_at(3, valid_out, valid_offset);
        encoder.set_u32x4(
            4,
            [
                self.vocab as u32,
                rows as u32,
                SAMPLE_ARGMAX_TILES as u32,
                out_stride_u32 as u32,
            ],
        );
        encoder.dispatch("sample_argmax_rows_final", rows, 1, 1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_padded_sort_length_is_a_power_of_two_and_covers_the_vocabulary() {
        for vocab in [1usize, 2, 3, 255, 256, 257, 1024, 248_320] {
            let length = padded(vocab);
            assert!(length >= vocab, "{vocab} must fit in {length}");
            assert!(length.is_power_of_two(), "{length} must be a power of two");
            assert!(
                length >= LANES,
                "{length} must hold at least one block per lane"
            );
        }
    }

    #[test]
    fn greedy_needs_no_order_and_sampling_needs_it() {
        let greedy = Params {
            temperature: 0.0,
            ..Default::default()
        };
        assert!(greedy.is_greedy());
        assert!(!greedy.needs_order());

        let filtered = Params {
            temperature: 0.7,
            ..Default::default()
        };
        assert!(!filtered.needs_order(), "no filter means no sort");

        let by_k = Params {
            top_k: 40,
            ..filtered
        };
        assert!(by_k.needs_order());
        let by_p = Params {
            top_p: 0.9,
            ..filtered
        };
        assert!(by_p.needs_order());
    }

    #[test]
    fn a_window_of_zero_disables_every_penalty() {
        let off = Params {
            suffix_repetition_length: 0,
            ..Default::default()
        };
        assert!(!off.has_penalty());

        let neutral = Params {
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            ..Default::default()
        };
        assert!(!neutral.has_penalty());

        let real = Params {
            repetition_penalty: 1.1,
            ..neutral
        };
        assert!(real.has_penalty());
    }

    #[test]
    fn a_min_p_only_request_still_needs_the_largest_score() {
        // The min-p floor is `largest + ln(min_p)` and the nucleus sums from
        // the largest too, so both read the buffer the maximum reduction
        // writes. A request with no rank filter still needs it, and on the
        // first request of a session that buffer has never been written.
        let min_p_only = Params {
            temperature: 0.7,
            min_p: 0.1,
            ..Default::default()
        };
        assert!(!min_p_only.needs_order(), "no filter means no sort");
        assert!(min_p_only.needs_maximum(), "min_p reads the largest score");

        let order_only = Params {
            top_k: 40,
            ..Default::default()
        };
        assert!(order_only.needs_maximum(), "the nucleus sums from it");

        let plain = Params {
            temperature: 0.7,
            ..Default::default()
        };
        assert!(!plain.needs_order());
        assert!(!plain.needs_maximum(), "nothing reads it");
    }

    #[test]
    fn the_sorted_result_is_not_always_where_the_sort_started() {
        // Nine levels are 45 passes and eighteen are 171. Both are odd, so both
        // leave the result in the second buffer. Eight levels are 36 and end
        // back in the first. A caller that read the first buffer on faith would
        // be right only for some lengths.
        assert_eq!(sort_passes(256), 36);
        assert_eq!(sort_passes(512), 45);
        assert_eq!(sort_passes(262_144), 171);

        for vocab in [1usize, 255, 256, 1024, 248_320] {
            let length = padded(vocab);
            let mut position = PingPong::new();
            let mut run = 2usize;
            let mut passes = 0usize;
            while run <= length {
                let mut stride = run / 2;
                while stride > 0 {
                    position.next_stage();
                    passes += 1;
                    stride /= 2;
                }
                run *= 2;
            }
            assert_eq!(passes, sort_passes(length), "{length} passes");
            // The loop's own count, then the predicate the assertion in
            // `encode_sort` is written with. One predicate, so the assertion
            // and this test cannot come to hold opposite expressions.
            assert_eq!(
                position.result_is_a(),
                sorted_lands_in_a(passes),
                "{length} follows the parity of its {passes} passes"
            );
        }

        // The vocabulary this build ships with pads to 262144, which is one of
        // the odd ones. Naming it here is a record, not a licence to hard-code
        // the buffer: the other lengths above end in the other one.
        assert_eq!(padded(248_320), 262_144);
        assert_eq!(sort_passes(padded(248_320)) % 2, 1);
    }

    #[test]
    fn the_inverted_predicate_is_rejected() {
        // The assertion in `encode_sort` once read the parity the other way
        // round. This is the record of why that is wrong, and it is a separate
        // test so the rejection is not merely implied by the one above.
        //
        // The network starts in `sort_a` and each stage moves the data across,
        // so an even number of passes returns it there and an odd one does
        // not. Both an even and an odd count exist among the padded lengths,
        // so the two forms are not accidentally equal.
        assert!(
            sorted_lands_in_a(0),
            "no stage leaves the data where it began"
        );
        assert!(sorted_lands_in_a(36));
        assert!(!sorted_lands_in_a(45));
        assert!(!sorted_lands_in_a(171));

        // Every padded length the build uses disagrees with the negation, so
        // the old form would have failed on all of them rather than some.
        for vocab in [1usize, 255, 256, 512, 1024, 248_320] {
            let passes = sort_passes(padded(vocab));
            assert_ne!(
                sorted_lands_in_a(passes),
                !sorted_lands_in_a(passes),
                "{vocab} pads to {} and takes {passes} passes",
                padded(vocab)
            );
        }
    }

    #[test]
    fn every_dispatched_kernel_is_named_in_the_kernel_list() {
        // The argmax kernels come from the model's own set; a resident that
        // opens a model with `KERNELS` added compiles all of them.
        for kernel in KERNELS {
            assert!(!kernel.is_empty());
        }
        assert!(KERNELS.contains(&"bitonic_step"));
        assert!(KERNELS.contains(&"sample_nucleus"));
        assert!(KERNELS.contains(&SAMPLE_RADIX_TOPK_PARTIAL_KERNEL));
        assert!(KERNELS.contains(&SAMPLE_RADIX_TOPK_STEP_KERNEL));
        assert!(KERNELS.contains(&SAMPLE_RADIX_TOPP_PARTIAL_KERNEL));
        assert!(KERNELS.contains(&SAMPLE_RADIX_TOPP_STEP_KERNEL));
        for kernel in ARGMAX_KERNELS {
            assert!(!KERNELS.contains(kernel), "{kernel} belongs to the model");
        }
    }

    fn params(window: usize) -> Params {
        Params {
            suffix_repetition_length: window,
            ..Default::default()
        }
    }

    #[test]
    fn one_push_syncs_as_one_delta_and_none_syncs_as_nothing() {
        let mut history = History::new(16);
        assert_eq!(history.take_sync(), Sync::Nothing);

        history.push(7, &params(WHOLE_REQUEST), 16);
        assert_eq!(
            history.take_sync(),
            Sync::Delta {
                added: Some(7),
                removed: None
            }
        );
        assert_eq!(
            history.take_sync(),
            Sync::Nothing,
            "the work is cleared once it has been reported"
        );
    }

    #[test]
    fn a_full_window_reports_the_index_it_dropped() {
        let mut history = History::new(16);
        for token in [1, 2, 3, 4] {
            history.push(token, &params(4), 16);
        }
        let batched = history.take_sync();
        assert!(
            matches!(&batched, Sync::Whole(counts) if counts[1] == 1 && counts[4] == 1),
            "four pushes are a batch, not one delta: {batched:?}"
        );

        history.push(5, &params(4), 16);
        assert_eq!(
            history.take_sync(),
            Sync::Delta {
                added: Some(5),
                removed: Some(1)
            },
            "the window is full, so the oldest entry leaves with this push"
        );
        assert_eq!(history.counts[1], 0, "the dropped token was uncounted");
        assert_eq!(history.counts[5], 1);
    }

    /// The property the block loop depends on. It is checked against a bounded
    /// window as well as an unbounded one, because the bounded case is the one a
    /// tail pop gets wrong: the batch evicts tokens from the front, and nothing
    /// that pops the tail can put those back.
    #[test]
    fn an_undone_block_leaves_the_history_where_it_was() {
        for window in [WHOLE_REQUEST, 3usize, 8] {
            let mut history = History::new(64);
            for token in [3, 9, 9, 27] {
                history.push(token, &params(window), 64);
            }
            let counts = history.counts.clone();
            let entries = history.window.clone();

            history.begin();
            // A block's rows, counted as they were accepted.
            for token in [4, 4, 30, 31, 32, 4, 9] {
                history.push(token, &params(window), 64);
            }
            history.undo();

            assert_eq!(history.counts, counts, "window {window}: counts");
            assert_eq!(history.window, entries, "window {window}: window");
        }
    }

    #[test]
    fn an_undo_puts_back_the_tokens_a_batch_evicted() {
        let mut history = History::new(16);
        for token in [1, 2, 3] {
            history.push(token, &params(3), 16);
        }
        history.begin();

        // Two pushes into a full window: each evicts the front, so `1` and `2`
        // leave the history without ever being the token pushed.
        history.push(4, &params(3), 16);
        history.push(5, &params(3), 16);
        assert_eq!(history.counts[1], 0, "the batch evicted it");
        assert_eq!(history.counts[2], 0);
        assert_eq!(history.window, [3, 4, 5]);

        history.undo();
        assert_eq!(history.window, [1, 2, 3], "the window came back whole");
        assert_eq!(history.counts[1], 1, "and the evicted count with it");
        assert_eq!(history.counts[2], 1);
        assert_eq!(history.counts[4], 0, "the batch's own pushes are gone");
        assert_eq!(history.counts[5], 0);
    }

    /// A count the batch pushed more than once has to come back the same number
    /// of times, or the next block is scored under the wrong penalties.
    #[test]
    fn a_repeated_token_comes_back_exactly_as_often_as_it_went_in() {
        let mut history = History::new(16);
        history.push(5, &params(WHOLE_REQUEST), 16);
        history.push(5, &params(WHOLE_REQUEST), 16);
        history.begin();
        history.push(5, &params(WHOLE_REQUEST), 16);
        history.push(5, &params(WHOLE_REQUEST), 16);
        history.push(6, &params(WHOLE_REQUEST), 16);
        assert_eq!(history.counts[5], 4);
        history.undo();
        assert_eq!(history.counts[5], 2);
        assert_eq!(history.counts[6], 0);
    }

    /// A push that changes nothing is still a push the caller counted, so the
    /// undo must not depend on every one of them having landed.
    #[test]
    fn an_unrecordable_push_does_not_confuse_an_undo() {
        let mut history = History::new(16);
        history.push(4, &params(WHOLE_REQUEST), 16);
        history.begin();
        history.push(99, &params(WHOLE_REQUEST), 16);
        history.push(5, &params(WHOLE_REQUEST), 16);
        history.undo();
        assert_eq!(history.counts[4], 1);
        assert_eq!(history.counts[5], 0);
    }

    #[test]
    fn an_undo_with_repetition_off_is_still_exact() {
        let mut history = History::new(16);
        history.push(4, &params(0), 16);
        history.begin();
        history.push(5, &params(0), 16);
        history.undo();
        assert!(history.counts.iter().all(|count| *count == 0));
    }

    /// A committed batch's pushes stand, and the batch stops recording. A later
    /// ordinary push must not be swept up by an undo of nothing.
    #[test]
    fn a_commit_keeps_the_pushes_and_closes_the_batch() {
        let mut history = History::new(16);
        history.begin();
        history.push(4, &params(WHOLE_REQUEST), 16);
        history.commit();
        history.push(5, &params(WHOLE_REQUEST), 16);
        history.undo();
        assert_eq!(history.counts[4], 1, "the committed push stands");
        assert_eq!(
            history.counts[5], 1,
            "and a push after it was never in a batch"
        );
    }

    /// An undo with nothing open changes nothing. The caller may reach a decision
    /// without ever having opened a batch, and that must not corrupt the mirror.
    #[test]
    fn an_undo_with_no_batch_open_is_a_no_op() {
        let mut history = History::new(16);
        history.push(4, &params(WHOLE_REQUEST), 16);
        history.undo();
        assert_eq!(history.counts[4], 1);
        assert_eq!(history.window, [4]);
    }

    /// The retraction has no delta, so the next sync must be a whole rewrite.
    /// This is the case that would silently corrupt every later row if the mirror
    /// were patched with the two-index kernel instead.
    #[test]
    fn an_undo_forces_the_next_sync_to_rewrite_the_histogram() {
        let mut history = History::new(8);
        history.push(4, &params(WHOLE_REQUEST), 8);
        history.begin();
        history.push(5, &params(WHOLE_REQUEST), 8);
        history.undo();
        assert_eq!(
            history.take_sync(),
            Sync::Whole(vec![0, 0, 0, 0, 1, 0, 0, 0]),
            "the device cannot be told a retraction, so it is told the whole histogram"
        );
    }

    #[test]
    fn a_reset_forgets_the_history_and_the_dirty_mark() {
        let mut history = History::new(16);
        history.push(4, &params(WHOLE_REQUEST), 16);
        history.begin();
        history.push(5, &params(WHOLE_REQUEST), 16);
        history.undo();
        history.reset();
        assert!(history.counts.iter().all(|count| *count == 0));
        assert!(history.window.is_empty());
        assert_eq!(
            history.take_sync(),
            Sync::Nothing,
            "a fresh request needs no rewrite: the device was already zeroed"
        );
    }

    #[test]
    fn batched_row_draws_match_sequential_per_row_draws() {
        let mut kernels = KERNELS.to_vec();
        kernels.extend_from_slice(ARGMAX_KERNELS);
        let Ok(device) = Device::open(&kernels) else {
            return;
        };

        let vocab = 300usize;
        let rows = 8usize;
        let mut logits_host = vec![0.0f32; rows * vocab];
        for r in 0..rows {
            for v in 0..vocab {
                let phase = ((r * 37 + v * 13) % 97) as f32;
                logits_host[r * vocab + v] = (phase * 0.11).sin() * 4.0 + ((v % 7) as f32) * 0.05;
            }
        }
        let logits_bytes: Vec<u8> = logits_host.iter().flat_map(|x| x.to_le_bytes()).collect();
        let logits = device
            .buffer_from_bytes(&logits_bytes)
            .expect("logits upload");

        // 1. Greedy + banned tokens: eligible for single-sync batching and bit-exact.
        let greedy_params = Params {
            temperature: 0.0,
            ..Default::default()
        };
        let banned: BTreeSet<u32> = [3u32, 17, 42].into_iter().collect();
        let mut seq_greedy = Sampler::new(&device, vocab).expect("sampler");
        seq_greedy.reset(greedy_params, &banned, 7).expect("reset");
        let mut batch_greedy = Sampler::new(&device, vocab).expect("sampler");
        batch_greedy
            .reset(greedy_params, &banned, 7)
            .expect("reset");
        assert!(batch_greedy.can_batch_rows());

        let mut expected_greedy = Vec::with_capacity(rows);
        for r in 0..rows {
            let encoder = device.encode().expect("encode");
            seq_greedy
                .encode_row(&encoder, &logits, r, 100 + r as u64)
                .expect("encode_row");
            encoder.finish().expect("finish");
            expected_greedy.push(seq_greedy.chosen().expect("draw"));
        }
        let actual_greedy = batch_greedy
            .draw_rows(&device, &logits, rows, 100)
            .expect("draw_rows");
        assert_eq!(actual_greedy, expected_greedy);

        // 2. Seeded stochastic sampling (temperature + top_k + top_p + min_p) without history
        //    penalties: eligible for single-sync batching and bit-exact per (seed, base_step + r).
        let stochastic_params = Params {
            temperature: 0.75,
            top_k: 24,
            top_p: 0.88,
            min_p: 0.05,
            ..Default::default()
        };
        let mut seq_stoch = Sampler::new(&device, vocab).expect("sampler");
        seq_stoch
            .reset(stochastic_params, &banned, 0xCAFE_BABE)
            .expect("reset");
        let mut batch_stoch = Sampler::new(&device, vocab).expect("sampler");
        batch_stoch
            .reset(stochastic_params, &banned, 0xCAFE_BABE)
            .expect("reset");
        assert!(batch_stoch.can_batch_rows());

        let mut expected_stoch = Vec::with_capacity(rows);
        for r in 0..rows {
            let encoder = device.encode().expect("encode");
            seq_stoch
                .encode_row(&encoder, &logits, r, 40 + r as u64)
                .expect("encode_row");
            encoder.finish().expect("finish");
            expected_stoch.push(seq_stoch.chosen().expect("outcome"));
        }
        let actual_stoch: Vec<u32> = batch_stoch
            .draw_rows_outcomes(&device, &logits, rows, 40)
            .expect("draw_rows_outcomes")
            .into_iter()
            .map(|res| res.expect("row candidate"))
            .collect();
        assert_eq!(actual_stoch, expected_stoch);

        // 3. History-dependent penalties disable batching so sequential per-row feedback runs.
        let penalty_params = Params {
            repetition_penalty: 1.15,
            ..Default::default()
        };
        let mut penalized = Sampler::new(&device, vocab).expect("sampler");
        penalized
            .reset(penalty_params, &BTreeSet::new(), 1)
            .expect("reset");
        assert!(!penalized.can_batch_rows());
    }

    #[test]
    fn batched_greedy_argmax_handles_nan_inf_ties_and_banned_matches_reference() {
        let mut kernels = KERNELS.to_vec();
        kernels.extend_from_slice(ARGMAX_KERNELS);
        let Ok(device) = Device::open(&kernels) else {
            return;
        };

        // Cover multiple tiles and unrolled + tail iterations in `sample_argmax_rows_partial`.
        let vocab = 5_003usize;
        let rows = 8usize;
        let mut logits_host = vec![-2.0f32; rows * vocab];

        // Row 0: clean finite max near the end of vocab.
        logits_host[4_999] = 9.5;
        // Row 1: exact tie across different tiles -> lowest index (311) must win.
        logits_host[vocab + 4_500] = 7.25;
        logits_host[vocab + 311] = 7.25;
        logits_host[vocab + 2_000] = 7.25;
        // Row 2: contains NaN and +INFINITY alongside a finite winner -> finite winner (1234) must win.
        logits_host[2 * vocab + 5] = f32::NAN;
        logits_host[2 * vocab + 77] = f32::INFINITY;
        logits_host[2 * vocab + 1_234] = 3.0;
        // Row 3: all NaN -> NoCandidates.
        for v in 0..vocab {
            logits_host[3 * vocab + v] = f32::NAN;
        }
        // Row 4: all -INFINITY -> NoCandidates.
        for v in 0..vocab {
            logits_host[4 * vocab + v] = f32::NEG_INFINITY;
        }
        // Row 5: all +INFINITY -> NoCandidates.
        for v in 0..vocab {
            logits_host[5 * vocab + v] = f32::INFINITY;
        }
        // Row 6: only one finite very negative value (-1e30) among -INFINITY.
        for v in 0..vocab {
            logits_host[6 * vocab + v] = f32::NEG_INFINITY;
        }
        logits_host[6 * vocab + 4_123] = -1.0e30;
        // Row 7: highest value is token 99 (which will be banned in the second pass).
        logits_host[7 * vocab + 99] = 12.0;
        logits_host[7 * vocab + 2_501] = 11.5;

        let logits_bytes: Vec<u8> = logits_host.iter().flat_map(|x| x.to_le_bytes()).collect();
        let logits = device
            .buffer_from_bytes(&logits_bytes)
            .expect("logits upload");

        let greedy_params = Params {
            temperature: 0.0,
            ..Default::default()
        };
        let zero_counts = vec![0u32; vocab];

        // Pass A: no banned tokens.
        let no_bans = BTreeSet::new();
        let mut sampler = Sampler::new(&device, vocab).expect("sampler");
        sampler.reset(greedy_params, &no_bans, 0).expect("reset");
        let outcomes = sampler
            .draw_rows_outcomes(&device, &logits, rows, 0)
            .expect("draw_rows_outcomes");
        for (r, outcome) in outcomes.iter().enumerate() {
            let expected = reference::sample(&reference::Input {
                logits: &logits_host[r * vocab..(r + 1) * vocab],
                counts: &zero_counts,
                banned: &no_bans,
                params: greedy_params,
                seed: 0,
                step: r as u64,
            });
            match (outcome, expected) {
                (Ok(got), Ok(want)) => assert_eq!(*got, want, "row {r} (no bans)"),
                (Err(GpuError::NoCandidates), Err(reference::ReferenceError::NoCandidates)) => {}
                other => panic!("row {r} (no bans) mismatch: {other:?}"),
            }
        }
        assert_eq!(outcomes[0].as_ref().copied().ok(), Some(4_999));
        assert_eq!(outcomes[1].as_ref().copied().ok(), Some(311));
        assert_eq!(outcomes[2].as_ref().copied().ok(), Some(1_234));
        assert!(matches!(outcomes[3], Err(GpuError::NoCandidates)));
        assert!(matches!(outcomes[4], Err(GpuError::NoCandidates)));
        assert!(matches!(outcomes[5], Err(GpuError::NoCandidates)));
        assert_eq!(outcomes[6].as_ref().copied().ok(), Some(4_123));
        assert_eq!(outcomes[7].as_ref().copied().ok(), Some(99));

        // Pass B: ban token 99 and token 4123 (making row 6 NoCandidates and row 7 pick 2501).
        let banned: BTreeSet<u32> = [99u32, 4_123].into_iter().collect();
        sampler
            .reset(greedy_params, &banned, 0)
            .expect("reset banned");
        let banned_outcomes = sampler
            .draw_rows_outcomes(&device, &logits, rows, 0)
            .expect("draw_rows_outcomes banned");
        assert!(matches!(banned_outcomes[6], Err(GpuError::NoCandidates)));
        assert_eq!(banned_outcomes[7].as_ref().copied().ok(), Some(2_501));

        // Single-row `encode_row` must match `draw_rows_outcomes` on every row.
        for (r, expected) in banned_outcomes.iter().enumerate() {
            let enc = device.encode().expect("encode");
            sampler
                .encode_row(&enc, &logits, r, r as u64)
                .expect("encode_row");
            enc.finish().expect("finish");
            let single = sampler.chosen();
            match (single, expected) {
                (Ok(got), Ok(want)) => assert_eq!(got, *want, "single vs batch row {r}"),
                (Err(GpuError::NoCandidates), Err(GpuError::NoCandidates)) => {}
                other => panic!("single vs batch mismatch row {r}: {other:?}"),
            }
        }
    }

    #[test]
    fn radix_topk_and_topp_edge_cases_match_cpu_reference() {
        let mut kernels = KERNELS.to_vec();
        kernels.extend_from_slice(ARGMAX_KERNELS);
        let Ok(device) = Device::open(&kernels) else {
            return;
        };

        let check_case = |label: &str,
                          logits_host: &[f32],
                          params: Params,
                          banned: &BTreeSet<u32>| {
            let vocab = logits_host.len();
            let logits_bytes: Vec<u8> = logits_host.iter().flat_map(|x| x.to_le_bytes()).collect();
            let logits = device
                .buffer_from_bytes(&logits_bytes)
                .expect("logits upload");
            let mut sampler = Sampler::new(&device, vocab).expect("sampler");
            let zero_counts = vec![0u32; vocab];

            for seed in [1u64, 7, 42, 0xDEAD_BEEF] {
                sampler.reset(params, banned, seed).expect("reset");
                let gpu = sampler.sample(&device, &logits, 3);
                let cpu = reference::sample(&reference::Input {
                    logits: logits_host,
                    counts: &zero_counts,
                    banned,
                    params,
                    seed,
                    step: 3,
                });
                match (gpu, cpu) {
                    (Ok(g), Ok(c)) => assert_eq!(g, c, "{label} seed={seed}"),
                    (Err(GpuError::NoCandidates), Err(reference::ReferenceError::NoCandidates)) => {
                    }
                    other => panic!("{label} seed={seed} mismatch: {other:?}"),
                }
            }
        };

        let no_bans = BTreeSet::new();

        // 1. Underflowing tail under top_k=2 must keep [0.0, -1000.0] and drop -1001.0.
        check_case(
            "underflow_topk_2",
            &[0.0, -1000.0, -1001.0],
            Params {
                temperature: 1.0,
                top_k: 2,
                ..Default::default()
            },
            &no_bans,
        );

        // 2. Underflowing tail under top_p=0.9 keeps only 0.0.
        check_case(
            "underflow_topp_0.9",
            &[0.0, -1000.0, -1001.0],
            Params {
                temperature: 1.0,
                top_p: 0.9,
                ..Default::default()
            },
            &no_bans,
        );

        // 3. Adjacent subnormal float & +0.0 sharing exp()=1.0 under top_p=0.75.
        check_case(
            "shared_weight_subnormal",
            &[0.0, f32::from_bits(1)],
            Params {
                temperature: 1.0,
                top_p: 0.75,
                ..Default::default()
            },
            &no_bans,
        );

        // 4. Signed-zero canonicalization: -0.0 and +0.0 must tie identically.
        check_case(
            "signed_zero_tie",
            &[-0.0, 0.0, -1.0, -2.0],
            Params {
                temperature: 1.0,
                top_k: 1,
                ..Default::default()
            },
            &no_bans,
        );

        // 5. All-tied boundary keeps every tied candidate.
        check_case(
            "all_tied_topp_0.25",
            &[1.0; 16],
            Params {
                temperature: 0.8,
                top_p: 0.25,
                ..Default::default()
            },
            &no_bans,
        );

        // 6. top_k larger than vocab and larger than finite survivors.
        check_case(
            "topk_exceeds_finite",
            &[f32::NEG_INFINITY, 2.5, f32::NAN, -1.5, f32::INFINITY],
            Params {
                temperature: 0.7,
                top_k: 100,
                top_p: 0.95,
                ..Default::default()
            },
            &no_bans,
        );

        // 7. All banned -> NoCandidates under top_k + top_p.
        let all_banned: BTreeSet<u32> = (0..8).collect();
        check_case(
            "all_banned_topk_topp",
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            Params {
                temperature: 0.6,
                top_k: 4,
                top_p: 0.9,
                ..Default::default()
            },
            &all_banned,
        );
    }

    #[test]
    fn radix_sampling_matches_cpu_reference_on_large_production_vocabs() {
        let mut kernels = KERNELS.to_vec();
        kernels.extend_from_slice(ARGMAX_KERNELS);
        let Ok(device) = Device::open(&kernels) else {
            return;
        };

        let no_bans = BTreeSet::new();
        // Exercise both Qwen3.8-27B (248,320) and Inkling-2-Mini (201,024) vocab sizes.
        for vocab in [201_024usize, 248_320usize] {
            let rows = 8usize;
            let mut logits_host = vec![0.0f32; rows * vocab];
            for r in 0..rows {
                for v in 0..vocab {
                    // Deterministic pseudo-realistic logit landscape: low background
                    // plus ~64 active candidates with distinct scores and intentional ties.
                    let h = ((v as u64)
                        .wrapping_mul(0x9E37_79B9)
                        .wrapping_add((r as u64) * 0xBF58_476D))
                        >> 32;
                    let base = -8.0 + ((h & 0xFF) as f32) * 0.025;
                    logits_host[r * vocab + v] = base;
                }
                // Plant sharp top candidates across distant tiles.
                for rank in 0..48usize {
                    let idx = ((rank * 4_999) + r * 313) % vocab;
                    let score = 14.0 - (rank as f32) * 0.17;
                    logits_host[r * vocab + idx] = score;
                }
                // Plant an exact tie at rank 19..21 (top_k=20 boundary).
                let tie_score = logits_host[r * vocab + (((19 * 4_999) + r * 313) % vocab)];
                logits_host[r * vocab + ((r * 17 + 5) % vocab)] = tie_score;
            }
            let logits_bytes: Vec<u8> = logits_host.iter().flat_map(|x| x.to_le_bytes()).collect();
            let logits = device
                .buffer_from_bytes(&logits_bytes)
                .expect("logits upload");
            let zero_counts = vec![0u32; vocab];

            let configs = [
                (
                    "topk_only",
                    Params {
                        temperature: 0.6,
                        top_k: 20,
                        top_p: 1.0,
                        ..Default::default()
                    },
                ),
                (
                    "topp_only",
                    Params {
                        temperature: 0.6,
                        top_k: 0,
                        top_p: 0.95,
                        ..Default::default()
                    },
                ),
                (
                    "topk_and_topp_and_minp",
                    Params {
                        temperature: 0.6,
                        top_k: 20,
                        top_p: 0.95,
                        min_p: 0.02,
                        ..Default::default()
                    },
                ),
            ];

            let mut sampler = Sampler::new(&device, vocab).expect("sampler");
            for (name, params) in configs {
                sampler.reset(params, &no_bans, 0x1234_5678).expect("reset");
                let gpu_outcomes = sampler
                    .draw_rows_outcomes(&device, &logits, rows, 100)
                    .expect("draw_rows_outcomes");
                for (r, outcome) in gpu_outcomes.iter().enumerate() {
                    let expected = reference::sample(&reference::Input {
                        logits: &logits_host[r * vocab..(r + 1) * vocab],
                        counts: &zero_counts,
                        banned: &no_bans,
                        params,
                        seed: 0x1234_5678,
                        step: 100 + r as u64,
                    })
                    .expect("cpu candidate");
                    assert_eq!(
                        outcome.as_ref().copied().expect("gpu candidate"),
                        expected,
                        "vocab={vocab} config={name} row={r}"
                    );
                }
            }
        }
    }

    #[test]
    #[ignore = "hardware microbenchmark comparing radix-select vs legacy bitonic sampling"]
    fn bench_radix_vs_bitonic_sampling() {
        let mut kernels = KERNELS.to_vec();
        kernels.extend_from_slice(ARGMAX_KERNELS);
        let device = Device::open(&kernels).expect("metal device");
        let no_bans = BTreeSet::new();
        let params = Params {
            temperature: 0.6,
            top_k: 20,
            top_p: 0.95,
            ..Default::default()
        };

        for vocab in [201_024usize, 248_320usize] {
            let sorted_len = padded(vocab);
            let rows = 8usize;
            let mut logits_host = vec![0.0f32; rows * vocab];
            for r in 0..rows {
                for v in 0..vocab {
                    logits_host[r * vocab + v] = -8.0 + ((v % 97) as f32) * 0.05;
                }
                for rank in 0..40usize {
                    let idx = ((rank * 4_999) + r * 313) % vocab;
                    logits_host[r * vocab + idx] = 12.0 - (rank as f32) * 0.2;
                }
            }
            let logits_bytes: Vec<u8> = logits_host.iter().flat_map(|x| x.to_le_bytes()).collect();
            let logits = device
                .buffer_from_bytes(&logits_bytes)
                .expect("logits upload");

            let mut sampler = Sampler::new(&device, vocab).expect("sampler");
            sampler.reset(params, &no_bans, 42).expect("reset");

            // Legacy bitonic scratch for apples-to-apples comparison of top_k + top_p cutoffs.
            let sort_a = device.buffer(sorted_len * 4).expect("sort_a");
            let sort_b = device.buffer(sorted_len * 4).expect("sort_b");
            let block_sums = device.buffer(LANES * 4).expect("block_sums");
            let legacy_run = |sampler: &mut Sampler, row_count: usize| -> f64 {
                let mut times = Vec::with_capacity(20);
                for iter in 0..25 {
                    let t0 = std::time::Instant::now();
                    let enc = device.encode().expect("encode");
                    for r in 0..row_count {
                        sampler.encode_penalties_at(&enc, &logits, r).expect("pen");
                        sampler.encode_temperature(&enc).expect("temp");
                        sampler.encode_maximum(&enc).expect("max");
                        // Legacy bitonic top_k + top_p (2 full sorts).
                        for is_top_p in [false, true] {
                            enc.bind(0, &sampler.scratch.scores);
                            enc.bind(1, &sort_a);
                            enc.set_u32(2, vocab as u32);
                            enc.set_u32(3, sorted_len as u32);
                            enc.dispatch("sample_prepare", sorted_len, 1, 1)
                                .expect("prep");
                            let mut pos = PingPong::new();
                            let mut run = 2usize;
                            while run <= sorted_len {
                                let mut stride = run / 2;
                                while stride > 0 {
                                    let (read_a, _) = pos.next_stage();
                                    let (rd, wr) = if read_a {
                                        (&sort_a, &sort_b)
                                    } else {
                                        (&sort_b, &sort_a)
                                    };
                                    enc.bind(0, rd);
                                    enc.bind(1, wr);
                                    enc.set_u32(2, sorted_len as u32);
                                    enc.set_u32(3, run as u32);
                                    enc.set_u32(4, stride as u32);
                                    enc.dispatch("bitonic_step", sorted_len, 1, 1)
                                        .expect("bitonic");
                                    stride /= 2;
                                }
                                run *= 2;
                            }
                            let sorted = if pos.result_is_a() { &sort_a } else { &sort_b };
                            if !is_top_p {
                                enc.bind(0, sorted);
                                enc.bind(1, &sampler.scratch.cutoff);
                                enc.set_u32(2, sorted_len as u32);
                                enc.set_u32(3, 19);
                                enc.dispatch("sample_rank_cutoff", 1, 1, 1).expect("rank");
                            } else {
                                enc.bind(0, sorted);
                                enc.bind(1, &block_sums);
                                enc.bind(2, &sampler.scratch.largest);
                                enc.set_u32x2(3, [sorted_len as u32, LANES as u32]);
                                enc.dispatch("sample_block_sums", LANES, 1, 1)
                                    .expect("bsums");
                                enc.bind(0, sorted);
                                enc.bind(1, &block_sums);
                                enc.bind(2, &sampler.scratch.cutoff);
                                enc.bind(3, &sampler.scratch.largest);
                                enc.set_f32(4, params.top_p);
                                enc.set_u32(5, sorted_len as u32);
                                enc.set_u32(6, LANES as u32);
                                enc.dispatch("sample_nucleus", 1, 1, 1).expect("nuc");
                            }
                            sampler.encode_threshold(&enc).expect("thresh");
                        }
                        sampler.encode_draw(&enc, r as u64).expect("draw");
                        sampler.encode_argmax(&enc).expect("argmax");
                    }
                    enc.finish().expect("finish");
                    if iter >= 5 {
                        times.push(t0.elapsed().as_secs_f64() * 1e3);
                    }
                }
                times.sort_by(|a, b| a.total_cmp(b));
                times[times.len() / 2]
            };

            let radix_run = |sampler: &mut Sampler, row_count: usize| -> f64 {
                let mut times = Vec::with_capacity(20);
                for iter in 0..25 {
                    let t0 = std::time::Instant::now();
                    let _ = sampler
                        .draw_rows_outcomes(&device, &logits, row_count, 0)
                        .expect("radix draw");
                    if iter >= 5 {
                        times.push(t0.elapsed().as_secs_f64() * 1e3);
                    }
                }
                times.sort_by(|a, b| a.total_cmp(b));
                times[times.len() / 2]
            };

            let leg_1 = legacy_run(&mut sampler, 1);
            let rad_1 = radix_run(&mut sampler, 1);
            let leg_8 = legacy_run(&mut sampler, 8);
            let rad_8 = radix_run(&mut sampler, 8);
            eprintln!(
                "BENCH vocab={vocab}: 1-row bitonic={leg_1:.3}ms radix={rad_1:.3}ms ({:.2}x) | 8-row bitonic={leg_8:.3}ms radix={rad_8:.3}ms ({:.2}x)",
                leg_1 / rad_1,
                leg_8 / rad_8
            );
        }
    }
}
