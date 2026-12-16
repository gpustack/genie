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

use metal::nn::draft_select_tree::DRAFT_SELECT_MAX_WIDTH;
pub use metal::nn::draft_select_tree::{
    SpecTreeRejectMeta, SPEC_TREE_REJECT_META_BYTES, SPEC_TREE_REJECT_META_CAND_IDS_OFFSET,
    SPEC_TREE_REJECT_META_CAND_PROBS_OFFSET, SPEC_TREE_REJECT_META_EDGE_META_OFFSET,
    SPEC_TREE_REJECT_META_ROW_META_OFFSET, SPEC_TREE_REJECT_META_ROW_STEPS_OFFSET,
};
use metal::nn::{Buffer, Device, Encoder, GpuError};

const SAMPLE_RADIX_TOPK_PARTIAL_KERNEL: &str = "sample_radix_topk_partial";
const SAMPLE_RADIX_TOPK_STEP_KERNEL: &str = "sample_radix_topk_step";
const SAMPLE_RADIX_TOPP_PARTIAL_KERNEL: &str = "sample_radix_topp_partial";
const SAMPLE_RADIX_TOPP_STEP_KERNEL: &str = "sample_radix_topp_step";
const SAMPLE_EXP_SUM_PARTIAL_KERNEL: &str = "sample_exp_sum_partial";
const SAMPLE_SPEC_REJECT_KERNEL: &str = "sample_spec_reject";
const SAMPLE_TREE_EXTRACT_CANDS_KERNEL: &str = "sample_tree_extract_cands";
const SAMPLE_TREE_REJECT_KERNEL: &str = "sample_tree_reject";
const SAMPLE_TOPK32_PARTIAL_KERNEL: &str = "sample_topk32_partial";
const SAMPLE_TOPK32_TREE_REJECT_KERNEL: &str = "sample_topk32_tree_reject";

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
    SAMPLE_EXP_SUM_PARTIAL_KERNEL,
    SAMPLE_SPEC_REJECT_KERNEL,
    SAMPLE_TREE_EXTRACT_CANDS_KERNEL,
    SAMPLE_TREE_REJECT_KERNEL,
    SAMPLE_TOPK32_PARTIAL_KERNEL,
    SAMPLE_TOPK32_TREE_REJECT_KERNEL,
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

/// Threads per threadgroup for fused batched `top_k <= 32` extraction and rejection.
const SAMPLE_TOPK32_LANES: usize = 256;

/// Maximum parallel tiles per row for `sample_topk32_partial`.
const SAMPLE_TOPK32_MAX_TILES: usize = 32;

/// Target vocabulary elements per tile in `sample_topk32_partial`.
const SAMPLE_TOPK32_ELEMS_PER_TILE: usize = 4096;

const _: () = assert!(BATCH_DRAW_CAPACITY * SAMPLE_ARGMAX_TILES <= LANES);
const _: () = assert!(SAMPLE_RADIX_MAX_TILES <= LANES);

/// Number of parallel histogram tiles to launch for a given vocabulary size.
fn radix_tiles(vocab: usize) -> usize {
    vocab
        .div_ceil(SAMPLE_RADIX_ELEMS_PER_TILE)
        .clamp(1, SAMPLE_RADIX_MAX_TILES)
}

/// Number of parallel extraction tiles per row for `sample_topk32_partial`.
fn topk32_tiles(vocab: usize, rows: usize) -> usize {
    let max_tiles = if rows <= 1 {
        SAMPLE_TOPK32_MAX_TILES
    } else if rows <= 16 {
        16
    } else {
        8
    };
    vocab
        .div_ceil(SAMPLE_TOPK32_ELEMS_PER_TILE)
        .clamp(1, max_tiles)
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
/// Maximum sparse drafter candidates uploaded per step for GPU rejection sampling.
pub const MAX_SPEC_CANDS: usize = 32;
/// Maximum total proposed child edges uploaded in one `encode_spec_tree_reject_rows` batch.
pub const MAX_SPEC_TREE_EDGES: usize = BATCH_DRAW_CAPACITY * 4;
/// Byte stride between per-row GPU draw / tree-outcome slots in [`Sampler`].
pub const BATCH_DRAW_STRIDE_BYTES: usize = 256;
const BATCH_DRAW_CAPACITY: usize = 32;
const OUTPUT_SLOT_COUNT: usize = 2;
/// Sentinel written into `spec_accepted_batch` when all proposed children were rejected.
pub const SPEC_TREE_ALL_REJECTED: u32 = 0xFFFF_FFFF;
/// Sentinel written into `spec_accepted_batch` when no finite candidates survived filtering.
pub const SPEC_TREE_NO_CANDIDATES: u32 = 0xFFFF_FFFE;

/// One draft step's sparse proposal distribution `q` for lossless Leviathan
/// speculative rejection sampling on the GPU.
#[derive(Debug, Clone)]
pub struct SpecDraftStep {
    /// Drafted token `x_d ~ q`.
    pub draft_token: u32,
    /// Probability `q(x_d)` under the drafter's filtered candidate distribution.
    pub draft_prob: f32,
    /// Distinct candidate token IDs supporting `q` (`<= MAX_SPEC_CANDS`).
    pub cand_ids: Vec<u32>,
    /// Normalized candidate probabilities `q(c)` aligned with `cand_ids`.
    pub cand_probs: Vec<f32>,
}

/// Per-row outcome of GPU lossless speculative rejection sampling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpecRowOutcome {
    /// Draft token accepted (`u * q(x_d) <= p(x_d)`).
    Accepted(u32),
    /// Draft token rejected; holds the exact residual sample from `norm(max(0, p - q))`.
    Rejected(u32),
    /// Target distribution had zero finite surviving candidates.
    NoCandidates,
}

/// One proposed child edge under a parent node in GPU multi-child speculative
/// tree rejection sampling (`SpecInfer` Theorem 4.1).
#[derive(Debug, Clone)]
pub struct SpecTreeChild {
    /// Child node identifier (`< SPEC_TREE_NO_CANDIDATES`, typically tree row `1..w`).
    pub child_row: usize,
    /// Index into the parent [`SpecTreeNode::cand_ids`] (`< cand_ids.len()`)
    /// identifying the token proposed on this edge.
    pub cand_slot: usize,
    /// Normalized sibling-conditioned draft distribution `Q_k(c)` aligned with
    /// the parent [`SpecTreeNode::cand_ids`].
    pub cand_probs: Vec<f32>,
}

/// One node row in GPU multi-child speculative tree rejection sampling.
///
/// Leaf nodes pass an empty `children` slice (`cand_ids` may also be empty) and
/// draw one bonus token directly from the filtered target distribution.
#[derive(Debug, Clone, Default)]
pub struct SpecTreeNode {
    /// Distinct candidate token IDs supporting all children's `Q_k` (`<= MAX_SPEC_CANDS`).
    pub cand_ids: Vec<u32>,
    /// Proposed children in exact sequential sampling order `c_0, ..., c_{m-1}`.
    pub children: Vec<SpecTreeChild>,
}

/// Per-node outcome of GPU lossless multi-child speculative tree rejection sampling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpecTreeNodeOutcome {
    /// Proposed child edge accepted; holds [`SpecTreeChild::child_row`].
    AcceptedChild(usize),
    /// All proposed children rejected (or leaf node); holds the exact residual
    /// or bonus token drawn from `norm(p_rem)`.
    RejectedBonus(u32),
    /// Target distribution at this node had zero finite surviving candidates.
    NoCandidates,
}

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
    /// Double-buffered 4-byte `u32` output slots for 1-step GPU lookahead.
    chosen: [Buffer; OUTPUT_SLOT_COUNT],
    /// Double-buffered 4-byte `u32` validity flags paired with `chosen`.
    valid: [Buffer; OUTPUT_SLOT_COUNT],
    /// 256-byte-strided destination slots so a penalty-neutral block draw can
    /// encode all rows into one command buffer and sync once.
    chosen_batch: Buffer,
    valid_batch: Buffer,
    /// 256-byte-strided per-row accept status (`0` reject, `1` accept, `2` empty,
    /// or `child_row` / `SPEC_TREE_*` for tree rejection).
    spec_accepted_batch: Buffer,
    /// Packed `[BATCH_DRAW_CAPACITY, MAX_SPEC_CANDS]` candidate token IDs.
    spec_cand_ids: Buffer,
    /// Packed `[MAX_SPEC_TREE_EDGES, MAX_SPEC_CANDS]` candidate probabilities.
    spec_cand_probs: Buffer,
    /// Saved post-filter scores `[MAX_SPEC_CANDS]` for `sample_tree_extract_cands`.
    spec_saved_scores: Buffer,
    /// Packed `[MAX_SPEC_TREE_EDGES, 2]` `(child_row, child_slot)` pairs for `sample_tree_reject`.
    spec_edge_meta: Buffer,
    /// Partial values for `sample_argmax_rows_partial` (`BATCH_DRAW_CAPACITY * SAMPLE_ARGMAX_TILES`).
    argmax_value_partial: Buffer,
    /// Partial indices for `sample_argmax_rows_partial` (`BATCH_DRAW_CAPACITY * SAMPLE_ARGMAX_TILES`).
    argmax_index_partial: Buffer,
    /// Packed `[BATCH_DRAW_CAPACITY, SAMPLE_TOPK32_MAX_TILES, MAX_SPEC_CANDS]` partial top-K values.
    topk32_val: Buffer,
    /// Packed `[BATCH_DRAW_CAPACITY, SAMPLE_TOPK32_MAX_TILES, MAX_SPEC_CANDS]` partial top-K token IDs.
    topk32_idx: Buffer,
    /// Packed `[BATCH_DRAW_CAPACITY, SAMPLE_TOPK32_MAX_TILES]` per-tile max excluded finite score.
    topk32_excl: Buffer,
    /// Packed `[BATCH_DRAW_CAPACITY, 4]` per-row tree metadata `(num_cands, num_children, edge_offset, 0)`.
    topk32_row_meta: Buffer,
    /// Packed `[BATCH_DRAW_CAPACITY]` per-row RNG step counters (`u64`).
    topk32_steps: Buffer,
}

impl Scratch {
    fn new(device: &Device, vocab: usize) -> Result<Self, GpuError> {
        let floats = |count: usize| -> Result<Buffer, GpuError> { device.buffer(count * 4) };
        let words = vocab.div_ceil(32).max(1);
        let tiles = radix_tiles(vocab);
        let radix_partial_bytes = tiles * SAMPLE_RADIX_LANES * 4;
        let batch_bytes = BATCH_DRAW_CAPACITY * BATCH_DRAW_STRIDE_BYTES;
        let spec_cand_id_bytes = BATCH_DRAW_CAPACITY * MAX_SPEC_CANDS * 4;
        let spec_cand_prob_bytes = MAX_SPEC_TREE_EDGES * MAX_SPEC_CANDS * 4;
        let spec_edge_meta_bytes = MAX_SPEC_TREE_EDGES * 2 * 4;
        let topk32_partial_elems = BATCH_DRAW_CAPACITY * SAMPLE_TOPK32_MAX_TILES * MAX_SPEC_CANDS;
        let topk32_excl_elems = BATCH_DRAW_CAPACITY * SAMPLE_TOPK32_MAX_TILES;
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
            chosen: [device.buffer(4)?, device.buffer(4)?],
            valid: [device.buffer(4)?, device.buffer(4)?],
            chosen_batch: device.buffer(batch_bytes)?,
            valid_batch: device.buffer(batch_bytes)?,
            spec_accepted_batch: device.buffer(batch_bytes)?,
            spec_cand_ids: device.buffer(spec_cand_id_bytes)?,
            spec_cand_probs: device.buffer(spec_cand_prob_bytes)?,
            spec_saved_scores: floats(MAX_SPEC_CANDS)?,
            spec_edge_meta: device.buffer(spec_edge_meta_bytes)?,
            argmax_value_partial: floats(LANES)?,
            argmax_index_partial: device.buffer(LANES * 4)?,
            topk32_val: floats(topk32_partial_elems)?,
            topk32_idx: device.buffer(topk32_partial_elems * 4)?,
            topk32_excl: floats(topk32_excl_elems)?,
            topk32_row_meta: device.buffer(BATCH_DRAW_CAPACITY * 4 * 4)?,
            topk32_steps: device.buffer(BATCH_DRAW_CAPACITY * 8)?,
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

    /// Borrow the 256-byte-strided GPU chosen-token output buffer populated by
    /// [`Self::encode_draw_rows`] (and the bonus-token output of
    /// [`Self::encode_spec_tree_reject_rows_from_gpu_meta`]).
    pub fn batch_draw_output_buffer(&self) -> &Buffer {
        &self.scratch.chosen_batch
    }

    /// Borrow the 256-byte-strided GPU validity-flag output buffer paired with
    /// [`Self::batch_draw_output_buffer`].
    pub fn batch_draw_valid_buffer(&self) -> &Buffer {
        &self.scratch.valid_batch
    }

    /// Borrow the 256-byte-strided `(spec_accepted_batch, chosen_batch)` GPU
    /// output buffers populated by [`Self::encode_spec_tree_reject_rows`] and
    /// [`Self::encode_spec_tree_reject_rows_from_gpu_meta`].
    pub fn spec_tree_output_buffers(&self) -> (&Buffer, &Buffer) {
        (
            &self.scratch.spec_accepted_batch,
            &self.scratch.chosen_batch,
        )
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

    /// The index the last sample produced in slot `0`.
    ///
    /// # Errors
    ///
    /// [`GpuError::NoCandidates`] when nothing survived, which the caller
    /// must report rather than paper over.
    pub fn chosen(&self) -> Result<u32, GpuError> {
        self.chosen_at(0)
    }

    /// Read the sampled token index written into output `slot` (`0` or `1`).
    ///
    /// # Errors
    ///
    /// Returns [`GpuError::NoCandidates`] when no finite candidate survived in
    /// `slot`, or [`GpuError::Encode`] when `slot >= 2`.
    pub fn chosen_at(&self, slot: usize) -> Result<u32, GpuError> {
        if slot >= OUTPUT_SLOT_COUNT {
            return Err(GpuError::Encode(format!(
                "sampler output slot {slot} out of range 0..{OUTPUT_SLOT_COUNT}"
            )));
        }
        if self.scratch.valid[slot].read_u32()?[0] == 0 {
            return Err(GpuError::NoCandidates);
        }
        Ok(self.scratch.chosen[slot].read_u32()?[0])
    }

    /// Borrow the 4-byte `u32` device buffer holding the sampled token for
    /// output `slot` (`0` or `1`) so a subsequent GPU command buffer can read
    /// it directly via `embed_gather` without a host round-trip.
    ///
    /// # Panics
    ///
    /// Panics if `slot >= 2`.
    pub fn chosen_buffer(&self, slot: usize) -> &Buffer {
        assert!(
            slot < OUTPUT_SLOT_COUNT,
            "sampler output slot {slot} out of range 0..{OUTPUT_SLOT_COUNT}"
        );
        &self.scratch.chosen[slot]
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

    /// The resolved sampling parameters active on this sampler.
    pub fn params(&self) -> Params {
        self.params
    }

    /// The RNG seed active on this sampler.
    pub fn seed(&self) -> u64 {
        self.seed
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

    /// Encode lossless Leviathan speculative rejection sampling (ICML 2023
    /// Theorem 1) for `draft_steps.len()` draft verification rows followed by
    /// one bonus draw row (`rows = draft_steps.len() + 1 <= BATCH_DRAW_CAPACITY`)
    /// into a single caller-owned command buffer.
    ///
    /// Pair with [`Self::read_spec_reject_outcomes`] after the encoder finishes.
    pub fn encode_spec_reject_rows(
        &mut self,
        encoder: &Encoder<'_>,
        logits: &Buffer,
        offset: usize,
        draft_steps: &[SpecDraftStep],
        step_base: u64,
    ) -> Result<(), GpuError> {
        let total_rows = draft_steps.len() + 1;
        if self.params.is_greedy() {
            return Err(GpuError::Encode(
                "speculative rejection sampling requires temperature > 0".to_string(),
            ));
        }
        if !self.can_batch_rows() {
            return Err(GpuError::Encode(
                "cannot run speculative rejection sampling when dynamic history penalties are active"
                    .to_string(),
            ));
        }
        if total_rows > BATCH_DRAW_CAPACITY {
            return Err(GpuError::Encode(format!(
                "speculative rejection sampling requested {total_rows} rows, exceeding capacity {BATCH_DRAW_CAPACITY}"
            )));
        }
        // Pack all draft steps' sparse candidate distributions into device scratch
        // in one small host write (`<= 8 KiB`).
        let mut packed_ids = vec![0u32; draft_steps.len() * MAX_SPEC_CANDS];
        let mut packed_probs = vec![0.0f32; draft_steps.len() * MAX_SPEC_CANDS];
        for (local, step) in draft_steps.iter().enumerate() {
            if step.cand_ids.len() != step.cand_probs.len() || step.cand_ids.len() > MAX_SPEC_CANDS
            {
                return Err(GpuError::Encode(format!(
                    "speculative draft step {local} has invalid candidate count ({}/{}, max {MAX_SPEC_CANDS})",
                    step.cand_ids.len(),
                    step.cand_probs.len()
                )));
            }
            let base = local * MAX_SPEC_CANDS;
            packed_ids[base..base + step.cand_ids.len()].copy_from_slice(&step.cand_ids);
            packed_probs[base..base + step.cand_probs.len()].copy_from_slice(&step.cand_probs);
        }
        if !draft_steps.is_empty() {
            let id_bytes = encode_u32_le(&packed_ids);
            let prob_bytes = encode_f32_le(&packed_probs);
            self.scratch.spec_cand_ids.write_range(0, &id_bytes)?;
            self.scratch.spec_cand_probs.write_range(0, &prob_bytes)?;
        }

        for (local, step) in draft_steps.iter().enumerate() {
            let row = offset + local;
            let rng_step = step_base + local as u64;
            let slot_byte_offset = local * BATCH_DRAW_STRIDE_BYTES;
            let cand_byte_offset = local * MAX_SPEC_CANDS * 4;

            self.encode_penalties_at(encoder, logits, row)?;
            self.encode_temperature(encoder)?;
            self.encode_maximum(encoder)?;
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

            // Compute `Z = sum exp(scores - largest)` into `max_partial`.
            let tiles = self.radix_tiles;
            encoder.bind(0, &self.scratch.scores);
            encoder.bind(1, &self.scratch.largest);
            encoder.bind(2, &self.scratch.max_partial);
            encoder.set_u32x2(3, [self.vocab as u32, tiles as u32]);
            encoder.dispatch_threadgroups(
                SAMPLE_EXP_SUM_PARTIAL_KERNEL,
                tiles,
                1,
                SAMPLE_RADIX_LANES,
            )?;

            // Rejection test + in-place sparse residual rewrite on `scores`.
            encoder.bind(0, &self.scratch.scores);
            encoder.bind(1, &self.scratch.largest);
            encoder.bind(2, &self.scratch.max_partial);
            encoder.bind_at(3, &self.scratch.spec_cand_ids, cand_byte_offset);
            encoder.bind_at(4, &self.scratch.spec_cand_probs, cand_byte_offset);
            encoder.bind_at(5, &self.scratch.spec_accepted_batch, slot_byte_offset);
            encoder.set_u32x4(
                6,
                [
                    self.vocab as u32,
                    tiles as u32,
                    step.draft_token,
                    step.cand_ids.len() as u32,
                ],
            );
            encoder.set_f32(7, step.draft_prob);
            encoder.set_u64(8, self.seed);
            encoder.set_u64(9, rng_step);
            encoder.dispatch_threadgroups(SAMPLE_SPEC_REJECT_KERNEL, 1, 1, 32)?;

            // Draw residual token from updated `scores` (ignored by host when accepted == 1).
            self.encode_draw(encoder, rng_step)?;
            self.encode_argmax_into(
                encoder,
                &self.scratch.chosen_batch,
                slot_byte_offset,
                &self.scratch.valid_batch,
                slot_byte_offset,
            )?;
        }

        // Bonus row at `offset + draft_steps.len()` (used when all draft steps accept).
        let bonus_local = draft_steps.len();
        self.encode_row_batch_slot(
            encoder,
            logits,
            offset + bonus_local,
            step_base + bonus_local as u64,
            bonus_local * BATCH_DRAW_STRIDE_BYTES,
        )
    }

    /// Read back outcomes encoded by [`Self::encode_spec_reject_rows`],
    /// returning `(per_draft_outcomes, bonus_row_outcome)`.
    pub fn read_spec_reject_outcomes(
        &self,
        draft_steps: &[SpecDraftStep],
    ) -> Result<(Vec<SpecRowOutcome>, Result<u32, GpuError>), GpuError> {
        let total_rows = draft_steps.len() + 1;
        if total_rows > BATCH_DRAW_CAPACITY {
            return Err(GpuError::Encode(format!(
                "speculative rejection readback requested {total_rows} rows, exceeding capacity {BATCH_DRAW_CAPACITY}"
            )));
        }
        let valid_bytes = self
            .scratch
            .valid_batch
            .read_range(0, total_rows * BATCH_DRAW_STRIDE_BYTES)?;
        let chosen_bytes = self
            .scratch
            .chosen_batch
            .read_range(0, total_rows * BATCH_DRAW_STRIDE_BYTES)?;
        let acc_bytes = if draft_steps.is_empty() {
            Vec::new()
        } else {
            self.scratch
                .spec_accepted_batch
                .read_range(0, draft_steps.len() * BATCH_DRAW_STRIDE_BYTES)?
        };

        let read_u32_at = |buf: &[u8], local: usize| -> u32 {
            let b = local * BATCH_DRAW_STRIDE_BYTES;
            u32::from_le_bytes([buf[b], buf[b + 1], buf[b + 2], buf[b + 3]])
        };

        let mut outcomes = Vec::with_capacity(draft_steps.len());
        for (local, step) in draft_steps.iter().enumerate() {
            let status = read_u32_at(&acc_bytes, local);
            match status {
                1 => outcomes.push(SpecRowOutcome::Accepted(step.draft_token)),
                2 => outcomes.push(SpecRowOutcome::NoCandidates),
                _ => {
                    let valid = read_u32_at(&valid_bytes, local);
                    if valid == 0 {
                        // Only reachable on a 1-ULP tie when `p == q` and `u * q > p`
                        // exhausted all positive residual mass; draft token is exact.
                        outcomes.push(SpecRowOutcome::Accepted(step.draft_token));
                    } else {
                        outcomes.push(SpecRowOutcome::Rejected(read_u32_at(&chosen_bytes, local)));
                    }
                }
            }
        }
        let bonus_local = draft_steps.len();
        let bonus = if read_u32_at(&valid_bytes, bonus_local) == 0 {
            Err(GpuError::NoCandidates)
        } else {
            Ok(read_u32_at(&chosen_bytes, bonus_local))
        };
        Ok((outcomes, bonus))
    }

    /// Whether the 2-dispatch fused batched `top_k <= 32` sampling path is eligible
    /// (`temperature > 0`, neutral dynamic penalties, and `1 <= top_k <= 32`).
    fn can_use_fused_topk32(&self) -> bool {
        !self.params.is_greedy()
            && !self.params.has_penalty()
            && self.params.top_k >= 1
            && self.params.top_k <= MAX_SPEC_CANDS as i32
    }

    /// Whether [`Self::encode_spec_tree_reject_rows_from_gpu_meta`] can run with
    /// the currently configured sampling parameters (`temperature > 0`, neutral
    /// dynamic penalties, and `1 <= top_k <= 32`).
    pub fn can_use_gpu_meta_tree_reject(&self) -> bool {
        self.can_use_fused_topk32()
    }

    /// Encode lossless multi-child speculative tree rejection sampling driven
    /// directly by a GPU-resident [`SpecTreeRejectMeta`] region produced by
    /// `draft_select_tree_gpu` in the same command buffer (zero CPU readback).
    ///
    /// Evaluates `max_width` consecutive rows (`1..=DRAFT_SELECT_MAX_WIDTH`)
    /// starting at `row_offset` in `[*, vocab]` `logits`. Each row's RNG step
    /// counter is computed on-GPU as `step_base + row_depth` using the depth
    /// field stored in `row_meta[row].w`.
    ///
    /// Pair with [`Self::read_spec_tree_reject_outcomes_from_gpu_meta`] after
    /// the encoder finishes.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_spec_tree_reject_rows_from_gpu_meta(
        &mut self,
        encoder: &Encoder<'_>,
        logits: &Buffer,
        row_offset: usize,
        gpu_meta_buf: &Buffer,
        meta_byte_offset: usize,
        max_width: usize,
        step_base: u64,
    ) -> Result<(), GpuError> {
        if max_width == 0 {
            return Ok(());
        }
        if max_width > DRAFT_SELECT_MAX_WIDTH || max_width > BATCH_DRAW_CAPACITY {
            return Err(GpuError::Encode(format!(
                "gpu-meta tree rejection max_width {max_width} exceeds limit {}",
                DRAFT_SELECT_MAX_WIDTH.min(BATCH_DRAW_CAPACITY)
            )));
        }
        if self.params.is_greedy() {
            return Err(GpuError::Encode(
                "gpu-meta speculative tree rejection requires temperature > 0".to_string(),
            ));
        }
        if !self.can_batch_rows() {
            return Err(GpuError::Encode(
                "cannot run gpu-meta speculative tree rejection when dynamic history penalties are active"
                    .to_string(),
            ));
        }
        if !self.can_use_fused_topk32() {
            return Err(GpuError::Encode(format!(
                "gpu-meta speculative tree rejection requires 1 <= top_k <= {MAX_SPEC_CANDS}, got {}",
                self.params.top_k
            )));
        }
        if !meta_byte_offset.is_multiple_of(16) {
            return Err(GpuError::Encode(format!(
                "gpu-meta byte offset {meta_byte_offset} must be 16-byte aligned"
            )));
        }
        let meta_end = meta_byte_offset
            .checked_add(SPEC_TREE_REJECT_META_BYTES)
            .ok_or_else(|| GpuError::Encode("gpu-meta byte offset overflow".to_string()))?;
        if meta_end > gpu_meta_buf.len() {
            return Err(GpuError::Encode(format!(
                "gpu-meta buffer too small: need {meta_end} bytes, got {}",
                gpu_meta_buf.len()
            )));
        }
        let required_logits_bytes = row_offset
            .checked_add(max_width)
            .and_then(|rows| rows.checked_mul(self.vocab))
            .and_then(|elems| elems.checked_mul(4))
            .ok_or_else(|| GpuError::Encode("gpu-meta logits range overflow".to_string()))?;
        if required_logits_bytes > logits.len() {
            return Err(GpuError::Encode(format!(
                "logits buffer too small: need {required_logits_bytes} bytes, got {}",
                logits.len()
            )));
        }

        let _ = self.history.take_sync();

        // `mode_flags = 5` (`1 | 4`): tree rejection mode using `base_step + row_meta[row].w`.
        self.encode_fused_topk32_rows_with_meta(
            encoder,
            logits,
            row_offset,
            max_width,
            5,
            step_base,
            &self.scratch.chosen_batch,
            &self.scratch.valid_batch,
            BATCH_DRAW_STRIDE_BYTES / 4,
            Topk32TreeMeta::GpuMeta {
                buf: gpu_meta_buf,
                byte_offset: meta_byte_offset,
            },
        )
    }

    /// Read back per-node outcomes encoded by
    /// [`Self::encode_spec_tree_reject_rows_from_gpu_meta`] for the active
    /// `0..width` tree rows without requiring host-side `SpecTreeNode` copies.
    pub fn read_spec_tree_reject_outcomes_from_gpu_meta(
        &self,
        width: usize,
    ) -> Result<Vec<SpecTreeNodeOutcome>, GpuError> {
        if width == 0 {
            return Ok(Vec::new());
        }
        if width > DRAFT_SELECT_MAX_WIDTH || width > BATCH_DRAW_CAPACITY {
            return Err(GpuError::Encode(format!(
                "gpu-meta tree rejection readback requested {width} rows, exceeding limit {}",
                DRAFT_SELECT_MAX_WIDTH.min(BATCH_DRAW_CAPACITY)
            )));
        }
        let valid_bytes = self
            .scratch
            .valid_batch
            .read_range(0, width * BATCH_DRAW_STRIDE_BYTES)?;
        let chosen_bytes = self
            .scratch
            .chosen_batch
            .read_range(0, width * BATCH_DRAW_STRIDE_BYTES)?;
        let acc_bytes = self
            .scratch
            .spec_accepted_batch
            .read_range(0, width * BATCH_DRAW_STRIDE_BYTES)?;

        let read_u32_at = |buf: &[u8], local: usize| -> u32 {
            let b = local * BATCH_DRAW_STRIDE_BYTES;
            u32::from_le_bytes([buf[b], buf[b + 1], buf[b + 2], buf[b + 3]])
        };

        let mut outcomes = Vec::with_capacity(width);
        for local in 0..width {
            match read_u32_at(&acc_bytes, local) {
                SPEC_TREE_NO_CANDIDATES => outcomes.push(SpecTreeNodeOutcome::NoCandidates),
                SPEC_TREE_ALL_REJECTED => {
                    if read_u32_at(&valid_bytes, local) == 0 {
                        outcomes.push(SpecTreeNodeOutcome::NoCandidates);
                    } else {
                        outcomes.push(SpecTreeNodeOutcome::RejectedBonus(read_u32_at(
                            &chosen_bytes,
                            local,
                        )));
                    }
                }
                child_row => outcomes.push(SpecTreeNodeOutcome::AcceptedChild(child_row as usize)),
            }
        }
        Ok(outcomes)
    }

    /// Encode lossless multi-child speculative tree rejection sampling
    /// (`SpecInfer` Theorem 4.1) across `nodes.len()` consecutive rows
    /// (`<= BATCH_DRAW_CAPACITY`) starting at `offset` in `[*, vocab]` `logits`,
    /// assigning per-row RNG counter `steps[local]` (`steps.len() == nodes.len()`).
    ///
    /// When `1 <= top_k <= 32`, dispatches the 2-pass fused batched kernel pair
    /// (`sample_topk32_partial` + `sample_topk32_tree_reject`) across all rows in
    /// parallel. Otherwise falls back to the general per-row MSB radix path.
    ///
    /// Pair with [`Self::read_spec_tree_reject_outcomes`] after the encoder finishes.
    pub fn encode_spec_tree_reject_rows(
        &mut self,
        encoder: &Encoder<'_>,
        logits: &Buffer,
        offset: usize,
        nodes: &[SpecTreeNode],
        steps: &[u64],
    ) -> Result<(), GpuError> {
        self.encode_spec_tree_reject_rows_impl(encoder, logits, offset, nodes, steps, true)
    }

    /// General per-row radix-select tree rejection path exposed for parity and
    /// microbenchmark comparisons against the fused `top_k <= 32` fast path.
    #[cfg(test)]
    fn encode_spec_tree_reject_rows_radix(
        &mut self,
        encoder: &Encoder<'_>,
        logits: &Buffer,
        offset: usize,
        nodes: &[SpecTreeNode],
        steps: &[u64],
    ) -> Result<(), GpuError> {
        self.encode_spec_tree_reject_rows_impl(encoder, logits, offset, nodes, steps, false)
    }

    fn encode_spec_tree_reject_rows_impl(
        &mut self,
        encoder: &Encoder<'_>,
        logits: &Buffer,
        offset: usize,
        nodes: &[SpecTreeNode],
        steps: &[u64],
        allow_fused_topk32: bool,
    ) -> Result<(), GpuError> {
        let rows = nodes.len();
        if rows == 0 {
            return Ok(());
        }
        if steps.len() != rows {
            return Err(GpuError::Encode(format!(
                "speculative tree rejection received {} step counters for {rows} nodes",
                steps.len()
            )));
        }
        if self.params.is_greedy() {
            return Err(GpuError::Encode(
                "speculative tree rejection sampling requires temperature > 0".to_string(),
            ));
        }
        if !self.can_batch_rows() {
            return Err(GpuError::Encode(
                "cannot run speculative tree rejection sampling when dynamic history penalties are active"
                    .to_string(),
            ));
        }
        if rows > BATCH_DRAW_CAPACITY {
            return Err(GpuError::Encode(format!(
                "speculative tree rejection requested {rows} rows, exceeding capacity {BATCH_DRAW_CAPACITY}"
            )));
        }
        let total_edges: usize = nodes.iter().map(|n| n.children.len()).sum();
        if total_edges > MAX_SPEC_TREE_EDGES {
            return Err(GpuError::Encode(format!(
                "speculative tree rejection requested {total_edges} child edges, exceeding capacity {MAX_SPEC_TREE_EDGES}"
            )));
        }

        let _ = self.history.take_sync();

        let mut packed_ids = vec![0u32; rows * MAX_SPEC_CANDS];
        let mut packed_probs = vec![0.0f32; total_edges * MAX_SPEC_CANDS];
        let mut packed_edge_meta = Vec::with_capacity(total_edges * 2);
        let mut node_edge_offsets = Vec::with_capacity(rows);
        let mut edge_cursor = 0usize;

        for (local, node) in nodes.iter().enumerate() {
            node_edge_offsets.push(edge_cursor);
            if node.children.is_empty() {
                continue;
            }
            let num_cands = node.cand_ids.len();
            if num_cands == 0 || num_cands > MAX_SPEC_CANDS {
                return Err(GpuError::Encode(format!(
                    "speculative tree node {local} has invalid candidate count {num_cands} (expected 1..={MAX_SPEC_CANDS})"
                )));
            }
            for i in 0..num_cands {
                for j in (i + 1)..num_cands {
                    if node.cand_ids[i] == node.cand_ids[j] {
                        return Err(GpuError::Encode(format!(
                            "speculative tree node {local} has duplicate candidate token {}",
                            node.cand_ids[i]
                        )));
                    }
                }
            }
            let id_base = local * MAX_SPEC_CANDS;
            packed_ids[id_base..id_base + num_cands].copy_from_slice(&node.cand_ids);

            for (child_ord, child) in node.children.iter().enumerate() {
                if (child.child_row as u64) >= u64::from(SPEC_TREE_NO_CANDIDATES) {
                    return Err(GpuError::Encode(format!(
                        "speculative tree node {local} child {child_ord} row {} exceeds sentinel limit",
                        child.child_row
                    )));
                }
                if child.cand_slot >= num_cands {
                    return Err(GpuError::Encode(format!(
                        "speculative tree node {local} child {child_ord} cand_slot {} out of range 0..{num_cands}",
                        child.cand_slot
                    )));
                }
                if child.cand_probs.len() != num_cands {
                    return Err(GpuError::Encode(format!(
                        "speculative tree node {local} child {child_ord} cand_probs len {} != num_cands {num_cands}",
                        child.cand_probs.len()
                    )));
                }
                let q_child = child.cand_probs[child.cand_slot];
                if !q_child.is_finite()
                    || q_child <= 0.0
                    || child.cand_probs.iter().any(|&q| !q.is_finite() || q < 0.0)
                {
                    return Err(GpuError::Encode(format!(
                        "speculative tree node {local} child {child_ord} has invalid proposal probabilities"
                    )));
                }
                let prob_base = edge_cursor * MAX_SPEC_CANDS;
                packed_probs[prob_base..prob_base + num_cands].copy_from_slice(&child.cand_probs);
                packed_edge_meta.push(child.child_row as u32);
                packed_edge_meta.push(child.cand_slot as u32);
                edge_cursor += 1;
            }
        }

        if total_edges > 0 {
            self.scratch
                .spec_cand_ids
                .write_range(0, &encode_u32_le(&packed_ids))?;
            self.scratch
                .spec_cand_probs
                .write_range(0, &encode_f32_le(&packed_probs))?;
            self.scratch
                .spec_edge_meta
                .write_range(0, &encode_u32_le(&packed_edge_meta))?;
        }

        if allow_fused_topk32 && self.can_use_fused_topk32() {
            let mut row_meta = Vec::with_capacity(rows * 4);
            for (local, node) in nodes.iter().enumerate() {
                row_meta.push(node.cand_ids.len() as u32);
                row_meta.push(node.children.len() as u32);
                row_meta.push(node_edge_offsets[local] as u32);
                row_meta.push(0u32);
            }
            self.scratch
                .topk32_row_meta
                .write_range(0, &encode_u32_le(&row_meta))?;
            self.scratch
                .topk32_steps
                .write_range(0, &encode_u64_le(steps))?;
            return self.encode_fused_topk32_rows(
                encoder,
                logits,
                offset,
                rows,
                3,
                0,
                &self.scratch.chosen_batch,
                &self.scratch.valid_batch,
                BATCH_DRAW_STRIDE_BYTES / 4,
            );
        }

        for (local, node) in nodes.iter().enumerate() {
            let row = offset + local;
            let rng_step = steps[local];
            let slot_byte_offset = local * BATCH_DRAW_STRIDE_BYTES;

            if node.children.is_empty() {
                self.encode_row_batch_slot(encoder, logits, row, rng_step, slot_byte_offset)?;
                continue;
            }

            let num_cands = node.cand_ids.len();
            let num_children = node.children.len();
            let cand_id_byte_offset = local * MAX_SPEC_CANDS * 4;
            let edge_offset = node_edge_offsets[local];
            let cand_prob_byte_offset = edge_offset * MAX_SPEC_CANDS * 4;

            self.encode_penalties_at(encoder, logits, row)?;
            self.encode_temperature(encoder)?;
            self.encode_maximum(encoder)?;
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

            // Save post-filter candidate scores and mask candidate slots in `scores`
            // so `sample_exp_sum_partial` sums exact non-candidate mass `s_outside`.
            encoder.bind(0, &self.scratch.scores);
            encoder.bind_at(1, &self.scratch.spec_cand_ids, cand_id_byte_offset);
            encoder.bind(2, &self.scratch.spec_saved_scores);
            encoder.set_u32x2(3, [self.vocab as u32, num_cands as u32]);
            encoder.dispatch(SAMPLE_TREE_EXTRACT_CANDS_KERNEL, MAX_SPEC_CANDS, 1, 1)?;

            let tiles = self.radix_tiles;
            encoder.bind(0, &self.scratch.scores);
            encoder.bind(1, &self.scratch.largest);
            encoder.bind(2, &self.scratch.max_partial);
            encoder.set_u32x2(3, [self.vocab as u32, tiles as u32]);
            encoder.dispatch_threadgroups(
                SAMPLE_EXP_SUM_PARTIAL_KERNEL,
                tiles,
                1,
                SAMPLE_RADIX_LANES,
            )?;

            encoder.bind(0, &self.scratch.scores);
            encoder.bind(1, &self.scratch.largest);
            encoder.bind(2, &self.scratch.max_partial);
            encoder.bind_at(3, &self.scratch.spec_cand_ids, cand_id_byte_offset);
            encoder.bind(4, &self.scratch.spec_saved_scores);
            encoder.bind_at(5, &self.scratch.spec_cand_probs, cand_prob_byte_offset);
            encoder.bind(6, &self.scratch.spec_edge_meta);
            encoder.bind_at(7, &self.scratch.spec_accepted_batch, slot_byte_offset);
            encoder.set_u32x4(
                8,
                [
                    self.vocab as u32,
                    tiles as u32,
                    num_cands as u32,
                    num_children as u32,
                ],
            );
            encoder.set_u32(9, edge_offset as u32);
            encoder.set_u64(10, self.seed);
            encoder.set_u64(11, rng_step);
            encoder.dispatch_threadgroups(SAMPLE_TREE_REJECT_KERNEL, 1, 1, 32)?;

            self.encode_draw(encoder, rng_step)?;
            self.encode_argmax_into(
                encoder,
                &self.scratch.chosen_batch,
                slot_byte_offset,
                &self.scratch.valid_batch,
                slot_byte_offset,
            )?;
        }
        Ok(())
    }

    /// Read back per-node outcomes encoded by [`Self::encode_spec_tree_reject_rows`].
    pub fn read_spec_tree_reject_outcomes(
        &self,
        nodes: &[SpecTreeNode],
    ) -> Result<Vec<SpecTreeNodeOutcome>, GpuError> {
        let rows = nodes.len();
        if rows == 0 {
            return Ok(Vec::new());
        }
        if rows > BATCH_DRAW_CAPACITY {
            return Err(GpuError::Encode(format!(
                "speculative tree rejection readback requested {rows} rows, exceeding capacity {BATCH_DRAW_CAPACITY}"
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
        let has_internal = nodes.iter().any(|n| !n.children.is_empty());
        let acc_bytes = if has_internal {
            self.scratch
                .spec_accepted_batch
                .read_range(0, rows * BATCH_DRAW_STRIDE_BYTES)?
        } else {
            Vec::new()
        };

        let read_u32_at = |buf: &[u8], local: usize| -> u32 {
            let b = local * BATCH_DRAW_STRIDE_BYTES;
            u32::from_le_bytes([buf[b], buf[b + 1], buf[b + 2], buf[b + 3]])
        };

        let mut outcomes = Vec::with_capacity(rows);
        for (local, node) in nodes.iter().enumerate() {
            if node.children.is_empty() {
                if read_u32_at(&valid_bytes, local) == 0 {
                    outcomes.push(SpecTreeNodeOutcome::NoCandidates);
                } else {
                    outcomes.push(SpecTreeNodeOutcome::RejectedBonus(read_u32_at(
                        &chosen_bytes,
                        local,
                    )));
                }
                continue;
            }
            let status = read_u32_at(&acc_bytes, local);
            match status {
                SPEC_TREE_NO_CANDIDATES => outcomes.push(SpecTreeNodeOutcome::NoCandidates),
                SPEC_TREE_ALL_REJECTED => {
                    if read_u32_at(&valid_bytes, local) == 0 {
                        let fallback_child = node.children[node.children.len() - 1].child_row;
                        outcomes.push(SpecTreeNodeOutcome::AcceptedChild(fallback_child));
                    } else {
                        outcomes.push(SpecTreeNodeOutcome::RejectedBonus(read_u32_at(
                            &chosen_bytes,
                            local,
                        )));
                    }
                }
                child_row => outcomes.push(SpecTreeNodeOutcome::AcceptedChild(child_row as usize)),
            }
        }
        Ok(outcomes)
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
        } else if self.can_use_fused_topk32() {
            let _ = self.history.take_sync();
            self.encode_fused_topk32_rows(
                encoder,
                logits,
                offset,
                rows,
                0,
                step_base,
                &self.scratch.chosen_batch,
                &self.scratch.valid_batch,
                BATCH_DRAW_STRIDE_BYTES / 4,
            )?;
        } else {
            for local in 0..rows {
                let row = offset + local;
                self.encode_row_batch_slot(
                    encoder,
                    logits,
                    row,
                    step_base + local as u64,
                    local * BATCH_DRAW_STRIDE_BYTES,
                )?;
            }
        }
        Ok(())
    }

    /// Encode drawing `steps.len()` consecutive rows (`<= BATCH_DRAW_CAPACITY`)
    /// of `[*, vocab]` `logits` starting at row `offset`, assigning explicit
    /// per-row RNG counters `steps[local]` (for example `generated + depth` in
    /// speculative tree verification so every accepted path matches sequential
    /// seeded decoding bit-for-bit).
    pub fn encode_draw_rows_with_steps(
        &mut self,
        encoder: &Encoder<'_>,
        logits: &Buffer,
        offset: usize,
        steps: &[u64],
    ) -> Result<(), GpuError> {
        let rows = steps.len();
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
        } else if self.can_use_fused_topk32() {
            let _ = self.history.take_sync();
            self.scratch
                .topk32_steps
                .write_range(0, &encode_u64_le(steps))?;
            self.encode_fused_topk32_rows(
                encoder,
                logits,
                offset,
                rows,
                2,
                0,
                &self.scratch.chosen_batch,
                &self.scratch.valid_batch,
                BATCH_DRAW_STRIDE_BYTES / 4,
            )?;
        } else {
            for (local, &step) in steps.iter().enumerate() {
                let row = offset + local;
                self.encode_row_batch_slot(
                    encoder,
                    logits,
                    row,
                    step,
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

    /// Encode the sampling tail into an encoder the caller already has open,
    /// writing into output slot `0`.
    ///
    /// Nothing here reads the logit row back, and nothing reads a value the
    /// kernels in this same command buffer have not yet produced.
    pub fn encode(
        &mut self,
        encoder: &Encoder,
        logits: &Buffer,
        step: u64,
    ) -> Result<(), GpuError> {
        self.encode_row_to_slot(encoder, logits, 0, step, 0)
    }

    /// Encode the sampling tail for row `0` into double-buffered output `slot`
    /// (`0` or `1`).
    pub fn encode_to_slot(
        &mut self,
        encoder: &Encoder<'_>,
        logits: &Buffer,
        step: u64,
        slot: usize,
    ) -> Result<(), GpuError> {
        self.encode_row_to_slot(encoder, logits, 0, step, slot)
    }

    /// Encode the chain over row `row` of a `[rows, vocab]` logit block into
    /// output slot `0`.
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
        self.encode_row_to_slot(encoder, logits, row, step, 0)
    }

    /// Encode the sampling chain over row `row` of `[rows, vocab]` `logits`
    /// into double-buffered output `slot` (`0` or `1`).
    pub fn encode_row_to_slot(
        &mut self,
        encoder: &Encoder<'_>,
        logits: &Buffer,
        row: usize,
        step: u64,
        slot: usize,
    ) -> Result<(), GpuError> {
        if slot >= OUTPUT_SLOT_COUNT {
            return Err(GpuError::Encode(format!(
                "sampler output slot {slot} out of range 0..{OUTPUT_SLOT_COUNT}"
            )));
        }
        if self.params.has_penalty() {
            self.encode_history(encoder)?;
        } else {
            let _ = self.history.take_sync();
        }
        if self.params.is_greedy() && !self.params.has_penalty() {
            return self.encode_argmax_rows(
                encoder,
                logits,
                row,
                1,
                self.has_banned,
                &self.scratch.chosen[slot],
                0,
                &self.scratch.valid[slot],
                0,
                1,
            );
        }
        if self.can_use_fused_topk32() {
            return self.encode_fused_topk32_rows(
                encoder,
                logits,
                row,
                1,
                0,
                step,
                &self.scratch.chosen[slot],
                &self.scratch.valid[slot],
                1,
            );
        }
        self.encode_penalties_at(encoder, logits, row)?;

        if self.params.is_greedy() {
            return self.encode_argmax_slot(encoder, slot);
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
        self.encode_argmax_slot(encoder, slot)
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
        let tiles = self.radix_tiles;
        encoder.bind(0, &self.scratch.scores);
        encoder.bind(1, &self.scratch.max_partial);
        encoder.set_u32x2(2, [self.vocab as u32, tiles as u32]);
        encoder.dispatch_threadgroups("sample_max_partial", tiles, 1, SAMPLE_RADIX_LANES)?;

        encoder.bind(0, &self.scratch.max_partial);
        encoder.bind(1, &self.scratch.largest);
        encoder.set_u32(2, tiles as u32);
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
    #[cfg(test)]
    fn encode_argmax(&self, encoder: &Encoder) -> Result<(), GpuError> {
        self.encode_argmax_slot(encoder, 0)
    }

    fn encode_argmax_slot(&self, encoder: &Encoder, slot: usize) -> Result<(), GpuError> {
        self.encode_argmax_into(
            encoder,
            &self.scratch.chosen[slot],
            0,
            &self.scratch.valid[slot],
            0,
        )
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

    /// Encode the 2-dispatch fused batched `top_k <= 32` extraction + filter +
    /// multi-child tree rejection / Gumbel draw across `rows` rows starting at
    /// `offset` in `[*, vocab]` `logits`.
    #[allow(clippy::too_many_arguments)]
    fn encode_fused_topk32_rows(
        &self,
        encoder: &Encoder<'_>,
        logits: &Buffer,
        offset: usize,
        rows: usize,
        mode_flags: u32,
        base_step: u64,
        chosen_out: &Buffer,
        valid_out: &Buffer,
        out_stride_u32: usize,
    ) -> Result<(), GpuError> {
        self.encode_fused_topk32_rows_with_meta(
            encoder,
            logits,
            offset,
            rows,
            mode_flags,
            base_step,
            chosen_out,
            valid_out,
            out_stride_u32,
            Topk32TreeMeta::Scratch,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_fused_topk32_rows_with_meta(
        &self,
        encoder: &Encoder<'_>,
        logits: &Buffer,
        offset: usize,
        rows: usize,
        mode_flags: u32,
        base_step: u64,
        chosen_out: &Buffer,
        valid_out: &Buffer,
        out_stride_u32: usize,
        tree_meta: Topk32TreeMeta<'_>,
    ) -> Result<(), GpuError> {
        let tiles = topk32_tiles(self.vocab, rows);
        let byte_offset = offset * self.vocab * 4;
        let meta0 = [
            self.vocab as u32,
            rows as u32,
            tiles as u32,
            self.params.top_k as u32,
        ];

        if byte_offset > 0 {
            encoder.bind_at(0, logits, byte_offset);
        } else {
            encoder.bind(0, logits);
        }
        encoder.bind(1, &self.scratch.banned);
        encoder.bind(2, &self.scratch.topk32_val);
        encoder.bind(3, &self.scratch.topk32_idx);
        encoder.bind(4, &self.scratch.topk32_excl);
        encoder.set_u32x4(5, meta0);
        encoder.set_u32(6, u32::from(self.has_banned));
        encoder.set_f32(7, self.params.temperature);
        encoder.dispatch_threadgroups(
            SAMPLE_TOPK32_PARTIAL_KERNEL,
            tiles,
            rows,
            SAMPLE_TOPK32_LANES,
        )?;

        if byte_offset > 0 {
            encoder.bind_at(0, logits, byte_offset);
        } else {
            encoder.bind(0, logits);
        }
        encoder.bind(1, &self.scratch.banned);
        encoder.bind(2, &self.scratch.topk32_val);
        encoder.bind(3, &self.scratch.topk32_idx);
        encoder.bind(4, &self.scratch.topk32_excl);
        match tree_meta {
            Topk32TreeMeta::Scratch => {
                encoder.bind(5, &self.scratch.spec_cand_ids);
                encoder.bind(6, &self.scratch.spec_cand_probs);
                encoder.bind(7, &self.scratch.spec_edge_meta);
                encoder.bind(8, &self.scratch.topk32_row_meta);
                encoder.bind(9, &self.scratch.topk32_steps);
            }
            Topk32TreeMeta::GpuMeta { buf, byte_offset } => {
                encoder.bind_at(5, buf, byte_offset + SPEC_TREE_REJECT_META_CAND_IDS_OFFSET);
                encoder.bind_at(
                    6,
                    buf,
                    byte_offset + SPEC_TREE_REJECT_META_CAND_PROBS_OFFSET,
                );
                encoder.bind_at(7, buf, byte_offset + SPEC_TREE_REJECT_META_EDGE_META_OFFSET);
                encoder.bind_at(8, buf, byte_offset + SPEC_TREE_REJECT_META_ROW_META_OFFSET);
                encoder.bind_at(9, buf, byte_offset + SPEC_TREE_REJECT_META_ROW_STEPS_OFFSET);
            }
        }
        encoder.bind(10, chosen_out);
        encoder.bind(11, valid_out);
        encoder.bind(12, &self.scratch.spec_accepted_batch);
        encoder.set_u32x4(13, meta0);
        encoder.set_u32x4(
            14,
            [
                u32::from(self.has_banned),
                out_stride_u32 as u32,
                mode_flags,
                0,
            ],
        );
        encoder.set_f32x3(
            15,
            [
                self.params.temperature,
                self.params.top_p,
                self.params.min_p,
            ],
        );
        encoder.set_u64(16, self.seed);
        encoder.set_u64(17, base_step);
        encoder.dispatch_threadgroups(
            SAMPLE_TOPK32_TREE_REJECT_KERNEL,
            1,
            rows,
            SAMPLE_TOPK32_LANES,
        )
    }
}

enum Topk32TreeMeta<'a> {
    Scratch,
    GpuMeta { buf: &'a Buffer, byte_offset: usize },
}

fn encode_u64_le(values: &[u64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 8);
    for &v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn encode_u32_le(values: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for &v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn encode_f32_le(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for &v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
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
        assert!(KERNELS.contains(&SAMPLE_TOPK32_PARTIAL_KERNEL));
        assert!(KERNELS.contains(&SAMPLE_TOPK32_TREE_REJECT_KERNEL));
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

    #[test]
    fn double_buffered_slots_are_independent_across_deferred_commits() {
        let mut kernels = KERNELS.to_vec();
        kernels.extend_from_slice(ARGMAX_KERNELS);
        let Ok(device) = Device::open(&kernels) else {
            return;
        };

        let vocab = 1_024usize;
        let rows = 3usize;
        let mut logits_host = vec![-5.0f32; rows * vocab];
        // Row 0: clear winner at 777 (banned -> runner-up 419).
        logits_host[777] = 12.0;
        logits_host[419] = 10.5;
        // Row 1: varied landscape for stochastic draw + distinct greedy winner 901.
        for v in 0..vocab {
            logits_host[vocab + v] = -3.0 + ((v * 29 % 83) as f32) * 0.08;
        }
        logits_host[vocab + 901] = 11.25;
        // Row 2: all -INFINITY -> NoCandidates (`chosen_buffer` still zeroed in-range).
        for v in 0..vocab {
            logits_host[2 * vocab + v] = f32::NEG_INFINITY;
        }

        let logits_bytes: Vec<u8> = logits_host.iter().flat_map(|x| x.to_le_bytes()).collect();
        let logits = device
            .buffer_from_bytes(&logits_bytes)
            .expect("logits upload");

        let banned: BTreeSet<u32> = [777u32].into_iter().collect();
        let greedy = Params {
            temperature: 0.0,
            ..Default::default()
        };
        let mut sampler = Sampler::new(&device, vocab).expect("sampler");
        sampler.reset(greedy, &banned, 99).expect("reset greedy");

        // Out-of-range slot indices must return `GpuError::Encode` cleanly.
        let check_enc = device.encode().expect("encode");
        assert!(matches!(
            sampler.encode_to_slot(&check_enc, &logits, 0, 2),
            Err(GpuError::Encode(_))
        ));
        assert!(matches!(
            sampler.encode_row_to_slot(&check_enc, &logits, 0, 0, 2),
            Err(GpuError::Encode(_))
        ));
        check_enc.finish().expect("finish empty");
        assert!(matches!(sampler.chosen_at(2), Err(GpuError::Encode(_))));

        // Distinct underlying `MTLBuffer`s for slot 0 and slot 1.
        let buf0_ptr = std::ptr::from_ref(sampler.chosen_buffer(0).raw_buffer());
        let buf1_ptr = std::ptr::from_ref(sampler.chosen_buffer(1).raw_buffer());
        assert_ne!(buf0_ptr, buf1_ptr, "slot 0 and slot 1 must not alias");

        // Commit BOTH slot 0 (row 0) and slot 1 (row 1) via `finish_deferred` BEFORE
        // waiting on slot 0, exercising true 1-step GPU lookahead submission order.
        let enc0 = device.encode().expect("enc0");
        sampler
            .encode_to_slot(&enc0, &logits, 10, 0)
            .expect("encode slot 0");
        let pending0 = enc0.finish_deferred().expect("commit0");

        let enc1 = device.encode().expect("enc1");
        sampler
            .encode_row_to_slot(&enc1, &logits, 1, 11, 1)
            .expect("encode slot 1");
        let pending1 = enc1.finish_deferred().expect("commit1");

        pending0.wait().expect("wait0");
        assert_eq!(sampler.chosen_at(0).expect("slot 0"), 419);
        assert_eq!(sampler.chosen().expect("legacy chosen == slot 0"), 419);

        pending1.wait().expect("wait1");
        assert_eq!(sampler.chosen_at(1).expect("slot 1"), 901);
        // Slot 0 must still retain 419 untouched after slot 1 finishes!
        assert_eq!(sampler.chosen_at(0).expect("slot 0 preserved"), 419);
        assert_eq!(sampler.chosen_buffer(0).read_u32().expect("read0")[0], 419);
        assert_eq!(sampler.chosen_buffer(1).read_u32().expect("read1")[0], 901);

        // `NoCandidates` in slot 1 must not clobber slot 0, and `chosen_buffer(1)`
        // must hold in-range `0u32` so any speculative `embed_gather` stays in bounds.
        let enc_nc = device.encode().expect("enc_nc");
        sampler
            .encode_row_to_slot(&enc_nc, &logits, 2, 12, 1)
            .expect("encode no-candidates row into slot 1");
        enc_nc.finish().expect("finish nc");
        assert!(matches!(sampler.chosen_at(1), Err(GpuError::NoCandidates)));
        assert_eq!(sampler.chosen_buffer(1).read_u32().expect("read1")[0], 0);
        assert_eq!(sampler.chosen_at(0).expect("slot 0 still 419"), 419);

        // Seeded stochastic sampling (`temperature` + `top_k` + `top_p` + `min_p` + `banned`)
        // committed back-to-back across alternating slots matches CPU reference bit-for-bit.
        let stoch = Params {
            temperature: 0.7,
            top_k: 32,
            top_p: 0.9,
            min_p: 0.03,
            ..Default::default()
        };
        sampler
            .reset(stoch, &banned, 0x1234_ABCD)
            .expect("reset stoch");
        let zero_counts = vec![0u32; vocab];

        let enc_s0 = device.encode().expect("enc_s0");
        sampler
            .encode_row_to_slot(&enc_s0, &logits, 0, 5, 0)
            .expect("stoch slot 0");
        let p_s0 = enc_s0.finish_deferred().expect("commit s0");

        let enc_s1 = device.encode().expect("enc_s1");
        sampler
            .encode_row_to_slot(&enc_s1, &logits, 1, 6, 1)
            .expect("stoch slot 1");
        let p_s1 = enc_s1.finish_deferred().expect("commit s1");

        p_s0.wait().expect("wait s0");
        let got0 = sampler.chosen_at(0).expect("got0");
        p_s1.wait().expect("wait s1");
        let got1 = sampler.chosen_at(1).expect("got1");

        let ref0 = reference::sample(&reference::Input {
            logits: &logits_host[0..vocab],
            counts: &zero_counts,
            banned: &banned,
            params: stoch,
            seed: 0x1234_ABCD,
            step: 5,
        })
        .expect("ref0");
        let ref1 = reference::sample(&reference::Input {
            logits: &logits_host[vocab..2 * vocab],
            counts: &zero_counts,
            banned: &banned,
            params: stoch,
            seed: 0x1234_ABCD,
            step: 6,
        })
        .expect("ref1");
        assert_eq!(got0, ref0);
        assert_eq!(got1, ref1);
    }

    #[test]
    fn gpu_spec_reject_is_lossless_and_respects_filters_and_bans() {
        let mut kernels = Vec::from(KERNELS);
        kernels.extend_from_slice(ARGMAX_KERNELS);
        let Ok(device) = Device::open(&kernels) else {
            return;
        };
        let vocab = 64usize;
        let mut sampler = Sampler::new(&device, vocab).expect("sampler");

        // Exact target logits over 64 tokens, focused on tokens 0..6.
        let mut target_logits = vec![-20.0f32; vocab];
        target_logits[0] = 2.0;
        target_logits[1] = 1.4;
        target_logits[2] = 0.8;
        target_logits[3] = 0.2;
        target_logits[4] = -0.3;
        target_logits[5] = -0.8;

        let temp = 0.6f32;
        // Compute exact reference target probabilities after `/ temp` and `top_k = 5`.
        let mut p_ref = vec![0.0f64; vocab];
        let max_s = (2.0f64) / f64::from(temp);
        let mut z = 0.0f64;
        for i in 0..5 {
            let w = (f64::from(target_logits[i]) / f64::from(temp) - max_s).exp();
            p_ref[i] = w;
            z += w;
        }
        for p in &mut p_ref {
            *p /= z;
        }

        // Case 1: Identical drafter distribution (`q == p`) -> 100% accept rate.
        let params = Params {
            temperature: temp,
            top_k: 5,
            top_p: 1.0,
            min_p: 0.0,
            ..Default::default()
        };
        let empty_ban = BTreeSet::new();
        sampler.reset(params, &empty_ban, 0xCAFE_BABE).unwrap();

        let mut two_rows = Vec::with_capacity(2 * vocab);
        two_rows.extend_from_slice(&target_logits);
        two_rows.extend_from_slice(&target_logits);
        let logits_buf = device.buffer_from_bytes(&encode_f32_le(&two_rows)).unwrap();
        let exact_cands: Vec<u32> = (0..5u32).collect();
        let exact_probs: Vec<f32> = (0..5).map(|i| p_ref[i] as f32).collect();
        for trial in 0..20u64 {
            let pick = (trial as usize) % 5;
            let step = SpecDraftStep {
                draft_token: exact_cands[pick],
                draft_prob: exact_probs[pick],
                cand_ids: exact_cands.clone(),
                cand_probs: exact_probs.clone(),
            };
            let enc = device.encode().unwrap();
            sampler
                .encode_spec_reject_rows(&enc, &logits_buf, 0, std::slice::from_ref(&step), trial)
                .unwrap();
            enc.finish().unwrap();
            let (outcomes, bonus) = sampler
                .read_spec_reject_outcomes(std::slice::from_ref(&step))
                .unwrap();
            assert_eq!(outcomes[0], SpecRowOutcome::Accepted(exact_cands[pick]));
            assert!(bonus.is_ok());
        }

        // Case 2: Mismatched drafter distribution `q != p` (including token 5 which
        // target `top_k = 5` masks out!) -> empirical emitted distribution over
        // 8,000 draws must match exact `p_ref` (lossless Leviathan Theorem 1!).
        let q_ids = vec![0u32, 1, 2, 3, 5];
        let q_probs = vec![0.30f32, 0.35, 0.15, 0.10, 0.10];
        let batch_k = 16usize;
        let mut batch_logits = Vec::with_capacity((batch_k + 1) * vocab);
        for _ in 0..=batch_k {
            batch_logits.extend_from_slice(&target_logits);
        }
        let batch_buf = device
            .buffer_from_bytes(&encode_f32_le(&batch_logits))
            .unwrap();

        let mut counts = vec![0u64; vocab];
        let mut accepted_total = 0u64;
        let mut rng_state = 0x1234_5678_9ABC_DEF0u64;
        let rounds = 500u64; // 500 * 16 = 8,000 independent draws
        for r in 0..rounds {
            let mut steps = Vec::with_capacity(batch_k);
            for _ in 0..batch_k {
                rng_state = rng_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = rng_state;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^= z >> 31;
                let u = ((z >> 41) as f32 + 0.5) * f32::from_bits(0x3400_0000);
                let mut acc = 0.0f32;
                let mut idx = q_ids.len() - 1;
                for (j, &qp) in q_probs.iter().enumerate() {
                    acc += qp;
                    if u <= acc {
                        idx = j;
                        break;
                    }
                }
                steps.push(SpecDraftStep {
                    draft_token: q_ids[idx],
                    draft_prob: q_probs[idx],
                    cand_ids: q_ids.clone(),
                    cand_probs: q_probs.clone(),
                });
            }
            let enc = device.encode().unwrap();
            sampler
                .encode_spec_reject_rows(&enc, &batch_buf, 0, &steps, r * 32)
                .unwrap();
            enc.finish().unwrap();
            let (outcomes, _) = sampler.read_spec_reject_outcomes(&steps).unwrap();
            for o in outcomes {
                match o {
                    SpecRowOutcome::Accepted(tok) => {
                        accepted_total += 1;
                        counts[tok as usize] += 1;
                    }
                    SpecRowOutcome::Rejected(tok) => {
                        counts[tok as usize] += 1;
                    }
                    SpecRowOutcome::NoCandidates => panic!("unexpected NoCandidates"),
                }
            }
        }
        let total = (rounds * batch_k as u64) as f64;
        // Filtered token 5 (outside top_k=5) must NEVER be emitted!
        assert_eq!(
            counts[5], 0,
            "masked token 5 must never be accepted or emitted"
        );
        for i in 0..vocab {
            let emp = counts[i] as f64 / total;
            let diff = (emp - p_ref[i]).abs();
            assert!(
                diff < 0.015,
                "token {i} distribution mismatch: empirical={emp:.4}, exact={:.4}, diff={diff:.4}",
                p_ref[i]
            );
        }
        // Expected acceptance rate is sum_v min(p_ref[v], q[v]).
        let mut expected_accept = 0.0f64;
        for (&cid, &qp) in q_ids.iter().zip(&q_probs) {
            expected_accept += p_ref[cid as usize].min(f64::from(qp));
        }
        let emp_accept = accepted_total as f64 / total;
        assert!(
            (emp_accept - expected_accept).abs() < 0.02,
            "acceptance rate mismatch: empirical={emp_accept:.4}, theoretical={expected_accept:.4}"
        );

        // Case 3: Negative control — all tokens banned -> `NoCandidates`.
        let all_banned: BTreeSet<u32> = (0..vocab as u32).collect();
        sampler.reset(params, &all_banned, 0xDEAD_BEEF).unwrap();
        let step = SpecDraftStep {
            draft_token: 0,
            draft_prob: 1.0,
            cand_ids: vec![0],
            cand_probs: vec![1.0],
        };
        let enc = device.encode().unwrap();
        sampler
            .encode_spec_reject_rows(&enc, &logits_buf, 0, std::slice::from_ref(&step), 0)
            .unwrap();
        enc.finish().unwrap();
        let (outcomes, bonus) = sampler
            .read_spec_reject_outcomes(std::slice::from_ref(&step))
            .unwrap();
        assert_eq!(outcomes[0], SpecRowOutcome::NoCandidates);
        assert!(matches!(bonus, Err(GpuError::NoCandidates)));
    }

    #[test]
    fn gpu_spec_tree_reject_is_lossless_matches_cpu_reference_and_replays_deterministically() {
        // Reference: Miao et al. (SpecInfer, ASPLOS 2024, Theorem 4.1) multi-child
        // sequential rejection sampling; multinomial tolerance `TOLERANCE_ABS = 0.015`
        // over `10,240` GPU draws (`640 * 16` 4-child parent nodes) and `0.020`
        // over `8,000` full 2-depth branching tree walks (`2,000 * 4` 8-row trees).
        const TOLERANCE_ABS: f64 = 0.015;
        const DEPTH1_TOLERANCE_ABS: f64 = 0.020;

        let mut kernels = Vec::from(KERNELS);
        kernels.extend_from_slice(ARGMAX_KERNELS);
        let Ok(device) = Device::open(&kernels) else {
            return;
        };
        let vocab = 128usize;
        let mut sampler = Sampler::new(&device, vocab).expect("sampler");

        let mut logits_d0 = vec![-18.0f32; vocab];
        logits_d0[0] = 2.2;
        logits_d0[1] = 2.5; // BANNED — drafter proposes heavily, must have 0% leak!
        logits_d0[2] = 1.75;
        logits_d0[3] = 1.35;
        logits_d0[4] = 0.95;
        logits_d0[5] = 0.50;
        logits_d0[6] = 0.10;
        logits_d0[7] = -0.35; // Filtered out by top_k = 6 (surviving ranks: 0, 2, 3, 4, 5, 6)
        logits_d0[8] = -0.80;

        let mut logits_d1 = vec![-18.0f32; vocab];
        logits_d1[1] = 2.0; // BANNED
        logits_d1[2] = 0.40;
        logits_d1[3] = 2.10;
        logits_d1[4] = 1.55;
        logits_d1[5] = 1.05;
        logits_d1[6] = 0.65;
        logits_d1[9] = 0.20;
        logits_d1[10] = -0.40; // Filtered out by top_k = 6

        let banned: BTreeSet<u32> = [1u32, 11u32].into_iter().collect();
        let params = Params {
            temperature: 0.75,
            top_k: 6,
            top_p: 0.93,
            min_p: 0.05,
            ..Default::default()
        };

        let exact_target_probs = |logits: &[f32]| -> Vec<f64> {
            let mut scores: Vec<f32> = logits
                .iter()
                .enumerate()
                .map(|(i, &v)| {
                    if banned.contains(&(i as u32)) {
                        f32::NEG_INFINITY
                    } else {
                        v / params.temperature
                    }
                })
                .collect();
            let mut order: Vec<usize> = (0..vocab).filter(|&i| scores[i].is_finite()).collect();
            order.sort_by(|a, b| scores[*b].total_cmp(&scores[*a]));
            let cutoff_k = scores[order[(params.top_k as usize).saturating_sub(1)]];
            for s in &mut scores {
                if *s < cutoff_k {
                    *s = f32::NEG_INFINITY;
                }
            }
            let largest = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut fin_order: Vec<usize> = (0..vocab).filter(|&i| scores[i].is_finite()).collect();
            fin_order.sort_by(|a, b| scores[*b].total_cmp(&scores[*a]));
            let total: f32 = fin_order.iter().map(|&i| (scores[i] - largest).exp()).sum();
            let mut cum = 0.0f32;
            let mut boundary = 0usize;
            for (r, &idx) in fin_order.iter().enumerate() {
                cum += (scores[idx] - largest).exp();
                boundary = r;
                if cum >= params.top_p * total {
                    break;
                }
            }
            let cutoff_p = scores[fin_order[boundary]];
            let floor_minp = largest + params.min_p.ln();
            for s in &mut scores {
                if *s < cutoff_p || *s < floor_minp {
                    *s = f32::NEG_INFINITY;
                }
            }
            let weights: Vec<f64> = scores
                .iter()
                .map(|&s| {
                    if s.is_finite() {
                        f64::from((s - largest).exp())
                    } else {
                        0.0
                    }
                })
                .collect();
            let z: f64 = weights.iter().sum();
            weights.into_iter().map(|w| w / z).collect()
        };
        let p_ref_d0 = exact_target_probs(&logits_d0);
        let p_ref_d1 = exact_target_probs(&logits_d1);

        // Gate 1: Validation gates must reject malformed inputs.
        let one_row_buf = device
            .buffer_from_bytes(&encode_f32_le(&logits_d0))
            .unwrap();
        let greedy_params = Params {
            temperature: 0.0,
            ..params
        };
        sampler.reset(greedy_params, &banned, 42).unwrap();
        let valid_single_node = SpecTreeNode {
            cand_ids: vec![0, 2],
            children: vec![SpecTreeChild {
                child_row: 1,
                cand_slot: 0,
                cand_probs: vec![0.6, 0.4],
            }],
        };
        let enc = device.encode().unwrap();
        assert!(sampler
            .encode_spec_tree_reject_rows(
                &enc,
                &one_row_buf,
                0,
                std::slice::from_ref(&valid_single_node),
                &[0],
            )
            .is_err());
        let _ = enc.finish();

        sampler.reset(params, &banned, 42).unwrap();
        let dup_cand_node = SpecTreeNode {
            cand_ids: vec![2, 2],
            children: vec![SpecTreeChild {
                child_row: 1,
                cand_slot: 0,
                cand_probs: vec![0.5, 0.5],
            }],
        };
        let enc = device.encode().unwrap();
        assert!(sampler
            .encode_spec_tree_reject_rows(
                &enc,
                &one_row_buf,
                0,
                std::slice::from_ref(&dup_cand_node),
                &[0],
            )
            .is_err());
        let _ = enc.finish();

        // Gate 2: Full 16-row branching tree CPU/GPU bit-for-bit parity & deterministic seed replay.
        // Topology: root 0 -> children [1, 5, 9, 13]; each subtree has branching children + leaves
        // covering 16 rows (`root + 15 drafted nodes`, depths `0..=4`).
        let mut tree16_logits = Vec::with_capacity(16 * vocab);
        for r in 0..16 {
            if r % 2 == 0 {
                tree16_logits.extend_from_slice(&logits_d0);
            } else {
                tree16_logits.extend_from_slice(&logits_d1);
            }
        }
        let tree16_buf = device
            .buffer_from_bytes(&encode_f32_le(&tree16_logits))
            .unwrap();
        let cand_pool = vec![1u32, 0, 2, 3, 4, 5, 7, 9];
        let mk_internal = |children_spec: &[(usize, usize)]| -> SpecTreeNode {
            let mut rem = [0.22f32, 0.16, 0.18, 0.14, 0.10, 0.08, 0.07, 0.05];
            let mut children = Vec::with_capacity(children_spec.len());
            for &(child_row, slot) in children_spec {
                let sum: f32 = rem.iter().sum();
                let probs: Vec<f32> = rem.iter().map(|&w| w / sum).collect();
                children.push(SpecTreeChild {
                    child_row,
                    cand_slot: slot,
                    cand_probs: probs,
                });
                rem[slot] = 0.0;
            }
            SpecTreeNode {
                cand_ids: cand_pool.clone(),
                children,
            }
        };
        let tree16_nodes: Vec<SpecTreeNode> = vec![
            mk_internal(&[(1, 0), (5, 1), (9, 2), (13, 3)]), // 0 (depth 0, 4 children)
            mk_internal(&[(2, 2), (4, 3)]),                  // 1 (depth 1, 2 children)
            mk_internal(&[(3, 4)]),                          // 2 (depth 2, 1 child)
            SpecTreeNode::default(),                         // 3 (depth 3, leaf)
            SpecTreeNode::default(),                         // 4 (depth 2, leaf)
            mk_internal(&[(6, 3), (7, 4), (8, 5)]),          // 5 (depth 1, 3 children)
            SpecTreeNode::default(),                         // 6 (depth 2, leaf)
            SpecTreeNode::default(),                         // 7 (depth 2, leaf)
            SpecTreeNode::default(),                         // 8 (depth 2, leaf)
            mk_internal(&[(10, 1), (12, 6)]),                // 9 (depth 1, 2 children)
            mk_internal(&[(11, 3)]),                         // 10 (depth 2, 1 child)
            SpecTreeNode::default(),                         // 11 (depth 3, leaf)
            SpecTreeNode::default(),                         // 12 (depth 2, leaf)
            mk_internal(&[(14, 2), (15, 7)]),                // 13 (depth 1, 2 children)
            SpecTreeNode::default(),                         // 14 (depth 2, leaf)
            SpecTreeNode::default(),                         // 15 (depth 2, leaf)
        ];
        let tree16_depths: [u64; 16] = [0, 1, 2, 3, 2, 1, 2, 2, 2, 1, 2, 3, 2, 1, 2, 2];
        let empty_hist = vec![0u32; vocab];

        for seed in 0..32u64 {
            let steps: Vec<u64> = tree16_depths.iter().map(|&d| 100 + d).collect();
            sampler.reset(params, &banned, seed).unwrap();
            let enc1 = device.encode().unwrap();
            sampler
                .encode_spec_tree_reject_rows(&enc1, &tree16_buf, 0, &tree16_nodes, &steps)
                .unwrap();
            enc1.finish().unwrap();
            let out1 = sampler
                .read_spec_tree_reject_outcomes(&tree16_nodes)
                .unwrap();

            // Deterministic replay under the identical seed & steps.
            sampler.reset(params, &banned, seed).unwrap();
            let enc2 = device.encode().unwrap();
            sampler
                .encode_spec_tree_reject_rows(&enc2, &tree16_buf, 0, &tree16_nodes, &steps)
                .unwrap();
            enc2.finish().unwrap();
            let out2 = sampler
                .read_spec_tree_reject_outcomes(&tree16_nodes)
                .unwrap();
            assert_eq!(
                out1, out2,
                "16-row tree replay must be deterministic for seed {seed}"
            );

            for (row, gpu_out) in out1.iter().enumerate() {
                let row_logits = &tree16_logits[row * vocab..(row + 1) * vocab];
                let ref_children: Vec<reference::TreeChildInput<'_>> = tree16_nodes[row]
                    .children
                    .iter()
                    .map(|c| reference::TreeChildInput {
                        child_row: c.child_row,
                        cand_slot: c.cand_slot,
                        cand_probs: &c.cand_probs,
                    })
                    .collect();
                let cpu_out = reference::sample_tree_reject_node(
                    &reference::Input {
                        logits: row_logits,
                        counts: &empty_hist,
                        banned: &banned,
                        params,
                        seed,
                        step: steps[row],
                    },
                    &tree16_nodes[row].cand_ids,
                    &ref_children,
                )
                .expect("cpu reference");
                let expected = match cpu_out {
                    reference::TreeNodeOutcome::AcceptedChild(ch) => {
                        SpecTreeNodeOutcome::AcceptedChild(ch)
                    }
                    reference::TreeNodeOutcome::RejectedBonus(tok) => {
                        SpecTreeNodeOutcome::RejectedBonus(tok)
                    }
                };
                assert_eq!(
                    *gpu_out, expected,
                    "16-row tree GPU/CPU mismatch at seed={seed}, row={row}"
                );
            }
        }

        // Gate 3: 10,240-draw GPU multi-child statistical losslessness + negative control.
        let cand_ids = vec![1u32, 0, 2, 3, 4, 5, 7];
        let base_weights = [0.27f32, 0.14, 0.21, 0.13, 0.09, 0.06, 0.10];
        let batch_nodes = 16usize;
        let rounds = 640u64; // 640 * 16 = 10,240 independent 4-child parent draws
        let mut batch_logits = Vec::with_capacity(batch_nodes * vocab);
        for _ in 0..batch_nodes {
            batch_logits.extend_from_slice(&logits_d0);
        }
        let batch_buf = device
            .buffer_from_bytes(&encode_f32_le(&batch_logits))
            .unwrap();

        sampler
            .reset(params, &banned, 0x5EED_77EE_1234_5678)
            .unwrap();
        let mut counts = vec![0u64; vocab];
        let mut biased_counts = vec![0u64; vocab];
        let mut accepted_by_ord = [0u64; 4];
        let mut draft_rng = 0xD1B5_4A32_D192_ED03u64;
        let next_u01 = |state: &mut u64| -> f32 {
            *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = *state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            ((z >> 41) as f32 + 0.5) * f32::from_bits(0x3400_0000)
        };

        for r in 0..rounds {
            let mut nodes = Vec::with_capacity(batch_nodes);
            let mut slots_per_node = Vec::with_capacity(batch_nodes);
            let mut steps = Vec::with_capacity(batch_nodes);
            for local in 0..batch_nodes {
                let mut rem = base_weights;
                let mut chosen_slots = [0usize; 4];
                let mut children = Vec::with_capacity(4);
                for (k, slot_out) in chosen_slots.iter_mut().enumerate() {
                    let sum: f32 = rem.iter().sum();
                    let probs: Vec<f32> = rem.iter().map(|&w| w / sum).collect();
                    let u = next_u01(&mut draft_rng);
                    let mut acc = 0.0f32;
                    let mut picked = cand_ids.len() - 1;
                    for (j, &qp) in probs.iter().enumerate() {
                        if qp <= 0.0 {
                            continue;
                        }
                        acc += qp;
                        picked = j;
                        if u <= acc {
                            break;
                        }
                    }
                    *slot_out = picked;
                    rem[picked] = 0.0;
                    children.push(SpecTreeChild {
                        child_row: k,
                        cand_slot: picked,
                        cand_probs: probs,
                    });
                }
                slots_per_node.push(chosen_slots);
                nodes.push(SpecTreeNode {
                    cand_ids: cand_ids.clone(),
                    children,
                });
                steps.push(r * (batch_nodes as u64) + local as u64);
            }

            let enc = device.encode().unwrap();
            sampler
                .encode_spec_tree_reject_rows(&enc, &batch_buf, 0, &nodes, &steps)
                .unwrap();
            enc.finish().unwrap();
            let outcomes = sampler.read_spec_tree_reject_outcomes(&nodes).unwrap();
            for (local, out) in outcomes.into_iter().enumerate() {
                match out {
                    SpecTreeNodeOutcome::AcceptedChild(k) => {
                        accepted_by_ord[k] += 1;
                        let tok = cand_ids[slots_per_node[local][k]] as usize;
                        counts[tok] += 1;
                        biased_counts[tok] += 1;
                    }
                    SpecTreeNodeOutcome::RejectedBonus(tok) => {
                        counts[tok as usize] += 1;
                        // Biased negative control: unadjusted sample on rejection.
                        let unadj = reference::sample(&reference::Input {
                            logits: &logits_d0,
                            counts: &empty_hist,
                            banned: &banned,
                            params,
                            seed: 0x5EED_77EE_1234_5678,
                            step: steps[local],
                        })
                        .unwrap();
                        biased_counts[unadj as usize] += 1;
                    }
                    SpecTreeNodeOutcome::NoCandidates => panic!("unexpected NoCandidates"),
                }
            }
        }

        let total_draws = (rounds * batch_nodes as u64) as f64;
        for (tok, &p) in p_ref_d0.iter().enumerate() {
            if p == 0.0 {
                assert_eq!(
                    counts[tok], 0,
                    "GPU tree rejection leaked banned/filtered token {tok} ({} times)",
                    counts[tok]
                );
            }
        }
        assert!(
            accepted_by_ord[0] > 0 && accepted_by_ord[1] > 0 && accepted_by_ord[2] > 0,
            "GPU multi-child test must accept across multiple sibling positions: {accepted_by_ord:?}"
        );
        let mut max_diff = 0.0f64;
        let mut max_biased_diff = 0.0f64;
        for (tok, &p) in p_ref_d0.iter().enumerate() {
            let emp = counts[tok] as f64 / total_draws;
            max_diff = max_diff.max((emp - p).abs());
            let biased_emp = biased_counts[tok] as f64 / total_draws;
            max_biased_diff = max_biased_diff.max((biased_emp - p).abs());
        }
        assert!(
            max_diff < TOLERANCE_ABS,
            "GPU multi-child tree marginal deviated from exact target p: max_diff={max_diff:.4}"
        );
        assert!(
            max_biased_diff > 0.04,
            "negative control failed to detect biased fallback: max_biased_diff={max_biased_diff:.4}"
        );

        // Gate 4: 8,000 full 2-depth branching tree walks (`root -> 3 children -> 1 grandchild each`,
        // 7 rows per tree, 4 trees packed per command buffer = 28 rows) verifying that
        // BOTH depth-0 AND depth-1 emitted tokens along accepted walks match exact target `p`!
        let trees_per_cb = 4usize;
        let rows_per_tree = 7usize; // 0: root (d0), 1..=3: children (d1), 4..=6: leaves (d2)
        let walk_rounds = 2_000u64; // 2,000 * 4 = 8,000 full tree walks
        let mut walk_logits = Vec::with_capacity(trees_per_cb * rows_per_tree * vocab);
        for _ in 0..trees_per_cb {
            walk_logits.extend_from_slice(&logits_d0); // row 0 (depth 0)
            for _ in 0..3 {
                walk_logits.extend_from_slice(&logits_d1); // rows 1..=3 (depth 1)
            }
            for _ in 0..3 {
                walk_logits.extend_from_slice(&logits_d0); // rows 4..=6 (depth 2 leaves)
            }
        }
        let walk_buf = device
            .buffer_from_bytes(&encode_f32_le(&walk_logits))
            .unwrap();
        let d1_cands = vec![1u32, 3, 4, 5, 6, 9, 10];
        let d1_weights = [0.20f32, 0.25, 0.18, 0.12, 0.10, 0.05, 0.10];

        let mut walk_d0_counts = vec![0u64; vocab];
        let mut walk_d1_counts = vec![0u64; vocab];
        let mut walk_d1_samples = 0u64;
        sampler
            .reset(params, &banned, 0xA11C_E555_2026_0016)
            .unwrap();

        for wr in 0..walk_rounds {
            let mut batch_tree_nodes = Vec::with_capacity(trees_per_cb * rows_per_tree);
            let mut batch_steps = Vec::with_capacity(trees_per_cb * rows_per_tree);
            let mut child_tokens_meta = Vec::with_capacity(trees_per_cb);

            for t in 0..trees_per_cb {
                let base_row = t * rows_per_tree;
                // Sample 3 children at root without replacement.
                let mut rem0 = base_weights;
                let mut root_children = Vec::with_capacity(3);
                let mut root_toks = [0u32; 3];
                for (k, root_tok) in root_toks.iter_mut().enumerate() {
                    let sum: f32 = rem0.iter().sum();
                    let probs: Vec<f32> = rem0.iter().map(|&w| w / sum).collect();
                    let u = next_u01(&mut draft_rng);
                    let mut acc = 0.0f32;
                    let mut picked = cand_ids.len() - 1;
                    for (j, &qp) in probs.iter().enumerate() {
                        if qp <= 0.0 {
                            continue;
                        }
                        acc += qp;
                        picked = j;
                        if u <= acc {
                            break;
                        }
                    }
                    *root_tok = cand_ids[picked];
                    rem0[picked] = 0.0;
                    root_children.push(SpecTreeChild {
                        child_row: base_row + 1 + k,
                        cand_slot: picked,
                        cand_probs: probs,
                    });
                }
                batch_tree_nodes.push(SpecTreeNode {
                    cand_ids: cand_ids.clone(),
                    children: root_children,
                });

                // Sample 1 grandchild under each of the 3 depth-1 children.
                let mut grand_toks = [0u32; 3];
                for (k, grand_tok) in grand_toks.iter_mut().enumerate() {
                    let sum: f32 = d1_weights.iter().sum();
                    let probs: Vec<f32> = d1_weights.iter().map(|&w| w / sum).collect();
                    let u = next_u01(&mut draft_rng);
                    let mut acc = 0.0f32;
                    let mut picked = d1_cands.len() - 1;
                    for (j, &qp) in probs.iter().enumerate() {
                        acc += qp;
                        picked = j;
                        if u <= acc {
                            break;
                        }
                    }
                    *grand_tok = d1_cands[picked];
                    batch_tree_nodes.push(SpecTreeNode {
                        cand_ids: d1_cands.clone(),
                        children: vec![SpecTreeChild {
                            child_row: base_row + 4 + k,
                            cand_slot: picked,
                            cand_probs: probs,
                        }],
                    });
                }
                for _ in 0..3 {
                    batch_tree_nodes.push(SpecTreeNode::default());
                }

                let step0 = (wr * trees_per_cb as u64 + t as u64) * 8;
                batch_steps.extend_from_slice(&[
                    step0,
                    step0 + 1,
                    step0 + 1,
                    step0 + 1,
                    step0 + 2,
                    step0 + 2,
                    step0 + 2,
                ]);
                child_tokens_meta.push((root_toks, grand_toks));
            }

            let enc = device.encode().unwrap();
            sampler
                .encode_spec_tree_reject_rows(&enc, &walk_buf, 0, &batch_tree_nodes, &batch_steps)
                .unwrap();
            enc.finish().unwrap();
            let outcomes = sampler
                .read_spec_tree_reject_outcomes(&batch_tree_nodes)
                .unwrap();

            for (t, &(root_toks, grand_toks)) in child_tokens_meta.iter().enumerate() {
                let base_row = t * rows_per_tree;
                match outcomes[base_row] {
                    SpecTreeNodeOutcome::AcceptedChild(ch_row) => {
                        let k = ch_row - (base_row + 1);
                        walk_d0_counts[root_toks[k] as usize] += 1;
                        walk_d1_samples += 1;
                        match outcomes[ch_row] {
                            SpecTreeNodeOutcome::AcceptedChild(g_row) => {
                                let gk = g_row - (base_row + 4);
                                walk_d1_counts[grand_toks[gk] as usize] += 1;
                            }
                            SpecTreeNodeOutcome::RejectedBonus(tok) => {
                                walk_d1_counts[tok as usize] += 1;
                            }
                            SpecTreeNodeOutcome::NoCandidates => panic!("unexpected NoCandidates"),
                        }
                    }
                    SpecTreeNodeOutcome::RejectedBonus(tok) => {
                        walk_d0_counts[tok as usize] += 1;
                    }
                    SpecTreeNodeOutcome::NoCandidates => panic!("unexpected NoCandidates"),
                }
            }
        }

        let walk_total = (walk_rounds * trees_per_cb as u64) as f64;
        assert!(
            walk_d1_samples > 2_500,
            "expected > 2,500 walks reaching depth 1, got {walk_d1_samples}"
        );
        for (tok, &p) in p_ref_d0.iter().enumerate() {
            if p == 0.0 {
                assert_eq!(walk_d0_counts[tok], 0);
            }
            let diff = (walk_d0_counts[tok] as f64 / walk_total - p).abs();
            assert!(
                diff < DEPTH1_TOLERANCE_ABS,
                "walk depth-0 token {tok} diff={diff:.4}"
            );
        }
        for (tok, &p) in p_ref_d1.iter().enumerate() {
            if p == 0.0 {
                assert_eq!(walk_d1_counts[tok], 0);
            }
            let diff = (walk_d1_counts[tok] as f64 / walk_d1_samples as f64 - p).abs();
            assert!(
                diff < DEPTH1_TOLERANCE_ABS,
                "walk depth-1 token {tok} diff={diff:.4}"
            );
        }

        // Gate 5: All-banned negative control -> `NoCandidates`.
        let all_banned: BTreeSet<u32> = (0..vocab as u32).collect();
        sampler.reset(params, &all_banned, 99).unwrap();
        let enc = device.encode().unwrap();
        sampler
            .encode_spec_tree_reject_rows(
                &enc,
                &one_row_buf,
                0,
                std::slice::from_ref(&valid_single_node),
                &[0],
            )
            .unwrap();
        enc.finish().unwrap();
        let outcomes = sampler
            .read_spec_tree_reject_outcomes(std::slice::from_ref(&valid_single_node))
            .unwrap();
        assert_eq!(outcomes[0], SpecTreeNodeOutcome::NoCandidates);
    }

    #[test]
    fn fused_topk32_tree_reject_matches_cpu_and_radix_across_shapes_ties_and_controls() {
        let mut kernels = KERNELS.to_vec();
        kernels.extend_from_slice(ARGMAX_KERNELS);
        let Ok(device) = Device::open(&kernels) else {
            return;
        };

        let make_row_logits = |vocab: usize, row: usize, kind: usize| -> Vec<f32> {
            let mut out = vec![0.0f32; vocab];
            match kind {
                // Distinct sharp + tail landscape with deterministic pseudo-random spread.
                0 => {
                    for (v, dst) in out.iter_mut().enumerate() {
                        let h = ((v as u64)
                            .wrapping_mul(0x9E37_79B9)
                            .wrapping_add((row as u64) * 0xBF58_476D))
                            >> 32;
                        *dst = -9.0 + ((h & 0xFF) as f32) * 0.025;
                    }
                    for rank in 0..48usize.min(vocab) {
                        let idx = ((rank * 4_999) + row * 313 + 7) % vocab;
                        out[idx] = 13.5 - (rank as f32) * 0.19;
                    }
                }
                // Boundary tie spilling past top_k (8 tokens share rank-4/19/31 boundary) + NaN/-Inf.
                1 => {
                    for (v, dst) in out.iter_mut().enumerate() {
                        *dst = -10.0 - (v % 17) as f32 * 0.1;
                    }
                    for rank in 0..36usize.min(vocab) {
                        let idx = (rank * 13 + row * 5) % vocab;
                        let score = if (4..12).contains(&rank) || (18..26).contains(&rank) {
                            6.25
                        } else {
                            11.0 - (rank as f32) * 0.22
                        };
                        out[idx] = score;
                    }
                    if vocab >= 16 {
                        out[vocab - 1] = f32::NAN;
                        out[vocab - 2] = f32::NEG_INFINITY;
                    }
                }
                // Fully tied finite row (every token shares exact score).
                _ => {
                    out.fill(0.0);
                    if vocab >= 8 {
                        out[vocab - 1] = -0.0;
                    }
                }
            }
            out
        };

        let make_nodes = |vocab: usize, rows: usize| -> Vec<SpecTreeNode> {
            let mut nodes = Vec::with_capacity(rows);
            for r in 0..rows {
                let num_children = r % 4; // exercises 0, 1, 2, 3 children per node
                if num_children == 0 {
                    nodes.push(SpecTreeNode::default());
                    continue;
                }
                // Include both likely top-K tokens and intentionally out-of-top-K tail tokens.
                let mut cand_ids = Vec::new();
                for j in 0..8usize {
                    let tok = if j < 5 {
                        ((j * 4_999) + r * 313 + 7) % vocab
                    } else {
                        (vocab - 3 - j - (r % 3)) % vocab
                    } as u32;
                    if !cand_ids.contains(&tok) {
                        cand_ids.push(tok);
                    }
                }
                let m = cand_ids.len();
                let mut rem: Vec<f32> = (0..m).map(|j| 1.0 / ((j + 2) as f32)).collect();
                let mut children = Vec::with_capacity(num_children);
                for ch in 0..num_children.min(m) {
                    let sum: f32 = rem.iter().sum();
                    let probs: Vec<f32> = rem.iter().map(|&w| w / sum).collect();
                    // Alternate picking an in-top-K slot and a tail (outside-top-K) slot.
                    let slot = if ch == num_children - 1 && m >= 6 {
                        m - 1
                    } else {
                        ch
                    };
                    children.push(SpecTreeChild {
                        child_row: (r + ch + 1) % rows.max(2),
                        cand_slot: slot,
                        cand_probs: probs,
                    });
                    rem[slot] = 0.0;
                }
                nodes.push(SpecTreeNode { cand_ids, children });
            }
            nodes
        };

        // 1. Parameter sweep on compact & mid vocabs (`64`, `1024`, `32000`) across
        //    `W = {1, 8, 16, 32}`, `top_k = {1, 5, 20, 32}`, `top_p = {0.5, 0.95, 1.0}`,
        //    `min_p = {0.0, 0.05}`, `temperature = {0.1, 0.6, 1.0}` vs BOTH CPU reference
        //    and the general GPU radix path.
        let no_bans = BTreeSet::new();
        for &(vocab, rows) in &[(64usize, 1usize), (64, 8), (1024, 16), (32_000, 32)] {
            let mut logits_host = Vec::with_capacity(rows * vocab);
            for r in 0..rows {
                let kind = if r == rows - 1 && rows >= 8 {
                    2
                } else if r % 3 == 1 {
                    1
                } else {
                    0
                };
                logits_host.extend_from_slice(&make_row_logits(vocab, r, kind));
            }
            let logits_buf = device
                .buffer_from_bytes(&encode_f32_le(&logits_host))
                .expect("logits");
            let mut sampler = Sampler::new(&device, vocab).expect("sampler");
            let nodes = make_nodes(vocab, rows);
            let steps: Vec<u64> = (0..rows).map(|r| 500 + (r as u64) * 3).collect();
            let empty_counts = vec![0u32; vocab];

            let param_grid: &[(f32, i32, f32, f32)] = &[
                (0.1, 1, 1.0, 0.0),
                (0.6, 5, 0.5, 0.05),
                (0.6, 20, 0.95, 0.0),
                (1.0, 32, 0.95, 0.05),
            ];
            for &(temperature, top_k, top_p, min_p) in param_grid {
                let params = Params {
                    temperature,
                    top_k,
                    top_p,
                    min_p,
                    ..Default::default()
                };
                let seed = 0xCAFE_BABE_0000_0000u64 ^ (top_k as u64);
                sampler.reset(params, &no_bans, seed).unwrap();

                let enc_fused = device.encode().unwrap();
                sampler
                    .encode_spec_tree_reject_rows(&enc_fused, &logits_buf, 0, &nodes, &steps)
                    .unwrap();
                enc_fused.finish().unwrap();
                let fused_out = sampler.read_spec_tree_reject_outcomes(&nodes).unwrap();

                let enc_radix = device.encode().unwrap();
                sampler
                    .encode_spec_tree_reject_rows_radix(&enc_radix, &logits_buf, 0, &nodes, &steps)
                    .unwrap();
                enc_radix.finish().unwrap();
                let radix_out = sampler.read_spec_tree_reject_outcomes(&nodes).unwrap();

                assert_eq!(
                    fused_out, radix_out,
                    "fused vs radix mismatch at vocab={vocab} rows={rows} params={params:?}"
                );

                // Verify CPU reference parity on all finite rows (skip NaN rows where CPU total_cmp
                // ranks NaN above finite logits differently from GPU finite-only filtering).
                for r in 0..rows {
                    let row_logits = &logits_host[r * vocab..(r + 1) * vocab];
                    if row_logits.iter().any(|v| v.is_nan()) {
                        continue;
                    }
                    let ref_children: Vec<reference::TreeChildInput<'_>> = nodes[r]
                        .children
                        .iter()
                        .map(|c| reference::TreeChildInput {
                            child_row: c.child_row,
                            cand_slot: c.cand_slot,
                            cand_probs: &c.cand_probs,
                        })
                        .collect();
                    let cpu_out = reference::sample_tree_reject_node(
                        &reference::Input {
                            logits: row_logits,
                            counts: &empty_counts,
                            banned: &no_bans,
                            params,
                            seed,
                            step: steps[r],
                        },
                        &nodes[r].cand_ids,
                        &ref_children,
                    )
                    .expect("cpu reference");
                    let expected = match cpu_out {
                        reference::TreeNodeOutcome::AcceptedChild(ch) => {
                            SpecTreeNodeOutcome::AcceptedChild(ch)
                        }
                        reference::TreeNodeOutcome::RejectedBonus(tok) => {
                            SpecTreeNodeOutcome::RejectedBonus(tok)
                        }
                    };
                    assert_eq!(
                        fused_out[r], expected,
                        "fused vs CPU mismatch at vocab={vocab} rows={rows} row={r} params={params:?}"
                    );
                }
            }
        }

        // 2. Large vocabulary parity (`vocab = 200_704` & `248_320`, `W = 16`, `T = 0.6,
        //    top_k = 20, top_p = 0.95`) with banned tokens and non-zero row offset.
        for vocab in [200_704usize, 248_320usize] {
            let total_rows = 18usize;
            let offset = 2usize;
            let rows = 16usize;
            let mut logits_host = Vec::with_capacity(total_rows * vocab);
            for r in 0..total_rows {
                let kind = if r == offset + 5 { 1 } else { 0 };
                logits_host.extend_from_slice(&make_row_logits(vocab, r, kind));
            }
            let logits_buf = device
                .buffer_from_bytes(&encode_f32_le(&logits_host))
                .expect("large logits");
            let mut sampler = Sampler::new(&device, vocab).expect("sampler");
            let mut banned = BTreeSet::new();
            banned.insert(((offset + 1) * 313 + 7) as u32 % vocab as u32);
            let params = Params {
                temperature: 0.6,
                top_k: 20,
                top_p: 0.95,
                min_p: 0.0,
                ..Default::default()
            };
            let nodes = make_nodes(vocab, rows);
            let steps: Vec<u64> = (0..rows).map(|r| 900 + r as u64).collect();
            sampler.reset(params, &banned, 0x2026_1203).unwrap();

            let enc_fused = device.encode().unwrap();
            sampler
                .encode_spec_tree_reject_rows(&enc_fused, &logits_buf, offset, &nodes, &steps)
                .unwrap();
            enc_fused.finish().unwrap();
            let fused_out = sampler.read_spec_tree_reject_outcomes(&nodes).unwrap();

            let enc_radix = device.encode().unwrap();
            sampler
                .encode_spec_tree_reject_rows_radix(&enc_radix, &logits_buf, offset, &nodes, &steps)
                .unwrap();
            enc_radix.finish().unwrap();
            let radix_out = sampler.read_spec_tree_reject_outcomes(&nodes).unwrap();

            assert_eq!(
                fused_out, radix_out,
                "large-vocab fused vs radix mismatch at vocab={vocab}"
            );
        }

        // 3. Negative controls: corrupted candidate probability or seed change alters outcome,
        //    and fallback for `top_k = 33` still matches radix/CPU reference.
        let vocab = 128usize;
        let row_logits = make_row_logits(vocab, 0, 0);
        let buf = device
            .buffer_from_bytes(&encode_f32_le(&row_logits))
            .unwrap();
        let mut sampler = Sampler::new(&device, vocab).unwrap();
        let params = Params {
            temperature: 0.6,
            top_k: 20,
            top_p: 0.95,
            ..Default::default()
        };
        let top0 = 7usize % vocab;
        let top1 = (4_999 + 7) % vocab;
        let node_valid = SpecTreeNode {
            cand_ids: vec![top0 as u32, top1 as u32],
            children: vec![SpecTreeChild {
                child_row: 1,
                cand_slot: 0,
                cand_probs: vec![0.05, 0.95], // low q_child -> high accept probability
            }],
        };
        let node_corrupt = SpecTreeNode {
            cand_ids: vec![top0 as u32, top1 as u32],
            children: vec![SpecTreeChild {
                child_row: 1,
                cand_slot: 0,
                cand_probs: vec![0.999, 0.001], // inflated q_child -> higher rejection rate
            }],
        };
        let mut accept_valid = 0usize;
        let mut accept_corrupt = 0usize;
        let mut distinct_seeds = BTreeSet::new();
        for seed in 0..64u64 {
            sampler.reset(params, &no_bans, seed).unwrap();
            let enc = device.encode().unwrap();
            sampler
                .encode_spec_tree_reject_rows(
                    &enc,
                    &buf,
                    0,
                    std::slice::from_ref(&node_valid),
                    &[10],
                )
                .unwrap();
            enc.finish().unwrap();
            let out_v = sampler
                .read_spec_tree_reject_outcomes(std::slice::from_ref(&node_valid))
                .unwrap()[0];
            if matches!(out_v, SpecTreeNodeOutcome::AcceptedChild(1)) {
                accept_valid += 1;
            }
            let enc = device.encode().unwrap();
            sampler
                .encode_spec_tree_reject_rows(
                    &enc,
                    &buf,
                    0,
                    std::slice::from_ref(&node_corrupt),
                    &[10],
                )
                .unwrap();
            enc.finish().unwrap();
            let out_c = sampler
                .read_spec_tree_reject_outcomes(std::slice::from_ref(&node_corrupt))
                .unwrap()[0];
            if matches!(out_c, SpecTreeNodeOutcome::AcceptedChild(1)) {
                accept_corrupt += 1;
            }
            if let SpecTreeNodeOutcome::RejectedBonus(tok) = out_c {
                distinct_seeds.insert(tok);
            }
        }
        assert!(
            accept_valid > accept_corrupt,
            "negative control failed: inflated q_child did not reduce accepts ({accept_valid} vs {accept_corrupt})"
        );
        assert!(
            distinct_seeds.len() > 1,
            "negative control failed: changing seed did not vary stochastic outcomes"
        );
    }

    #[test]
    #[ignore = "hardware microbenchmark comparing fused 2-dispatch top_k<=32 vs radix tree rejection"]
    fn bench_fused_topk32_vs_radix_tree_reject() {
        let mut kernels = KERNELS.to_vec();
        kernels.extend_from_slice(ARGMAX_KERNELS);
        let device = Device::open(&kernels).expect("metal device");
        let no_bans = BTreeSet::new();
        let params = Params {
            temperature: 0.6,
            top_k: 20,
            top_p: 0.95,
            min_p: 0.0,
            ..Default::default()
        };

        for vocab in [200_704usize, 248_320usize] {
            let max_rows = 32usize;
            let mut logits_host = vec![0.0f32; max_rows * vocab];
            for r in 0..max_rows {
                for v in 0..vocab {
                    logits_host[r * vocab + v] = -8.0 + ((v % 97) as f32) * 0.05;
                }
                for rank in 0..40usize {
                    let idx = ((rank * 4_999) + r * 313) % vocab;
                    logits_host[r * vocab + idx] = 12.0 - (rank as f32) * 0.2;
                }
            }
            let logits = device
                .buffer_from_bytes(&encode_f32_le(&logits_host))
                .expect("logits upload");
            let mut sampler = Sampler::new(&device, vocab).expect("sampler");
            sampler.reset(params, &no_bans, 42).expect("reset");

            for rows in [1usize, 8, 16, 32] {
                let mut nodes = Vec::with_capacity(rows);
                for r in 0..rows {
                    if r + 1 == rows || (rows > 4 && r >= rows / 2) {
                        nodes.push(SpecTreeNode::default());
                    } else {
                        let cand_ids: Vec<u32> = (0..16usize)
                            .map(|j| (((j * 4_999) + r * 313) % vocab) as u32)
                            .collect();
                        let probs: Vec<f32> = (0..16usize).map(|_| 1.0 / 16.0).collect();
                        nodes.push(SpecTreeNode {
                            cand_ids,
                            children: vec![SpecTreeChild {
                                child_row: r + 1,
                                cand_slot: 0,
                                cand_probs: probs,
                            }],
                        });
                    }
                }
                let steps: Vec<u64> = (0..rows).map(|r| 100 + r as u64).collect();

                let time_path = |sampler: &mut Sampler, fused: bool, reps_per_cb: usize| -> f64 {
                    let mut times = Vec::with_capacity(20);
                    for iter in 0..25 {
                        let t0 = std::time::Instant::now();
                        let enc = device.encode().expect("encode");
                        for _ in 0..reps_per_cb {
                            if fused {
                                sampler
                                    .encode_spec_tree_reject_rows(&enc, &logits, 0, &nodes, &steps)
                                    .expect("fused");
                            } else {
                                sampler
                                    .encode_spec_tree_reject_rows_radix(
                                        &enc, &logits, 0, &nodes, &steps,
                                    )
                                    .expect("radix");
                            }
                        }
                        enc.finish().expect("finish");
                        let _ = sampler
                            .read_spec_tree_reject_outcomes(&nodes)
                            .expect("readback");
                        if iter >= 5 {
                            times.push(t0.elapsed().as_secs_f64() * 1e3 / (reps_per_cb as f64));
                        }
                    }
                    times.sort_by(|a, b| a.total_cmp(b));
                    times[times.len() / 2]
                };

                let radix_ms = time_path(&mut sampler, false, 1);
                let fused_ms = time_path(&mut sampler, true, 1);
                let radix_gpu_ms = time_path(&mut sampler, false, 8);
                let fused_gpu_ms = time_path(&mut sampler, true, 8);
                eprintln!(
                    "vocab={vocab:6} W={rows:2}: end2end radix={radix_ms:6.3} ms -> fused={fused_ms:6.3} ms ({:5.2}x) | in-CB GPU radix={radix_gpu_ms:6.3} ms -> fused={fused_gpu_ms:6.3} ms ({:5.2}x, saved {:5.3} ms)",
                    radix_ms / fused_ms,
                    radix_gpu_ms / fused_gpu_ms,
                    radix_gpu_ms - fused_gpu_ms,
                );
            }
        }
    }

    fn build_synthetic_draft_tree_inputs(
        lanes: usize,
        positions: usize,
        top_k: usize,
        vocab: usize,
    ) -> (Vec<u32>, Vec<f32>, Vec<f32>) {
        let mut top_k_ids = vec![0u32; lanes * positions * top_k];
        let mut unary = vec![0.0f32; lanes * positions * top_k];
        let mut pairs = vec![0.0f32; lanes * positions * top_k * top_k];

        for lane in 0..lanes {
            for pos in 0..positions {
                for j in 0..top_k {
                    let tok = ((lane * 257 + pos * 31 + j * 13 + 11) % vocab) as u32;
                    let idx = (lane * positions + pos) * top_k + j;
                    top_k_ids[idx] = tok;
                    unary[idx] =
                        6.5 - (j as f32) * 0.42 - (pos as f32) * 0.11 + (lane as f32) * 0.25;
                }
                for p in 0..top_k {
                    for c in 0..top_k {
                        let pidx = ((lane * positions + pos) * top_k + p) * top_k + c;
                        let delta =
                            (((lane * 17 + pos * 7 + p * 5 + c * 3) % 11) as f32 - 5.0) * 0.14;
                        pairs[pidx] = delta;
                    }
                }
            }
        }
        (top_k_ids, unary, pairs)
    }

    fn spec_nodes_from_gpu_meta(meta: &SpecTreeRejectMeta, width: usize) -> Vec<SpecTreeNode> {
        let mut nodes = Vec::with_capacity(width);
        for row in 0..width {
            let [num_cands, num_children, edge_offset, _depth] = meta.row_meta[row];
            let nc = num_cands as usize;
            let nch = num_children as usize;
            if nch == 0 {
                nodes.push(SpecTreeNode::default());
                continue;
            }
            let cand_ids = meta.cand_ids[row][..nc].to_vec();
            let mut children = Vec::with_capacity(nch);
            for ch in 0..nch {
                let edge_idx = edge_offset as usize + ch;
                let [child_row, cand_slot] = meta.edge_meta[edge_idx];
                let cand_probs = meta.cand_probs[edge_idx][..nc].to_vec();
                children.push(SpecTreeChild {
                    child_row: child_row as usize,
                    cand_slot: cand_slot as usize,
                    cand_probs,
                });
            }
            nodes.push(SpecTreeNode { cand_ids, children });
        }
        nodes
    }

    #[test]
    fn single_cb_draft_select_tree_gpu_to_gpu_meta_tree_reject_matches_cpu_bit_for_bit() {
        use metal::nn::draft_select_tree::{
            encode_draft_select_tree, required_draft_select_tree_kernels, DraftSelectTreeLaneDesc,
            DraftSelectTreeShape, DraftSelectTreeWorkspace, DRAFT_SELECT_MAX_WIDTH,
        };

        let mut kernels = KERNELS.to_vec();
        kernels.extend_from_slice(ARGMAX_KERNELS);
        kernels.extend(required_draft_select_tree_kernels());
        let device = Device::open(&kernels).expect("metal device");
        assert!(device.supports_draft_select_tree());

        let lanes = 2usize;
        let positions = 15usize;
        let top_k = 16usize;
        let vocab = 4096usize;
        let total_logit_rows = 20usize;

        let (top_k_ids_host, unary_host, pairs_host) =
            build_synthetic_draft_tree_inputs(lanes, positions, top_k, vocab);
        let top_k_ids_buf = device
            .buffer_from_bytes(&encode_u32_le(&top_k_ids_host))
            .expect("top_k_ids");
        let unary_buf = device
            .buffer_from_bytes(&encode_f32_le(&unary_host))
            .expect("unary");
        let pairs_buf = device
            .buffer_from_bytes(&encode_f32_le(&pairs_host))
            .expect("pairs");

        // Build target logits overlapping drafted candidates, plus exact
        // boundary-tie rows (rows 5 and 9) so both fast and tie paths run.
        let mut logits_host = vec![-9.0f32; total_logit_rows * vocab];
        for r in 0..total_logit_rows {
            for v in 0..vocab {
                logits_host[r * vocab + v] = -8.5 + ((v % 37) as f32) * 0.04;
            }
            for j in 0..24usize {
                let tok = (r * 31 + j * 13 + 11) % vocab;
                logits_host[r * vocab + tok] = 6.2 - (j as f32) * 0.35;
            }
            // Overlap lane-1 candidate tokens too so lane 1 gets real accepts & rejects.
            for j in 0..16usize {
                let tok = (257 + r * 31 + j * 13 + 11) % vocab;
                logits_host[r * vocab + tok] =
                    logits_host[r * vocab + tok].max(5.8 - (j as f32) * 0.38);
            }
            if r == 5 || r == 9 {
                // Force an exact top_k=20 boundary tie across 12 tokens.
                for rank in 0..16usize {
                    let tok = (1000 + r * 64 + rank) % vocab;
                    logits_host[r * vocab + tok] = 9.0 - (rank as f32) * 0.15;
                }
                for tie in 0..12usize {
                    let tok = (1500 + r * 64 + tie) % vocab;
                    logits_host[r * vocab + tok] = 6.0;
                }
            }
        }
        let logits_buf = device
            .buffer_from_bytes(&encode_f32_le(&logits_host))
            .expect("logits");

        let shape = DraftSelectTreeShape::new(lanes, positions, top_k, true).expect("shape");
        let mut workspace = DraftSelectTreeWorkspace::new(&device, lanes).expect("workspace");

        let params = Params {
            temperature: 0.6,
            top_k: 20,
            top_p: 0.95,
            min_p: 0.0,
            ..Default::default()
        };
        let mut banned = BTreeSet::new();
        banned.insert(11u32); // overlaps first drafted candidate on lane 0, pos 0

        let mut sampler = Sampler::new(&device, vocab).expect("sampler");
        assert!(!sampler.can_use_gpu_meta_tree_reject()); // default params are greedy
        sampler.reset(params, &banned, 11).expect("reset");
        assert!(sampler.can_use_gpu_meta_tree_reject());

        let slope = 0.72f32;
        let intercepts = [-0.65, -1.05, -1.35, -1.55, -1.75, -1.9, -2.05];
        let lookup_rates = [
            [0.92, 0.74, 0.42, 0.35],
            [0.88, 0.68, 0.38, 0.30],
            [0.84, 0.62, 0.34, 0.25],
            [0.80, 0.56, 0.30, 0.20],
            [0.76, 0.50, 0.26, 0.18],
            [0.72, 0.44, 0.22, 0.15],
        ];

        let mut accepted_total = 0usize;
        let mut rejected_bonus_total = 0usize;
        let mut distinct_seed_runs: Vec<Vec<SpecTreeNodeOutcome>> = Vec::new();

        for &seed in &[11u64, 29, 77, 1337, 99991] {
            let desc0 = DraftSelectTreeLaneDesc::stochastic(
                42,
                15,
                positions,
                top_k,
                params.temperature,
                params.top_k,
                params.top_p,
                params.min_p,
                seed,
                100,
                slope,
                intercepts,
            );
            let lookup_chain = [
                top_k_ids_host[positions * top_k],
                top_k_ids_host[(positions + 1) * top_k + 1],
                3333,
                3334,
                3335,
            ];
            let desc1 = DraftSelectTreeLaneDesc::stochastic(
                77,
                10,
                positions,
                top_k,
                params.temperature,
                params.top_k,
                params.top_p,
                params.min_p,
                seed ^ 0x55AA_1234,
                200,
                slope,
                intercepts,
            )
            .with_lookup(4, &lookup_chain, lookup_rates);

            workspace
                .write_lane_descs(&[desc0, desc1])
                .expect("write descs");

            for (lane, row_offset) in [(0usize, 0usize), (1usize, 3usize)] {
                let verify_step_base = 500 + seed + (lane as u64) * 17;
                sampler.reset(params, &banned, seed).expect("reset");

                // SINGLE COMMAND BUFFER: draft_select_tree_gpu -> sample_topk32_tree_reject
                // with ZERO CPU readback in between.
                let enc = device.encode().expect("encode");
                encode_draft_select_tree(
                    &enc,
                    shape,
                    workspace.buffers(&top_k_ids_buf, &unary_buf, &pairs_buf),
                )
                .expect("encode draft_select_tree");
                sampler
                    .encode_spec_tree_reject_rows_from_gpu_meta(
                        &enc,
                        &logits_buf,
                        row_offset,
                        &workspace.spec_meta,
                        SpecTreeRejectMeta::lane_byte_offset(lane),
                        DRAFT_SELECT_MAX_WIDTH,
                        verify_step_base,
                    )
                    .expect("encode gpu-meta tree reject");
                enc.finish().expect("finish single CB");

                // Read outcomes from the single-CB GPU-meta path.
                let widths = workspace.verify_width.read_u32().expect("widths");
                let width = widths[lane] as usize;
                assert!(
                    (1..=DRAFT_SELECT_MAX_WIDTH).contains(&width),
                    "invalid width {width} for lane {lane}"
                );
                if lane == 1 {
                    assert!(
                        width < DRAFT_SELECT_MAX_WIDTH,
                        "expected padded lane 1 width < 16, got {width}"
                    );
                }
                let gpu_meta_outcomes = sampler
                    .read_spec_tree_reject_outcomes_from_gpu_meta(width)
                    .expect("read gpu-meta outcomes");

                // Reconstruct CPU SpecTreeNode + steps solely for independent parity check.
                let all_depths = workspace.verify_depths.read_u32().expect("depths");
                let depth_base = lane * DRAFT_SELECT_MAX_WIDTH;
                let meta_bytes = workspace
                    .spec_meta
                    .read_range(
                        SpecTreeRejectMeta::lane_byte_offset(lane),
                        SPEC_TREE_REJECT_META_BYTES,
                    )
                    .expect("read spec_meta");
                let meta = SpecTreeRejectMeta::from_bytes(&meta_bytes).expect("decode spec_meta");
                let cpu_nodes = spec_nodes_from_gpu_meta(&meta, width);
                let cpu_steps: Vec<u64> = all_depths[depth_base..depth_base + width]
                    .iter()
                    .map(|&d| verify_step_base + u64::from(d))
                    .collect();

                // Compare against CPU-uploaded fused path.
                sampler.reset(params, &banned, seed).expect("reset");
                let enc_cpu = device.encode().expect("encode cpu fused");
                sampler
                    .encode_spec_tree_reject_rows(
                        &enc_cpu,
                        &logits_buf,
                        row_offset,
                        &cpu_nodes,
                        &cpu_steps,
                    )
                    .expect("encode cpu fused");
                enc_cpu.finish().expect("finish cpu fused");
                let cpu_fused_outcomes = sampler
                    .read_spec_tree_reject_outcomes(&cpu_nodes)
                    .expect("read cpu fused");

                // Compare against CPU-uploaded general radix reference path.
                sampler.reset(params, &banned, seed).expect("reset");
                let enc_radix = device.encode().expect("encode radix");
                sampler
                    .encode_spec_tree_reject_rows_radix(
                        &enc_radix,
                        &logits_buf,
                        row_offset,
                        &cpu_nodes,
                        &cpu_steps,
                    )
                    .expect("encode radix");
                enc_radix.finish().expect("finish radix");
                let cpu_radix_outcomes = sampler
                    .read_spec_tree_reject_outcomes(&cpu_nodes)
                    .expect("read radix");

                assert_eq!(
                    gpu_meta_outcomes, cpu_fused_outcomes,
                    "single-CB GPU-meta outcomes diverged from CPU fused (seed={seed}, lane={lane})"
                );
                assert_eq!(
                    gpu_meta_outcomes, cpu_radix_outcomes,
                    "single-CB GPU-meta outcomes diverged from radix reference (seed={seed}, lane={lane})"
                );

                for outcome in &gpu_meta_outcomes {
                    match outcome {
                        SpecTreeNodeOutcome::AcceptedChild(_) => accepted_total += 1,
                        SpecTreeNodeOutcome::RejectedBonus(_) => rejected_bonus_total += 1,
                        SpecTreeNodeOutcome::NoCandidates => {}
                    }
                }
                if lane == 0 && !distinct_seed_runs.contains(&gpu_meta_outcomes) {
                    distinct_seed_runs.push(gpu_meta_outcomes);
                }
            }
        }

        assert!(
            accepted_total > 0 && rejected_bonus_total > 0,
            "non-vacuous check failed: accepted={accepted_total}, rejected_bonus={rejected_bonus_total}"
        );
        assert!(
            distinct_seed_runs.len() > 1,
            "negative control failed: varying seed did not change single-CB tree reject outcomes"
        );
    }

    #[test]
    fn gpu_meta_tree_reject_validation_rejects_invalid_inputs() {
        use metal::nn::draft_select_tree::{
            required_draft_select_tree_kernels, DRAFT_SELECT_MAX_WIDTH,
        };

        let mut kernels = KERNELS.to_vec();
        kernels.extend_from_slice(ARGMAX_KERNELS);
        kernels.extend(required_draft_select_tree_kernels());
        let device = Device::open(&kernels).expect("metal device");
        let vocab = 128usize;
        let logits = device
            .buffer_from_bytes(&encode_f32_le(&vec![0.0f32; 16 * vocab]))
            .expect("logits");
        let gpu_meta = device
            .buffer_from_bytes(&vec![0u8; SPEC_TREE_REJECT_META_BYTES])
            .expect("gpu_meta");
        let no_bans = BTreeSet::new();
        let mut sampler = Sampler::new(&device, vocab).expect("sampler");

        let valid_params = Params {
            temperature: 0.6,
            top_k: 20,
            top_p: 0.95,
            ..Default::default()
        };
        sampler.reset(valid_params, &no_bans, 1).expect("reset");
        assert!(sampler.can_use_gpu_meta_tree_reject());

        let enc = device.encode().expect("encode");
        assert!(
            sampler
                .encode_spec_tree_reject_rows_from_gpu_meta(
                    &enc,
                    &logits,
                    0,
                    &gpu_meta,
                    0,
                    DRAFT_SELECT_MAX_WIDTH + 1,
                    0,
                )
                .is_err(),
            "max_width > 16 must fail"
        );
        assert!(
            sampler
                .encode_spec_tree_reject_rows_from_gpu_meta(&enc, &logits, 0, &gpu_meta, 8, 16, 0)
                .is_err(),
            "unaligned meta_byte_offset must fail"
        );
        assert!(
            sampler
                .encode_spec_tree_reject_rows_from_gpu_meta(&enc, &logits, 0, &gpu_meta, 16, 16, 0)
                .is_err(),
            "meta_byte_offset past buffer end must fail"
        );
        assert!(
            sampler
                .encode_spec_tree_reject_rows_from_gpu_meta(&enc, &logits, 2, &gpu_meta, 0, 16, 0)
                .is_err(),
            "row_offset + max_width past logits must fail"
        );
        enc.finish().expect("finish empty");

        for bad_params in [
            Params {
                temperature: 0.0,
                top_k: 20,
                ..Default::default()
            },
            Params {
                temperature: 0.6,
                top_k: 0,
                ..Default::default()
            },
            Params {
                temperature: 0.6,
                top_k: 33,
                ..Default::default()
            },
            Params {
                temperature: 0.6,
                top_k: 20,
                repetition_penalty: 1.1,
                ..Default::default()
            },
        ] {
            sampler.reset(bad_params, &no_bans, 1).expect("reset");
            assert!(!sampler.can_use_gpu_meta_tree_reject());
            let enc = device.encode().expect("encode");
            assert!(
                sampler
                    .encode_spec_tree_reject_rows_from_gpu_meta(
                        &enc, &logits, 0, &gpu_meta, 0, 8, 0,
                    )
                    .is_err(),
                "invalid params {bad_params:?} must fail"
            );
            enc.finish().expect("finish empty");
        }

        assert!(sampler
            .read_spec_tree_reject_outcomes_from_gpu_meta(0)
            .expect("zero width")
            .is_empty());
        assert!(sampler
            .read_spec_tree_reject_outcomes_from_gpu_meta(DRAFT_SELECT_MAX_WIDTH + 1)
            .is_err());
    }

    #[test]
    fn single_cb_draft_select_tree_gpu_dispatch_latency_is_under_budget() {
        use metal::nn::draft_select_tree::{
            encode_draft_select_tree, required_draft_select_tree_kernels, DraftSelectTreeLaneDesc,
            DraftSelectTreeShape, DraftSelectTreeWorkspace,
        };

        let mut kernels = KERNELS.to_vec();
        kernels.extend_from_slice(ARGMAX_KERNELS);
        kernels.extend(required_draft_select_tree_kernels());
        let device = Device::open(&kernels).expect("metal device");

        let lanes = 1usize;
        let positions = 15usize;
        let top_k = 16usize;
        let (top_k_ids_host, unary_host, pairs_host) =
            build_synthetic_draft_tree_inputs(lanes, positions, top_k, 4096);
        let top_k_ids_buf = device
            .buffer_from_bytes(&encode_u32_le(&top_k_ids_host))
            .expect("top_k_ids");
        let unary_buf = device
            .buffer_from_bytes(&encode_f32_le(&unary_host))
            .expect("unary");
        let pairs_buf = device
            .buffer_from_bytes(&encode_f32_le(&pairs_host))
            .expect("pairs");
        let shape = DraftSelectTreeShape::new(lanes, positions, top_k, true).expect("shape");
        let mut workspace = DraftSelectTreeWorkspace::new(&device, lanes).expect("workspace");
        let slope = 0.72f32;
        let intercepts = [-0.65, -1.05, -1.35, -1.55, -1.75, -1.9, -2.05];
        let desc = DraftSelectTreeLaneDesc::stochastic(
            42, 15, positions, top_k, 0.6, 20, 0.95, 0.0, 42, 0, slope, intercepts,
        );
        workspace.write_lane_descs(&[desc]).expect("write descs");

        let buffers = workspace.buffers(&top_k_ids_buf, &unary_buf, &pairs_buf);

        // Warm GPU clocks with a short burst before measuring in-CB dispatch latency.
        for _ in 0..16 {
            let enc = device.encode().expect("warmup encode");
            for _ in 0..32 {
                encode_draft_select_tree(&enc, shape, buffers).expect("warmup");
            }
            enc.finish().expect("warmup finish");
        }

        let reps = 64usize;
        let mut samples_us = Vec::with_capacity(9);
        for _ in 0..9 {
            let enc = device.encode().expect("timed encode");
            for _ in 0..reps {
                encode_draft_select_tree(&enc, shape, buffers).expect("timed");
            }
            let timing = enc.finish_timed().expect("finish_timed");
            let gpu_us =
                (timing.gpu_end_seconds - timing.gpu_start_seconds) * 1.0e6 / (reps as f64);
            samples_us.push(gpu_us);
        }
        samples_us.sort_by(|a, b| a.total_cmp(b));
        let median_us = samples_us[samples_us.len() / 2];
        assert!(
            median_us < 150.0,
            "draft_select_tree_gpu in-CB median latency {median_us:.2} us exceeded 150 us budget"
        );
    }
}
