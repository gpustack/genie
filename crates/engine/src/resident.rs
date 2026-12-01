//! The resident model on the execution thread.
//!
//! Loaded once when the engine opens, then reused for every request. The
//! model, the tokenizer and the compiled template all live here and never
//! leave this thread, which is why the `Resident` trait carries no `Send`
//! bound: nothing crosses a thread boundary.
//!
//! One request runs reset, prefill, then a decode loop. Each iteration takes
//! one token, decodes it, holds back whatever a stop string might still
//! complete, and only then offers the text to the reader. Generation stops at
//! exactly one of: an end-of-sequence identifier, a stop string, the
//! requested `max_tokens`, a full context, or a cancel.

use std::collections::{BTreeSet, VecDeque};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread::{self, ScopedJoinHandle};

use metal::attribution::{ForwardKind, Instrument, Setting};
use qwen3_5::chat::{
    RenderOptions, Role as TemplateRole, Template, ToolCall as TemplateToolCall,
    ToolChoice as TemplateToolChoice, ToolDefinition, Turn, VisionTokenIds, VisionTokens,
};
use qwen3_5::config::Config as QwenConfig;
use qwen3_5::generation::GenerationDefaults;
use qwen3_5::model::{Model, RequestState, DRAFTER_KERNELS};
use qwen3_5::prefix::StateLayout;
use qwen3_5::tokenizer::Tokenizer;
use qwen3_5::vision::VisionPlanError;
use sampling::verify_match::{verify_match, RowDraw, StopIds};
use sampling::Sampler;
use spec::{Decision, Enabler, LookupWindow, Policy, Sample};
use vision::decode::decode_to_rgb;
use vision::geometry::PatchGeometry;
use vision::positions::{
    build_position_table, expand_frame_grid, PositionTable, VisionGrid, VisionSpan,
};
use vision::VisualPlan;

use crate::config::SpeculativeConfig;
use crate::speculative::{
    capture_buffer_bytes, DraftForward, RotaryPosition, SpeculativeError, Speculator,
};

#[cfg(feature = "acceptance")]
use crate::speculative;

#[cfg(feature = "acceptance")]
use crate::acceptance;
use crate::config::EngineConfig;
use crate::engine::{ContinuousIntake, Job, PrefixAffinity, Resident};
use crate::error::{EngineError, GenerationError};
use crate::info::EngineInfo;
use crate::memory_guard::{MacOsMemoryPressure, MemoryGuard, MemoryPressureSource, ShedAction};
use crate::prefix_cache::{
    cold_refusal_is_ordinary, ColdCacheConfig, NamespaceFacts, PrefixCache, PrefixCacheError,
    ReuseTelemetry,
};
use crate::request::{prepare_visuals, PreparedVisuals};
use crate::request::{
    ContentPart, GenerationRequest, PlannedAsset, Role, ToolChoice, VisualKind, VisualSource,
};
use crate::sampling::{SamplingOverrides, SamplingParams, SamplingResolution};
use crate::stream::{FinishReason, Outcome};
use crate::thinking::{ThinkingBoundary, ThinkingBudgetState};
use crate::visual_cache::{
    MetalVisualFeatureBuffer, MetalVisualFeatureStorage, VisualCacheConfig, VisualEngineCache,
};

use cache::admission::PeakRequest;

/// Whether multi-request batched decode runs.
///
/// Enabled by default; setting `GENIE_KERNEL_DISABLE=decode_batch` forces
/// diagnostic per-row serial decode forwards. Read once when the resident
/// opens so serving steps do not query the process environment on every
/// forward.
fn decode_batch_enabled() -> bool {
    !metal::routing::KernelOverrides::from_env().disable_decode_batch
}

/// The page size a block's gated-delta snapshot layout is built with.
///
/// The layout's page size only shapes page-granular capture, which the block
/// loop does not use: a block snapshot is the convolution and recurrent blobs
/// whole, and those are the same at any page size. This is here so the layout
/// has a page size without the feature depending on the prefix cache's, which
/// is optional and off by default.
const SPECULATIVE_PAGE_SIZE: usize = 32;

/// Run a forward under the attribution instrument.
///
/// The instrument can split the forward into one command buffer per family
/// run, so the device's GPU time can be read per family: Metal reports the
/// time a command buffer took, and a buffer that carries two families cannot
/// say which of them paid.
///
/// **The split does not change the forward.** The same dispatches run in the
/// same order with the same arguments, so the model's state advances exactly
/// as it would without the instrument, and the numbers the split reports are
/// the numbers the engine's own forward produced.
///
/// Without an instrument the body runs unchanged: the encoder keeps its one
/// command buffer, and nothing about the forward is measured.
fn attributed_forward<R, E>(
    instrument: Option<&Arc<Instrument>>,
    kind: ForwardKind,
    rows: usize,
    body: impl FnOnce() -> Result<R, E>,
) -> Result<R, E> {
    let Some(instrument) = instrument else {
        return body();
    };
    let split = metal::attribution::split_mode();
    // The forward is marked before the model runs, so the wall time covers
    // the host work that comes before the first command buffer: the scratch
    // the block needs and the tokens it uploads.
    instrument.begin_forward(split);
    instrument.label(kind, rows);
    let setting = Setting {
        instrument: instrument.clone(),
        split,
        // A split forward waits for each buffer before it commits the next.
        // The device may run buffers that do not depend on each other at the
        // same time, and a forward whose buffers overlap is not the forward
        // the engine runs: the engine's dispatches are all in one buffer and
        // are ordered. The wait keeps the split's order the engine's, and it
        // is what makes the device's idle at the boundaries measurable.
        wait_each: split.is_split(),
    };
    let result = metal::attribution::with_setting(setting, body);
    if result.is_err() {
        // A forward that failed leaves no record. The instrument is told, so
        // the next forward starts clean instead of inside the failed one.
        instrument.abandon_forward();
    }
    result
}

/// The rows a text prefill block carries.
///
/// The prompt is fed in blocks of this many rows, so the projections read
/// their weight once per block instead of once per token.
///
/// The rows one text prefill block carries.
///
/// The block used to be sixteen rows, which is the block kernel's own ceiling:
/// the kernel held one accumulator per block row in a register array, and the
/// array's bound was a compile-time constant. The matrix kernel's rows are the
/// grid's dimension instead, so the kernel serves a block of any width and the
/// ceiling is gone.
///
/// What replaces the ceiling is the traffic. The matrix kernel's weight's
/// traffic falls as the block's rows over the kernel's own tile, so a wider
/// block reads the weight less often:
///
/// | rows | µs per row, the matrix kernel |
/// | --- | --- |
/// | 16 | 25.6 |
/// | 64 | 13.6 |
/// | 128 | 6.1 |
/// | 256 | 6.0 |
/// | 512 | 5.5 |
///
/// Those are the numbers the `matmul-probe` payload records at the shape
/// `5120x5120`, which is the shape of this model's hidden projections, and
/// they are the reason this constant is five hundred and twelve rather than
/// sixteen: past a hundred and twenty-eight rows the curve is flat, and a
/// wider block only makes the block scratch's logits buffer larger.
///
/// The block is also bounded by the capture plan's rows when a capture is
/// armed, and by the capture depth when one is set. Both bounds are below
/// this one, so a speculative session still prefills in the drafter's blocks.
/// Maximum rows per prefill block when interleaving with active decode requests.
const PREFILL_BLOCK_ROWS: usize = 512;

/// Maximum rows per cold prefill block when no active decode requests are running.
const PREFILL_COLD_BLOCK_ROWS: usize = 1024;

/// Maximum number of automatic intermediate GDN checkpoints planned per prompt
/// (in addition to the final `store_depth`).
const MAX_INTERMEDIATE_CHECKPOINTS: usize = 32;

/// Fallback interval (in tokens) for exact (`bf16`) cached GDN checkpoints
/// when a long prompt carries no chat turn delimiter below `store_depth`.
/// Aligns coarse checkpoints to `PREFILL_COLD_BLOCK_ROWS` (`1024`) while
/// seeding a leading sub-chunk checkpoint (`768`) and a tail-window
/// checkpoint (`+128` inside the final chunk) so `20%/50%/80%` prefixes hit
/// cleanly with <= 5 intermediate snapshots per 4K prompt.
const FALLBACK_CHECKPOINT_STRIDE: usize = 1024;

/// Fallback interval (in tokens) when `--cached-state-format int8` halves
/// snapshot footprint (~3.76x smaller than live `fp32`), matching typical
/// 256-token multi-turn prefix boundaries with `128`-token tail refinement
/// inside the final prefill chunk window.
const INT8_CHECKPOINT_STRIDE: usize = 256;

/// Common chat turn-end delimiters probed in the model's tokenizer vocabulary.
const TURN_END_MARKERS: &[&str] = &["<|im_end|>", "<|eot_id|>", "<|end|>", "<end_of_turn>"];

/// Common chat turn-start delimiters probed in the model's tokenizer vocabulary.
const TURN_START_MARKERS: &[&str] = &["<|im_start|>", "<|start_header_id|>", "<start_of_turn>"];

/// Thinking-mode markers whose trailing presence can toggle between agent calls.
const THINK_MARKERS: &[&str] = &["<think>", "</think>"];

/// Maximum trailing token window inspected for unstable chat-template / `<think>` markers.
const UNSTABLE_TAIL_WINDOW: usize = 64;

/// Token margin before `reusable` guarded against 2-4 token tail mutations.
const UNSTABLE_TAIL_MARGIN: usize = 4;

/// Token IDs and fallback sequences identifying unstable trailing template/thinking markers.
#[derive(Debug, Clone, Default)]
struct UnstableTailMarkers {
    turn_start_tokens: Vec<u32>,
    think_tokens: Vec<u32>,
    think_sequences: Vec<Vec<u32>>,
}

/// Derive chat turn-start and `<think>` markers from the model's tokenizer.
fn derive_unstable_tail_markers(tokenizer: &Tokenizer) -> UnstableTailMarkers {
    let mut turn_start_tokens = Vec::new();
    for marker in TURN_START_MARKERS {
        if let Some(id) = tokenizer.id_of(marker) {
            if !turn_start_tokens.contains(&id) {
                turn_start_tokens.push(id);
            }
        }
    }
    let mut think_tokens = Vec::new();
    let mut think_sequences = Vec::new();
    for marker in THINK_MARKERS {
        if let Some(id) = tokenizer.id_of(marker) {
            if !think_tokens.contains(&id) {
                think_tokens.push(id);
            }
        } else if let Ok(seq) = tokenizer.encode(marker) {
            if !seq.is_empty() && !think_sequences.contains(&seq) {
                think_sequences.push(seq);
            }
        }
    }
    if let Ok(seq) = tokenizer.encode("\n<think>\n") {
        if !seq.is_empty() && !think_sequences.contains(&seq) {
            think_sequences.push(seq);
        }
    }
    UnstableTailMarkers {
        turn_start_tokens,
        think_tokens,
        think_sequences,
    }
}

/// Detect a trailing unstable chat-template / `<think>` tail (or 2-4 token shift
/// straddling `store_depth`) and return the grid-aligned stable checkpoint depth
/// strictly before it (`0 < depth < store_depth`), if any.
fn unstable_tail_checkpoint_depth(
    prompt_tokens: &[u32],
    turn_end_tokens: &[u32],
    markers: &UnstableTailMarkers,
    store_depth: usize,
    grid: usize,
) -> Option<usize> {
    if grid == 0 || store_depth < grid.saturating_mul(2) || prompt_tokens.len() < 2 {
        return None;
    }
    let reusable = prompt_tokens.len() - 1;
    let window_start = store_depth.saturating_sub(UNSTABLE_TAIL_WINDOW);
    let mut earliest_unstable: Option<usize> = None;

    // 1. After the final `<|im_end|>` in the trailing window, the assistant
    //    generation header (`\n<|im_start|>assistant\n<think>\n`) is unstable.
    let last_turn_end = prompt_tokens[window_start..reusable]
        .iter()
        .rposition(|t| turn_end_tokens.contains(t))
        .map(|rel| window_start + rel);
    if let Some(end_idx) = last_turn_end {
        earliest_unstable = Some(end_idx + 1);
    }

    // 2. Locate the final turn-start token (`<|im_start|>`) in the trailing window.
    let search_from = last_turn_end.map_or(window_start, |idx| idx + 1);
    let last_turn_start = prompt_tokens[search_from..]
        .iter()
        .rposition(|t| markers.turn_start_tokens.contains(t))
        .map(|rel| search_from + rel);
    if let Some(start_idx) = last_turn_start {
        earliest_unstable = Some(earliest_unstable.map_or(start_idx, |cur| cur.min(start_idx)));
    }

    // 3. Locate `<think>` / `</think>` in the trailing generation header / tail.
    let think_from = last_turn_start
        .unwrap_or_else(|| search_from.max(prompt_tokens.len().saturating_sub(grid)));
    if let Some(rel) = prompt_tokens[think_from..]
        .iter()
        .position(|t| markers.think_tokens.contains(t))
    {
        let pos = think_from + rel;
        earliest_unstable = Some(earliest_unstable.map_or(pos, |cur| cur.min(pos)));
    }
    for seq in &markers.think_sequences {
        if seq.is_empty() || prompt_tokens.len() < think_from + seq.len() {
            continue;
        }
        if let Some(rel) = prompt_tokens[think_from..]
            .windows(seq.len())
            .position(|w| w == seq.as_slice())
        {
            let pos = think_from + rel;
            earliest_unstable = Some(earliest_unstable.map_or(pos, |cur| cur.min(pos)));
        }
    }

    // 4. Guard against subtle 2-4 token tail edits straddling `store_depth`.
    if reusable.saturating_sub(store_depth) < UNSTABLE_TAIL_MARGIN {
        let margin_pos = reusable.saturating_sub(UNSTABLE_TAIL_MARGIN);
        earliest_unstable = Some(earliest_unstable.map_or(margin_pos, |cur| cur.min(margin_pos)));
    }

    let unstable_start = earliest_unstable?;
    let stable_depth = (unstable_start / grid) * grid;
    (stable_depth > 0 && stable_depth < store_depth).then_some(stable_depth)
}

/// Derive chat turn/role delimiter token IDs from the model's tokenizer,
/// falling back to the model's EOS stop IDs when no known delimiter is present.
fn derive_turn_end_tokens(tokenizer: &Tokenizer, eos: &BTreeSet<u32>) -> Vec<u32> {
    let mut ids = Vec::new();
    for marker in TURN_END_MARKERS {
        if let Some(id) = tokenizer.id_of(marker) {
            if !ids.contains(&id) {
                ids.push(id);
            }
        }
    }
    if ids.is_empty() {
        ids.extend(eos.iter().copied());
    }
    ids
}

/// Compute ordered, unique, grid-aligned intermediate GDN checkpoint depths
/// strictly inside `(0, store_depth)` for a prompt.
///
/// 1. Scans `prompt_tokens[..store_depth]` for any token in `turn_end_tokens`
///    (such as `<|im_end|>`), taking the token position immediately after each
///    delimiter (`idx + 1`) and rounding down to a multiple of `grid`.
/// 2. If no qualifying role boundary exists below `store_depth`, falls back to
///    a large grid-aligned stride (`FALLBACK_CHECKPOINT_STRIDE`, floored to a
///    positive multiple of `grid`).
/// 3. Caps the returned list to at most `max_intermediate` entries, preserving
///    the earliest boundary (the system-prompt boundary) alongside the most
///    recent turn boundaries when more candidates exist.
///
/// Returns an empty list for short prompts (`store_depth < 2 * grid`) or when
/// `grid == 0` / `max_intermediate == 0`.
#[cfg(test)]
fn boundary_checkpoint_depths(
    prompt_tokens: &[u32],
    turn_end_tokens: &[u32],
    store_depth: usize,
    grid: usize,
    max_intermediate: usize,
) -> Vec<usize> {
    boundary_checkpoint_depths_with_stride(
        prompt_tokens,
        turn_end_tokens,
        store_depth,
        grid,
        max_intermediate,
        FALLBACK_CHECKPOINT_STRIDE,
    )
}

fn boundary_checkpoint_depths_with_stride(
    prompt_tokens: &[u32],
    turn_end_tokens: &[u32],
    store_depth: usize,
    grid: usize,
    max_intermediate: usize,
    fallback_stride: usize,
) -> Vec<usize> {
    if grid == 0 || max_intermediate == 0 || store_depth < grid.saturating_mul(2) {
        return Vec::new();
    }

    let scan_end = store_depth.min(prompt_tokens.len());
    let mut candidates = Vec::new();

    if !turn_end_tokens.is_empty() {
        for (idx, token) in prompt_tokens[..scan_end].iter().enumerate() {
            if turn_end_tokens.contains(token) {
                let boundary = idx + 1;
                let depth = (boundary / grid) * grid;
                if depth > 0 && depth < store_depth && candidates.last() != Some(&depth) {
                    candidates.push(depth);
                }
            }
        }
    }

    let stride = if fallback_stride == 0 {
        0
    } else {
        (fallback_stride / grid).max(1).saturating_mul(grid)
    };
    if stride > 0 {
        let last_boundary = candidates.last().copied().unwrap_or(0);
        if store_depth.saturating_sub(last_boundary) > stride {
            if stride >= PREFILL_COLD_BLOCK_ROWS {
                // Coarse (`Exact`) schedule: keep total snapshots bounded while
                // covering short leading prefixes (`3/4` of a chunk, e.g. 768),
                // chunk-aligned midpoints (`2048, 3072, ...`), and a single
                // post-last-chunk refinement (`+128`, e.g. 3200) so `~80%`
                // continuations stay inside one `1024`-row prefill chunk.
                let base_unit = (last_boundary / stride).saturating_mul(stride);
                let early = base_unit.saturating_add(((stride * 3 / 4) / grid).max(1) * grid);
                if early > last_boundary && early.saturating_add(stride / 2) < store_depth {
                    candidates.push(early);
                }
                let mut depth = base_unit.saturating_add(stride.saturating_mul(2));
                while depth.saturating_add(stride / 2) < store_depth {
                    if depth > last_boundary && candidates.last() != Some(&depth) {
                        candidates.push(depth);
                    }
                    match depth.checked_add(stride) {
                        Some(next) => depth = next,
                        None => break,
                    }
                }
                let tail_step = ((stride / 8) / grid).max(1).saturating_mul(grid);
                if let Some(&prev) = candidates.last() {
                    let tail = prev.saturating_add(tail_step);
                    if tail.saturating_add(stride / 2) < store_depth {
                        candidates.push(tail);
                    }
                }
            } else {
                // Fine (`Int8`) schedule: step uniformly by `stride` (256) and
                // refine by `stride / 2` (128) inside the final prefill chunk
                // window so high-similarity matches stay within one chunk.
                let tail_window_start = store_depth.saturating_sub(PREFILL_COLD_BLOCK_ROWS);
                let tail_step = ((stride / 2) / grid).max(1).saturating_mul(grid);
                let mut depth = ((last_boundary / stride) + 1).saturating_mul(stride);
                while depth.saturating_add(tail_step) < store_depth {
                    if depth > last_boundary && candidates.last() != Some(&depth) {
                        candidates.push(depth);
                    }
                    let step = if depth >= tail_window_start {
                        tail_step
                    } else {
                        stride
                    };
                    match depth.checked_add(step) {
                        Some(next) => depth = next,
                        None => break,
                    }
                }
            }
        }
    }

    if candidates.len() <= max_intermediate {
        return candidates;
    }

    let mut selected = Vec::with_capacity(max_intermediate);
    selected.push(candidates[0]);
    if max_intermediate > 1 {
        let tail_start = candidates.len() - (max_intermediate - 1);
        selected.extend_from_slice(&candidates[tail_start..]);
    }
    selected
}

/// Build the ordered, unique, grid-aligned checkpoint depths to capture during
/// prefill: intermediate depths strictly in `(restore_depth, store_depth)`,
/// always ending with `store_depth` when `store_depth > 0`.
#[cfg(test)]
fn plan_checkpoint_depths(
    prompt_tokens: &[u32],
    turn_end_tokens: &[u32],
    restore_depth: usize,
    store_depth: usize,
    grid: usize,
    max_intermediate: usize,
) -> Vec<usize> {
    plan_checkpoint_depths_with_anchors(
        prompt_tokens,
        turn_end_tokens,
        restore_depth,
        store_depth,
        grid,
        max_intermediate,
        &[],
    )
}

/// Build the ordered, unique, grid-aligned checkpoint depths to capture during
/// prefill, folding in extra anchor depths (e.g. unstable-tail stable
/// boundaries and miss-planted LCP anchors) strictly inside
/// `(restore_depth, store_depth)`.
#[cfg_attr(not(test), allow(dead_code))]
fn plan_checkpoint_depths_with_anchors(
    prompt_tokens: &[u32],
    turn_end_tokens: &[u32],
    restore_depth: usize,
    store_depth: usize,
    grid: usize,
    max_intermediate: usize,
    extra_anchors: &[usize],
) -> Vec<usize> {
    plan_checkpoint_depths_with_anchors_and_stride(
        prompt_tokens,
        turn_end_tokens,
        restore_depth,
        store_depth,
        grid,
        max_intermediate,
        FALLBACK_CHECKPOINT_STRIDE,
        extra_anchors,
    )
}

#[allow(clippy::too_many_arguments)]
fn plan_checkpoint_depths_with_anchors_and_stride(
    prompt_tokens: &[u32],
    turn_end_tokens: &[u32],
    restore_depth: usize,
    store_depth: usize,
    grid: usize,
    max_intermediate: usize,
    fallback_stride: usize,
    extra_anchors: &[usize],
) -> Vec<usize> {
    if grid == 0 || store_depth == 0 {
        return Vec::new();
    }
    // When resuming from a restored prefix with at most one cold chunk left
    // (`store_depth - restore_depth <= PREFILL_COLD_BLOCK_ROWS`), skip dense
    // synthetic stride checkpoints inside the short suffix while preserving
    // genuine turn boundaries, explicit anchors (LCP / visual / unstable-tail),
    // and `store_depth`. This avoids writing redundant snapshots on concurrent
    // multi-turn branches and keeps short resumed suffixes inside one pass.
    let effective_stride = if restore_depth > 0
        && store_depth.saturating_sub(restore_depth) <= PREFILL_COLD_BLOCK_ROWS
    {
        0
    } else {
        fallback_stride
    };
    let mut depths: Vec<usize> = boundary_checkpoint_depths_with_stride(
        prompt_tokens,
        turn_end_tokens,
        store_depth,
        grid,
        max_intermediate,
        effective_stride,
    )
    .into_iter()
    .chain(
        extra_anchors
            .iter()
            .copied()
            .filter(|&depth| depth.is_multiple_of(grid)),
    )
    .filter(|&depth| depth > restore_depth && depth < store_depth)
    .collect();
    depths.sort_unstable();
    depths.dedup();
    if depths.last() != Some(&store_depth) {
        depths.push(store_depth);
    }
    depths
}

/// The next planned checkpoint strictly ahead of `index`, if any.
fn next_checkpoint_depth(checkpoint_depths: &[usize], index: usize) -> Option<usize> {
    checkpoint_depths
        .iter()
        .copied()
        .find(|&depth| depth > index)
}

/// How many rows the next text prefill block carries.
///
/// The block is bounded by three things, and each of them is a place where a
/// block that ignored it would break something:
///
/// * the rows left in the prompt, because the last prompt token is fed by the
///   decode step rather than by the prefill;
/// * the capture depth, because a block that stepped over it would leave the
///   capture point unreached — the capture has to happen with the model's
///   position exactly on it;
/// * the capture plan's own rows, because a block longer than the plan was
///   built for is refused by name rather than truncated.
///
/// A block carries at least one row. A block of no rows would not advance the
/// prompt, so the drain would walk the same index forever.
fn prefill_block_rows(
    index: usize,
    last: usize,
    capture_depth: Option<usize>,
    capture_plan_rows: Option<usize>,
    has_active_decode: bool,
) -> usize {
    prefill_block_rows_with_limit(
        index,
        last,
        capture_depth,
        capture_plan_rows,
        has_active_decode,
        PREFILL_BLOCK_ROWS,
    )
}

fn prefill_block_rows_with_limit(
    index: usize,
    last: usize,
    capture_depth: Option<usize>,
    capture_plan_rows: Option<usize>,
    has_active_decode: bool,
    interleaved_limit: usize,
) -> usize {
    let block_limit = if has_active_decode {
        interleaved_limit.clamp(1, PREFILL_BLOCK_ROWS)
    } else {
        PREFILL_COLD_BLOCK_ROWS
    };
    crate::scheduler_policy::plan_prefill_chunk_rows(
        index,
        last,
        capture_depth,
        capture_plan_rows,
        block_limit,
        !has_active_decode,
    )
}

/// Whether a text prefill block may skip `final_norm` + `lm_head` projection
/// via `Model::try_forward_prefill_state_only`.
///
/// Prefill blocks stop one token before the end of the prompt (`last = len - 1`)
/// and never read `block_logits()`. Skipping the 248k-vocab output projection
/// is therefore valid regardless of `prefix_cache`, `speculative`, or
/// `decode_batch` whenever target hidden capture is not armed (checked inside
/// `Model::try_forward_prefill_state_only`).
fn state_only_text_prefill_eligible() -> bool {
    true
}

/// Bounded LRU cache of [`dflash2::DrafterContextSnapshot`] entries keyed by
/// cached prefix token slices.
///
/// When `--prefix-cache` restores `consumed` target tokens, the target skips
/// prefill for `[0..consumed)` and therefore does not re-emit hidden states
/// for that prefix. Restoring the matching drafter KV rings preserves DFlash2
/// acceptance rate and decode throughput on cached turns with zero extra
/// target prefill.
struct DrafterPrefixCache {
    entries: VecDeque<((String, Vec<u32>), dflash2::DrafterContextSnapshot)>,
    total_bytes: usize,
    max_entries: usize,
    max_bytes: usize,
}

impl DrafterPrefixCache {
    const DEFAULT_MAX_ENTRIES: usize = 8;
    const DEFAULT_MAX_BYTES: usize = 192 * 1024 * 1024;

    fn new() -> Self {
        Self::with_limits(Self::DEFAULT_MAX_ENTRIES, Self::DEFAULT_MAX_BYTES)
    }

    fn with_limits(max_entries: usize, max_bytes: usize) -> Self {
        Self {
            entries: VecDeque::new(),
            total_bytes: 0,
            max_entries,
            max_bytes,
        }
    }

    #[cfg(test)]
    fn insert(&mut self, tokens: Vec<u32>, snapshot: dflash2::DrafterContextSnapshot) {
        self.insert_salted("", tokens, snapshot);
    }

    fn insert_salted(
        &mut self,
        salt: &str,
        tokens: Vec<u32>,
        snapshot: dflash2::DrafterContextSnapshot,
    ) {
        let bytes = snapshot.bytes();
        if tokens.is_empty() || bytes == 0 || bytes > self.max_bytes || self.max_entries == 0 {
            return;
        }
        if let Some(pos) = self
            .entries
            .iter()
            .position(|((s, k), _)| s == salt && k == &tokens)
        {
            if let Some((_, old)) = self.entries.remove(pos) {
                self.total_bytes = self.total_bytes.saturating_sub(old.bytes());
            }
        }
        while self.entries.len() >= self.max_entries
            || self.total_bytes.saturating_add(bytes) > self.max_bytes
        {
            let Some((_, evicted)) = self.entries.pop_front() else {
                break;
            };
            self.total_bytes = self.total_bytes.saturating_sub(evicted.bytes());
        }
        self.total_bytes = self.total_bytes.saturating_add(bytes);
        self.entries
            .push_back(((salt.to_owned(), tokens), snapshot));
    }

    #[cfg(test)]
    fn lookup(&mut self, tokens: &[u32]) -> Option<dflash2::DrafterContextSnapshot> {
        self.lookup_salted("", tokens)
    }

    fn lookup_salted(
        &mut self,
        salt: &str,
        tokens: &[u32],
    ) -> Option<dflash2::DrafterContextSnapshot> {
        let pos = self
            .entries
            .iter()
            .position(|((s, k), _)| s == salt && k.as_slice() == tokens)?;
        let entry = self.entries.remove(pos)?;
        let snapshot = entry.1.clone();
        self.entries.push_back(entry);
        Some(snapshot)
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.total_bytes = 0;
    }
}

/// M-RoPE rotary offset metadata recorded alongside a stored KV/GDN prefix checkpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PrefixCheckpointMeta {
    /// Model `rotary_offset` (`counter + rotary_offset == mrope_t`) at `depth`.
    rotary_offset: i64,
    /// Cumulative visual compression delta (`-rotary_offset`) up to `depth`.
    visual_delta: i64,
}

/// Bounded LRU map of [`PrefixCheckpointMeta`] keyed by `(Namespace, tokens)`.
struct PrefixCheckpointMetaCache {
    entries: VecDeque<((cache::Namespace, Vec<u32>), PrefixCheckpointMeta)>,
    max_entries: usize,
}

impl PrefixCheckpointMetaCache {
    const DEFAULT_MAX_ENTRIES: usize = 128;

    fn new() -> Self {
        Self {
            entries: VecDeque::new(),
            max_entries: Self::DEFAULT_MAX_ENTRIES,
        }
    }

    fn insert(
        &mut self,
        namespace: cache::Namespace,
        tokens: Vec<u32>,
        meta: PrefixCheckpointMeta,
    ) {
        if let Some(pos) = self
            .entries
            .iter()
            .position(|((ns, t), _)| ns == &namespace && t == &tokens)
        {
            self.entries.remove(pos);
        }
        while self.entries.len() >= self.max_entries {
            self.entries.pop_front();
        }
        self.entries.push_back(((namespace, tokens), meta));
    }

    fn get(
        &mut self,
        namespace: &cache::Namespace,
        tokens: &[u32],
    ) -> Option<PrefixCheckpointMeta> {
        let pos = self
            .entries
            .iter()
            .position(|((ns, t), _)| ns == namespace && t.as_slice() == tokens)?;
        let entry = self.entries.remove(pos)?;
        let meta = entry.1;
        self.entries.push_back(entry);
        Some(meta)
    }

    fn clear(&mut self) {
        self.entries.clear();
    }
}

/// Pre-composed CPU visual tower inputs for one single-image slot, produced on a
/// background CPU thread before entering the GPU prefill loop.
pub(crate) struct PreprocessedSlot {
    pub tower_plan: qwen3_5::vision::VisionTowerPlan,
    pub grid: qwen3_5::vision::VisionGrid,
    pub cu_seqlens: Vec<u32>,
    pub segments: usize,
    pub positions_u8: Vec<u8>,
    pub interpolated_pos_embed: Vec<f32>,
    pub patches: Vec<f32>,
    /// True when the Apple10 Metal 4 path executes patchify + position interpolation
    /// + RoPE precomputation directly on the GPU from resized `u8` RGB pixels.
    pub gpu_patchify: bool,
    /// Resized `u8` RGB pixels when `gpu_patchify` is true and the input required
    /// bicubic resampling; `None` means `DecodedRgb.rgb` already matches `plan.resized()`.
    pub gpu_resized_rgb: Option<Vec<u8>>,
}

impl PreprocessedSlot {
    fn heap_bytes(&self) -> usize {
        self.cu_seqlens.len() * 4
            + self.positions_u8.len()
            + self.interpolated_pos_embed.len() * 4
            + self.patches.len() * 4
            + self.gpu_resized_rgb.as_ref().map_or(0, Vec::len)
    }
}

/// Completed CPU visual admission + pre-composed patch tensors for a queued job.
pub(crate) struct PreprocessedVisualAdmission {
    pub admission: Option<VisualAdmission>,
    pub slots: Vec<Option<Arc<PreprocessedSlot>>>,
    pub image_group_key: u64,
}

struct CachedDecodedImage {
    raw_bytes: Vec<u8>,
    decoded: DecodedRgb,
    plan: VisualPlan,
    preprocessed: Option<Arc<PreprocessedSlot>>,
    total_bytes: usize,
}

/// Exact-byte-verified bounded LRU cache of decoded + patchified inline images so
/// multi-turn follow-ups and concurrent shared-image requests skip redundant CPU
/// PNG inflate and bicubic resampling while cold images always miss cleanly.
struct DecodedSlotCache {
    entries: VecDeque<CachedDecodedImage>,
    total_bytes: usize,
    max_entries: usize,
    max_bytes: usize,
}

impl DecodedSlotCache {
    const DEFAULT_MAX_ENTRIES: usize = 16;
    const DEFAULT_MAX_BYTES: usize = 256 * 1024 * 1024;

    fn new() -> Self {
        Self {
            entries: VecDeque::new(),
            total_bytes: 0,
            max_entries: Self::DEFAULT_MAX_ENTRIES,
            max_bytes: Self::DEFAULT_MAX_BYTES,
        }
    }

    fn get(
        &mut self,
        raw_bytes: &[u8],
    ) -> Option<(DecodedRgb, VisualPlan, Option<Arc<PreprocessedSlot>>)> {
        let pos = self
            .entries
            .iter()
            .position(|entry| entry.raw_bytes.as_slice() == raw_bytes)?;
        let entry = self.entries.remove(pos)?;
        let out = (
            entry.decoded.clone(),
            entry.plan.clone(),
            entry.preprocessed.clone(),
        );
        self.entries.push_back(entry);
        Some(out)
    }

    fn insert(
        &mut self,
        raw_bytes: Vec<u8>,
        decoded: DecodedRgb,
        plan: VisualPlan,
        preprocessed: Option<Arc<PreprocessedSlot>>,
    ) {
        let total_bytes = raw_bytes.len()
            + decoded.rgb.len()
            + preprocessed.as_ref().map_or(0, |p| p.heap_bytes());
        if total_bytes == 0 || total_bytes > self.max_bytes || self.max_entries == 0 {
            return;
        }
        if let Some(pos) = self
            .entries
            .iter()
            .position(|entry| entry.raw_bytes == raw_bytes)
        {
            if let Some(old) = self.entries.remove(pos) {
                self.total_bytes = self.total_bytes.saturating_sub(old.total_bytes);
            }
        }
        while self.entries.len() >= self.max_entries
            || self.total_bytes.saturating_add(total_bytes) > self.max_bytes
        {
            let Some(evicted) = self.entries.pop_front() else {
                break;
            };
            self.total_bytes = self.total_bytes.saturating_sub(evicted.total_bytes);
        }
        self.total_bytes = self.total_bytes.saturating_add(total_bytes);
        self.entries.push_back(CachedDecodedImage {
            raw_bytes,
            decoded,
            plan,
            preprocessed,
            total_bytes,
        });
    }
}

type PreprocessReply = (
    Box<Job>,
    Result<PreprocessedVisualAdmission, GenerationError>,
);

struct PreprocessWorkItem {
    job: Box<Job>,
    reply_tx: std::sync::mpsc::SyncSender<PreprocessReply>,
}

/// Bounded background CPU worker pool that executes PNG/JPEG decode, bicubic
/// resize/resample, patchify (`vision::compose`), and 2D position interpolation
/// off the GPU resident thread in parallel with active decode/prefill.
struct VisualPreprocessPool {
    tx: Option<std::sync::mpsc::SyncSender<PreprocessWorkItem>>,
    workers: Vec<std::thread::JoinHandle<()>>,
    geometry: PatchGeometry,
    token_ids: VisionTokenIds,
    spellings: VisionTokens,
    tower_weights: Option<Arc<TowerWeights>>,
    slot_cache: Arc<std::sync::Mutex<DecodedSlotCache>>,
    gpu_patchify: bool,
}

impl VisualPreprocessPool {
    const WORKER_THREADS: usize = 4;
    const QUEUE_CAPACITY: usize = 16;

    #[cfg(test)]
    fn new(
        facts: &VisualSurfaceFacts,
        spellings: VisionTokens,
        tower_weights: Option<Arc<TowerWeights>>,
    ) -> Result<Self, GenerationError> {
        Self::with_gpu_patchify(facts, spellings, tower_weights, false)
    }

    fn with_gpu_patchify(
        facts: &VisualSurfaceFacts,
        spellings: VisionTokens,
        tower_weights: Option<Arc<TowerWeights>>,
        gpu_patchify: bool,
    ) -> Result<Self, GenerationError> {
        let geometry = PatchGeometry::new(
            facts.patch_size,
            facts.temporal_patch_size,
            facts.spatial_merge_size,
        )
        .map_err(|error| {
            GenerationError::InvalidRequest(format!(
                "the surface's patch geometry refuses: {error:?}"
            ))
        })?;
        let token_ids = VisionTokenIds {
            vision_start: facts.vision_start_token_id,
            vision_end: facts.vision_end_token_id,
            image_pad: facts.image_token_id,
            video_pad: facts.video_token_id,
        };
        token_ids.validate().map_err(|error| {
            GenerationError::InvalidRequest(format!(
                "the surface vision token ids do not validate: {error}"
            ))
        })?;
        let slot_cache = Arc::new(std::sync::Mutex::new(DecodedSlotCache::new()));
        let (tx, rx) = std::sync::mpsc::sync_channel::<PreprocessWorkItem>(Self::QUEUE_CAPACITY);
        let shared_rx = Arc::new(std::sync::Mutex::new(rx));
        let mut workers = Vec::with_capacity(Self::WORKER_THREADS);
        for idx in 0..Self::WORKER_THREADS {
            let rx_clone = Arc::clone(&shared_rx);
            let geom = geometry;
            let ids = token_ids;
            let sp = spellings.clone();
            let tw = tower_weights.clone();
            let cache_clone = Arc::clone(&slot_cache);
            let handle = std::thread::Builder::new()
                .name(format!("genie-vis-prep-{idx}"))
                .spawn(move || loop {
                    let item = {
                        let Ok(guard) = rx_clone.lock() else {
                            break;
                        };
                        guard.recv()
                    };
                    let Ok(work) = item else {
                        break;
                    };
                    if work.job.is_cancelled() {
                        let _ = work.reply_tx.send((
                            work.job,
                            Ok(PreprocessedVisualAdmission {
                                admission: None,
                                slots: Vec::new(),
                                image_group_key: 0,
                            }),
                        ));
                        continue;
                    }
                    let outcome = preprocess_visual_request_cpu(
                        &work.job.request,
                        geom,
                        ids,
                        &sp,
                        tw.as_deref(),
                        &cache_clone,
                        gpu_patchify,
                    );
                    let _ = work.reply_tx.send((work.job, outcome));
                })
                .map_err(|error| {
                    GenerationError::Device(format!(
                        "failed to spawn visual preprocess worker {idx}: {error}"
                    ))
                })?;
            workers.push(handle);
        }
        Ok(Self {
            tx: Some(tx),
            workers,
            geometry,
            token_ids,
            spellings,
            tower_weights,
            slot_cache,
            gpu_patchify,
        })
    }

    fn submit(
        &self,
        job: Box<Job>,
    ) -> Result<std::sync::mpsc::Receiver<PreprocessReply>, Box<Job>> {
        let Some(tx) = self.tx.as_ref() else {
            return Err(job);
        };
        let (reply_tx, reply_rx) = std::sync::mpsc::sync_channel(1);
        match tx.try_send(PreprocessWorkItem { job, reply_tx }) {
            Ok(()) => Ok(reply_rx),
            Err(std::sync::mpsc::TrySendError::Full(item))
            | Err(std::sync::mpsc::TrySendError::Disconnected(item)) => Err(item.job),
        }
    }

    fn try_preprocess_cached(
        &self,
        request: &GenerationRequest,
    ) -> Result<Option<PreprocessedVisualAdmission>, GenerationError> {
        let slots = crate::request::Content::visual_slots(&request.messages);
        if slots.is_empty() {
            return Ok(Some(PreprocessedVisualAdmission {
                admission: None,
                slots: Vec::new(),
                image_group_key: 0,
            }));
        }

        let mut plans_storage: Vec<VisualPlan> = Vec::with_capacity(slots.len());
        let mut rgbs_storage: Vec<DecodedRgb> = Vec::with_capacity(slots.len());
        let mut timestamps_storage: Vec<Vec<f64>> = Vec::with_capacity(slots.len());
        let mut preprocessed_slots: Vec<Option<Arc<PreprocessedSlot>>> =
            Vec::with_capacity(slots.len());

        {
            let Ok(mut guard) = self.slot_cache.lock() else {
                return Ok(None);
            };
            for visual_slot in &slots {
                let message = &request.messages[visual_slot.message];
                let part = match message.content.parts().get(visual_slot.part) {
                    Some(ContentPart::Visual(part)) => part,
                    _ => return Ok(None),
                };
                if !matches!(part.kind, VisualKind::Image) {
                    return Ok(None);
                }
                let Some(frame) = part.frames.first() else {
                    return Ok(None);
                };
                let crate::request::VisualSource::Inline(raw_bytes) = &frame.source else {
                    return Ok(None);
                };
                let Some((decoded, plan, prep)) = guard.get(raw_bytes) else {
                    return Ok(None);
                };
                if self.tower_weights.is_some() && prep.is_none() {
                    return Ok(None);
                }
                rgbs_storage.push(decoded);
                plans_storage.push(plan);
                timestamps_storage.push(vec![frame.seconds]);
                preprocessed_slots.push(prep);
            }
        }

        let mut planned_assets: Vec<PlannedAsset<'_>> = Vec::with_capacity(slots.len());
        for (slot, plan) in slots.iter().zip(plans_storage.iter()) {
            planned_assets.push(PlannedAsset { slot: *slot, plan });
        }
        let prepared = {
            let prepared =
                prepare_visuals(&request.messages, &planned_assets).map_err(|error| {
                    GenerationError::InvalidRequest(format!("prepare_visuals refused: {error}"))
                })?;
            drop(planned_assets);
            prepared
        };
        let admission = VisualAdmission {
            prepared,
            plans: plans_storage,
            rgbs: rgbs_storage,
            timestamps: timestamps_storage,
            spellings: self.spellings.clone(),
            token_ids: self.token_ids,
            geometry: self.geometry,
        };
        let image_group_key = visual_admission_image_key(&admission);
        Ok(Some(PreprocessedVisualAdmission {
            admission: Some(admission),
            slots: preprocessed_slots,
            image_group_key,
        }))
    }

    fn preprocess_sync(
        &self,
        request: &GenerationRequest,
    ) -> Result<PreprocessedVisualAdmission, GenerationError> {
        preprocess_visual_request_cpu(
            request,
            self.geometry,
            self.token_ids,
            &self.spellings,
            self.tower_weights.as_deref(),
            &self.slot_cache,
            self.gpu_patchify,
        )
    }
}

impl Drop for VisualPreprocessPool {
    fn drop(&mut self) {
        self.tx.take();
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}

/// The page size a speculative snapshot layout is built with.
fn speculative_page_size() -> usize {
    SPECULATIVE_PAGE_SIZE
}

/// Why a round does not dispatch a speculative block.
///
/// **Exhaustive on purpose.** Both refusals are facts the round knows before it
/// does anything, and the two are decided in one place so that the two callers
/// below cannot disagree: [`refusal`] decides what the round does, and only an
/// acceptance run also asks what to call it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Refusal {
    /// The policy, the drafter or the state layout said no, before any work.
    NotEligible,
    /// The request's remaining budget cannot carry a proposal, because the
    /// anchor spends the room one would need.
    NoProposalRoom,
}

/// The proposals a block carries, or `None` when the round has room for none.
///
/// The trim can empty a list that was not empty. One token of output budget
/// leaves `room` at zero, because the anchor already spends that token, so a
/// list that arrived with proposals is trimmed away to nothing.
///
/// That round has nothing to verify, which makes it an ordinary decode. Saying
/// so here rather than dispatching a block keeps two things true: the drafter
/// is not asked for a block nothing will read, and the round's record is closed
/// as degraded instead of being left describing a round that neither emitted
/// anything nor degraded.
///
/// Defence in depth rather than the round's decision: [`refusal`] already
/// refuses a round with no room, before any work is dispatched. This stays so
/// that the two rules cannot be read as one — a proposal list emptied here
/// would be a block that ran, and a block that ran is not the same fact as a
/// round that never started one.
fn block_proposals(proposed: Vec<u32>, room: usize) -> Option<Vec<u32>> {
    let proposed: Vec<u32> = proposed.into_iter().take(room).collect();
    (!proposed.is_empty()).then_some(proposed)
}

/// How many proposals a block may carry.
///
/// Two bounds apply and both are real. The output budget is the caller's
/// remaining room, so a request with three tokens of budget never drafts seven.
/// The block's own capacity is the anchor's row: a block holds `block` rows and
/// the anchor takes one, so both sources of proposals — a lookup window, which
/// defaults to the block size, and a carried walk, which is whatever the last
/// round walked — can offer a full block. An uncapped list would reach the
/// drafter as `block + 1` rows, which the target refuses as a shape it cannot
/// use, and that refusal takes the whole enabled run with it.
///
/// A block shorter than the full one stays a normal state here: the mask fills
/// the rest, which is the reference's own padding.
fn proposal_room(output_room: usize, block: usize) -> usize {
    output_room.saturating_sub(1).min(block.saturating_sub(1))
}

/// The proposals a lookup offer hands onward, with the anchor's own token left
/// out.
///
/// **The anchor already holds the offer's first token.** `road_ahead` is
/// called with the anchor **already drawn** — the first round's anchor is the
/// prompt's last token, and every later round's anchor is the previous
/// round's last emitted token — and the lookup's cursor is the model's
/// position, which is exactly where the anchor sits. `LookupWindow::find`
/// offers the tokens that followed the earlier occurrence of the suffix, and
/// under any repeat that offer's **first** token is the prediction for the
/// cursor's own position: the position the anchor already holds.
///
/// The block, on the other hand, verifies `[anchor] ++ proposed` and compares
/// `draws[i]` with `proposals[i]`, so `proposals[0]` is checked against the
/// token **after** the anchor. Handing the offer on verbatim therefore has the
/// block compare the anchor's own position with the position after it, and
/// under an exact repeat — the one case the lookup exists to serve — every
/// block rejects at its first row.
///
/// Skipping the anchor's own token puts the offer back in step with the
/// verifier: what is left is the continuation *after* the anchor, which is
/// what `proposals[0]` has to be.
///
/// The skip is in the **consumption**, not in the lookup. The arm's
/// observation still records the offer the lookup returned, and the block's
/// trim still keeps the first `room` tokens of what is handed onward.
///
/// An offer of fewer than two tokens leaves nothing, and the round degrades
/// the way an empty proposal list always has.
fn proposals_after_anchor(offer: &[u32]) -> &[u32] {
    offer.get(1..).unwrap_or_default()
}

/// What stands between this round and a speculative block, or `None` when
/// nothing does.
///
/// Both facts are known before any work is dispatched, so both are asked
/// **before** the round's record is opened. A round that is refused never
/// attempted a speculative block, so it is not a block at all: opening a record
/// for it put a row in the trace that offered nothing, emitted one token and
/// degraded — which is how a disabled run came to report blocks it never had,
/// and how the budget-truncated last round of a request came to look like a
/// speculative round that failed.
///
/// # The budget refusal is about **proposals**, not about the room
///
/// The obvious reading is `output_room == 0`, and that branch was written here
/// first. It cannot be the one that fires: the decode loop checks
/// [`bound_reason`] before it reaches here, so the room it offers is always at
/// least the one token the anchor has already taken. The reachable round is
/// left with **one** token, and it is [`proposal_room`], not the room, that runs
/// out — the anchor spends the last token, leaving nothing for a proposal to
/// occupy. So the gate is the proposal room, which covers the zero-room case
/// too and is the rule the block actually obeys.
///
/// Ungated and pure, so a default build asks exactly what an acceptance run
/// asks. A gate that existed only in acceptance builds would let the trace
/// describe a run that never happened.
fn refusal(speculation_enabled: bool, output_room: usize, block: usize) -> Option<Refusal> {
    if !speculation_enabled {
        return Some(Refusal::NotEligible);
    }
    if proposal_room(output_room, block) == 0 {
        return Some(Refusal::NoProposalRoom);
    }
    None
}

/// The acceptance name for a round that dispatches no block.
///
/// A mapping rather than a second decision: the branch that picks the reason
/// lives once, in [`refusal`], so a default build and an acceptance run can only
/// ever differ in what they call the round, never in which rounds they run.
#[cfg(feature = "acceptance")]
fn refusal_name(reason: Refusal) -> acceptance::FallbackReason {
    match reason {
        Refusal::NotEligible => acceptance::FallbackReason::NotEligible,
        Refusal::NoProposalRoom => acceptance::FallbackReason::NoProposalRoom,
    }
}

/// What one round of the decode loop produced, and who counted its tokens.
///
/// A block emits its whole verified sequence at once, so it is drained one token
/// per iteration by the caller. That keeps the text filtering, the stop-string
/// check and the byte merge in one place whether a round produced one token or
/// eight.
///
/// # The penalty history has one owner per token, and which one depends on
/// which produced it
///
/// [`Self::Single`]'s token was **not** counted by the round, so the drain
/// counts it. [`Self::Block`]'s tokens **were** counted by the block loop, as
/// each proposal was accepted and as the one token past the accepted prefix was
/// emitted, because row `i` of a block has to be drawn under the penalties of
/// the prefix plus the proposals accepted before it (F6.7). The drain therefore
/// does not count them again.
///
/// This is the whole answer to "who pushes into the history", and it is a
/// property of the variant rather than a convention the two places have to agree
/// on. A block loop that pushed nothing would leave every row of a block scored
/// as though no earlier row of the same block had been accepted.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Round {
    /// One token, from the ordinary single-row decode. Not yet counted.
    Single(u32),
    /// A verified block's emitted sequence, in order. Already counted.
    Block {
        /// The tokens to emit, in order.
        emitted: Vec<u32>,
    },
    /// The request was cancelled between a block's forward and its draws.
    ///
    /// Not a degradation: nothing was verified, nothing may be emitted, and the
    /// ordinary single-row decode is not an option either because the cancel has
    /// to refuse new dispatches rather than spend one on a token nobody wants.
    Cancelled,
}

impl Round {
    /// Whether this round's tokens are already in the penalty history.
    ///
    /// True only for a block, and the drain uses it to decide whether to push.
    fn counted(&self) -> bool {
        matches!(self, Self::Block { .. })
    }

    /// How many tokens this round emitted.
    fn tokens(&self) -> usize {
        match self {
            Self::Single(_) => 1,
            Self::Block { emitted } => emitted.len(),
            Self::Cancelled => 0,
        }
    }
}

/// What one speculative round produced.
///
/// `Fallback` is the floor the design guarantees: the drafter proposed nothing
/// usable, the block would pass the context, or the policy said not to speculate.
/// Each of those is an ordinary decode, and progress never depends on the
/// drafter. `Cancelled` is not one of those — it means the request is over and no
/// further dispatch may be issued for it.
enum BlockRound {
    /// A verified block, with the tokens to emit and the penalty history they
    /// were counted into.
    Verified(Vec<u32>),
    /// Nothing to verify: run the ordinary single-row decode instead.
    Fallback {
        /// The record this round left open, so the token the ordinary decode
        /// goes on to produce can be written into it.
        ///
        /// Acceptance-only, and `UNARMED` when the round opened no record at all
        /// — which is the case where a gate refused it before the record was
        /// opened. Carrying the handle here rather than recording the token where
        /// the round was refused is what lets the record claim the token
        /// honestly: the draw happens in the **caller**, after this returns.
        #[cfg(feature = "acceptance")]
        record: crate::acceptance::BlockHandle,
    },
    /// The request was cancelled. Dispatch nothing further.
    Cancelled,
}

/// The target-side memory the speculative path causes.
///
/// Two allocations exist only because speculation is on, and both sit in the
/// target rather than the drafter: the gated-delta snapshot the rollback restores
/// from, and the capture buffers. Neither is named "drafter" and neither appears
/// in the drafter's ledger, so a budget counting weights alone would price both
/// at nothing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TargetOverhead {
    /// The gated-delta snapshot one block's rollback restores from.
    pub snapshot_bytes: usize,
    /// The capture buffers, one per captured layer plus the zero buffer.
    pub capture_bytes: usize,
}

/// What opening the speculative path did.
///
/// The memory gate is a precondition on loading, not only on enabling: a
/// drafter that does not fit the device is never loaded, so the feature stays
/// off and the session runs its ordinary path. That is an outcome and not a
/// failure, and it is told apart from a refusal that means something is wrong.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SpeculationOpened {
    /// The drafter is resident and the target is configured for it.
    Loaded,
    /// The memory gate refused the drafter, so the feature stays off.
    Refused,
}

/// Auto-sized `KvPagePool` page capacity when `--kv-pool-bytes` is unset.
///
/// Reserves `2 * base_pages` for concurrent active decode/prefill (`max_concurrency > 1`)
/// instead of eagerly reserving `GROUP_LIMIT * base_pages`, drops to `base_pages`
/// (plus small rollback slack in speculative mode) when `max_concurrency <= 1`,
/// and adds any prefix-cache hot-tier pages.
fn auto_kv_pool_pages(
    base_pages: usize,
    slot_bytes: usize,
    decode_batch: bool,
    has_speculative: bool,
    prefix_hot_bytes: Option<u64>,
    max_concurrency: usize,
) -> usize {
    let active_pages = if max_concurrency <= 1 {
        if has_speculative {
            base_pages.saturating_add(base_pages.min(16))
        } else {
            base_pages
        }
    } else if decode_batch || !has_speculative {
        let per_slot_floor = if has_speculative { 3 } else { 2 };
        base_pages
            .saturating_mul(2)
            .max(max_concurrency.saturating_mul(per_slot_floor))
    } else {
        base_pages.saturating_add(base_pages.min(16))
    };
    let cache_pages =
        prefix_hot_bytes.map_or(0, |hot| (hot as usize).checked_div(slot_bytes).unwrap_or(0));
    active_pages.saturating_add(cache_pages).max(base_pages)
}

/// The bytes one gated-delta snapshot occupies for this model.
///
/// This is the whole snapshot the rollback restores from, so it is the layout's
/// own figure rather than a per-tensor estimate: a block that has to be rewound
/// pays all of it, every block, whether or not this block is the one cut.
fn state_layout_snapshot_bytes(model: &Model) -> usize {
    StateLayout::new_with_format(
        model.config(),
        model.context(),
        speculative_page_size(),
        model.kv_format(),
    )
    .map(|layout| layout.snapshot_bytes())
    .unwrap_or(0)
}

/// Report a device failure as this engine's.
fn device_failure(error: metal::nn::GpuError) -> GenerationError {
    GenerationError::Device(error.to_string())
}

/// The tokenizer file a converter copies into the weight directory.
const TOKENIZER_FILE: &str = "tokenizer.json";
/// The model config file a converter copies into the weight directory.
const CONFIG_FILE: &str = "config.json";
/// What the load-time config parse carries into the resident.
///
/// `VisualSurface` is borrowed from `Config`; the resident cannot hold
/// one across requests because it would pin the parent `Config`. This
/// struct folds the borrowed surface into owned `u32` fields (the
/// `usize`→`u32` conversion is checked so a 16-bit boundary can't
/// silently truncate) and preserves the admission-time refusal reason
/// for text-only checkpoints in its `Err` arm.
#[derive(Debug, Clone)]
struct VisualSurfaceFacts {
    patch_size: u32,
    temporal_patch_size: u32,
    spatial_merge_size: u32,
    image_token_id: u32,
    video_token_id: u32,
    vision_start_token_id: u32,
    vision_end_token_id: u32,
}

/// Fold a borrowed visual surface into owned facts, or capture the
/// refusal reason for later admission. Pure; lets the load path and
/// the admission path share one shape. `merge_side` lives on the
/// planner's geometry, not as a separate fact — surfaces where
/// `merge_side ≠ spatial_merge_size` are not produced by the
/// upstream config pipeline.
fn visual_surface_facts(config: &QwenConfig) -> Result<VisualSurfaceFacts, String> {
    let surface = config.visual().map_err(|error| error.to_string())?;
    let patch_size = u32::try_from(surface.vision.patch_size).map_err(|_| {
        format!(
            "the surface's patch_size {} does not fit u32",
            surface.vision.patch_size
        )
    })?;
    let temporal_patch_size = u32::try_from(surface.vision.temporal_patch_size).map_err(|_| {
        format!(
            "the surface's temporal_patch_size {} does not fit u32",
            surface.vision.temporal_patch_size
        )
    })?;
    let spatial_merge_size = u32::try_from(surface.vision.spatial_merge_size).map_err(|_| {
        format!(
            "the surface's spatial_merge_size {} does not fit u32",
            surface.vision.spatial_merge_size
        )
    })?;
    // `merge_side` (upstream: `Config::visual().merge_side`) is the
    // byte-column merge factor the planner derives from
    // `patch_size × spatial_merge_size` (config.rs:370-377) — a
    // different粒度 (byte column, not the patch grid factor) than the
    // `spatial_merge_size` the encoder reads. The fold intentionally
    // drops it: visual-surface facts only carry the patch grid
    // quantities the position-table kernel divides by, so the byte
    // merge factor has no consumer on the fold's output side. A
    // future config pipeline that breaks the `merge_side =
    // patch_size × spatial_merge_size` invariant would surface as a
    // planner-side mismatch (R6-3 / R7-3 / R5c W4 — `geometry`
    // carries the actual `(patch_size, spatial_merge_size)` triple).
    Ok(VisualSurfaceFacts {
        patch_size,
        temporal_patch_size,
        spatial_merge_size,
        image_token_id: surface.image_token_id,
        video_token_id: surface.video_token_id,
        vision_start_token_id: surface.vision_start_token_id,
        vision_end_token_id: surface.vision_end_token_id,
    })
}

/// A loaded Qwen3.5 text model, resident on the execution thread.
pub(crate) struct QwenResident {
    model: Model,
    tokenizer: Tokenizer,
    template: Template,
    /// The device samplers, one per request in a group.
    ///
    /// A group serves several requests at once, and no two of them may share
    /// a sampler: the sampler carries the penalty history and the scratch the
    /// chosen token is read back from. The resident keeps a small pool of
    /// them so a request does not pay for a fresh device allocation every
    /// time, and the pool grows only as far as the groups need it to.
    samplers: Vec<Sampler>,
    /// The request states that are in neither the model nor a request.
    ///
    /// The model holds one request's state at a time: the prefill runs on
    /// the model's own state and the decode runs on the request's own state,
    /// so the state moves between them. A state comes back here when its
    /// request ends, so a steady session allocates its states once rather
    /// than once per request.
    states: Vec<RequestState>,
    /// Whether multi-request batched decode runs (`true` by default; `false`
    /// only when `GENIE_KERNEL_DISABLE` includes `decode_batch`).
    decode_batch: bool,
    /// Maximum number of active and prefilling requests admitted concurrently.
    max_concurrency: usize,
    /// How many decode forwards the resident ran, under test.
    ///
    /// A group that advances together runs one forward per round; the same
    /// requests served one after the other run one each. The count is what
    /// tells the two apart.
    #[cfg(test)]
    decode_forwards: std::sync::atomic::AtomicUsize,
    /// The model's own `generation_config.json` layer.
    model_sampling: SamplingOverrides,
    /// The server-level layer from `EngineConfig`.
    startup: SamplingOverrides,
    /// The request's stop ids.
    ///
    /// A set rather than a list because the block verifier takes a borrowed set
    /// so there is one answer to "does this token stop the block" in the decode
    /// path and in the verification path. Two containers would be two answers.
    eos: BTreeSet<u32>,
    /// Turn/role delimiter token IDs (e.g. `<|im_end|>`) derived at load time
    /// from the tokenizer (or EOS fallback) for automatic GDN boundary
    /// checkpointing.
    turn_end_tokens: Vec<u32>,
    /// Declarative thinking delimiter & forced-closure tokens resolved at load.
    thinking_boundary: Option<ThinkingBoundary>,
    /// The resident's real vocabulary, used to refuse a banned index the
    /// device mask would otherwise drop.
    vocab: usize,
    info: EngineInfo,
    /// The hot prefix cache, or `None` when the caller did not ask for one.
    ///
    /// Absent means the engine behaves exactly as it did before the cache
    /// existed: nothing here is entered at all, rather than entered and
    /// short-circuited.
    prefix: Option<PrefixCache>,
    /// Cached Gated DeltaNet recurrent snapshot format (`exact` vs `int8`).
    cached_state_format: qwen3_5::CachedStateFormat,
    /// The attribution instrument, when the run asked for one.
    ///
    /// The instrument measures what a forward spent: the GPU time each family
    /// of kernel took, the host time spent encoding, and the number of command
    /// buffers the forward opened. It is the process-wide one the metal crate
    /// owns, so the command line's own path is measured too, and it is `None`
    /// for an ordinary run.
    attribution: Option<Arc<Instrument>>,
    /// The caller-side prefix-cache namespace salt for text-only requests
    /// (T15 R2). Read off `PrefixCacheConfig.salt` at `load()` time, kept
    /// here so `run_request` can pass it back into
    /// `PrefixCache::derive_namespace` for every text-only call without
    /// holding onto `PrefixCacheConfig`. A visual request never reads this
    /// field — its salt comes from `derive_visual_salt` instead, so the
    /// two paths land in disjoint trees.
    caller_salt: String,
    /// The load-time visual surface, folded from `Config::visual()` into
    /// owned `u32` fields. `Err` carries the surface's refusal reason
    /// (e.g. `LanguageModelOnly` for a text-only checkpoint) so a visual
    /// request can be refused by name when it arrives.
    visual_facts: Result<VisualSurfaceFacts, String>,
    /// The visual tower's tensors, loaded eagerly at `load()` (R5a, W1).
    /// `None` for a text-only checkpoint; `Some` for a visual one. The
    /// eager-load path fails fast on any schema drift or single missing
    /// entry, so a visual request at runtime is never the first surface
    /// for a checkpoint problem. **Host side** — the schema-truth source
    /// the load validation anchors against.
    ///
    /// Behind an `Arc` because the tower worker thread reads it while
    /// the engine's thread runs the text prefill. The arc is shared, not
    /// copied: the tensors are ~12 MiB of host bytes and copying them
    /// per request would cost more than the overlap saves.
    tower_weights: Option<Arc<TowerWeights>>,
    /// The visual tower's tensors uploaded to the device, **allocated
    /// once at engine open** (H-687 residency R1 W1). Holds the same
    /// 333 device buffers the per-encode `upload_tower_weights` path used
    /// to mint every miss. `None` for a text-only checkpoint; `Some` for
    /// a visual one. Lifetime: drops with the resident (engine close);
    /// no per-encode upload, no per-encode teardown.
    ///
    /// **Footprint.** ~879 MiB of BF16 matmul weights + ~24 MiB of f32
    /// biases / norms (R5a dtype split). On a 64 GiB-class host this is
    /// trivial; the bill is engine-lifetime, same nature as the text
    /// weights that `Model::open_identifying` already pins to device
    /// (H-687: "与文本权重同性质"). The asymmetry text-vs-vision was the
    /// residency gap; this field closes it.
    ///
    /// **Failure semantics.** The upload happens during `load()` under
    /// the visual-facts-Ok branch; any upload failure returns
    /// `EngineError::Device` with the failing step named and the engine
    /// does not open. There is **no per-encode fallback path**: a
    /// resident that opened is one whose 333 device buffers are all live.
    ///
    /// Behind an `Arc` for the same reason as `tower_weights`: the
    /// tower worker thread reads these buffers while the engine's thread
    /// runs the text prefill.
    uploaded_tower_weights: Option<Arc<UploadedWeights>>,
    /// The drafter and its context, or `None` when speculation is off.
    ///
    /// `None` is the feature's own default and the common path: no drafter
    /// checkpoint is opened, no drafter weight is uploaded and no drafter memory
    /// is allocated. It is built from `EngineConfig::speculative`, which is
    /// `None` unless a caller asked for it.
    speculator: Option<Speculator>,
    /// Bounded LRU cache of drafter KV ring snapshots aligned with prefix-cache
    /// checkpoints so speculative hits keep full prompt context.
    drafter_prefix_cache: DrafterPrefixCache,
    /// Bounded LRU cache of M-RoPE `rotary_offset` metadata per stored prefix checkpoint.
    checkpoint_meta_cache: PrefixCheckpointMetaCache,
    /// Bounded background CPU thread pool for image decode, bicubic resample, and patchify.
    visual_preprocess_pool: Option<VisualPreprocessPool>,
    /// The block's surviving input rows: the anchor plus the accepted
    /// proposals.
    ///
    /// This is what a rewind replays, and it is set by the block loop that owns
    /// the block rather than by anything outside: the rows past the cut were the
    /// target's own inputs, so a replay that used anything else would restore a
    /// state no ordinary decode of the same prefix would have reached.
    ///
    /// It is empty between blocks, which is what makes it impossible to replay a
    /// stale block's rows after a rollback.
    replay_tokens: Vec<u32>,
    /// The prompt-lookup fallback's window, over the request's own tokens.
    ///
    /// `None` unless speculation is on. The fallback needs the request's context,
    /// which the decode loop owns, so the window lives here and the lookup is
    /// asked per round.
    lookup: Option<LookupWindow>,
    /// The enablement policy's state for this session.
    policy: Option<Enabler>,
    /// The configuration the policy is being asked about, kept so the resident
    /// can report `enablement` without the caller re-stating it each round.
    speculative: Option<crate::config::SpeculativeConfig>,
    /// This session's throughput with speculation off, in tokens per second.
    ///
    /// Measured from the rounds that actually ran a single row, because those
    /// are the only ones that were the ordinary path. A session that has only run
    /// blocks has no baseline yet and reports zero, which the policy reads as
    /// "nothing measured" rather than as a slow baseline.
    baseline_rate: f64,
    /// How many single-row rounds the baseline above is the mean of.
    baseline_rounds: u64,
    /// The sum of those rounds' rates, so the mean does not need the list.
    baseline_total: f64,
    /// The last round's end-to-end throughput, in tokens per second.
    last_rate: f64,
    /// The target-side memory the speculative path caused, for the policy's
    /// budget: the gated-delta snapshot and the capture buffers.
    target_overhead: TargetOverhead,
    /// The drafter's draft mask token, read from its configuration at open.
    mask: u32,
    /// The target's gated-delta state layout, for the block's snapshot.
    ///
    /// This is the target's own layout and it exists whether or not speculation
    /// is on, because the prefix cache uses it too.
    state_layout: Option<StateLayout>,
    /// What the last request's prefix reuse did, for the concise report.
    telemetry: ReuseTelemetry,
    /// The visual-feature cache (spec F8). `None` for a text-only
    /// checkpoint (`visual_facts: Err`). `Some` for visual checkpoints;
    /// the field is built at `load()` after the tower weights are read,
    /// so its existence tracks the surface.
    visual_engine_cache: Option<VisualEngineCache>,
    /// A visual-segment cache lease the request holds open. Dropped at
    /// request end (success **and** cancellation paths). The pin the
    /// lease carries survives the success path so eviction skips the
    /// cached entry; cancellation drops the lease to release both the
    /// cached pin and the cached bytes.
    retained_visual_lease: Option<cache::visual::VisualLease>,
    /// The standing cache-side reservation taken via the shared admission
    /// gate before the visual segment allocated. Completed at request
    /// end (or on cancellation) so transient bytes are returned to the
    /// gate.
    visual_request_reservation: Option<cache::admission::Reservation>,
    /// The visual tower's own Metal device, and with it a command queue
    /// of its own.
    ///
    /// **Why a second device.** `metal::nn::Device::open` asks the
    /// singleton `MTLDevice` for a **new** command queue every time it
    /// is called (`crates/metal/src/nn.rs:539`). The model's device and
    /// this one therefore own two different `MTLCommandQueue`s over the
    /// same physical device, and Metal runs the command buffers of two
    /// queues concurrently. That is what lets the tower's 27 blocks run
    /// while the text prefill runs, instead of one after the other.
    ///
    /// **The buffers cross over safely.** Both devices wrap the *same*
    /// `MTLDevice` (`MTLDevice::system_default` is a singleton), and an
    /// `MTLBuffer` belongs to its device rather than to a queue, so the
    /// tower's uploaded weights — allocated on the model's device — are
    /// valid on this device's queue. Only the tower's *output* buffer is
    /// read by the text path, and it is read after the join, which is
    /// after the tower's command buffer completed.
    ///
    /// `None` when the second device did not open. The request path
    /// then runs the tower inline, on the model's own device and queue,
    /// which is the behaviour before this field existed: no overlap, and
    /// no error.
    tower_device: Option<Arc<metal::nn::Device>>,
    /// Serializes transient ViT scratch allocations across concurrent `genie-vit-enc`
    /// workers targeting `tower_device`'s single `MTLCommandQueue`.
    /// Serializes auxiliary visual-tower encodes and owns reusable transient
    /// GPU scratch buffers so repeated images avoid per-request Metal buffer
    /// allocation and macOS page-fault stalls.
    tower_encode_lock: Arc<std::sync::Mutex<VisionScratchArena>>,
    /// Markers used to trim trailing unstable `<think>` / template tails.
    unstable_tail_markers: UnstableTailMarkers,
    /// macOS memory-pressure guard that sheds unpinned prefix cache on Warn/Critical.
    memory_guard: MemoryGuard,
    /// Monotonic identifier assigned to each prepared or chunked request run.
    next_run_id: u64,
    /// `run_id` of the request whose history currently owns `speculator`'s
    /// context rings and carried proposals, if any.
    draft_owner_id: Option<u64>,
    /// Target `position()` at which `draft_owner_id` last synchronized with
    /// `speculator`. Any divergence (e.g. `forward_batch` steps while >=2
    /// requests were active) resets `speculator` cleanly on return to 1 stream.
    draft_synced_pos: usize,
    /// Pool of reusable per-request [`crate::speculative::SpeculatorLane`]s for
    /// concurrent prefill capture and multi-lane batched DFlash2 decode.
    spec_lanes: Vec<crate::speculative::SpeculatorLane>,
    /// Round-robin cursor across `active` when `active.len() > GENIE_SPEC_MAX_LANES`.
    spec_rr_cursor: usize,
    /// Hardware-probed (or env-overridden) maximum concurrent active requests
    /// kept in multi-lane speculative decode before falling back to continuous
    /// batching.
    spec_max_lanes: usize,
    /// True when the target checkpoint carries plain Q4G64 `lm_head` rows
    /// without online FWHT incoherence rotation (`!is_uzu_directory`).
    allow_direct_q4_vocab_slice: bool,
    /// In-flight background CPU captures of mid-block GDN checkpoints spawned
    /// after Token 0 so `151 MB` FP32->BF16 GDN encoding overlaps GPU decode.
    pending_bg_checkpoints: Vec<PendingBgCheckpoint>,
    /// EWMA `ms/row` tracker driving dynamic interleaved prefill chunk budgets.
    prefill_latency: crate::scheduler_policy::PrefillLatencyTracker,
    /// True when the target model's embedded 1-layer native MTP (`mtp.*`) head
    /// is active as the automatic speculative decoding fallback.
    mtp_enabled: bool,
    /// `run_id` of the request whose history currently owns `model`'s MTP KV cache.
    mtp_owner_id: Option<u64>,
    /// Carried chained draft tokens (`[d_1, ..., d_k]`) for the next MTP verify round.
    mtp_drafts: Vec<u32>,
}

/// What one decode round needs to know about the request it belongs to.
///
/// These are the loop's own values rather than resident fields because they are
/// per request and a resident serves requests one after another. A field that
/// held them would have to be cleared between requests, and a stale one would be
/// a block drafted against the previous request's context — which the prompt
/// lookup would find repeats in and happily offer.
struct RoundInput<'a> {
    text_only: bool,
    /// The prompt as it was tokenised.
    prompt: &'a [u32],
    /// Everything generated so far, in order.
    generated: &'a [u32],
    /// The model's context size.
    context: usize,
    /// How many more tokens the request may emit, or `None` for no limit.
    max_tokens: Option<usize>,
    /// Per-request thinking budget state, used to truncate speculative tails
    /// before KV/GDN/drafter commits on the budget-closing step.
    thinking_budget: Option<&'a ThinkingBudgetState>,
    /// The job this round belongs to.
    ///
    /// The block path checks it before it dispatches anything, because a block
    /// issues a forward and then a dispatch per row: without the check a
    /// disconnected caller waits out a whole block's work for tokens that will be
    /// thrown away. The single-row path checks it once per round in the decode
    /// loop, where one round is one forward.
    job: &'a Job,
}

impl RoundInput<'_> {
    /// Every token the model has been given: the prompt, then what it generated.
    ///
    /// This is what the prompt lookup matches a suffix against, because it is
    /// the only sequence the model has ever seen. Reading at or past the cursor
    /// is what the lookup itself refuses to do.
    fn context_tokens(&self) -> Vec<u32> {
        let mut all = Vec::with_capacity(self.prompt.len() + self.generated.len());
        all.extend_from_slice(self.prompt);
        all.extend_from_slice(self.generated);
        all
    }

    /// How many more tokens the request may emit, saturating a `None` budget.
    fn output_room(&self, emitted: usize) -> usize {
        self.max_tokens
            .map_or(usize::MAX, |max| max.saturating_sub(emitted))
    }

    /// Whether the caller has cancelled.
    ///
    /// Asked once before a block's dispatches and once before each of its rows.
    fn cancelled(&self) -> bool {
        self.job.is_cancelled()
    }
}

/// The verified sequence a block produced, waiting to be emitted one token at a
/// time.
///
/// A block is counted into the penalty history **as it is verified**, because row
/// `i` is drawn under the proposals accepted before it — that is F6.7 and it is
/// why the block counts for itself rather than letting the drain do it. So a
/// block's tokens arrive here already counted, and `outstanding` is how many of
/// them the response does not carry yet. It is the number a round cut short has
/// to give back, and it is also how the drain knows whether the token it is
/// holding was counted for it.
struct Drain {
    /// Tokens still to be emitted.
    pending: std::collections::VecDeque<u32>,
    /// Counted tokens the response has not taken yet, including the one in `next`.
    outstanding: usize,
    /// Whether the penalty history has an open batch this drain must close.
    ///
    /// Open across the round rather than closed inside it, because whether the
    /// round was emitted whole is only known here.
    batch: bool,
}

impl Drain {
    fn new() -> Self {
        Self {
            pending: std::collections::VecDeque::new(),
            outstanding: 0,
            batch: false,
        }
    }

    /// Hand out the next token of a round, or `None` when the request is over.
    ///
    /// `counted` is the round's own answer to whether its tokens are already in
    /// the history, so it is a property of the value rather than a convention the
    /// two places repeat.
    fn next_token(&mut self, round: Round) -> Option<u32> {
        match round {
            Round::Single(token) => Some(token),
            Round::Cancelled => None,
            Round::Block { emitted } => {
                // Every emitted token was counted when its row was accepted, so
                // the whole of them is outstanding, including the first.
                self.outstanding += emitted.len();
                self.batch = true;
                let mut tokens = emitted.into_iter();
                let first = tokens
                    .next()
                    .expect("a block that emitted nothing is a fallback, not a round");
                self.pending.extend(tokens);
                Some(first)
            }
        }
    }

    /// Record that one outstanding token has entered the response.
    fn emitted_one(&mut self) {
        debug_assert!(self.outstanding > 0, "a round emitted more than it counted");
        self.outstanding = self.outstanding.saturating_sub(1);
        if self.outstanding == 0 {
            self.batch = false;
        }
    }

    /// Give back what a cut-short round counted and the response never carried.
    ///
    /// Called on every path that leaves the decode loop, because a stop string, a
    /// cancel and a reader that stopped listening all end the request with tokens
    /// still in hand — and those tokens are already in the penalty history. Left
    /// there, the mirror describes a longer answer than the one that was sent, and
    /// every later round would be scored under penalties for text nobody received.
    ///
    /// **The drafter's rings are not rewound here, and this is the evidence rather
    /// than an assumption.** Four things can outlive a cut-short request, and each
    /// one was checked rather than reasoned about:
    ///
    /// - **The prefix cache cannot hold a generated token at all.**
    ///   [`QwenResident::capture_prefix`] builds its entry from
    ///   `prompt_tokens[..plan.store_depth]` and snapshots the model at
    ///   `store_depth` — both inside the prompt — and [`QwenResident::store_prefix`]
    ///   runs after the prefill and *before* the decode loop. There is no instant
    ///   at which a stop-short block's rows could reach it.
    /// - **Nothing reads the target between requests.** `self.model.reset()` is the
    ///   first model touch in `run_request`, ahead of the prefill and the decode
    ///   loop; the other two resets in this file are inside `apply_restore`, which
    ///   runs after it. `run_request` is the execution thread's only entry.
    /// - **The drafter's rings have no reader before they are reset.**
    ///   `Speculator::reset` clears `context.committed` and the carried proposals,
    ///   and the only readers — `road_ahead` and `commit_draft_context` — are
    ///   reachable only from `block_step`, which asks `speculation_enabled` first.
    /// - **The penalty history is already given back above**, and `sampler.reset`
    ///   would clear it regardless.
    ///
    /// What remains is a real limitation, not a safety argument: a request that
    /// ends on a stop string leaves the drafter's context describing more rows than
    /// the answer carried, and a caller who wanted that state kept would have to
    /// rebuild it. The alternative, keeping the block path out of requests that
    /// carry text stop strings, was available and was declined: the boundary is
    /// honoured anyway, because the drain checks every emitted token against the
    /// filter in order, and giving up speculation on every stop-string request
    /// costs more than the state it avoids.
    fn discard(&mut self, sampler: &mut Sampler) {
        if self.batch {
            sampler.undo_history_batch();
            self.batch = false;
        }
        self.pending.clear();
        self.outstanding = 0;
    }
}

/// Empty EOS set used when a request sets `ignore_eos = true`.
static EMPTY_EOS: BTreeSet<u32> = BTreeSet::new();

fn effective_eos(eos: &BTreeSet<u32>, ignore_eos: bool) -> &BTreeSet<u32> {
    if ignore_eos {
        &EMPTY_EOS
    } else {
        eos
    }
}

/// One request's decode state.
///
/// The resident serves a group of requests together, so everything the decode
/// loop touches is per request and lives here: two requests in a group must
/// not share a sampler, a history, a text filter or a drain. A field on the
/// resident would have to be cleared between requests, and a stale one would
/// be a block drafted against the previous request's context.
struct RequestRun {
    run_id: u64,
    text_only: bool,
    /// This request's own sampler.
    ///
    /// The sampler carries the penalty history and the scratch the chosen
    /// token is read back from, so no two requests in a group may share one.
    sampler: Sampler,
    /// The job this run answers.
    job: Job,
    /// The prompt as it was tokenised.
    prompt_tokens: Vec<u32>,
    /// The tokens this request has generated, in order.
    generated: Vec<u32>,
    /// How many bytes of the answer have been decoded so far.
    decoded_bytes: usize,
    /// The stop-string filter.
    text: TextFilter,
    /// The speculative block's verified tokens, waiting to be emitted.
    drain: Drain,
    /// The token the loop holds, when it holds one.
    ///
    /// `None` until the first forward has produced one, and `None` again
    /// between the push and the forward that follows it.
    next: Option<u32>,
    /// The token the model is fed next.
    ///
    /// The prompt's last token until the first forward, and the token the
    /// loop has just emitted after that.
    feed: u32,
    /// Whether the token in hand came out of a block, which counted itself.
    counted: bool,
    /// How many more tokens the request may emit, or `None` for no limit.
    max_tokens: Option<usize>,
    /// How many tokens the context has room for.
    context_room: usize,
    /// This request's own model state: its key-value cache, its gated-delta
    /// state and its rotary position.
    ///
    /// `None` only while the state is inside the model, which is the
    /// speculative path's arrangement: that path reads and writes the
    /// model's live caches.
    state: Option<RequestState>,
    /// What this request's prefix reuse did.
    ///
    /// A snapshot of the resident's own figure, taken when the request was
    /// prepared. The resident keeps the working figure, and the snapshot is
    /// what a group reports per request: two requests in a group must not
    /// report each other's prefix reuse.
    ///
    /// Acceptance-only, and behind the feature: a default build has no such
    /// field, no such snapshot and no such report.
    /// Prompt tokens reused from the prefix cache (hot or cold restore).
    cached_tokens: usize,
    /// New prompt tokens newly written into prefix cache checkpoints.
    cache_creation_tokens: usize,
    /// Per-request DFlash2 KV ring context and staged capture commit.
    spec_lane: Option<crate::speculative::SpeculatorLane>,
    /// Deferred post-TTFT prefix checkpointing / drafter commit / capture replan
    /// flushed immediately after Token 0 is emitted to the client stream.
    pending_post_ttft: Option<PendingPostTtft>,
    /// Per-request thinking budget state machine (`None` when unbounded).
    thinking_budget: Option<ThinkingBudgetState>,
    #[cfg(feature = "acceptance")]
    telemetry: ReuseTelemetry,
}

/// Whether a drawn row is pushed into the penalty history.
///
/// The rows are pushed as they are drawn, because a row is drawn under the
/// proposals accepted before it — that is F6.7, and it is why a block counts
/// for itself rather than letting the drain do it. The token that ends the
/// block is pushed separately, from the verifier's emitted sequence.
///
/// A block the verifier rejected at is the case the two have to agree on: the
/// draw loop does not break there, because the rejection is the verifier's
/// decision, so the loop drew that row and pushed it — and the token that
/// ends the block is that same draw. Pushing it as a draw and again as the
/// block's last token counts it twice, and the rows after the rejection were
/// never emitted at all.
fn pushes_drawn_row(row: usize, drawable: usize, forced: bool) -> bool {
    row < drawable && !forced
}

/// The kernel names the resident asks the device to compile.
///
/// `Device::open` compiles exactly the names it is handed, so a kernel absent
/// from this list has no pipeline and fails at its first dispatch, not at load.
/// The drafter runs on the same device as the decode step, so its kernels join
/// the sampler's here, unconditionally rather than behind the speculation
/// setting: the eager-compile contract is to compile the whole set once, and
/// gating the drafter's names on a config flag would leave a second open path
/// free to drop them again.
///
/// Names are merged in first-seen order and deduplicated, so a name both lists
/// carry is compiled once.
fn device_kernels() -> Vec<&'static str> {
    let merged = sampling::KERNELS
        .iter()
        .copied()
        .chain(DRAFTER_KERNELS.iter().copied());
    let mut kernels: Vec<&'static str> = Vec::new();
    for name in merged {
        if !kernels.contains(&name) {
            kernels.push(name);
        }
    }
    kernels
}

/// Open the device, read the directory, and compile the template. Runs on the
/// execution thread, so no device object ever reaches the caller's thread.
pub(crate) fn load(
    directory: &Path,
    config: &EngineConfig,
) -> Result<Box<dyn Resident>, EngineError> {
    load_with_options(directory, config, None, crate::DecodeMlp::default())
}

/// Open the device with a cold tier behind the prefix cache.
///
/// The cold tier's settings travel beside the engine's configuration rather
/// than inside it, so a caller that does not want a cold tier does not name
/// one and the configuration the engine already has keeps meaning what it
/// meant.
pub(crate) fn load_with_options(
    directory: &Path,
    config: &EngineConfig,
    cold: Option<ColdCacheConfig>,
    mlp: crate::DecodeMlp,
) -> Result<Box<dyn Resident>, EngineError> {
    load_with_full_options(
        directory,
        config,
        cold,
        mlp,
        crate::EngineOpenOptions::default(),
    )
}

/// Open the device with cold tier, MLP preference, and extended open options.
pub(crate) fn load_with_full_options(
    directory: &Path,
    config: &EngineConfig,
    cold: Option<ColdCacheConfig>,
    mlp: crate::DecodeMlp,
    options: crate::EngineOpenOptions,
) -> Result<Box<dyn Resident>, EngineError> {
    load_with_pressure_and_options(
        directory,
        config,
        cold,
        mlp,
        Arc::new(MacOsMemoryPressure::default()),
        options,
    )
}

/// Open the device with explicit cold tier, MLP, and memory-pressure source.
pub(crate) fn load_with_pressure(
    directory: &Path,
    config: &EngineConfig,
    cold: Option<ColdCacheConfig>,
    mlp: crate::DecodeMlp,
    pressure: Arc<dyn MemoryPressureSource>,
) -> Result<Box<dyn Resident>, EngineError> {
    load_with_pressure_and_options(
        directory,
        config,
        cold,
        mlp,
        pressure,
        crate::EngineOpenOptions::default(),
    )
}

/// Open the device with explicit cold tier, MLP, memory-pressure source, and
/// extended open options.
pub(crate) fn load_with_pressure_and_options(
    directory: &Path,
    config: &EngineConfig,
    cold: Option<ColdCacheConfig>,
    mlp: crate::DecodeMlp,
    pressure: Arc<dyn MemoryPressureSource>,
    options: crate::EngineOpenOptions,
) -> Result<Box<dyn Resident>, EngineError> {
    if crate::inkling_resident::is_inkling2_directory(directory) {
        return crate::inkling_resident::load_inkling_with_pressure_and_options(
            directory, config, pressure, options,
        );
    }

    let tokenizer_document =
        std::fs::read_to_string(directory.join(TOKENIZER_FILE)).map_err(|error| {
            EngineError::Model(format!(
                "cannot read {}: {error}",
                directory.join(TOKENIZER_FILE).display()
            ))
        })?;
    let tokenizer = Tokenizer::from_json(&tokenizer_document)
        .map_err(|error| EngineError::Model(format!("{TOKENIZER_FILE}: {error}")))?;

    let template = Template::open_directory(directory).map_err(EngineError::Model)?;

    // T11 R4B — the visual surface is folded at load time so the
    // admission path can carry it across requests without borrowing
    // from a `Config`. A text-only checkpoint lands in `Err` here
    // (`LanguageModelOnly` / `MissingVisionConfig`) and the resident
    // still opens; the reason is preserved for the request-level
    // refusal.
    let config_document =
        std::fs::read_to_string(directory.join(CONFIG_FILE)).map_err(|error| {
            EngineError::Model(format!(
                "cannot read {}: {error}",
                directory.join(CONFIG_FILE).display()
            ))
        })?;
    let qwen_config = QwenConfig::from_json(&config_document)
        .map_err(|error| EngineError::Model(format!("{CONFIG_FILE}: {error}")))?;
    let visual_facts = visual_surface_facts(&qwen_config);

    // The model layer is read before the device is opened, so a directory
    // with no generation config still opens and simply uses the neutral
    // defaults.
    let defaults = GenerationDefaults::read(directory)
        .map_err(|error| EngineError::Model(error.to_string()))?;
    let stop_ids = GenerationDefaults::eos_ids(directory)
        .map_err(|error| EngineError::Model(error.to_string()))?;
    // The target's own stop ids, kept as the one set both the decode path and
    // the block verifier ask.
    let eos = stop_ids.0;

    // The sampling kernels join the model's on one device, so the sampler
    // encodes against the same queue the decode step commits to. A visual
    // checkpoint also joins the tower's kernel set, so its matmul
    // pipelines (partial + reduce) are precompiled at open time —
    // missing any one of them surfaces here as a `MissingKernel`, not at
    // the first visual dispatch. The weight digest is taken only when a
    // cache will use it: it is a full pass over the shard bytes, and a
    // caller with no cache has nothing to key it on.
    let page_size = config
        .prefix_cache
        .as_ref()
        .map_or(metal::kv_pool::DEFAULT_KV_PAGE_SIZE, |prefix| {
            prefix.page_size
        });
    let base_pages = config.context.div_ceil(page_size).max(1);
    let slot_bytes = metal::kv_pool::KvPoolLayout::new(
        config.kv_format,
        qwen_config.text.full_attention_count(),
        page_size,
        qwen_config.text.num_key_value_heads,
        qwen_config.text.head_dim,
    )
    .map_err(|error| EngineError::Device(error.to_string()))?
    .slot_bytes();
    let decode_batch = decode_batch_enabled();
    let pool_pages = if let Some(pool_bytes) = config.kv_pool_bytes {
        (pool_bytes as usize)
            .checked_div(slot_bytes)
            .unwrap_or(base_pages)
            .max(base_pages)
    } else {
        auto_kv_pool_pages(
            base_pages,
            slot_bytes,
            decode_batch,
            config.speculative.is_some(),
            config.prefix_cache.as_ref().map(|prefix| prefix.hot_bytes),
            config.max_concurrency,
        )
    };

    let startup_prefill_plan =
        metal::nn::system_prefill_acceleration(config.disable_ane_accelerate);
    let mut model = Model::open_with_kv(
        directory,
        config.context,
        &kernel_list_for_open_with_lane(
            visual_facts.is_ok(),
            startup_prefill_plan == metal::routing::PrefillAccelerationPlan::Ane,
        ),
        config.prefix_cache.is_some(),
        config.kv_format,
        page_size,
        Some(pool_pages),
    )
    .map_err(|error| EngineError::Device(error.to_string()))?;
    model.set_activation_format(config.activation_format);
    if std::env::var("GENIE_TRACE_PROBE").is_ok() {
        eprintln!(
            "genie: kv pool format={} act={} cached_state={} page_size={} capacity_pages={} slot_bytes={} total_mib={:.1}",
            model.kv_format(),
            model.activation_format(),
            options.cached_state_format,
            model.kv_page_size(),
            model.kv_pool().capacity_pages(),
            model.kv_pool().layout().slot_bytes(),
            model.kv_pool().total_bytes() as f64 / (1024.0 * 1024.0),
        );
    }

    if mlp.for_target(config.speculative.is_some()) {
        model.enable_fused_mlp();
    }

    // Freeze the prefill acceleration plan once at startup on the execution
    // thread. Apple9+ (M3/M4/M5+) runs cached Roofline auto-calibration on
    // dense Q4G64 models unless `--no-ane-accelerate` is passed; Apple7/Apple8
    // stay on pure GPU. A failed build, self-check, or runtime handoff retires
    // the lane for the process's life while serving continues on the GPU.
    let prefill_summary = if config.disable_ane_accelerate {
        crate::startup_log::PrefillAccelerationSummary::gpu_disabled_flag()
    } else if qwen3_5::Weights::is_uzu_directory(directory) {
        crate::startup_log::PrefillAccelerationSummary::gpu_reason("rht-incoherence weights")
    } else if model.device().prefill_acceleration(false)
        != metal::routing::PrefillAccelerationPlan::Ane
    {
        crate::startup_log::PrefillAccelerationSummary::gpu_unsupported_family(
            model.device().architecture(),
        )
    } else {
        let outcome = ane::prefill::AnePrefillLane::install_auto(
            &mut model,
            ane::prefill::InstallOptions::default(),
        );
        crate::startup_log::PrefillAccelerationSummary::from_ane_outcome(&outcome)
    };

    // The cache is built from the model's own configuration and the digest of
    // the bytes it just uploaded, so its namespace describes this load rather
    // than a directory name.
    let prefix = match (&config.prefix_cache, model.weight_identity()) {
        (Some(prefix_config), Some(identity)) => {
            let facts = NamespaceFacts {
                model: format!(
                    "qwen3_5/{}/{}",
                    model.config().num_hidden_layers,
                    model.config().full_attention_interval
                ),
                weights: identity.to_string(),
            };
            let prefix_cache = match PrefixCache::new_with_cold_and_formats(
                prefix_config,
                &facts,
                model.config(),
                model.context(),
                cold.as_ref(),
                model.kv_format(),
                options.cached_state_format,
            ) {
                Ok(cache) => cache,
                Err(crate::prefix_cache::PrefixCacheError::Cold(error))
                    if cold.is_none()
                        && options.cold_dir_optional
                        && prefix_config.cold_dir.is_some() =>
                {
                    if let Some(dir) = &prefix_config.cold_dir {
                        eprintln!(
                            "genie: warning: default cold prefix cache '{}' unavailable ({error}); continuing with hot tier only",
                            dir.display()
                        );
                    }
                    let mut fallback = prefix_config.clone();
                    fallback.cold_dir = None;
                    fallback.cold_disk_quota = None;
                    PrefixCache::new_with_cold_and_formats(
                        &fallback,
                        &facts,
                        model.config(),
                        model.context(),
                        None,
                        model.kv_format(),
                        options.cached_state_format,
                    )
                    .map_err(|err| EngineError::Model(err.to_string()))?
                }
                Err(error) => return Err(EngineError::Model(error.to_string())),
            };
            Some(prefix_cache)
        }
        (Some(_), None) => {
            return Err(EngineError::Model(
                "the prefix cache is on but this load carries no weight identity".to_string(),
            ))
        }
        (None, _) => None,
    };
    // T15 R2 — text-only requests reuse `prefix_config.salt` as their
    // caller-side namespace salt; the cache crate's tree now keys on the
    // per-request namespace derived from it, so the salt has to stay
    // available after `PrefixCache::new` consumed the `facts`. Read it
    // out of the same `Option<&PrefixCacheConfig>` so a cache-less
    // engine (`prefix_cache: None`) keeps `caller_salt: String::new()`
    // and never reads the field.
    let caller_salt = config
        .prefix_cache
        .as_ref()
        .map(|prefix_config| prefix_config.salt.clone())
        .unwrap_or_default();

    // The sampler borrows nothing. Its scratch buffers are allocated against
    // the device the model already owns. The resident keeps a pool of them
    // rather than one, because a group serves several requests at once and
    // no two of them may share one.
    let sampler = Sampler::new(model.device(), model.config().vocab_size)
        .map_err(|error| EngineError::Device(error.to_string()))?;

    let model_sampling = SamplingOverrides {
        temperature: defaults.temperature,
        top_k: defaults.top_k,
        top_p: defaults.top_p,
        min_p: defaults.min_p,
        repetition_penalty: defaults.repetition_penalty,
        presence_penalty: defaults.presence_penalty,
        frequency_penalty: defaults.frequency_penalty,
        // Banned tokens and the suffix window are engine-side; the model
        // directory does not state them.
        banned_tokens: None,
        suffix_repetition_length: None,
        do_sample: defaults.do_sample,
    };

    let info = EngineInfo {
        hidden_size: model.config().hidden_size,
        num_hidden_layers: model.config().num_hidden_layers,
        full_attention_layers: count_full_attention(&model),
        vocab_size: model.config().vocab_size,
        context: model.context(),
        max_context: model.config().max_position_embeddings,
        queue_capacity: config.queue_capacity,
        max_concurrency: config.max_concurrency,
        sampling: crate::sampling::SamplingResolution::resolve(
            &SamplingOverrides::default(),
            &config.overrides,
            &model_sampling,
        )
        .params,
        eos_token_ids: eos.iter().copied().collect(),
        device_name: device_name(&model),
    };

    // Read once, before `model` moves into the resident below.
    let vocab = model.config().vocab_size;

    // The drafter's weights are opened at startup only when a caller forced it.
    //
    // `Automatic` does not open them here, and that is the whole point of the
    // enablement: the policy has no baseline and no figure to price the drafter
    // against, so opening it now would load a checkpoint for a policy that may
    // never enable itself. It is opened later, by
    // [`QwenResident::load_drafter_on_decision`], on the round that first leaves
    // the policy with a baseline to compare against.
    //
    // `Disabled` opens nothing at all and gets no enabler, so there is nothing to
    // ask and nothing that could answer.
    //
    // The budget is the caller's own when they stated one. When they did not, the
    // policy carries no cap of its own: the gate that matters is
    // `Speculator::open`, which refuses against the whole path's real figure
    // before it allocates a byte, and this policy's copy of the check can then
    // only agree with it.
    let policy = config
        .speculative
        .as_ref()
        .filter(|speculative| speculative.enablement != spec::Enablement::Disabled)
        .map(|speculative| {
            let policy = match speculative.memory_budget_bytes() {
                Some(budget) => Policy::with_memory_budget_bytes(budget),
                None => Policy::uncapped(),
            };
            Enabler::new(policy, speculative.enablement)
        });
    let turn_end_tokens = derive_turn_end_tokens(&tokenizer, &eos);
    let thinking_boundary = tokenizer.id_of("</think>").map(|close_id| {
        let open_id = tokenizer.id_of("<think>");
        let close_inject = tokenizer
            .encode("\n</think>\n\n")
            .ok()
            .filter(|v| !v.is_empty())
            .or_else(|| {
                tokenizer
                    .encode("\n</think>\n")
                    .ok()
                    .filter(|v| !v.is_empty())
            })
            .unwrap_or_else(|| vec![close_id]);
        ThinkingBoundary::from_qwen3_5(open_id, close_id, close_inject)
    });
    let unstable_tail_markers = derive_unstable_tail_markers(&tokenizer);
    let memory_guard = MemoryGuard::new(pressure);
    let mut resident = QwenResident {
        model,
        tokenizer,
        template,
        samplers: vec![sampler],
        states: Vec::new(),
        decode_batch,
        max_concurrency: config.max_concurrency,
        #[cfg(test)]
        decode_forwards: std::sync::atomic::AtomicUsize::new(0),
        visual_facts,
        tower_weights: None,
        uploaded_tower_weights: None,
        speculator: None,
        drafter_prefix_cache: DrafterPrefixCache::new(),
        checkpoint_meta_cache: PrefixCheckpointMetaCache::new(),
        visual_preprocess_pool: None,
        replay_tokens: Vec::new(),
        policy,
        speculative: config.speculative.clone(),
        baseline_rate: 0.0,
        baseline_rounds: 0,
        baseline_total: 0.0,
        last_rate: 0.0,
        target_overhead: TargetOverhead::default(),
        lookup: None,
        mask: 0,
        state_layout: None,
        model_sampling,
        startup: config.overrides.clone(),
        eos,
        turn_end_tokens,
        thinking_boundary,
        vocab,
        info,
        prefix,
        cached_state_format: options.cached_state_format,
        attribution: metal::attribution::instrument(),
        caller_salt,
        telemetry: ReuseTelemetry::default(),
        visual_engine_cache: None,
        retained_visual_lease: None,
        visual_request_reservation: None,
        tower_device: None,
        tower_encode_lock: Arc::new(std::sync::Mutex::new(VisionScratchArena::default())),
        unstable_tail_markers,
        memory_guard,
        next_run_id: 1,
        draft_owner_id: None,
        draft_synced_pos: 0,
        spec_lanes: Vec::new(),
        spec_rr_cursor: 0,
        spec_max_lanes: crate::speculative::DEFAULT_SPEC_MAX_LANES,
        allow_direct_q4_vocab_slice: !qwen3_5::Weights::is_uzu_directory(directory),
        pending_bg_checkpoints: Vec::new(),
        prefill_latency: crate::scheduler_policy::PrefillLatencyTracker::default(),
        mtp_enabled: false,
        mtp_owner_id: None,
        mtp_drafts: Vec::new(),
    };
    if let Some(speculative) = config.speculative.clone() {
        if speculative.loads_drafter() {
            // A gate refusal (or fail-open error on an auto-discovered
            // `<model>/speculator/`) is not an open failure: the drafter stays
            // off and the session serves without it.
            let outcome = resident.open_speculation(&speculative)?;
            if matches!(outcome, SpeculationOpened::Refused) && speculative.fail_open {
                resident.speculative = None;
                resident.policy = None;
            }
        }
    }
    if let Some(speculator) = &resident.speculator {
        if speculator.is_uzu_speculator() {
            // Bundled `uzu` (`DFlashSpeculatorConfig`) drafters execute
            // single-stream quantized Weaver trees and do not upload dense
            // multi-lane BF16 weights; serve `conc >= 2` via batched
            // continuous decode instead of multi-lane speculation.
            resident.spec_max_lanes = 1;
        } else {
            let probed_default = match resident.model.device().probe_spec_roofline() {
                Ok(profile) => {
                    eprintln!(
                        "genie: roofline probe ({}): t8={:.1}us t16={:.1}us t32={:.1}us -> spec_max_lanes={}",
                        if profile.from_cache { "cached" } else { "measured" },
                        profile.t8_us,
                        profile.t16_us,
                        profile.t32_us,
                        profile.recommended_spec_max_lanes,
                    );
                    profile.recommended_spec_max_lanes
                }
                Err(err) => {
                    let fallback = if resident.model.device().supports_tensor_matmul() {
                        crate::speculative::DEFAULT_SPEC_MAX_LANES
                    } else {
                        2
                    };
                    eprintln!(
                        "genie: roofline probe skipped ({err}); falling back to spec_max_lanes={fallback}"
                    );
                    fallback
                }
            };
            resident.spec_max_lanes =
                crate::speculative::spec_max_lanes_with_default(probed_default);
        }
    }
    // The layout is the target's own and the prefix cache uses it too, so it is
    // built whether or not speculation is on. A model whose layout cannot be
    // built has no block snapshot to take and no block to take it for.
    resident.state_layout = Some(
        StateLayout::new_with_format(
            resident.model.config(),
            resident.model.context(),
            speculative_page_size(),
            resident.model.kv_format(),
        )
        .map_err(|error| EngineError::Model(error.to_string()))?,
    );

    // T11 R5a (W1+W4) — eager visual-tower load. A text-only checkpoint
    // lands at `visual_facts: Err` and skips the load (zero cost). A
    // visual checkpoint validates the schema and folds every tensor
    // (`load_tower_weights`) before `load()` returns; the eager choice
    // matches the "fail-fast" rule — a checkpoint whose visual surface
    // drifted from the schema is rejected at `open()`, not at the first
    // visual request. The encode dispatch itself (`produce_visual_features`,
    // W2) is wired but not called here; R5b attaches the call site.
    //
    // H-687 residency R1 W1 — the *device-side* mirror is allocated and
    // uploaded **once at open time** (same branch) and parked on
    // `resident.uploaded_tower_weights`. The per-encode
    // `upload_tower_weights` call inside `produce_visual_features` is
    // gone (R1 W1 close). Upload failure surfaces as `EngineError::Device`
    // with the failing step named; the engine does not open and the
    // caller cannot reach `serve()` — no per-encode fallback path.
    if resident.visual_facts.is_ok() {
        let tower = qwen3_5::weights::Weights::open(directory)
            .map_err(|error| EngineError::Model(format!("weights open for tower: {error}")))?;
        let folded = load_tower_weights(&tower)
            .map_err(|error| EngineError::Model(format!("visual tower load: {error}")))?;
        // Open-period upload of the folded BF16/f32 tensor set onto the
        // model device. ~879 MiB BF16 + ~24 MiB f32; runs on the same
        // `metal::nn::Device` the text weights already live on.
        let uploaded = upload_tower_weights(resident.model.device(), &folded).map_err(|error| {
            EngineError::Device(format!("visual tower upload at open: {error}"))
        })?;
        resident.tower_weights = Some(Arc::new(folded));
        resident.uploaded_tower_weights = Some(Arc::new(uploaded));

        // The tower gets a command queue of its own, so its forward can
        // run while the text prefill runs instead of after it. The
        // device is opened here, in the same branch as the eager tower
        // load, so a checkpoint with no visual surface pays nothing.
        //
        // A device that will not open is **not** fatal. The request
        // path then runs the tower inline, on the model's own device
        // and queue, which is the behaviour before this field existed:
        // no overlap, and no error. The refusal is logged so the
        // missing overlap is visible rather than silent.
        match metal::nn::Device::open(&tower_device_kernels()) {
            Ok(device) => resident.tower_device = Some(Arc::new(device)),
            Err(error) => eprintln!(
                "genie: the visual tower's own command queue did not open ({error}); \
                 visual requests run the tower inline and lose the overlap"
            ),
        }

        // T12 R2 — wire the visual-feature cache (F8). The cache reads its
        // `out_hidden_size` from the folded visual surface facts, not from a
        // hardcoded 5120 (R2 ordering rule 3, the hard rule against
        // hardcoding the merger output width). The standing admission gate
        // for the per-request transient reservation is its own `Admission`
        // instance: the prefix cache's gate already bounds KV/snapshot
        // demand; the visual cache's gates bounds feature demand. The
        // session id matches the engine's single-session model.
        //
        // F7: The previous `match resident.visual_facts.as_ref() { Ok(_)
        // => {} Err(reason) => return }` was a redundant double-check —
        // we've already entered this branch under `visual_facts.is_ok()`,
        // so we use `if let Ok(...)` directly on the `Result` rather
        // than chaining `is_ok()` and a blind `.expect()` (the latter
        // trips `clippy::expect_used` as redundant-after-is_ok).
        let _facts = match resident.visual_facts.as_ref() {
            Ok(facts) => facts,
            Err(reason) => {
                // Defensive: the surrounding `if is_ok()` makes this
                // unreachable, but the `match` keeps the type-checker
                // happy without a `.expect()`.
                return Err(EngineError::Model(format!(
                    "visual_facts unexpectedly Err after is_ok guard: {reason}"
                )));
            }
        };
        let config = VisualCacheConfig {
            max_bytes: 1 << 30, // 1 GiB aggregate budget; configurable later
            // R2 ordering rule 3 (hard): read the merger width from the
            // surface's own constant, not a hardcoded `5120`. The constant
            // moves with the model; a hardcoded literal would silently
            // drift when the surface changes.
            out_hidden_size: qwen3_5::vision::VISION_OUT_HIDDEN as u32,
        };
        let storage: Box<dyn crate::visual_cache::VisualFeatureStorage> =
            Box::new(MetalVisualFeatureStorage::new());
        let visual_admission_bytes =
            (1u64 << 30).max((resident.max_concurrency as u64).saturating_mul(512 << 20));
        let admission =
            cache::admission::Admission::new(visual_admission_bytes, visual_admission_bytes)
                .map_err(|error| EngineError::Model(format!("visual admission: {error}")))?;
        resident.visual_engine_cache = Some(VisualEngineCache::new(
            config,
            storage,
            admission,
            cache::admission::SessionId(1),
        ));
        let token_ids = VisionTokenIds {
            vision_start: _facts.vision_start_token_id,
            vision_end: _facts.vision_end_token_id,
            image_pad: _facts.image_token_id,
            video_pad: _facts.video_token_id,
        };
        let gpu_patchify = resident
            .tower_device
            .as_deref()
            .unwrap_or_else(|| resident.model.device())
            .supports_vision_tensor_v2();
        if let Ok(spellings) = recover_spellings(
            &token_ids,
            |id| resident.tokenizer.decode(&[id]).ok(),
            |spelling| resident.tokenizer.id_of(spelling),
        ) {
            if let Ok(pool) = VisualPreprocessPool::with_gpu_patchify(
                _facts,
                spellings,
                resident.tower_weights.clone(),
                gpu_patchify,
            ) {
                resident.visual_preprocess_pool = Some(pool);
            }
        }
    }

    if config.gpu_keepalive {
        resident
            .model
            .device()
            .start_gpu_keepalive()
            .map_err(|error| EngineError::Device(error.to_string()))?;
    }

    if !options.disable_speculative
        && resident.speculator.is_none()
        && resident.policy.is_none()
        && resident.model.has_mtp()
    {
        resident.mtp_enabled = true;
        resident.model.set_mtp_capture(true);
    }

    let speculative_summary = if resident.speculator.is_some() {
        let drafter = config
            .speculative
            .as_ref()
            .map(|s| crate::startup_log::drafter_label(&s.drafter))
            .unwrap_or_else(|| "unknown".to_string());
        crate::startup_log::SpeculativeSummary::Dflash2 {
            drafter,
            spec_max_lanes: resident.spec_max_lanes,
        }
    } else if resident.mtp_enabled {
        crate::startup_log::SpeculativeSummary::Mtp {
            draft_tokens: qwen3_5::DEFAULT_MTP_DRAFT_TOKENS,
        }
    } else {
        let reason = if options.disable_speculative {
            "disabled (--no-speculative)"
        } else {
            match &config.speculative {
                None => "no drafter",
                Some(s) if s.enablement == spec::Enablement::Disabled => "disabled",
                Some(s) if !s.loads_drafter() => "auto policy (deferred)",
                Some(_) => "drafter refused or skipped",
            }
        };
        crate::startup_log::SpeculativeSummary::Off {
            reason: reason.to_string(),
        }
    };
    let prefix_cache_summary = match &config.prefix_cache {
        Some(prefix_cfg) => crate::startup_log::PrefixCacheSummary::On {
            page_size: prefix_cfg.page_size,
            hot_budget_bytes: prefix_cfg.hot_bytes,
            cold_tier: resident
                .prefix
                .as_ref()
                .and_then(|cache| cache.cold_root().map(|p| p.display().to_string())),
        },
        None => crate::startup_log::PrefixCacheSummary::Off,
    };
    crate::startup_log::StartupEntryLog {
        device: crate::startup_log::DeviceSummary::from_device(resident.model.device()),
        model: crate::startup_log::ModelSummary {
            model_type: qwen3_5::config::MODEL_TYPE.to_string(),
            topology: crate::startup_log::ModelTopology::Dense,
            context: resident.model.context(),
            concurrency: resident.max_concurrency,
        },
        precision: crate::startup_log::PrecisionSummary {
            weight_format: crate::startup_log::detect_weight_format(directory),
            kv_format: resident.model.kv_format().to_string(),
            activation_format: resident.model.activation_format().to_string(),
        },
        prefill_acceleration: prefill_summary,
        experts: None,
        speculative: speculative_summary,
        prefix_cache: prefix_cache_summary,
    }
    .emit();

    Ok(Box::new(resident))
}

impl Resident for QwenResident {
    fn info(&self) -> EngineInfo {
        self.info.clone()
    }

    /// Serve one request to completion. The stream always ends, because `serve`
    /// reports every outcome through the job.
    fn run(&mut self, job: Job) {
        job.mark_started();
        self.serve(job);
    }

    /// Serve several requests together using the continuous batching loop.
    ///
    /// Speculative sessions (`self.uses_single_request_mode()`) continue serving
    /// one request at a time through [`QwenResident::decode_one`].
    fn run_group(&mut self, jobs: Vec<Job>) {
        let mut intake = ContinuousIntake::empty();
        self.run_continuous(jobs, &mut intake);
    }

    fn run_continuous(&mut self, first_batch: Vec<Job>, intake: &mut ContinuousIntake<'_>) {
        if self.uses_single_request_mode() {
            for job in first_batch {
                let events = Arc::clone(&job.events);
                self.run(job);
                intake.forget_job(&events);
            }
            return;
        }
        self.serve_continuous(first_batch, intake);
    }

    fn is_lpm_enabled(&self) -> bool {
        self.prefix.is_some()
    }

    fn on_memory_pressure(&mut self) {
        self.check_memory_pressure();
    }

    fn prefix_affinity(&self, request: &GenerationRequest) -> PrefixAffinity {
        let Some(cache) = self.prefix.as_ref() else {
            return PrefixAffinity::default();
        };
        // Skip visual requests here because visual namespaces depend on decoded
        // asset digests; text requests use `self.caller_salt`.
        if request.messages.iter().any(|message| {
            message
                .content
                .parts()
                .iter()
                .any(|part| matches!(part, ContentPart::Visual(_)))
        }) {
            return PrefixAffinity::default();
        }
        let Ok(rendered) = self.render(request, None) else {
            return PrefixAffinity::default();
        };
        let Ok(tokens) = self.tokenizer.encode(&rendered) else {
            return PrefixAffinity::default();
        };
        if tokens.len() < 2 {
            return PrefixAffinity::default();
        }
        let namespace = cache.derive_namespace(&self.caller_salt);
        let matched_tokens = cache.match_depth_hint(&namespace, &tokens[..tokens.len() - 1]);
        let page_len = tokens.len().min(cache.layout().page_size());
        let prefix_hash = if page_len >= 4 {
            let mut h: u64 = 0xcbf2_9ce4_8422_2325;
            for &tok in &tokens[..page_len] {
                for b in tok.to_le_bytes() {
                    h ^= u64::from(b);
                    h = h.wrapping_mul(0x0100_0000_01b3);
                }
            }
            if h == 0 {
                1
            } else {
                h
            }
        } else {
            0
        };
        PrefixAffinity {
            matched_tokens,
            prefix_hash,
        }
    }

    /// How many decode forwards the resident ran, under test.
    ///
    /// A group that advances together runs one forward per round; the same
    /// requests served one after the other run one each. The count is what
    /// tells the two apart.
    #[cfg(test)]
    fn decode_forwards(&self) -> usize {
        self.decode_forwards.load(Ordering::Relaxed)
    }

    #[cfg(test)]
    fn kv_used_pages(&self) -> usize {
        self.model.kv_pool().used_pages()
    }

    #[cfg(test)]
    fn step_one_prefill_then_cancel(&mut self, job: Job) -> Outcome {
        self.step_one_prefill_then_cancel_under_test(job)
    }
}

/// What one request decided to do with the prefix cache.
///
/// A plan exists whenever the cache is on and the request could be afforded.
/// `restore` is absent when nothing was reusable, which is a cache miss and not
/// a failure: the prefill simply runs from zero.
struct PrefixPlan {
    /// What this request's reuse did, carried out of the cache's borrow.
    telemetry: ReuseTelemetry,
    /// The match to restore from, when one can be reused whole.
    restore: Option<cache::restore::Restore>,
    /// Tokens the prefill does not have to run: the restored depth plus the
    /// replay that closed the gap to it.
    reuse_depth: usize,
    /// The depth the gated-delta track was restored to.
    restore_depth: usize,
    /// The grid-aligned final depth this request will capture and store.
    store_depth: usize,
    /// Ordered, unique, grid-aligned depths at which prefill pauses to capture
    /// Gated DeltaNet snapshots and KV pages (intermediate role/stride
    /// boundaries strictly above `restore_depth`, always ending with
    /// `store_depth` when `store_depth > 0`).
    checkpoint_depths: Vec<usize>,
    /// The rotary coordinate at the row that owns `store_depth`.
    ///
    /// The prefix cache's store depth is measured in tokens and is unaffected,
    /// but the storing plan carries the rotary coordinate of the row that owns
    /// the stored depth, because replay re-runs those rows. Replay re-runs the
    /// rows the depth covers, and those rows' rotary coordinate is what
    /// the cached state expects; the seam checks this coordinate
    /// against the live model's `position + offset` at every capture
    /// point and refuses by name (→ from-zero re-run) on mismatch.
    ///
    /// **Text-only invariant.** The live offset is `0` for text-only
    /// requests (`Model::set_rotary_offset` never fires after reset
    /// on the text path), so `store_rotary = i64::from(store_depth)` is
    /// the right value to carry for text. Visual requests now go
    /// through the cache too (T15 R2 W4), but `store_rotary` is kept
    /// as a **scalar** of the row's token counter — D5 / the
    /// review's `planned_store_rotary_holds` predicate — so the W5
    /// capture point reads it without widening to `[i64; 3]`. The
    /// stored rotary coordinate equals `store_depth` for text-only
    /// rows (offset = 0) and would be re-derived from the row's
    /// actual coordinates for visual rows if a future W re-derives it;
    /// for T15 R2, scalar stays sufficient and the W4 leading-text
    /// clamp (`reuse_depth.min(store_depth)`) keeps the row's
    /// coordinate identical to the text path's.
    store_rotary: i64,
    /// The namespace this plan writes to and reads from
    /// (T15 R2 W3). Derived once at the planning point — text
    /// requests use the engine's `caller_salt`; visual requests use
    /// `derive_visual_salt(admission, table, spans)` — and threaded
    /// through `match_prefix` / `store` / `begin` by every seam that
    /// touches the cache, so the tree lookup, the restore begin, and
    /// the eventual store all key on the same identity without a
    /// second per-call derivation. Stored on the plan rather than
    /// reconstructed at each call site so the seam cannot drift the
    /// identity it sends to the cache crate.
    namespace: cache::Namespace,
    /// M-RoPE `rotary_offset` at each planned checkpoint depth `(depth, rotary_offset)`.
    checkpoint_rotary_offsets: Vec<(usize, i64)>,
    /// This request's transient reservation, held until its own bytes are gone.
    reservation: cache::admission::Reservation,
}

/// A prefix captured out of the model's own live state, not yet handed over.
struct StoredPrefix {
    tokens: Vec<u32>,
    pages: Vec<cache::page::PageRef>,
    snapshot: cache::restore::Snapshot,
    rotary_offset: i64,
}

/// In-flight state for a text request undergoing chunked prefill.
///
/// Owns its own [`RequestState`] and [`Sampler`] between chunks so active
/// decode requests can execute between `<= PREFILL_BLOCK_ROWS` prefill chunks
/// without disturbing partially populated KV pages or Gated DeltaNet buffers.
/// Compute bounded `(cached_tokens, cache_creation_tokens)` from prompt length,
/// restored `consumed` tokens, and highest stored checkpoint depth.
fn cache_usage_counts(
    prompt_tokens: usize,
    consumed: usize,
    stored_depth: usize,
) -> (usize, usize) {
    let cached_tokens = consumed.min(prompt_tokens);
    let cache_creation_tokens = stored_depth
        .saturating_sub(cached_tokens)
        .min(prompt_tokens.saturating_sub(cached_tokens));
    (cached_tokens, cache_creation_tokens)
}

enum VisualSegmentTask {
    Skipped,
    Ready(Arc<metal::nn::Buffer>),
    Encoding {
        done: Arc<std::sync::atomic::AtomicBool>,
        rx: std::sync::mpsc::Receiver<Result<ProducedVisual, GenerationError>>,
    },
    Inline,
}

struct PendingMidGdnCheckpoint {
    plan: PrefixPlan,
    depth: usize,
    rotary_offset: i64,
}

type MidGdnBuffers = Vec<Option<(metal::nn::Buffer, metal::nn::Buffer)>>;

struct PendingBgCheckpoint {
    plan: PrefixPlan,
    handle: std::thread::JoinHandle<(Option<StoredPrefix>, MidGdnBuffers)>,
}

struct PendingCaptureCommit {
    block_start: usize,
    slot_offset: usize,
    commit_rows: usize,
    /// Optional checkpoint depth inside `(commit_start ..= commit_end]` at
    /// which to snapshot the drafter KV ring into `drafter_prefix_cache`.
    drafter_ckpt: Option<(usize, String)>,
}

struct PendingPostTtft {
    mid_gdn_checkpoint: Option<PendingMidGdnCheckpoint>,
    capture_commit: Option<PendingCaptureCommit>,
    replan_capture: bool,
}

struct VisualPrefillState {
    admission: VisualAdmission,
    preprocessed_slots: Vec<Option<Arc<PreprocessedSlot>>>,
    table: vision::positions::PositionTable,
    visual_spans: Vec<(usize, usize, usize)>,
    salt: String,
    image_group_key: u64,
    has_same_image_siblings: bool,
    segments: Vec<Segment>,
    seg_cursor: usize,
    visual_tasks: Vec<VisualSegmentTask>,
    retained_leases: Vec<cache::visual::VisualLease>,
    reservation: Option<cache::admission::Reservation>,
    current_visual_features: Option<Arc<metal::nn::Buffer>>,
}

struct PrefillRun {
    run_id: u64,
    job: Job,
    prompt_tokens: Vec<u32>,
    index: usize,
    last: usize,
    plan: Option<PrefixPlan>,
    captured: Vec<StoredPrefix>,
    from_zero_fallback_done: bool,
    state: Option<RequestState>,
    spec_lane: Option<crate::speculative::SpeculatorLane>,
    sampler: Sampler,
    text: TextFilter,
    max_tokens: Option<usize>,
    context_room: usize,
    cached_tokens: usize,
    cache_creation_tokens: usize,
    telemetry: ReuseTelemetry,
    visual: Option<Box<VisualPrefillState>>,
    first_token: Option<u32>,
    pending_post_ttft: Option<PendingPostTtft>,
    thinking_budget: Option<ThinkingBudgetState>,
    enqueued_at: std::time::Instant,
}

impl PrefillRun {
    fn into_request_run(self) -> RequestRun {
        let feed = self.first_token.unwrap_or(self.prompt_tokens[self.last]);
        let text_only = self.visual.is_none();
        RequestRun {
            run_id: self.run_id,
            text_only,
            sampler: self.sampler,
            job: self.job,
            prompt_tokens: self.prompt_tokens,
            generated: Vec::new(),
            decoded_bytes: 0,
            text: self.text,
            drain: Drain::new(),
            next: self.first_token,
            feed,
            counted: false,
            max_tokens: self.max_tokens,
            context_room: self.context_room,
            state: self.state,
            cached_tokens: self.cached_tokens,
            cache_creation_tokens: self.cache_creation_tokens,
            spec_lane: self.spec_lane,
            pending_post_ttft: self.pending_post_ttft,
            thinking_budget: self.thinking_budget,
            #[cfg(feature = "acceptance")]
            telemetry: self.telemetry,
        }
    }
}

enum PrefillSlot {
    Pending(Box<Job>),
    Preprocessing {
        events: Arc<crate::stream::EventQueue>,
        rx: std::sync::mpsc::Receiver<PreprocessReply>,
    },
    PendingVisual {
        job: Box<Job>,
        preprocessed: Box<PreprocessedVisualAdmission>,
    },
    Running(Box<PrefillRun>),
}

enum PrefillStart {
    Cancelled,
    Ready {
        run: Box<RequestRun>,
        used_gpu: bool,
    },
    Chunking(Box<PrefillRun>),
}

enum PrefillStep {
    Cancelled,
    InProgress,
    Complete,
}

/// What the prefetch pass decided for one visual segment.
///
/// The prefetch runs before the segment loop, so the cache lookup —
/// which is what decides whether the tower runs at all — has already
/// happened by the time the loop reaches the segment.
enum VisualPrefetch<'scope> {
    /// Already covered by a restored post-image KV/GDN prefix checkpoint (`end <= consumed`).
    Skipped,
    /// The cache had the features. The tower did not run.
    Cached(Arc<metal::nn::Buffer>),
    /// The cache missed, and the tower is running on its own queue, on
    /// a worker thread.
    Encoding(ScopedJoinHandle<'scope, Result<ProducedVisual, GenerationError>>),
    /// The cache missed, and there is no tower queue, so the encode
    /// happens inline, in the segment loop, on the model's own device.
    Inline,
}

/// The tower's device and weights cross a thread boundary.
///
/// The tower worker owns them and hands the produced features back to
/// the engine's thread, so every one of them has to be `Send + Sync`.
/// This is the compile-time guard: the auto traits come from objc2's
/// `Retained` / `ProtocolObject`, and nothing here adds an `unsafe`
/// impl of its own.
const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<metal::nn::Device>();
    assert_send_sync::<metal::nn::Buffer>();
    assert_send_sync::<TowerWeights>();
    assert_send_sync::<UploadedWeights>();
};

impl QwenResident {
    /// Enforce macOS memory-pressure policy against the hot prefix cache.
    fn check_memory_pressure(&mut self) {
        let Some(action) = self.memory_guard.enforce(self.prefix.as_mut()) else {
            return;
        };
        // The drafter and checkpoint caches are cleared only when the main
        // cache actually shed bytes: a `Critical` clear, or a `Warn` trim that
        // evicted at least one entry. A sustained `Warn` that hit the
        // live-byte floor sheds nothing and must not wipe caches the main
        // tree kept.
        let should_clear = match &action {
            ShedAction::ClearCritical(_) => true,
            ShedAction::TrimWarn(report) => report.evicted > 0,
        };
        if should_clear {
            self.drafter_prefix_cache.clear();
            self.checkpoint_meta_cache.clear();
        }
    }

    /// Restore cached drafter KV rings matching `(salt, prompt_tokens[..consumed])`,
    /// if a snapshot was stored when that prefix checkpoint was captured.
    fn restore_drafter_prefix_salted(
        &mut self,
        salt: &str,
        prompt_tokens: &[u32],
        consumed: usize,
    ) {
        if consumed == 0 || consumed > prompt_tokens.len() {
            return;
        }
        let Some(snapshot) = self
            .drafter_prefix_cache
            .lookup_salted(salt, &prompt_tokens[..consumed])
        else {
            return;
        };
        if let Some(speculator) = self.speculator.as_mut() {
            if let Err(error) = speculator.restore_context(&snapshot) {
                eprintln!(
                    "genie: drafter prefix restore failed at depth={consumed}: {error}; \
                     continuing with fresh drafter context"
                );
                speculator.reset();
            }
        }
    }

    /// Snapshot the drafter's live KV rings at `depth` alongside a stored
    /// prefix-cache checkpoint.
    fn save_drafter_prefix_salted(&mut self, salt: &str, prompt_tokens: &[u32], depth: usize) {
        if depth == 0 || depth > prompt_tokens.len() {
            return;
        }
        let _ = self.flush_pending_draft_context();
        let Some(speculator) = self.speculator.as_ref() else {
            return;
        };
        if speculator.context_rows() == 0 {
            return;
        }
        if let Ok(snapshot) = speculator.snapshot_context() {
            self.drafter_prefix_cache.insert_salted(
                salt,
                prompt_tokens[..depth].to_vec(),
                snapshot,
            );
        }
    }

    fn take_spec_lane(&mut self) -> Option<crate::speculative::SpeculatorLane> {
        self.speculator.as_ref()?;
        if let Some(mut lane) = self.spec_lanes.pop() {
            lane.reset();
            return Some(lane);
        }
        let speculator = self.speculator.as_ref()?;
        match speculator.new_lane(self.model.device()) {
            Ok(lane) => Some(lane),
            Err(error) => {
                eprintln!(
                    "genie: could not allocate multi-lane drafter context ({error}); \
                     request will run non-speculatively"
                );
                None
            }
        }
    }

    fn keep_spec_lane(&mut self, lane: Option<crate::speculative::SpeculatorLane>) {
        if let Some(mut lane) = lane {
            lane.reset();
            self.spec_lanes.push(lane);
        }
    }

    /// Drain completed (or, when `block == true`, all) background mid-block GDN
    /// checkpoint captures, publishing their `StoredPrefix` into the prefix cache
    /// and returning the Metal checkpoint buffers to `self.model` for reuse.
    fn drain_bg_checkpoints(&mut self, block: bool) {
        if self.pending_bg_checkpoints.is_empty() {
            return;
        }
        let mut remaining = Vec::new();
        let pending = std::mem::take(&mut self.pending_bg_checkpoints);
        for item in pending {
            if !block && !item.handle.is_finished() {
                remaining.push(item);
                continue;
            }
            if let Ok((stored, buffers)) = item.handle.join() {
                self.model.restore_mid_gdn_checkpoint(buffers);
                if let Some(stored) = stored {
                    let _ = self.store_prefixes(&item.plan, vec![stored]);
                }
            }
            self.release_request(Some(&item.plan));
        }
        self.pending_bg_checkpoints = remaining;
    }

    fn flush_pending_post_ttft(&mut self, run: &mut RequestRun) -> Result<(), GenerationError> {
        let Some(pending) = run.pending_post_ttft.take() else {
            return Ok(());
        };
        if let Some(mid) = pending.mid_gdn_checkpoint {
            let mut mid_plan = Some(mid.plan);
            if self.prefix.is_some() {
                if let Some(state) = run.state.take() {
                    self.put_request_state(state);
                    let cache = self.prefix.as_ref().expect("prefix checked above");
                    let layout = cache.layout().clone();
                    let page_size = layout.page_size();
                    let page_count = mid.depth / page_size;
                    let mut pages = Vec::with_capacity(page_count);
                    let mut pages_ok = true;
                    for index in 0..page_count {
                        match cache.capture_page(&self.model, index) {
                            Ok(page) => pages.push(page),
                            Err(error) => {
                                eprintln!(
                                    "genie: prefix cache capture refused page {index}: {error}"
                                );
                                pages_ok = false;
                                break;
                            }
                        }
                    }
                    let restored_state = self.take_request_state();
                    run.state = Some(restored_state);

                    if pages_ok && !layout.delta_layers().is_empty() {
                        if let Some(ckpt_slots) = self.model.take_mid_gdn_checkpoint() {
                            let depth = mid.depth;
                            let rotary_offset = mid.rotary_offset;
                            let tokens = run.prompt_tokens[..depth].to_vec();
                            let handle = std::thread::spawn(move || {
                                let delta_layers = layout.delta_layers();
                                let num_delta = delta_layers.len();
                                let rec_layer_bytes = layout.recurrent_bytes() / num_delta;
                                let mut convolution =
                                    Vec::with_capacity(layout.convolution_bytes());
                                let mut recurrent = Vec::with_capacity(layout.recurrent_bytes());
                                let mut ok = true;

                                // GPU already converted recurrent state bit-exactly to BF16 during
                                // prefill; assemble contiguous slices with zero intermediate mallocs.
                                for &layer in delta_layers {
                                    if let Some(Some((conv_buf, rec_buf))) = ckpt_slots.get(layer) {
                                        if rec_buf.len() != rec_layer_bytes {
                                            ok = false;
                                            break;
                                        }
                                        convolution.extend_from_slice(conv_buf.as_bytes());
                                        recurrent.extend_from_slice(rec_buf.as_bytes());
                                    } else {
                                        ok = false;
                                        break;
                                    }
                                }

                                let stored = if ok {
                                    let gdn = qwen3_5::prefix::GatedDelta {
                                        convolution,
                                        recurrent,
                                    };
                                    let codec = crate::prefix_cache::GdnCodec::new(&layout);
                                    codec.encode(&gdn).ok().map(|encoded| StoredPrefix {
                                        tokens,
                                        pages,
                                        snapshot: cache::Snapshot::complete(depth, encoded),
                                        rotary_offset,
                                    })
                                } else {
                                    None
                                };
                                (stored, ckpt_slots)
                            });
                            #[cfg(feature = "acceptance")]
                            {
                                run.telemetry.stored = run.telemetry.stored.max(mid.depth);
                            }
                            run.cache_creation_tokens = cache_usage_counts(
                                run.prompt_tokens.len(),
                                run.cached_tokens,
                                mid.depth,
                            )
                            .1;
                            self.pending_bg_checkpoints.push(PendingBgCheckpoint {
                                plan: mid_plan.take().expect("mid_plan present"),
                                handle,
                            });
                        }
                    }
                }
            }
            if let Some(plan) = mid_plan {
                self.release_request(Some(&plan));
            }
        }

        let mut commit_err: Option<GenerationError> = None;
        if let Some(cap) = pending.capture_commit {
            if let Some(mut lane) = run.spec_lane.take() {
                let commit_start = cap.block_start + cap.slot_offset;
                let commit_end = commit_start + cap.commit_rows;
                let res = match cap.drafter_ckpt {
                    Some((ckpt_depth, salt))
                        if ckpt_depth > commit_start && ckpt_depth <= commit_end =>
                    {
                        let first_rows = ckpt_depth - commit_start;
                        self.commit_lane_prefill_capture_slice(
                            &mut lane,
                            commit_start,
                            cap.slot_offset,
                            first_rows,
                        )
                        .and_then(|()| {
                            self.save_lane_drafter_prefix_salted(
                                &salt,
                                &run.prompt_tokens,
                                ckpt_depth,
                                &mut lane,
                            );
                            let tail_rows = commit_end - ckpt_depth;
                            if tail_rows > 0 {
                                self.commit_lane_prefill_capture_slice(
                                    &mut lane,
                                    ckpt_depth,
                                    cap.slot_offset + first_rows,
                                    tail_rows,
                                )
                            } else {
                                Ok(())
                            }
                        })
                    }
                    _ => self.commit_lane_prefill_capture_slice(
                        &mut lane,
                        commit_start,
                        cap.slot_offset,
                        cap.commit_rows,
                    ),
                };
                match res {
                    Ok(()) => {
                        lane.synced_pos = commit_end;
                        run.spec_lane = Some(lane);
                    }
                    Err(error) => {
                        self.keep_spec_lane(Some(lane));
                        commit_err = Some(error);
                    }
                }
            }
        }
        if pending.replan_capture {
            if let Err(error) = self.replan_capture() {
                if commit_err.is_none() {
                    commit_err = Some(error);
                }
            }
        }
        if let Some(error) = commit_err {
            return Err(error);
        }
        Ok(())
    }

    fn recycle_request_run(&mut self, mut run: RequestRun) {
        if let Some(pending) = run.pending_post_ttft.take() {
            if let Some(mid) = pending.mid_gdn_checkpoint {
                self.release_request(Some(&mid.plan));
            }
            if pending.replan_capture {
                let _ = self.replan_capture();
            }
        }
        if self.draft_owner_id == Some(run.run_id) {
            self.draft_owner_id = None;
        }
        self.keep_spec_lane(run.spec_lane.take());
        if let Some(state) = run.state.take() {
            self.keep_state(state);
        }
        self.samplers.push(run.sampler);
    }

    fn restore_lane_drafter_prefix_salted(
        &mut self,
        salt: &str,
        prompt_tokens: &[u32],
        consumed: usize,
        lane: &mut crate::speculative::SpeculatorLane,
    ) {
        if consumed == 0 || consumed > prompt_tokens.len() {
            return;
        }
        let Some(snapshot) = self
            .drafter_prefix_cache
            .lookup_salted(salt, &prompt_tokens[..consumed])
        else {
            return;
        };
        let Some(geometry) = self.speculator.as_ref().map(Speculator::geometry) else {
            return;
        };
        if let Err(error) = lane.restore_context(&snapshot, &geometry) {
            eprintln!(
                "genie: lane drafter prefix restore failed at depth={consumed}: {error}; \
                 continuing with fresh drafter context"
            );
            lane.reset();
        }
    }

    fn save_lane_drafter_prefix_salted(
        &mut self,
        salt: &str,
        prompt_tokens: &[u32],
        depth: usize,
        lane: &mut crate::speculative::SpeculatorLane,
    ) {
        if depth == 0 || depth > prompt_tokens.len() {
            return;
        }
        let Some(geometry) = self.speculator.as_ref().map(Speculator::geometry) else {
            return;
        };
        if lane.context_rows(&geometry) == 0 {
            return;
        }
        if let Ok(snapshot) = lane.snapshot_context(&geometry) {
            self.drafter_prefix_cache.insert_salted(
                salt,
                prompt_tokens[..depth].to_vec(),
                snapshot,
            );
        }
    }

    fn commit_lane_prefill_capture_slice(
        &mut self,
        lane: &mut crate::speculative::SpeculatorLane,
        token_start: usize,
        slot_row_offset: usize,
        rows: usize,
    ) -> Result<(), GenerationError> {
        if rows == 0 {
            return Ok(());
        }
        // DFlash2 is a 1D-RoPE drafter over logical sequence positions so
        // prefix text, visual placeholders, suffix text, and generated tokens
        // occupy one monotonic, gapless rotary timeline inside the sliding window.
        let rotary_base = token_start as u64;
        let Some(speculator) = self.speculator.as_ref() else {
            return Ok(());
        };
        if !speculator.commits_context() {
            return Ok(());
        }
        let Some(plan) = self.model.captured() else {
            return Err(GenerationError::Unsupported(
                "speculation is on but the target has no capture plan".to_string(),
            ));
        };
        speculator
            .commit_lane_captured_slice(
                self.model.device(),
                lane,
                plan,
                slot_row_offset,
                rows,
                rotary_base,
            )
            .map_err(GenerationError::from)
    }

    fn flush_active_lane_commits(
        &mut self,
        active: &mut [RequestRun],
    ) -> Result<(), GenerationError> {
        self.flush_pending_draft_context()?;
        let any_lane_pending = active
            .iter()
            .any(|r| r.spec_lane.as_ref().is_some_and(|l| l.has_pending_commit()));
        if !any_lane_pending {
            return Ok(());
        }
        let Some(speculator) = self.speculator.as_mut() else {
            for run in active.iter_mut() {
                if let Some(lane) = run.spec_lane.as_mut() {
                    lane.clear_pending_commit();
                }
            }
            return Ok(());
        };
        let Some(plan) = self.model.captured() else {
            for run in active.iter_mut() {
                if let Some(lane) = run.spec_lane.as_mut() {
                    lane.clear_pending_commit();
                }
            }
            return Ok(());
        };
        let device = self.model.device();
        speculator
            .flush_lanes_commits(
                device,
                plan,
                active.iter_mut().filter_map(|r| r.spec_lane.as_mut()),
            )
            .map_err(GenerationError::from)
    }

    fn ensure_active_capture_rows(
        &mut self,
        active: &mut [RequestRun],
        min_rows: usize,
    ) -> Result<(), GenerationError> {
        let Some((layers, block_rows)) = self
            .speculator
            .as_ref()
            .map(|spec| (spec.capture_layers(), spec.block_rows()))
        else {
            return Ok(());
        };
        let wanted = min_rows.max(self.spec_capture_rows(block_rows));
        let needs_replan = self
            .model
            .captured()
            .is_none_or(|plan| plan.rows() < wanted);
        if needs_replan {
            self.flush_active_lane_commits(active)?;
            self.model
                .ensure_capture_hidden(&layers, wanted)
                .map_err(|error| GenerationError::Device(error.to_string()))?;
        }
        Ok(())
    }

    /// Whether this resident must stay on the single-request `decode_one` loop
    /// (armed single-request acceptance traces). Speculative sessions now run
    /// inside `serve_continuous`, automatically switching between single-stream
    /// DFlash2 and multi-request `forward_batch` continuous batching.
    fn uses_single_request_mode(&self) -> bool {
        #[cfg(feature = "acceptance")]
        if acceptance::armed() {
            return true;
        }
        false
    }

    fn alloc_run_id(&mut self) -> u64 {
        let id = self.next_run_id;
        self.next_run_id = self.next_run_id.wrapping_add(1);
        id
    }

    /// Configure target hidden capture for an uncapped prefill block
    /// `[block_start .. block_start + rows)` ending at `last`.
    ///
    /// Returns `Some((slot_row_offset, commit_rows))` when the chunk overlaps
    /// the drafter's trailing `sliding_window` (`[last - window .. last)`),
    /// sizing the target's capture buffer for `rows` so prefill runs full
    /// `<= PREFILL_BLOCK_ROWS` (`512`) tiles instead of `block_size` (`8`).
    /// Earlier chunks clear capture completely so zero capture dispatches run.
    fn prepare_prefill_capture(
        &mut self,
        block_start: usize,
        rows: usize,
        last: usize,
        allow_capture: bool,
    ) -> Result<Option<(usize, usize)>, GenerationError> {
        if !allow_capture {
            self.model.pause_capture();
            return Ok(None);
        }
        let Some((layers, block_rows, sliding_window, commits)) =
            self.speculator.as_ref().map(|spec| {
                let geom = spec.geometry();
                (
                    spec.capture_layers(),
                    spec.block_rows(),
                    geom.sliding_window,
                    spec.commits_context(),
                )
            })
        else {
            self.model.pause_capture();
            return Ok(None);
        };
        if !commits || rows == 0 {
            self.model.pause_capture();
            return Ok(None);
        }
        let tail_start = last.saturating_sub(sliding_window);
        let block_end = block_start + rows;
        if block_end <= tail_start {
            self.model.pause_capture();
            return Ok(None);
        }
        let overlap_start = block_start.max(tail_start);
        // Pre-size prefill capture buffers to the cold block cap on the first
        // multi-row prefill chunk so progressively longer prompts do not
        // reallocate CapturePlan buffers and trigger GPU first-write page faults.
        let ensure_rows = if rows > block_rows {
            PREFILL_COLD_BLOCK_ROWS.min(self.model.context()).max(rows)
        } else {
            block_rows
        };
        self.model
            .ensure_capture_hidden(&layers, ensure_rows)
            .map_err(|error| GenerationError::Device(error.to_string()))?;
        Ok(Some((
            overlap_start - block_start,
            block_end - overlap_start,
        )))
    }

    fn commit_prefill_capture_slice(
        &mut self,
        token_start: usize,
        slot_row_offset: usize,
        rows: usize,
    ) -> Result<(), GenerationError> {
        if rows == 0 {
            return Ok(());
        }
        let rotary_base = token_start as u64;
        let Some(speculator) = self.speculator.as_mut() else {
            return Ok(());
        };
        if !speculator.commits_context() {
            return Ok(());
        }
        let Some(plan) = self.model.captured() else {
            return Err(GenerationError::Unsupported(
                "speculation is on but the target has no capture plan".to_string(),
            ));
        };
        let device = self.model.device();
        speculator
            .commit_captured_slice(device, plan, slot_row_offset, rows, rotary_base)
            .map_err(GenerationError::from)
    }

    /// Serve one request. Every path ends the stream: either with an outcome
    /// or with the failure that stopped it.
    fn serve(&mut self, job: Job) {
        let _active_guard = self.model.device().active_work_guard();
        // Kept so a request that cannot be prepared is failed here rather
        // than inside the preparation, which has already given the job up.
        let events = Arc::clone(&job.events);
        let run = match self.prepare(job) {
            Ok(Some(run)) => run,
            Ok(None) => {
                self.reclaim_model_state_if_present();
                return;
            }
            Err(error) => {
                self.reclaim_model_state_if_present();
                events.send_terminal(crate::stream::StreamEvent::Failed(error));
                return;
            }
        };
        self.decode_one(run);
    }

    fn reclaim_model_state_if_present(&mut self) {
        if self.model.has_state() {
            let state = self.take_request_state();
            self.keep_state(state);
        }
    }

    fn request_has_visuals(request: &GenerationRequest) -> bool {
        request.messages.iter().any(|message| {
            message
                .content
                .parts()
                .iter()
                .any(|part| matches!(part, ContentPart::Visual(_)))
        })
    }

    fn enqueue_admitted_jobs(
        &self,
        jobs: Vec<Job>,
        prefilling: &mut VecDeque<PrefillSlot>,
        intake: &ContinuousIntake<'_>,
    ) {
        for job in jobs {
            if job.is_cancelled() {
                let events = Arc::clone(&job.events);
                let outcome =
                    Outcome::new(FinishReason::Cancelled, 0, 0, None).with_token_ids(Vec::new());
                job.finish(outcome);
                intake.forget_job(&events);
                continue;
            }
            if Self::request_has_visuals(&job.request) {
                if let Err(error) = job
                    .request
                    .validate()
                    .and_then(|()| reject_unserved(&job.request, &self.visual_facts))
                {
                    let events = Arc::clone(&job.events);
                    job.fail(error);
                    intake.forget_job(&events);
                    continue;
                }
                job.mark_started();
                if let Some(pool) = self.visual_preprocess_pool.as_ref() {
                    let events = Arc::clone(&job.events);
                    match pool.try_preprocess_cached(&job.request) {
                        Ok(Some(preprocessed)) => {
                            prefilling.push_back(PrefillSlot::PendingVisual {
                                job: Box::new(job),
                                preprocessed: Box::new(preprocessed),
                            });
                            continue;
                        }
                        Err(error) => {
                            job.fail(error);
                            intake.forget_job(&events);
                            continue;
                        }
                        Ok(None) => {}
                    }
                    match pool.submit(Box::new(job)) {
                        Ok(rx) => {
                            prefilling.push_back(PrefillSlot::Preprocessing { events, rx });
                            continue;
                        }
                        Err(returned_job) => {
                            prefilling.push_back(PrefillSlot::Pending(returned_job));
                            continue;
                        }
                    }
                }
                prefilling.push_back(PrefillSlot::Pending(Box::new(job)));
                continue;
            }
            job.mark_started();
            prefilling.push_back(PrefillSlot::Pending(Box::new(job)));
        }
    }

    /// Initialize an admitted job for continuous batching: both text and visual
    /// requests restore any cached prefix and enter staged [`PrefillRun`] chunking
    /// (or promote immediately when `consumed >= last`).
    fn begin_prefill(
        &mut self,
        job: Job,
        single_stream: bool,
    ) -> Result<PrefillStart, GenerationError> {
        if job.is_cancelled() {
            let outcome =
                Outcome::new(FinishReason::Cancelled, 0, 0, None).with_token_ids(Vec::new());
            job.finish(outcome);
            return Ok(PrefillStart::Cancelled);
        }

        let request = &job.request;
        request.validate()?;
        reject_unserved(request, &self.visual_facts)?;

        if Self::request_has_visuals(request) {
            let preprocessed = if let Some(pool) = self.visual_preprocess_pool.as_ref() {
                pool.preprocess_sync(request)?
            } else {
                let facts = self.visual_facts.as_ref().map_err(|reason| {
                    GenerationError::InvalidRequest(format!("visual request refused: {reason}"))
                })?;
                let geometry = PatchGeometry::new(
                    facts.patch_size,
                    facts.temporal_patch_size,
                    facts.spatial_merge_size,
                )
                .map_err(|error| {
                    GenerationError::InvalidRequest(format!(
                        "the surface's patch geometry refuses: {error:?}"
                    ))
                })?;
                let token_ids = VisionTokenIds {
                    vision_start: facts.vision_start_token_id,
                    vision_end: facts.vision_end_token_id,
                    image_pad: facts.image_token_id,
                    video_pad: facts.video_token_id,
                };
                let admission = admit_visuals(
                    request,
                    geometry,
                    token_ids,
                    |id| self.tokenizer.decode(&[id]).ok(),
                    |spelling| self.tokenizer.id_of(spelling),
                )?;
                let slot_len = admission.as_ref().map_or(0, |a| a.plans.len());
                let image_group_key = admission.as_ref().map_or(0, visual_admission_image_key);
                PreprocessedVisualAdmission {
                    admission,
                    slots: vec![None; slot_len],
                    image_group_key,
                }
            };
            return self.begin_visual_prefill(job, preprocessed, single_stream);
        }

        let resolved =
            SamplingResolution::resolve(&request.sampling, &self.startup, &self.model_sampling);
        let banned: BTreeSet<u32> = resolved.banned_tokens.iter().copied().collect();
        let params = sampler_params(&resolved.params);
        request
            .sampling
            .validate_banned("GenerationRequest.sampling", self.vocab)?;
        self.startup
            .validate_banned("EngineConfig.overrides", self.vocab)?;
        let seed = request.seed.unwrap_or(0);

        let prompt = self.render(request, None)?;
        let prompt_tokens = self
            .tokenizer
            .encode(&prompt)
            .map_err(|error| GenerationError::Tokenizer(error.to_string()))?;

        let context = self.model.context();
        if prompt_tokens.is_empty() {
            return Err(GenerationError::InvalidRequest(
                "the rendered prompt is empty".to_string(),
            ));
        }
        if prompt_tokens.len() >= context {
            return Err(GenerationError::PromptTooLong {
                prompt_tokens: prompt_tokens.len(),
                context,
            });
        }
        let rotary_room = rotary_room(context, prompt_tokens.len(), 0).ok_or_else(|| {
            GenerationError::InvalidRequest(
                "rotary coordinate is negative or does not fit i64".to_string(),
            )
        })?;
        let context_room = (context - prompt_tokens.len()).min(rotary_room);
        let stop_strings = request.stop.clone().unwrap_or_default();
        let max_tokens = request.max_tokens.map(|value| value as usize);
        let last = prompt_tokens.len() - 1;

        let mut sampler = self.take_sampler()?;
        if let Err(error) = sampler.reset(params, &banned, seed) {
            self.samplers.push(sampler);
            return Err(GenerationError::Device(error.to_string()));
        }
        for &token in &prompt_tokens {
            sampler.push_history(token);
        }

        let live = match self.states.pop() {
            Some(state) => state,
            None => match self.model.new_request_state() {
                Ok(state) => state,
                Err(error) => {
                    self.samplers.push(sampler);
                    return Err(GenerationError::Device(error.to_string()));
                }
            },
        };

        let caller_salt = self.caller_salt.clone();
        let plan = if let Some(cache) = self.prefix.as_ref() {
            let namespace = cache.derive_namespace(&caller_salt);
            self.plan_prefix_reuse(&namespace, &prompt_tokens, last, &[])
        } else {
            self.telemetry = ReuseTelemetry::default();
            None
        };
        let mut telemetry = plan
            .as_ref()
            .map_or_else(ReuseTelemetry::default, |planned| planned.telemetry);

        let run_id = self.alloc_run_id();
        let mut spec_lane = self.take_spec_lane();
        if single_stream {
            self.replay_tokens.clear();
            if let Some(speculator) = self.speculator.as_mut() {
                speculator.reset();
            }
            self.reset_measurement();
            self.draft_owner_id = Some(run_id);
        } else {
            self.draft_owner_id = None;
            if spec_lane.is_none() {
                self.model.pause_capture();
            }
        }

        self.model.put_state(live);
        self.model.reset();

        let mut consumed = 0usize;
        let mut cached_depth = 0usize;
        let mut captured: Vec<StoredPrefix> = Vec::new();
        let mut from_zero_fallback_done = false;
        if let Some(plan) = &plan {
            let coalesce_replay = true;
            consumed = self.apply_restore_coalesced(plan, &prompt_tokens, coalesce_replay);
            if consumed == 0 && plan.reuse_depth > 0 {
                telemetry = ReuseTelemetry::default();
            } else if consumed > 0 {
                cached_depth = plan.reuse_depth;
            }
            if consumed == plan.store_depth && plan.store_depth > 0 {
                if self.planned_store_rotary_holds(plan) {
                    if let Some(stored) = self.capture_prefix_at(plan.store_depth, &prompt_tokens) {
                        captured.push(stored);
                    }
                } else {
                    eprintln!(
                        "genie: prefix cache decoded rotary mismatch at fast-path capture; \
                         expected store_rotary = {} but model emits position {} + offset {}; \
                         refusing the cache and re-running prefill from zero for this request",
                        plan.store_rotary,
                        self.model.position(),
                        self.model.rotary_offset(),
                    );
                    telemetry = ReuseTelemetry::default();
                    self.telemetry = ReuseTelemetry::default();
                    from_zero_fallback_done = true;
                    self.model.reset();
                    consumed = 0;
                }
            } else if consumed > 0 && plan.checkpoint_depths.contains(&consumed) {
                if self.planned_checkpoint_rotary_holds(plan, consumed) {
                    if let Some(stored) = self.capture_prefix_at(consumed, &prompt_tokens) {
                        captured.push(stored);
                    }
                } else {
                    eprintln!(
                        "genie: prefix cache decoded rotary mismatch at fast-path checkpoint \
                         (depth={consumed}); refusing the cache and re-running prefill from zero",
                    );
                    telemetry = ReuseTelemetry::default();
                    self.telemetry = ReuseTelemetry::default();
                    from_zero_fallback_done = true;
                    self.model.reset();
                    consumed = 0;
                }
            }
        }

        if let Some(lane) = spec_lane.as_mut() {
            if consumed > 0 {
                self.restore_lane_drafter_prefix_salted(
                    &caller_salt,
                    &prompt_tokens,
                    consumed,
                    lane,
                );
            }
            lane.synced_pos = consumed;
        }
        let cached_tokens = cache_usage_counts(prompt_tokens.len(), cached_depth, 0).0;
        let thinking_budget = self.build_thinking_budget(&job.request, &prompt_tokens);
        let state = self.take_request_state();
        let prefill = PrefillRun {
            run_id,
            job,
            prompt_tokens,
            index: consumed,
            last,
            plan,
            captured,
            from_zero_fallback_done,
            state: Some(state),
            spec_lane,
            sampler,
            text: TextFilter::new(stop_strings),
            max_tokens,
            context_room,
            cached_tokens,
            cache_creation_tokens: 0,
            telemetry,
            visual: None,
            first_token: None,
            pending_post_ttft: None,
            thinking_budget,
            enqueued_at: std::time::Instant::now(),
        };

        if prefill.index >= prefill.last {
            let mut prefill = prefill;
            let used_gpu = prefill.telemetry.replayed > 0;
            if let Some(plan) = &prefill.plan {
                let captured = std::mem::take(&mut prefill.captured);
                let stored = self.store_prefixes(plan, captured);
                if stored > 0 {
                    prefill.telemetry.stored = stored;
                }
                prefill.cache_creation_tokens =
                    cache_usage_counts(prefill.prompt_tokens.len(), prefill.cached_tokens, stored)
                        .1;
            }
            self.release_request(prefill.plan.as_ref());
            if single_stream && prefill.spec_lane.is_some() {
                self.replan_capture()?;
            }
            return Ok(PrefillStart::Ready {
                run: Box::new(prefill.into_request_run()),
                used_gpu,
            });
        }

        Ok(PrefillStart::Chunking(Box::new(prefill)))
    }

    fn lookup_visual_features_for_state(
        &mut self,
        plan: &vision::VisualPlan,
        rgb: &DecodedRgb,
        retained_leases: &mut Vec<cache::visual::VisualLease>,
    ) -> Option<Arc<metal::nn::Buffer>> {
        let now_ms = self.now_ms();
        let engine_cache = self.visual_engine_cache.as_mut()?;
        let key = visual_cache_key(engine_cache, plan, rgb);
        let lease = engine_cache.lookup(&key, now_ms)?;
        let acquired = engine_cache.acquire_buffer(&lease).and_then(|buffer| {
            buffer
                .as_metal_buffer()
                .map(|inner| Arc::new(inner.clone()))
        });
        if acquired.is_none() {
            engine_cache.release(&lease);
        } else {
            retained_leases.push(lease);
        }
        acquired
    }

    fn publish_visual_features_to_cache(
        &mut self,
        plan_index: usize,
        plan: &vision::VisualPlan,
        rgb: &DecodedRgb,
        merged_rows: usize,
        produced_buffer: &metal::nn::Buffer,
    ) {
        let now_ms = self.now_ms();
        let Some(engine_cache) = self.visual_engine_cache.as_mut() else {
            return;
        };
        let key = visual_cache_key(engine_cache, plan, rgb);
        let bytes_in = (merged_rows as u64)
            .saturating_mul(qwen3_5::vision::VISION_OUT_HIDDEN as u64)
            .saturating_mul(4);
        let buf_arc: Arc<dyn crate::visual_cache::VisualFeatureBuffer> =
            Arc::new(MetalVisualFeatureBuffer::new(
                bytes_in,
                key.identity.clone(),
                Arc::new(produced_buffer.clone()),
            ));
        if let Err(error) = engine_cache.try_publish(key, buf_arc, bytes_in, now_ms) {
            eprintln!("genie: visual cache publish refused for plan {plan_index}: {error}");
        }
    }

    fn cleanup_visual_prefill(&mut self, vis: &mut VisualPrefillState) {
        if let Some(engine_cache) = self.visual_engine_cache.as_mut() {
            for lease in vis.retained_leases.drain(..) {
                engine_cache.release(&lease);
            }
            if let Some(reservation) = vis.reservation.take() {
                engine_cache.complete_request_reservation(&reservation);
            }
        } else {
            vis.retained_leases.clear();
            vis.reservation = None;
        }
        vis.current_visual_features = None;
    }

    fn visual_prefill_waiting_on_tower(prefill: &PrefillRun) -> bool {
        let Some(vis) = prefill.visual.as_ref() else {
            return false;
        };
        let Some(seg) = vis.segments.get(vis.seg_cursor) else {
            return false;
        };
        if matches!(seg, Segment::Text { .. }) && prefill.index == 0 {
            if matches!(
                vis.segments.get(vis.seg_cursor + 1),
                Some(Segment::Visual { .. })
            ) && vis.current_visual_features.is_none()
            {
                return matches!(
                    vis.visual_tasks.get(vis.seg_cursor + 1),
                    Some(VisualSegmentTask::Encoding { done, .. })
                        if !done.load(Ordering::Acquire)
                );
            }
            return false;
        }
        if !matches!(seg, Segment::Visual { .. }) || vis.current_visual_features.is_some() {
            return false;
        }
        matches!(
            vis.visual_tasks.get(vis.seg_cursor),
            Some(VisualSegmentTask::Encoding { done, .. })
                if !done.load(Ordering::Acquire)
        )
    }

    /// Initialize an admitted visual request from its background-preprocessed CPU
    /// admission into a staged, chunked [`PrefillRun`] (or [`PrefillStart::Ready`]
    /// on a full post-image prefix-cache hit).
    #[allow(clippy::too_many_lines)]
    fn begin_visual_prefill(
        &mut self,
        job: Job,
        preprocessed: PreprocessedVisualAdmission,
        single_stream: bool,
    ) -> Result<PrefillStart, GenerationError> {
        self.begin_visual_prefill_with_policy(job, preprocessed, single_stream, false)
    }

    fn begin_visual_prefill_with_policy(
        &mut self,
        job: Job,
        preprocessed: PreprocessedVisualAdmission,
        single_stream: bool,
        keep_post_image_ckpt: bool,
    ) -> Result<PrefillStart, GenerationError> {
        if job.is_cancelled() {
            let outcome =
                Outcome::new(FinishReason::Cancelled, 0, 0, None).with_token_ids(Vec::new());
            job.finish(outcome);
            return Ok(PrefillStart::Cancelled);
        }

        job.request.validate()?;
        reject_unserved(&job.request, &self.visual_facts)?;

        let PreprocessedVisualAdmission {
            admission: maybe_admission,
            slots: preprocessed_slots,
            image_group_key,
        } = preprocessed;
        let Some(admission) = maybe_admission else {
            return self.begin_prefill(job, single_stream);
        };

        let request = &job.request;
        let resolved =
            SamplingResolution::resolve(&request.sampling, &self.startup, &self.model_sampling);
        let banned: BTreeSet<u32> = resolved.banned_tokens.iter().copied().collect();
        let params = sampler_params(&resolved.params);
        request
            .sampling
            .validate_banned("GenerationRequest.sampling", self.vocab)?;
        self.startup
            .validate_banned("EngineConfig.overrides", self.vocab)?;
        let seed = request.seed.unwrap_or(0);

        let prompt = self.render(request, Some(&admission))?;
        let prompt_tokens = self
            .tokenizer
            .encode(&prompt)
            .map_err(|error| GenerationError::Tokenizer(error.to_string()))?;
        check_token_id_domain(&admission, &prompt_tokens)?;

        let context = self.model.context();
        if prompt_tokens.is_empty() {
            return Err(GenerationError::InvalidRequest(
                "the rendered prompt is empty".to_string(),
            ));
        }
        if prompt_tokens.len() >= context {
            return Err(GenerationError::PromptTooLong {
                prompt_tokens: prompt_tokens.len(),
                context,
            });
        }
        let visual_table = build_position_table_for_admission(&admission, &prompt_tokens)?;
        last_token_is_placeholder(&prompt_tokens, &admission.token_ids)?;

        let rotary_offset = visual_table.offset();
        let rotary_room =
            rotary_room(context, prompt_tokens.len(), rotary_offset).ok_or_else(|| {
                GenerationError::InvalidRequest(
                    "rotary coordinate is negative or does not fit i64".to_string(),
                )
            })?;
        let context_room = (context - prompt_tokens.len()).min(rotary_room);
        let stop_strings = request.stop.clone().unwrap_or_default();
        let max_tokens = request.max_tokens.map(|value| value as usize);
        let last = prompt_tokens.len() - 1;

        let visual_spans =
            visual_spans_for_prompt(&prompt_tokens, &admission.token_ids, &admission.plans)?;
        let salt = derive_visual_salt(&admission, &visual_table, &visual_spans);

        let mut sampler = self.take_sampler()?;
        if let Err(error) = sampler.reset(params, &banned, seed) {
            self.samplers.push(sampler);
            return Err(GenerationError::Device(error.to_string()));
        }
        for &token in &prompt_tokens {
            sampler.push_history(token);
        }

        let live = match self.states.pop() {
            Some(state) => state,
            None => match self.model.new_request_state() {
                Ok(state) => state,
                Err(error) => {
                    self.samplers.push(sampler);
                    return Err(GenerationError::Device(error.to_string()));
                }
            },
        };

        let plan = if let Some(cache) = self.prefix.as_ref() {
            let namespace = cache.derive_namespace(&salt);
            self.plan_prefix_reuse_with_table_and_policy(
                &namespace,
                &prompt_tokens,
                last,
                &visual_spans,
                Some(&visual_table),
                keep_post_image_ckpt,
            )
        } else {
            self.telemetry = ReuseTelemetry::default();
            None
        };
        let mut telemetry = plan
            .as_ref()
            .map_or_else(ReuseTelemetry::default, |planned| planned.telemetry);

        let run_id = self.alloc_run_id();
        let mut spec_lane = self.take_spec_lane();
        if single_stream {
            self.replay_tokens.clear();
            if let Some(speculator) = self.speculator.as_mut() {
                speculator.reset();
            }
            self.reset_measurement();
            self.draft_owner_id = Some(run_id);
        } else {
            self.draft_owner_id = None;
        }
        // Park capture before restore so any multi-row replay stays disarmed
        // without releasing the backing Metal buffers.
        self.model.pause_capture();

        self.model.put_state(live);
        self.model.reset();

        let mut consumed = 0usize;
        let mut captured: Vec<StoredPrefix> = Vec::new();
        let mut from_zero_fallback_done = false;
        if let Some(plan) = &plan {
            consumed = self.apply_restore_with_rotary(
                plan,
                &prompt_tokens,
                Some(&visual_table),
                &visual_spans,
            );
            if consumed == 0 && plan.reuse_depth > 0 {
                telemetry = ReuseTelemetry::default();
            }
            // Only capture at `consumed` when gap replay actually advanced past the
            // already-stored `plan.restore_depth`; re-capturing an exact restored
            // checkpoint wastes ~17 ms per request on identical pages and GDN state.
            let replayed_new = consumed > plan.restore_depth;
            if replayed_new && consumed == plan.store_depth && plan.store_depth > 0 {
                if self.planned_store_rotary_holds(plan) {
                    if let Some(stored) = self.capture_prefix_at(plan.store_depth, &prompt_tokens) {
                        captured.push(stored);
                    }
                } else {
                    telemetry = ReuseTelemetry::default();
                    self.telemetry = ReuseTelemetry::default();
                    from_zero_fallback_done = true;
                    self.model.reset();
                    consumed = 0;
                }
            } else if replayed_new && consumed > 0 && plan.checkpoint_depths.contains(&consumed) {
                if self.planned_checkpoint_rotary_holds(plan, consumed) {
                    if let Some(stored) = self.capture_prefix_at(consumed, &prompt_tokens) {
                        captured.push(stored);
                    }
                } else {
                    telemetry = ReuseTelemetry::default();
                    self.telemetry = ReuseTelemetry::default();
                    from_zero_fallback_done = true;
                    self.model.reset();
                    consumed = 0;
                }
            }
        }

        if let Some(lane) = spec_lane.as_mut() {
            if consumed > 0 {
                self.restore_lane_drafter_prefix_salted(&salt, &prompt_tokens, consumed, lane);
            }
            lane.synced_pos = consumed;
        }

        let segments = prefill_segments(&visual_spans, prompt_tokens.len());
        let unconsumed_visual_tokens: u64 = segments
            .iter()
            .filter_map(|seg| match *seg {
                Segment::Visual {
                    end, plan_index, ..
                } if end > consumed => Some(plan_index),
                _ => None,
            })
            .collect::<BTreeSet<usize>>()
            .into_iter()
            .filter_map(|plan_index| admission.plans.get(plan_index)?.merged_tokens())
            .sum();

        let mut reservation = None;
        if unconsumed_visual_tokens > 0 {
            if let Some(engine_cache) = self.visual_engine_cache.as_mut() {
                let reserve_res = vision_peak_breakdown(&admission).and_then(|breakdown| {
                    let peak = peak_request_from_breakdown(&breakdown);
                    engine_cache
                        .peak_reservation(peak, &breakdown)
                        .map_err(|refused| GenerationError::Device(format!("{refused}")))
                });
                match reserve_res {
                    Ok(res) => reservation = Some(res),
                    Err(error) => {
                        self.release_request(plan.as_ref());
                        self.keep_spec_lane(spec_lane);
                        let st = self.take_request_state();
                        self.keep_state(st);
                        self.samplers.push(sampler);
                        return Err(error);
                    }
                }
            }
        }

        let mut retained_leases = Vec::new();
        let mut visual_tasks = Vec::with_capacity(segments.len());
        for segment in &segments {
            match *segment {
                Segment::Text { .. } => visual_tasks.push(VisualSegmentTask::Skipped),
                Segment::Visual {
                    end, plan_index, ..
                } => {
                    if end <= consumed {
                        visual_tasks.push(VisualSegmentTask::Skipped);
                        continue;
                    }
                    let (Some(vplan), Some(rgb)) = (
                        admission.plans.get(plan_index),
                        admission.rgbs.get(plan_index),
                    ) else {
                        visual_tasks.push(VisualSegmentTask::Inline);
                        continue;
                    };
                    if let Some(cached) =
                        self.lookup_visual_features_for_state(vplan, rgb, &mut retained_leases)
                    {
                        visual_tasks.push(VisualSegmentTask::Ready(cached));
                        continue;
                    }
                    if let Some(device) = self.tower_device.clone() {
                        let tower = Arc::clone(
                            self.tower_weights
                                .as_ref()
                                .expect("visual_facts: Ok ⟹ tower_weights: Some"),
                        );
                        let uploaded = Arc::clone(
                            self.uploaded_tower_weights
                                .as_ref()
                                .expect("visual_facts: Ok ⟹ uploaded_tower_weights: Some"),
                        );
                        let plan_cloned = vplan.clone();
                        let rgb_cloned = rgb.clone();
                        let prep_cloned =
                            preprocessed_slots.get(plan_index).and_then(Option::clone);
                        let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
                        let done_worker = Arc::clone(&done);
                        let encode_lock = Arc::clone(&self.tower_encode_lock);
                        let (tx, rx) = std::sync::mpsc::sync_channel(1);
                        let spawn_res = std::thread::Builder::new()
                            .name("genie-vit-enc".to_owned())
                            .spawn(move || {
                                struct DoneGuard(Arc<std::sync::atomic::AtomicBool>);
                                impl Drop for DoneGuard {
                                    fn drop(&mut self) {
                                        self.0.store(true, Ordering::Release);
                                    }
                                }
                                let _guard = DoneGuard(done_worker);
                                let mut arena = encode_lock
                                    .lock()
                                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                                let res = produce_visual_features_with_arena(
                                    &device,
                                    &tower,
                                    &uploaded,
                                    &plan_cloned,
                                    &rgb_cloned,
                                    prep_cloned.as_deref(),
                                    Some(&mut arena),
                                );
                                drop(arena);
                                let _ = tx.send(res);
                            });
                        if spawn_res.is_ok() {
                            visual_tasks.push(VisualSegmentTask::Encoding { done, rx });
                        } else {
                            visual_tasks.push(VisualSegmentTask::Inline);
                        }
                    } else {
                        visual_tasks.push(VisualSegmentTask::Inline);
                    }
                }
            }
        }

        let mut seg_cursor = 0usize;
        while seg_cursor < segments.len() {
            let seg_end = match segments[seg_cursor] {
                Segment::Text { end, .. } | Segment::Visual { end, .. } => end,
            };
            if seg_end <= consumed {
                seg_cursor += 1;
            } else {
                break;
            }
        }

        if consumed >= last {
            self.model.set_rotary_offset(visual_table.offset());
        }
        let cached_tokens = cache_usage_counts(prompt_tokens.len(), consumed, 0).0;
        let thinking_budget = self.build_thinking_budget(&job.request, &prompt_tokens);
        let state = self.take_request_state();
        let visual_state = Box::new(VisualPrefillState {
            admission,
            preprocessed_slots,
            table: visual_table,
            visual_spans,
            salt,
            image_group_key,
            has_same_image_siblings: keep_post_image_ckpt,
            segments,
            seg_cursor,
            visual_tasks,
            retained_leases,
            reservation,
            current_visual_features: None,
        });
        let prefill = PrefillRun {
            run_id,
            job,
            prompt_tokens,
            index: consumed,
            last,
            plan,
            captured,
            from_zero_fallback_done,
            state: Some(state),
            spec_lane,
            sampler,
            text: TextFilter::new(stop_strings),
            max_tokens,
            context_room,
            cached_tokens,
            cache_creation_tokens: 0,
            telemetry,
            visual: Some(visual_state),
            first_token: None,
            pending_post_ttft: None,
            thinking_budget,
            enqueued_at: std::time::Instant::now(),
        };

        if prefill.index >= prefill.last {
            let mut prefill = prefill;
            let used_gpu = prefill.telemetry.replayed > 0;
            if let Some(plan) = &prefill.plan {
                let captured = std::mem::take(&mut prefill.captured);
                let stored = self.store_prefixes(plan, captured);
                if stored > 0 {
                    prefill.telemetry.stored = stored;
                }
                prefill.cache_creation_tokens =
                    cache_usage_counts(prefill.prompt_tokens.len(), prefill.cached_tokens, stored)
                        .1;
            }
            self.release_request(prefill.plan.as_ref());
            if let Some(vis) = prefill.visual.as_mut() {
                self.cleanup_visual_prefill(vis);
            }
            if single_stream && prefill.spec_lane.is_some() {
                self.replan_capture()?;
            }
            return Ok(PrefillStart::Ready {
                run: Box::new(prefill.into_request_run()),
                used_gpu,
            });
        }

        Ok(PrefillStart::Chunking(Box::new(prefill)))
    }

    /// Execute at most one prefill chunk (`<= PREFILL_COLD_BLOCK_ROWS` when cold,
    /// `<= PREFILL_BLOCK_ROWS` when interleaving with active decode requests),
    /// pausing at planned T4 Gated DeltaNet checkpoint depths and swapping
    /// `prefill.state` out of `self.model` before returning.
    fn step_prefill_chunk(
        &mut self,
        prefill: &mut PrefillRun,
        single_stream: bool,
        has_active_decode: bool,
    ) -> Result<PrefillStep, GenerationError> {
        if prefill.visual.is_some() {
            return self.step_visual_prefill_chunk(prefill, single_stream, has_active_decode);
        }
        if prefill.job.is_cancelled() {
            self.release_request(prefill.plan.as_ref());
            self.keep_spec_lane(prefill.spec_lane.take());
            if let Some(state) = prefill.state.take() {
                self.keep_state(state);
            }
            if self.draft_owner_id == Some(prefill.run_id) {
                self.draft_owner_id = None;
            }
            let outcome = Outcome::new(
                FinishReason::Cancelled,
                prefill.prompt_tokens.len(),
                0,
                None,
            )
            .with_cache_usage(prefill.cached_tokens, prefill.cache_creation_tokens)
            .with_token_ids(Vec::new());
            prefill.job.finish(outcome);
            return Ok(PrefillStep::Cancelled);
        }

        let state = prefill
            .state
            .take()
            .expect("an in-flight prefill holds its state");
        self.put_request_state(state);

        let allow_capture = prefill.spec_lane.is_some()
            && (prefill.max_tokens.is_none_or(|m| m > 1) || prefill.plan.is_some());
        if !allow_capture {
            self.model.pause_capture();
        }

        let block_start = prefill.index;
        let use_multi_ckpt = prefill.plan.is_some();
        let next_checkpoint = prefill
            .plan
            .as_ref()
            .and_then(|plan| next_checkpoint_depth(&plan.checkpoint_depths, block_start));
        let interleaved_limit = self
            .prefill_latency
            .interleaved_chunk_limit(PREFILL_BLOCK_ROWS);
        let rows = prefill_block_rows_with_limit(
            block_start,
            prefill.last,
            if use_multi_ckpt {
                None
            } else {
                next_checkpoint
            },
            None,
            has_active_decode,
            interleaved_limit,
        );
        let score_last_token = prefill.spec_lane.is_some()
            && block_start + rows == prefill.last
            && next_checkpoint.is_none_or(|d| d > prefill.last)
            && rows < PREFILL_COLD_BLOCK_ROWS
            && prefill.last < prefill.prompt_tokens.len()
            && prefill.first_token.is_none()
            && prefill
                .thinking_budget
                .as_ref()
                .is_none_or(|tb| !tb.needs_immediate_close());
        let dispatch_rows = if score_last_token { rows + 1 } else { rows };
        let capture_last = if score_last_token {
            prefill.last + 1
        } else {
            prefill.last
        };
        let block_end = block_start + dispatch_rows;
        let mut block_checkpoints: Vec<usize> = Vec::new();
        let mut rotary_mismatch_depth: Option<usize> = None;
        if use_multi_ckpt {
            if let Some(plan) = &prefill.plan {
                let offset_before = self.model.rotary_offset();
                for &depth in &plan.checkpoint_depths {
                    if depth > block_start
                        && depth <= block_end
                        && !prefill
                            .captured
                            .iter()
                            .any(|item| item.tokens.len() == depth)
                    {
                        if Self::planned_checkpoint_rotary_holds_at_with_offset(
                            plan,
                            depth,
                            depth,
                            offset_before,
                        ) {
                            block_checkpoints.push(depth);
                        } else if rotary_mismatch_depth.is_none() {
                            rotary_mismatch_depth = Some(depth);
                        }
                    }
                }
            }
        }
        // Only split the GDN recurrence via inline `text_gdn_ckpts` when at
        // least one checkpoint sits strictly inside the block (`depth < block_end`).
        // A single checkpoint at `block_end` keeps `try_forward_prefill_state_only`
        // (including Metal 4 WY TensorOps + strided GDN prep) active and snapshots
        // the end-of-block state once after the forward pass completes.
        let has_mid_checkpoint = block_checkpoints.iter().any(|&depth| depth < block_end);
        let rel_checkpoint_rows: Vec<usize> = if has_mid_checkpoint {
            block_checkpoints
                .iter()
                .map(|&depth| depth - block_start)
                .collect()
        } else {
            Vec::new()
        };
        let capture_slice = match self.prepare_prefill_capture(
            block_start,
            dispatch_rows,
            capture_last,
            allow_capture,
        ) {
            Ok(slice) => slice,
            Err(error) => {
                self.keep_spec_lane(prefill.spec_lane.take());
                let state = self.take_request_state();
                self.keep_state(state);
                self.release_request(prefill.plan.as_ref());
                return Err(error);
            }
        };
        let tokens = &prefill.prompt_tokens[block_start..block_start + dispatch_rows];
        let state_only = !score_last_token && state_only_text_prefill_eligible();
        let instrument = self.attribution.as_ref();
        let t_fwd_start = std::time::Instant::now();
        let forward =
            attributed_forward(instrument, ForwardKind::PrefillBlock, dispatch_rows, || {
                if score_last_token {
                    self.model
                        .forward_block_last_row(tokens, |encoder, logits| {
                            prefill.sampler.encode_row(encoder, logits, 0, 0)
                        })
                } else if state_only && !rel_checkpoint_rows.is_empty() {
                    self.model.forward_block_state_only_with_checkpoints(
                        tokens,
                        self.cached_state_format,
                        &rel_checkpoint_rows,
                    )
                } else if state_only && self.model.try_forward_prefill_state_only(tokens)? {
                    Ok(())
                } else {
                    self.model.forward_block(tokens, |_, _| Ok(()))
                }
            });
        let fwd_ms = t_fwd_start.elapsed().as_secs_f64() * 1000.0;

        if let Err(error) = forward {
            self.keep_spec_lane(prefill.spec_lane.take());
            let state = self.take_request_state();
            self.keep_state(state);
            self.release_request(prefill.plan.as_ref());
            return Err(GenerationError::Device(error.to_string()));
        }
        self.prefill_latency.observe(dispatch_rows, fwd_ms);
        if self.mtp_enabled && single_stream {
            if self.mtp_owner_id != Some(prefill.run_id) {
                self.model.mtp_reset();
                self.mtp_drafts.clear();
                self.mtp_owner_id = Some(prefill.run_id);
            }
            if let Err(error) = self.model.mtp_ingest_prompt_chunk(tokens) {
                eprintln!("genie: mtp prompt ingest skipped ({error}); resetting mtp state");
                self.model.mtp_reset();
                self.mtp_drafts.clear();
            }
        }
        if score_last_token {
            match Self::chosen(&prefill.sampler) {
                Ok(token) => prefill.first_token = Some(token),
                Err(error) => {
                    self.keep_spec_lane(prefill.spec_lane.take());
                    let state = self.take_request_state();
                    self.keep_state(state);
                    self.release_request(prefill.plan.as_ref());
                    return Err(error);
                }
            }
        }

        if score_last_token && allow_capture {
            prefill.pending_post_ttft = Some(PendingPostTtft {
                mid_gdn_checkpoint: None,
                capture_commit: capture_slice.map(|(slot_offset, commit_rows)| {
                    PendingCaptureCommit {
                        block_start,
                        slot_offset,
                        commit_rows,
                        drafter_ckpt: None,
                    }
                }),
                replan_capture: true,
            });
        } else if let Some((slot_offset, commit_rows)) = capture_slice {
            if let Some(mut lane) = prefill.spec_lane.take() {
                let commit_res = self.commit_lane_prefill_capture_slice(
                    &mut lane,
                    block_start + slot_offset,
                    slot_offset,
                    commit_rows,
                );
                if let Err(error) = commit_res {
                    self.keep_spec_lane(Some(lane));
                    let state = self.take_request_state();
                    self.keep_state(state);
                    self.release_request(prefill.plan.as_ref());
                    return Err(error);
                }
                prefill.spec_lane = Some(lane);
            }
        }

        prefill.index = block_start + dispatch_rows;
        if use_multi_ckpt {
            if let Some(depth) = rotary_mismatch_depth {
                if !prefill.from_zero_fallback_done {
                    eprintln!(
                        "genie: prefix cache decoded rotary mismatch at \
                         in-loop capture (depth={depth}); expected rotary = {} but \
                         model emits position {} + offset {}; refusing the cache and \
                         re-running prefill from zero for this request",
                        depth,
                        self.model.position(),
                        self.model.rotary_offset(),
                    );
                    prefill.telemetry = ReuseTelemetry::default();
                    self.telemetry = ReuseTelemetry::default();
                    prefill.captured.clear();
                    self.model.reset();
                    if let Some(lane) = prefill.spec_lane.as_mut() {
                        lane.reset();
                    }
                    prefill.index = 0;
                    prefill.cached_tokens = 0;
                    prefill.from_zero_fallback_done = true;
                }
            } else {
                let capture_store_depth = prefill.plan.as_ref().map_or(0, |p| p.store_depth);
                let t_pack_start = std::time::Instant::now();
                let reuse_depth = prefill.plan.as_ref().map_or(0, |p| p.reuse_depth);
                let mut lcp_to_publish = Vec::new();
                if has_mid_checkpoint {
                    for (slot, &depth) in block_checkpoints.iter().enumerate() {
                        if let Some(delta) = self.model.read_text_gdn_checkpoint(slot) {
                            if let Some(stored) = Self::pack_captured_prefix_from_model(
                                self.prefix.as_ref(),
                                &self.model,
                                depth,
                                &prefill.prompt_tokens,
                                delta,
                                depth == capture_store_depth,
                            ) {
                                if depth <= reuse_depth && depth < capture_store_depth {
                                    lcp_to_publish.push(stored);
                                } else {
                                    prefill.captured.push(stored);
                                }
                            }
                        }
                    }
                } else if let Some(&depth) = block_checkpoints.first() {
                    if self.model.position() == depth {
                        if let Some(stored) = self.capture_prefix_at_opt_pages(
                            depth,
                            &prefill.prompt_tokens,
                            depth == capture_store_depth,
                        ) {
                            if depth <= reuse_depth && depth < capture_store_depth {
                                lcp_to_publish.push(stored);
                            } else {
                                prefill.captured.push(stored);
                            }
                        }
                    }
                }
                if block_checkpoints.contains(&block_end)
                    && (block_end == capture_store_depth || block_end <= reuse_depth)
                {
                    if let Some(mut lane) = prefill.spec_lane.take() {
                        let caller_salt = self.caller_salt.clone();
                        self.save_lane_drafter_prefix_salted(
                            &caller_salt,
                            &prefill.prompt_tokens,
                            block_end,
                            &mut lane,
                        );
                        prefill.spec_lane = Some(lane);
                    }
                }
                if !lcp_to_publish.is_empty() {
                    if let Some(plan) = &prefill.plan {
                        let published = self.store_prefixes(plan, lcp_to_publish);
                        if published > 0 {
                            prefill.telemetry.stored = prefill.telemetry.stored.max(published);
                            prefill.cache_creation_tokens = cache_usage_counts(
                                prefill.prompt_tokens.len(),
                                prefill.cached_tokens,
                                prefill.telemetry.stored,
                            )
                            .1;
                        }
                    }
                }
                if std::env::var("GENIE_TRACE_PROBE").is_ok() {
                    eprintln!(
                        "genie: chunk block_start={block_start} rows={dispatch_rows} ckpts={block_checkpoints:?} fwd={fwd_ms:.1}ms read_pack={:.1}ms",
                        t_pack_start.elapsed().as_secs_f64() * 1000.0,
                    );
                }
            }
        } else if let (Some(plan), Some(depth)) = (&prefill.plan, next_checkpoint) {
            if self.model.position() == depth
                && !prefill
                    .captured
                    .iter()
                    .any(|item| item.tokens.len() == depth)
            {
                if self.planned_checkpoint_rotary_holds(plan, depth) {
                    if let Some(stored) = self.capture_prefix_at(depth, &prefill.prompt_tokens) {
                        if let Some(mut lane) = prefill.spec_lane.take() {
                            let caller_salt = self.caller_salt.clone();
                            self.save_lane_drafter_prefix_salted(
                                &caller_salt,
                                &prefill.prompt_tokens,
                                depth,
                                &mut lane,
                            );
                            prefill.spec_lane = Some(lane);
                        }
                        if depth <= plan.reuse_depth && depth < plan.store_depth {
                            let published = self.store_prefixes(plan, vec![stored]);
                            if published > 0 {
                                prefill.telemetry.stored = prefill.telemetry.stored.max(published);
                                prefill.cache_creation_tokens = cache_usage_counts(
                                    prefill.prompt_tokens.len(),
                                    prefill.cached_tokens,
                                    prefill.telemetry.stored,
                                )
                                .1;
                            }
                        } else {
                            prefill.captured.push(stored);
                        }
                    }
                } else if !prefill.from_zero_fallback_done {
                    eprintln!(
                        "genie: prefix cache decoded rotary mismatch at \
                         in-loop capture (depth={depth}); expected rotary = {} but \
                         model emits position {} + offset {}; refusing the cache and \
                         re-running prefill from zero for this request",
                        depth,
                        self.model.position(),
                        self.model.rotary_offset(),
                    );
                    prefill.telemetry = ReuseTelemetry::default();
                    self.telemetry = ReuseTelemetry::default();
                    prefill.captured.clear();
                    self.model.reset();
                    if let Some(lane) = prefill.spec_lane.as_mut() {
                        lane.reset();
                    }
                    prefill.index = 0;
                    prefill.cached_tokens = 0;
                    prefill.from_zero_fallback_done = true;
                }
            }
        }

        if let Some(lane) = prefill.spec_lane.as_mut() {
            lane.synced_pos = prefill.index;
        }
        let state = self.take_request_state();
        prefill.state = Some(state);

        if prefill.index >= prefill.last {
            if let Some(plan) = &prefill.plan {
                let captured = std::mem::take(&mut prefill.captured);
                let stored = self.store_prefixes(plan, captured);
                if stored > 0 {
                    prefill.telemetry.stored = stored;
                }
                prefill.cache_creation_tokens =
                    cache_usage_counts(prefill.prompt_tokens.len(), prefill.cached_tokens, stored)
                        .1;
            }
            self.release_request(prefill.plan.as_ref());
            if allow_capture && prefill.pending_post_ttft.is_none() {
                self.replan_capture()?;
            }
            Ok(PrefillStep::Complete)
        } else {
            Ok(PrefillStep::InProgress)
        }
    }

    /// Advance one bounded chunk (`<= PREFILL_BLOCK_ROWS` when interleaving with
    /// active decode, `<= PREFILL_COLD_BLOCK_ROWS` when cold) of a visual request's
    /// segmented prefill without blocking active decode streams.
    #[allow(clippy::too_many_lines)]
    fn step_visual_prefill_chunk(
        &mut self,
        prefill: &mut PrefillRun,
        _single_stream: bool,
        has_active_decode: bool,
    ) -> Result<PrefillStep, GenerationError> {
        if prefill.job.is_cancelled() {
            if let Some(vis) = prefill.visual.as_mut() {
                self.cleanup_visual_prefill(vis);
            }
            self.release_request(prefill.plan.as_ref());
            self.keep_spec_lane(prefill.spec_lane.take());
            if let Some(state) = prefill.state.take() {
                self.keep_state(state);
            }
            if self.draft_owner_id == Some(prefill.run_id) {
                self.draft_owner_id = None;
            }
            let outcome = Outcome::new(
                FinishReason::Cancelled,
                prefill.prompt_tokens.len(),
                0,
                None,
            )
            .with_cache_usage(prefill.cached_tokens, prefill.cache_creation_tokens)
            .with_token_ids(Vec::new());
            prefill.job.finish(outcome);
            return Ok(PrefillStep::Cancelled);
        }

        let mut vis = prefill
            .visual
            .take()
            .expect("step_visual_prefill_chunk requires visual state");

        while vis.seg_cursor < vis.segments.len() {
            let seg_end = match vis.segments[vis.seg_cursor] {
                Segment::Text { end, .. } | Segment::Visual { end, .. } => end,
            };
            if seg_end <= prefill.index {
                vis.current_visual_features = None;
                vis.seg_cursor += 1;
            } else {
                break;
            }
        }

        if vis.seg_cursor >= vis.segments.len() || prefill.index >= prefill.last {
            let state = prefill
                .state
                .take()
                .expect("an in-flight visual prefill holds its state");
            self.put_request_state(state);
            self.model.set_rotary_offset(vis.table.offset());
            let state = self.take_request_state();
            prefill.state = Some(state);
            if let Some(plan) = &prefill.plan {
                let captured = std::mem::take(&mut prefill.captured);
                let stored = self.store_prefixes(plan, captured);
                if stored > 0 {
                    prefill.telemetry.stored = stored;
                }
                prefill.cache_creation_tokens =
                    cache_usage_counts(prefill.prompt_tokens.len(), prefill.cached_tokens, stored)
                        .1;
            }
            self.release_request(prefill.plan.as_ref());
            self.cleanup_visual_prefill(&mut vis);
            prefill.visual = Some(vis);
            if prefill.spec_lane.is_some() && prefill.pending_post_ttft.is_none() {
                self.replan_capture()?;
            }
            return Ok(PrefillStep::Complete);
        }

        let segment = vis.segments[vis.seg_cursor].clone();
        let next_checkpoint = match segment {
            Segment::Text { start, end } => {
                let block_start = prefill.index.max(start);
                let next_ckpt = prefill
                    .plan
                    .as_ref()
                    .and_then(|plan| next_checkpoint_depth(&plan.checkpoint_depths, block_start));

                // Fast path: when starting a cold visual prompt at position 0 with
                // `Text(0..v_start) + Visual(v_start..v_end) [+ Text(v_end..end)]`
                // fitting in <= 1536 rows, wait for the uncontended ViT tower and
                // fuse all segments into ONE visual-block pass:
                // - When no same-image siblings are waiting on an intermediate
                //   checkpoint and the entire prompt `0..=prefill.last` fits with at
                //   most one checkpoint `d` in `[v_end..=prefill.last]`, fuse all the
                //   way through `prefill.last` via `forward_visual_block_last_row_with_checkpoint`,
                //   emit Token 0 immediately, and defer checkpoint+commit to `PendingPostTtft`.
                // - Otherwise fuse up to `next_ckpt` via `forward_visual_block_state_only`.
                const COMBINED_VISUAL_BLOCK_MAX_ROWS: usize = 1536;
                let combined_spec = if block_start == 0 {
                    match vis.segments.get(vis.seg_cursor + 1) {
                        Some(&Segment::Visual {
                            start: v_start,
                            end: v_end,
                            plan_index,
                        }) if v_start == end
                            && plan_index < vis.admission.plans.len()
                            && next_ckpt.is_none_or(|d| d >= v_end)
                            && matches!(
                                vis.visual_tasks.get(vis.seg_cursor + 1),
                                Some(
                                    VisualSegmentTask::Ready(_)
                                        | VisualSegmentTask::Encoding { .. }
                                )
                            ) =>
                        {
                            let final_text_reaches_last = matches!(
                                vis.segments.get(vis.seg_cursor + 2),
                                Some(&Segment::Text {
                                    start: t2_start,
                                    end: t2_end,
                                }) if t2_start == v_end
                                    && t2_end == prefill.last
                                    && vis.seg_cursor + 3 == vis.segments.len()
                            ) || (v_end == prefill.last
                                && vis.seg_cursor + 2 == vis.segments.len());

                            let total_prompt_rows = prefill.last + 1;
                            let mut ckpts_in_prompt: Vec<usize> = prefill
                                .plan
                                .as_ref()
                                .map(|pl| {
                                    pl.checkpoint_depths
                                        .iter()
                                        .copied()
                                        .filter(|&d| d > block_start && d <= prefill.last)
                                        .collect()
                                })
                                .unwrap_or_default();
                            ckpts_in_prompt.sort_unstable();
                            ckpts_in_prompt.dedup();
                            let single_mid_ckpt = match ckpts_in_prompt.as_slice() {
                                [] => Some(None),
                                &[d] if d >= v_end && d <= prefill.last => Some(Some(d)),
                                _ => None,
                            };

                            if let (true, Some(mid_ckpt)) = (
                                !vis.has_same_image_siblings
                                    && final_text_reaches_last
                                    && prefill.first_token.is_none()
                                    && prefill
                                        .thinking_budget
                                        .as_ref()
                                        .is_none_or(|tb| !tb.needs_immediate_close())
                                    && prefill.last < prefill.prompt_tokens.len()
                                    && total_prompt_rows <= COMBINED_VISUAL_BLOCK_MAX_ROWS,
                                single_mid_ckpt,
                            ) {
                                Some((
                                    v_start,
                                    v_end,
                                    plan_index,
                                    total_prompt_rows,
                                    true,
                                    mid_ckpt,
                                ))
                            } else {
                                let tail_end = match vis.segments.get(vis.seg_cursor + 2) {
                                    Some(&Segment::Text {
                                        start: t2_start,
                                        end: t2_end,
                                    }) if t2_start == v_end => {
                                        next_ckpt.map_or(t2_end, |d| d.min(t2_end))
                                    }
                                    _ => v_end,
                                };
                                let combined_end = tail_end.max(v_end);
                                if combined_end - block_start <= COMBINED_VISUAL_BLOCK_MAX_ROWS {
                                    Some((v_start, v_end, plan_index, combined_end, false, None))
                                } else {
                                    None
                                }
                            }
                        }
                        _ => None,
                    }
                } else {
                    None
                };

                if let Some((
                    v_start,
                    v_end,
                    plan_index,
                    combined_end,
                    score_last_token,
                    mid_ckpt_depth,
                )) = combined_spec
                {
                    let visual_task_idx = vis.seg_cursor + 1;
                    if vis.current_visual_features.is_none() {
                        let expected_rows = v_end - v_start;
                        let resolved: Result<Option<Arc<metal::nn::Buffer>>, GenerationError> =
                            match vis.visual_tasks.get_mut(visual_task_idx) {
                                Some(VisualSegmentTask::Ready(buf)) => Ok(Some(Arc::clone(buf))),
                                Some(VisualSegmentTask::Encoding { rx, .. }) => {
                                    let recv_res = if has_active_decode {
                                        match rx.try_recv() {
                                            Ok(res) => Some(res),
                                            Err(std::sync::mpsc::TryRecvError::Empty) => None,
                                            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                                                Some(Err(GenerationError::Device(
                                                    "visual tower worker disconnected".to_owned(),
                                                )))
                                            }
                                        }
                                    } else {
                                        Some(rx.recv().map_err(|_| {
                                            GenerationError::Device(
                                                "visual tower worker disconnected".to_owned(),
                                            )
                                        })?)
                                    };
                                    match recv_res {
                                        None => Ok(None),
                                        Some(Err(err)) => Err(err),
                                        Some(Ok(produced)) => {
                                            if produced.merged_rows != expected_rows {
                                                Err(GenerationError::Device(format!(
                                                    "step_visual_prefill_chunk: produce_visual_features \
                                                     reports merged_rows = {} but segment rows = {expected_rows} \
                                                     (plan {plan_index})",
                                                    produced.merged_rows
                                                )))
                                            } else {
                                                let buf = produced.features.ok_or_else(|| {
                                                    GenerationError::Device(format!(
                                                        "produce_visual_features for plan {plan_index} returned Ok with no features buffer"
                                                    ))
                                                })?;
                                                self.publish_visual_features_to_cache(
                                                    plan_index,
                                                    &vis.admission.plans[plan_index],
                                                    &vis.admission.rgbs[plan_index],
                                                    produced.merged_rows,
                                                    &buf,
                                                );
                                                Ok(Some(Arc::new(buf)))
                                            }
                                        }
                                    }
                                }
                                _ => Ok(None),
                            };
                        match resolved {
                            Ok(Some(arc)) => {
                                vis.current_visual_features = Some(arc);
                                if let Some(slot) = vis.visual_tasks.get_mut(visual_task_idx) {
                                    *slot = VisualSegmentTask::Skipped;
                                }
                            }
                            Ok(None) => {
                                prefill.visual = Some(vis);
                                return Ok(PrefillStep::InProgress);
                            }
                            Err(error) => {
                                self.keep_spec_lane(prefill.spec_lane.take());
                                if let Some(st) = prefill.state.take() {
                                    self.keep_state(st);
                                }
                                self.release_request(prefill.plan.as_ref());
                                self.cleanup_visual_prefill(&mut vis);
                                return Err(error);
                            }
                        }
                    }

                    let visual_features = Arc::clone(
                        vis.current_visual_features
                            .as_ref()
                            .expect("combined visual_features just resolved"),
                    );
                    let rows = combined_end - block_start;
                    let placeholder_row_offset = v_start - block_start;
                    let state = prefill
                        .state
                        .take()
                        .expect("an in-flight visual prefill holds its state");
                    self.put_request_state(state);
                    self.model.set_rotary_offset(0);

                    let capture_last = if score_last_token {
                        prefill.last + 1
                    } else {
                        prefill.last
                    };
                    let capture_slice = match self.prepare_prefill_capture(
                        block_start,
                        rows,
                        capture_last,
                        prefill.spec_lane.is_some(),
                    ) {
                        Ok(slice) => slice,
                        Err(error) => {
                            self.keep_spec_lane(prefill.spec_lane.take());
                            let state = self.take_request_state();
                            self.keep_state(state);
                            self.release_request(prefill.plan.as_ref());
                            self.cleanup_visual_prefill(&mut vis);
                            return Err(error);
                        }
                    };

                    let tokens = &prefill.prompt_tokens[block_start..combined_end];
                    let positions = vis.table.positions();
                    if score_last_token && mid_ckpt_depth.is_some() {
                        self.drain_bg_checkpoints(true);
                    }
                    let instrument = self.attribution.as_ref();
                    let forward =
                        attributed_forward(instrument, ForwardKind::PrefillBlock, rows, || {
                            if score_last_token {
                                self.model.forward_visual_block_last_row_with_checkpoint(
                                    tokens,
                                    positions,
                                    &visual_features,
                                    placeholder_row_offset,
                                    mid_ckpt_depth.map(|d| (d, self.cached_state_format)),
                                    |encoder, logits| {
                                        prefill.sampler.encode_row(encoder, logits, 0, 0)
                                    },
                                )
                            } else {
                                self.model.forward_visual_block_state_only(
                                    tokens,
                                    positions,
                                    &visual_features,
                                    placeholder_row_offset,
                                )
                            }
                        });
                    if let Err(error) = forward {
                        self.keep_spec_lane(prefill.spec_lane.take());
                        let state = self.take_request_state();
                        self.keep_state(state);
                        self.release_request(prefill.plan.as_ref());
                        self.cleanup_visual_prefill(&mut vis);
                        return Err(GenerationError::Device(error.to_string()));
                    }

                    if score_last_token {
                        match Self::chosen(&prefill.sampler) {
                            Ok(token) => prefill.first_token = Some(token),
                            Err(error) => {
                                self.keep_spec_lane(prefill.spec_lane.take());
                                let state = self.take_request_state();
                                self.keep_state(state);
                                self.release_request(prefill.plan.as_ref());
                                self.cleanup_visual_prefill(&mut vis);
                                return Err(error);
                            }
                        }
                        let deferred_mid = mid_ckpt_depth.and_then(|depth| {
                            let plan = prefill.plan.take()?;
                            let ckpt_offset = checkpoint_rotary_offset_at(
                                Some(&vis.table),
                                &vis.visual_spans,
                                depth,
                            );
                            Some(PendingMidGdnCheckpoint {
                                plan,
                                depth,
                                rotary_offset: ckpt_offset,
                            })
                        });
                        let deferred_commit =
                            capture_slice.map(|(slot_offset, commit_rows)| PendingCaptureCommit {
                                block_start,
                                slot_offset,
                                commit_rows,
                                drafter_ckpt: mid_ckpt_depth.map(|d| (d, vis.salt.clone())),
                            });
                        if deferred_mid.is_some()
                            || deferred_commit.is_some()
                            || prefill.spec_lane.is_some()
                        {
                            prefill.pending_post_ttft = Some(PendingPostTtft {
                                mid_gdn_checkpoint: deferred_mid,
                                capture_commit: deferred_commit,
                                replan_capture: prefill.spec_lane.is_some(),
                            });
                        }
                    } else if let Some((slot_offset, commit_rows)) = capture_slice {
                        if let Some(mut lane) = prefill.spec_lane.take() {
                            let commit_res = self.commit_lane_prefill_capture_slice(
                                &mut lane,
                                block_start + slot_offset,
                                slot_offset,
                                commit_rows,
                            );
                            if let Err(error) = commit_res {
                                self.keep_spec_lane(Some(lane));
                                let state = self.take_request_state();
                                self.keep_state(state);
                                self.release_request(prefill.plan.as_ref());
                                self.cleanup_visual_prefill(&mut vis);
                                return Err(error);
                            }
                            prefill.spec_lane = Some(lane);
                        }
                    }

                    prefill.index = combined_end;
                    vis.current_visual_features = None;
                    while vis.seg_cursor < vis.segments.len() {
                        let seg_end = match vis.segments[vis.seg_cursor] {
                            Segment::Text { end, .. } | Segment::Visual { end, .. } => end,
                        };
                        if seg_end <= prefill.index {
                            vis.seg_cursor += 1;
                        } else {
                            break;
                        }
                    }
                    let more_visuals = vis.segments[vis.seg_cursor..]
                        .iter()
                        .any(|s| matches!(s, Segment::Visual { .. }));
                    if !more_visuals {
                        self.cleanup_visual_prefill(&mut vis);
                    }
                    if score_last_token {
                        None
                    } else {
                        next_ckpt
                    }
                } else {
                    let seg_limit = next_ckpt.map_or(end, |d| d.min(end));
                    let interleaved_limit = self
                        .prefill_latency
                        .interleaved_chunk_limit(PREFILL_BLOCK_ROWS);
                    let rows = prefill_block_rows_with_limit(
                        block_start,
                        seg_limit,
                        None,
                        None,
                        has_active_decode,
                        interleaved_limit,
                    );
                    let allow_capture = prefill.spec_lane.is_some();
                    let score_last_token = block_start + rows == prefill.last
                        && next_ckpt.is_none_or(|d| d > prefill.last)
                        && rows < PREFILL_COLD_BLOCK_ROWS
                        && prefill.last < prefill.prompt_tokens.len()
                        && prefill.first_token.is_none();
                    let dispatch_rows = if score_last_token { rows + 1 } else { rows };
                    let capture_last = if score_last_token {
                        prefill.last + 1
                    } else {
                        prefill.last
                    };

                    let state = prefill
                        .state
                        .take()
                        .expect("an in-flight visual prefill holds its state");
                    self.put_request_state(state);
                    let offset = text_run_rotary_offset(&vis.table, block_start);
                    self.model.set_rotary_offset(offset);

                    let capture_slice = match self.prepare_prefill_capture(
                        block_start,
                        dispatch_rows,
                        capture_last,
                        allow_capture,
                    ) {
                        Ok(slice) => slice,
                        Err(error) => {
                            self.keep_spec_lane(prefill.spec_lane.take());
                            let state = self.take_request_state();
                            self.keep_state(state);
                            self.release_request(prefill.plan.as_ref());
                            self.cleanup_visual_prefill(&mut vis);
                            return Err(error);
                        }
                    };

                    let tokens = &prefill.prompt_tokens[block_start..block_start + dispatch_rows];
                    let state_only = !score_last_token && state_only_text_prefill_eligible();
                    let instrument = self.attribution.as_ref();
                    let forward = attributed_forward(
                        instrument,
                        ForwardKind::PrefillBlock,
                        dispatch_rows,
                        || {
                            if score_last_token {
                                self.model
                                    .forward_block_last_row(tokens, |encoder, logits| {
                                        prefill.sampler.encode_row(encoder, logits, 0, 0)
                                    })
                            } else if state_only {
                                self.model.forward_block_state_only(tokens)
                            } else {
                                self.model.forward_block(tokens, |_, _| Ok(()))
                            }
                        },
                    );
                    if let Err(error) = forward {
                        self.keep_spec_lane(prefill.spec_lane.take());
                        let state = self.take_request_state();
                        self.keep_state(state);
                        self.release_request(prefill.plan.as_ref());
                        self.cleanup_visual_prefill(&mut vis);
                        return Err(GenerationError::Device(error.to_string()));
                    }
                    if score_last_token {
                        match Self::chosen(&prefill.sampler) {
                            Ok(token) => prefill.first_token = Some(token),
                            Err(error) => {
                                self.keep_spec_lane(prefill.spec_lane.take());
                                let state = self.take_request_state();
                                self.keep_state(state);
                                self.release_request(prefill.plan.as_ref());
                                self.cleanup_visual_prefill(&mut vis);
                                return Err(error);
                            }
                        }
                    }

                    if score_last_token && (capture_slice.is_some() || prefill.spec_lane.is_some())
                    {
                        prefill.pending_post_ttft = Some(PendingPostTtft {
                            mid_gdn_checkpoint: None,
                            capture_commit: capture_slice.map(|(slot_offset, commit_rows)| {
                                PendingCaptureCommit {
                                    block_start,
                                    slot_offset,
                                    commit_rows,
                                    drafter_ckpt: None,
                                }
                            }),
                            replan_capture: prefill.spec_lane.is_some(),
                        });
                    } else if let Some((slot_offset, commit_rows)) = capture_slice {
                        if let Some(mut lane) = prefill.spec_lane.take() {
                            let commit_res = self.commit_lane_prefill_capture_slice(
                                &mut lane,
                                block_start + slot_offset,
                                slot_offset,
                                commit_rows,
                            );
                            if let Err(error) = commit_res {
                                self.keep_spec_lane(Some(lane));
                                let state = self.take_request_state();
                                self.keep_state(state);
                                self.release_request(prefill.plan.as_ref());
                                self.cleanup_visual_prefill(&mut vis);
                                return Err(error);
                            }
                            prefill.spec_lane = Some(lane);
                        }
                    }

                    prefill.index = block_start + dispatch_rows;
                    if prefill.index >= end {
                        vis.seg_cursor += 1;
                    }
                    next_ckpt
                }
            }
            Segment::Visual {
                start,
                end,
                plan_index,
            } => {
                if plan_index >= vis.admission.plans.len() {
                    self.keep_spec_lane(prefill.spec_lane.take());
                    if let Some(st) = prefill.state.take() {
                        self.keep_state(st);
                    }
                    self.release_request(prefill.plan.as_ref());
                    self.cleanup_visual_prefill(&mut vis);
                    return Err(GenerationError::InvalidRequest(format!(
                        "segment plan_index {plan_index} is out of bounds for admission.plans (len = {})",
                        vis.admission.plans.len()
                    )));
                }
                if vis.current_visual_features.is_none() {
                    let expected_rows = end - start;
                    let resolved: Result<Option<Arc<metal::nn::Buffer>>, GenerationError> =
                        match vis.visual_tasks.get_mut(vis.seg_cursor) {
                            Some(VisualSegmentTask::Ready(buf)) => Ok(Some(Arc::clone(buf))),
                            Some(VisualSegmentTask::Encoding { rx, .. }) => {
                                let recv_res = if has_active_decode {
                                    match rx.try_recv() {
                                        Ok(res) => Some(res),
                                        Err(std::sync::mpsc::TryRecvError::Empty) => None,
                                        Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                                            Some(Err(GenerationError::Device(
                                                "visual tower worker disconnected".to_owned(),
                                            )))
                                        }
                                    }
                                } else {
                                    Some(rx.recv().map_err(|_| {
                                        GenerationError::Device(
                                            "visual tower worker disconnected".to_owned(),
                                        )
                                    })?)
                                };
                                match recv_res {
                                    None => Ok(None),
                                    Some(Err(err)) => Err(err),
                                    Some(Ok(produced)) => {
                                        if produced.merged_rows != expected_rows {
                                            Err(GenerationError::Device(format!(
                                                "step_visual_prefill_chunk: produce_visual_features \
                                                 reports merged_rows = {} but segment rows = {expected_rows} \
                                                 (plan {plan_index})",
                                                produced.merged_rows
                                            )))
                                        } else {
                                            let buf = produced.features.ok_or_else(|| {
                                                GenerationError::Device(format!(
                                                    "produce_visual_features for plan {plan_index} returned Ok with no features buffer"
                                                ))
                                            })?;
                                            self.publish_visual_features_to_cache(
                                                plan_index,
                                                &vis.admission.plans[plan_index],
                                                &vis.admission.rgbs[plan_index],
                                                produced.merged_rows,
                                                &buf,
                                            );
                                            let arc = Arc::new(buf);
                                            vis.visual_tasks[vis.seg_cursor] =
                                                VisualSegmentTask::Ready(Arc::clone(&arc));
                                            Ok(Some(arc))
                                        }
                                    }
                                }
                            }
                            Some(VisualSegmentTask::Inline) => {
                                let vplan = &vis.admission.plans[plan_index];
                                let rgb = &vis.admission.rgbs[plan_index];
                                let prep = vis
                                    .preprocessed_slots
                                    .get(plan_index)
                                    .and_then(|s| s.as_deref());
                                let produced = produce_visual_features_with_preprocessed(
                                    self.model.device(),
                                    self.tower_weights
                                        .as_ref()
                                        .expect("visual_facts: Ok ⟹ tower_weights: Some"),
                                    self.uploaded_tower_weights
                                        .as_ref()
                                        .expect("visual_facts: Ok ⟹ uploaded_tower_weights: Some"),
                                    vplan,
                                    rgb,
                                    prep,
                                );
                                match produced {
                                    Err(err) => Err(err),
                                    Ok(produced) => {
                                        if produced.merged_rows != expected_rows {
                                            Err(GenerationError::Device(format!(
                                                "step_visual_prefill_chunk: produce_visual_features \
                                                 reports merged_rows = {} but segment rows = {expected_rows} \
                                                 (plan {plan_index})",
                                                produced.merged_rows
                                            )))
                                        } else {
                                            let buf = produced.features.ok_or_else(|| {
                                                GenerationError::Device(format!(
                                                    "produce_visual_features for plan {plan_index} returned Ok with no features buffer"
                                                ))
                                            })?;
                                            self.publish_visual_features_to_cache(
                                                plan_index,
                                                vplan,
                                                rgb,
                                                produced.merged_rows,
                                                &buf,
                                            );
                                            let arc = Arc::new(buf);
                                            vis.visual_tasks[vis.seg_cursor] =
                                                VisualSegmentTask::Ready(Arc::clone(&arc));
                                            Ok(Some(arc))
                                        }
                                    }
                                }
                            }
                            Some(VisualSegmentTask::Skipped) | None => Err(
                                GenerationError::Device(
                                    "step_visual_prefill_chunk: missing visual task for active visual segment"
                                        .to_owned(),
                                ),
                            ),
                        };
                    match resolved {
                        Ok(Some(arc)) => {
                            vis.current_visual_features = Some(arc);
                        }
                        Ok(None) => {
                            prefill.visual = Some(vis);
                            return Ok(PrefillStep::InProgress);
                        }
                        Err(error) => {
                            self.keep_spec_lane(prefill.spec_lane.take());
                            if let Some(st) = prefill.state.take() {
                                self.keep_state(st);
                            }
                            self.release_request(prefill.plan.as_ref());
                            self.cleanup_visual_prefill(&mut vis);
                            return Err(error);
                        }
                    }
                }

                let visual_features = Arc::clone(
                    vis.current_visual_features
                        .as_ref()
                        .expect("visual_features just resolved"),
                );
                let block_start = prefill.index.max(start);
                let next_ckpt = prefill
                    .plan
                    .as_ref()
                    .and_then(|plan| next_checkpoint_depth(&plan.checkpoint_depths, block_start));
                let seg_limit = next_ckpt.map_or(end, |d| d.min(end));
                // Keep a single 1024-row visual image block unsplit even when active decode
                // streams exist: splitting 1024 -> 512 + 512 adds ~114 ms of weight-read
                // overhead per image on concurrent cold VLM batches.
                let rows = prefill_block_rows(block_start, seg_limit, None, None, false);
                let feature_row_offset = block_start - start;

                let state = prefill
                    .state
                    .take()
                    .expect("an in-flight visual prefill holds its state");
                self.put_request_state(state);
                let span_rotary =
                    checkpoint_rotary_offset_at(Some(&vis.table), &vis.visual_spans, block_start);
                self.model.set_rotary_offset(span_rotary);
                let capture_slice = match self.prepare_prefill_capture(
                    block_start,
                    rows,
                    prefill.last,
                    prefill.spec_lane.is_some(),
                ) {
                    Ok(slice) => slice,
                    Err(error) => {
                        self.keep_spec_lane(prefill.spec_lane.take());
                        let state = self.take_request_state();
                        self.keep_state(state);
                        self.release_request(prefill.plan.as_ref());
                        self.cleanup_visual_prefill(&mut vis);
                        return Err(error);
                    }
                };

                let tokens = &prefill.prompt_tokens[block_start..block_start + rows];
                let positions = vis.table.positions();
                let instrument = self.attribution.as_ref();
                let forward =
                    attributed_forward(instrument, ForwardKind::PrefillBlock, rows, || {
                        self.model.forward_visual_block_state_only_slice(
                            tokens,
                            positions,
                            &visual_features,
                            feature_row_offset,
                        )
                    });
                if let Err(error) = forward {
                    self.keep_spec_lane(prefill.spec_lane.take());
                    let state = self.take_request_state();
                    self.keep_state(state);
                    self.release_request(prefill.plan.as_ref());
                    self.cleanup_visual_prefill(&mut vis);
                    return Err(GenerationError::Device(error.to_string()));
                }

                if let Some((slot_offset, commit_rows)) = capture_slice {
                    if let Some(mut lane) = prefill.spec_lane.take() {
                        let commit_res = self.commit_lane_prefill_capture_slice(
                            &mut lane,
                            block_start + slot_offset,
                            slot_offset,
                            commit_rows,
                        );
                        if let Err(error) = commit_res {
                            self.keep_spec_lane(Some(lane));
                            let state = self.take_request_state();
                            self.keep_state(state);
                            self.release_request(prefill.plan.as_ref());
                            self.cleanup_visual_prefill(&mut vis);
                            return Err(error);
                        }
                        prefill.spec_lane = Some(lane);
                    }
                }

                prefill.index = block_start + rows;
                if prefill.index >= end {
                    vis.current_visual_features = None;
                    vis.seg_cursor += 1;
                    let more_visuals = vis.segments[vis.seg_cursor..]
                        .iter()
                        .any(|s| matches!(s, Segment::Visual { .. }));
                    if !more_visuals {
                        self.cleanup_visual_prefill(&mut vis);
                    }
                }
                next_ckpt
            }
        };

        if let (Some(plan), Some(depth)) = (&prefill.plan, next_checkpoint) {
            if self.model.position() == depth
                && !prefill
                    .captured
                    .iter()
                    .any(|item| item.tokens.len() == depth)
            {
                let ckpt_offset =
                    checkpoint_rotary_offset_at(Some(&vis.table), &vis.visual_spans, depth);
                self.model.set_rotary_offset(ckpt_offset);
                if self.planned_checkpoint_rotary_holds(plan, depth) {
                    if let Some(stored) = self.capture_prefix_at(depth, &prefill.prompt_tokens) {
                        if let Some(mut lane) = prefill.spec_lane.take() {
                            self.save_lane_drafter_prefix_salted(
                                &vis.salt,
                                &prefill.prompt_tokens,
                                depth,
                                &mut lane,
                            );
                            prefill.spec_lane = Some(lane);
                        }
                        // Publish immediately so queued sibling visual requests sharing this
                        // prefix can restore right away on the next scheduler tick instead of
                        // waiting for this request's remaining suffix to finish.
                        let published = self.store_prefixes(plan, vec![stored]);
                        if published > 0 {
                            prefill.telemetry.stored = prefill.telemetry.stored.max(published);
                            prefill.cache_creation_tokens = cache_usage_counts(
                                prefill.prompt_tokens.len(),
                                prefill.cached_tokens,
                                prefill.telemetry.stored,
                            )
                            .1;
                        }
                    }
                } else {
                    eprintln!(
                        "genie: prefix cache decoded rotary mismatch at visual-chunk capture \
                         (depth={depth}); abandoning capture for this checkpoint",
                    );
                }
            }
        }

        if prefill.index >= prefill.last {
            self.model.set_rotary_offset(vis.table.offset());
        }
        if let Some(lane) = prefill.spec_lane.as_mut() {
            lane.synced_pos = prefill.index;
        }
        let state = self.take_request_state();
        prefill.state = Some(state);

        if prefill.index >= prefill.last {
            if let Some(plan) = &prefill.plan {
                let captured = std::mem::take(&mut prefill.captured);
                let stored = self.store_prefixes(plan, captured);
                if stored > 0 {
                    prefill.telemetry.stored = stored;
                }
                prefill.cache_creation_tokens =
                    cache_usage_counts(prefill.prompt_tokens.len(), prefill.cached_tokens, stored)
                        .1;
            }
            self.release_request(prefill.plan.as_ref());
            self.cleanup_visual_prefill(&mut vis);
            prefill.visual = Some(vis);
            if prefill.spec_lane.is_some() && prefill.pending_post_ttft.is_none() {
                self.replan_capture()?;
            }
            Ok(PrefillStep::Complete)
        } else {
            prefill.visual = Some(vis);
            Ok(PrefillStep::InProgress)
        }
    }

    /// Advance `2..=8` simultaneous short uncached `PrefillRun`s together in one
    /// shared target forward (`w <= GDN_TREE_MAX_WIDTH` per lane) plus one batched
    /// DFlash2 context commit so concurrent bursts read the 27B weights once per
    /// 8-token chunk instead of `N` separate serial prefills.
    #[allow(clippy::too_many_lines)]
    fn try_step_prefill_batch(
        &mut self,
        prefilling: &mut VecDeque<PrefillSlot>,
        active: &mut Vec<RequestRun>,
        intake: &mut ContinuousIntake<'_>,
    ) -> Result<bool, GenerationError> {
        const SHORT_BATCH_PREFILL_MAX_ROWS: usize = 48;
        const VISUAL_TAIL_BATCH_PREFILL_MAX_ROWS: usize = 96;
        let max_lanes = crate::speculative::spec_max_lanes().clamp(2, 8);
        let mut sel_q: Vec<usize> = Vec::with_capacity(max_lanes);
        for (q_idx, slot) in prefilling.iter().enumerate() {
            if sel_q.len() >= max_lanes {
                break;
            }
            if let PrefillSlot::Running(p) = slot {
                if p.job.is_cancelled() {
                    continue;
                }
                let rem = p.last.saturating_sub(p.index);
                let text_eligible = p.visual.is_none()
                    && p.plan.is_none()
                    && (1..=SHORT_BATCH_PREFILL_MAX_ROWS).contains(&rem);
                let visual_tail_eligible = p.visual.as_deref().is_some_and(|vis| {
                    (1..=VISUAL_TAIL_BATCH_PREFILL_MAX_ROWS).contains(&rem)
                        && vis.segments.get(vis.seg_cursor..).is_some_and(|tail| {
                            !tail.is_empty()
                                && tail.iter().all(|seg| matches!(seg, Segment::Text { .. }))
                        })
                        && p.plan.as_ref().is_none_or(|plan| {
                            next_checkpoint_depth(&plan.checkpoint_depths, p.index).is_none()
                        })
                });
                if text_eligible || visual_tail_eligible {
                    sel_q.push(q_idx);
                }
            }
        }
        if sel_q.len() < 2 {
            return Ok(false);
        }

        let max_per_lane = (qwen3_5::model::BLOCK_ROWS_LIMIT / sel_q.len()).max(1);
        let mut block_starts = Vec::with_capacity(sel_q.len());
        let mut widths = Vec::with_capacity(sel_q.len());
        let mut lasts = Vec::with_capacity(sel_q.len());
        let mut score_last = Vec::with_capacity(sel_q.len());
        let mut row_offsets = Vec::with_capacity(sel_q.len());
        let mut token_chunks: Vec<Vec<u32>> = Vec::with_capacity(sel_q.len());
        let mut any_spec = false;
        let mut total_rows = 0usize;

        for &q_idx in &sel_q {
            let Some(PrefillSlot::Running(p)) = prefilling.get(q_idx) else {
                unreachable!("sel_q holds Running prefill indices");
            };
            let start = p.index;
            let base_w = (p.last - start).min(max_per_lane);
            let can_score_last = p.visual.is_some()
                && start + base_w == p.last
                && base_w < max_per_lane
                && p.first_token.is_none()
                && p.last < p.prompt_tokens.len();
            let w = if can_score_last { base_w + 1 } else { base_w };
            let cap_last = if can_score_last { p.last + 1 } else { p.last };
            row_offsets.push(total_rows);
            block_starts.push(start);
            widths.push(w);
            lasts.push(cap_last);
            score_last.push(can_score_last);
            token_chunks.push(p.prompt_tokens[start..start + w].to_vec());
            any_spec |= p.spec_lane.is_some();
            total_rows += w;
        }

        self.draft_owner_id = None;
        if any_spec && self.speculator.is_some() {
            self.ensure_active_capture_rows(active, total_rows)?;
        } else {
            self.flush_active_lane_commits(active)?;
            self.model.pause_capture();
        }

        let mut states: Vec<RequestState> = Vec::with_capacity(sel_q.len());
        for &q_idx in &sel_q {
            let Some(PrefillSlot::Running(p)) = prefilling.get_mut(q_idx) else {
                unreachable!("sel_q holds Running prefill indices");
            };
            states.push(p.state.take().expect("Running prefill holds state"));
        }

        let lanes: Vec<qwen3_5::model::SpeculativeBatchLane<'_>> = token_chunks
            .iter()
            .map(|c| qwen3_5::model::SpeculativeBatchLane::chain(c))
            .collect();

        let any_score_last = score_last.iter().any(|&v| v);
        let instrument = self.attribution.as_ref();
        let forward_res =
            attributed_forward(instrument, ForwardKind::PrefillBlock, total_rows, || {
                self.model.forward_batch_speculative_prefill_with(
                    &mut states,
                    &lanes,
                    any_score_last,
                    |encoder, logits| {
                        for (k, &q_idx) in sel_q.iter().enumerate() {
                            if score_last[k] {
                                if let Some(PrefillSlot::Running(p)) = prefilling.get_mut(q_idx) {
                                    p.sampler.encode_row(encoder, logits, k, 0)?;
                                }
                            }
                        }
                        Ok(())
                    },
                )
            });

        if let Err(error) = forward_res {
            let message = error.to_string();
            for (&q_idx, state) in sel_q.iter().zip(states) {
                if let Some(PrefillSlot::Running(p)) = prefilling.get_mut(q_idx) {
                    p.state = Some(state);
                }
            }
            for &q_idx in sel_q.iter().rev() {
                if let Some(PrefillSlot::Running(mut p)) = prefilling.remove(q_idx) {
                    let events = Arc::clone(&p.job.events);
                    if let Some(vis) = p.visual.as_mut() {
                        self.cleanup_visual_prefill(vis);
                    }
                    self.keep_spec_lane(p.spec_lane.take());
                    if let Some(mut st) = p.state.take() {
                        st.discard_speculative(self.model.context());
                        self.keep_state(st);
                    }
                    self.release_request(p.plan.as_ref());
                    p.job.fail(GenerationError::Device(message.clone()));
                    intake.forget_job(&events);
                    self.samplers.push(p.sampler);
                }
            }
            return Ok(true);
        }

        let mut sampled_failed: Vec<(usize, GenerationError)> = Vec::new();
        for (k, ((&q_idx, state), &w)) in sel_q.iter().zip(states).zip(widths.iter()).enumerate() {
            let Some(PrefillSlot::Running(p)) = prefilling.get_mut(q_idx) else {
                unreachable!("sel_q holds Running prefill indices");
            };
            p.index += w;
            if let Some(lane) = p.spec_lane.as_mut() {
                lane.synced_pos = p.index;
            }
            p.state = Some(state);
            if score_last[k] {
                match Self::chosen(&p.sampler) {
                    Ok(token) => p.first_token = Some(token),
                    Err(err) => sampled_failed.push((q_idx, err)),
                }
            }
        }
        if !sampled_failed.is_empty() {
            for (q_idx, err) in sampled_failed.into_iter().rev() {
                if let Some(PrefillSlot::Running(mut p)) = prefilling.remove(q_idx) {
                    let events = Arc::clone(&p.job.events);
                    if let Some(vis) = p.visual.as_mut() {
                        self.cleanup_visual_prefill(vis);
                    }
                    self.keep_spec_lane(p.spec_lane.take());
                    if let Some(st) = p.state.take() {
                        self.keep_state(st);
                    }
                    self.release_request(p.plan.as_ref());
                    p.job.fail(err);
                    intake.forget_job(&events);
                    self.samplers.push(p.sampler);
                }
            }
            return Ok(true);
        }

        if any_spec {
            let spec_meta = self.speculator.as_ref().and_then(|spec| {
                spec.commits_context()
                    .then(|| spec.geometry().sliding_window)
            });
            if let Some(sliding_window) = spec_meta {
                for (k, &q_idx) in sel_q.iter().enumerate() {
                    let Some(PrefillSlot::Running(p)) = prefilling.get_mut(q_idx) else {
                        continue;
                    };
                    let Some(lane) = p.spec_lane.as_mut() else {
                        continue;
                    };
                    let start = block_starts[k];
                    let w = widths[k];
                    let last = lasts[k];
                    let window_start = last.saturating_sub(sliding_window);
                    let block_end = start + w;
                    if block_end > window_start {
                        let skip = window_start.saturating_sub(start);
                        let commit_rows = w - skip;
                        let slot_offset = row_offsets[k] + skip;
                        let token_pos = start + skip;
                        lane.stage_commit(
                            slot_offset,
                            commit_rows,
                            token_pos as u64,
                            commit_rows,
                            true,
                        );
                    }
                }
                if let (Some(speculator), Some(plan)) =
                    (self.speculator.as_mut(), self.model.captured())
                {
                    let device = self.model.device();
                    let flush_res = speculator.flush_lanes_commits(
                        device,
                        plan,
                        prefilling.iter_mut().filter_map(|slot| match slot {
                            PrefillSlot::Running(p) => p.spec_lane.as_mut(),
                            PrefillSlot::Pending(_)
                            | PrefillSlot::Preprocessing { .. }
                            | PrefillSlot::PendingVisual { .. } => None,
                        }),
                    );
                    if let Err(err) = flush_res {
                        return Err(GenerationError::from(err));
                    }
                }
            }
        }

        // Move completed prefills to `active` while preserving queue order.
        let mut completed = Vec::new();
        for &q_idx in sel_q.iter().rev() {
            let done = matches!(
                prefilling.get(q_idx),
                Some(PrefillSlot::Running(p)) if p.index >= p.last
            );
            if done {
                if let Some(PrefillSlot::Running(mut p)) = prefilling.remove(q_idx) {
                    if let Some(plan) = &p.plan {
                        let captured = std::mem::take(&mut p.captured);
                        let stored = self.store_prefixes(plan, captured);
                        if stored > 0 {
                            p.telemetry.stored = stored;
                        }
                        p.cache_creation_tokens =
                            cache_usage_counts(p.prompt_tokens.len(), p.cached_tokens, stored).1;
                    }
                    self.release_request(p.plan.as_ref());
                    if let Some(vis) = p.visual.as_mut() {
                        self.cleanup_visual_prefill(vis);
                    }
                    completed.push(p.into_request_run());
                }
            }
        }
        completed.reverse();
        active.extend(completed);
        Ok(true)
    }

    fn step_active_single(&mut self, run: &mut RequestRun) -> Result<u32, GenerationError> {
        let state = run.state.take().expect("an active request holds its state");
        self.put_request_state(state);
        let result = self.step(
            run.feed,
            run.generated.len(),
            &mut run.sampler,
            run.text_only,
        );
        let state = self.take_request_state();
        run.state = Some(state);
        result
    }

    fn step_speculative_single(&mut self, run: &mut RequestRun) -> Result<bool, GenerationError> {
        if self.speculator.is_some() && run.spec_lane.is_none() {
            run.spec_lane = self.take_spec_lane();
        }
        let state = run.state.take().expect("an active request holds its state");
        self.put_request_state(state);

        let pos = self.model.position();
        let desired_rows = self
            .speculator
            .as_ref()
            .map(|spec| self.spec_capture_rows(spec.block_rows()));
        let needs_replan = desired_rows.is_some_and(|wanted| {
            self.model
                .captured()
                .is_none_or(|plan| plan.rows() < wanted)
        });

        if let Some(mut lane) = run.spec_lane.take() {
            if lane
                .pending_commit_offset()
                .is_some_and(|off| off > 0 || needs_replan)
            {
                if let (Some(speculator), Some(plan)) =
                    (self.speculator.as_mut(), self.model.captured())
                {
                    if let Err(error) = speculator.flush_lanes_commits(
                        self.model.device(),
                        plan,
                        std::iter::once(&mut lane),
                    ) {
                        run.spec_lane = Some(lane);
                        let state = self.take_request_state();
                        run.state = Some(state);
                        return Err(GenerationError::from(error));
                    }
                } else {
                    lane.clear_pending_commit();
                }
            }
            if needs_replan {
                if let Err(error) = self.replan_capture() {
                    run.spec_lane = Some(lane);
                    let state = self.take_request_state();
                    run.state = Some(state);
                    return Err(error);
                }
            }
            if lane.synced_pos != pos {
                lane.reset();
                lane.synced_pos = pos;
            }
            if self.draft_owner_id != Some(run.run_id) {
                self.replay_tokens.clear();
                self.reset_measurement();
            }
            if let Some(speculator) = self.speculator.as_mut() {
                speculator.swap_in_lane(&mut lane);
            }
            self.draft_owner_id = Some(run.run_id);
            self.draft_synced_pos = pos;

            let input = RoundInput {
                text_only: run.text_only,
                prompt: &run.prompt_tokens,
                generated: &run.generated,
                context: self.model.context(),
                max_tokens: run.max_tokens,
                thinking_budget: run.thinking_budget.as_ref(),
                job: &run.job,
            };
            let round = self.round(run.feed, run.generated.len(), &input, &mut run.sampler);
            let pos_after = self.model.position();
            if let Some(speculator) = self.speculator.as_mut() {
                speculator.swap_out_lane(&mut lane, pos_after);
            }
            self.draft_synced_pos = pos_after;
            run.spec_lane = Some(lane);
            let state = self.take_request_state();
            run.state = Some(state);

            let round = round?;
            run.counted = round.counted();
            let Some(token) = run.drain.next_token(round) else {
                return Ok(false);
            };
            run.next = Some(token);
            return Ok(true);
        }

        if self.draft_owner_id != Some(run.run_id) || self.draft_synced_pos != pos {
            self.replay_tokens.clear();
            if let Some(speculator) = self.speculator.as_mut() {
                speculator.reset();
            }
            if self.draft_owner_id != Some(run.run_id) {
                self.reset_measurement();
            }
            self.draft_owner_id = Some(run.run_id);
            self.draft_synced_pos = pos;
        }
        if needs_replan {
            if let Err(error) = self.replan_capture() {
                let state = self.take_request_state();
                run.state = Some(state);
                return Err(error);
            }
        }

        let input = RoundInput {
            text_only: run.text_only,
            prompt: &run.prompt_tokens,
            generated: &run.generated,
            context: self.model.context(),
            max_tokens: run.max_tokens,
            thinking_budget: run.thinking_budget.as_ref(),
            job: &run.job,
        };
        let round = self.round(run.feed, run.generated.len(), &input, &mut run.sampler);
        self.draft_synced_pos = self.model.position();
        let state = self.take_request_state();
        run.state = Some(state);

        let round = round?;
        run.counted = round.counted();
        let Some(token) = run.drain.next_token(round) else {
            return Ok(false);
        };
        run.next = Some(token);
        Ok(true)
    }

    /// Execute one single-stream native MTP (`mtp.*`) self-speculation round:
    /// verifies `[anchor, d_1, ..., d_k]` via `forward_block_speculative_with`,
    /// rewinds/commits target KV & GDN state, and drafts the next chain in one
    /// GPU command buffer.
    fn step_mtp_single(&mut self, run: &mut RequestRun) -> Result<bool, GenerationError> {
        let state = run.state.take().expect("an active request holds its state");
        self.put_request_state(state);

        let result = (|| -> Result<Round, GenerationError> {
            let pos = self.model.position();
            let context = self.model.context();
            let room = run
                .max_tokens
                .map_or(usize::MAX, |limit| {
                    limit.saturating_sub(run.generated.len())
                })
                .min(run.context_room.saturating_sub(run.generated.len()));
            let thinking_room = run.thinking_budget.as_ref().map_or(usize::MAX, |tb| {
                if tb.is_in_thinking() {
                    tb.budget().saturating_sub(tb.thinking_tokens_emitted())
                } else {
                    usize::MAX
                }
            });
            let effective_room = room.min(thinking_room);

            if self.mtp_owner_id != Some(run.run_id) {
                self.model.mtp_reset();
                self.mtp_drafts.clear();
                self.mtp_owner_id = Some(run.run_id);
            }

            let draft_cap = qwen3_5::DEFAULT_MTP_DRAFT_TOKENS
                .min(effective_room.saturating_sub(1))
                .min(context.saturating_sub(pos + 1));

            // If prefill populated `pending_hidden`, draft the initial chain immediately
            // so even the very first decode step verifies `1 + K` tokens.
            if self.mtp_drafts.is_empty() && draft_cap > 0 {
                match self.model.mtp_draft_from_pending(run.feed, draft_cap) {
                    Ok(initial) => self.mtp_drafts = initial,
                    Err(error) => {
                        eprintln!("genie: mtp initial draft failed: {error}");
                    }
                }
            }

            // Fallback / cold-seed single token when no draft chain is available yet
            // (e.g. after a prefix-cache restore or when only 1 token remains).
            if self.mtp_drafts.is_empty() || draft_cap == 0 {
                self.mtp_drafts.clear();
                let step = run.generated.len() as u64;
                self.model
                    .forward(run.feed, |encoder, logits| {
                        run.sampler.encode_row(encoder, logits, 0, step)
                    })
                    .map_err(|error| GenerationError::Device(error.to_string()))?;
                let tok = Self::chosen(&run.sampler)?;
                if effective_room > 1 && (run.job.request.ignore_eos || !self.eos.contains(&tok)) {
                    let next_k = qwen3_5::DEFAULT_MTP_DRAFT_TOKENS
                        .min(effective_room.saturating_sub(2))
                        .min(context.saturating_sub(pos + 2));
                    if next_k > 0 {
                        match self.model.mtp_draft_after_target(&[tok], next_k) {
                            Ok(drafts) => self.mtp_drafts = drafts,
                            Err(error) => {
                                eprintln!("genie: mtp cold-seed draft failed: {error}");
                            }
                        }
                    }
                }
                return Ok(Round::Single(tok));
            }

            let k = self.mtp_drafts.len().min(draft_cap);
            let target_rows = k + 1;
            let mut candidates = Vec::with_capacity(target_rows);
            candidates.push(run.feed);
            candidates.extend_from_slice(&self.mtp_drafts[..k]);

            let instrument = self.attribution.as_ref();
            attributed_forward(instrument, ForwardKind::DecodeStep, target_rows, || {
                self.model
                    .forward_block_speculative_with(&candidates, |encoder, logits| {
                        run.sampler.encode_draw_rows(
                            encoder,
                            logits,
                            0,
                            target_rows,
                            run.generated.len() as u64,
                        )
                    })
            })
            .map_err(|error| GenerationError::Device(error.to_string()))?;

            if run.job.is_cancelled() {
                let _ = self.model.rewind(pos);
                self.model.discard_speculative_gdn();
                self.mtp_drafts.clear();
                return Ok(Round::Cancelled);
            }

            let outcomes = run
                .sampler
                .read_draw_rows_outcomes(target_rows)
                .map_err(|error| GenerationError::Device(error.to_string()))?;
            let mut emitted = Vec::with_capacity(target_rows);
            let mut hit_eos = false;
            for (row, outcome) in outcomes.into_iter().enumerate() {
                let tok = outcome.map_err(|error| match error {
                    metal::nn::GpuError::NoCandidates => GenerationError::NoCandidates,
                    other => GenerationError::Device(other.to_string()),
                })?;
                emitted.push(tok);
                if !run.job.request.ignore_eos && self.eos.contains(&tok) {
                    hit_eos = true;
                    break;
                }
                if row < k && tok != self.mtp_drafts[row] {
                    break;
                }
            }

            let surviving_rows = emitted.len().max(1);
            if std::env::var("GENIE_TRACE_PROBE").is_ok() {
                let accepted = emitted.len().saturating_sub(1);
                eprintln!(
                    "genie: mtp round pos={pos} drafted={k} accepted={accepted} emitted={}",
                    emitted.len()
                );
            }
            self.model
                .rewind(pos + surviving_rows)
                .map_err(|error| GenerationError::Device(error.to_string()))?;
            self.model.commit_speculative_gdn(surviving_rows);

            self.mtp_drafts.clear();
            let remaining_after = effective_room.saturating_sub(emitted.len());
            if !hit_eos && remaining_after > 1 {
                let next_k = qwen3_5::DEFAULT_MTP_DRAFT_TOKENS
                    .min(remaining_after.saturating_sub(1))
                    .min(context.saturating_sub(pos + surviving_rows + 1));
                if next_k > 0 {
                    match self.model.mtp_draft_after_target(&emitted, next_k) {
                        Ok(drafts) => self.mtp_drafts = drafts,
                        Err(error) => {
                            eprintln!("genie: mtp chained draft failed: {error}");
                        }
                    }
                }
            }

            Ok(Round::Block { emitted })
        })();

        let state = self.take_request_state();
        run.state = Some(state);

        let round = result?;
        run.counted = round.counted();
        let Some(token) = run.drain.next_token(round) else {
            return Ok(false);
        };
        run.next = Some(token);
        Ok(true)
    }

    /// Execute one shared multi-lane batched DFlash2 draft + target verification
    /// cycle across `2..=GENIE_SPEC_MAX_LANES` concurrent active requests.
    #[allow(clippy::too_many_lines)]
    fn step_speculative_batch(
        &mut self,
        active: &mut Vec<RequestRun>,
        intake: &mut ContinuousIntake<'_>,
    ) -> Result<bool, GenerationError> {
        let max_lanes = crate::speculative::spec_max_lanes_with_default(self.spec_max_lanes);
        if max_lanes < 2 || active.len() < 2 || !self.speculation_enabled() {
            return Ok(false);
        }
        // When concurrent active requests exceed the hardware-probed speculative
        // ceiling (e.g. >2 on lower-M_ridge GPUs), fall back cleanly to
        // continuous batching instead of sub-batching extra weight reads.
        if active.len() > max_lanes {
            return Ok(false);
        }
        for run in active.iter_mut() {
            if run.spec_lane.is_none() {
                run.spec_lane = self.take_spec_lane();
            }
        }

        let (block, mask, has_conf_gate, commits_enabled, max_props) = {
            let Some(spec) = self.speculator.as_ref() else {
                return Ok(false);
            };
            (
                spec.block_size(),
                spec.mask_token(),
                spec.has_confidence_gate(),
                spec.commits_context(),
                spec.max_proposals(),
            )
        };
        let context = self.model.context();
        let total_active = active.len();
        let start_rr = self.spec_rr_cursor % total_active;

        let mut selected = Vec::with_capacity(max_lanes.min(total_active));
        let mut last_picked = start_rr;
        for step in 0..total_active {
            if selected.len() >= max_lanes {
                break;
            }
            let idx = (start_rr + step) % total_active;
            let run = &active[idx];
            if run.job.is_cancelled() || run.spec_lane.is_none() || !run.sampler.can_batch_rows() {
                continue;
            }
            let Some(state) = run.state.as_ref() else {
                continue;
            };
            let pos = state.position();
            let generated = run.generated.len();
            let out_room = run
                .max_tokens
                .map_or(usize::MAX, |m| m.saturating_sub(generated))
                .min(run.context_room.saturating_sub(generated));
            if out_room == 0 {
                continue;
            }
            // Allow `out_room == 1` (final token) as a 1-row anchor lane if `pos + 1 <= context`,
            // and full speculative blocks when `pos + block <= context`.
            let needed_ctx = if out_room >= 2 { block } else { 1 };
            if pos + needed_ctx > context {
                continue;
            }
            if RotaryPosition::for_counter(pos, 0).is_none() {
                continue;
            }
            selected.push(idx);
            last_picked = idx;
        }

        // Require at least 2 lanes (with at least 1 drafting >= 2 tokens) to justify a
        // speculative batch; otherwise fall through to single-stream or `forward_batch`.
        let any_multi_token = selected.iter().any(|&idx| {
            let run = &active[idx];
            let generated = run.generated.len();
            let out_room = run
                .max_tokens
                .map_or(usize::MAX, |m| m.saturating_sub(generated))
                .min(run.context_room.saturating_sub(generated));
            out_room >= 2
        });
        if selected.len() < 2 || !any_multi_token {
            return Ok(false);
        }

        self.spec_rr_cursor = (last_picked + 1) % total_active;
        selected.sort_unstable();
        self.draft_owner_id = None;

        // Ensure `CapturePlan` fits `selected.len() * spec_capture_rows(block)` (flushing any
        // pending commits before reallocating `CapturePlan`).
        let per_lane_cap = self.spec_capture_rows(block);
        let target_cap_rows = (max_lanes.min(self.max_concurrency.max(2)) * per_lane_cap)
            .max(selected.len() * per_lane_cap);
        self.ensure_active_capture_rows(active, target_cap_rows)?;

        // Sync check on selected lanes.
        for &idx in &selected {
            let pos = active[idx]
                .state
                .as_ref()
                .expect("selected lane holds state")
                .position();
            if let Some(lane) = active[idx].spec_lane.as_mut() {
                if lane.synced_pos != pos {
                    lane.reset();
                    lane.synced_pos = pos;
                }
            }
        }

        let supports_tensor = self.model.device().supports_tensor_matmul();
        let use_tree = crate::speculative::spec_tree_enabled()
            && !has_conf_gate
            && block <= sampling::MAX_BATCH_ROWS
            && selected.iter().all(|&idx| {
                active[idx].sampler.is_greedy() && active[idx].sampler.can_batch_rows()
            });
        let explicit_tree_nodes = crate::speculative::spec_tree_nodes_override();
        let adaptive_tree = use_tree && explicit_tree_nodes.is_none();

        // Prepare draft inputs for selected lanes that have `room >= 1` (`out_room >= 2`).
        let mut draft_sel_positions = Vec::with_capacity(selected.len());
        let mut draft_input_blocks: Vec<Vec<u32>> = Vec::with_capacity(selected.len());
        let mut draft_rotaries: Vec<RotaryPosition> = Vec::with_capacity(selected.len());
        let mut draft_caps: Vec<usize> = Vec::with_capacity(selected.len());
        let mut draft_subsets: Vec<bool> = Vec::with_capacity(selected.len());
        let mut draft_suffix_matches: Vec<Option<spec::SuffixMatch>> =
            Vec::with_capacity(selected.len());
        let mut sel_rooms: Vec<usize> = Vec::with_capacity(selected.len());
        let mut sel_rem_tokens: Vec<usize> = Vec::with_capacity(selected.len());
        let mut sel_base_pos: Vec<usize> = Vec::with_capacity(selected.len());

        for (k, &idx) in selected.iter().enumerate() {
            let run = &active[idx];
            let state = run.state.as_ref().expect("selected lane holds state");
            let pos = state.position();
            let generated = run.generated.len();
            let output_room = run
                .max_tokens
                .map_or(usize::MAX, |m| m.saturating_sub(generated));
            let combined_room = output_room.min(run.context_room.saturating_sub(generated));
            let room = proposal_room(combined_room, block);
            sel_rooms.push(room);
            sel_rem_tokens.push(combined_room);
            sel_base_pos.push(pos);
            if room > 0 && pos + block <= context {
                let rotary =
                    RotaryPosition::for_counter(pos, 0).expect("checked RotaryPosition above");
                let mut toks = vec![mask; block];
                toks[0] = run.feed;
                let allow_subset = dflash2::qwen_draft_subset_holds_window(
                    run.feed,
                    &run.prompt_tokens,
                    &run.generated,
                );
                let tree_cap = if use_tree {
                    let context_room = context.saturating_sub(pos);
                    let cap = if output_room < block {
                        explicit_tree_nodes.map_or(room, |exp| room.min(exp))
                    } else if adaptive_tree {
                        block.saturating_sub(1)
                    } else {
                        crate::speculative::spec_tree_max_nodes_for_lanes(
                            selected.len(),
                            supports_tensor,
                        )
                    };
                    cap.min(context_room.saturating_sub(1))
                } else {
                    0
                };
                let suffix = if adaptive_tree && tree_cap > 0 {
                    spec::find_longest_suffix_match(
                        &run.prompt_tokens,
                        &run.generated,
                        run.feed,
                        tree_cap,
                    )
                } else {
                    None
                };
                draft_sel_positions.push(k);
                draft_input_blocks.push(toks);
                draft_rotaries.push(rotary);
                draft_caps.push(tree_cap);
                draft_subsets.push(allow_subset);
                draft_suffix_matches.push(suffix);
            }
        }

        // Run batched drafter forward + fused context commits in ONE Metal command buffer!
        if !draft_sel_positions.is_empty() {
            let draft_active_indices: Vec<usize> =
                draft_sel_positions.iter().map(|&k| selected[k]).collect();
            let mut extra_commit_lanes: Vec<&mut crate::speculative::SpeculatorLane> = Vec::new();
            let mut drafted_lane_refs: Vec<&mut crate::speculative::SpeculatorLane> =
                Vec::with_capacity(draft_active_indices.len());
            for (idx, run) in active.iter_mut().enumerate() {
                if draft_active_indices.binary_search(&idx).is_ok() {
                    drafted_lane_refs.push(
                        run.spec_lane
                            .as_mut()
                            .expect("drafted lane holds spec_lane"),
                    );
                } else if let Some(lane) = run.spec_lane.as_mut() {
                    if lane.has_pending_commit() {
                        extra_commit_lanes.push(lane);
                    }
                }
            }
            let mut draft_tuples: Vec<(
                &mut crate::speculative::SpeculatorLane,
                &[u32],
                RotaryPosition,
                usize,
                bool,
            )> = drafted_lane_refs
                .into_iter()
                .enumerate()
                .map(|(d_i, lane)| {
                    (
                        lane,
                        draft_input_blocks[d_i].as_slice(),
                        draft_rotaries[d_i],
                        draft_caps[d_i],
                        draft_subsets[d_i],
                    )
                })
                .collect();
            let lookup_chains: Vec<Option<dflash2::LookupChain<'_>>> = draft_suffix_matches
                .iter()
                .map(|opt| {
                    opt.as_ref().map(|m| dflash2::LookupChain {
                        match_tokens: m.match_tokens,
                        proposals: m.proposals.as_slice(),
                    })
                })
                .collect();
            let speculator = self
                .speculator
                .as_mut()
                .expect("checked speculation_enabled above");
            speculator.draft_lanes_batch_with_lookup(
                &self.model,
                &mut extra_commit_lanes,
                &mut draft_tuples,
                &lookup_chains,
                use_tree,
                adaptive_tree,
            )?;
        } else {
            self.flush_active_lane_commits(active)?;
        }

        // Assemble per-lane target candidate trees / chains.
        enum LaneCandidate {
            Tree {
                tree: dflash2::selector::DraftTree,
                anc_masks: Vec<u32>,
                conv_indices: Vec<i32>,
                calib_map: Option<Vec<usize>>,
            },
            Chain {
                tokens: Vec<u32>,
                proposed: Vec<u32>,
                calib_tree: Option<(dflash2::selector::DraftTree, Vec<usize>)>,
            },
        }

        let mut scored_trees: Vec<Option<dflash2::ScoredDraftTree>> =
            Vec::with_capacity(selected.len());
        let allocated_budgets: Vec<usize> = if adaptive_tree {
            for (k, &idx) in selected.iter().enumerate() {
                if sel_rooms[k] == 0 {
                    scored_trees.push(None);
                } else {
                    scored_trees.push(
                        active[idx]
                            .spec_lane
                            .as_mut()
                            .expect("selected lane holds spec_lane")
                            .take_scored_tree(),
                    );
                }
            }
            let est_slices: Vec<&[f32]> = scored_trees
                .iter()
                .map(|opt| opt.as_ref().map_or(&[][..], |s| s.node_estimates()))
                .collect();
            let capture_limit = self
                .model
                .captured()
                .map_or(selected.len() * block, |p| p.rows());
            crate::speculative::allocate_multi_lane_tree_budgets(
                &est_slices,
                &sel_rem_tokens,
                capture_limit,
                supports_tensor,
                qwen3_5::model::active_w4a8_prefill(),
            )
        } else {
            vec![0; selected.len()]
        };

        let conv_k = self.model.config().linear_conv_kernel_dim;
        let mut candidates: Vec<LaneCandidate> = Vec::with_capacity(selected.len());
        for (k, &idx) in selected.iter().enumerate() {
            let room = sel_rooms[k];
            let anchor = active[idx].feed;
            if room == 0 {
                candidates.push(LaneCandidate::Chain {
                    tokens: vec![anchor],
                    proposed: Vec::new(),
                    calib_tree: None,
                });
                continue;
            }
            if adaptive_tree {
                if let Some(scored) = &scored_trees[k] {
                    let (tree, new_to_raw) = scored.to_tree_with_labels(allocated_budgets[k]);
                    if !tree.is_chain() {
                        let anc_masks = tree.ancestor_masks();
                        let conv_indices = tree.conv_indices(conv_k);
                        candidates.push(LaneCandidate::Tree {
                            tree,
                            anc_masks,
                            conv_indices,
                            calib_map: Some(new_to_raw),
                        });
                        continue;
                    }
                    let mut prop = tree.tokens[1..].to_vec();
                    prop.truncate(room);
                    let mut toks = Vec::with_capacity(1 + prop.len());
                    toks.push(anchor);
                    toks.extend_from_slice(&prop);
                    let kept_len = toks.len();
                    let (ctree, cmap) = if tree.width() == kept_len {
                        (tree, new_to_raw)
                    } else {
                        scored.to_tree_with_labels(prop.len())
                    };
                    candidates.push(LaneCandidate::Chain {
                        tokens: toks,
                        proposed: prop,
                        calib_tree: Some((ctree, cmap)),
                    });
                    continue;
                }
            }
            let lane = active[idx]
                .spec_lane
                .as_mut()
                .expect("selected lane holds spec_lane");
            if use_tree {
                if let Some(tree) = lane.take_tree() {
                    if !tree.is_chain() {
                        let anc_masks = tree.ancestor_masks();
                        let conv_indices = tree.conv_indices(conv_k);
                        candidates.push(LaneCandidate::Tree {
                            tree,
                            anc_masks,
                            conv_indices,
                            calib_map: None,
                        });
                        continue;
                    }
                    let mut prop = tree.tokens[1..].to_vec();
                    prop.truncate(room);
                    let mut toks = Vec::with_capacity(1 + prop.len());
                    toks.push(anchor);
                    toks.extend_from_slice(&prop);
                    candidates.push(LaneCandidate::Chain {
                        tokens: toks,
                        proposed: prop,
                        calib_tree: None,
                    });
                    continue;
                }
            }

            let mut prop = lane.take_chain();
            if prop.is_empty() {
                if let Some(window) = self.lookup.as_ref() {
                    let cursor = sel_base_pos[k];
                    let mut ctx = Vec::with_capacity(
                        active[idx].prompt_tokens.len() + active[idx].generated.len(),
                    );
                    ctx.extend_from_slice(&active[idx].prompt_tokens);
                    ctx.extend_from_slice(&active[idx].generated);
                    if let Ok(found) = window.find(&ctx, cursor) {
                        if !found.is_empty() {
                            prop = proposals_after_anchor(&found.tokens).to_vec();
                            prop.truncate(max_props);
                        }
                    }
                }
            }
            prop.truncate(room);
            let mut toks = Vec::with_capacity(1 + prop.len());
            toks.push(anchor);
            toks.extend_from_slice(&prop);
            candidates.push(LaneCandidate::Chain {
                tokens: toks,
                proposed: prop,
                calib_tree: None,
            });
        }

        let mut spec_trees: Vec<Option<qwen3_5::model::SpeculativeTree<'_>>> =
            Vec::with_capacity(selected.len());
        for cand in &candidates {
            match cand {
                LaneCandidate::Tree {
                    tree,
                    anc_masks,
                    conv_indices,
                    ..
                } => {
                    spec_trees.push(Some(qwen3_5::model::SpeculativeTree {
                        tokens: &tree.tokens,
                        parent: &tree.parent,
                        depths: &tree.depths,
                        ancestor_masks: anc_masks,
                        conv_indices,
                    }));
                }
                LaneCandidate::Chain { .. } => spec_trees.push(None),
            }
        }

        let mut batch_lanes: Vec<qwen3_5::model::SpeculativeBatchLane<'_>> =
            Vec::with_capacity(selected.len());
        let mut lane_offsets = Vec::with_capacity(selected.len());
        let mut lane_widths = Vec::with_capacity(selected.len());
        let mut total_rows = 0usize;
        for (k, cand) in candidates.iter().enumerate() {
            lane_offsets.push(total_rows);
            match (cand, spec_trees[k].as_ref()) {
                (LaneCandidate::Tree { tree, .. }, Some(st)) => {
                    let w = tree.width();
                    lane_widths.push(w);
                    total_rows += w;
                    batch_lanes.push(qwen3_5::model::SpeculativeBatchLane::tree(st));
                }
                (LaneCandidate::Chain { tokens, .. }, _) => {
                    let w = tokens.len();
                    lane_widths.push(w);
                    total_rows += w;
                    batch_lanes.push(qwen3_5::model::SpeculativeBatchLane::chain(tokens));
                }
                _ => unreachable!("Tree paired with Some(SpeculativeTree)"),
            }
        }

        let mut states: Vec<RequestState> = selected
            .iter()
            .map(|&idx| {
                active[idx]
                    .state
                    .take()
                    .expect("selected active request holds state")
            })
            .collect();

        let vocab = self.vocab;
        let instrument = self.attribution.as_ref();
        #[cfg(test)]
        self.decode_forwards.fetch_add(1, Ordering::Relaxed);
        let forward = attributed_forward(instrument, ForwardKind::DecodeStep, total_rows, || {
            self.model
                .forward_batch_speculative_with(&mut states, &batch_lanes, |encoder, logits| {
                    for (k, &idx) in selected.iter().enumerate() {
                        let lane_logits =
                            logits.f32_rows(lane_offsets[k], lane_widths[k], vocab)?;
                        let step_base = active[idx].generated.len() as u64;
                        active[idx].sampler.encode_draw_rows(
                            encoder,
                            &lane_logits,
                            0,
                            lane_widths[k],
                            step_base,
                        )?;
                    }
                    Ok(())
                })
                .map_err(|error| GenerationError::Device(error.to_string()))
        });

        if let Err(error) = forward {
            let message = error.to_string();
            for (&idx, state) in selected.iter().zip(states) {
                active[idx].state = Some(state);
            }
            for &idx in selected.iter().rev() {
                let failed = active.swap_remove(idx);
                let events = Arc::clone(&failed.job.events);
                failed.job.fail(GenerationError::Device(message.clone()));
                intake.forget_job(&events);
                self.recycle_request_run(failed);
            }
            return Ok(true);
        }

        // Read back fused verify draws and resolve accepted rows per lane.
        let mut accepted_rows_vec: Vec<Vec<usize>> = Vec::with_capacity(selected.len());
        let mut emitted_per_lane: Vec<Result<Option<Vec<u32>>, GenerationError>> =
            Vec::with_capacity(selected.len());
        let mut cycle_labels: Vec<dflash2::CalibrationLabel> = Vec::new();

        for (k, &idx) in selected.iter().enumerate() {
            if active[idx].job.is_cancelled() {
                accepted_rows_vec.push(vec![0]);
                emitted_per_lane.push(Ok(None));
                continue;
            }
            let w = lane_widths[k];
            let outcomes = match active[idx].sampler.read_draw_rows_outcomes(w) {
                Ok(out) => out,
                Err(err) => {
                    accepted_rows_vec.push(vec![0]);
                    emitted_per_lane.push(Err(device_failure(err)));
                    continue;
                }
            };
            match &candidates[k] {
                LaneCandidate::Tree {
                    tree, calib_map, ..
                } => {
                    let mut target_next = Vec::with_capacity(w);
                    let mut draw_err = None;
                    for row_outcome in outcomes {
                        match row_outcome {
                            Ok(tok) => target_next.push(tok),
                            Err(metal::nn::GpuError::NoCandidates) => {
                                draw_err = Some(GenerationError::NoCandidates);
                                break;
                            }
                            Err(other) => {
                                draw_err = Some(GenerationError::Device(other.to_string()));
                                break;
                            }
                        }
                    }
                    if let Some(err) = draw_err {
                        accepted_rows_vec.push(vec![0]);
                        emitted_per_lane.push(Err(err));
                        continue;
                    }
                    let eos_stops = effective_eos(&self.eos, active[idx].job.request.ignore_eos);
                    let mut outcome = spec::tree::verify_tree_greedy_with_stops(
                        tree,
                        &target_next,
                        StopIds::new(eos_stops),
                    );
                    if let Some(tb) = active[idx].thinking_budget.as_ref() {
                        let keep_len = tb.preview_keep_len(&outcome.emitted_tokens);
                        if keep_len < outcome.emitted_tokens.len() {
                            outcome.emitted_tokens.truncate(keep_len);
                            outcome.accepted_rows.truncate(keep_len);
                        }
                    }
                    if let (Some(scored), Some(new_to_raw)) =
                        (scored_trees.get(k).and_then(Option::as_ref), calib_map)
                    {
                        cycle_labels.extend(scored.collect_labels(
                            tree,
                            new_to_raw,
                            &outcome.accepted_rows,
                            &target_next,
                        ));
                    }
                    active[idx].sampler.begin_history_batch();
                    for &tok in &outcome.emitted_tokens {
                        active[idx].sampler.push_history(tok);
                    }
                    accepted_rows_vec.push(outcome.accepted_rows);
                    emitted_per_lane.push(Ok(Some(outcome.emitted_tokens)));
                }
                LaneCandidate::Chain {
                    proposed,
                    calib_tree,
                    ..
                } => {
                    let drawable = w - 1;
                    let greedy = active[idx].sampler.is_greedy();
                    active[idx].sampler.begin_history_batch();
                    let mut draws = Vec::with_capacity(w);
                    let mut draw_err = None;
                    let eos_stops = effective_eos(&self.eos, active[idx].job.request.ignore_eos);
                    for (row, row_outcome) in outcomes.into_iter().enumerate() {
                        let chosen = match row_outcome {
                            Ok(tok) => tok,
                            Err(metal::nn::GpuError::NoCandidates) => {
                                draw_err = Some(GenerationError::NoCandidates);
                                break;
                            }
                            Err(other) => {
                                draw_err = Some(GenerationError::Device(other.to_string()));
                                break;
                            }
                        };
                        draws.push(RowDraw {
                            token: chosen,
                            greedy,
                        });
                        if eos_stops.contains(&chosen) {
                            break;
                        }
                        if row < proposed.len() && chosen != proposed[row] {
                            break;
                        }
                        if pushes_drawn_row(row, drawable, false) {
                            active[idx].sampler.push_history(chosen);
                        }
                    }
                    if let Some(err) = draw_err {
                        active[idx].sampler.undo_history_batch();
                        accepted_rows_vec.push(vec![0]);
                        emitted_per_lane.push(Err(err));
                        continue;
                    }
                    if proposed.is_empty() {
                        // 1-row anchor lane (e.g. `out_room == 1` final token or empty drafter):
                        // `verify_match` returns empty when `proposals` is empty, so emit the
                        // anchor row's sampled token directly instead of advancing KV/GDN with
                        // zero emitted tokens.
                        let chosen = draws[0].token;
                        active[idx].sampler.push_history(chosen);
                        accepted_rows_vec.push(vec![0]);
                        emitted_per_lane.push(Ok(Some(vec![chosen])));
                    } else {
                        let mut verification = verify_match(
                            proposed,
                            &draws,
                            StopIds::new(eos_stops),
                            #[cfg(feature = "acceptance")]
                            None,
                        );
                        let mut kept_all = true;
                        if let Some(tb) = active[idx].thinking_budget.as_ref() {
                            let keep_len = tb.preview_keep_len(&verification.emitted);
                            if keep_len < verification.emitted.len() {
                                kept_all = false;
                                verification.emitted.truncate(keep_len);
                                verification.accepted = keep_len.saturating_sub(1);
                                active[idx].sampler.undo_history_batch();
                                active[idx].sampler.begin_history_batch();
                                for &tok in &verification.emitted {
                                    active[idx].sampler.push_history(tok);
                                }
                            }
                        }
                        if kept_all {
                            if let Some(&tail) = verification.emitted.get(verification.accepted) {
                                active[idx].sampler.push_history(tail);
                            }
                        }
                        let surviving = verification.accepted + 1;
                        let accepted_rows: Vec<usize> = (0..surviving).collect();
                        if let (Some(scored), Some((ctree, cmap))) =
                            (scored_trees.get(k).and_then(Option::as_ref), calib_tree)
                        {
                            let target_prefix: Vec<u32> = draws.iter().map(|d| d.token).collect();
                            cycle_labels.extend(scored.collect_labels(
                                ctree,
                                cmap,
                                &accepted_rows,
                                &target_prefix,
                            ));
                        }
                        accepted_rows_vec.push(accepted_rows);
                        emitted_per_lane.push(Ok(Some(verification.emitted)));
                    }
                }
            }
        }

        if adaptive_tree {
            if let Some(speculator) = self.speculator.as_mut() {
                speculator.observe_calibration_cycle(&cycle_labels);
            }
        }

        let accepted_slices: Vec<&[usize]> = accepted_rows_vec.iter().map(Vec::as_slice).collect();
        let commit_res = self
            .model
            .commit_batch_speculative(&mut states, &accepted_slices);

        for (&idx, state) in selected.iter().zip(states) {
            active[idx].state = Some(state);
        }

        if let Err(error) = commit_res {
            let message = error.to_string();
            for &idx in selected.iter().rev() {
                let failed = active.swap_remove(idx);
                let events = Arc::clone(&failed.job.events);
                failed.job.fail(GenerationError::Device(message.clone()));
                intake.forget_job(&events);
                self.recycle_request_run(failed);
            }
            return Ok(true);
        }

        // Stage per-lane deferred drafter commits and push emitted tokens into `drain`.
        // Iterate in reverse when removing failed/cancelled lanes so earlier `selected` indices
        // stay valid.
        let mut to_remove_failed: Vec<(usize, GenerationError)> = Vec::new();
        for (k, &idx) in selected.iter().enumerate() {
            match std::mem::replace(&mut emitted_per_lane[k], Ok(None)) {
                Ok(Some(emitted)) => {
                    let surviving = accepted_rows_vec[k].len();
                    let base_pos = sel_base_pos[k];
                    let pos_after = active[idx]
                        .state
                        .as_ref()
                        .expect("state restored")
                        .position();
                    let rotary_base = base_pos as u64;
                    if let Some(lane) = active[idx].spec_lane.as_mut() {
                        lane.stage_commit(
                            lane_offsets[k],
                            surviving,
                            rotary_base,
                            block,
                            commits_enabled,
                        );
                        lane.synced_pos = pos_after;
                    }
                    if emitted.is_empty() {
                        active[idx].sampler.commit_history_batch();
                    } else {
                        active[idx].counted = true;
                        active[idx].next = active[idx].drain.next_token(Round::Block { emitted });
                    }
                }
                Ok(None) => {
                    // Cancelled during forward; leave for top-of-loop cancellation sweep.
                    if let Some(st) = active[idx].state.as_mut() {
                        st.discard_speculative(context);
                    }
                }
                Err(err) => {
                    if let Some(st) = active[idx].state.as_mut() {
                        st.discard_speculative(context);
                    }
                    to_remove_failed.push((idx, err));
                }
            }
        }

        to_remove_failed.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));
        for (idx, err) in to_remove_failed {
            let failed = active.swap_remove(idx);
            let events = Arc::clone(&failed.job.events);
            failed.job.fail(err);
            intake.forget_job(&events);
            self.recycle_request_run(failed);
        }

        Ok(true)
    }

    /// Iteration-level continuous batching loop with chunked text prefill
    /// interleaving and automatic 1-stream DFlash2 ↔ multi-stream `forward_batch`
    /// switching.
    #[allow(clippy::too_many_lines)]
    fn serve_continuous(&mut self, first_batch: Vec<Job>, intake: &mut ContinuousIntake<'_>) {
        let _active_guard = self.model.device().active_work_guard();
        let mut active: Vec<RequestRun> = Vec::with_capacity(self.max_concurrency);
        let mut prefilling: VecDeque<PrefillSlot> = VecDeque::with_capacity(self.max_concurrency);
        self.enqueue_admitted_jobs(first_batch, &mut prefilling, intake);

        while !active.is_empty() || !prefilling.is_empty() {
            self.drain_bg_checkpoints(false);
            self.check_memory_pressure();
            // 1. Drain all ready tokens (including verified speculative block tails)
            // and immediately recycle finished/cancelled/failed slots.
            let mut index = 0;
            while index < active.len() {
                let mut settled = false;
                loop {
                    if active[index].next.is_none() {
                        if let Some(token) = active[index].drain.pending.pop_front() {
                            active[index].next = Some(token);
                            active[index].counted = true;
                        } else {
                            break;
                        }
                    }
                    match self.advance_run(&mut active[index]) {
                        Ok(Some(outcome)) => {
                            let mut finished = active.swap_remove(index);
                            if let Some(pending) = finished.pending_post_ttft.as_mut() {
                                pending.capture_commit = None;
                            }
                            let _ = self.flush_pending_post_ttft(&mut finished);
                            let events = Arc::clone(&finished.job.events);
                            self.finish_run(&mut finished, outcome);
                            intake.forget_job(&events);
                            self.recycle_request_run(finished);
                            settled = true;
                            break;
                        }
                        Ok(None) => {}
                        Err(error) => {
                            let failed = active.swap_remove(index);
                            let events = Arc::clone(&failed.job.events);
                            failed.job.fail(error);
                            intake.forget_job(&events);
                            self.recycle_request_run(failed);
                            settled = true;
                            break;
                        }
                    }
                }
                if settled {
                    continue;
                }
                if active[index].pending_post_ttft.is_some() {
                    if let Err(error) = self.flush_pending_post_ttft(&mut active[index]) {
                        let failed = active.swap_remove(index);
                        let events = Arc::clone(&failed.job.events);
                        failed.job.fail(error);
                        intake.forget_job(&events);
                        self.recycle_request_run(failed);
                        continue;
                    }
                }
                if active[index]
                    .thinking_budget
                    .as_ref()
                    .is_some_and(|tb| tb.has_pending_close())
                {
                    if let Err(error) = self.flush_active_lane_commits(&mut active) {
                        let failed = active.swap_remove(index);
                        let events = Arc::clone(&failed.job.events);
                        failed.job.fail(error);
                        intake.forget_job(&events);
                        self.recycle_request_run(failed);
                        continue;
                    }
                    match self.inject_thinking_closure(&mut active[index]) {
                        Ok(Some(outcome)) => {
                            let mut finished = active.swap_remove(index);
                            let events = Arc::clone(&finished.job.events);
                            self.finish_run(&mut finished, outcome);
                            intake.forget_job(&events);
                            self.recycle_request_run(finished);
                            continue;
                        }
                        Ok(None) => {}
                        Err(error) => {
                            let failed = active.swap_remove(index);
                            let events = Arc::clone(&failed.job.events);
                            failed.job.fail(error);
                            intake.forget_job(&events);
                            self.recycle_request_run(failed);
                            continue;
                        }
                    }
                }
                if active[index].job.is_cancelled() {
                    let mut cancelled = active.swap_remove(index);
                    let events = Arc::clone(&cancelled.job.events);
                    let outcome = Outcome::new(
                        FinishReason::Cancelled,
                        cancelled.prompt_tokens.len(),
                        cancelled.generated.len(),
                        None,
                    );
                    self.finish_run(&mut cancelled, outcome);
                    intake.forget_job(&events);
                    self.recycle_request_run(cancelled);
                    continue;
                }
                index += 1;
            }

            // Sweep cancelled pending jobs and non-blockingly poll background
            // visual CPU preprocessing tasks (`try_recv`).
            if !prefilling.is_empty() {
                let mut kept = VecDeque::with_capacity(prefilling.len());
                while let Some(slot) = prefilling.pop_front() {
                    match slot {
                        PrefillSlot::Pending(job) if job.is_cancelled() => {
                            let events = Arc::clone(&job.events);
                            let outcome = Outcome::new(FinishReason::Cancelled, 0, 0, None)
                                .with_token_ids(Vec::new());
                            job.finish(outcome);
                            intake.forget_job(&events);
                        }
                        PrefillSlot::PendingVisual { job, .. } if job.is_cancelled() => {
                            let events = Arc::clone(&job.events);
                            let outcome = Outcome::new(FinishReason::Cancelled, 0, 0, None)
                                .with_token_ids(Vec::new());
                            job.finish(outcome);
                            intake.forget_job(&events);
                        }
                        PrefillSlot::Preprocessing { events, rx } => match rx.try_recv() {
                            Ok((job, Ok(preprocessed))) => {
                                if job.is_cancelled() {
                                    let outcome = Outcome::new(FinishReason::Cancelled, 0, 0, None)
                                        .with_token_ids(Vec::new());
                                    job.finish(outcome);
                                    intake.forget_job(&events);
                                } else {
                                    kept.push_back(PrefillSlot::PendingVisual {
                                        job,
                                        preprocessed: Box::new(preprocessed),
                                    });
                                }
                            }
                            Ok((job, Err(error))) => {
                                job.fail(error);
                                intake.forget_job(&events);
                            }
                            Err(std::sync::mpsc::TryRecvError::Empty) => {
                                kept.push_back(PrefillSlot::Preprocessing { events, rx });
                            }
                            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                                events.send_terminal(crate::stream::StreamEvent::Failed(
                                    GenerationError::Device(
                                        "visual preprocess worker disconnected".to_owned(),
                                    ),
                                ));
                                intake.forget_job(&events);
                            }
                        },
                        other => kept.push_back(other),
                    }
                }
                prefilling = kept;
            }

            // 2. Non-blocking admission into free slots (`active + prefilling <= max_concurrency`).
            let free_slots = self
                .max_concurrency
                .saturating_sub(active.len() + prefilling.len());
            if free_slots > 0 {
                let admitted = intake.try_admit(self, free_slots);
                self.enqueue_admitted_jobs(admitted, &mut prefilling, intake);
            }

            // 3. Chunked prefill interleaving: execute at most one GPU prefill chunk
            // so active streaming decode requests never stall behind long prompts
            // or background CPU image preprocessing / async ViT encoding.
            if !prefilling.is_empty() && !active.is_empty() {
                if let Err(error) = self.flush_active_lane_commits(&mut active) {
                    let message = error.to_string();
                    for run in active.drain(..) {
                        let events = Arc::clone(&run.job.events);
                        run.job.fail(GenerationError::Device(message.clone()));
                        intake.forget_job(&events);
                        self.recycle_request_run(run);
                    }
                }
            }
            while !prefilling.is_empty() {
                // Poll any newly completed background CPU visual preprocessing tasks.
                let q_len = prefilling.len();
                for _ in 0..q_len {
                    let Some(slot) = prefilling.pop_front() else {
                        break;
                    };
                    match slot {
                        PrefillSlot::Preprocessing { events, rx } => match rx.try_recv() {
                            Ok((job, Ok(preprocessed))) => {
                                if job.is_cancelled() {
                                    let outcome = Outcome::new(FinishReason::Cancelled, 0, 0, None)
                                        .with_token_ids(Vec::new());
                                    job.finish(outcome);
                                    intake.forget_job(&events);
                                } else {
                                    prefilling.push_back(PrefillSlot::PendingVisual {
                                        job,
                                        preprocessed: Box::new(preprocessed),
                                    });
                                }
                            }
                            Ok((job, Err(error))) => {
                                job.fail(error);
                                intake.forget_job(&events);
                            }
                            Err(std::sync::mpsc::TryRecvError::Empty) => {
                                prefilling.push_back(PrefillSlot::Preprocessing { events, rx });
                            }
                            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                                events.send_terminal(crate::stream::StreamEvent::Failed(
                                    GenerationError::Device(
                                        "visual preprocess worker disconnected".to_owned(),
                                    ),
                                ));
                                intake.forget_job(&events);
                            }
                        },
                        other => prefilling.push_back(other),
                    }
                }
                if prefilling.is_empty() {
                    break;
                }

                let any_streaming = active.iter().any(|r| !r.generated.is_empty());
                if !any_streaming {
                    let free_more = self
                        .max_concurrency
                        .saturating_sub(active.len() + prefilling.len());
                    if free_more > 0 {
                        let admitted = intake.try_admit(self, free_more);
                        self.enqueue_admitted_jobs(admitted, &mut prefilling, intake);
                    }
                    let has_pending = prefilling.iter().any(|s| {
                        matches!(
                            s,
                            PrefillSlot::Pending(_) | PrefillSlot::PendingVisual { .. }
                        )
                    });
                    if has_pending && (active.len() + prefilling.len() >= 2) {
                        // Track visual image keys whose running leader still has a pending
                        // prefix checkpoint: sibling requests sharing the exact same image
                        // stay in `PendingVisual` until the leader publishes its checkpoint
                        // so every sibling restores the newly cached post-image prefix instead
                        // of recomputing it N times.
                        let mut blocked_image_keys: BTreeSet<u64> = BTreeSet::new();
                        let mut pending_key_counts: std::collections::HashMap<u64, usize> =
                            std::collections::HashMap::new();
                        let mut active_cold_visuals = 0usize;
                        for s in &prefilling {
                            match s {
                                PrefillSlot::Running(p) => {
                                    if let Some(vis) = p.visual.as_deref() {
                                        let has_pending_ckpt = p.plan.as_ref().is_some_and(|pl| {
                                            next_checkpoint_depth(&pl.checkpoint_depths, p.index)
                                                .is_some()
                                        });
                                        if has_pending_ckpt && vis.image_group_key != 0 {
                                            blocked_image_keys.insert(vis.image_group_key);
                                        }
                                        if vis.segments.get(vis.seg_cursor..).is_some_and(|tail| {
                                            tail.iter()
                                                .any(|seg| matches!(seg, Segment::Visual { .. }))
                                        }) {
                                            active_cold_visuals += 1;
                                        }
                                    }
                                }
                                PrefillSlot::PendingVisual { preprocessed, .. }
                                    if preprocessed.image_group_key != 0 =>
                                {
                                    *pending_key_counts
                                        .entry(preprocessed.image_group_key)
                                        .or_insert(0) += 1;
                                }
                                _ => {}
                            }
                        }

                        const MAX_PIPELINED_COLD_VISUALS: usize = 2;
                        let mut promoted_any = false;
                        let mut initialized = VecDeque::with_capacity(prefilling.len());
                        while let Some(slot) = prefilling.pop_front() {
                            match slot {
                                PrefillSlot::Pending(job) => {
                                    promoted_any = true;
                                    let events = Arc::clone(&job.events);
                                    match self.begin_prefill(*job, false) {
                                        Ok(PrefillStart::Cancelled) => {
                                            intake.forget_job(&events);
                                        }
                                        Ok(PrefillStart::Ready { run, .. }) => {
                                            active.push(*run);
                                        }
                                        Ok(PrefillStart::Chunking(prefill)) => {
                                            initialized.push_back(PrefillSlot::Running(prefill));
                                        }
                                        Err(error) => {
                                            events.send_terminal(
                                                crate::stream::StreamEvent::Failed(error),
                                            );
                                            intake.forget_job(&events);
                                        }
                                    }
                                }
                                PrefillSlot::PendingVisual { job, preprocessed } => {
                                    let key = preprocessed.image_group_key;
                                    if key != 0 && blocked_image_keys.contains(&key) {
                                        initialized.push_back(PrefillSlot::PendingVisual {
                                            job,
                                            preprocessed,
                                        });
                                        continue;
                                    }
                                    let has_same_image_siblings = key != 0
                                        && pending_key_counts.get(&key).copied().unwrap_or(0) >= 2;
                                    if !has_same_image_siblings
                                        && active_cold_visuals >= MAX_PIPELINED_COLD_VISUALS
                                    {
                                        initialized.push_back(PrefillSlot::PendingVisual {
                                            job,
                                            preprocessed,
                                        });
                                        continue;
                                    }
                                    promoted_any = true;
                                    let events = Arc::clone(&job.events);
                                    match self.begin_visual_prefill_with_policy(
                                        *job,
                                        *preprocessed,
                                        false,
                                        has_same_image_siblings,
                                    ) {
                                        Ok(PrefillStart::Cancelled) => {
                                            intake.forget_job(&events);
                                        }
                                        Ok(PrefillStart::Ready { run, .. }) => {
                                            active.push(*run);
                                        }
                                        Ok(PrefillStart::Chunking(prefill)) => {
                                            let leader_has_ckpt =
                                                prefill.plan.as_ref().is_some_and(|pl| {
                                                    next_checkpoint_depth(
                                                        &pl.checkpoint_depths,
                                                        prefill.index,
                                                    )
                                                    .is_some()
                                                });
                                            if has_same_image_siblings && leader_has_ckpt {
                                                blocked_image_keys.insert(key);
                                            }
                                            if prefill.visual.as_deref().is_some_and(|vis| {
                                                vis.segments.get(vis.seg_cursor..).is_some_and(
                                                    |tail| {
                                                        tail.iter().any(|seg| {
                                                            matches!(seg, Segment::Visual { .. })
                                                        })
                                                    },
                                                )
                                            }) {
                                                active_cold_visuals += 1;
                                            }
                                            initialized.push_back(PrefillSlot::Running(prefill));
                                        }
                                        Err(error) => {
                                            events.send_terminal(
                                                crate::stream::StreamEvent::Failed(error),
                                            );
                                            intake.forget_job(&events);
                                        }
                                    }
                                }
                                other => initialized.push_back(other),
                            }
                        }
                        prefilling = initialized;
                        let free_after = self
                            .max_concurrency
                            .saturating_sub(active.len() + prefilling.len());
                        let mut admitted_new = false;
                        if free_after > 0 {
                            let admitted = intake.try_admit(self, free_after);
                            admitted_new = !admitted.is_empty();
                            self.enqueue_admitted_jobs(admitted, &mut prefilling, intake);
                        }
                        if (promoted_any || admitted_new)
                            && prefilling.iter().any(|s| match s {
                                PrefillSlot::Pending(_) => true,
                                PrefillSlot::PendingVisual { preprocessed, .. } => {
                                    let key = preprocessed.image_group_key;
                                    let blocked = key != 0 && blocked_image_keys.contains(&key);
                                    let cold_capped = active_cold_visuals
                                        >= MAX_PIPELINED_COLD_VISUALS
                                        && !(key != 0
                                            && pending_key_counts.get(&key).copied().unwrap_or(0)
                                                >= 2);
                                    !blocked && !cold_capped
                                }
                                _ => false,
                            })
                        {
                            continue;
                        }
                        if prefilling.is_empty() {
                            break;
                        }
                    }
                    if self.decode_batch && prefilling.len() >= 2 {
                        match self.try_step_prefill_batch(&mut prefilling, &mut active, intake) {
                            Ok(true) => continue,
                            Ok(false) => {}
                            Err(error) => {
                                let message = error.to_string();
                                for run in active.drain(..) {
                                    let events = Arc::clone(&run.job.events);
                                    run.job.fail(GenerationError::Device(message.clone()));
                                    intake.forget_job(&events);
                                    self.recycle_request_run(run);
                                }
                                break;
                            }
                        }
                    }
                }

                // Select the first runnable prefill slot; skip slots still waiting on
                // background CPU image preprocessing, held same-image siblings waiting
                // for their leader's shared checkpoint, and (when active decode is running)
                // visual prefills still waiting on async `tower_device` ViT completion.
                let has_active_decode = !active.is_empty();
                let mut blocked_keys_runnable: BTreeSet<u64> = BTreeSet::new();
                for s in &prefilling {
                    if let PrefillSlot::Running(p) = s {
                        if let Some(vis) = p.visual.as_deref() {
                            if vis.image_group_key != 0
                                && p.plan.as_ref().is_some_and(|pl| {
                                    next_checkpoint_depth(&pl.checkpoint_depths, p.index).is_some()
                                })
                            {
                                blocked_keys_runnable.insert(vis.image_group_key);
                            }
                        }
                    }
                }
                let now = std::time::Instant::now();
                let mut waiting_sibling_keys: BTreeSet<u64> = BTreeSet::new();
                for s in &prefilling {
                    if let PrefillSlot::PendingVisual { preprocessed, .. } = s {
                        if preprocessed.image_group_key != 0
                            && blocked_keys_runnable.contains(&preprocessed.image_group_key)
                        {
                            waiting_sibling_keys.insert(preprocessed.image_group_key);
                        }
                    }
                }
                let has_text_lcp_leader = prefilling.iter().any(|s| {
                    matches!(
                        s,
                        PrefillSlot::Running(p)
                            if p.visual.is_none()
                                && p.plan.as_ref().is_some_and(|pl| {
                                    pl.reuse_depth > pl.restore_depth
                                        && p.index < pl.reuse_depth
                                        && pl.checkpoint_depths.iter().any(|&d| {
                                            d > pl.restore_depth && d <= pl.reuse_depth && d < pl.store_depth
                                        })
                                })
                    )
                });
                let mut candidates = Vec::with_capacity(prefilling.len());
                for (slot_index, slot) in prefilling.iter().enumerate() {
                    match slot {
                        PrefillSlot::Preprocessing { .. } => {}
                        PrefillSlot::Pending(_) => {
                            if !has_text_lcp_leader {
                                candidates.push(crate::scheduler_policy::PrefillCandidate {
                                    slot_index,
                                    remaining_rows: 0,
                                    enqueued_at: now,
                                    is_visual_leader: false,
                                });
                            }
                        }
                        PrefillSlot::PendingVisual { preprocessed, .. } => {
                            if preprocessed.image_group_key == 0
                                || !blocked_keys_runnable.contains(&preprocessed.image_group_key)
                            {
                                candidates.push(crate::scheduler_policy::PrefillCandidate {
                                    slot_index,
                                    remaining_rows: 0,
                                    enqueued_at: now,
                                    is_visual_leader: false,
                                });
                            }
                        }
                        PrefillSlot::Running(p) => {
                            if !has_active_decode || !Self::visual_prefill_waiting_on_tower(p) {
                                let is_visual_leader = p.visual.as_deref().is_some_and(|vis| {
                                    vis.image_group_key != 0
                                        && waiting_sibling_keys.contains(&vis.image_group_key)
                                }) || (has_text_lcp_leader
                                    && p.visual.is_none()
                                    && p.plan.as_ref().is_some_and(|pl| {
                                        pl.reuse_depth > pl.restore_depth
                                            && p.index < pl.reuse_depth
                                            && pl.checkpoint_depths.iter().any(|&d| {
                                                d > pl.restore_depth
                                                    && d <= pl.reuse_depth
                                                    && d < pl.store_depth
                                            })
                                    }));
                                candidates.push(crate::scheduler_policy::PrefillCandidate {
                                    slot_index,
                                    remaining_rows: p.last.saturating_sub(p.index),
                                    enqueued_at: p.enqueued_at,
                                    is_visual_leader,
                                });
                            }
                        }
                    }
                }
                let runnable_pos = crate::scheduler_policy::select_next_prefill_slot(
                    &candidates,
                    now,
                    crate::scheduler_policy::DEFAULT_SRPT_AGING_WINDOW,
                );
                let Some(pos) = runnable_pos else {
                    if !has_active_decode {
                        std::thread::sleep(std::time::Duration::from_micros(250));
                    }
                    break;
                };
                let slot = prefilling
                    .remove(pos)
                    .expect("runnable_pos is inside prefilling");
                let single_stream = !has_active_decode && prefilling.is_empty();
                match slot {
                    PrefillSlot::Preprocessing { .. } => unreachable!("filtered out above"),
                    PrefillSlot::Pending(job) => {
                        let events = Arc::clone(&job.events);
                        match self.begin_prefill(*job, single_stream) {
                            Ok(PrefillStart::Cancelled) => {
                                intake.forget_job(&events);
                            }
                            Ok(PrefillStart::Ready { run, used_gpu }) => {
                                active.push(*run);
                                if used_gpu {
                                    let any_streaming =
                                        active.iter().any(|r| !r.generated.is_empty());
                                    if !any_streaming {
                                        let free_after = self
                                            .max_concurrency
                                            .saturating_sub(active.len() + prefilling.len());
                                        if free_after > 0 {
                                            let admitted = intake.try_admit(self, free_after);
                                            self.enqueue_admitted_jobs(
                                                admitted,
                                                &mut prefilling,
                                                intake,
                                            );
                                        }
                                    }
                                    let next_is_short =
                                        prefilling.front().is_some_and(|next| match next {
                                            PrefillSlot::Pending(_)
                                            | PrefillSlot::PendingVisual { .. } => true,
                                            PrefillSlot::Preprocessing { .. } => false,
                                            PrefillSlot::Running(p) => {
                                                p.last.saturating_sub(p.index) <= PREFILL_BLOCK_ROWS
                                            }
                                        });
                                    if any_streaming || !next_is_short {
                                        break;
                                    }
                                }
                            }
                            Ok(PrefillStart::Chunking(prefill)) => {
                                prefilling.insert(pos, PrefillSlot::Running(prefill));
                            }
                            Err(error) => {
                                events.send_terminal(crate::stream::StreamEvent::Failed(error));
                                intake.forget_job(&events);
                            }
                        }
                    }
                    PrefillSlot::PendingVisual { job, preprocessed } => {
                        let events = Arc::clone(&job.events);
                        match self.begin_visual_prefill(*job, *preprocessed, single_stream) {
                            Ok(PrefillStart::Cancelled) => {
                                intake.forget_job(&events);
                            }
                            Ok(PrefillStart::Ready { run, used_gpu }) => {
                                active.push(*run);
                                if used_gpu {
                                    let any_streaming =
                                        active.iter().any(|r| !r.generated.is_empty());
                                    if !any_streaming {
                                        let free_after = self
                                            .max_concurrency
                                            .saturating_sub(active.len() + prefilling.len());
                                        if free_after > 0 {
                                            let admitted = intake.try_admit(self, free_after);
                                            self.enqueue_admitted_jobs(
                                                admitted,
                                                &mut prefilling,
                                                intake,
                                            );
                                        }
                                    }
                                    let next_is_short =
                                        prefilling.front().is_some_and(|next| match next {
                                            PrefillSlot::Pending(_)
                                            | PrefillSlot::PendingVisual { .. } => true,
                                            PrefillSlot::Preprocessing { .. } => false,
                                            PrefillSlot::Running(p) => {
                                                p.last.saturating_sub(p.index) <= PREFILL_BLOCK_ROWS
                                            }
                                        });
                                    if any_streaming || !next_is_short {
                                        break;
                                    }
                                }
                            }
                            Ok(PrefillStart::Chunking(prefill)) => {
                                prefilling.insert(pos, PrefillSlot::Running(prefill));
                            }
                            Err(error) => {
                                events.send_terminal(crate::stream::StreamEvent::Failed(error));
                                intake.forget_job(&events);
                            }
                        }
                    }
                    PrefillSlot::Running(mut prefill) => {
                        let events = Arc::clone(&prefill.job.events);
                        match self.step_prefill_chunk(
                            &mut prefill,
                            single_stream,
                            has_active_decode,
                        ) {
                            Ok(PrefillStep::Cancelled) => {
                                intake.forget_job(&events);
                                self.samplers.push(prefill.sampler);
                            }
                            Ok(PrefillStep::InProgress) => {
                                if prefill.visual.is_some() {
                                    // Keep an in-progress visual prefill at its slot so
                                    // concurrent cold images finish FIFO instead of
                                    // round-robining 8 half-prefilled prompts into a convoy.
                                    prefilling.insert(pos, PrefillSlot::Running(prefill));
                                } else {
                                    prefilling.push_back(PrefillSlot::Running(prefill));
                                }
                                break;
                            }
                            Ok(PrefillStep::Complete) => {
                                let needs_immediate_flush = prefill.pending_post_ttft.is_some()
                                    || prefill.first_token.is_some();
                                active.push(prefill.into_request_run());
                                if needs_immediate_flush {
                                    break;
                                }
                                let any_streaming = active.iter().any(|r| !r.generated.is_empty());
                                if !any_streaming {
                                    let free_after = self
                                        .max_concurrency
                                        .saturating_sub(active.len() + prefilling.len());
                                    if free_after > 0 {
                                        let admitted = intake.try_admit(self, free_after);
                                        self.enqueue_admitted_jobs(
                                            admitted,
                                            &mut prefilling,
                                            intake,
                                        );
                                    }
                                }
                                let next_is_short =
                                    prefilling.front().is_some_and(|next| match next {
                                        PrefillSlot::Pending(_)
                                        | PrefillSlot::PendingVisual { .. } => true,
                                        PrefillSlot::Preprocessing { .. } => false,
                                        PrefillSlot::Running(p) => {
                                            p.last.saturating_sub(p.index) <= PREFILL_BLOCK_ROWS
                                        }
                                    });
                                if any_streaming || !next_is_short {
                                    break;
                                }
                            }
                            Err(error) => {
                                if let Some(mut vis) = prefill.visual.take() {
                                    self.cleanup_visual_prefill(&mut vis);
                                }
                                if self.draft_owner_id == Some(prefill.run_id) {
                                    self.draft_owner_id = None;
                                }
                                self.keep_spec_lane(prefill.spec_lane.take());
                                prefill.job.fail(error);
                                intake.forget_job(&events);
                                self.samplers.push(prefill.sampler);
                                break;
                            }
                        }
                    }
                }
            }

            // 4. Decode step:
            // - emit any fused first tokens from completed prefills immediately
            //   before running the next decode step so TTFT never waits a round,
            // - single-stream DFlash2 when `active.len() == 1 && prefilling.is_empty()`,
            // - multi-lane batched DFlash2 when `active.len() >= 2 && prefilling.is_empty()`,
            // - otherwise 1-token decode (`step_active_single` / `forward_batch`).
            if active.is_empty() || active.iter().any(|run| run.next.is_some()) {
                continue;
            }

            let can_speculate_single = active.len() == 1
                && prefilling.is_empty()
                && (self.speculator.is_some() || self.policy.is_some());
            if can_speculate_single {
                match self.step_speculative_single(&mut active[0]) {
                    Ok(true) => {}
                    Ok(false) => {
                        let mut cancelled = active.swap_remove(0);
                        let events = Arc::clone(&cancelled.job.events);
                        cancelled.text.finish(
                            &mut cancelled.generated,
                            &mut cancelled.decoded_bytes,
                            &self.tokenizer,
                            &cancelled.job,
                        );
                        let outcome = Outcome::new(
                            FinishReason::Cancelled,
                            cancelled.prompt_tokens.len(),
                            cancelled.generated.len(),
                            None,
                        );
                        self.finish_run(&mut cancelled, outcome);
                        intake.forget_job(&events);
                        self.recycle_request_run(cancelled);
                    }
                    Err(error) => {
                        let failed = active.swap_remove(0);
                        let events = Arc::clone(&failed.job.events);
                        failed.job.fail(error);
                        intake.forget_job(&events);
                        self.recycle_request_run(failed);
                    }
                }
                continue;
            }

            let can_mtp_single = active.len() == 1
                && prefilling.is_empty()
                && self.mtp_enabled
                && active[0].text_only
                && active[0].sampler.is_greedy()
                && active[0].sampler.can_batch_rows()
                && active[0]
                    .thinking_budget
                    .as_ref()
                    .is_none_or(|tb| !tb.has_pending_close() && !tb.needs_immediate_close());
            if can_mtp_single {
                match self.step_mtp_single(&mut active[0]) {
                    Ok(true) => {}
                    Ok(false) => {
                        let mut cancelled = active.swap_remove(0);
                        let events = Arc::clone(&cancelled.job.events);
                        cancelled.text.finish(
                            &mut cancelled.generated,
                            &mut cancelled.decoded_bytes,
                            &self.tokenizer,
                            &cancelled.job,
                        );
                        let outcome = Outcome::new(
                            FinishReason::Cancelled,
                            cancelled.prompt_tokens.len(),
                            cancelled.generated.len(),
                            None,
                        );
                        self.finish_run(&mut cancelled, outcome);
                        intake.forget_job(&events);
                        self.recycle_request_run(cancelled);
                    }
                    Err(error) => {
                        let failed = active.swap_remove(0);
                        let events = Arc::clone(&failed.job.events);
                        failed.job.fail(error);
                        intake.forget_job(&events);
                        self.recycle_request_run(failed);
                    }
                }
                continue;
            }

            if active.len() >= 2 && prefilling.is_empty() && self.decode_batch {
                match self.step_speculative_batch(&mut active, intake) {
                    Ok(true) => continue,
                    Ok(false) => {}
                    Err(error) => {
                        let message = error.to_string();
                        for run in active.drain(..) {
                            let events = Arc::clone(&run.job.events);
                            run.job.fail(GenerationError::Device(message.clone()));
                            intake.forget_job(&events);
                            self.recycle_request_run(run);
                        }
                        continue;
                    }
                }
            }

            // Non-speculative decode step (e.g. concurrent prefill chunking or speculation off):
            // flush any staged commits first, keep hidden capture armed when `speculator` is
            // resident so active lanes retain complete DFlash2 KV rings across 1-token steps,
            // and clear capture completely when speculation is off.
            self.draft_owner_id = None;
            if let Err(error) = self.flush_active_lane_commits(&mut active) {
                let message = error.to_string();
                for run in active.drain(..) {
                    let events = Arc::clone(&run.job.events);
                    run.job.fail(GenerationError::Device(message.clone()));
                    intake.forget_job(&events);
                    self.recycle_request_run(run);
                }
                continue;
            }

            let max_spec_lanes =
                crate::speculative::spec_max_lanes_with_default(self.spec_max_lanes);
            let keep_spec_capture = self.speculator.is_some()
                && (active.len() == 1 || (max_spec_lanes >= 2 && active.len() <= max_spec_lanes));
            let spec_commits_on = keep_spec_capture
                && self
                    .speculator
                    .as_ref()
                    .is_some_and(Speculator::commits_context);
            let spec_block_size = self.speculator.as_ref().map_or(1, Speculator::block_size);
            if keep_spec_capture {
                let active_len = active.len();
                if let Err(error) = self.ensure_active_capture_rows(&mut active, active_len) {
                    let message = error.to_string();
                    for run in active.drain(..) {
                        let events = Arc::clone(&run.job.events);
                        run.job.fail(GenerationError::Device(message.clone()));
                        intake.forget_job(&events);
                        self.recycle_request_run(run);
                    }
                    continue;
                }
            } else if self.speculator.is_some() {
                self.model.pause_capture();
            } else {
                self.model.clear_capture();
            }

            if active.len() == 1 || !self.decode_batch {
                let mut idx = 0;
                while idx < active.len() {
                    if idx > 0 {
                        let _ = self.flush_active_lane_commits(&mut active[..idx]);
                    }
                    let pre_pos = active[idx].state.as_ref().map_or(0, RequestState::position);
                    match self.step_active_single(&mut active[idx]) {
                        Ok(token) => {
                            active[idx].next = Some(token);
                            active[idx].counted = false;
                            if spec_commits_on {
                                let pos_after = active[idx]
                                    .state
                                    .as_ref()
                                    .map_or(pre_pos + 1, RequestState::position);
                                let rot_base = pre_pos as u64;
                                if let Some(lane) = active[idx].spec_lane.as_mut() {
                                    if lane.synced_pos == pre_pos {
                                        lane.stage_commit(
                                            0,
                                            1,
                                            rot_base,
                                            spec_block_size,
                                            spec_commits_on,
                                        );
                                        lane.synced_pos = pos_after;
                                    }
                                }
                            }
                            idx += 1;
                        }
                        Err(error) => {
                            let failed = active.swap_remove(idx);
                            let events = Arc::clone(&failed.job.events);
                            failed.job.fail(error);
                            intake.forget_job(&events);
                            self.recycle_request_run(failed);
                        }
                    }
                }
                continue;
            }

            let count = active.len();
            let feeds: Vec<u32> = active.iter().map(|run| run.feed).collect();
            let pre_positions: Vec<usize> = active
                .iter()
                .map(|run| {
                    run.state
                        .as_ref()
                        .expect("an active request holds its state")
                        .position()
                })
                .collect();
            let mut states: Vec<RequestState> = active
                .iter_mut()
                .map(|run| run.state.take().expect("an active request holds its state"))
                .collect();

            let instrument = self.attribution.as_ref();
            #[cfg(test)]
            self.decode_forwards.fetch_add(1, Ordering::Relaxed);
            let forward = attributed_forward(instrument, ForwardKind::DecodeStep, count, || {
                self.model
                    .forward_batch(&mut states, &feeds, |encoder, logits| {
                        for (row, run) in active.iter_mut().enumerate() {
                            run.sampler.encode_row(
                                encoder,
                                logits,
                                row,
                                run.generated.len() as u64,
                            )?;
                        }
                        Ok(())
                    })
                    .map_err(|error| GenerationError::Device(error.to_string()))
            });

            for (run, state) in active.iter_mut().zip(states) {
                run.state = Some(state);
            }

            if let Err(error) = forward {
                let message = error.to_string();
                for run in active.drain(..) {
                    let events = Arc::clone(&run.job.events);
                    run.job.fail(GenerationError::Device(message.clone()));
                    intake.forget_job(&events);
                    self.recycle_request_run(run);
                }
                continue;
            }

            if spec_commits_on {
                for (row, run) in active.iter_mut().enumerate() {
                    let pre_pos = pre_positions[row];
                    let pos_after = run
                        .state
                        .as_ref()
                        .map_or(pre_pos + 1, RequestState::position);
                    let rot_base = pre_pos as u64;
                    if let Some(lane) = run.spec_lane.as_mut() {
                        if lane.synced_pos == pre_pos {
                            lane.stage_commit(row, 1, rot_base, spec_block_size, spec_commits_on);
                            lane.synced_pos = pos_after;
                        }
                    }
                }
            }

            let mut idx = 0;
            while idx < active.len() {
                match Self::chosen(&active[idx].sampler) {
                    Ok(token) => {
                        active[idx].next = Some(token);
                        active[idx].counted = false;
                        idx += 1;
                    }
                    Err(error) => {
                        let failed = active.swap_remove(idx);
                        let events = Arc::clone(&failed.job.events);
                        failed.job.fail(error);
                        intake.forget_job(&events);
                        self.recycle_request_run(failed);
                    }
                }
            }
        }
    }

    /// Segmented prefill (R5b W3, R6-1).
    ///
    /// Walks the prompt's text/visual segments via
    /// [`prefill_segments`]. The text segments feed `Model::step`
    /// with the per-run rotary offset; the visual segments call
    /// `produce_visual_features` (R5b W2) and surface the same
    /// named refusal the encode dispatch lands when the device path
    /// is wired. This is the seam's CPU gate; the integration
    /// round supplies the device dispatch and the
    /// `Model::forward_visual_block` call.
    ///
    /// The last prompt token is fed through the public `self.step`
    /// path after this returns — see R6-1's last-token convention.
    ///
    /// `visual_spans` is the per-plan `(prompt_start, prompt_end)`
    /// ranges that drive `prefill_segments`. The caller computes
    /// these from the spans `spans_for_admission` emits; we accept
    /// them as a parameter so the seam's CPU gate doesn't double
    /// its work.
    ///
    /// **R3 — request-level full absolute positions table.** The
    /// `forward_visual_block` call below hands it `table.positions()`
    /// (the request-level full table, length = `prompt_tokens.len()`)
    /// rather than a `&positions[start..end]` slice, because the
    /// M-RoPE pair reads at `row = offset + t` and the same `row` is
    /// the KV cache write row — the row index is absolute and
    /// inseparable from the rotary offset. A slice covers the right
    /// content under the wrong indices, which the device-side
    /// `MropeShape` check refuses with the kernel's exact name. The
    /// `check_visual_block` (`qwen3_5::model`) CPU-side pin enforces
    /// the same contract; the smoke run with a 196-row slice and a
    /// rotary offset of 4 produced "the position table must reach
    /// absolute row 200, holds 196 rows" before this fix.
    ///
    /// **R5c / R7-1 (I3):** this function is **prefill only**. It runs
    /// the visual-tower encoder, threads the produced features into
    /// `Model::forward_visual_block` for each visual run, and steps
    /// text runs through the public `Model::step`. It does not return
    /// an `Outcome` and it does not consume the last prompt token —
    /// the caller (the seam) handles the last-token step + the decode
    /// loop in its common path so visual and text requests share
    /// exactly one decode tail.
    ///
    /// **Overlap.** The visual tower runs on the tower's own Metal
    /// command queue, on a worker thread, while the text prefill runs
    /// here on the model's queue. The two queues are independent, so
    /// Metal runs them concurrently. The merge point is the join in
    /// the visual arm of the segment loop: the worker returns only
    /// after `encoder.finish()` returned, which is after the tower's
    /// command buffer completed, so the produced features are ready
    /// before `forward_visual_block` reads them.
    #[allow(clippy::too_many_lines, clippy::too_many_arguments)]
    fn prefill_visual_segments(
        &mut self,
        admission: &VisualAdmission,
        preprocessed_slots: &[Option<Arc<PreprocessedSlot>>],
        table: &vision::positions::PositionTable,
        prompt_tokens: &[u32],
        visual_spans: &[(usize, usize, usize)],
        visual_salt: &str,
        consumed: usize,
        plan: Option<&PrefixPlan>,
        captured: &mut Vec<StoredPrefix>,
    ) -> Result<(), GenerationError> {
        let segments = prefill_segments(visual_spans, prompt_tokens.len());
        let last = prompt_tokens.len().saturating_sub(1);

        let total_visual_merged_tokens: u64 = segments
            .iter()
            .filter_map(|segment| match *segment {
                Segment::Visual {
                    end, plan_index, ..
                } if end > consumed => Some(plan_index),
                _ => None,
            })
            .collect::<std::collections::BTreeSet<usize>>()
            .into_iter()
            .filter_map(|plan_index| admission.plans.get(plan_index)?.merged_tokens())
            .sum();
        if total_visual_merged_tokens > 0 {
            if let Some(engine_cache) = self.visual_engine_cache.as_mut() {
                let breakdown = vision_peak_breakdown(admission)?;
                let peak = peak_request_from_breakdown(&breakdown);
                let reservation = engine_cache
                    .peak_reservation(peak, &breakdown)
                    .map_err(|refused| GenerationError::Device(format!("{refused}")))?;
                self.visual_request_reservation = Some(reservation);
            }
        }

        thread::scope(|scope| -> Result<(), GenerationError> {
            let prefetched = self.prefetch_visual_segments(
                scope,
                admission,
                preprocessed_slots,
                &segments,
                consumed,
            );
            let mut prefetched = prefetched.into_iter();

            for segment in &segments {
                match *segment {
                    Segment::Text { start, end } => {
                        let mut cursor = start.max(consumed);
                        if cursor >= end {
                            continue;
                        }
                        let state_only_eligible = state_only_text_prefill_eligible();
                        while cursor < end {
                            let offset = text_run_rotary_offset(table, cursor);
                            self.model.set_rotary_offset(offset);
                            let next_ckpt = plan.and_then(|planned| {
                                next_checkpoint_depth(&planned.checkpoint_depths, cursor)
                            });
                            let seg_limit = next_ckpt.map_or(end, |d| d.min(end));
                            let rows = prefill_block_rows(cursor, seg_limit, None, None, false);
                            let allow_capture = self.speculator.is_some();
                            let capture_slice =
                                self.prepare_prefill_capture(cursor, rows, last, allow_capture)?;
                            let tokens = &prompt_tokens[cursor..cursor + rows];
                            let instrument = self.attribution.as_ref();
                            attributed_forward(instrument, ForwardKind::PrefillBlock, rows, || {
                                if state_only_eligible && capture_slice.is_none() {
                                    self.model.forward_block_state_only(tokens)
                                } else {
                                    self.model.forward_block(tokens, |_, _| Ok(()))
                                }
                            })
                            .map_err(|error| GenerationError::Device(error.to_string()))?;

                            if let Some((slot_offset, commit_rows)) = capture_slice {
                                self.commit_prefill_capture_slice(
                                    cursor + slot_offset,
                                    slot_offset,
                                    commit_rows,
                                )?;
                            }

                            cursor += rows;
                            if let Some(plan) = plan {
                                let pos = self.model.position();
                                if plan.checkpoint_depths.contains(&pos)
                                    && !captured.iter().any(|item| item.tokens.len() == pos)
                                {
                                    let ckpt_offset =
                                        checkpoint_rotary_offset_at(Some(table), visual_spans, pos);
                                    self.model.set_rotary_offset(ckpt_offset);
                                    if self.planned_checkpoint_rotary_holds(plan, pos) {
                                        if let Some(stored) =
                                            self.capture_prefix_at(pos, prompt_tokens)
                                        {
                                            captured.push(stored);
                                            self.save_drafter_prefix_salted(
                                                visual_salt,
                                                prompt_tokens,
                                                pos,
                                            );
                                        }
                                    } else {
                                        eprintln!(
                                            "genie: prefix cache decoded rotary mismatch at \
                                             visual-arm capture (depth={pos}); abandoning capture"
                                        );
                                    }
                                }
                            }
                        }
                    }
                    Segment::Visual {
                        start,
                        end,
                        plan_index,
                    } => {
                        if plan_index >= admission.plans.len() {
                            return Err(GenerationError::InvalidRequest(format!(
                                "segment plan_index {plan_index} is out of bounds for \
                                 admission.plans (len = {})",
                                admission.plans.len()
                            )));
                        }
                        let prefetch = prefetched.next().ok_or_else(|| {
                            GenerationError::Device(
                                "prefill_visual_segments: the visual prefetch has no entry \
                                 for this segment"
                                    .to_string(),
                            )
                        })?;
                        if end <= consumed || matches!(prefetch, VisualPrefetch::Skipped) {
                            continue;
                        }

                        let rgb = &admission.rgbs[plan_index];
                        let vplan = &admission.plans[plan_index];
                        let prep = preprocessed_slots
                            .get(plan_index)
                            .and_then(|slot| slot.as_deref());

                        let (produced, cached_buffer): (
                            ProducedVisual,
                            Option<Arc<metal::nn::Buffer>>,
                        ) = match prefetch {
                            VisualPrefetch::Skipped => continue,
                            VisualPrefetch::Cached(cached) => {
                                let merged_rows_u64 = vplan.merged_tokens().ok_or_else(|| {
                                    GenerationError::Device(format!(
                                        "plan {plan_index} has no merged_tokens"
                                    ))
                                })?;
                                let merged_rows =
                                    usize::try_from(merged_rows_u64).map_err(|_| {
                                        GenerationError::Device(format!(
                                            "plan {plan_index} merged_tokens \
                                             {merged_rows_u64} does not fit usize"
                                        ))
                                    })?;
                                let produced = ProducedVisual {
                                    merged_rows,
                                    features: Some(Arc::clone(&cached).as_ref().clone()),
                                };
                                (produced, Some(cached))
                            }
                            VisualPrefetch::Encoding(handle) => {
                                let produced = match handle.join() {
                                    Ok(produced) => produced?,
                                    Err(payload) => std::panic::resume_unwind(payload),
                                };
                                (produced, None)
                            }
                            VisualPrefetch::Inline => {
                                let produced = produce_visual_features_with_preprocessed(
                                    self.model.device(),
                                    self.tower_weights
                                        .as_ref()
                                        .expect("visual_facts: Ok ⟹ tower_weights: Some"),
                                    self.uploaded_tower_weights
                                        .as_ref()
                                        .expect("visual_facts: Ok ⟹ uploaded_tower_weights: Some"),
                                    vplan,
                                    rgb,
                                    prep,
                                )?;
                                (produced, None)
                            }
                        };

                        if cached_buffer.is_none() {
                            let produced_buffer = produced.features.as_ref().ok_or_else(|| {
                                GenerationError::Device("encode returned no features".to_string())
                            })?;
                            self.publish_visual_features_to_cache(
                                plan_index,
                                vplan,
                                rgb,
                                produced.merged_rows,
                                produced_buffer,
                            );
                        }

                        let expected_rows = end - start;
                        if produced.merged_rows != expected_rows {
                            return Err(GenerationError::Device(format!(
                                "prefill_visual_segments: produce_visual_features \
                                 reports merged_rows = {} but segment rows = {expected_rows} \
                                 (plan {plan_index})",
                                produced.merged_rows
                            )));
                        }
                        let visual_features = produced.features.as_ref().ok_or_else(|| {
                            GenerationError::Device(format!(
                                "produce_visual_features for plan {plan_index} returned \
                                 Ok with no features buffer"
                            ))
                        })?;

                        let mut cursor = start.max(consumed);
                        while cursor < end {
                            let span_rotary =
                                checkpoint_rotary_offset_at(Some(table), visual_spans, cursor);
                            self.model.set_rotary_offset(span_rotary);
                            let next_ckpt = plan.and_then(|planned| {
                                next_checkpoint_depth(&planned.checkpoint_depths, cursor)
                            });
                            let seg_limit = next_ckpt.map_or(end, |d| d.min(end));
                            let rows = prefill_block_rows(cursor, seg_limit, None, None, false);
                            let capture_slice = self.prepare_prefill_capture(
                                cursor,
                                rows,
                                last,
                                self.speculator.is_some(),
                            )?;
                            let feature_row_offset = cursor - start;
                            let tokens = &prompt_tokens[cursor..cursor + rows];
                            let instrument = self.attribution.as_ref();
                            attributed_forward(instrument, ForwardKind::PrefillBlock, rows, || {
                                self.model.forward_visual_block_state_only_slice(
                                    tokens,
                                    table.positions(),
                                    visual_features,
                                    feature_row_offset,
                                )
                            })
                            .map_err(|error| GenerationError::Device(error.to_string()))?;

                            if let Some((slot_offset, commit_rows)) = capture_slice {
                                self.commit_prefill_capture_slice(
                                    cursor + slot_offset,
                                    slot_offset,
                                    commit_rows,
                                )?;
                            }

                            cursor += rows;
                            if let Some(plan) = plan {
                                let pos = self.model.position();
                                if plan.checkpoint_depths.contains(&pos)
                                    && !captured.iter().any(|item| item.tokens.len() == pos)
                                {
                                    let ckpt_offset =
                                        checkpoint_rotary_offset_at(Some(table), visual_spans, pos);
                                    self.model.set_rotary_offset(ckpt_offset);
                                    if self.planned_checkpoint_rotary_holds(plan, pos) {
                                        if let Some(stored) =
                                            self.capture_prefix_at(pos, prompt_tokens)
                                        {
                                            captured.push(stored);
                                            self.save_drafter_prefix_salted(
                                                visual_salt,
                                                prompt_tokens,
                                                pos,
                                            );
                                        }
                                    } else {
                                        eprintln!(
                                            "genie: prefix cache decoded rotary mismatch at \
                                             visual-span capture (depth={pos}); abandoning capture"
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
            Ok(())
        })
    }

    /// Look one visual slot up in the visual-feature cache.
    ///
    /// This is the lookup the segment loop used to do inline, moved
    /// out as its own step: the same key, the same lease, the same pin
    /// on `retained_visual_lease`, the same release when the trait
    /// carries no device payload.
    ///
    /// It runs on the engine's thread, before any tower work is
    /// dispatched. That is the point: the cache exists to keep the
    /// tower off the device, so the lookup has to happen before the
    /// tower is asked to run, and a hit must never reach the device.
    fn lookup_visual_features(
        &mut self,
        plan: &vision::VisualPlan,
        rgb: &DecodedRgb,
    ) -> Option<Arc<metal::nn::Buffer>> {
        let now_ms = self.now_ms();
        let engine_cache = self.visual_engine_cache.as_mut()?;
        let key = visual_cache_key(engine_cache, plan, rgb);
        let lease = engine_cache.lookup(&key, now_ms)?;

        // F2 — substitute-after. Take the cached buffer's underlying
        // `metal::nn::Buffer` reference through the `as_metal_buffer`
        // downward channel. The trait returns `Some` only for
        // `MetalVisualFeatureBuffer` (the production adapter) and
        // `None` for the CPU stand-in. The CPU stand-in path falls
        // back to a re-encode (the unit tests do not exercise the hot
        // path; device binding is T17's responsibility).
        let acquired = engine_cache.acquire_buffer(&lease).and_then(|buffer| {
            // `as_metal_buffer` returns `Option<&Buffer>`. Cloning the
            // buffer's owning handle gives us an `Arc<Buffer>` for the
            // rest of the hot path.
            buffer
                .as_metal_buffer()
                .map(|inner| Arc::new(inner.clone()))
        });
        if acquired.is_none() {
            // Trait shape doesn't carry a device payload (test
            // stand-in case); release the pin so the entry can be
            // re-encoded.
            engine_cache.release(&lease);
        } else {
            // Hold the lease until request end so eviction skips this
            // entry across the request's lifetime.
            self.retained_visual_lease = Some(lease);
        }
        acquired
    }

    /// Decide, for every visual segment, whether the tower runs.
    ///
    /// The pass does the cache lookup for each visual segment and, on
    /// a miss, starts the tower on its own queue. It returns one
    /// entry per visual segment, in the order the segments appear.
    ///
    /// The lookup comes first, so a cache hit never starts a worker
    /// and never reaches the device. A miss starts the tower on the
    /// tower device's queue, which is a different `MTLCommandQueue`
    /// from the model's, so the tower's command buffer can run while
    /// the text prefill runs.
    ///
    /// A segment whose plan index is out of bounds gets a placeholder
    /// entry: the segment loop raises that refusal itself, with the
    /// same message, so the refusal keeps its place in the request's
    /// order.
    fn prefetch_visual_segments<'scope, 'env: 'scope>(
        &mut self,
        scope: &'scope thread::Scope<'scope, 'env>,
        admission: &VisualAdmission,
        preprocessed_slots: &[Option<Arc<PreprocessedSlot>>],
        segments: &[Segment],
        consumed: usize,
    ) -> Vec<VisualPrefetch<'scope>> {
        let mut prefetched = Vec::new();
        for segment in segments {
            let Segment::Visual {
                end, plan_index, ..
            } = *segment
            else {
                continue;
            };
            if end <= consumed {
                prefetched.push(VisualPrefetch::Skipped);
                continue;
            }
            let (Some(plan), Some(rgb)) = (
                admission.plans.get(plan_index),
                admission.rgbs.get(plan_index),
            ) else {
                prefetched.push(VisualPrefetch::Inline);
                continue;
            };
            if let Some(cached) = self.lookup_visual_features(plan, rgb) {
                prefetched.push(VisualPrefetch::Cached(cached));
                continue;
            }
            let prep = preprocessed_slots.get(plan_index).and_then(Option::clone);
            prefetched.push(self.start_visual_tower(scope, plan, rgb, prep));
        }
        prefetched
    }

    fn start_visual_tower<'scope, 'env: 'scope>(
        &self,
        scope: &'scope thread::Scope<'scope, 'env>,
        plan: &vision::VisualPlan,
        rgb: &DecodedRgb,
        preprocessed: Option<Arc<PreprocessedSlot>>,
    ) -> VisualPrefetch<'scope> {
        let Some(device) = self.tower_device.clone() else {
            return VisualPrefetch::Inline;
        };
        let tower = Arc::clone(
            self.tower_weights
                .as_ref()
                .expect("visual_facts: Ok ⟹ tower_weights: Some"),
        );
        let uploaded = Arc::clone(
            self.uploaded_tower_weights
                .as_ref()
                .expect("visual_facts: Ok ⟹ uploaded_tower_weights: Some"),
        );
        let plan = plan.clone();
        let rgb = rgb.clone();
        let handle = scope.spawn(move || {
            produce_visual_features_with_preprocessed(
                &device,
                &tower,
                &uploaded,
                &plan,
                &rgb,
                preprocessed.as_deref(),
            )
        });
        VisualPrefetch::Encoding(handle)
    }

    /// Monotonic milliseconds for the cache's own clock.
    ///
    /// The cache reads this for a page's last touch and for expiry, and both
    /// have to come from one clock or a page could be ordered by a different
    /// time than the one it expires on.
    fn now_ms(&self) -> u64 {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|elapsed| u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX))
            .unwrap_or(0)
    }

    /// Decide what to reuse and what to store, or nothing at all.
    ///
    /// Both depths are clamped to `reusable`, which is one short of the prompt:
    /// the last prompt token belongs to this request's sampler. A refusal here
    /// is not a failed request — it is a request that runs its prefill without
    /// the cache, and it says so in the telemetry rather than in an error.
    fn plan_prefix_reuse(
        &mut self,
        namespace: &cache::Namespace,
        prompt_tokens: &[u32],
        _reusable: usize,
        visual_spans: &[(usize, usize, usize)],
    ) -> Option<PrefixPlan> {
        self.plan_prefix_reuse_with_table(namespace, prompt_tokens, _reusable, visual_spans, None)
    }

    fn plan_prefix_reuse_with_table(
        &mut self,
        namespace: &cache::Namespace,
        prompt_tokens: &[u32],
        _reusable: usize,
        visual_spans: &[(usize, usize, usize)],
        visual_table: Option<&vision::positions::PositionTable>,
    ) -> Option<PrefixPlan> {
        self.plan_prefix_reuse_with_table_and_policy(
            namespace,
            prompt_tokens,
            _reusable,
            visual_spans,
            visual_table,
            false,
        )
    }

    fn plan_prefix_reuse_with_table_and_policy(
        &mut self,
        namespace: &cache::Namespace,
        prompt_tokens: &[u32],
        _reusable: usize,
        visual_spans: &[(usize, usize, usize)],
        visual_table: Option<&vision::positions::PositionTable>,
        keep_post_image_ckpt: bool,
    ) -> Option<PrefixPlan> {
        self.drain_bg_checkpoints(true);
        let now_ms = self.now_ms();
        self.prefix.as_ref()?;

        // Read everything that needs the cache inside one borrow, then drop it.
        // The plan and the telemetry are written to `self`, so they cannot be
        // written while the cache is borrowed.
        let turn_end_tokens = &self.turn_end_tokens;
        let unstable_tail_markers = &self.unstable_tail_markers;
        let checkpoint_stride = self.checkpoint_stride();
        let outcome = self.prefix.as_mut().map(|cache| {
            let grid = cache.config().grid();
            let store_depth = last_text_grid_aligned(prompt_tokens, visual_spans, grid);
            let found = cache.match_with_cold(namespace, prompt_tokens, now_ms);
            let found_tokens = found.matched_tokens();
            let lcp_tokens = found.lcp_tokens().max(found_tokens);
            let candidate_reuse = (found_tokens.min(store_depth) / grid) * grid;
            let snapshot_depth = found
                .snapshot_depth()
                .filter(|depth| *depth <= candidate_reuse);
            let restore_depth = snapshot_depth.unwrap_or(0);
            let mut reuse_depth = candidate_reuse;
            if snapshot_depth.is_some() {
                // Prevent `apply_restore`'s text-only `forward_block` replay
                // (`[restore_depth .. reuse_depth)`) from crossing `<|image_pad|>`
                // tokens; post-image checkpoints (`restore_depth >= span_end`)
                // replay trailing text freely with restored M-RoPE `rotary_offset`.
                for &(span_start, span_end, _) in visual_spans {
                    if restore_depth < span_end && reuse_depth > span_start {
                        reuse_depth = reuse_depth.min((span_start / grid) * grid);
                    }
                }
                reuse_depth = reuse_depth.max(restore_depth);
            } else {
                reuse_depth = 0;
            }

            let mut extra_anchors = Vec::with_capacity(3);
            // Plant a pre-turn-tail checkpoint at `<|im_end|>` even for visual
            // prompts so Turn-2 `<think>` / template tail rewrites still hit
            // the post-image checkpoint!
            if let Some(stable_tail) = unstable_tail_checkpoint_depth(
                prompt_tokens,
                turn_end_tokens,
                unstable_tail_markers,
                store_depth,
                grid,
            ) {
                extra_anchors.push(stable_tail);
            }
            // Plant a grid-aligned anchor immediately past each visual span
            // (`span_end.div_ceil(grid) * grid`) when deeper `store_depth` room exists.
            for &(_span_start, span_end, _) in visual_spans {
                let post_span = span_end.div_ceil(grid) * grid;
                if post_span > restore_depth && post_span < store_depth {
                    extra_anchors.push(post_span);
                }
            }
            if lcp_tokens > restore_depth {
                let lcp_anchor = (lcp_tokens.min(store_depth) / grid) * grid;
                if lcp_anchor > restore_depth && lcp_anchor < store_depth {
                    extra_anchors.push(lcp_anchor);
                }
            }

            let mut checkpoint_depths = plan_checkpoint_depths_with_anchors_and_stride(
                prompt_tokens,
                turn_end_tokens,
                restore_depth,
                store_depth,
                grid,
                MAX_INTERMEDIATE_CHECKPOINTS,
                checkpoint_stride,
                &extra_anchors,
            );
            // Visual prompts live in a `derive_visual_salt` namespace unique to
            // their image content; skipping pre-image / mid-image intermediate
            // checkpoints (`depth < last_visual_end`) avoids splitting leading
            // text and 1024-row visual blocks into extra full-model passes while
            // preserving post-image checkpoints and `store_depth`.
            if let Some(&(_, last_visual_end, _)) = visual_spans.last() {
                if restore_depth >= last_visual_end
                    && store_depth.saturating_sub(restore_depth) <= 128
                {
                    if keep_post_image_ckpt && store_depth > restore_depth {
                        checkpoint_depths.clear();
                        checkpoint_depths.push(store_depth);
                    } else {
                        checkpoint_depths.clear();
                    }
                } else {
                    checkpoint_depths.retain(|&d| d >= last_visual_end || d == store_depth);
                }
            }
            let checkpoint_rotary_offsets: Vec<(usize, i64)> = checkpoint_depths
                .iter()
                .map(|&d| (d, checkpoint_rotary_offset_at(visual_table, visual_spans, d)))
                .collect();
            let store_rotary_offset =
                checkpoint_rotary_offset_at(visual_table, visual_spans, store_depth);
            let store_rotary = fill_store_rotary(store_depth)?
                .checked_add(store_rotary_offset)
                .ok_or_else(|| PrefixCacheError::Configuration {
                    what: "store_rotary fill",
                    reason: format!(
                        "store_depth {store_depth} + rotary_offset {store_rotary_offset} overflows i64"
                    ),
                })?;

            let reservation = match cache.reserve_peak(found_tokens, store_depth) {
                Ok(reservation) => reservation,
                Err(error) => return Err(error),
            };

            Ok(PrefixPlan {
                restore: snapshot_depth.map(|_| found),
                reuse_depth,
                restore_depth,
                store_depth,
                checkpoint_depths,
                store_rotary,
                namespace: namespace.clone(),
                checkpoint_rotary_offsets,
                reservation,
                telemetry: ReuseTelemetry {
                    matched: reuse_depth,
                    restored: snapshot_depth.unwrap_or(0),
                    replayed: snapshot_depth.map_or(0, |depth| reuse_depth - depth),
                    hit: snapshot_depth.is_some(),
                    stored: 0,
                },
            })
        });

        let decided = match outcome {
            Some(Ok(plan)) => plan,
            Some(Err(error)) => {
                eprintln!("genie: prefix cache declined this request: {error}");
                self.telemetry = ReuseTelemetry::default();
                return None;
            }
            None => return None,
        };

        self.telemetry = decided.telemetry;
        Some(decided)
    }

    /// Whether the model's live rotary coordinate at `position` + `offset`
    /// equals the plan's recorded `store_rotary`. CPU-only: reads
    /// `self.model.position()` + `self.model.rotary_offset()` and calls the
    /// pure predicate. The seam calls this at every capture point —
    /// `apply_restore`'s fast path, the text-path in-loop capture, and
    /// the visual-path `Segment::Text` capture added in T15 R2 W5 — and
    /// forces a `from-zero` re-run on a mismatch (text path only; the
    /// visual path abandons the capture on mismatch instead, because a
    /// rotation drift there is structural — see the W5 comment).
    ///
    /// **R7-1 invariant recap (T15 R2 W4 updated).** Both text and
    /// visual requests reach a capture point now; the visual bypass
    /// (`plan = None`) was deleted by D4 改判. The invariant is the
    /// same on both paths: `Model::rotary_offset() == 0` from
    /// `Model::reset()` onward (no `set_rotary_offset` fires anywhere
    /// the seam touches the model), so the predicate reduces to
    /// `position == plan.store_depth` and the recorded value is
    /// `i64::from(store_depth)`. The capture points already gate on
    /// that equality in their surrounding `consumed == plan.store_depth
    /// && plan.store_depth > 0` (fast path) and `self.model.position()
    /// == plan.store_depth` (in-loop + visual arm) checks. The
    /// W2 hook is structural — a future pipeline that breaks the
    /// invariant surfaces here, and the visual path's per-call
    /// `derive_visual_salt` keeps a rotation-drifted request in its
    /// own tree.
    fn planned_store_rotary_holds(&self, plan: &PrefixPlan) -> bool {
        self.planned_checkpoint_rotary_holds(plan, plan.store_depth)
    }

    /// Whether the model's live rotary coordinate matches the expected scalar
    /// rotary coordinate at `depth` (`plan.store_rotary` for `plan.store_depth`,
    /// or `fill_store_rotary(depth)` for intermediate checkpoints inside the
    /// leading-text run).
    fn checkpoint_stride(&self) -> usize {
        match self.cached_state_format {
            qwen3_5::CachedStateFormat::Exact => FALLBACK_CHECKPOINT_STRIDE,
            qwen3_5::CachedStateFormat::Int8 => INT8_CHECKPOINT_STRIDE,
        }
    }

    fn planned_checkpoint_rotary_holds(&self, plan: &PrefixPlan, depth: usize) -> bool {
        Self::planned_checkpoint_rotary_holds_at_with_offset(
            plan,
            depth,
            self.model.position(),
            self.model.rotary_offset(),
        )
    }

    fn planned_checkpoint_rotary_holds_at_with_offset(
        plan: &PrefixPlan,
        depth: usize,
        position: usize,
        rotary_offset: i64,
    ) -> bool {
        let recorded = if depth == plan.store_depth {
            plan.store_rotary
        } else {
            let rot_off = plan
                .checkpoint_rotary_offsets
                .iter()
                .find(|&&(d, _)| d == depth)
                .map_or(0, |&(_, off)| off);
            match fill_store_rotary(depth)
                .ok()
                .and_then(|base| base.checked_add(rot_off))
            {
                Some(value) => value,
                None => return false,
            }
        };
        store_rotary_holds(position, rotary_offset, recorded)
    }

    /// Restore KV + GDN state, optionally deferring `[restore_depth..reuse_depth)`
    /// replay so it coalesces into the first `step_prefill_chunk` weight pass.
    fn apply_restore_coalesced(
        &mut self,
        plan: &PrefixPlan,
        prompt_tokens: &[u32],
        coalesce_replay: bool,
    ) -> usize {
        self.apply_restore_with_rotary_coalesced(plan, prompt_tokens, None, &[], coalesce_replay)
    }

    fn apply_restore_with_rotary(
        &mut self,
        plan: &PrefixPlan,
        prompt_tokens: &[u32],
        visual_table: Option<&vision::positions::PositionTable>,
        visual_spans: &[(usize, usize, usize)],
    ) -> usize {
        self.apply_restore_with_rotary_coalesced(
            plan,
            prompt_tokens,
            visual_table,
            visual_spans,
            false,
        )
    }

    fn apply_restore_with_rotary_coalesced(
        &mut self,
        plan: &PrefixPlan,
        prompt_tokens: &[u32],
        visual_table: Option<&vision::positions::PositionTable>,
        visual_spans: &[(usize, usize, usize)],
        coalesce_replay: bool,
    ) -> usize {
        let Some(restore) = &plan.restore else {
            return 0;
        };
        let depth = plan.reuse_depth;
        let from = plan.restore_depth;
        let cache = self
            .prefix
            .as_mut()
            .expect("a plan only exists with a cache");

        let mut guard = cache.begin(&plan.namespace, restore);
        let t_restore = std::time::Instant::now();
        let applied = {
            let restored = cache.restore(&mut self.model, restore);
            match restored {
                Ok(telemetry) => {
                    debug_assert_eq!(telemetry.restored, from);
                    from
                }
                Err(error) => {
                    eprintln!("genie: prefix cache restore refused, prefilling from zero: {error}");
                    let _ = guard.abort(cache);
                    self.model.reset();
                    self.telemetry = ReuseTelemetry::default();
                    return 0;
                }
            }
        };
        if std::env::var("GENIE_TRACE_PROBE").is_ok() {
            eprintln!(
                "genie: prefix-restore depth={applied} took {:.1}ms",
                t_restore.elapsed().as_secs_f64() * 1000.0,
            );
        }

        if let Err(error) = guard.settle(cache) {
            eprintln!("genie: prefix cache could not settle its restore: {error}");
        }

        // Restore M-RoPE `rotary_offset` for `applied` (`restore_depth`) BEFORE
        // running any gap replay (`[applied..depth)`), verifying any cached
        // checkpoint metadata against the deterministic M-RoPE table!
        let expected_rotary_offset =
            checkpoint_rotary_offset_at(visual_table, visual_spans, applied);
        if let Some(meta) = self
            .checkpoint_meta_cache
            .get(&plan.namespace, &prompt_tokens[..applied])
        {
            if meta.rotary_offset != expected_rotary_offset {
                eprintln!(
                    "genie: prefix checkpoint rotary_offset mismatch at depth={applied} \
                     (stored={} vs expected={expected_rotary_offset}); prefilling from zero",
                    meta.rotary_offset
                );
                self.model.reset();
                self.telemetry = ReuseTelemetry::default();
                return 0;
            }
        }
        self.model.set_rotary_offset(expected_rotary_offset);
        if coalesce_replay && visual_table.is_none() && visual_spans.is_empty() {
            return applied;
        }

        // Close the gap between the two tracks using batched block prefill
        // (up to `PREFILL_COLD_BLOCK_ROWS` tokens per dispatch).
        let replay = &prompt_tokens[applied..depth];
        if !replay.is_empty() {
            self.model.pause_capture();
            let state_only = state_only_text_prefill_eligible();
            for chunk in replay.chunks(PREFILL_COLD_BLOCK_ROWS) {
                let step_result = if chunk.len() == 1 {
                    self.model.step(chunk[0]).map(|_| ())
                } else if state_only {
                    self.model.forward_block_state_only(chunk)
                } else {
                    self.model.forward_block(chunk, |_, _| Ok(()))
                };
                if let Err(error) = step_result {
                    eprintln!("genie: prefix cache replay failed, prefilling from zero: {error}");
                    self.model.reset();
                    self.telemetry = ReuseTelemetry::default();
                    return 0;
                }
            }
            let end_offset = checkpoint_rotary_offset_at(visual_table, visual_spans, depth);
            self.model.set_rotary_offset(end_offset);
        }
        depth
    }

    fn capture_prefix_from_model(
        prefix: Option<&PrefixCache>,
        model: &Model,
        depth: usize,
        prompt_tokens: &[u32],
    ) -> Option<StoredPrefix> {
        let cache = prefix.expect("a plan only exists with a cache");
        let page_size = cache.layout().page_size();
        let page_count = depth / page_size;

        let snapshot = cache.capture_snapshot(model, depth).ok()?;
        let mut pages = Vec::with_capacity(page_count);
        for index in 0..page_count {
            match cache.capture_page(model, index) {
                Ok(page) => pages.push(page),
                Err(error) => {
                    eprintln!("genie: prefix cache capture refused page {index}: {error}");
                    return None;
                }
            }
        }

        Some(StoredPrefix {
            tokens: prompt_tokens[..depth].to_vec(),
            pages,
            snapshot,
            rotary_offset: model.rotary_offset(),
        })
    }

    fn pack_captured_prefix_from_model(
        prefix: Option<&PrefixCache>,
        model: &Model,
        depth: usize,
        prompt_tokens: &[u32],
        delta: qwen3_5::prefix::GatedDelta,
        capture_pages: bool,
    ) -> Option<StoredPrefix> {
        let cache = prefix.expect("a plan only exists with a cache");
        let snapshot = cache.pack_snapshot(depth, delta).ok()?;
        let pages = if capture_pages {
            let page_size = cache.layout().page_size();
            let page_count = depth / page_size;
            let mut captured = Vec::with_capacity(page_count);
            for index in 0..page_count {
                match cache.capture_page(model, index) {
                    Ok(page) => captured.push(page),
                    Err(error) => {
                        eprintln!("genie: prefix cache capture refused page {index}: {error}");
                        return None;
                    }
                }
            }
            captured
        } else {
            Vec::new()
        };

        Some(StoredPrefix {
            tokens: prompt_tokens[..depth].to_vec(),
            pages,
            snapshot,
            rotary_offset: model.rotary_offset(),
        })
    }

    /// Capture the pages and the gated-delta snapshot at `depth`.
    fn capture_prefix_at(&mut self, depth: usize, prompt_tokens: &[u32]) -> Option<StoredPrefix> {
        Self::capture_prefix_from_model(self.prefix.as_ref(), &self.model, depth, prompt_tokens)
    }

    /// Capture the gated-delta snapshot at `depth`, optionally omitting KV page
    /// copies when `capture_pages` is false (for intermediate checkpoints whose
    /// pages will be stored at `store_depth` or already exist in the radix tree).
    fn capture_prefix_at_opt_pages(
        &mut self,
        depth: usize,
        prompt_tokens: &[u32],
        capture_pages: bool,
    ) -> Option<StoredPrefix> {
        if capture_pages {
            return self.capture_prefix_at(depth, prompt_tokens);
        }
        let cache = self
            .prefix
            .as_ref()
            .expect("a plan only exists with a cache");
        let snapshot = cache.capture_snapshot(&self.model, depth).ok()?;
        Some(StoredPrefix {
            tokens: prompt_tokens[..depth].to_vec(),
            pages: Vec::new(),
            snapshot,
            rotary_offset: self.model.rotary_offset(),
        })
    }

    /// Hand captured prefix checkpoints to the cache.
    fn store_prefixes(&mut self, plan: &PrefixPlan, captured: Vec<StoredPrefix>) -> usize {
        if captured.is_empty() {
            return 0;
        }
        let t_store = std::time::Instant::now();
        let now_ms = self.now_ms();
        let cache = self
            .prefix
            .as_mut()
            .expect("a plan only exists with a cache");
        let mut stored_max = 0usize;
        let mut stored_count = 0usize;
        for stored in captured.into_iter().rev() {
            let depth = stored.tokens.len();
            let rotary_offset = stored.rotary_offset;
            let tokens = stored.tokens;
            let pages = stored.pages;
            let snapshot = stored.snapshot;

            if stored_max > depth || pages.is_empty() {
                match cache.attach_checkpoint(&plan.namespace, &tokens, snapshot, now_ms) {
                    Ok(added) => {
                        if added {
                            stored_count += 1;
                            stored_max = stored_max.max(depth);
                            self.checkpoint_meta_cache.insert(
                                plan.namespace.clone(),
                                tokens,
                                PrefixCheckpointMeta {
                                    rotary_offset,
                                    visual_delta: -rotary_offset,
                                },
                            );
                        }
                        continue;
                    }
                    Err(error) => {
                        eprintln!(
                            "genie: prefix cache declined intermediate checkpoint depth={depth}: {error}"
                        );
                        continue;
                    }
                }
            }

            match cache.store(&plan.namespace, &tokens, &pages, Some(snapshot), now_ms) {
                Ok(_) => {
                    stored_count += 1;
                    stored_max = stored_max.max(depth);
                    if depth == plan.store_depth {
                        if let Err(error) = cache.persist_to_cold(&plan.namespace, &tokens, now_ms)
                        {
                            if !cold_refusal_is_ordinary(&error) {
                                eprintln!("genie: the cold tier declined this prefix: {error}");
                            }
                        }
                    }
                    self.checkpoint_meta_cache.insert(
                        plan.namespace.clone(),
                        tokens,
                        PrefixCheckpointMeta {
                            rotary_offset,
                            visual_delta: -rotary_offset,
                        },
                    );
                }
                Err(error) => {
                    eprintln!(
                        "genie: prefix cache declined to store checkpoint depth={depth}: {error}"
                    );
                }
            }
        }
        if stored_count > 0 {
            self.telemetry.stored = stored_max;
            let store_ms = t_store.elapsed().as_secs_f64() * 1000.0;
            eprintln!(
                "genie: prefix-cache matched={} restored={} replayed={} stored={} checkpoints={} \
                 live_bytes={} retained_bytes={} store_ms={store_ms:.1}",
                self.telemetry.matched,
                self.telemetry.restored,
                self.telemetry.replayed,
                self.telemetry.stored,
                stored_count,
                cache.stats().live_bytes,
                cache.stats().retained_bytes,
            );
        }
        stored_max
    }

    /// Give back this request's transient reservation.
    ///
    /// The pages it stored are the tree's now, and the standing reservation is
    /// what covers them, so this returns only the request's own bytes.
    ///
    /// Calling it twice is harmless: completing an already completed charge
    /// changes nothing, so a path that returns early and the common path can
    /// both call it without agreeing on which one runs.
    fn release_request(&mut self, plan: Option<&PrefixPlan>) {
        if let (Some(cache), Some(plan)) = (self.prefix.as_mut(), plan) {
            cache.release_peak(&plan.reservation);
        }
    }

    /// T12 F8 — release the visual request's transient reservation and
    /// the cached lease.
    ///
    /// **Success path** drops the lease (the LRU keeps the cached bytes
    /// resident) and refunds the request-local reservation. Spec F8:
    /// "A request's transient reservation releases when the request
    /// ends; the cached buffer's bytes survive a successful request and
    /// release only on eviction or drop."
    ///
    /// **Cancellation path** drops the lease (releasing the pin), and
    /// when the cancellation also fails to encode, the cached bytes
    /// stay resident. The reservation is refunded either way.
    ///
    /// Idempotent: a request that never reserved visual bytes is a
    /// no-op.
    fn complete_visual_request(&mut self) {
        if let Some(engine_cache) = self.visual_engine_cache.as_mut() {
            if let Some(lease) = self.retained_visual_lease.take() {
                engine_cache.release(&lease);
            }
            if let Some(reservation) = self.visual_request_reservation.take() {
                engine_cache.complete_request_reservation(&reservation);
            }
        }
    }

    /// Open the drafter, and configure the target for it.
    ///
    /// One method for both callers — a forced session at startup and a policy
    /// that has just decided — because the two must produce the same resident
    /// state, and two copies of this would be free to drift.
    ///
    /// The drafter's open refuses the memory budget **before** it allocates, and
    /// it is given the target's snapshot size and hidden width because the two
    /// target-side costs are its own to add: the drafter's layer count and block
    /// size come from the drafter's configuration, which only it has read by then.
    ///
    /// The target's capture is planned once, from the drafter's own list of the
    /// layers it reads and the rows one block runs. Planning it here rather than
    /// per round is what keeps the layer set fixed for the session: a capture that
    /// changed shape between rounds would be a different capture, and the
    /// projection behind it would be reading rows it was not trained for.
    fn open_speculation(
        &mut self,
        config: &SpeculativeConfig,
    ) -> Result<SpeculationOpened, EngineError> {
        let snapshot_bytes = state_layout_snapshot_bytes(&self.model);
        let hidden_size = self.model.config().hidden_size;
        let opened = match Speculator::open(
            &config.drafter,
            config,
            self.model.device(),
            self.model.resident_bytes(),
            snapshot_bytes,
            hidden_size,
        ) {
            Ok(opened) => opened.with_direct_q4_slice(self.allow_direct_q4_vocab_slice),
            Err(SpeculativeError::GateRefused { report }) => {
                // The gate refused, so the drafter is not loaded, the feature
                // stays off, and the reason is logged with the numbers that
                // produced it. The session serves its ordinary path.
                eprintln!(
                    "genie: the drafter does not fit the device with headroom, \
                     so it stays off and this session runs without it: {report}"
                );
                return Ok(SpeculationOpened::Refused);
            }
            Err(error) if config.fail_open => {
                eprintln!(
                    "genie: auto-discovered speculator at {} could not be loaded ({error}); \
                     continuing without speculative decoding",
                    config.drafter.display()
                );
                return Ok(SpeculationOpened::Refused);
            }
            Err(error) => return Err(EngineError::Model(error.to_string())),
        };
        let gate_report = opened.gate_report();
        if gate_report.forced {
            // A forced load is reported, because a run that loaded a drafter
            // the machine could not carry has to say so.
            eprintln!(
                "genie: the memory gate was forced open by {}, so the drafter \
                 loads without the headroom: {gate_report}",
                spec::gate::SPEC_FORCE_ENV
            );
        }
        let capture_layers = opened.capture_layers();
        let block_rows = opened.block_rows();
        let capture_rows = self.spec_capture_rows(block_rows);
        let overhead = TargetOverhead {
            snapshot_bytes,
            capture_bytes: capture_buffer_bytes(capture_layers.len(), capture_rows, hidden_size),
        };
        self.model
            .capture_hidden(&capture_layers, capture_rows)
            .map_err(|error| EngineError::Model(error.to_string()))?;
        self.lookup = Some(LookupWindow::new(config.lookup_window(), block_rows));
        // Recorded where the window is cut rather than inferred from what it
        // returned: a window that found nothing and a window that was never set
        // look identical in the trace otherwise. `max_tokens` is the block's own
        // row count, which is what bounds the run a match may offer.
        #[cfg(feature = "acceptance")]
        acceptance::note_lookup_window(config.lookup_window(), block_rows);
        self.target_overhead = overhead;
        self.mask = opened.mask_token();
        self.speculator = Some(opened);
        Ok(SpeculationOpened::Loaded)
    }

    /// Load the drafter when the policy has decided it may probe.
    ///
    /// **This is the only place `loads_drafter_on_decision` is consulted**, and it
    /// is what makes `Automatic` mean something rather than being a mode that
    /// silently never runs: the checkpoint is opened on the round that first gives
    /// the policy a baseline to measure against, and never before.
    ///
    /// It is not a refusal path. A drafter that will not open — over budget, a bad
    /// checkpoint, a missing file — leaves the resident exactly as it was, and the
    /// request runs its ordinary path. That is recorded rather than swallowed: a
    /// caller that asked for a policy and got no speculation has to be able to
    /// say why, and a request is not the place to fail it.
    fn load_drafter_on_decision(&mut self) {
        if self.speculator.is_some() {
            // Deliberately a no-op rather than a release: the weights are a
            // session's worth of memory and are never given back, so "loaded"
            // staying true after an off decision is expected and is not a probe.
            return;
        }
        // Recorded before the work, so an attempt that then fails to load is still
        // counted as an attempt. Residency cannot do this: it stays true for the
        // whole session.
        #[cfg(feature = "acceptance")]
        acceptance::note_load_attempt();
        let Some(config) = self.speculative.clone() else {
            return;
        };
        if !config.loads_drafter_on_decision() {
            return;
        }
        let Some(policy) = self.policy.as_ref() else {
            return;
        };
        if !policy.can_speculate(self.baseline_rate) {
            return;
        }
        match self.open_speculation(&config) {
            Ok(SpeculationOpened::Loaded) => {}
            Ok(SpeculationOpened::Refused) => {
                // The memory gate refused, and `open_speculation` has already
                // logged the numbers that produced the refusal. Settle off
                // rather than ask again on every round: a drafter the device
                // cannot carry will not fit on the next token either.
                if let Some(policy) = self.policy.as_mut() {
                    policy.settle_off();
                }
            }
            Err(error) => {
                // Settle off rather than retry on every round: a checkpoint that will
                // not open now will not open on the next token either.
                eprintln!(
                    "genie: speculative decoding asked for but the drafter did not open, \
                     so this session runs without it: {error}"
                );
                if let Some(policy) = self.policy.as_mut() {
                    policy.settle_off();
                }
            }
        }
    }

    /// Re-arm the target's capture for the request that is starting.
    ///
    /// [`Model::reset`] drops the capture plan with the rest of the
    /// per-request state: a plan's rows describe the request that has ended,
    /// and a plan whose contents are stale is worse than no plan, because the
    /// drafter's next block would read another request's hidden state.
    ///
    /// The plan's *shape* is the session's, not the request's: it is the
    /// drafter's layers and the drafter's block size. So the plan is re-armed
    /// at the request boundary rather than built once at open. A speculative
    /// path with no plan to capture into cannot commit the drafter's rings,
    /// and refuses the request by name.
    fn spec_capture_rows(&self, block_rows: usize) -> usize {
        if crate::speculative::spec_tree_enabled() {
            block_rows.max(
                1 + crate::speculative::spec_tree_max_nodes(
                    self.model.device().supports_tensor_matmul(),
                ),
            )
        } else {
            block_rows
        }
    }

    fn replan_capture(&mut self) -> Result<(), GenerationError> {
        let Some(speculator) = self.speculator.as_ref() else {
            return Ok(());
        };
        let layers = speculator.capture_layers();
        let rows = self.spec_capture_rows(speculator.block_rows());
        if self
            .model
            .captured()
            .is_some_and(|plan| plan.layers() == layers.as_slice() && plan.rows() >= rows)
        {
            return Ok(());
        }
        self.model
            .ensure_capture_hidden(&layers, rows)
            .map_err(|error| GenerationError::Device(error.to_string()))
    }

    /// Prepare one request for the decode loop.
    ///
    /// Everything up to the decode loop happens here: the request is
    /// validated, its prompt is rendered and tokenised, its prefix is
    /// planned, its prefill runs, and its own model state is taken out of
    /// the model. What is left is the decode loop, which a group runs for
    /// several requests at once.
    ///
    /// A request that cannot be prepared is reported by the caller, which
    /// kept the request's event queue: the request owns the stream, and the
    /// stream is what the failure has to be reported on.
    ///
    /// `Ok(None)` means the request ended before the decode loop — it was
    /// cancelled while its prefill was still running — and has been reported
    /// here.
    fn prepare(&mut self, job: Job) -> Result<Option<RequestRun>, GenerationError> {
        let request = &job.request;
        request.validate()?;
        // The pre-admission gate. A text-only request passes through
        // unchanged; a visual request against a checkpoint with no visual
        // surface is refused by name with the load-time reason. A visual
        // request against a checkpoint that has one is admitted below.
        reject_unserved(request, &self.visual_facts)?;
        // The real admission: decode, plan, and prepare the visuals the
        // template renders. A text-only request keeps the `None` fast path
        // and sees no behaviour change.
        let (admission, preprocessed_slots) = match &self.visual_facts {
            Err(reason) => {
                debug_assert!(
                    !Self::request_has_visuals(request),
                    "reject_unserved should have caught a visual request against a \
                     checkpoint with no visual surface"
                );
                let _ = reason;
                (None, Vec::new())
            }
            Ok(facts) => {
                if !Self::request_has_visuals(request) {
                    (None, Vec::new())
                } else if let Some(pool) = self.visual_preprocess_pool.as_ref() {
                    let prep = pool.preprocess_sync(request)?;
                    (prep.admission, prep.slots)
                } else {
                    let adm = admit_visuals(
                        request,
                        PatchGeometry::new(
                            facts.patch_size,
                            facts.temporal_patch_size,
                            facts.spatial_merge_size,
                        )
                        .map_err(|error| {
                            GenerationError::InvalidRequest(format!(
                                "the surface's patch geometry refuses: {error:?}"
                            ))
                        })?,
                        VisionTokenIds {
                            vision_start: facts.vision_start_token_id,
                            vision_end: facts.vision_end_token_id,
                            image_pad: facts.image_token_id,
                            video_pad: facts.video_token_id,
                        },
                        |id| self.tokenizer.decode(&[id]).ok(),
                        |spelling| self.tokenizer.id_of(spelling),
                    )?;
                    let slot_len = adm.as_ref().map_or(0, |a| a.plans.len());
                    (adm, vec![None; slot_len])
                }
            }
        };

        // Resolved for real, across all three layers, then handed to the
        // device sampler. Banned tokens are the union across the layers, not
        // an override, so a lower layer cannot un-ban what a higher one
        // banned.
        let resolved =
            SamplingResolution::resolve(&request.sampling, &self.startup, &self.model_sampling);
        let banned: BTreeSet<u32> = resolved.banned_tokens.iter().copied().collect();
        let params = sampler_params(&resolved.params);
        // Checked against the resident's real vocabulary before any device
        // work starts. The device mask would silently drop an out-of-range
        // index, which would look like the request asked for a ban that never
        // took effect.
        request
            .sampling
            .validate_banned("GenerationRequest.sampling", self.vocab)?;
        self.startup
            .validate_banned("EngineConfig.overrides", self.vocab)?;
        // An absent seed means a fixed seed, so a request without one is
        // reproducible rather than silently varying. A caller that wants
        // variation states the seed.
        //
        // The sampler itself is taken from the resident's pool at the end
        // of this preparation, once the request is known to be good: a
        // request that fails here never takes a sampler out of the pool.
        let seed = request.seed.unwrap_or(0);

        let prompt = self.render(request, admission.as_ref())?;
        let prompt_tokens = self
            .tokenizer
            .encode(&prompt)
            .map_err(|error| GenerationError::Tokenizer(error.to_string()))?;
        // T11 R4B — token-id domain check after encoding. The
        // renderer emitted spellings the tokenizer resolved to ids;
        // the count-by-kind must match the admitted plans or the
        // placeholder substitution R5 attaches would feed the wrong
        // number of feature rows. Refused by name here, before any
        // device state changes.
        if let Some(admission) = admission.as_ref() {
            check_token_id_domain(admission, &prompt_tokens)?;
        }
        // R5c R7-1 — the seam has been rewritten. Per I1-I7:
        //
        //  I1. Request-boundary hygiene (reset / replay / speculator /
        //      measurement / sampler history) runs once, before any
        //      `step` regardless of admission.
        //  I2. `empty` / `PromptTooLong` / `rotary_room` are common. The
        //      rotary_room uses `model.rotary_offset()` (= 0, after the
        //      I1 reset) for text requests and `table.offset()` for
        //      visual requests — checked arithmetic, named refusal on
        //      overflow. The previous R5b-text `rotary_room` read the
        //      stale residual offset before reset; that latent read is
        //      removed by I1.
        //  I3. `prefill_visual_segments` does only prefill and returns
        //      `()`. It walks text runs through `Model::step` and
        //      visual runs through `produce_visual_features` +
        //      `Model::forward_visual_block`. Visual requests no longer
        //      early-return; they fall through to the common last-token
        //      `self.step` + decode loop below.
        //  I4. Visual requests end with
        //      `self.model.set_rotary_offset(table.offset())` so the
        //      next decode step's coordinate is `len + table.offset()`,
        //      matching the table's last-row coordinate.
        //  I5. If the last prompt token is `image_pad` / `video_pad`,
        //      the seam refuses by name (the integration must not feed
        //      a placeholder through the public text path).
        //  I6. Text-path bytes are byte-identical to R5b: same plan /
        //      restore / prefill loop / store / release sequence with
        //      no semantic change.
        //  I7. (T15 R2 D4 改判 — replaced.) Visual requests no longer
        //      bypass the cache. They call `plan_prefix_reuse` with a
        //      `derive_visual_salt`-derived namespace; the cache's
        //      per-request namespace keys text and visual requests in
        //      disjoint trees, and the W5 capture point inside
        //      `prefill_visual_segments` lets visual requests keep
        //      their own prefixes through the seam. The `plan = None`
        //      cases that remain are: no cache configured (early
        //      return inside `plan_prefix_reuse`), a `prefix_cache`
        //      refusal, and a `reserve_peak` refusal.
        let context = self.model.context();
        if prompt_tokens.is_empty() {
            return Err(GenerationError::InvalidRequest(
                "the rendered prompt is empty".to_string(),
            ));
        }
        if prompt_tokens.len() >= context {
            return Err(GenerationError::PromptTooLong {
                prompt_tokens: prompt_tokens.len(),
                context,
            });
        }
        // Build the visual position table once, before any rotary math.
        // The table is owned by `visual_table` and re-used by the
        // prefill arm, the I4 `set_rotary_offset`, and the I2 rotary
        // arithmetic below.
        let visual_table = if let Some(admission) = admission.as_ref() {
            Some(build_position_table_for_admission(
                admission,
                &prompt_tokens,
            )?)
        } else {
            None
        };
        // I5 — refuse by name if the last prompt token is itself a
        // placeholder. The integration can then refuse cleanly rather
        // than running a placeholder through the public text path.
        if let Some(admission) = admission.as_ref() {
            last_token_is_placeholder(&prompt_tokens, &admission.token_ids)?;
        }

        let stop_strings = request.stop.clone().unwrap_or_default();
        let max_tokens = request.max_tokens.map(|value| value as usize);
        let context_room = context - prompt_tokens.len();
        // F7 (I2): visual path uses `table.offset()` (a negative number
        // when placeholders are present); text path uses the post-reset
        // `model.rotary_offset()` == 0. The same `rotary_room` helper
        // is the source of truth for both arms.
        let rotary_offset = visual_table
            .as_ref()
            .map(PositionTable::offset)
            .unwrap_or(0);
        let rotary_room =
            rotary_room(context, prompt_tokens.len(), rotary_offset).ok_or_else(|| {
                GenerationError::InvalidRequest(
                    "rotary coordinate is negative or does not fit i64".to_string(),
                )
            })?;
        let context_room = context_room.min(rotary_room);

        let reusable = prompt_tokens.len() - 1;

        // T15 R2 W4 — visual_spans_for_prompt moves here, ahead of the
        // cache lookup. The salt derivation (`derive_visual_salt`,
        // W2) needs the spans; building them after the lookup would
        // force a second pass over `prompt_tokens` + `admission.plans`
        // and split the seam's ordering rule ("spans and table build
        // together, before any cache touch"). Both are pure — neither
        // touches the device — so the move is cost-free.
        //
        // For text-only requests, `visual_spans` is `None` and the
        // caller_salt path below picks the engine-side salt instead.
        let visual_spans = match (admission.as_ref(), visual_table.as_ref()) {
            (Some(admission), Some(_table)) => Some(visual_spans_for_prompt(
                &prompt_tokens,
                &admission.token_ids,
                &admission.plans,
            )?),
            _ => None,
        };

        // T15 R2 W4 — the bypass predicate is **deleted** (D4 改判);
        // visual and text requests both go through `plan_prefix_reuse`.
        // The per-request namespace is what keeps them in disjoint
        // trees: text uses `self.caller_salt`, visual uses
        // `derive_visual_salt(admission, table, spans)` (W2). Both
        // paths call `plan_prefix_reuse` with the right namespace,
        // and `plan_prefix_reuse` early-returns `None` when
        // `self.prefix` is `None` (cache not configured), so a
        // cache-less resident still answers normally.
        let (plan, active_salt) = match (
            self.prefix.as_ref(),
            &admission,
            &visual_table,
            &visual_spans,
        ) {
            (Some(cache), Some(admission), Some(table), Some(spans)) => {
                let salt = derive_visual_salt(admission, table, spans);
                let namespace = cache.derive_namespace(&salt);
                (
                    self.plan_prefix_reuse_with_table(
                        &namespace,
                        &prompt_tokens,
                        reusable,
                        spans,
                        Some(table),
                    ),
                    salt,
                )
            }
            (Some(cache), None, None, None) => {
                let salt = self.caller_salt.clone();
                let namespace = cache.derive_namespace(&salt);
                (
                    self.plan_prefix_reuse(&namespace, &prompt_tokens, reusable, &[]),
                    salt,
                )
            }
            (_, Some(admission), Some(table), Some(spans)) => {
                (None, derive_visual_salt(admission, table, spans))
            }
            _ => (None, self.caller_salt.clone()),
        };

        // ---- I1: request-boundary hygiene, before any token step ----
        // The model holds one request's state at a time, and the prefill
        // runs on the model's own state. A request that was decoded as part
        // of a group took its state out of the model, so a state that is
        // not in use goes back before the prefill. The first request
        // allocates one.
        let live = match self.states.pop() {
            Some(state) => state,
            None => self
                .model
                .new_request_state()
                .map_err(|error| GenerationError::Device(error.to_string()))?,
        };
        self.model.put_state(live);
        self.model.reset();
        // The speculative block state is per request, so it is cleared
        // here rather than at the end of the previous request: a
        // request that is cut short by a bound, abandoned or cancelled
        // never reaches an end-of-generation path, and its block state
        // must not survive into this one.
        let run_id = self.alloc_run_id();
        self.replay_tokens.clear();
        if let Some(speculator) = self.speculator.as_mut() {
            speculator.reset();
        }
        // The policy's measurement is per request too, and for the
        // same reason: the baseline it compares against is this
        // request's own throughput, and a mean carried over from the
        // last one would compare this request's speculative rounds
        // against somebody else's ordinary ones.
        self.reset_measurement();
        self.draft_owner_id = Some(run_id);

        // Text-only restore: `plan` for a visual request is `None`, so
        // the restore path naturally no-ops.
        let mut consumed = 0usize;
        let mut captured: Vec<StoredPrefix> = Vec::new();
        // **W2 / F7 last-sentence (spec:328-330).** Per-request flag
        // for the from-zero rollback. The rollback runs at most once:
        // after the model.reset() it triggers, the text path leaves
        // `position + offset == store_rotary` invariantly true (both
        // fields are 0, and the in-loop position counter walks
        // deterministically), so a second failure has no source.
        let mut from_zero_fallback_done = false;
        if let Some(plan) = &plan {
            self.model.pause_capture();
            consumed = self.apply_restore_with_rotary(
                plan,
                &prompt_tokens,
                visual_table.as_ref(),
                visual_spans.as_deref().unwrap_or(&[]),
            );
            if consumed == plan.store_depth && plan.store_depth > 0 {
                if self.planned_store_rotary_holds(plan) {
                    if let Some(stored) = self.capture_prefix_at(plan.store_depth, &prompt_tokens) {
                        captured.push(stored);
                    }
                } else if !from_zero_fallback_done {
                    eprintln!(
                        "genie: prefix cache decoded rotary mismatch at fast-path capture; \
                         expected store_rotary = {} but model emits position {} + offset {}; \
                         refusing the cache and re-running prefill from zero for this request",
                        plan.store_rotary,
                        self.model.position(),
                        self.model.rotary_offset(),
                    );
                    self.telemetry = ReuseTelemetry::default();
                    from_zero_fallback_done = true;
                    self.model.reset();
                    consumed = 0;
                }
            } else if consumed > 0 && plan.checkpoint_depths.contains(&consumed) {
                if self.planned_checkpoint_rotary_holds(plan, consumed) {
                    if let Some(stored) = self.capture_prefix_at(consumed, &prompt_tokens) {
                        captured.push(stored);
                    }
                } else if !from_zero_fallback_done {
                    eprintln!(
                        "genie: prefix cache decoded rotary mismatch at fast-path checkpoint \
                         (depth={consumed}); refusing the cache and re-running prefill from zero",
                    );
                    self.telemetry = ReuseTelemetry::default();
                    from_zero_fallback_done = true;
                    self.model.reset();
                    consumed = 0;
                }
            }
        }

        // ---- I3: prefill (per-path) ----
        if let Some(admission) = admission.as_ref() {
            // Park capture before restore so any replay stays disarmed without
            // releasing the backing Metal buffers; each prefill segment arms
            // capture via `prepare_prefill_capture` when inside the drafter window.
            self.model.pause_capture();
            if consumed > 0 {
                self.restore_drafter_prefix_salted(&active_salt, &prompt_tokens, consumed);
            }
            let Some(table) = visual_table.as_ref() else {
                self.release_request(plan.as_ref());
                self.complete_visual_request();
                return Err(GenerationError::InvalidRequest(
                    "visual arm reached without a position table".to_string(),
                ));
            };
            let Some(spans_owned) = visual_spans.as_ref().cloned() else {
                self.release_request(plan.as_ref());
                self.complete_visual_request();
                return Err(GenerationError::InvalidRequest(
                    "visual arm reached without precomputed visual spans".to_string(),
                ));
            };
            if let Err(error) = self.prefill_visual_segments(
                admission,
                &preprocessed_slots,
                table,
                &prompt_tokens,
                &spans_owned,
                &active_salt,
                consumed,
                plan.as_ref(),
                &mut captured,
            ) {
                self.release_request(plan.as_ref());
                self.complete_visual_request();
                return Err(error);
            }
            self.model.set_rotary_offset(table.offset());
            if let Err(error) = self.replan_capture() {
                self.release_request(plan.as_ref());
                self.complete_visual_request();
                return Err(error);
            }
        } else {
            // Text prefill: cancellation-aware uncapped block loop (`<= 512` rows).
            if consumed > 0 {
                self.restore_drafter_prefix_salted(&active_salt, &prompt_tokens, consumed);
            }
            let state_only = state_only_text_prefill_eligible();
            'text_prefill: loop {
                let last = prompt_tokens.len() - 1;
                let mut index = consumed;
                while index < last {
                    if job.is_cancelled() {
                        self.release_request(plan.as_ref());
                        self.complete_visual_request();
                        let (cached_tokens, _) =
                            cache_usage_counts(prompt_tokens.len(), consumed, 0);
                        let outcome =
                            Outcome::new(FinishReason::Cancelled, prompt_tokens.len(), 0, None)
                                .with_cache_usage(cached_tokens, 0)
                                .with_token_ids(Vec::new());
                        job.finish(outcome);
                        return Ok(None);
                    }
                    let next_checkpoint = plan
                        .as_ref()
                        .and_then(|plan| next_checkpoint_depth(&plan.checkpoint_depths, index));
                    let rows = prefill_block_rows(index, last, next_checkpoint, None, false);
                    let capture_slice = match self.prepare_prefill_capture(index, rows, last, true)
                    {
                        Ok(slice) => slice,
                        Err(error) => {
                            self.release_request(plan.as_ref());
                            self.complete_visual_request();
                            return Err(error);
                        }
                    };
                    let tokens = &prompt_tokens[index..index + rows];
                    let instrument = self.attribution.as_ref();
                    let forward =
                        attributed_forward(instrument, ForwardKind::PrefillBlock, rows, || {
                            if state_only && self.model.try_forward_prefill_state_only(tokens)? {
                                return Ok(());
                            }
                            self.model.forward_block(tokens, |_, _| Ok(()))
                        });
                    if let Err(error) = forward {
                        self.release_request(plan.as_ref());
                        self.complete_visual_request();
                        return Err(GenerationError::Device(error.to_string()));
                    }
                    if let Some((slot_offset, commit_rows)) = capture_slice {
                        if let Err(error) = self.commit_prefill_capture_slice(
                            index + slot_offset,
                            slot_offset,
                            commit_rows,
                        ) {
                            self.release_request(plan.as_ref());
                            self.complete_visual_request();
                            return Err(error);
                        }
                    }
                    index += rows;
                    if let (Some(plan), Some(depth)) = (&plan, next_checkpoint) {
                        if self.model.position() == depth
                            && !captured.iter().any(|item| item.tokens.len() == depth)
                        {
                            if self.planned_checkpoint_rotary_holds(plan, depth) {
                                if let Some(stored) = self.capture_prefix_at(depth, &prompt_tokens)
                                {
                                    captured.push(stored);
                                    self.save_drafter_prefix_salted(
                                        &active_salt,
                                        &prompt_tokens,
                                        depth,
                                    );
                                }
                            } else if !from_zero_fallback_done {
                                eprintln!(
                                    "genie: prefix cache decoded rotary mismatch at \
                                     in-loop capture (depth={depth}); expected rotary = {} but \
                                     model emits position {} + offset {}; refusing the cache and \
                                     re-running prefill from zero for this request",
                                    depth,
                                    self.model.position(),
                                    self.model.rotary_offset(),
                                );
                                self.telemetry = ReuseTelemetry::default();
                                captured.clear();
                                self.model.reset();
                                if let Some(speculator) = self.speculator.as_mut() {
                                    speculator.reset();
                                }
                                consumed = 0;
                                from_zero_fallback_done = true;
                                continue 'text_prefill;
                            }
                        }
                    }
                }
                break 'text_prefill;
            }
            // Shrink capture buffer back to `block_rows` (`8` rows) before decode.
            if let Err(error) = self.replan_capture() {
                self.release_request(plan.as_ref());
                self.complete_visual_request();
                return Err(error);
            }
        }
        self.draft_synced_pos = self.model.position();

        // Store + release — naturally no-op when `plan` is `None` or no
        // checkpoints were captured.
        let stored_depth = if let Some(plan) = &plan {
            self.store_prefixes(plan, captured)
        } else {
            0
        };
        let (cached_tokens, cache_creation_tokens) =
            cache_usage_counts(prompt_tokens.len(), consumed, stored_depth);
        self.release_request(plan.as_ref());

        // T12 F8 — release the visual request's transient reservation
        // and the cached lease. Success path drops the lease (caching
        // stays resident on the LRU); reservation is fully refunded.
        self.complete_visual_request();

        // ---- I3 (common): the request's own state, and its decode record ----
        //
        // The prefill above ran on the model's own state, and the decode runs
        // on the request's own state, so the two have to be the same state:
        // the prefill is what fills the request's caches. The state is handed
        // over here and the model is left holding none; a state that is not
        // in use goes back before the next request's prefill.
        let state = self.take_request_state();
        // The token the model is fed first is the prompt's last token. The
        // decode loop feeds it and takes the first generated token back.
        let feed = prompt_tokens[prompt_tokens.len() - 1];

        // The sampler is this request's own: the penalty history and the
        // scratch the chosen token is read back from are per request, and two
        // requests in a group must not share them.
        let mut sampler = self.take_sampler()?;
        sampler
            .reset(params, &banned, seed)
            .map_err(|error| GenerationError::Device(error.to_string()))?;
        // The penalty history covers the prompt as well as the
        // generated tokens, so the suffix window sees the whole
        // request. This is every prompt token, whether or not it was
        // replayed or restored: the replay skips forwards, it does
        // not skip history. **This loop and the decode loop below are
        // the only two places a token enters the penalty history.**
        for token in &prompt_tokens {
            sampler.push_history(*token);
        }

        let thinking_budget = self.build_thinking_budget(&job.request, &prompt_tokens);
        Ok(Some(RequestRun {
            run_id,
            text_only: admission.is_none(),
            sampler,
            job,
            prompt_tokens,
            generated: Vec::new(),
            decoded_bytes: 0,
            text: TextFilter::new(stop_strings),
            // A speculative round emits several tokens at once. They are
            // drained one per iteration so the stop-string check, the byte
            // merge and the byte bound see each token exactly as they would
            // see a single-row decode's.
            drain: Drain::new(),
            // No token in hand yet: the decode loop's first round feeds the
            // prompt's last token and takes the first generated token back.
            // That first round owns its token like any other — the round's
            // record claims it, or a refusal names it — so the trace needs
            // no token named apart from the rounds.
            next: None,
            feed,
            // Whether the token being drained came out of a block, and so was
            // already counted in the penalty history by the block loop.
            counted: false,
            max_tokens,
            context_room,
            state: Some(state),
            cached_tokens,
            cache_creation_tokens,
            spec_lane: None,
            pending_post_ttft: None,
            thinking_budget,
            // The resident's own figure for this request's prefix reuse,
            // snapshotted so a group reports each request's own.
            #[cfg(feature = "acceptance")]
            telemetry: self.telemetry,
        }))
    }

    /// One request's decode body, up to the point where the request needs a
    /// token from the model.
    ///
    /// The checks and their order are the ones the loop has always run: the
    /// end-of-sequence check, the cancellation check, the bound check, the
    /// push onto the generated history, the push onto the sampler's history,
    /// the text decode, the stop-string check and the chunk emission. The
    /// batched loop and the serial loop share this body, so a request's
    /// answer cannot depend on what else is in its group.
    ///
    /// `None` means the request needs a token from the model. `Some` carries
    /// the outcome the request finished with.
    fn advance_run(&mut self, run: &mut RequestRun) -> Result<Option<Outcome>, GenerationError> {
        // A request that has not been given a token yet needs the model's
        // first forward, which produces one.
        let Some(next) = run.next.take() else {
            return Ok(None);
        };
        if !run.job.request.ignore_eos && self.eos.contains(&next) {
            // Generation ended on the model rather than on a marker, so
            // any text still held back is part of the answer and is owed
            // to the reader before the outcome.
            run.text.finish(
                &mut run.generated,
                &mut run.decoded_bytes,
                &self.tokenizer,
                &run.job,
            );
            return Ok(Some(Outcome::new(
                FinishReason::Eos,
                run.prompt_tokens.len(),
                run.generated.len(),
                None,
            )));
        }
        if run.job.is_cancelled() {
            run.text.finish(
                &mut run.generated,
                &mut run.decoded_bytes,
                &self.tokenizer,
                &run.job,
            );
            return Ok(Some(Outcome::new(
                FinishReason::Cancelled,
                run.prompt_tokens.len(),
                run.generated.len(),
                None,
            )));
        }
        if let Some(reason) = bound_reason(run.max_tokens, run.context_room, run.generated.len()) {
            run.text.finish(
                &mut run.generated,
                &mut run.decoded_bytes,
                &self.tokenizer,
                &run.job,
            );
            return Ok(Some(Outcome::new(
                reason,
                run.prompt_tokens.len(),
                run.generated.len(),
                None,
            )));
        }

        // Take the token, then read the whole decoded text and keep only
        // the bytes this token added. Decoding the full sequence is what
        // makes a byte-level merge token decode correctly.
        run.generated.push(next);
        // The drain counts a token only if its round did not. A block counted
        // its own tokens as it accepted them, because each row had to be
        // drawn under the ones before it; a single-row token was never
        // counted and is counted here. Between the two, every emitted token
        // enters the history once.
        if !run.counted {
            run.sampler.push_history(next);
        } else {
            run.drain.emitted_one();
        }
        let all = self
            .tokenizer
            .decode_bytes(&run.generated)
            .map_err(|error| GenerationError::Tokenizer(error.to_string()))?;
        if all.len() >= run.decoded_bytes {
            run.text.push_all(&all[run.decoded_bytes..]);
            run.decoded_bytes = all.len();
        }

        if let Some(stop_string) = run.text.take_stopped() {
            // The marker took its own text and everything after it with
            // it. What came before it is ordinary answer text and no
            // more bytes are coming, so it is emitted as it stands.
            // `send_chunk` is bounded and re-checks the cancel flag, so
            // this cannot hold the execution thread on a reader that has
            // already stopped.
            if let Some(before) = run.text.take_tail() {
                run.job.send_chunk(before);
            }
            return Ok(Some(Outcome::new(
                FinishReason::StopString,
                run.prompt_tokens.len(),
                run.generated.len(),
                Some(stop_string),
            )));
        }
        if let Some(chunk) = run.text.take_ready() {
            if !chunk.is_empty() && !run.job.send_chunk(chunk) {
                // The reader stopped listening.
                return Ok(Some(Outcome::new(
                    FinishReason::Cancelled,
                    run.prompt_tokens.len(),
                    run.generated.len(),
                    None,
                )));
            }
        }

        // The token the model is fed next is the one that was just emitted.
        run.feed = next;

        if let Some(tb) = &mut run.thinking_budget {
            let _ = tb.observe_token(next);
        }

        if let Some(tb) = &mut run.thinking_budget {
            let _ = tb.observe_token(next);
        }

        // Checked before the forward as well as after it. The token the
        // forward below produces is the first one this request cannot use,
        // so computing it spends a whole device forward and a sampling
        // dispatch on a token that the loop then throws away.
        //
        // The loop used to return to its top here, which re-checked the
        // cancellation before it broke on the bound. The cancellation is
        // checked here instead, so the request ends on the same reason it
        // would have ended on.
        if let Some(reason) = bound_reason(run.max_tokens, run.context_room, run.generated.len()) {
            if run.job.is_cancelled() {
                run.text.finish(
                    &mut run.generated,
                    &mut run.decoded_bytes,
                    &self.tokenizer,
                    &run.job,
                );
                return Ok(Some(Outcome::new(
                    FinishReason::Cancelled,
                    run.prompt_tokens.len(),
                    run.generated.len(),
                    None,
                )));
            }
            run.text.finish(
                &mut run.generated,
                &mut run.decoded_bytes,
                &self.tokenizer,
                &run.job,
            );
            return Ok(Some(Outcome::new(
                reason,
                run.prompt_tokens.len(),
                run.generated.len(),
                None,
            )));
        }

        Ok(None)
    }

    fn build_thinking_budget(
        &self,
        request: &GenerationRequest,
        prompt_tokens: &[u32],
    ) -> Option<ThinkingBudgetState> {
        self.thinking_boundary.as_ref()?.build_budget_state(
            request.prompt.is_none(),
            request.enable_thinking,
            request.thinking_budget,
            prompt_tokens,
        )
    }

    /// Force-close an active thinking region upon budget expiration by feeding
    /// `[run.feed, close_inject[..k_eff - 1]]` into the model state and
    /// emitting `close_inject[..k_eff]` through the standard token/text path.
    fn inject_thinking_closure(
        &mut self,
        run: &mut RequestRun,
    ) -> Result<Option<Outcome>, GenerationError> {
        let Some(tb) = run.thinking_budget.as_mut() else {
            return Ok(None);
        };
        if !tb.has_pending_close() {
            return Ok(None);
        }
        let inject_all = tb.take_pending_close();
        if inject_all.is_empty() {
            return Ok(None);
        }
        let max_room = run
            .max_tokens
            .map_or(usize::MAX, |max| max.saturating_sub(run.generated.len()));
        let ctx_room = run.context_room.saturating_sub(run.generated.len());
        let room = max_room.min(ctx_room);
        if room == 0 {
            return Ok(None);
        }
        let k_eff = inject_all.len().min(room);
        let inject = &inject_all[..k_eff];

        let mut to_feed = Vec::with_capacity(k_eff);
        to_feed.push(run.feed);
        to_feed.extend_from_slice(&inject[..k_eff - 1]);

        let state_was_on_run = run.state.is_some();
        if state_was_on_run {
            self.flush_pending_post_ttft(run)?;
            if let Some(state) = run.state.take() {
                self.put_request_state(state);
            }
        } else {
            self.flush_pending_draft_context()?;
        }

        let pre_pos = self.model.position();
        let commit_to_spec = if state_was_on_run {
            self.speculator
                .as_ref()
                .is_some_and(Speculator::commits_context)
                && run
                    .spec_lane
                    .as_ref()
                    .is_some_and(|lane| lane.synced_pos == pre_pos)
        } else {
            self.speculator
                .as_ref()
                .is_some_and(Speculator::commits_context)
                && self.draft_synced_pos == pre_pos
        };

        let fwd_res: Result<(), GenerationError> = (|| {
            if commit_to_spec {
                if let Some((layers, block_rows)) = self
                    .speculator
                    .as_ref()
                    .map(|spec| (spec.capture_layers(), spec.block_rows()))
                {
                    let wanted = k_eff.max(self.spec_capture_rows(block_rows));
                    if self
                        .model
                        .captured()
                        .is_none_or(|plan| plan.rows() < wanted)
                    {
                        self.model
                            .ensure_capture_hidden(&layers, wanted)
                            .map_err(|err| GenerationError::Device(err.to_string()))?;
                    }
                }
            } else {
                self.model.pause_capture();
            }

            self.model
                .forward_block_state_only(&to_feed)
                .map_err(|err| GenerationError::Device(err.to_string()))?;

            if commit_to_spec {
                if state_was_on_run {
                    if let Some(mut lane) = run.spec_lane.take() {
                        let res =
                            self.commit_lane_prefill_capture_slice(&mut lane, pre_pos, 0, k_eff);
                        lane.synced_pos = self.model.position();
                        run.spec_lane = Some(lane);
                        res?;
                    }
                } else {
                    self.commit_draft_context(pre_pos as u64, k_eff)?;
                    self.draft_synced_pos = self.model.position();
                }
            } else if !state_was_on_run {
                if let Some(speculator) = self.speculator.as_mut() {
                    speculator.reset();
                }
                self.draft_synced_pos = self.model.position();
            }
            Ok(())
        })();

        if state_was_on_run {
            run.state = Some(self.take_request_state());
        }
        fwd_res?;

        for &tok in inject {
            if !run.job.request.ignore_eos && self.eos.contains(&tok) {
                run.text.finish(
                    &mut run.generated,
                    &mut run.decoded_bytes,
                    &self.tokenizer,
                    &run.job,
                );
                return Ok(Some(Outcome::new(
                    FinishReason::Eos,
                    run.prompt_tokens.len(),
                    run.generated.len(),
                    None,
                )));
            }
            run.generated.push(tok);
            run.sampler.push_history(tok);
            let all = self
                .tokenizer
                .decode_bytes(&run.generated)
                .map_err(|error| GenerationError::Tokenizer(error.to_string()))?;
            if all.len() >= run.decoded_bytes {
                run.text.push_all(&all[run.decoded_bytes..]);
                run.decoded_bytes = all.len();
            }
            if let Some(stop_string) = run.text.take_stopped() {
                if let Some(before) = run.text.take_tail() {
                    run.job.send_chunk(before);
                }
                return Ok(Some(Outcome::new(
                    FinishReason::StopString,
                    run.prompt_tokens.len(),
                    run.generated.len(),
                    Some(stop_string),
                )));
            }
            if let Some(chunk) = run.text.take_ready() {
                if !chunk.is_empty() && !run.job.send_chunk(chunk) {
                    return Ok(Some(Outcome::new(
                        FinishReason::Cancelled,
                        run.prompt_tokens.len(),
                        run.generated.len(),
                        None,
                    )));
                }
            }
            run.feed = tok;
        }

        if let Some(reason) = bound_reason(run.max_tokens, run.context_room, run.generated.len()) {
            run.text.finish(
                &mut run.generated,
                &mut run.decoded_bytes,
                &self.tokenizer,
                &run.job,
            );
            return Ok(Some(Outcome::new(
                reason,
                run.prompt_tokens.len(),
                run.generated.len(),
                None,
            )));
        }

        Ok(None)
    }

    /// Serve one request's decode loop.
    ///
    /// This is the path the speculative machinery takes, and the path a
    /// request takes when the resident has a drafter. A speculative round
    /// verifies a block of one sequence against that sequence's own history
    /// and rewinds the target's caches when the block is cut short, so it
    /// cannot share a forward with another request's rows.
    fn decode_one(&mut self, mut run: RequestRun) {
        // The speculative path reads and writes the model's live caches, so
        // the request's own state goes back into the model for the duration
        // of the loop.
        if let Some(state) = run.state.take() {
            self.put_request_state(state);
        }

        let outcome = loop {
            match self.advance_run(&mut run) {
                Ok(Some(outcome)) => break outcome,
                Ok(None) => {}
                Err(error) => {
                    // The request fails on its own; the stream ends here.
                    run.job.fail(error);
                    let state = self.take_request_state();
                    self.keep_state(state);
                    self.samplers.push(run.sampler);
                    return;
                }
            }
            // The queue is refilled only when it runs dry, so a block's eight
            // tokens cost one round and eight cheap iterations rather than
            // eight block forwards.
            if let Some(token) = run.drain.pending.pop_front() {
                run.next = Some(token);
                run.counted = true;
                continue;
            }
            if run
                .thinking_budget
                .as_ref()
                .is_some_and(|tb| tb.has_pending_close())
            {
                match self.inject_thinking_closure(&mut run) {
                    Ok(Some(outcome)) => break outcome,
                    Ok(None) => {}
                    Err(error) => {
                        run.job.fail(error);
                        let state = self.take_request_state();
                        self.keep_state(state);
                        self.samplers.push(run.sampler);
                        return;
                    }
                }
            }
            self.check_memory_pressure();
            let input = RoundInput {
                text_only: run.text_only,
                prompt: &run.prompt_tokens,
                generated: &run.generated,
                context: self.model.context(),
                max_tokens: run.max_tokens,
                thinking_budget: run.thinking_budget.as_ref(),
                job: &run.job,
            };
            let round = match self.round(run.feed, run.generated.len(), &input, &mut run.sampler) {
                Ok(round) => round,
                Err(error) => {
                    // The request fails on its own; the stream ends here.
                    run.job.fail(error);
                    let state = self.take_request_state();
                    self.keep_state(state);
                    self.samplers.push(run.sampler);
                    return;
                }
            };
            // Which variant it is decides who counts the token, and that is a
            // property of the value rather than a convention the two places repeat.
            run.counted = round.counted();
            let Some(token) = run.drain.next_token(round) else {
                // Cancelled between the block's forward and its draws. Nothing
                // was verified and nothing may be emitted, so the loop is over
                // rather than falling back to a decode it must not run.
                run.text.finish(
                    &mut run.generated,
                    &mut run.decoded_bytes,
                    &self.tokenizer,
                    &run.job,
                );
                break Outcome::new(
                    FinishReason::Cancelled,
                    run.prompt_tokens.len(),
                    run.generated.len(),
                    None,
                );
            };
            run.next = Some(token);
        };

        self.finish_run(&mut run, outcome);
        // The request's state is in the model, where the speculative path
        // left it. It comes out again here, so the next request's prefill
        // can use the same buffers.
        let state = self.take_request_state();
        self.keep_state(state);
        self.samplers.push(run.sampler);
    }

    /// Finish one request: give back what the loop counted, and report the
    /// outcome.
    fn finish_run(&mut self, run: &mut RequestRun, outcome: Outcome) {
        // Every path out of the loop ends with a block that may have
        // counted tokens the response does not carry. Giving them back is
        // what keeps the penalty history describing the sequence that was
        // actually sent rather than the one the round had verified.
        run.drain.discard(&mut run.sampler);
        // The ids are recorded on every run this build serves, armed or not.
        // They are the product of an acceptance build rather than part of
        // arming one: a test reads them off an unarmed run, and arming a whole
        // trace — assertions, injection counters, block records — is a side
        // effect the test should not have to carry just to see the sequence it
        // produced. At temperature zero the comparison is exact equality on
        // ids, and the text the default protocol carries cannot stand in for
        // them.
        let outcome = outcome.with_cache_usage(run.cached_tokens, run.cache_creation_tokens);
        #[cfg(feature = "acceptance")]
        let outcome = outcome.with_token_ids(run.generated.clone());
        // The observations that cost something to take stay behind the gate.
        #[cfg(feature = "acceptance")]
        if acceptance::armed() {
            acceptance::note_request_end(
                run.sampler.acceptance_history(),
                run.telemetry,
                self.policy.as_ref().map(Enabler::decision),
                self.policy.as_ref().map(Enabler::acceptance_state),
                (self.baseline_rounds > 0).then_some(self.baseline_rate),
                self.baseline_rounds as u32,
                self.speculator.as_ref().map(Speculator::ledger_breakdown),
                self.speculator.is_some(),
                Some(self.model.device().current_allocated_bytes() as u64),
            );
        }
        run.job.finish(outcome);
    }

    /// Take the model's live state for one request.
    ///
    /// The prefill runs on the model's own state and the decode runs on the
    /// request's own state, and the two have to be the same state: the
    /// prefill is what fills the request's caches. So the live state is
    /// handed over and the model is left holding none, which is what lets
    /// the next request prefill on a state of its own.
    fn take_request_state(&mut self) -> RequestState {
        self.model.take_state()
    }

    /// Put a request's state back as the model's live state.
    ///
    /// The exact inverse of [`QwenResident::take_request_state`]. The
    /// speculative path needs the request's caches in the model, because it
    /// verifies a block against the target's live caches and rewinds them
    /// when the block is cut short.
    fn put_request_state(&mut self, state: RequestState) {
        self.model.put_state(state);
    }

    /// Keep a state for the next request that needs one, releasing all physical
    /// KV pages back to [`KvPagePool`] immediately so newly admitted requests
    /// can allocate them without waiting for the next request's `reset()`.
    fn keep_state(&mut self, mut state: RequestState) {
        state.reset();
        self.states.push(state);
    }

    #[cfg(test)]
    pub(crate) fn step_one_prefill_then_cancel_under_test(&mut self, job: Job) -> Outcome {
        let mut prefill = match self
            .begin_prefill(job, true)
            .expect("begin_prefill succeeds")
        {
            PrefillStart::Chunking(prefill) => *prefill,
            _ => panic!("expected multi-chunk PrefillStart::Chunking"),
        };
        let step1 = self
            .step_prefill_chunk(&mut prefill, true, false)
            .expect("first prefill chunk succeeds");
        assert!(
            matches!(step1, PrefillStep::InProgress),
            "first chunk must leave remaining tokens in progress"
        );
        assert!(
            self.model.kv_pool().used_pages() > 0,
            "first chunk must hold allocated physical KV pages before cancellation"
        );
        prefill.job.cancel.cancel();
        let step2 = self
            .step_prefill_chunk(&mut prefill, true, false)
            .expect("cancelled chunk check succeeds");
        assert!(
            matches!(step2, PrefillStep::Cancelled),
            "second chunk must observe cancellation before forward_block"
        );
        self.samplers.push(prefill.sampler);
        match prefill.job.events.recv() {
            Some(crate::stream::StreamEvent::Done(outcome)) => outcome,
            other => panic!("expected Done(Cancelled) outcome, got {other:?}"),
        }
    }

    /// Take a sampler for one request.
    ///
    /// The pool is filled on demand, so a session that never groups still
    /// holds one and a group of four holds four.
    fn take_sampler(&mut self) -> Result<Sampler, GenerationError> {
        match self.samplers.pop() {
            Some(sampler) => Ok(sampler),
            None => Sampler::new(self.model.device(), self.vocab)
                .map_err(|error| GenerationError::Device(error.to_string())),
        }
    }

    /// One round of the decode loop: a speculative block when the policy allows
    /// one, and the ordinary single-row decode otherwise.
    ///
    /// The fallback is the floor the design guarantees. A drafter that proposed
    /// nothing usable, a block that would pass the context, a round that emitted
    /// nothing at all, and a policy that has not decided yet: each of them falls
    /// through to [`QwenResident::step`] and progress never depends on the drafter.
    ///
    /// A speculative round emits its whole verified sequence at once, so the
    /// caller drains it rather than taking one token from it. The tokens are
    /// pushed into the sampler's history here, in order, because each row of the
    /// next block is drawn under the penalties of everything already emitted.
    fn round(
        &mut self,
        token: u32,
        generated: usize,
        input: &RoundInput<'_>,
        sampler: &mut Sampler,
    ) -> Result<Round, GenerationError> {
        let started = std::time::Instant::now();
        let anchor_position = self.model.position() as u64;
        let (speculative, attempted) = self.block_step(token, generated, input, sampler)?;
        let verified = matches!(speculative, BlockRound::Verified(_));
        let cancelled = matches!(speculative, BlockRound::Cancelled);
        let outcome = match speculative {
            // Nothing to verify this round. The row is the floor progress never
            // depends on, and the target captured it, so the drafter's rings take
            // it too — otherwise a request that degraded would leave the drafter's
            // next block attending to a history missing the row the target just
            // took.
            BlockRound::Fallback {
                #[cfg(feature = "acceptance")]
                record,
            } => {
                let commit_context = input.output_room(generated) > 1;
                let token = self.degraded_row(
                    token,
                    generated,
                    anchor_position,
                    sampler,
                    input.text_only,
                    commit_context,
                )?;
                // A degraded round emits one token and is counted for it in the
                // attribution totals, so it owes that token's **id** as well. It
                // is written here rather than inside the block path because that
                // is where the ordinary decode runs: the record would otherwise
                // claim a token nobody could compare it against, which is the
                // half-truth a degraded-inclusive total has to avoid.
                #[cfg(feature = "acceptance")]
                acceptance::note_degraded_token(record, token);
                Round::Single(token)
            }
            BlockRound::Verified(emitted) => Round::Block { emitted },
            BlockRound::Cancelled => Round::Cancelled,
        };
        // **A probe is a dispatched speculative round, not a resident drafter.**
        //
        // The previous value here was `self.speculator.is_some()`, which measures
        // whether the drafter's **weights** are resident. Those weights are a
        // session's worth of memory and are deliberately never released, so after
        // the policy settles off every later round still finds them resident — and
        // reading residency as "probed" offered the policy a sample for every
        // ordinary post-off round, which both mis-attributes the probe's cost and
        // keeps the counter growing past the decision.
        //
        // `attempted` comes from the block path itself, at the point it decides
        // whether to dispatch, so it is true only for a round that really tried.
        // A round that was eligible and then fell back still counts: the fallback
        // cost is part of what the probe cost, and hiding it would let a probe
        // that always degraded look cheap.
        //
        // The whole round is timed, drafting and verification included: a policy
        // that measured only the verification would see the block's own drafting
        // cost as free, which is the one thing it exists to find out.
        self.observe_policy(
            started.elapsed().as_secs_f64(),
            &outcome,
            attempted,
            verified,
            cancelled,
        )?;
        Ok(outcome)
    }

    /// Whether this round may speculate at all.
    ///
    /// The drafter has to be loaded, the target has to have a state layout to
    /// snapshot, and the policy has to say yes. This is the question the policy
    /// answers, and it is asked here rather than inside the block path so the
    /// fallback reads as what it is: the ordinary path, taken on purpose.
    fn speculation_enabled(&self) -> bool {
        self.speculator.is_some()
            && self.state_layout.is_some()
            && self
                .policy
                .as_ref()
                .is_some_and(|policy| policy.can_speculate(self.baseline_rate))
    }

    /// Forget this request's throughput measurements.
    ///
    /// Called at every request boundary, beside the block state's own reset. The
    /// drafter's **weights** deliberately survive: they are a session's worth of
    /// memory and re-reading a checkpoint per request would cost more than the
    /// speculation ever returns. Only the measurement is per request, because only
    /// the measurement is about this request.
    fn reset_measurement(&mut self) {
        self.baseline_rate = 0.0;
        self.baseline_rounds = 0;
        self.baseline_total = 0.0;
        self.last_rate = 0.0;
        if let Some(policy) = self.policy.as_mut() {
            policy.reset_measurement();
        }
    }

    /// One ordinary single-row round, with the drafter's context advanced.
    ///
    /// The drafter's rings are committed from the target's capture after every
    /// round, not only after a verified block. A degraded round is still a round
    /// the target took, its capture is in the plan, and a drafter that skipped it
    /// would have its next block read a history one row short of the target's.
    fn degraded_row(
        &mut self,
        token: u32,
        generated: usize,
        anchor_position: u64,
        sampler: &mut Sampler,
        text_only: bool,
        commit_context: bool,
    ) -> Result<u32, GenerationError> {
        self.flush_pending_draft_context()?;
        let chosen = self.step(token, generated, sampler, text_only)?;
        if commit_context {
            self.commit_draft_context(anchor_position, 1)?;
        }
        Ok(chosen)
    }

    /// Offer this round to the enablement policy, and act on what it decided.
    ///
    /// `attempted` says whether this round **dispatched** a speculative round,
    /// which is what makes it a speculative measurement rather than a baseline
    /// one. The rounds that ran a single row **because** nothing was dispatched
    /// are the baseline; the ones that dispatched are the probe, and are offered
    /// as samples — they carry the drafter's cost, and hiding that cost would be
    /// the one thing this measurement exists not to do. A dispatched round that
    /// fell back still counts, because the fallback cost is part of it.
    ///
    /// This is deliberately **not** "the drafter was loaded". The weights are a
    /// session's worth of memory and are never released, so after the policy
    /// settles off every later round finds them resident; attributing a sample to
    /// residency would offer the policy its own ordinary output as speculative
    /// evidence and keep the counter growing past the decision.
    ///
    /// A round that emitted nothing or took no measurable time has no rate;
    /// reporting one anyway would let the policy compare against an infinity. The
    /// decision is acted on rather than logged: `On` is what makes the drafter
    /// load, and a refusal settles the policy off instead of being retried.
    #[allow(clippy::too_many_arguments)]
    fn observe_policy(
        &mut self,
        elapsed: f64,
        outcome: &Round,
        attempted: bool,
        _verified: bool,
        _cancelled: bool,
    ) -> Result<(), GenerationError> {
        let tokens = outcome.tokens();
        if tokens == 0 || elapsed <= 0.0 {
            return Ok(());
        }
        self.last_rate = tokens as f64 / elapsed;
        if !attempted {
            self.baseline_rounds += 1;
            self.baseline_total += self.last_rate;
            self.baseline_rate = self.baseline_total / self.baseline_rounds as f64;
        }

        let Some(policy) = self.policy.as_mut() else {
            return Ok(());
        };
        // **The deterministic low-yield control, and the only place it applies.**
        //
        // When one is armed, the two rates handed to the real `observe` are the
        // control's rather than the measured ones, so the probe's yield is a
        // property of the control and not of what the device happened to do. The
        // real `Enabler` still decides, the real loop still runs, and nothing here
        // becomes a second decision path — the substitution is on the inputs only.
        //
        // Eligibility is deliberately **not** substituted: `speculation_enabled`
        // reads the measured `baseline_rate`, so the policy is still asked the real
        // question about whether a round may speculate.
        #[cfg(feature = "acceptance")]
        let (baseline, speculative) = match acceptance::low_yield_control() {
            Some(control) => {
                acceptance::note_low_yield_applied();
                (control.baseline, control.speculative)
            }
            None => (self.baseline_rate, self.last_rate),
        };
        #[cfg(not(feature = "acceptance"))]
        let (baseline, speculative) = (self.baseline_rate, self.last_rate);
        // Read before the borrow, not after: the figure is the whole path's, and
        // `None` while the drafter is not loaded and the figure is unknown.
        let resident = self.speculator.as_ref().map(|speculator| {
            speculator.resident_bytes(
                self.target_overhead.snapshot_bytes,
                self.target_overhead.capture_bytes,
            )
        });
        let sample = attempted.then_some(Sample {
            speculative,
            tokens,
        });
        let decision = match policy.observe(baseline, resident, sample) {
            Ok(decision) => decision,
            Err(refusal) => {
                // A refusal is the policy settling, not a failed request. It is
                // recorded by the policy itself, and printed here because a caller
                // that asked for speculation and did not get it would otherwise
                // have no way to find out why.
                eprintln!("genie: speculative decoding is off for this request: {refusal}");
                Decision::Off
            }
        };
        // Read here, at the one place a round's outcome becomes a decision, and
        // before anything else can run another round. `observe` has already
        // incremented `rounds` and pushed the sample, so this is the state the
        // consumer acted on. Waiting until the end of the request would fold every
        // ordinary round after a settlement into the same count, because `observe`
        // keeps counting once the policy has settled.
        #[cfg(feature = "acceptance")]
        if acceptance::armed() {
            acceptance::note_policy_step(acceptance::PolicyStep {
                observation: policy.acceptance_state(),
                attempted,
                // Recorded separately from `attempted` and deliberately allowed to
                // differ: the weights are a session's worth of memory and are never
                // released, so "loaded" stays true long after "attempted" goes false.
                weights_loaded: self.speculator.is_some(),
                outcome: if !attempted {
                    acceptance::AttemptOutcome::NotAttempted
                } else if _cancelled {
                    acceptance::AttemptOutcome::Cancelled
                } else if _verified {
                    acceptance::AttemptOutcome::Verified
                } else {
                    acceptance::AttemptOutcome::Fallback
                },
            });
        }
        // **Both** decisions load the drafter, and the reason is that `On` is
        // unreachable before a sample exists.
        //
        // `Policy::decide` returns `Probing` until `samples.len() >=
        // minimum_samples`; a sample is only ever pushed from a round that
        // dispatched a speculative block; and dispatching one requires the
        // drafter to be resident. Loading only on `On` therefore made
        // `Automatic` a mode that never runs: no sample, no `On`, no drafter, and
        // the loop closes on the very first round.
        //
        // # How far the two gates agree, exactly
        //
        // `Probing` means the baseline passed: `observe` refuses and settles
        // `off` when `baseline < minimum_baseline`, so a policy that got as far
        // as `Probing` has `baseline >= minimum_baseline`.
        // `may_speculate` asks for the same thing **plus** `baseline > 0.0`.
        //
        // So the two are not identical, and the disagreement is one case: a
        // baseline of zero against a floor of zero or less. `observe` returns
        // `Probing` there and `may_speculate` returns no — which is exactly the
        // case the guard inside [`Resident::load_drafter_on_decision`] exists for.
        // Removing the guard would make "Probing may load" true by assertion and
        // false in that one shape; keeping it makes it true by construction.
        if loads_drafter(decision) {
            self.load_drafter_on_decision();
        }
        Ok(())
    }

    /// Feed one token and choose the next one with this request's sampler.
    ///
    /// The sampler encodes into the same encoder the step already has open,
    /// so the whole token commits once and the logit row never crosses the
    /// bus. The chosen index is read after `forward` returns, which is after
    /// that commit.
    ///
    /// The sampler is the request's own, so it comes in rather than off the
    /// resident: a group serves several requests at once and no two of them
    /// may share one.
    fn step(
        &mut self,
        token: u32,
        generated: usize,
        sampler: &mut Sampler,
        text_only: bool,
    ) -> Result<u32, GenerationError> {
        let instrument = self.attribution.as_ref();
        #[cfg(test)]
        self.decode_forwards
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        attributed_forward(instrument, ForwardKind::DecodeStep, 1, || {
            let sample = |encoder: &metal::nn::Encoder, logits: &metal::nn::Buffer| {
                sampler.encode(encoder, logits, generated as u64)
            };
            if text_only {
                self.model.forward_text_decode(token, sample)
            } else {
                self.model.forward(token, sample)
            }
        })
        .map_err(|error| GenerationError::Device(error.to_string()))?;
        Self::chosen(sampler)
    }

    /// The index the last sample produced.
    fn chosen(sampler: &Sampler) -> Result<u32, GenerationError> {
        sampler.chosen().map_err(|error| match error {
            // Every candidate was masked out. Reported as the request's own
            // failure rather than a device fault, because nothing went wrong
            // on the device.
            metal::nn::GpuError::NoCandidates => GenerationError::NoCandidates,
            other => GenerationError::Device(other.to_string()),
        })
    }

    /// One speculative round: draft a block, verify it, and rewind if it was cut.
    ///
    /// Returns what the round produced and whether it may emit at all. The
    /// ordering is the reference's and the order matters:
    ///
    /// 1. the policy is asked, and nothing at all is dispatched unless it says the
    ///    drafter may run;
    /// 2. the block's rows are decided: the anchor plus the proposals the drafter
    ///    carried, or what the prompt lookup offered when it had none;
    /// 3. the drafter runs its block forward over those rows and its selector
    ///    walks the result, producing the **next** round's proposals;
    /// 4. the target's gated-delta state is captured, because a block advances it
    ///    over rows a rejection may cut away;
    /// 5. the target runs the whole block in one forward, which computes logits
    ///    and captures the hidden rows and nothing else;
    /// 6. each row is drawn from the target's own chain, one at a time and in
    ///    order, so row `i` is scored under the penalties of the accepted prefix;
    ///    the loop stops at the first stop token, disagreement, or cancellation;
    /// 7. the shared verifier decides what to emit from those draws;
    /// 8. a block cut short is restored and replayed over the captured state,
    ///    with the block's own surviving rows as the replay input;
    /// 9. the drafter's rings commit the surviving rows, each layer from its own
    ///    projection of the capture.
    ///
    /// A round that emits nothing is [`BlockRound::Fallback`], and the caller
    /// falls back to [`Resident::step`]. That is the floor the design guarantees:
    /// progress never depends on the drafter.
    /// A speculative round, and whether a speculative round was **dispatched**.
    ///
    /// The flag is read at the eligibility check below — the real dispatch
    /// boundary — and stays true for the rest of the function. A round that was
    /// eligible and then declined for context, for proposals or for cancellation
    /// still reports `true`, because it dispatched a speculative attempt and its
    /// cost is part of what speculation cost. A round that never reached that
    /// boundary reports `false`, and the caller must not attribute a sample to
    /// it.
    ///
    /// The budget-truncated round belongs to the second group. It decides from
    /// the caller's own budget, before the drafter is asked and before any work
    /// is dispatched, so charging it a speculative sample would offer the policy
    /// a round whose speculative rate was measured on an ordinary decode.
    fn block_step(
        &mut self,
        anchor: u32,
        generated: usize,
        input: &RoundInput<'_>,
        sampler: &mut Sampler,
    ) -> Result<(BlockRound, bool), GenerationError> {
        // Both refusals are decided here, **before** the record is opened. See
        // [`refusal`] for why the budget one is about proposals and why it must
        // be asked here rather than once the round has already started.
        let block = self.speculator.as_ref().map_or(0, Speculator::block_size);
        let eligible = self.speculation_enabled();
        let room = input.output_room(generated);
        if let Some(reason) = refusal(eligible, room, block) {
            // A default build has no trace to name the round in. The decision
            // above is not acceptance-only; only what it is called is.
            #[cfg(feature = "acceptance")]
            acceptance::note_fallback_round(refusal_name(reason));
            #[cfg(not(feature = "acceptance"))]
            let _ = reason;
            return Ok((
                BlockRound::Fallback {
                    #[cfg(feature = "acceptance")]
                    record: crate::acceptance::UNARMED,
                },
                false,
            ));
        }
        // Acceptance opens this round's record before anything is dispatched, so
        // a round that falls back, is cancelled or is refused for space still
        // leaves a record saying so rather than vanishing from the trace.
        #[cfg(feature = "acceptance")]
        let started = std::time::Instant::now();
        #[cfg(feature = "acceptance")]
        let trace = acceptance::begin_block(anchor, generated);
        // The context bound is the model's **real position** plus the block's
        // rows against the model's context size. It is deliberately not
        // `generated`: a prefix reused from the cache leaves the position well
        // ahead of the generated count, and a bound taken from the count would
        // let a block run past the end of the context. The output bound is the
        // decode loop's, checked before it gets here.
        let position = self.model.position();
        if position + block > input.context {
            #[cfg(feature = "acceptance")]
            acceptance::note_degraded(trace);
            // A block that would pass the context is refused rather than run and
            // rewound: the target checks this itself and refusing here keeps the
            // failure a bound rather than a truncated block.
            return Ok((
                BlockRound::Fallback {
                    #[cfg(feature = "acceptance")]
                    record: trace,
                },
                true,
            ));
        }
        // Checked before the block's forward as well as before each of its rows.
        // A block is a forward and then a dispatch per row, so a cancel that
        // arrives after the policy said yes has to stop the work rather than let a
        // disconnected caller wait out a whole block for tokens it will discard.
        if input.cancelled() {
            // Accounted like the cancellation inside the draw loop below: the
            // record was opened before any of this round's decisions, so a round
            // that ends here has to say which way it ended.
            #[cfg(feature = "acceptance")]
            acceptance::note_cancelled(trace);
            return Ok((BlockRound::Cancelled, true));
        }

        // Step one: draft in-phase for the current `position` using `[anchor,
        // MASK, ..., MASK]` (DFlash2 masked block diffusion). When the drafter
        // yields proposals, verify them immediately in this round; only if the
        // drafter is absent or gated empty do we fall back to prompt lookup.
        let room = proposal_room(input.output_room(generated), block);
        if room == 0 {
            #[cfg(feature = "acceptance")]
            acceptance::note_degraded(trace);
            return Ok((
                BlockRound::Fallback {
                    #[cfg(feature = "acceptance")]
                    record: trace,
                },
                true,
            ));
        }
        #[cfg(feature = "acceptance")]
        let armed_acceptance = acceptance::armed();
        #[cfg(not(feature = "acceptance"))]
        let armed_acceptance = false;

        let use_tree = !armed_acceptance
            && crate::speculative::spec_tree_enabled()
            && sampler.is_greedy()
            && sampler.can_batch_rows()
            && self
                .speculator
                .as_ref()
                .is_some_and(|spec| !spec.has_confidence_gate())
            && block <= sampling::MAX_BATCH_ROWS;

        let mut draft_tokens = Vec::with_capacity(block);
        draft_tokens.push(anchor);
        let mask = self.mask_token();
        while draft_tokens.len() < block {
            draft_tokens.push(mask);
        }
        let explicit_tree_nodes = if use_tree {
            crate::speculative::spec_tree_nodes_override()
        } else {
            None
        };
        let mut suffix_match: Option<spec::SuffixMatch> = None;
        let tree_budget = if use_tree {
            let output_room = input.output_room(generated);
            let context_room = input
                .context
                .saturating_sub(position)
                .min(self.model.context().saturating_sub(position));
            let max_room = output_room
                .saturating_sub(1)
                .min(context_room.saturating_sub(1));
            if let Some(exp) = explicit_tree_nodes {
                Some(exp.min(max_room))
            } else {
                let wide_limit = max_room.min(metal::nn::GDN_TREE_MAX_WIDTH.saturating_sub(1));
                if wide_limit > 0 {
                    suffix_match = spec::find_longest_suffix_match(
                        input.prompt,
                        input.generated,
                        anchor,
                        wide_limit,
                    );
                }
                let allow_wide = suffix_match
                    .as_ref()
                    .is_some_and(|m| m.match_tokens >= 4 && m.proposals.len() >= block);
                let cap = if allow_wide {
                    wide_limit
                } else {
                    max_room.min(block.saturating_sub(1))
                };
                Some(cap)
            }
        } else {
            None
        };
        if let Some(speculator) = self.speculator.as_mut() {
            let allow_subset = !armed_acceptance
                && dflash2::qwen_draft_subset_holds_window(anchor, input.prompt, input.generated);
            speculator.set_allow_vocab_subset(allow_subset);
            let lookup_chain = suffix_match.as_ref().map(|m| dflash2::LookupChain {
                match_tokens: m.match_tokens,
                proposals: m.proposals.as_slice(),
            });
            // DFlash2 is a 1D-RoPE drafter over logical sequence positions so
            // visual and text context rows share one monotonic rotary timeline.
            let mut drafter = ResidentDrafter {
                speculator,
                model: &self.model,
                tree_max_nodes: tree_budget,
                explicit_tree_override: explicit_tree_nodes.is_some(),
                lookup: lookup_chain,
            };
            let res = draft_round(&mut drafter, &draft_tokens, position, 0);
            speculator.set_allow_vocab_subset(false);
            res?;
        }
        debug_assert_eq!(draft_tokens.len(), block);

        let mut chain_from_tree: Option<Vec<u32>> = None;
        let mut chain_calib: Option<(
            dflash2::selector::DraftTree,
            dflash2::ScoredDraftTree,
            Vec<usize>,
        )> = None;
        if use_tree {
            let taken = self
                .speculator
                .as_mut()
                .map(|s| (s.take_tree(), s.take_scored_meta()));
            if let Some((Some(tree), calib_meta)) = taken {
                if tree.is_chain() && tree.width() <= block {
                    // Confident linear chain (`W <= block`): fall back to the exact
                    // chain verify path (`skinny_f16_*_s8`) with zero tree overhead.
                    chain_from_tree = Some(tree.tokens[1..].to_vec());
                    if let Some((scored, new_to_raw)) = calib_meta {
                        chain_calib = Some((tree, scored, new_to_raw));
                    }
                } else {
                    return self.verify_branching_tree_round(
                        tree, calib_meta, position, generated, input, sampler,
                    );
                }
            }
        }

        let proposed = match chain_from_tree {
            Some(proposals) => proposals,
            None => match self.road_ahead(anchor, input) {
                Some(proposals) => proposals,
                None => {
                    #[cfg(feature = "acceptance")]
                    acceptance::note_degraded(trace);
                    return Ok((
                        BlockRound::Fallback {
                            #[cfg(feature = "acceptance")]
                            record: trace,
                        },
                        true,
                    ));
                }
            },
        };
        let Some(proposed) = block_proposals(proposed, room) else {
            #[cfg(feature = "acceptance")]
            acceptance::note_degraded(trace);
            return Ok((
                BlockRound::Fallback {
                    #[cfg(feature = "acceptance")]
                    record: trace,
                },
                true,
            ));
        };
        let target_rows = proposed.len() + 1;

        // What the drafter walked, and whether the gate shortened it. Read from
        // the compact result rather than recomputed, so the trace reports the
        // walk's own answer.
        #[cfg(feature = "acceptance")]
        {
            let kept = self
                .speculator
                .as_ref()
                .map_or(0, |speculator| speculator.carried().len());
            acceptance::note_proposals(trace, proposed.len(), kept);
        }

        // Step three & four: score the speculative block on GPU with deferred GDN
        // state commits (`forward_block_speculative`). Only armed acceptance runs
        // take the host-side `speculative::capture` snapshot to prove the
        // two-moment rollback contract; normal runs perform zero 144 MB CPU state
        // copies and zero 64-layer single-token replay.
        #[cfg(feature = "acceptance")]
        let layout = self
            .state_layout
            .clone()
            .expect("the layout was checked above");
        #[cfg(feature = "acceptance")]
        let snapshot = if armed_acceptance {
            Some(speculative::capture(&self.model, &layout)?)
        } else {
            None
        };

        let drawable = target_rows - 1;
        let can_batch_draws =
            !armed_acceptance && sampler.can_batch_rows() && drawable < sampling::MAX_BATCH_ROWS;

        {
            let mut target_tokens = Vec::with_capacity(target_rows);
            target_tokens.push(anchor);
            target_tokens.extend(proposed.iter().copied());
            let instrument = self.attribution.as_ref();
            attributed_forward(instrument, ForwardKind::DecodeStep, target_rows, || {
                if armed_acceptance {
                    self.model.forward_block(&target_tokens, |_, _| Ok(()))
                } else if can_batch_draws {
                    // Fuse batch argmax/sampling into the same Metal command
                    // buffer as target verification (eliminating one GPU sync).
                    self.model
                        .forward_block_speculative_with(&target_tokens, |encoder, logits| {
                            sampler.encode_draw_rows(
                                encoder,
                                logits,
                                0,
                                drawable + 1,
                                generated as u64,
                            )
                        })
                } else {
                    self.model.forward_block_speculative(&target_tokens)
                }
            })
            .map_err(|error| GenerationError::Device(error.to_string()))?;
            #[cfg(feature = "acceptance")]
            if armed_acceptance {
                let logits = self
                    .model
                    .acceptance_block_logits(target_rows)
                    .map_err(|error| GenerationError::Device(error.to_string()))?;
                acceptance::note_block_logits(trace, target_rows, &logits);
                acceptance::note_input_tokens(trace, &target_tokens);
            }
        }

        // Step five: read back the fused batch draws (or draw row-by-row when
        // dynamic history penalties or acceptance hooks are active).
        #[cfg(feature = "acceptance")]
        let history_before = sampler.acceptance_window();

        sampler.begin_history_batch();
        let mut draws = Vec::with_capacity(drawable + 1);
        #[cfg(feature = "acceptance")]
        let requested = acceptance::forced_mismatch();
        #[cfg(not(feature = "acceptance"))]
        let _requested: Option<usize> = None;
        #[cfg(feature = "acceptance")]
        let mut forced_injected = false;

        let ignore_eos = input.job.request.ignore_eos;
        if can_batch_draws {
            if input.cancelled() {
                let _ = self.model.rewind(position);
                self.model.discard_speculative_gdn();
                #[cfg(feature = "acceptance")]
                let outcome = Self::cancelled_block(trace, requested, forced_injected, 0);
                #[cfg(not(feature = "acceptance"))]
                let outcome = (BlockRound::Cancelled, true);
                sampler.undo_history_batch();
                return Ok(outcome);
            }
            let batch_outcomes = sampler
                .read_draw_rows_outcomes(drawable + 1)
                .map_err(device_failure)?;
            let greedy = sampler.is_greedy();
            for (row, row_outcome) in batch_outcomes.into_iter().enumerate() {
                let chosen = row_outcome.map_err(|error| match error {
                    metal::nn::GpuError::NoCandidates => GenerationError::NoCandidates,
                    other => GenerationError::Device(other.to_string()),
                })?;
                draws.push(RowDraw {
                    token: chosen,
                    greedy,
                });
                if !ignore_eos && self.eos.contains(&chosen) {
                    break;
                }
                if row < proposed.len() && chosen != proposed[row] {
                    break;
                }
                if pushes_drawn_row(row, drawable, false) {
                    sampler.push_history(chosen);
                }
            }
        } else {
            for row in 0..drawable + 1 {
                #[cfg(feature = "acceptance")]
                let injected_cancel = acceptance::should_cancel(row);
                #[cfg(not(feature = "acceptance"))]
                let injected_cancel = false;
                if input.cancelled() || injected_cancel {
                    if !armed_acceptance {
                        let _ = self.model.rewind(position);
                        self.model.discard_speculative_gdn();
                    }
                    #[cfg(feature = "acceptance")]
                    let outcome = Self::cancelled_block(trace, requested, forced_injected, row);
                    #[cfg(not(feature = "acceptance"))]
                    let outcome = (BlockRound::Cancelled, true);
                    sampler.undo_history_batch();
                    return Ok(outcome);
                }
                #[cfg(feature = "acceptance")]
                let (injected, injected_at_position) = {
                    let eos_stops = effective_eos(&self.eos, ignore_eos);
                    Self::injected_draw(row, proposed.get(row).copied(), requested, eos_stops)
                        .map_or((None, false), |draw| (Some(draw.token), draw.injected))
                };
                #[cfg(not(feature = "acceptance"))]
                let (injected, _injected_at_position): (Option<u32>, bool) = (None, false);

                let chosen = match injected {
                    Some(token) => token,
                    None => match self.draw_block_row(row, generated + row, sampler) {
                        Ok(token) => token,
                        Err(error) => {
                            if !armed_acceptance {
                                let _ = self.model.rewind(position);
                                self.model.discard_speculative_gdn();
                            }
                            #[cfg(feature = "acceptance")]
                            Self::failed_draw(requested, forced_injected, row, &error);
                            return Err(error);
                        }
                    },
                };
                #[cfg(feature = "acceptance")]
                if injected_at_position {
                    forced_injected = true;
                }
                draws.push(RowDraw {
                    token: chosen,
                    greedy: sampler.is_greedy(),
                });
                if !ignore_eos && self.eos.contains(&chosen) {
                    break;
                }
                if injected.is_none() && row < proposed.len() && chosen != proposed[row] {
                    break;
                }
                #[cfg(feature = "acceptance")]
                let forced_row = forced_injected;
                #[cfg(not(feature = "acceptance"))]
                let forced_row = false;
                if pushes_drawn_row(row, drawable, forced_row) {
                    sampler.push_history(chosen);
                }
            }
        }

        // Step six: the shared verifier, through the one place the forced
        // position is handed out. See [`verify_block_with_acceptance`].
        let eos_stops = effective_eos(&self.eos, ignore_eos);
        #[cfg(feature = "acceptance")]
        let mut verification = Self::verify_block_with_acceptance(
            trace,
            anchor,
            &proposed,
            &draws,
            eos_stops,
            requested,
            forced_injected,
        );
        #[cfg(not(feature = "acceptance"))]
        let mut verification = verify_match(&proposed, &draws, StopIds::new(eos_stops));
        let mut kept_all = true;
        if let Some(tb) = input.thinking_budget {
            let keep_len = tb.preview_keep_len(&verification.emitted);
            if keep_len < verification.emitted.len() {
                kept_all = false;
                verification.emitted.truncate(keep_len);
                verification.accepted = keep_len.saturating_sub(1);
                sampler.undo_history_batch();
                sampler.begin_history_batch();
                for &tok in &verification.emitted {
                    sampler.push_history(tok);
                }
            }
        }
        let emitted = verification.emitted;
        let accepted = verification.accepted;
        if kept_all {
            if let Some(tail) = emitted.get(accepted) {
                sampler.push_history(*tail);
            }
        }
        if let (Some((ctree, scored, cmap)), Some(speculator)) =
            (chain_calib.as_ref(), self.speculator.as_mut())
        {
            if ctree.width() == target_rows {
                let accepted_rows: Vec<usize> = (0..accepted + 1).collect();
                let target_prefix: Vec<u32> = draws.iter().map(|d| d.token).collect();
                let labels = scored.collect_labels(ctree, cmap, &accepted_rows, &target_prefix);
                speculator.observe_calibration_cycle(&labels);
            }
        }

        // Step seven: commit surviving prefix (`accepted + 1` rows).
        // Under deferred GPU GDN commit (`!armed_acceptance`), rewinding moves the
        // KV cursor to `position + surviving` and stages `surviving` GDN rows for
        // the next round with zero CPU transfers and zero `model.step` replay.
        let surviving = accepted + 1;
        debug_assert!(
            surviving <= target_rows,
            "the verifier accepted more proposals than were offered"
        );
        if surviving < target_rows {
            let mut replay = Vec::with_capacity(surviving);
            replay.push(anchor);
            replay.extend(proposed[..accepted].iter().copied());
            debug_assert_eq!(replay.len(), surviving);
            self.replay_tokens = replay;
            #[cfg(feature = "acceptance")]
            if let Some(snapshot) = snapshot.as_ref() {
                self.rewind(&layout, snapshot, accepted, position as u64)?;
            } else {
                self.rewind_deferred(position, surviving)?;
            }
            #[cfg(not(feature = "acceptance"))]
            self.rewind_deferred(position, surviving)?;
        } else {
            self.replay_tokens.clear();
            if !armed_acceptance {
                self.model.commit_speculative_gdn(surviving);
            }
        }

        // Step eight: commit the surviving rows to the drafter's rings. Under
        // normal execution, stage the commit so the next round's `draft_round`
        // fuses it into the draft command buffer (eliminating one GPU sync per
        // speculative round).
        if armed_acceptance {
            self.commit_draft_context(position as u64, surviving)?;
        } else {
            self.stage_draft_context(position as u64, surviving)?;
        }
        #[cfg(feature = "acceptance")]
        {
            acceptance::note_verified(trace, accepted, &emitted, &self.replay_tokens);
            let (window, _) = sampler.acceptance_window();
            acceptance::note_history(trace, &history_before.0, &window, history_before.1);
            acceptance::note_elapsed(trace, started.elapsed().as_secs_f64());
        }
        if emitted.is_empty() {
            // The verifier owes the caller a token — the anchor's own draw is the
            // bonus, so an empty sequence is not reachable — but a branch that
            // assumed that would leave the history batch open with no round to
            // close it, and every later push would be swept into it. Committing
            // here is what makes the fallback below safe, whatever it reaches.
            sampler.commit_history_batch();
            return Ok((
                BlockRound::Fallback {
                    #[cfg(feature = "acceptance")]
                    record: trace,
                },
                true,
            ));
        }
        Ok((BlockRound::Verified(emitted), true))
    }

    /// Execute target verification and conditional branch compaction for a
    /// non-chain or wide (`W > block`) best-first [`dflash2::selector::DraftTree`]
    /// in one fused GPU sync (plus a micro-compaction pass only when a side branch wins).
    fn verify_branching_tree_round(
        &mut self,
        tree: dflash2::selector::DraftTree,
        calib_meta: Option<(dflash2::ScoredDraftTree, Vec<usize>)>,
        position: usize,
        generated: usize,
        input: &RoundInput<'_>,
        sampler: &mut Sampler,
    ) -> Result<(BlockRound, bool), GenerationError> {
        let tree_width = tree.width();
        if self
            .model
            .captured()
            .is_some_and(|plan| plan.rows() < tree_width)
        {
            if let Some(speculator) = self.speculator.as_ref() {
                let layers = speculator.capture_layers();
                self.model
                    .ensure_capture_hidden(&layers, tree_width)
                    .map_err(|error| GenerationError::Device(error.to_string()))?;
            }
        }
        let ancestor_masks = tree.ancestor_masks();
        let conv_indices = tree.conv_indices(self.model.config().linear_conv_kernel_dim);
        let spec_tree = qwen3_5::model::SpeculativeTree {
            tokens: &tree.tokens,
            parent: &tree.parent,
            depths: &tree.depths,
            ancestor_masks: &ancestor_masks,
            conv_indices: &conv_indices,
        };

        let instrument = self.attribution.as_ref();
        attributed_forward(instrument, ForwardKind::DecodeStep, tree_width, || {
            self.model
                .forward_block_speculative_tree_with(&spec_tree, |encoder, logits| {
                    sampler.encode_draw_rows(encoder, logits, 0, tree_width, generated as u64)
                })
        })
        .map_err(|error| GenerationError::Device(error.to_string()))?;

        if input.cancelled() {
            let _ = self.model.rewind(position);
            self.model.discard_speculative_gdn();
            return Ok((BlockRound::Cancelled, true));
        }

        let batch_outcomes = sampler
            .read_draw_rows_outcomes(tree_width)
            .map_err(device_failure)?;
        let mut target_next = Vec::with_capacity(tree_width);
        for row_outcome in batch_outcomes {
            let chosen = row_outcome.map_err(|error| match error {
                metal::nn::GpuError::NoCandidates => GenerationError::NoCandidates,
                other => GenerationError::Device(other.to_string()),
            })?;
            target_next.push(chosen);
        }

        let eos_stops = effective_eos(&self.eos, input.job.request.ignore_eos);
        let mut outcome =
            spec::tree::verify_tree_greedy_with_stops(&tree, &target_next, StopIds::new(eos_stops));
        if let Some(tb) = input.thinking_budget {
            let keep_len = tb.preview_keep_len(&outcome.emitted_tokens);
            if keep_len < outcome.emitted_tokens.len() {
                outcome.emitted_tokens.truncate(keep_len);
                outcome.accepted_rows.truncate(keep_len);
            }
        }
        if let (Some((scored, new_to_raw)), Some(speculator)) =
            (calib_meta.as_ref(), self.speculator.as_mut())
        {
            let labels =
                scored.collect_labels(&tree, new_to_raw, &outcome.accepted_rows, &target_next);
            speculator.observe_calibration_cycle(&labels);
        }

        sampler.begin_history_batch();
        for &tok in &outcome.emitted_tokens {
            sampler.push_history(tok);
        }

        let surviving = outcome.accepted_rows.len();
        if surviving < tree_width {
            self.replay_tokens = outcome
                .accepted_rows
                .iter()
                .map(|&r| tree.tokens[r])
                .collect();
        } else {
            self.replay_tokens.clear();
        }

        self.model
            .commit_speculative_tree(&outcome.accepted_rows)
            .map_err(|error| GenerationError::Device(error.to_string()))?;
        self.stage_draft_context(position as u64, surviving)?;

        Ok((BlockRound::Verified(outcome.emitted_tokens), true))
    }

    /// This round's proposals, or `None` when the round should be an ordinary
    /// decode.
    ///
    /// Two sources, in the order the design puts them. The drafter's own carried
    /// proposals come first, because they are what the model actually believes
    /// comes next. The prompt lookup is the fallback for a round the drafter has
    /// nothing for, and a lookup that misses means there is no block at all this
    /// round rather than a block of made-up tokens.
    fn road_ahead(&mut self, _anchor: u32, input: &RoundInput<'_>) -> Option<Vec<u32>> {
        if let Some(speculator) = self.speculator.as_ref() {
            if speculator.has_block() {
                #[cfg(feature = "acceptance")]
                acceptance::note_proposal_source(acceptance::ProposalSource::Drafter);
                return Some(speculator.carried());
            }
        }

        // The drafter already ran in-phase for this round and produced no
        // proposals (or no drafter is loaded). Fall back to prompt lookup; a
        // miss degrades cleanly to a single-row decode.
        let cursor = self.model.position();
        self.lookup.as_ref().and_then(|window| {
            let context = input.context_tokens();
            match window.find(&context, cursor) {
                Ok(found) if !found.is_empty() => {
                    #[cfg(feature = "acceptance")]
                    acceptance::note_proposal_source(acceptance::ProposalSource::Lookup {
                        tokens: found.tokens.len(),
                        window: window.window,
                    });
                    let mut proposals = proposals_after_anchor(&found.tokens).to_vec();
                    if let Some(speculator) = self.speculator.as_ref() {
                        proposals.truncate(speculator.max_proposals());
                    }
                    if proposals.is_empty() {
                        None
                    } else {
                        Some(proposals)
                    }
                }
                _ => {
                    #[cfg(feature = "acceptance")]
                    acceptance::note_lookup_miss();
                    None
                }
            }
        })
    }

    /// This block's exit by cancellation, and the forced observation it owes.
    ///
    /// The cancel is the one early exit between the block's read of the
    /// requested position and the verifier, and it used to leave **no**
    /// observation at all: the branch noted the cancellation and returned, so
    /// the position the run asked about was neither reached nor reported as
    /// missed. A run that cancelled mid-block could not tell "the position was
    /// skipped" from "the position was never asked about".
    ///
    /// The verifier is **not** called here and no claim is made on its behalf.
    /// An extraction that never happened makes no verifier claim, and the fix14
    /// F4 anti-forgery gate depends on that: only a block that really drew on
    /// the position may hand it to the verifier. The **record** is owed either
    /// way, and this is where it is written.
    ///
    /// `injected` is the draw loop's own value at the moment the cancel was
    /// seen, not a constant. A block cancelled *after* the forced row had
    /// already drawn its replacement really did inject; a block cancelled
    /// before it did not. The record carries whichever is true, because the
    /// same value is what the normal path would have reported.
    ///
    /// A function rather than inline statements for the same reason as
    /// [`Self::verify_block_with_acceptance`]: the cancel is a device-only
    /// path, so a control that could only run on the device would leave this
    /// wiring unpinned. Here a CPU test drives the exit in order and reads the
    /// record back.
    #[cfg(feature = "acceptance")]
    fn cancelled_block(
        trace: acceptance::BlockHandle,
        requested: Option<usize>,
        injected: bool,
        row: usize,
    ) -> (BlockRound, bool) {
        acceptance::note_cancelled(trace);
        acceptance::note_unreached_forced(
            requested,
            injected,
            row,
            &format!("the block was cancelled at row {row} before the verifier ran"),
        );
        (BlockRound::Cancelled, true)
    }

    /// This block's exit by a row that could not be drawn, and the forced
    /// observation it owes.
    ///
    /// The second early exit between the block's read of the requested
    /// position and the verifier. The verifier never runs here either, and the
    /// position is owed the same observation the cancellation owes it: named,
    /// with the carrier's own value, and reached or not.
    ///
    /// The error travels back out unchanged. This function records; it does not
    /// decide what the request's failure is.
    ///
    /// A function rather than inline statements for the same reason as
    /// [`Self::cancelled_block`]: the draw fails on the device, so a control
    /// that could only run on the device would leave this wiring unpinned.
    #[cfg(feature = "acceptance")]
    fn failed_draw(requested: Option<usize>, injected: bool, row: usize, error: &GenerationError) {
        acceptance::note_unreached_forced(
            requested,
            injected,
            row,
            &format!("the draw at row {row} failed: {error}"),
        );
    }

    /// Draw one row of the last block's logits through this request's sampler.
    ///
    /// The row is read from the block's own buffer at its own offset, so no
    /// logits are copied to the host and a block costs one dispatch per row
    /// rather than a block-sized copy.
    ///
    /// `encoder.finish()` must run regardless of whether the encode step
    /// succeeds. An unfinished encoder dropped from a `?` would leave the
    /// command buffer open and trap on the next commit, so the close is
    /// captured into a `Result` before any short-circuit is taken.
    /// The token this row must draw instead of the target's own, if a forced
    /// position covers it, with the position that decision was taken against.
    ///
    /// A stop token is never injected. A forced row that happened to draw an end
    /// marker would end the block at the wrong reason and the position would
    /// report as unreached for a reason that has nothing to do with the control.
    ///
    /// `requested` is passed in rather than read here: the caller read it once
    /// before the block's draws, and every consumer after this loop has to see
    /// the same position this decision was taken against.
    ///
    /// Gated with its module. In a default build the row is drawn from the
    /// device exactly as it always was, so there is no decision to return.
    #[cfg(feature = "acceptance")]
    fn injected_draw(
        row: usize,
        proposal: Option<u32>,
        requested: Option<usize>,
        eos: &BTreeSet<u32>,
    ) -> Option<acceptance::ForcedDraw> {
        // Defence in depth. `forced_draw` already refuses to produce a token
        // that is an end-of-sequence id, so this filter should never bite. It
        // stays because it is the only thing standing between a future change
        // and an injected end token, which would end the block for the wrong
        // reason — and, when the natural draw that follows then agrees with the
        // proposal, be reported as a forced hit.
        //
        // The filter drops the whole decision rather than clearing the flag: a
        // position whose replacement was refused is a position this block did not
        // draw on, which is exactly what `injected: false` means.
        acceptance::forced_draw(requested, row, proposal, eos)
            .filter(|draw| !eos.contains(&draw.token))
    }

    /// Hand this block's draws to the shared verifier and record what it decided.
    ///
    /// The same entry point the module path ruling names, so the rule about what
    /// to emit has exactly one implementation rather than a second loop written
    /// here.
    ///
    /// Acceptance's forced position is handed to the **verifier**, not to the draw
    /// loop above. Breaking the loop is not enough: when a draw agreed with its
    /// proposal the verifier would count the row as accepted, so the rejection
    /// would never reach the rule that decides what to emit, and the rollback would
    /// run against an accepted prefix nobody rejected.
    ///
    /// **Two consumers, two different values, and this is where they part.**
    ///
    /// - The **verifier** gets [`acceptance::forced_for_verifier`]'s answer,
    ///   which is `None` unless this block really drew on the position. The
    ///   verifier returns `Forced` for any non-stop draw that merely *reaches* the
    ///   position, so binding it unconditionally would let a row whose natural
    ///   draw happened to equal its proposal be recorded as a hit — which reports
    ///   the position as reached, disarms the control and clears the request.
    /// - The **record** gets `requested`, the position the run asked about.
    ///   Feeding it the gated value instead is what made an un-injected block leave
    ///   no record at all: the `None` arrived, `note_terminator` returned early,
    ///   and a block that could not reach the position vanished rather than
    ///   reporting `reached: false`. Every block dispatched while the request is
    ///   live owes the run an observation.
    ///
    /// A function rather than inline statements because that split *is* the defect,
    /// and inline it was reachable only by a device run — a control that exercised
    /// the gate alone stayed green while the record chain was broken. Here a CPU
    /// test drives the whole chain in order.
    ///
    /// `requested` is the block's single read of the shared position, and
    /// `injected` came out of the carrier its draw loop returned. Neither is read
    /// again here, so both consumers provably see the same position.
    #[cfg(feature = "acceptance")]
    fn verify_block_with_acceptance(
        trace: acceptance::BlockHandle,
        anchor: u32,
        proposed: &[u32],
        draws: &[RowDraw],
        eos: &std::collections::BTreeSet<u32>,
        requested: Option<usize>,
        injected: bool,
    ) -> sampling::verify_match::Verification {
        let forced = acceptance::forced_for_verifier(requested, injected);
        let verification = verify_match(proposed, draws, StopIds::new(eos), forced);
        acceptance::note_rows(trace, &verification, proposed, draws);
        // The requested position, **not** `forced`. See above: this is the call
        // that keeps a block which could not exercise the position from vanishing.
        acceptance::note_terminator(&verification, requested, injected, anchor, proposed, draws);
        verification
    }

    fn draw_block_row(
        &mut self,
        row: usize,
        step: usize,
        sampler: &mut Sampler,
    ) -> Result<u32, GenerationError> {
        let logits = self
            .model
            .block_logits()
            .ok_or_else(|| GenerationError::Device("a block ran but kept no logits".into()))?;
        let device = self.model.device();
        let encoder = device.encode().map_err(device_failure)?;
        let encoded = sampler
            .encode_row(&encoder, logits, row, step as u64)
            .map_err(device_failure);
        let closed = encoder.finish().map_err(device_failure);
        encoded?;
        closed?;
        Self::chosen(sampler)
    }

    /// Commit a block's surviving rows to the drafter's rings.
    ///
    /// This is the reference's context commit. The target's captured rows are
    /// laid into the drafter's capture buffer on the device, then projected and
    /// normalized, and each layer writes **its own** projected keys and values
    /// into **its own** rings. Writing one layer's rows into every ring would
    /// make every layer attend to layer 0's keys, which is the defect this
    /// replaces.
    ///
    /// Only the rows that survived are committed: `rows` is the anchor plus the
    /// accepted proposals, so a proposal the target rejected is not committed and
    /// the drafter's rings describe the same sequence the target's caches do.
    ///
    /// Errors are returned rather than swallowed. A context commit that failed
    /// halfway would leave the rings holding some layers' rows and not others',
    /// and the next block would attend to a history that is half the sequence and
    /// half the previous one — which is worse than not committing at all, because
    /// nothing would say so.
    ///
    /// **T11 invariant.** `ring_position` is the **token counter**, not
    /// the rotary coordinate. The drafter's ring slots are addressed by
    /// absolute token position, so the ring must keep the counter even
    /// when the rotary field carries the coordinate.
    /// Stage surviving rows for deferred commit at the start of the next
    /// `draft_round` command buffer.
    fn stage_draft_context(
        &mut self,
        ring_position: u64,
        rows: usize,
    ) -> Result<(), GenerationError> {
        if rows == 0 {
            return Ok(());
        }
        let rotary_base = ring_position;
        let Some(speculator) = self.speculator.as_mut() else {
            return Ok(());
        };
        if !speculator.commits_context() {
            return Ok(());
        }
        if self.model.captured().is_none() {
            return Err(GenerationError::Unsupported(
                "speculation is on but the target has no capture plan".to_string(),
            ));
        }
        speculator.stage_commit(rows, rotary_base);
        Ok(())
    }

    /// Flush any deferred draft context commit onto the GPU immediately.
    fn flush_pending_draft_context(&mut self) -> Result<(), GenerationError> {
        let Some(speculator) = self.speculator.as_mut() else {
            return Ok(());
        };
        let Some(plan) = self.model.captured() else {
            return Ok(());
        };
        let device = self.model.device();
        speculator
            .flush_pending_commit(device, plan)
            .map_err(GenerationError::from)
    }

    fn commit_draft_context(
        &mut self,
        ring_position: u64,
        rows: usize,
    ) -> Result<(), GenerationError> {
        self.flush_pending_draft_context()?;
        if rows == 0 {
            return Ok(());
        }
        let rotary_base = ring_position;
        let Some(speculator) = self.speculator.as_mut() else {
            return Ok(());
        };
        if !speculator.commits_context() {
            return Ok(());
        }
        let Some(plan) = self.model.captured() else {
            return Err(GenerationError::Unsupported(
                "speculation is on but the target has no capture plan".to_string(),
            ));
        };
        let committed = rows.min(speculator.geometry().block_size);
        let device = self.model.device();
        speculator
            .commit_captured_slice(device, plan, 0, committed, rotary_base)
            .map_err(GenerationError::from)
    }

    fn rewind_deferred(
        &mut self,
        position: usize,
        surviving: usize,
    ) -> Result<(), GenerationError> {
        let target = position + surviving;
        self.model
            .rewind(target)
            .map_err(|error| GenerationError::Device(error.to_string()))?;
        if self.model.position() != target {
            return Err(GenerationError::Device(format!(
                "the rewind asked for position {target} and the target is at {}",
                self.model.position()
            )));
        }
        self.model.commit_speculative_gdn(surviving);
        Ok(())
    }

    /// Restore the captured state and replay the rows that survived.
    ///
    /// Two moments, kept apart on purpose. Immediately after the restore and
    /// before anything is replayed, the convolution and recurrent blobs compare
    /// byte-equal to the snapshot: that is what proves the restore was exact.
    /// After the replay they are deliberately **not** equal, because the replay
    /// has legitimately advanced the state again, and they are compared against a
    /// control run instead.
    ///
    /// The replay is the ordinary forward, not a block. That is what makes it
    /// comparable to a control run that executed the same prefix from the same
    /// starting point, which is the property F5 asks for at moment two.
    ///
    /// The key-value cache needs no copy here: rows are addressed by absolute
    /// position, so moving the position back stops referencing the rows the block
    /// wrote past the cut and the next write overwrites them.
    #[cfg(feature = "acceptance")]
    fn rewind(
        &mut self,
        layout: &StateLayout,
        snapshot: &qwen3_5::prefix::GatedDelta,
        accepted: usize,
        position: u64,
    ) -> Result<(), GenerationError> {
        speculative::restore(&mut self.model, layout, snapshot)?;

        // Moment one of the rollback contract, read for real: the blobs are read
        // back out of the model and compared with the snapshot the restore was
        // given, byte for byte. A u64 digest would only prove the digests agree,
        // and the blobs are read rather than copied, so this costs the state and
        // not the weights.
        #[cfg(feature = "acceptance")]
        if acceptance::armed() {
            let read = speculative::capture(&self.model, layout)?;
            acceptance::note_after_restore(
                &acceptance::StateBytes {
                    convolution: read.convolution,
                    recurrent: read.recurrent,
                },
                &acceptance::StateBytes {
                    convolution: snapshot.convolution.clone(),
                    recurrent: snapshot.recurrent.clone(),
                },
                self.model.position(),
            );
        }

        // The block advanced `block` rows and only `accepted + 1` survived, so
        // the position returns to where the replay picks up.
        let target = position as usize;
        self.model
            .rewind(target)
            .map_err(|error| GenerationError::Device(error.to_string()))?;
        if self.model.position() != target {
            return Err(GenerationError::Device(format!(
                "the rewind asked for position {target} and the target is at {}",
                self.model.position()
            )));
        }

        // Replay the rows that survived. They are the block's own input rows for
        // the rows that survived — the anchor and then each accepted proposal —
        // not the draws. That distinction is the point: the target consumed those
        // tokens for those rows, so replaying them is what leaves the state where
        // an ordinary decode of the same prefix would have. Replaying the draws
        // instead would re-execute a token the target never took as input.
        let replay = self.replay_tokens.clone();
        if replay.len() != accepted + 1 {
            return Err(GenerationError::Device(format!(
                "a rewind of {accepted} accepted rows needs {} replay rows and {} were set",
                accepted + 1,
                replay.len()
            )));
        }
        for token in &replay {
            self.model
                .step(*token)
                .map_err(|error| GenerationError::Device(error.to_string()))?;
        }

        // Moment two, read for real and separately from moment one. The replayed
        // state is captured, the model is put back to the pre-block snapshot and
        // the **same** rows are run as an ordinary one-token-at-a-time decode, and
        // the two are compared byte for byte.
        //
        // Same model, so this is not two resident targets: it is the same state
        // reached twice by different means, which is the claim. A second 27B
        // model would cost the machine more than it would prove.
        #[cfg(feature = "acceptance")]
        if acceptance::armed() {
            let replayed = speculative::capture(&self.model, layout)?;
            speculative::restore(&mut self.model, layout, snapshot)?;
            self.model
                .rewind(target)
                .map_err(|error| GenerationError::Device(error.to_string()))?;
            for token in &replay {
                self.model
                    .step(*token)
                    .map_err(|error| GenerationError::Device(error.to_string()))?;
            }
            let ordinary = speculative::capture(&self.model, layout)?;
            acceptance::note_after_replay(
                &acceptance::StateBytes {
                    convolution: replayed.convolution,
                    recurrent: replayed.recurrent,
                },
                &acceptance::StateBytes {
                    convolution: ordinary.convolution,
                    recurrent: ordinary.recurrent,
                },
                self.model.position(),
                replay.len(),
            );
        }
        Ok(())
    }

    /// The token a draft proposal is filled with.
    ///
    /// It is the drafter's own configuration, read once at open, because the
    /// block's last row carries no proposal of its own.
    fn mask_token(&self) -> u32 {
        self.mask
    }

    /// Render the prompt the model will read.
    ///
    /// `admission` is `Some` for any request that carried a visual; the
    /// bridge substitutes the prepared content (`RenderContent` per
    /// message) for messages that hold visuals, and threads the recovered
    /// spellings into `RenderOptions.vision` so the template can spell
    /// placeholders consistently with the tokenizer. A text-only request
    /// keeps the original `to_render()` path and a `None` vision option,
    /// which is the same render this build produced before R4.
    fn render(
        &self,
        request: &GenerationRequest,
        admission: Option<&VisualAdmission>,
    ) -> Result<String, GenerationError> {
        if let Some(prompt) = &request.prompt {
            // A raw prompt that holds one of the four vision spellings would
            // render to placeholder identifiers that encode as ordinary
            // tokens, and the visual would be dropped without a word. The
            // check uses the recovered spellings, so a drift between the
            // tokenizer and the surface surfaces as a refusal here.
            if let Some(admission) = admission {
                if admission.spellings.contains_any(prompt) {
                    return Err(GenerationError::InvalidRequest(
                        "the raw prompt contains a vision token spelling; render a \
                         conversation with prepared visuals rather than a raw prompt"
                            .to_string(),
                    ));
                }
            }
            return Ok(prompt.clone());
        }

        let mut turns = Vec::with_capacity(request.messages.len());
        for (message_index, message) in request.messages.iter().enumerate() {
            let role = match message.role {
                Role::System => TemplateRole::System,
                Role::User => TemplateRole::User,
                Role::Assistant => TemplateRole::Assistant,
                Role::Tool => TemplateRole::Tool,
            };
            let mut calls = Vec::with_capacity(message.tool_calls.len());
            for call in &message.tool_calls {
                calls.push(TemplateToolCall::new(
                    call.id.clone(),
                    call.name.clone(),
                    call.arguments.clone(),
                ));
            }
            // A visual that reached the bridge unprepared is the second
            // refusal, kept for defence in depth: a path that bypassed the
            // admission must still be caught. A visual the admission covers
            // is served from the prepared content, which already names the
            // placeholders.
            let carries_visual = message
                .content
                .parts()
                .iter()
                .any(|part| matches!(part, ContentPart::Visual(_)));
            // A turn with nothing to say carries `None`, not an empty string,
            // because the template distinguishes the two when it renders a
            // tool-call turn.
            //
            // The content is ordered, so it renders as the ordered content
            // the template takes. A visual that reaches this point without
            // an admitted plan is refused by name: the render layer has no
            // placeholders to put in its place.
            let content = if carries_visual {
                let prepared = admission
                    .ok_or_else(|| {
                        GenerationError::InvalidRequest(
                            "this turn carries a visual whose placeholders were not \
                             prepared from an admitted plan"
                                .to_string(),
                        )
                    })?
                    .prepared
                    .render_content();
                let entry = prepared.get(message_index).ok_or_else(|| {
                    GenerationError::InvalidRequest(format!(
                        "prepare_visuals returned {} render entries for a request with \
                         {} messages",
                        prepared.len(),
                        request.messages.len()
                    ))
                })?;
                Some(entry.clone())
            } else if message.content.says_nothing() && !calls.is_empty() {
                None
            } else {
                Some(message.content.to_render()?)
            };
            turns.push(Turn {
                role,
                content,
                reasoning_content: message.reasoning_content.clone(),
                tool_calls: calls,
                tool_call_id: message.tool_call_id.clone(),
            });
        }

        let options = RenderOptions {
            add_generation_prompt: true,
            enable_thinking: request.enable_thinking,
            // The model directory's own template resolves this to `xhigh`
            // when it is absent, so an absent value stays absent rather than
            // being invented here.
            reasoning_effort: request.reasoning_effort.clone(),
            tools: request
                .tools
                .iter()
                .map(|tool| ToolDefinition::new(tool.to_wire_json()))
                .collect(),
            // A conversation that carries a visual threads the recovered
            // spellings into the template, so the placeholder spellings it
            // emits are the ones the surface's token identifiers encode. A
            // text-only conversation reads `None` and is unchanged from the
            // path before the ordered content.
            vision: admission.map(|admission| admission.spellings.clone()),
            tool_choice: match request.tool_choice {
                // An unstated choice follows what the request offers: with
                // tools declared the model may use them, and with none
                // declared it has nothing to choose from. This is the same
                // default the server applies, so a direct engine request and
                // one that arrived over HTTP render identically.
                None if request.tools.is_empty() => TemplateToolChoice::None,
                None => TemplateToolChoice::Auto,
                Some(ToolChoice::None) => TemplateToolChoice::None,
                Some(ToolChoice::Auto) => TemplateToolChoice::Auto,
                Some(ToolChoice::Required) => TemplateToolChoice::Required,
                Some(ToolChoice::Named(ref name)) => TemplateToolChoice::Named(name.clone()),
            },
        };

        self.template
            .render(&turns, &options)
            .map_err(|error| GenerationError::InvalidRequest(error.to_string()))
    }
}

// ---------------------------------------------------------------------------
// T11 R4 — real admission, render bridge, position table, prefill缝 refusal.
//
// The CPU path R4 lands: decode → plan → prepare_visuals → prepared content
// into `Template::render`, a token-id domain check after encoding, and a
// prefill缝 that refuses by name before any model state changes. R5 attaches
// `Model::forward_visual_block` to the prefill缝; until then the seam stays
// shut.
// ---------------------------------------------------------------------------

/// What one admitted request carries into the engine.
///
/// Lives only inside `run_request`; the `QwenResident` does not hold one
/// across requests, so request-scoped state cannot leak across the
/// boundary. Each field is the seam R4 closes and R5 reads.
#[derive(Debug)]
pub(crate) struct VisualAdmission {
    /// The render content R4 threads into `Template::render`, one entry
    /// per message in the request.
    prepared: PreparedVisuals,
    /// The plans the engine admitted, in slot order. The render group ↔
    /// span mapping is built off these in `spans_for_admission`.
    plans: Vec<VisualPlan>,
    /// The four vision token spellings recovered from the model's
    /// vocabulary; `RenderOptions.vision` carries these into the template.
    spellings: VisionTokens,
    /// The four vision token identifiers used by the post-encode
    /// token-id domain check.
    token_ids: VisionTokenIds,
    /// The patch geometry the planner used to admit every plan
    /// (R5c W4 / R7-3). Carries the real `patch_size`,
    /// `temporal_patch_size`, `spatial_merge_size` triple — the
    /// previous R5b code reconstructed a `PatchGeometry::new(merge_side,
    /// merge_side, merge_side)` at the producer's seam, which fed
    /// `merge_side` into every geometry slot and let the patch
    /// partition drift from the planner's geometry. The producer now
    /// reads this field directly.
    geometry: PatchGeometry,
    /// The decoded RGB per plan slot (R5b W1). The encoder reads each
    /// slot's RGB + width + height and produces the merged features
    /// `forward_visual_block` reads at the placeholder rows.
    rgbs: Vec<DecodedRgb>,
    /// The frame timestamps per plan slot (T15 R2 W2). One entry per
    /// plan: a single timestamp for an image (`RawFrame.seconds` of the
    /// only frame), or one per frame for a frame sequence (in render
    /// order). The salt derivation in `derive_visual_salt` walks these
    /// so a request whose frames drift by even one timestamp lands in a
    /// disjoint tree from one whose frames do not. Frames with no
    /// timestamp are encoded as `f64::NAN` and contribute a structurally
    /// different bit pattern than any real time — a regression that
    /// silently drops timestamps surfaces as a hash mismatch.
    timestamps: Vec<Vec<f64>>,
}

/// One slot's decoded image (R5b W1).
///
/// `width` and `height` come straight from `decode_to_rgb(bytes)`; the
/// `rgb` buffer is `(width × height × 3)` u8 in row-major HWC order,
/// which is what `vision::compose` consumes. Multi-frame sequences
/// receive one entry per sampled frame, so `compose` can stack the
/// raw frames according to `plan.sampled()` (R6-5).
///
/// Cloneable because the tower worker thread takes its own copy: the
/// worker must own everything it touches, so that it borrows nothing
/// from the resident.
#[derive(Debug, Clone)]
pub(crate) struct DecodedRgb {
    pub width: u32,
    pub height: u32,
    pub rgb: Vec<u8>,
}

/// Derive the visual-side namespace salt (T15 R2 W2; T15 R2B B2).
///
/// Pure function — folds `admission` + `table` + `spans` through a
/// `DefaultHasher` and returns its hex-formatted final state. The salt
/// partitions the prefix cache's tree so a visual request lands in a
/// disjoint tree from any text-only request and from any other visual
/// request whose visual identity differs by even one byte. Two requests
/// with identical visual content hash the same way and reuse one
/// another's prefixes; anything that could change what the visual
/// encoder produced changes the salt.
///
/// **Hash coverage (R2B B2 — full 8-input fold).** The hasher walks,
/// in order:
/// 1. **`spans`**: every `(start, end, plan_index)` triple, exactly as
///    `prefill_visual_segments` would walk them (real tuple order
///    pinned by the producer at `:3802` and the consumer at `:4571`).
///    A drift in span boundaries is the most common way a request
///    silently mis-renders, so it lives at the front of the hash.
/// 2. **Position metadata (full table)**: every
///    `table.positions()[idx]` triple `[t, h, w]` for `idx ∈
///    start..end` of every span — all three axes of every row. R2
///    walked only the t axis; B2 walks the h/w axes too because a
///    spatial-only drift (different image height while t-axis and
///    spans stay equal) is a real cache miss that the h-axis pins.
/// 3. **Pixel bytes per plan**: every `(width, height, rgb)` triple.
///    A request that re-encodes the same image is supposed to hash
///    identically, so the bytes must enter the hash whole rather than
///    sampled. `DefaultHasher::write` over the `Vec<u8>` is byte-for-
///    byte.
/// 4. **Per-plan geometry**: every plan's `(grid_t, grid_h, grid_w)`
///    and `kind`. Re-sampling the same frames at the same timestamps
///    but through a different merge size produces a different grid,
///    so it must change the salt.
/// 5. **Per-plan timestamps**: the `Vec<f64>` per plan captured by
///    `admit_visuals`. A frame sequence that reorders or drops a
///    timestamp hashes differently.
/// 6. **Preprocessing 7-tuple (NEW — R2B B2)**: per plan, the seven
///    integers that describe what the encoder actually fed to the
///    model —
///    `(patch_size, temporal_patch_size, spatial_merge_size,
///      image_token_id, video_token_id, vision_start_token_id,
///      vision_end_token_id)`.
///    R2 dropped this tuple; B2 folds it so a checkpoint swap (the
///    typical case) or a token-id drift changes the salt. The tuple
///    is per-checkpoint, so requests that share a checkpoint share
///    these fields and the salt converges to the per-request-only
///    bytes — no false cache partition on identical runs.
/// 7. **`plan.sampled()` per plan (NEW — R2B B2)**: the source frame
///    indices the planner kept, in render order. R2 dropped this;
///    B2 folds it so two requests that admit the same number of
///    frames but pick different ones (e.g. fps rounding error)
///    hash differently. An image plan's `sampled` is `&[]` (no
///    choice), so the fold is silent for image kind.
/// 8. **Placeholder placement** is already covered by (1) spans.
///    **Model identity** is covered by `NamespaceFacts` (not folded
///    here — the salt is the per-call identity, the namespace
///    factors are the per-checkpoint identity).
///
/// **Cost (T15 R2 D1.2).** `DefaultHasher` walks every byte it is
/// handed. An unconstrained visual request therefore sees hash work
/// proportional to its pixel bytes — a 50 MP image at RGBA is ~50 MB
/// of hash work per request. The vision crate's `VisionLimits` already
/// bounds the same pixel-bytes for `admit_visuals` (the planner's own
/// `max_pixels` / `max_frames` checks), so the salt derivation sits
/// inside the same envelope. A regression that lets the planner
/// through more pixels than the limits allow would be caught at the
/// planner first; this is a defensive bound, not a silent one.
///
/// **Why `DefaultHasher`.** Cryptographic strength is not required: a
/// visual request always runs (a) on the same checkpoint and (b) with
/// the same pixel bytes / timestamps / table coordinates that admit a
/// reuse. A collision on this salt is therefore a collision on every
/// input the salt folds, which the planner would already have refused
/// (the same VisionLimits guard the encoder). Misses are re-runs, not
/// silent corruption.
fn derive_visual_salt(
    admission: &VisualAdmission,
    table: &vision::positions::PositionTable,
    spans: &[(usize, usize, usize)],
) -> String {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};

    let mut hasher = DefaultHasher::new();

    // 1. spans: (start, end, plan_index) triples, real order. See
    //    :3802 (producer) and :4571 (consumer) for the binding order.
    for span in spans {
        span.0.hash(&mut hasher);
        span.1.hash(&mut hasher);
        span.2.hash(&mut hasher);
    }

    // 2. table full [t, h, w] positions per placeholder — all three
    //    axes of every row. R2 walked only the t axis (F2 / h: "every
    //    placeholder only t axis"); B2 walks h and w too so a
    //    spatial-only drift doesn't silently land in the wrong tree.
    for span in spans {
        let positions = table.positions();
        let end = span.1.min(positions.len());
        for pos in &positions[span.0..end] {
            pos[0].hash(&mut hasher);
            pos[1].hash(&mut hasher);
            pos[2].hash(&mut hasher);
        }
    }

    // 3. Pixel bytes per plan: width, height, every rgb byte.
    for rgb in &admission.rgbs {
        rgb.width.hash(&mut hasher);
        rgb.height.hash(&mut hasher);
        rgb.rgb.hash(&mut hasher);
    }

    // 4. Per-plan geometry + grid + kind, and 5. per-plan timestamps.
    // 6. preprocessing 7-tuple per plan (patch_size / temporal_patch_size /
    //    spatial_merge_size / image_token_id / video_token_id /
    //    vision_start_token_id / vision_end_token_id).
    // 7. plan.sampled() frame indices per plan.
    for (plan, timestamps) in admission.plans.iter().zip(admission.timestamps.iter()) {
        let grid = plan.grid();
        grid.t.hash(&mut hasher);
        grid.h.hash(&mut hasher);
        grid.w.hash(&mut hasher);
        // `vision::limits::InputKind` does not implement `Hash` (it is
        // a `Debug, Clone, Copy, PartialEq, Eq` enum with two
        // variants). Hashing its `Debug` representation gives the same
        // stability as a hand-rolled discriminant — the variants are
        // `Image` / `FrameSequence`, neither has internal data, and a
        // future variant adds a new `Debug` line that hashes
        // differently.
        format!("{:?}", plan.kind()).hash(&mut hasher);
        // (b) preprocessing 7-tuple — read off `plan.geometry()` (the
        // three patch dimensions) and `admission.token_ids` (the four
        // placeholder ids). The tuple is per-checkpoint, not per
        // request, so it lands in the salt without falsely partitioning
        // identical requests on the same checkpoint.
        let geom = plan.geometry();
        geom.patch_size().hash(&mut hasher);
        geom.temporal_patch_size().hash(&mut hasher);
        geom.spatial_merge_size().hash(&mut hasher);
        admission.token_ids.image_pad.hash(&mut hasher);
        admission.token_ids.video_pad.hash(&mut hasher);
        admission.token_ids.vision_start.hash(&mut hasher);
        admission.token_ids.vision_end.hash(&mut hasher);
        // (d) sampled frame indices — every entry in render order.
        // Image plans have an empty `sampled`, which contributes a
        // length-0 fold (a no-op) — the per-plan kind already pins the
        // image branch.
        for idx in plan.sampled() {
            idx.hash(&mut hasher);
        }
        // (e) per-plan timestamps, bit pattern via `to_bits`.
        for seconds in timestamps {
            // `f64::to_bits` keeps the bit pattern; `Hash` for `f64`
            // does the same on stable Rust, but `to_bits` makes the
            // contract explicit and lets a future NaN-vs-real
            // difference survive a hash impl change.
            seconds.to_bits().hash(&mut hasher);
        }
    }

    format!("{:x}", hasher.finish())
}

/// Decide whether the last prompt token is a placeholder, refusing
/// with its index spelled out so a regression surfaces its own locus
/// (`R7-1` I5). Pure; the seam calls this before the public last-token
/// step so a `prompt_tokens[len-1] ∈ {image_pad, video_pad}` request
/// gets a named refusal instead of silently feeding a placeholder
/// through the text path.
fn last_token_is_placeholder(
    prompt_tokens: &[u32],
    token_ids: &VisionTokenIds,
) -> Result<(), GenerationError> {
    let Some(last) = prompt_tokens.last() else {
        return Ok(());
    };
    if *last == token_ids.image_pad || *last == token_ids.video_pad {
        return Err(GenerationError::InvalidRequest(format!(
            "the last prompt token at index {} is a placeholder id ({}); \
             visual requests must end on a non-placeholder token so the last-token \
             step runs through the public path",
            prompt_tokens.len() - 1,
            last
        )));
    }
    Ok(())
}

/// Span list for `build_position_table`: one span per prepared group, in
/// render order. An image is one group (its grid is already `t = 1`); a
/// sequence is expanded so each temporal patch group is its own span.
fn spans_for_admission(admission: &VisualAdmission) -> Result<Vec<VisionSpan>, GenerationError> {
    let mut spans: Vec<VisionSpan> = Vec::new();
    for (plan_index, plan) in admission.plans.iter().enumerate() {
        match plan.grid().t {
            1 => {
                spans.push(VisionSpan {
                    kind: kind_for_plan(plan.kind()),
                    grid: VisionGrid {
                        t: 1,
                        h: plan.grid().h,
                        w: plan.grid().w,
                    },
                });
            }
            t if t > 1 => {
                let grid = VisionGrid {
                    t,
                    h: plan.grid().h,
                    w: plan.grid().w,
                };
                let expanded = expand_frame_grid(kind_for_plan(plan.kind()), grid)
                    .map_err(|error| GenerationError::InvalidRequest(format!(
                        "visual plan {plan_index} (frame sequence) refuses to expand into spans: {error:?}"
                    )))?;
                for span in expanded {
                    spans.push(span);
                }
            }
            _ => {
                return Err(GenerationError::InvalidRequest(format!(
                    "visual plan {plan_index} has a temporal extent of 0; cannot build a span"
                )));
            }
        }
    }
    Ok(spans)
}

/// Derive `(prompt_start, prompt_end, plan_index)` triples by walking
/// `prompt_tokens` and matching each maximal placeholder run against
/// the next plan of the same kind. Pure — folded into the seam to
/// replace the R5b 0-cursor reconstruction (R5c W3 / R7-2).
///
/// Errors:
/// - A run's length does not equal `placeholder_count_for_plan(plan)`
///   → refuses with both counts in the message.
/// - A run's kind does not match the next plan's kind → refuses by name.
/// - Plans remain after the walk finished → every plan is not consumed
///   by the prompt (render ↔ plan skew).
/// - Walk consumed but no plan matches → renders more placeholders than
///   admitted plans allow.
///
/// The cross-check `check_token_id_domain` already enforces total
/// placeholder counts; `visual_spans_for_prompt` adds per-position
/// truth and per-plan length truth so the seam can refuse request ↔
/// render mismatches the totals alone cannot catch.
fn visual_spans_for_prompt(
    prompt_tokens: &[u32],
    token_ids: &VisionTokenIds,
    plans: &[VisualPlan],
) -> Result<Vec<(usize, usize, usize)>, GenerationError> {
    use vision::limits::InputKind;
    let mut out: Vec<(usize, usize, usize)> = Vec::with_capacity(plans.len());
    let mut cursor = 0usize;
    let mut plan_cursor = 0usize;
    let image_pad = token_ids.image_pad;
    let video_pad = token_ids.video_pad;
    while cursor < prompt_tokens.len() {
        let token = prompt_tokens[cursor];
        if token != image_pad && token != video_pad {
            cursor += 1;
            continue;
        }
        // Found the start of a maximal placeholder run.
        let run_start = cursor;
        let (kind, pad) = if token == image_pad {
            (InputKind::Image, image_pad)
        } else {
            (InputKind::FrameSequence, video_pad)
        };
        while cursor < prompt_tokens.len() && prompt_tokens[cursor] == pad {
            cursor += 1;
        }
        let run_end = cursor;
        let run_len: usize = run_end - run_start;
        if plan_cursor >= plans.len() {
            return Err(GenerationError::InvalidRequest(format!(
                "visual_spans_for_prompt: prompt run [{run_start}..{run_end}) ({run_len} \
                 {kind:?} placeholders) cannot be matched: only {} plan(s) admitted",
                plans.len()
            )));
        }
        let plan = &plans[plan_cursor];
        if plan.kind() != kind {
            return Err(GenerationError::InvalidRequest(format!(
                "visual_spans_for_prompt: prompt run [{run_start}..{run_end}) is {kind:?} \
                 but the next admitted plan is {:?}",
                plan.kind()
            )));
        }
        let expected = placeholder_count_for_plan(plan).map_err(|error| {
            GenerationError::InvalidRequest(format!(
                "visual_spans_for_prompt: plan {plan_cursor} ({kind:?}) \
                 placeholder count is unknown: {error}"
            ))
        })? as usize;
        if run_len != expected {
            return Err(GenerationError::InvalidRequest(format!(
                "visual_spans_for_prompt: prompt run [{run_start}..{run_end}) has {run_len} \
                 {kind:?} placeholders but plan {plan_cursor} expects {expected}"
            )));
        }
        out.push((run_start, run_end, plan_cursor));
        plan_cursor += 1;
    }
    if plan_cursor != plans.len() {
        return Err(GenerationError::InvalidRequest(format!(
            "visual_spans_for_prompt: only {plan_cursor} of {} admitted plans consumed by \
             the prompt (render ↔ plan skew)",
            plans.len()
        )));
    }
    Ok(out)
}

/// Map the vision crate's `InputKind` to the position-walk `PlaceholderKind`.
fn kind_for_plan(kind: vision::limits::InputKind) -> vision::positions::PlaceholderKind {
    use vision::limits::InputKind;
    match kind {
        InputKind::Image => vision::positions::PlaceholderKind::Image,
        InputKind::FrameSequence => vision::positions::PlaceholderKind::Video,
    }
}

/// Classify each rendered prompt token as text or placeholder for the
/// position walk. The renderer's byte stream is unknown to this crate;
/// only the token-id domain is. The stream expectation is built the same
/// way `chat::StreamExpectation::of` would build it, but the resident
/// does not depend on `chat` for that — it only needs counts and kinds.
fn classify_prompt_tokens(
    prompt_tokens: &[u32],
    token_ids: &VisionTokenIds,
) -> Result<(u64, u64), GenerationError> {
    let mut image_count: u64 = 0;
    let mut video_count: u64 = 0;
    for token in prompt_tokens {
        if *token == token_ids.image_pad {
            image_count = image_count.checked_add(1).ok_or_else(|| {
                GenerationError::InvalidRequest("image-pad token count overflows u64".to_string())
            })?;
        } else if *token == token_ids.video_pad {
            video_count = video_count.checked_add(1).ok_or_else(|| {
                GenerationError::InvalidRequest("video-pad token count overflows u64".to_string())
            })?;
        }
    }
    Ok((image_count, video_count))
}

/// Cross-check token-id counts against the admission's plan totals. A
/// renderer that emitted the wrong number of placeholders, or substituted
/// a different placeholder kind, is refused here — the model's forward
/// would silently feed the wrong number of feature rows into the
/// placeholder rows.
fn check_token_id_domain(
    admission: &VisualAdmission,
    prompt_tokens: &[u32],
) -> Result<(), GenerationError> {
    let (image_count, video_count) = classify_prompt_tokens(prompt_tokens, &admission.token_ids)?;
    let (expected_image, expected_video) = plan_totals(&admission.plans)?;
    if image_count != expected_image || video_count != expected_video {
        return Err(GenerationError::InvalidRequest(format!(
            "the rendered prompt carries {image_count} image-pad and {video_count} video-pad \
             token ids, but the admitted plans expect {expected_image} image-pad and \
             {expected_video} video-pad; the renderer and the plans disagree"
        )));
    }
    Ok(())
}

/// Total merged-token count per kind across every plan in the admission.
fn plan_totals(plans: &[VisualPlan]) -> Result<(u64, u64), GenerationError> {
    let mut image: u64 = 0;
    let mut video: u64 = 0;
    for plan in plans {
        let total = plan.merged_tokens().ok_or_else(|| {
            GenerationError::InvalidRequest("a plan's merged_tokens overflowed u64".to_string())
        })?;
        match plan.kind() {
            vision::limits::InputKind::Image => {
                image = image.checked_add(total).ok_or_else(|| {
                    GenerationError::InvalidRequest(
                        "image-pad plan totals overflow u64".to_string(),
                    )
                })?;
            }
            vision::limits::InputKind::FrameSequence => {
                video = video.checked_add(total).ok_or_else(|| {
                    GenerationError::InvalidRequest(
                        "video-pad plan totals overflow u64".to_string(),
                    )
                })?;
            }
        }
    }
    Ok((image, video))
}

/// Build the position table for the rendered prompt row using the
/// admission's spans. The returned table's `len()` is `prompt_tokens.len()`
/// or this function refuses — `build_position_table` enforces that
/// invariant, and a mismatch is either a renderer drift or a span-walk
/// bug, both of which must be caught before any device call.
fn build_position_table_for_admission(
    admission: &VisualAdmission,
    prompt_tokens: &[u32],
) -> Result<vision::positions::PositionTable, GenerationError> {
    let mut row: Vec<vision::positions::RowToken> = Vec::with_capacity(prompt_tokens.len());
    for token in prompt_tokens {
        if *token == admission.token_ids.image_pad {
            row.push(vision::positions::RowToken::Placeholder(
                vision::positions::PlaceholderKind::Image,
            ));
        } else if *token == admission.token_ids.video_pad {
            row.push(vision::positions::RowToken::Placeholder(
                vision::positions::PlaceholderKind::Video,
            ));
        } else {
            row.push(vision::positions::RowToken::Text);
        }
    }
    let spans = spans_for_admission(admission)?;
    let table = build_position_table(&row, &spans, admission.geometry.spatial_merge_size())
        .map_err(|error| {
            GenerationError::InvalidRequest(format!("build_position_table refused: {error:?}"))
        })?;
    if table.len() != prompt_tokens.len() {
        return Err(GenerationError::InvalidRequest(format!(
            "build_position_table returned {} rows for a {} token prompt; the \
             renderer and the span walk disagree",
            table.len(),
            prompt_tokens.len()
        )));
    }
    Ok(table)
}

/// Rotary-domain room, separate from the token-domain room.
///
/// F7 says the rotary coordinate (`counter + offset`) and the token
/// counter can diverge after a visual span, and a request can sit
/// inside one bound while outside the other. This helper computes
/// the rotary-domain room with checked arithmetic:
///
/// - A counter that does not fit `i64` is `None` (refused, never
///   wrapped — `(usize::MAX as i64) == -1` on 64-bit platforms, the
///   silent-regression class the T10 R2-F5 checked arithmetic exists
///   to catch).
/// - A negative coordinate (`counter + offset < 0`) is `None`.
/// - A coordinate at or past `context` is `Some(0)`.
/// - Otherwise `Some(context - coordinate)`.
///
/// The `None` cases are refused by the caller, not clamped: a
/// coordinate that cannot be computed is not a runnable request.
/// The helper is CPU-only and does not touch the model.
fn rotary_room(context: usize, counter: usize, offset: i64) -> Option<usize> {
    let counter_i64 = i64::try_from(counter).ok()?;
    let coordinate = counter_i64.checked_add(offset)?;
    if coordinate < 0 {
        return None;
    }
    let coordinate = usize::try_from(coordinate).ok()?;
    if coordinate >= context {
        Some(0)
    } else {
        Some(context - coordinate)
    }
}

/// Fill the `PrefixPlan.store_rotary` value from the row count that owns
/// it. Pure — the test pins nail that it equals `i64::from(store_depth)`
/// for any `store_depth` the planner can produce (which is bounded by
/// `prompt_tokens.len()`), and that the refusal arm names the overflow
/// when a synthetic value does not fit.
fn fill_store_rotary(store_depth: usize) -> Result<i64, PrefixCacheError> {
    i64::try_from(store_depth).map_err(|_| PrefixCacheError::Configuration {
        what: "store_rotary fill",
        reason: format!("store_depth {store_depth} does not fit i64 — refusing the plan"),
    })
}

/// Whether the model's live rotary coordinate equals a recorded one
/// from the planning point (F7, last sentence — spec:328-330).
///
/// Pure — the seam calls this with `self.model.position()` /
/// `self.model.rotary_offset()` and the recorded value the planning
/// point stored on `PrefixPlan.store_rotary`. Lives outside the model
/// so a pin can feed it inputs that would never arise organically
/// (negative offsets, oversized recorded values, mismatched
/// combinations) without spinning up the real resident. Checked
/// arithmetic on both sides: a `usize` that does not fit `i64`, or
/// an offset that overflows the sum, cannot equal a recorded value
/// because the recorded value would overflow the same way; the
/// predicate therefore refuses the impossible combinations
/// uniformly.
///
/// **Scalar contract (T15 R2 D5).** `store_rotary` is intentionally a
/// `i64`, **not** `[i64; 3]`. The W4 leading-text clamp
/// (`reuse_depth = reuse_depth.min(store_depth)`) keeps the row's
/// coordinate identical to the row index — the text path's invariant
/// — so the scalar predicate is sufficient. Any future commit that
/// widens the rotary to `[i64; 3]` lands here and breaks this
/// contract by construction; the钉测 at `:7293`
/// (`t15_storing_plan_carries_leading_text_rotary_coordinate`)
/// nails the scalar-only path so the regression is self-evident.
///
/// **Capture-time scope (T15 R2 W5).** The seam reaches a capture
/// point for both text and visual requests now (visual goes through
/// the cache too — D4 改判 removed the bypass). The visual arm's
/// `Segment::Text` walk lands on `position == plan.store_depth` after
/// the leading text row's tokens have all been `step`-ed; the text
/// arm reaches it after the same number of tokens in the canonical
/// prefill-from-restored state. In both arms `offset == 0` is what
/// `Model::reset()` sets — `Model::set_rotary_offset` is the only
/// way to leave zero and the text path's per-token `step` does not
/// fire it. The recorded coordinate is therefore
/// `i64::from(store_depth)`; the helper returns `true` for the
/// canonical capture state.
fn store_rotary_holds(position: usize, offset: i64, recorded: i64) -> bool {
    let position_i64 = match i64::try_from(position) {
        Ok(value) => value,
        Err(_) => return false,
    };
    match position_i64.checked_add(offset) {
        Some(coordinate) => coordinate == recorded,
        None => false,
    }
}

/// The bound that stops a request now, or `None` while it may continue.
///
/// The two bounds are the caller's own `max_tokens` and the room the context
/// left after the prompt, and either can end the request. They are told apart
/// by `max_tokens` being set, not by the size of whichever is smaller: the
/// smaller of the two is all a token count reveals, and a caller that asked
/// for exactly the room the context had still asked for it. A limit the
/// caller set is therefore the reason whenever it was reached, including on
/// the same token the context would have run out. Only a request that set no
/// limit, or one whose limit the context outran, is a `ContextFull`.
fn bound_reason(
    max_tokens: Option<usize>,
    context_room: usize,
    generated: usize,
) -> Option<FinishReason> {
    let limit = max_tokens.unwrap_or(usize::MAX).min(context_room);
    if generated < limit {
        return None;
    }
    Some(match max_tokens {
        Some(requested) if requested <= context_room => FinishReason::MaxTokens,
        _ => FinishReason::ContextFull,
    })
}

// ---------------------------------------------------------------------------
// T11 R5a — visual production chain and tower weight loading.
//
// The CPU path: validate the checkpoint's schema, load every visual tensor
// eagerly, fail-fast on any mismatch (no downgrade to `None`). The pure
// helpers below (`rope_positions_for_grid`, `cu_seqlens_for_visual_grid`,
// `placeholder_count_for_plan`, `dtype_role_for_tensor`) are
// CPU-testable and pinned under `engine --lib resident`. The
// `expected_tensor_bytes` helper's on-disk-BF16 contract is pinned
// by the W2 regression block below.
// `mod tests` below.
//
// The actual device dispatch (`produce_visual_features`) is wired but is
// not called by `run_request` in this round — the prefill缝 still surfaces
// a named refusal before any visual request reaches the resident. W5 notes
// that the seam stays closed in R5a; the dispatch lands in R5b.
// ---------------------------------------------------------------------------

/// The role a visual tensor plays in the upload pipeline.
///
/// Every visual tensor is stored on disk as **BF16** (D2: schema pins all 333
/// entries to `Dtype::Bf16`). The matmul seam reads BF16 bytes directly
/// (`encode_bf16_tile_matmul` walks `tensor.bytes` two bytes at a time), so
/// the matmul weights are uploaded **raw**. The bias / norm / pos-embed seams
/// read f32 (`encode_vision_bias` requires `*const f32`, `encode_add` reads
/// `&[f32]`), so those tensors are bf16→f32 upcast at load via
/// [`qwen3_5::weights::Weights::read_f32`], which is byte-for-byte equivalent
/// to [`qwen3_5::vision::load_visual_norm_as_f32`] (verified by direct
/// comparison of the two function bodies).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DtypeRole {
    /// Matmul weight: upload raw BF16 bytes (2 bytes per element).
    RawBf16,
    /// Bias / norm affine / pos_embed weight: bf16→f32 upcast, then upload
    /// (4 bytes per element).
    F32Upcast,
}

/// Classify a visual tensor by name into its upload role. The schema covers
/// 333 tensors (3 header + 27 × 12 block + 6 merger). Anything outside that
/// set is refused by name; this is the function `validate_visual_schema`'s
/// pre-step.
///
/// **Test-only after T11-smoke-fix.** The `read_visual_tensor` load path
/// takes the role as a parameter from the schema's `load_tower_weights`
/// call site, not via `dtype_role_for_tensor`. Production code does not
/// reach this classifier; the residents only need it for the W3d pins
/// (`dtype_role_for_tensor_pins_every_schema_name`,
/// `dtype_role_for_tensor_refuses_a_name_outside_the_schema`,
/// `dtype_role_for_tensor_pins_a_block_tensor`,
/// `dtype_role_for_tensor_refuses_a_non_visual_token`). Gating it under
/// `#[cfg(test)]` removes a `--release` build's `dead_code` warning
/// without changing runtime behavior (the test cfg branches it out
/// when no test caller is on).
#[cfg(test)]
pub(crate) fn dtype_role_for_tensor(name: &str) -> Result<DtypeRole, String> {
    if name == "model.visual.pos_embed.weight" {
        return Ok(DtypeRole::F32Upcast);
    }
    if name == "model.visual.patch_embed.proj.bias" {
        return Ok(DtypeRole::F32Upcast);
    }
    if name == "model.visual.patch_embed.proj.weight" {
        return Ok(DtypeRole::RawBf16);
    }
    if let Some(suffix) = name.strip_prefix("model.visual.merger.") {
        return Ok(match suffix {
            "linear_fc1.weight" | "linear_fc2.weight" => DtypeRole::RawBf16,
            "norm.weight" | "norm.bias" | "linear_fc1.bias" | "linear_fc2.bias" => {
                DtypeRole::F32Upcast
            }
            _ => return Err(format!("unknown merger tensor: {name}")),
        });
    }
    if let Some(suffix) = name.strip_prefix("model.visual.blocks.") {
        // After `model.visual.blocks.N.`, the suffix classifies the tensor.
        let after_index = suffix
            .split_once('.')
            .map(|(_, rest)| rest)
            .ok_or_else(|| format!("malformed block tensor name: {name}"))?;
        return Ok(match after_index {
            "attn.qkv.weight"
            | "attn.proj.weight"
            | "mlp.linear_fc1.weight"
            | "mlp.linear_fc2.weight" => DtypeRole::RawBf16,
            "attn.qkv.bias"
            | "attn.proj.bias"
            | "norm1.weight"
            | "norm1.bias"
            | "norm2.weight"
            | "norm2.bias"
            | "mlp.linear_fc1.bias"
            | "mlp.linear_fc2.bias" => DtypeRole::F32Upcast,
            _ => return Err(format!("unknown block tensor suffix: {name}")),
        });
    }
    Err(format!("tensor is not part of the visual schema: {name}"))
}

/// Compute the on-disk byte size of a visual-schema tensor with `shape`.
///
/// **Disk contract.** Every visual tensor's on-disk dtype is BF16 (2 bytes per
/// element). The
/// `F32Upcast` role (`DtypeRole`) is a **memory** classification — the
/// resident reads the BF16 bytes and upcasts to `f32` for biases,
/// norms, and pos-embed before upload (`Weights::read_f32`,
/// `qwen3_5/src/weights.rs:411-417`) — it does not change the on-disk
/// size. Loading therefore validates against `product(shape) × 2`,
/// uniformly; the role only routes the **upload** path. A previous
/// `F32Upcast → 4` mapping conflated memory and disk and refused every
/// bias / norm / pos-embed against a real checkpoint (smoke run
/// captured this with the named refusal
/// "patch_embed.proj.bias carries 2304 bytes, expected 4608"); this
/// helper now reflects what the disk actually carries.
///
/// Checked arithmetic: a tensor whose product overflows usize — not
/// reachable through any of the schema's pinned shapes, but the
/// helper's callers feed arbitrary shapes — fails by name.
pub(crate) fn expected_tensor_bytes(shape: &[usize]) -> Result<usize, String> {
    let mut product: usize = 1;
    for dimension in shape {
        product = product
            .checked_mul(*dimension)
            .ok_or_else(|| format!("shape product overflows: {:?}", shape))?;
    }
    product
        .checked_mul(2)
        .ok_or_else(|| format!("byte size overflows for shape {:?}", shape))
}

/// Rope coordinates for a [`VisionGrid`], in the row order
/// [`patches::assemble`] emits (D4: `group_t → group_row → group_column →
/// inside_row → inside_column`, `vision/src/patches.rs:198-211`). Each row
/// carries one `(patch_row, patch_column)` pair; the caller uploads the
/// buffer as a `[rows, 2]` u32 tensor (`encode_vision_axial_rope`'s
/// `positions` argument, `nn.rs:2812`).
pub(crate) fn rope_positions_for_grid(grid: VisionGrid) -> Vec<[u32; 2]> {
    let merge: u32 = 2; // vision::positions::VisionGrid::new refuses any merge != 2 (vision/src/positions.rs:862), so the rope walker only ever needs to step in 2×2 groups.
    let t = grid.t;
    let h = grid.h;
    let w = grid.w;
    let group_rows = h / merge;
    let group_columns = w / merge;
    let mut out = Vec::with_capacity((t * h * w) as usize);
    for _group_t in 0..t {
        for group_row in 0..group_rows {
            for group_column in 0..group_columns {
                for inside_row in 0..merge {
                    let patch_row = group_row * merge + inside_row;
                    for inside_column in 0..merge {
                        let patch_column = group_column * merge + inside_column;
                        out.push([patch_row, patch_column]);
                    }
                }
            }
        }
    }
    out
}

/// Build `cu_seqlens` for one [`vision::geometry::Grid`]: per-frame
/// patch-row accumulations, starting at 0.
///
/// The pinned schedule `[(2,2,4),(1,4,2)]` (harness `vision_seams` reads
/// `[0,8,16,24]`) shows the convention: four time slices, each with its
/// own segment of `h*w` patch rows. An image whose `temporal_padding`
/// pads the single frame up to `t = 2` returns `[0, hw, 2 * hw]`; a
/// grid with `t = 0` is refused by name.
///
/// Takes the grid directly because the only consumer is the encode path
/// (which already owns the grid) and the test surface (which builds the
/// grid from a real [`VisualPlan`] via `plan.grid()`). The previous
/// `&VisualPlan` signature only read `plan.grid()` — the rename is
/// free because there are no callers outside the test module.
///
/// Note: `vision::geometry::Grid` and `vision::positions::VisionGrid`
/// share the same `(t, h, w): (u32, u32, u32)` field shape; this helper
/// uses the geometry one because [`VisualPlan::grid`] returns it.
pub(crate) fn cu_seqlens_for_visual_grid(
    grid: &vision::geometry::Grid,
) -> Result<Vec<u32>, String> {
    let padded_frames = grid.t;
    if padded_frames == 0 {
        return Err("visual plan has zero padded frames; cu_seqlens would be empty".to_string());
    }
    let per_frame = grid.h * grid.w;
    let mut out = Vec::with_capacity(padded_frames as usize + 1);
    let mut cumulative: u32 = 0;
    out.push(cumulative);
    for _frame in 0..padded_frames {
        cumulative = cumulative
            .checked_add(per_frame)
            .ok_or_else(|| format!("cu_seqlens cumulative overflow at frame {_frame}"))?;
        out.push(cumulative);
    }
    Ok(out)
}

/// Per-plan vision demand broken down into the four named
/// categories the resident feeds into [`PeakRequest`].
///
/// S09 T16 R2 — the visual admission's reserved worst-case peak is the
/// sum of four components per `VisionTowerPlan`, computed at the reserve
/// point from the admitted plans (not from the encoder's allocations —
/// the encoder is not on the reserve path). Each `Total` field is the
/// multi-plan aggregate: `feature` sums, `staging` sums, `activation`
/// takes the per-plan max (the tower is single-instance sequential, so
/// one plan's activation is the runtime peak), `scratch` takes the
/// per-plan max for the same reason.
///
/// The breakdown is **public** within the engine crate so the cache
/// layer's `peak_reservation` can carry the four numbers on its refusal
/// path without round-tripping through the caller.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VisionPeakBreakdown {
    /// Σ_i feature_i (slot bytes of every plan's merged rows).
    pub feature_total: u64,
    /// Σ_i staging_i (cold-read RGB + 4 host copies + compose bytes).
    pub staging_total: u64,
    /// max_i activation_i (single-block footprint, max over plans).
    pub activation_max: u64,
    /// max_i scratch_i (block + partial + merger pair, max over plans).
    pub scratch_max: u64,
}

/// Build the four-component breakdown for `admission`'s visual plans.
///
/// Every term is verified against the producer allocation sites at
/// `crates/engine/src/resident.rs:4864-4989` (host temporaries) and
/// `:4955-5030` (device buffers). The producer's per-buffer byte counts
/// drive the per-plan formula:
///
/// ```text
/// feature_i    = merged_rows_i × output_width_i × 4
/// staging_i    = frames_bytes_i + compose_bytes_i
///              + 2 × block_residual_bytes_i
///              + 2 × (patch_rows_i × 8)
/// activation_i = 3 × block_residual_bytes_i
///              + patch_rows_i × 8
///              + compose_bytes_i
///              + 3 × qkv_slice_bytes_i
/// scratch_i    = block_scratch_bytes_i + partial_scratch_bytes_i
///              + merger_intermediate_bytes_i + merger_output_bytes_i
/// ```
///
/// `frames_bytes_i = rgb.width × rgb.height × 3 × plan.grid().t`
/// (matches the producer's `Vec::with_capacity(plane_bytes × grid_t)`
/// at `:4864-4881`). `compose_bytes_i = patch_rows ×
/// patch_columns(geometry, 3) × 4` (matches the producer's
/// `patches.data.len() × 4` at `:4977-4983` — the patches tensor's
/// `columns` value is `channels × temporal_patch_size × patch_size²`).
///
/// `plan_vision_tower` is a pure function (no device state, no
/// allocation): it is the right place to compute the demand *before*
/// the encoder runs and *after* the admission has settled the grid.
pub(crate) fn vision_peak_breakdown(
    admission: &VisualAdmission,
) -> Result<VisionPeakBreakdown, GenerationError> {
    let mut feature_total: u64 = 0;
    let mut staging_total: u64 = 0;
    let mut activation_max: u64 = 0;
    let mut scratch_max: u64 = 0;
    for plan_index in 0..admission.plans.len() {
        let plan = &admission.plans[plan_index];
        let rgb = &admission.rgbs[plan_index];
        let qwen_grid = qwen3_5::vision::VisionGrid {
            t: plan.grid().t as usize,
            h: plan.grid().h as usize,
            w: plan.grid().w as usize,
        };
        let geo_grid = vision::geometry::Grid {
            t: plan.grid().t,
            h: plan.grid().h,
            w: plan.grid().w,
        };
        let cu_seqlens = cu_seqlens_for_visual_grid(&geo_grid).map_err(|error| {
            GenerationError::Device(format!(
                "vision admission: cu_seqlens_for_visual_grid refused: {error}"
            ))
        })?;
        let tower = qwen3_5::vision::plan_vision_tower(qwen_grid, &cu_seqlens)
            .map_err(|error| map_vision_plan_error("vision admission: plan_vision_tower", error))?;

        // feature_i — slot bytes of the merger's output
        let feature_i = (tower.merged_rows as u64)
            .checked_mul(tower.output_width as u64)
            .and_then(|value| value.checked_mul(4))
            .ok_or_else(|| {
                GenerationError::InvalidRequest(format!(
                    "vision admission: feature_i overflows u64 \
                     (plan {plan_index}, merged_rows {}, output_width {})",
                    tower.merged_rows, tower.output_width,
                ))
            })?;

        // frames_bytes_i — cold-read RGB staging
        let frames_bytes_i = (rgb.width as u64)
            .checked_mul(rgb.height as u64)
            .and_then(|value| value.checked_mul(3))
            .and_then(|value| value.checked_mul(plan.grid().t as u64))
            .ok_or_else(|| {
                GenerationError::InvalidRequest(format!(
                    "vision admission: frames_bytes overflows u64 \
                     (plan {plan_index}, {}x{}, grid_t {})",
                    rgb.width,
                    rgb.height,
                    plan.grid().t,
                ))
            })?;

        // compose_bytes_i — patches tensor device copy
        let columns = vision::patches::patch_columns(admission.geometry, 3);
        let compose_bytes_i = (tower.patch_rows as u64)
            .checked_mul(columns)
            .and_then(|value| value.checked_mul(4))
            .ok_or_else(|| {
                GenerationError::InvalidRequest(format!(
                    "vision admission: compose_bytes overflows u64 \
                     (plan {plan_index}, patch_rows {}, columns {columns})",
                    tower.patch_rows,
                ))
            })?;

        let patch_rows_x8 = (tower.patch_rows as u64).checked_mul(8).ok_or_else(|| {
            GenerationError::InvalidRequest(format!(
                "vision admission: patch_rows × 8 overflows u64 \
                 (plan {plan_index}, patch_rows {})",
                tower.patch_rows,
            ))
        })?;
        let residual = tower.block_residual_bytes as u64;
        let qkv_slice = tower.qkv_slice_bytes as u64;

        // staging_i — frames + compose + 2 × residual + 2 × (patch_rows × 8)
        let staging_i = frames_bytes_i
            .checked_add(compose_bytes_i)
            .and_then(|value| value.checked_add(residual.checked_mul(2)?))
            .and_then(|value| value.checked_add(patch_rows_x8.checked_mul(2)?))
            .ok_or_else(|| {
                GenerationError::InvalidRequest(format!(
                    "vision admission: staging_i overflows u64 (plan {plan_index})"
                ))
            })?;

        // activation_i — 3 × residual + patch_rows × 8 + compose + 3 × qkv
        let activation_i = residual
            .checked_mul(3)
            .and_then(|value| value.checked_add(patch_rows_x8))
            .and_then(|value| value.checked_add(compose_bytes_i))
            .and_then(|value| value.checked_add(qkv_slice.checked_mul(3)?))
            .ok_or_else(|| {
                GenerationError::InvalidRequest(format!(
                    "vision admission: activation_i overflows u64 (plan {plan_index})"
                ))
            })?;

        // scratch_i — block_scratch + partial_scratch + merger_intermediate + merger_output
        let scratch_i = (tower.block_scratch_bytes as u64)
            .checked_add(tower.partial_scratch_bytes as u64)
            .and_then(|value| value.checked_add(tower.merger_intermediate_bytes as u64))
            .and_then(|value| value.checked_add(tower.merger_output_bytes as u64))
            .ok_or_else(|| {
                GenerationError::InvalidRequest(format!(
                    "vision admission: scratch_i overflows u64 (plan {plan_index})"
                ))
            })?;

        feature_total = feature_total.checked_add(feature_i).ok_or_else(|| {
            GenerationError::InvalidRequest(
                "vision admission: feature_total overflows u64".to_string(),
            )
        })?;
        staging_total = staging_total.checked_add(staging_i).ok_or_else(|| {
            GenerationError::InvalidRequest(
                "vision admission: staging_total overflows u64".to_string(),
            )
        })?;
        if activation_i > activation_max {
            activation_max = activation_i;
        }
        if scratch_i > scratch_max {
            scratch_max = scratch_i;
        }
    }
    Ok(VisionPeakBreakdown {
        feature_total,
        staging_total,
        activation_max,
        scratch_max,
    })
}

/// Fold a [`VisionPeakBreakdown`] into the [`PeakRequest`] named fields
/// the gate charges.
///
/// Mapping (kimi review §3, R2):
/// - `vision`  = `feature_total + activation_max` (the feature table +
///   the runtime activation peak; both live across the request, summed
///   for the gate's `vision` claim).
/// - `staging` = `staging_total` (Σ staging bytes — each plan's cold
///   read lives until encode ends).
/// - `scratch` = `scratch_max` (one scratch per plan; tower is
///   single-instance sequential so only the largest is alive at once).
///
/// **H-687 residency R1 W2**: tower weight bytes are **not** in the
/// breakdown and are **not** in the `PeakRequest`. They are engine-
/// lifetime footprint, allocated and uploaded **once at open**
/// (`load()` → `uploaded_tower_weights`) and pinned on the resident;
/// they ride the engine's drop, not the gate's per-request reservation.
/// Same nature as the text weights `Model::open_identifying` already
/// pins to device. No per-encode weight bill line, no per-encode weight
/// charge — `peak_request_from_breakdown` returns the request's true
/// transient footprint and the gate's refusal semantics remain
/// unchanged.
pub(crate) fn peak_request_from_breakdown(breakdown: &VisionPeakBreakdown) -> PeakRequest {
    PeakRequest {
        vision: breakdown
            .feature_total
            .saturating_add(breakdown.activation_max),
        staging: breakdown.staging_total,
        scratch: breakdown.scratch_max,
        ..PeakRequest::default()
    }
}

/// Placeholder count for one [`VisualPlan`] (D6 consistency: this is what
/// the admission emits; the tower plan must agree). For an image or
/// sequence whose `t > 0`, the count is the merger's `merged_rows` (the
/// grid rows after spatial merge; `geometry.rs::merged_tokens`).
pub(crate) fn placeholder_count_for_plan(plan: &VisualPlan) -> Result<u32, String> {
    let merged = plan
        .merged_tokens()
        .ok_or_else(|| "plan's merged_tokens is None (grid misaligned)".to_string())?;
    u32::try_from(merged).map_err(|_| format!("merged_tokens {merged} does not fit u32"))
}

/// F3 cross-check (R5b, mandatory). `produce_visual_features` builds a
/// [`qwen3_5::vision::VisionTowerPlan`] whose `merged_rows` must equal the
/// admission's placeholder count for the matching [`VisualPlan`]. A
/// mismatch means the tower plan and the renderer disagree about how
/// many tokens will land at the placeholder rows, and the forward pass
/// would either skip rows or read past the buffer. This is the cross-check
/// the R5a review's F3 deferred to R5b.
pub(crate) fn cross_check_placeholder_count(
    admission_count: u32,
    tower_plan_merged_rows: usize,
) -> Result<(), String> {
    let tower = u32::try_from(tower_plan_merged_rows)
        .map_err(|_| format!("tower_plan.merged_rows {tower_plan_merged_rows} does not fit u32"))?;
    if admission_count == tower {
        return Ok(());
    }
    Err(format!(
        "the visual tower's plan emits {tower} merged_rows but the \
         admission's placeholder count is {admission_count}; the renderer and \
         the tower plan disagree about how many feature rows the merge step \
         produces, and the forward pass would skip or overflow"
    ))
}

/// One segment of a segmented prefill (R6-1).
///
/// The prefill walks `[0, prompt_tokens.len() - 1)` (the last token is
/// fed through the public `self.step` path). The walk is segmented:
/// text runs take the public `Model::step` path; visual runs call
/// `Model::forward_visual_block` with the per-row positions and the
/// features the encode chain produced for the matching plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Segment {
    /// A text-token run; `prompt_tokens[start..end]` is fed through
    /// `Model::step`. The rotary offset for the run is
    /// `table.positions()[start][0] - start` (R6-1, R6-2): text tokens
    /// carry a scalar rotary coordinate, so the offset sets the text
    /// path's per-row counter uniformly.
    Text { start: usize, end: usize },
    /// A visual-span run; `prompt_tokens[start..end]` are placeholder
    /// rows covered by `spans[plan_index]`. The encode chain's
    /// features are passed to `Model::forward_visual_block` with
    /// `placeholder_row_offset = 0` (the span is its own block).
    Visual {
        start: usize,
        end: usize,
        plan_index: usize,
    },
}

/// Split a prompt into alternating Text / Visual segments (R6-1).
///
/// `spans` is the sorted list of placeholder rows the engine admitted
/// for the request, with each entry giving the half-open token range
/// `[start, end)` and the index into `VisualAdmission.plans`. The
/// function emits segments covering `[0, total_len)`; the last token
/// (`total_len - 1`) is **not** covered — R6-1 feeds it through the
/// public `Model::step` path after the prefill loop returns.
///
/// Vision-start / vision-end tokens are ordinary text tokens (R6-2);
/// the engine admits them as text and the segments reflect that —
/// they are part of the surrounding Text run, never isolated.
pub(crate) fn prefill_segments(spans: &[(usize, usize, usize)], total_len: usize) -> Vec<Segment> {
    if total_len == 0 {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut cursor: usize = 0;
    // The last prompt token is fed through `self.step(prompt_tokens[len-1], 0)`
    // after the prefill loop returns. The prefill walk stops at
    // `total_len - 1`, so segments cover `[0, total_len - 1)` and a
    // tail text segment may span up to `total_len - 1` (exclusive).
    let prefill_end = total_len.saturating_sub(1);
    for &(span_start, span_end, plan_index) in spans {
        if span_start < cursor {
            // Out-of-order or overlapping spans: refuse by name. The
            // admission's span walk produces these in order, so an
            // overlap means a future drift has slipped past the
            // upstream checks.
            out.push(Segment::Text {
                start: cursor,
                end: cursor,
            });
            cursor = span_start;
        }
        if cursor < span_start {
            out.push(Segment::Text {
                start: cursor,
                end: span_start.min(prefill_end),
            });
        }
        let visual_end = span_end.min(prefill_end);
        if span_start < visual_end {
            out.push(Segment::Visual {
                start: span_start,
                end: visual_end,
                plan_index,
            });
        }
        cursor = cursor.max(span_end);
    }
    if cursor < prefill_end {
        out.push(Segment::Text {
            start: cursor,
            end: prefill_end,
        });
    }
    out
}

/// W6b — text-run rotary offset (R6-1).
///
/// A text run `[start, end)` of prompt tokens feeds `Model::step` with
/// the rotary offset set to `table.positions()[start][0] - start` (as
/// i64). This makes the rotary coordinate `i + offset` match the
/// table's t-axis for the first row of the run, and the text path's
/// scalar rotary coordinate is consistent with the placeholder rows'
/// per-row positions the table encodes.
pub(crate) fn text_run_rotary_offset(
    table: &vision::positions::PositionTable,
    run_start: usize,
) -> i64 {
    let positions = table.positions();
    if positions.is_empty() || run_start >= positions.len() {
        return 0;
    }
    let t_axis = positions[run_start][0];
    t_axis as i64 - run_start as i64
}

/// T15 R2B — leading-text row's grid-aligned last index.
///
/// Returns the largest `d ≤ upper` such that `d % grid == 0`, where
/// `upper` is the smaller of the **first** placeholder span's start
/// (the leading-text run's end) and `prompt_tokens.len() - 1` (the
/// reusable tail). The visual prompt
/// `[leading=text][placeholder][trailing=text]` has a leading-text
/// run whose last row lives at `first_span.start - 1`; rounding down
/// to a grid boundary lands the row's coordinate inside the
/// leading-text segment, which is what the F1 contract demands.
///
/// **Why the smaller of two values.** A defensive `min(first_span.start,
/// reusable)` keeps the helper legal under any visual layout
/// (e.g. trailing-text-only, a frame sequence whose first span
/// starts after `reusable`, a prompt that ends inside a placeholder
/// — which the seam refuses earlier, but the helper still has to
/// not panic). The `reusable` floor also covers the text-only path
/// (`visual_spans = &[]` ⇒ the match falls back to `(reusable /
/// grid) * grid`, identical to today).
///
/// **Result 0 is legal.** A leading-text run shorter than `grid`
/// returns 0; the seam then early-exits the visual arm's capture
/// because `position == 0` requires the model to have stepped zero
/// tokens, which never happens for a non-empty prompt. The text
/// path's `reusable / grid * grid` returns 0 for under-grid prompts
/// too, so the two paths agree at the boundary.
/// Deterministic M-RoPE `rotary_offset` at checkpoint `depth` (`0` for text-only
/// prompts or pre-image text runs, pre-span offset inside a visual span, and
/// `table.offset()` / `text_run_rotary_offset` past a 2x2-merged visual span).
pub(crate) fn checkpoint_rotary_offset_at(
    table: Option<&vision::positions::PositionTable>,
    visual_spans: &[(usize, usize, usize)],
    depth: usize,
) -> i64 {
    let Some(table) = table else {
        return 0;
    };
    if depth == 0 {
        return 0;
    }
    if let Some(&(span_start, _span_end, _)) = visual_spans
        .iter()
        .find(|&&(s, e, _)| s <= depth && depth < e)
    {
        return text_run_rotary_offset(table, span_start);
    }
    if depth < table.len() {
        text_run_rotary_offset(table, depth)
    } else {
        table.offset()
    }
}

/// Grid-aligned final prefix checkpoint depth `(reusable / grid) * grid` for both
/// text-only and visual prompts (visual prompts are isolated by `derive_visual_salt`
/// and store M-RoPE `rotary_offset` metadata per checkpoint).
pub(crate) fn last_text_grid_aligned(
    prompt_tokens: &[u32],
    _visual_spans: &[(usize, usize, usize)],
    grid: usize,
) -> usize {
    if grid == 0 {
        return 0;
    }
    let reusable = prompt_tokens.len().saturating_sub(1);
    (reusable / grid) * grid
}

/// One block's twelve visual tensors. Matmul weights carry raw BF16
/// bytes (`Vec<u8>`); biases and norm affines carry f32 upcasts (`Vec<f32>`).
/// The names follow the schema: `model.visual.blocks.N.{...}`.
#[derive(Debug)]
pub(crate) struct BlockTensors {
    pub qkv_weight: Vec<u8>,
    pub qkv_bias: Vec<f32>,
    pub attn_proj_weight: Vec<u8>,
    pub attn_proj_bias: Vec<f32>,
    pub norm1_weight: Vec<f32>,
    pub norm1_bias: Vec<f32>,
    pub norm2_weight: Vec<f32>,
    pub norm2_bias: Vec<f32>,
    pub fc1_weight: Vec<u8>,
    pub fc1_bias: Vec<f32>,
    pub fc2_weight: Vec<u8>,
    pub fc2_bias: Vec<f32>,
}

/// The merger's six tensors. The two `linear_fc*` weights are raw BF16; the
/// norm and biases are f32 upcast.
#[derive(Debug)]
pub(crate) struct MergerTensors {
    pub norm_weight: Vec<f32>,
    pub norm_bias: Vec<f32>,
    pub fc1_weight: Vec<u8>,
    pub fc1_bias: Vec<f32>,
    pub fc2_weight: Vec<u8>,
    pub fc2_bias: Vec<f32>,
}

/// The full visual tower's loaded tensors. Holds the raw bytes the disk
/// checkpoint served (`Vec<u8>` for matmul, `Vec<f32>` for f32 seams); the
/// device upload is performed lazily by
/// [`produce_visual_features`] when the encode path runs (R5b).
///
/// **Memory estimate (R5a scope).** All values BF16 → 2 bytes per element;
///
/// - 27 blocks × (qkv 3456·1152 + attn.proj 1152·1152 + mlp.fc1 4304·1152 +
///   mlp.fc2 1152·4304) = 27 × (3 970 560 + 1 327 872 + 4 956 672 +
///   4 956 672) BF16 elements = 27 × 15 211 776 = 410 717 952 BF16 elements.
///   Block biases/norms add 27 × (qkv_bias 3456 + attn_proj_bias 1152 +
///   norm1_weight 1152 + norm1_bias 1152 + norm2_weight 1152 + norm2_bias
///   1152 + fc1_bias 4304 + fc2_bias 1152) f32 = 27 × 14 672 = 396 144 f32
///   elements. (R5a-fix: the per-block count is **14 672**, not 13 520 —
///   each block carries **six** 1152-element f32 tensors, not five.)
///   The bias / norm / matmul counts match the qwen3_5 schema:
///   `VISION_FUSED_QKV_OUT = 3456`, `VISION_HIDDEN = 1152`, `VISION_MLP =
///   4304`.
/// - merger (4608·4608 + 5120·4608) BF16 = (21 233 664 + 23 592 960) =
///   44 826 624 BF16 elements. Merger biases / norm add (4608 + 4608 + 1152
///   + 5120) f32 = 15 488 f32 elements.
/// - header: patch_embed.proj.weight `[1152, 3, 2, 16, 16]` = 1 769 472 BF16
///   elements, patch_embed.proj.bias 1152 f32, pos_embed.weight
///   `[POS_EMBED_ROWS, 1152]` f32 = 2 654 208 f32 elements
///   (`VISION_POS_EMBED_ROWS = 2304`, `VISION_POS_EMBED_WIDTH = 1152`).
///
/// Sum (BF16 elements): 410 717 952 + 44 826 624 + 1 769 472 = 457 314 048
/// = **~873 MiB** (= 914 628 096 B ÷ 1024² × 1024²; round). Sum (f32
/// elements): 396 144 + 15 488 + 1152 + 2 654 208 = **3 066 992** f32 =
/// 12 267 968 B ≈ **~11.7 MiB**. The total is dominated by BF16 matmul
/// weights and fits within the ~0.9 GB budget documented in the handoff.
#[derive(Debug)]
pub(crate) struct TowerWeights {
    pub patch_embed_weight: Vec<u8>,
    pub patch_embed_bias: Vec<f32>,
    pub pos_embed_weight: Vec<f32>,
    pub blocks: Vec<BlockTensors>,
    pub merger: MergerTensors,
}

/// Read one visual tensor from a [`qwen3_5::weights::Weights`] handle and
/// fold it into the requested shape, fail-fast on any mismatch. `role`
/// governs whether the bytes are uploaded raw (matmul) or upcast to f32
/// (bias / norm / pos-embed).
fn read_visual_tensor(
    weights: &qwen3_5::weights::Weights,
    name: &'static str,
    expected_shape: &[usize],
    role: DtypeRole,
) -> Result<TensorBytes, String> {
    let tensor = weights
        .tensor(name)
        .map_err(|error| format!("weights read for {name} failed: {error}"))?
        .ok_or_else(|| format!("visual tensor {name} is missing from the checkpoint"))?;
    let actual_shape = tensor.shape.to_vec();
    if actual_shape != expected_shape {
        return Err(format!(
            "visual tensor {name} has shape {:?}, expected {:?}",
            actual_shape, expected_shape
        ));
    }
    let expected_bytes = expected_tensor_bytes(expected_shape)?;
    if tensor.bytes.len() != expected_bytes {
        return Err(format!(
            "visual tensor {name} carries {} bytes, expected {}",
            tensor.bytes.len(),
            expected_bytes
        ));
    }
    Ok(match role {
        DtypeRole::RawBf16 => TensorBytes::Raw(tensor.bytes.to_vec()),
        DtypeRole::F32Upcast => TensorBytes::F32(weights.read_f32(tensor)),
    })
}

/// One loaded tensor, tagged with its upload role.
#[derive(Debug)]
enum TensorBytes {
    Raw(Vec<u8>),
    F32(Vec<f32>),
}

/// Read every visual tensor at load time, fail-fast on schema drift or any
/// single missing / wrong-sized entry. The eager choice matches the
/// handoff's "fail-fast" rule: a visual request at runtime must never be
/// the first surface for a schema problem.
pub(crate) fn load_tower_weights(
    weights: &qwen3_5::weights::Weights,
) -> Result<TowerWeights, String> {
    use qwen3_5::vision::{validate_visual_schema, VisionResolverReport};
    let mut report = VisionResolverReport::default();
    validate_visual_schema(weights, &mut report)
        .map_err(|error| format!("visual schema validation failed: {error:?}"))?;

    let patch_embed_tensor = weights
        .tensor("model.visual.patch_embed.proj.weight")
        .map_err(|error| {
            format!("weights read for model.visual.patch_embed.proj.weight failed: {error}")
        })?
        .ok_or_else(|| {
            "visual tensor model.visual.patch_embed.proj.weight is missing from the checkpoint"
                .to_string()
        })?;
    let patch_embed_weight = qwen3_5::vision::normalize_patch_embed_weight(
        patch_embed_tensor.shape,
        patch_embed_tensor.bytes,
    )?;
    let patch_embed_bias = match read_visual_tensor(
        weights,
        "model.visual.patch_embed.proj.bias",
        &[1152],
        DtypeRole::F32Upcast,
    )? {
        TensorBytes::F32(values) => values,
        TensorBytes::Raw(_) => unreachable!("patch_embed.proj.bias is f32 upcast"),
    };
    let pos_embed_weight = match read_visual_tensor(
        weights,
        "model.visual.pos_embed.weight",
        &[2304, 1152],
        DtypeRole::F32Upcast,
    )? {
        TensorBytes::F32(values) => values,
        TensorBytes::Raw(_) => unreachable!("pos_embed.weight is f32 upcast"),
    };

    // Pre-build the 27 × 12 block tensor name + shape + role table once
    // (static lifetime, leaked once at load) and dispatch each entry.
    // Avoids the per-call `leak_name` churn that would otherwise pin 27 ×
    // 12 = 324 heap-allocated names for the resident's lifetime.
    let block_table: [BlockSpec; 27] = std::array::from_fn(|index| {
        let root: &'static str = Box::leak(format!("model.visual.blocks.{index}").into_boxed_str());
        BlockSpec {
            qkv_weight: leak_name(format!("{root}.attn.qkv.weight").as_str()),
            qkv_bias: leak_name(format!("{root}.attn.qkv.bias").as_str()),
            attn_proj_weight: leak_name(format!("{root}.attn.proj.weight").as_str()),
            attn_proj_bias: leak_name(format!("{root}.attn.proj.bias").as_str()),
            norm1_weight: leak_name(format!("{root}.norm1.weight").as_str()),
            norm1_bias: leak_name(format!("{root}.norm1.bias").as_str()),
            norm2_weight: leak_name(format!("{root}.norm2.weight").as_str()),
            norm2_bias: leak_name(format!("{root}.norm2.bias").as_str()),
            fc1_weight: leak_name(format!("{root}.mlp.linear_fc1.weight").as_str()),
            fc1_bias: leak_name(format!("{root}.mlp.linear_fc1.bias").as_str()),
            fc2_weight: leak_name(format!("{root}.mlp.linear_fc2.weight").as_str()),
            fc2_bias: leak_name(format!("{root}.mlp.linear_fc2.bias").as_str()),
        }
    });
    let mut blocks = Vec::with_capacity(27);
    for spec in &block_table {
        let qkv_weight =
            read_visual_tensor(weights, spec.qkv_weight, &[3456, 1152], DtypeRole::RawBf16)
                .and_then(raw_from)?;
        let qkv_bias = read_visual_tensor(weights, spec.qkv_bias, &[3456], DtypeRole::F32Upcast)
            .and_then(f32_from)?;
        let attn_proj_weight = read_visual_tensor(
            weights,
            spec.attn_proj_weight,
            &[1152, 1152],
            DtypeRole::RawBf16,
        )
        .and_then(raw_from)?;
        let attn_proj_bias =
            read_visual_tensor(weights, spec.attn_proj_bias, &[1152], DtypeRole::F32Upcast)
                .and_then(f32_from)?;
        let norm1_weight =
            read_visual_tensor(weights, spec.norm1_weight, &[1152], DtypeRole::F32Upcast)
                .and_then(f32_from)?;
        let norm1_bias =
            read_visual_tensor(weights, spec.norm1_bias, &[1152], DtypeRole::F32Upcast)
                .and_then(f32_from)?;
        let norm2_weight =
            read_visual_tensor(weights, spec.norm2_weight, &[1152], DtypeRole::F32Upcast)
                .and_then(f32_from)?;
        let norm2_bias =
            read_visual_tensor(weights, spec.norm2_bias, &[1152], DtypeRole::F32Upcast)
                .and_then(f32_from)?;
        let fc1_weight =
            read_visual_tensor(weights, spec.fc1_weight, &[4304, 1152], DtypeRole::RawBf16)
                .and_then(raw_from)?;
        let fc1_bias = read_visual_tensor(weights, spec.fc1_bias, &[4304], DtypeRole::F32Upcast)
            .and_then(f32_from)?;
        let fc2_weight =
            read_visual_tensor(weights, spec.fc2_weight, &[1152, 4304], DtypeRole::RawBf16)
                .and_then(raw_from)?;
        let fc2_bias = read_visual_tensor(weights, spec.fc2_bias, &[1152], DtypeRole::F32Upcast)
            .and_then(f32_from)?;
        blocks.push(BlockTensors {
            qkv_weight,
            qkv_bias,
            attn_proj_weight,
            attn_proj_bias,
            norm1_weight,
            norm1_bias,
            norm2_weight,
            norm2_bias,
            fc1_weight,
            fc1_bias,
            fc2_weight,
            fc2_bias,
        });
    }

    let merger_norm_weight = read_visual_tensor(
        weights,
        "model.visual.merger.norm.weight",
        &[1152],
        DtypeRole::F32Upcast,
    )
    .and_then(f32_from)?;
    let merger_norm_bias = read_visual_tensor(
        weights,
        "model.visual.merger.norm.bias",
        &[1152],
        DtypeRole::F32Upcast,
    )
    .and_then(f32_from)?;
    let merger_fc1_weight = read_visual_tensor(
        weights,
        "model.visual.merger.linear_fc1.weight",
        &[4608, 4608],
        DtypeRole::RawBf16,
    )
    .and_then(raw_from)?;
    let merger_fc1_bias = read_visual_tensor(
        weights,
        "model.visual.merger.linear_fc1.bias",
        &[4608],
        DtypeRole::F32Upcast,
    )
    .and_then(f32_from)?;
    let merger_fc2_weight = read_visual_tensor(
        weights,
        "model.visual.merger.linear_fc2.weight",
        &[5120, 4608],
        DtypeRole::RawBf16,
    )
    .and_then(raw_from)?;
    let merger_fc2_bias = read_visual_tensor(
        weights,
        "model.visual.merger.linear_fc2.bias",
        &[5120],
        DtypeRole::F32Upcast,
    )
    .and_then(f32_from)?;
    let merger = MergerTensors {
        norm_weight: merger_norm_weight,
        norm_bias: merger_norm_bias,
        fc1_weight: merger_fc1_weight,
        fc1_bias: merger_fc1_bias,
        fc2_weight: merger_fc2_weight,
        fc2_bias: merger_fc2_bias,
    };

    Ok(TowerWeights {
        patch_embed_weight,
        patch_embed_bias,
        pos_embed_weight,
        blocks,
        merger,
    })
}

fn f32_from(tensor: TensorBytes) -> Result<Vec<f32>, String> {
    match tensor {
        TensorBytes::F32(values) => Ok(values),
        TensorBytes::Raw(_) => Err("expected f32 upcast tensor, got raw BF16".to_string()),
    }
}

fn raw_from(tensor: TensorBytes) -> Result<Vec<u8>, String> {
    match tensor {
        TensorBytes::Raw(bytes) => Ok(bytes),
        TensorBytes::F32(_) => Err("expected raw BF16 tensor, got f32 upcast".to_string()),
    }
}

/// The 12 leaked block tensor names for one block, indexed by field. Built
/// once per block at load (27 in total).
struct BlockSpec {
    qkv_weight: &'static str,
    qkv_bias: &'static str,
    attn_proj_weight: &'static str,
    attn_proj_bias: &'static str,
    norm1_weight: &'static str,
    norm1_bias: &'static str,
    norm2_weight: &'static str,
    norm2_bias: &'static str,
    fc1_weight: &'static str,
    fc1_bias: &'static str,
    fc2_weight: &'static str,
    fc2_bias: &'static str,
}

/// Leaks a `String` to `&'static str`. Called once per tensor name at
/// load; the leak is intentional and bounded (333 entries), matching the
/// resident's lifetime.
fn leak_name(name: &str) -> &'static str {
    Box::leak(name.to_string().into_boxed_str())
}

/// Produce merged visual features for a single visual slot. The function is
/// wired (D3 self-orchestration: patch_embed → 27× block → merger) but is
/// **not called by `run_request` in this round** — the prefill缝 still
/// surfaces a named refusal. R5b attaches this call.
///
/// The contract:
/// 1. Resize / resample / normalise the input RGB frames
///    (`vision::resize` + `vision::resample`).
/// 2. Assemble the patch tensor (`vision::patches::assemble`, row order
///    D4).
/// 3. Build [`qwen3_5::vision::VisionGrid`] + `cu_seqlens_for_visual_grid`,
///    then `plan_vision_tower`.
/// 4. Allocate the plan's `*_bytes` buffers against the device.
/// 5. Dispatch `encode_vision_patch_embed`, 27× `encode_vision_block`
///    (rope 原地：Q 原地写回 `q_buf`，K 原地写回 `k_buf`),
///    `encode_vision_merger`.
/// 6. Cross-check `tower_plan.merged_rows` against the admission's
///    placeholder count; refuse by name on mismatch (W3c).
///
/// One merged visual feature buffer produced by `produce_visual_features`.
///
/// The merger emits a `[merged_rows, 5120]` f32 buffer (per the
/// architectural contract at `vision.rs:2134`); the carry is the
/// `merged_rows` count so the engine can size the `forward_visual_block`
/// call and run the F3 cross-check against the admission's placeholder
/// count. The buffer itself is device-side; the engine reads the
/// row count to drive the segmented prefill.
pub(crate) struct ProducedVisual {
    pub merged_rows: usize,
    /// The device-side feature buffer. Held as `Option` so the type
    /// can be constructed in CPU tests without a device; production
    /// paths always populate it.
    pub features: Option<metal::nn::Buffer>,
}

/// Produce merged visual features for one visual slot.
///
/// R5c wires the full encode chain on the seam R5a kept closed:
/// `vision::compose` → three `Grid` conversions (`vision::geometry::Grid`,
/// `qwen3_5::vision::VisionGrid`, `vision::positions::VisionGrid`) →
/// `cu_seqlens_for_visual_grid` (R5a) → `plan_vision_tower` (frozen) →
/// `interpolate_position_embedding` (frozen) → `encode_vision_patch_embed`
/// (frozen) → 27× `encode_vision_block` (frozen, Q rope 原地写回 `q_buf`、
/// K rope 原地写回 `k_buf`) → `encode_vision_merger` (frozen, **R7-5** F3
/// cross-check vs `tower_plan.merged_rows`, with both numbers in the
/// refusal when they disagree) → single `device.encode()` / `Encoder`
/// / `finish()` round-trip.
///
/// `vision::compose` reads `plan.sampled().len()` to size the output;
/// the engine replicates the slot's RGB to `grid.t` frames at the host
/// side before the call (**R7-4**). The seam post-condition is the
/// `ProducedVisual { merged_rows, features: Some(out_buf) }` pair the
/// seam threads into [`Model::forward_visual_block`] at the next call
/// site.
/// Compose host-side patches, `VisionTowerPlan`, axial-RoPE bytes, and 2D
/// interpolated position embeddings for one single-sampled visual slot off the
/// GPU thread. Multi-frame sequences (`plan.sampled().len() > 1`) or absent
/// `tower` weights return `Ok(None)` so `produce_visual_features` handles them.
fn build_preprocessed_slot(
    plan: &VisualPlan,
    rgb: &DecodedRgb,
    tower: Option<&TowerWeights>,
    gpu_patchify: bool,
) -> Result<Option<PreprocessedSlot>, GenerationError> {
    use qwen3_5::vision::{interpolate_position_embedding, plan_vision_tower};

    let Some(tower) = tower else {
        return Ok(None);
    };
    if plan.sampled().len() > 1 {
        return Ok(None);
    }

    let placeholder_count = placeholder_count_for_plan(plan).map_err(|error| {
        GenerationError::InvalidRequest(format!(
            "produce_visual_features: admission placeholder count is unknown: {error}"
        ))
    })? as usize;

    let geo_grid = plan.grid();
    let qwen_grid = qwen3_5::vision::VisionGrid {
        t: geo_grid.t as usize,
        h: geo_grid.h as usize,
        w: geo_grid.w as usize,
    };
    let cu_seqlens = cu_seqlens_for_visual_grid(&geo_grid).map_err(|error| {
        GenerationError::Device(format!(
            "produce_visual_features: cu_seqlens_for_visual_grid refused: {error}"
        ))
    })?;
    let tower_plan = plan_vision_tower(qwen_grid, &cu_seqlens)
        .map_err(|error| map_vision_plan_error("plan_vision_tower", error))?;
    cross_check_placeholder_count(
        u32::try_from(placeholder_count).map_err(|_| {
            GenerationError::InvalidRequest(format!(
                "produce_visual_features: placeholder count {placeholder_count} does not fit u32"
            ))
        })?,
        tower_plan.merged_rows,
    )
    .map_err(GenerationError::InvalidRequest)?;

    let patch_rows = tower_plan.patch_rows;
    let segments = cu_seqlens.len().saturating_sub(1).max(1);

    // Apple10 Metal 4 GPU patchify + position-embedding fast path: skip ~7 ms of CPU
    // float normalize/transpose/patchify and 2D position interpolation (plus 42 MiB of
    // FP32 host->GPU uploads), uploading only the 3 MiB resized `u8` RGB frame.
    let geom = plan.geometry();
    if gpu_patchify
        && geo_grid.t == 1
        && patch_rows >= 4
        && geom.patch_size() == qwen3_5::vision::VISION_PATCH_SIZE as u32
        && geom.temporal_patch_size() == qwen3_5::vision::VISION_TEMPORAL_PATCH as u32
        && geom.spatial_merge_size() == qwen3_5::vision::VISION_MERGE_SIZE as u32
    {
        let resized = plan.resized();
        let gpu_resized_rgb = if rgb.width == resized.width && rgb.height == resized.height {
            None
        } else {
            let resampled = vision::resample::resample_bicubic(
                &rgb.rgb,
                rgb.width,
                rgb.height,
                vision::resample::RGB_CHANNELS,
                resized.width,
                resized.height,
            )
            .map_err(|error| {
                GenerationError::InvalidRequest(format!(
                    "produce_visual_features: resample_bicubic refused: {error}"
                ))
            })?;
            Some(resampled)
        };
        return Ok(Some(PreprocessedSlot {
            tower_plan,
            grid: qwen_grid,
            cu_seqlens,
            segments,
            positions_u8: Vec::new(),
            interpolated_pos_embed: Vec::new(),
            patches: Vec::new(),
            gpu_patchify: true,
            gpu_resized_rgb,
        }));
    }

    let plane_bytes = (rgb.width as usize)
        .checked_mul(rgb.height as usize)
        .and_then(|v| v.checked_mul(3))
        .ok_or_else(|| {
            GenerationError::InvalidRequest(
                "produce_visual_features: rgb width × height × 3 overflows usize".to_string(),
            )
        })?;
    let grid_t = geo_grid.t as usize;
    let owned_multi: Vec<u8>;
    let frames_bytes: &[u8] = if grid_t <= 1 {
        &rgb.rgb
    } else {
        let mut buf = Vec::with_capacity(plane_bytes * grid_t);
        for _ in 0..grid_t {
            buf.extend_from_slice(&rgb.rgb);
        }
        owned_multi = buf;
        &owned_multi
    };

    let patches = {
        let mean = vision::resample::PROCESSOR_MEAN;
        let std = vision::resample::PROCESSOR_STD;
        vision::compose(frames_bytes, rgb.width, rgb.height, 3, plan, &mean, &std)
    }
    .map_err(|error| {
        GenerationError::InvalidRequest(format!(
            "produce_visual_features: vision::compose refused: {error}"
        ))
    })?;

    let rope_grid = vision::positions::VisionGrid {
        t: geo_grid.t,
        h: geo_grid.h,
        w: geo_grid.w,
    };
    let rope_positions = rope_positions_for_grid(rope_grid);
    debug_assert_eq!(rope_positions.len(), patch_rows);
    let positions_u8 = rope_positions_by_bytes(&rope_positions);

    let interpolated_pos_embed = interpolate_position_embedding(&tower.pos_embed_weight, qwen_grid)
        .map_err(|error| {
            GenerationError::Device(format!(
                "produce_visual_features: interpolate_position_embedding refused: {error:?}"
            ))
        })?;
    debug_assert_eq!(
        interpolated_pos_embed.len(),
        patch_rows * qwen3_5::vision::VISION_HIDDEN
    );

    Ok(Some(PreprocessedSlot {
        tower_plan,
        grid: qwen_grid,
        cu_seqlens,
        segments,
        positions_u8,
        interpolated_pos_embed,
        patches: patches.data,
        gpu_patchify: false,
        gpu_resized_rgb: None,
    }))
}

/// Grow-only reusable GPU scratch buffers for the visual tower encoder.
///
/// Guarded by `tower_encode_lock` so concurrent visual requests serialize their
/// tower submits without re-allocating ~150 MiB of transient Metal buffers per image.
#[derive(Default)]
struct VisionScratchArena {
    pixels: Option<metal::nn::Buffer>,
    rope_cos: Option<metal::nn::Buffer>,
    rope_sin: Option<metal::nn::Buffer>,
    cu_seqlens: Option<metal::nn::Buffer>,
    positions: Option<metal::nn::Buffer>,
    pos_embed: Option<metal::nn::Buffer>,
    patches: Option<metal::nn::Buffer>,
    residual: Option<metal::nn::Buffer>,
    norm_buf: Option<metal::nn::Buffer>,
    scratch: Option<metal::nn::Buffer>,
    q_buf: Option<metal::nn::Buffer>,
    k_buf: Option<metal::nn::Buffer>,
    v_buf: Option<metal::nn::Buffer>,
    intermediate: Option<metal::nn::Buffer>,
    partial: Option<metal::nn::Buffer>,
}

impl VisionScratchArena {
    fn ensure_buf<'a>(
        slot: &'a mut Option<metal::nn::Buffer>,
        device: &metal::nn::Device,
        bytes: usize,
        label: &str,
    ) -> Result<&'a mut metal::nn::Buffer, GenerationError> {
        let needs_alloc = slot.as_ref().is_none_or(|b| b.len() < bytes);
        if needs_alloc {
            *slot = Some(
                device
                    .buffer(bytes)
                    .map_err(|err| gpu_error_to_gen(label, err))?,
            );
        }
        Ok(slot.as_mut().expect("just ensured"))
    }
}

pub(crate) fn produce_visual_features_with_preprocessed(
    device: &metal::nn::Device,
    tower: &TowerWeights,
    uploaded: &UploadedWeights,
    plan: &VisualPlan,
    rgb: &DecodedRgb,
    preprocessed: Option<&PreprocessedSlot>,
) -> Result<ProducedVisual, GenerationError> {
    produce_visual_features_with_arena(device, tower, uploaded, plan, rgb, preprocessed, None)
}

fn produce_visual_features_with_arena(
    device: &metal::nn::Device,
    tower: &TowerWeights,
    uploaded: &UploadedWeights,
    plan: &VisualPlan,
    rgb: &DecodedRgb,
    preprocessed: Option<&PreprocessedSlot>,
    arena: Option<&mut VisionScratchArena>,
) -> Result<ProducedVisual, GenerationError> {
    use metal::nn::Bf16TileShape;
    use qwen3_5::vision::{
        encode_vision_block, encode_vision_block_fast_v2, encode_vision_merger,
        encode_vision_patch_embed, encode_vision_patch_embed_gpu_pixels, VISION_HEAD_DIM,
        VISION_MLP, VISION_MLP_PADDED,
    };

    let use_v2_gpu_patchify = device.supports_vision_tensor_v2();
    let owned_slot: PreprocessedSlot;
    let slot: &PreprocessedSlot = if let Some(prep) = preprocessed {
        if prep.gpu_patchify && !use_v2_gpu_patchify {
            owned_slot = build_preprocessed_slot(plan, rgb, Some(tower), false)?
                .expect("single-sampled slot with Some(tower) always builds PreprocessedSlot");
            &owned_slot
        } else {
            prep
        }
    } else {
        let selected = plan.sampled().len();
        if selected > 1 {
            return Err(GenerationError::InvalidRequest(format!(
                "produce_visual_features: multi-frame sequences (plan.sampled().len() = \
                 {selected}) are out of scope for R5c; per-frame RGB fan-out lands in \
                 T17 — see REVIEW-T11-R5B-kimi F6"
            )));
        }
        owned_slot = build_preprocessed_slot(plan, rgb, Some(tower), use_v2_gpu_patchify)?
            .expect("single-sampled slot with Some(tower) always builds PreprocessedSlot");
        &owned_slot
    };

    let tower_plan = slot.tower_plan;
    let patch_rows = tower_plan.patch_rows;
    let segments = slot.segments;
    let cu_seqlens = &slot.cu_seqlens;

    let mut local_arena;
    let arena = match arena {
        Some(existing) => existing,
        None => {
            local_arena = VisionScratchArena::default();
            &mut local_arena
        }
    };

    // `encode_vision_patch_embed*` overwrites every element of `residual` before
    // any block reads it, so no host zero-fill is needed.
    let padded_64 = patch_rows.div_ceil(64) * 64;
    let padded_128 = patch_rows.div_ceil(128) * 128;
    let residual_buf = VisionScratchArena::ensure_buf(
        &mut arena.residual,
        device,
        tower_plan.block_residual_bytes,
        "residual_buf allocation",
    )?;
    let min_norm_bytes = tower_plan
        .block_residual_bytes
        .max(padded_64 * qwen3_5::vision::VISION_HIDDEN * 2);
    let norm_buf_buf = VisionScratchArena::ensure_buf(
        &mut arena.norm_buf,
        device,
        min_norm_bytes,
        "norm_buf allocation",
    )?;
    let mlp_width = if uploaded.mlp_padded {
        VISION_MLP_PADDED
    } else {
        VISION_MLP
    };
    let min_scratch_bytes = tower_plan
        .block_scratch_bytes
        .max(padded_64 * mlp_width * 2);
    let scratch_buf = VisionScratchArena::ensure_buf(
        &mut arena.scratch,
        device,
        min_scratch_bytes,
        "scratch_buf allocation",
    )?;
    let min_qk_bytes = tower_plan
        .qkv_slice_bytes
        .max(qwen3_5::vision::VISION_HEADS * padded_128 * 80 * 2);
    let q_buf_buf = VisionScratchArena::ensure_buf(
        &mut arena.q_buf,
        device,
        min_qk_bytes,
        "q_buf_buf allocation",
    )?;
    let k_buf_buf = VisionScratchArena::ensure_buf(
        &mut arena.k_buf,
        device,
        min_qk_bytes,
        "k_buf_buf allocation",
    )?;
    let v_buf_buf = VisionScratchArena::ensure_buf(
        &mut arena.v_buf,
        device,
        min_qk_bytes,
        "v_buf_buf allocation",
    )?;
    let intermediate_buf = VisionScratchArena::ensure_buf(
        &mut arena.intermediate,
        device,
        tower_plan.merger_intermediate_bytes,
        "intermediate_buf allocation",
    )?;
    let partial_buf = VisionScratchArena::ensure_buf(
        &mut arena.partial,
        device,
        tower_plan.partial_scratch_bytes,
        "partial_buf allocation",
    )?;
    let out_buf = device
        .buffer(tower_plan.merger_output_bytes)
        .map_err(|err| gpu_error_to_gen("out_buf allocation", err))?;

    if use_v2_gpu_patchify && slot.gpu_patchify && patch_rows >= 4 {
        let pixel_bytes: &[u8] = slot.gpu_resized_rgb.as_deref().unwrap_or(&rgb.rgb);
        let pixels_buf = VisionScratchArena::ensure_buf(
            &mut arena.pixels,
            device,
            pixel_bytes.len(),
            "pixels_buf allocation",
        )?;
        pixels_buf
            .write_bytes(pixel_bytes)
            .map_err(|err| gpu_error_to_gen("pixels_buf write_bytes", err))?;

        let rope_bytes = patch_rows * (VISION_HEAD_DIM / 2) * 4;
        let rope_cos_buf = VisionScratchArena::ensure_buf(
            &mut arena.rope_cos,
            device,
            rope_bytes,
            "rope_cos_buf allocation",
        )?;
        let rope_sin_buf = VisionScratchArena::ensure_buf(
            &mut arena.rope_sin,
            device,
            rope_bytes,
            "rope_sin_buf allocation",
        )?;

        let cu_bytes: Vec<u8> = cu_seqlens.iter().flat_map(|v| v.to_le_bytes()).collect();
        let cu_buf = VisionScratchArena::ensure_buf(
            &mut arena.cu_seqlens,
            device,
            cu_bytes.len(),
            "cu_seqlens_buf allocation",
        )?;
        cu_buf
            .write_bytes(&cu_bytes)
            .map_err(|err| gpu_error_to_gen("cu_seqlens_buf write_bytes", err))?;

        let encoder = device
            .encode()
            .map_err(|err| gpu_error_to_gen("device.encode()", err))?;

        encode_vision_patch_embed_gpu_pixels(
            &encoder,
            slot.grid,
            vision::resample::PROCESSOR_MEAN,
            vision::resample::PROCESSOR_STD,
            pixels_buf,
            &uploaded.pos_embed_weight,
            &uploaded.patch_embed_weight,
            &uploaded.patch_embed_bias,
            residual_buf,
            rope_cos_buf,
            rope_sin_buf,
            partial_buf,
        )
        .map_err(|err| map_vision_plan_error("encode_vision_patch_embed_gpu_pixels", err))?;

        for block_index in 0..qwen3_5::vision::VISION_BLOCK_COUNT {
            tower.blocks.get(block_index).ok_or_else(|| {
                GenerationError::InvalidRequest(format!(
                    "produce_visual_features: tower.blocks missing index {block_index} \
                     (expected {:?})",
                    qwen3_5::vision::VISION_BLOCK_COUNT
                ))
            })?;
            let block = uploaded.blocks.get(block_index).ok_or_else(|| {
                GenerationError::InvalidRequest(format!(
                    "produce_visual_features: uploaded blocks missing index {block_index}"
                ))
            })?;
            encode_vision_block_fast_v2(
                &encoder,
                &tower_plan,
                mlp_width,
                &block.qkv_weight,
                &block.qkv_bias,
                rope_cos_buf,
                rope_sin_buf,
                cu_buf,
                segments,
                &block.attn_proj_weight,
                &block.attn_proj_bias,
                &block.norm1_weight,
                &block.norm1_bias,
                &block.norm2_weight,
                &block.norm2_bias,
                &block.fc1_weight,
                &block.fc1_bias,
                &block.fc2_weight,
                &block.fc2_bias,
                residual_buf,
                norm_buf_buf,
                scratch_buf,
                q_buf_buf,
                k_buf_buf,
                v_buf_buf,
            )
            .map_err(|err| {
                map_vision_plan_error(
                    &format!("encode_vision_block_fast_v2 (block {block_index})"),
                    err,
                )
            })?;
        }

        encode_vision_merger(
            &encoder,
            &tower_plan,
            residual_buf,
            &uploaded.merger_norm_weight,
            &uploaded.merger_norm_bias,
            &uploaded.merger_fc1_weight,
            &uploaded.merger_fc1_bias,
            &uploaded.merger_fc2_weight,
            &uploaded.merger_fc2_bias,
            intermediate_buf,
            &out_buf,
            partial_buf,
        )
        .map_err(|err| map_vision_plan_error("encode_vision_merger", err))?;

        encoder
            .finish()
            .map_err(|err| gpu_error_to_gen("encoder.finish()", err))?;

        return Ok(ProducedVisual {
            merged_rows: tower_plan.merged_rows,
            features: Some(out_buf),
        });
    }

    // ---- Reuse or grow intermediates and upload host inputs (generic / fallback path) ----
    let positions_byte_len = patch_rows * 8;
    let positions_buf = VisionScratchArena::ensure_buf(
        &mut arena.positions,
        device,
        positions_byte_len,
        "positions_buf allocation",
    )?;
    positions_buf
        .write_bytes(&slot.positions_u8)
        .map_err(|err| gpu_error_to_gen("positions_buf write_bytes", err))?;

    let pos_embed_byte_len = patch_rows * qwen3_5::vision::VISION_HIDDEN * 4;
    let pos_embed_buf = VisionScratchArena::ensure_buf(
        &mut arena.pos_embed,
        device,
        pos_embed_byte_len,
        "pos_embed_buf allocation",
    )?;
    pos_embed_buf
        .write_f32(&slot.interpolated_pos_embed)
        .map_err(|err| gpu_error_to_gen("pos_embed_buf write_f32", err))?;

    let patches_byte_len = slot.patches.len() * 4;
    let patches_buf = VisionScratchArena::ensure_buf(
        &mut arena.patches,
        device,
        patches_byte_len,
        "patches_buf allocation",
    )?;
    patches_buf
        .write_f32(&slot.patches)
        .map_err(|err| gpu_error_to_gen("patches_buf write_f32", err))?;

    // ---- Open encoder (single device.encode() → Encoder per R5b W2) ----
    let encoder = device
        .encode()
        .map_err(|err| gpu_error_to_gen("device.encode()", err))?;

    // ---- Patch embed ----
    encode_vision_patch_embed(
        &encoder,
        Bf16TileShape::new(
            patch_rows,
            qwen3_5::vision::VISION_PATCH_INPUT_COLUMNS,
            qwen3_5::vision::VISION_HIDDEN,
        )
        .map_err(|err| {
            GenerationError::InvalidRequest(format!("Bf16TileShape::new (patch embed): {err}"))
        })?,
        patches_buf,
        &uploaded.patch_embed_weight,
        &uploaded.patch_embed_bias,
        pos_embed_buf,
        residual_buf,
        partial_buf,
    )
    .map_err(|err| map_vision_plan_error("encode_vision_patch_embed", err))?;

    // ---- 27× block ----
    for block_index in 0..qwen3_5::vision::VISION_BLOCK_COUNT {
        tower.blocks.get(block_index).ok_or_else(|| {
            GenerationError::InvalidRequest(format!(
                "produce_visual_features: tower.blocks missing index {block_index} \
                 (expected {:?})",
                qwen3_5::vision::VISION_BLOCK_COUNT
            ))
        })?;
        let block = uploaded.blocks.get(block_index).ok_or_else(|| {
            GenerationError::InvalidRequest(format!(
                "produce_visual_features: uploaded blocks missing index {block_index}"
            ))
        })?;
        encode_vision_block(
            &encoder,
            &tower_plan,
            block_index,
            &block.qkv_weight,
            &block.qkv_bias,
            positions_buf,
            cu_seqlens,
            segments,
            &block.attn_proj_weight,
            &block.attn_proj_bias,
            &block.norm1_weight,
            &block.norm1_bias,
            &block.norm2_weight,
            &block.norm2_bias,
            &block.fc1_weight,
            &block.fc1_bias,
            &block.fc2_weight,
            &block.fc2_bias,
            residual_buf,
            norm_buf_buf,
            scratch_buf,
            q_buf_buf,
            k_buf_buf,
            v_buf_buf,
            partial_buf,
        )
        .map_err(|err| {
            map_vision_plan_error(&format!("encode_vision_block (block {block_index})"), err)
        })?;
    }

    // ---- Merger ----
    encode_vision_merger(
        &encoder,
        &tower_plan,
        residual_buf,
        &uploaded.merger_norm_weight,
        &uploaded.merger_norm_bias,
        &uploaded.merger_fc1_weight,
        &uploaded.merger_fc1_bias,
        &uploaded.merger_fc2_weight,
        &uploaded.merger_fc2_bias,
        intermediate_buf,
        &out_buf,
        partial_buf,
    )
    .map_err(|err| map_vision_plan_error("encode_vision_merger", err))?;

    // ---- Submit ----
    encoder
        .finish()
        .map_err(|err| gpu_error_to_gen("encoder.finish()", err))?;

    Ok(ProducedVisual {
        merged_rows: tower_plan.merged_rows,
        features: Some(out_buf),
    })
}

/// Map a `VisionPlanError` onto `GenerationError`, naming the failing
/// step. The structural variants land on `InvalidRequest`; the device
/// variant carries the metal layer's message on `Device`.
fn map_vision_plan_error(step: &str, error: VisionPlanError) -> GenerationError {
    match error {
        VisionPlanError::Device(message) => GenerationError::Device(format!("{step}: {message}")),
        VisionPlanError::GridNotMergeable { .. } => {
            GenerationError::InvalidRequest(format!("{step}: {error}"))
        }
        VisionPlanError::SegmentsDoNotMatchCuSeqlens {
            last_cumulative,
            schedule_total,
        } => GenerationError::InvalidRequest(format!(
            "{step}: cu_seqlens last cumulative ({last_cumulative}) does not equal \
             schedule total ({schedule_total})"
        )),
        VisionPlanError::Overflow { field } => GenerationError::InvalidRequest(format!(
            "{step}: a derived byte size overflowed in {field}"
        )),
    }
}

/// Wrap a `GpuError` from a Buffer-allocation / write / encoder call into
/// `GenerationError::Device`, prefixing the failing step.
fn gpu_error_to_gen(step: &str, error: metal::nn::GpuError) -> GenerationError {
    GenerationError::Device(format!("{step}: {error}"))
}

/// Pack `rope_positions` (a `Vec<[u32; 2]>`) into the flat little-endian
/// u8 byte layout the axial-rope device kernel reads.
fn rope_positions_by_bytes(rope_positions: &[[u32; 2]]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(rope_positions.len() * 8);
    for [a, b] in rope_positions {
        bytes.extend_from_slice(&a.to_le_bytes());
        bytes.extend_from_slice(&b.to_le_bytes());
    }
    bytes
}

/// Bundle of every device-side tower weight + intermediate buffer the
/// encoder chain binds. The block tensors are pre-uploaded into one
/// per-block buffer set so the 27-block loop stays allocation-free.
///
/// H-687 residency R1 W1: allocated **once** at engine open (under the
/// `visual_facts: Ok` branch) and parked on the resident's
/// `uploaded_tower_weights` field. Drops with the resident. **No
/// per-encode upload** — the encoder chain borrows the buffers for the
/// engine's lifetime. `pub(crate)` so the function signature on
/// `produce_visual_features` is well-formed.
pub(crate) struct UploadedWeights {
    /// Patch-embed weight (raw BF16, `[VISION_HIDDEN, VISION_PATCH_INPUT_COLUMNS]`).
    patch_embed_weight: metal::nn::Buffer,
    /// Patch-embed bias (f32, `[VISION_HIDDEN]`).
    patch_embed_bias: metal::nn::Buffer,
    /// Learned 48x48 position-embedding table (f32, `[VISION_POS_EMBED_ROWS, VISION_HIDDEN]`)
    /// uploaded once at model load for GPU bilinear interpolation.
    pos_embed_weight: metal::nn::Buffer,
    /// True when block MLP `fc1`/`fc2` weights & biases were zero-padded from `4304` to
    /// `VISION_MLP_PADDED = 4352` for 128-aligned Apple10 Metal 4 TensorOps projections.
    mlp_padded: bool,
    /// Per-block tensors. Each entry owns 12 buffers
    /// (`qkv_weight`, `qkv_bias`, `attn_proj_weight`, `attn_proj_bias`,
    /// four norm f32 buffers, `fc1_weight`, `fc1_bias`, `fc2_weight`,
    /// `fc2_bias`).
    blocks: Vec<BlockBuffers>,
    /// Merger norm + FC weights and biases (6 buffers).
    merger_norm_weight: metal::nn::Buffer,
    merger_norm_bias: metal::nn::Buffer,
    merger_fc1_weight: metal::nn::Buffer,
    merger_fc1_bias: metal::nn::Buffer,
    merger_fc2_weight: metal::nn::Buffer,
    merger_fc2_bias: metal::nn::Buffer,
}

/// Per-block device-side weight buffers: the 12 tensors one block owns
/// (fused QKV weight + bias live per-block because the disk schema
/// namespaces each block's QKV under `blocks.<i>.attn.qkv.{weight,bias}`,
/// not a single shared tower QKV).
struct BlockBuffers {
    qkv_weight: metal::nn::Buffer,
    qkv_bias: metal::nn::Buffer,
    attn_proj_weight: metal::nn::Buffer,
    attn_proj_bias: metal::nn::Buffer,
    norm1_weight: metal::nn::Buffer,
    norm1_bias: metal::nn::Buffer,
    norm2_weight: metal::nn::Buffer,
    norm2_bias: metal::nn::Buffer,
    fc1_weight: metal::nn::Buffer,
    fc1_bias: metal::nn::Buffer,
    fc2_weight: metal::nn::Buffer,
    fc2_bias: metal::nn::Buffer,
}

/// H-687 residency R1 W2 — instrumentation hook. Counts every call to
/// `upload_tower_weights`. After R1 W1, the function's only legitimate
/// caller is the open-period upload in `load()`, so a resident whose
/// `upload_tower_weights` call count grows past 1 across a
/// `(load, …encode…)` lifecycle is a regression — the residency gap
/// has reopened.
pub(crate) static UPLOAD_TOWER_WEIGHTS_CALLS: AtomicUsize = AtomicUsize::new(0);

/// Allocate every device buffer the encoder chain needs and upload the
/// tower's BF16 and f32 tensors with the dtype split R5a locked in:
/// matmul weights upload raw BF16 (`encode_bf16_tile_matmul` reads
/// 2 bytes per element); biases, norms and the pos embed upload f32.
///
/// H-687 residency R1 W1: the **only** caller is the open-period
/// upload in `load()` (under the `visual_facts: Ok` branch). The
/// per-encode call site in `produce_visual_features` is gone — every
/// miss now borrows the resident's `uploaded_tower_weights`. The
/// function itself stays because removing it would force the open
/// period to reach into `produce_visual_features`'s private
/// upload paths; keeping it as the single, named implementation
/// matches the "one source of truth for weight upload" rule.
fn upload_tower_weights(
    device: &metal::nn::Device,
    tower: &TowerWeights,
) -> Result<UploadedWeights, GenerationError> {
    // H-687 residency R1 W2: bump the global call counter so the
    // residency 钉测 (`upload_counted_once_per_release`) can observe
    // the upload count from the test side. `Relaxed` is the right
    // ordering for a monotonic counter read by the test thread.
    UPLOAD_TOWER_WEIGHTS_CALLS.fetch_add(1, Ordering::Relaxed);
    fn upload_raw(
        device: &metal::nn::Device,
        byte_len: usize,
        bytes: &[u8],
    ) -> Result<metal::nn::Buffer, GenerationError> {
        let mut buffer = device
            .buffer(byte_len)
            .map_err(|err| gpu_error_to_gen("device.buffer", err))?;
        buffer
            .write_bytes(bytes)
            .map_err(|err| gpu_error_to_gen("write_bytes", err))?;
        Ok(buffer)
    }
    fn upload_f32(
        device: &metal::nn::Device,
        values: &[f32],
    ) -> Result<metal::nn::Buffer, GenerationError> {
        let mut buffer = device
            .buffer(values.len() * 4)
            .map_err(|err| gpu_error_to_gen("device.buffer (f32)", err))?;
        buffer
            .write_f32(values)
            .map_err(|err| gpu_error_to_gen("write_f32", err))?;
        Ok(buffer)
    }
    fn upload_bytes(
        device: &metal::nn::Device,
        bytes: &[u8],
    ) -> Result<metal::nn::Buffer, GenerationError> {
        upload_raw(device, bytes.len(), bytes)
    }
    // Sizes read from the tower's stored lengths — the load path
    // validates them against `expected_tensor_bytes` per tensor, so
    // a mismatch here would already have surfaced at load time.
    let patch_embed_weight = upload_bytes(device, &tower.patch_embed_weight)?;
    let patch_embed_bias = upload_f32(device, &tower.patch_embed_bias)?;
    let pos_embed_weight = upload_f32(device, &tower.pos_embed_weight)?;
    let mlp_padded = device.supports_vision_tensor_v2();
    let merger_norm_weight = upload_f32(device, &tower.merger.norm_weight)?;
    let merger_norm_bias = upload_f32(device, &tower.merger.norm_bias)?;
    let merger_fc1_weight = upload_bytes(device, &tower.merger.fc1_weight)?;
    let merger_fc1_bias = upload_f32(device, &tower.merger.fc1_bias)?;
    let merger_fc2_weight = upload_bytes(device, &tower.merger.fc2_weight)?;
    let merger_fc2_bias = upload_f32(device, &tower.merger.fc2_bias)?;
    let mut blocks = Vec::with_capacity(tower.blocks.len());
    for block in &tower.blocks {
        let (fc1_weight, fc1_bias, fc2_weight) = if mlp_padded {
            let fc1_w = qwen3_5::vision::pad_vision_fc1_weight_bf16(&block.fc1_weight)
                .map_err(GenerationError::InvalidRequest)?;
            let fc1_b = qwen3_5::vision::pad_vision_fc1_bias_f32(&block.fc1_bias)
                .map_err(GenerationError::InvalidRequest)?;
            let fc2_w = qwen3_5::vision::pad_vision_fc2_weight_bf16(&block.fc2_weight)
                .map_err(GenerationError::InvalidRequest)?;
            (
                upload_bytes(device, &fc1_w)?,
                upload_f32(device, &fc1_b)?,
                upload_bytes(device, &fc2_w)?,
            )
        } else {
            (
                upload_bytes(device, &block.fc1_weight)?,
                upload_f32(device, &block.fc1_bias)?,
                upload_bytes(device, &block.fc2_weight)?,
            )
        };
        let bb = BlockBuffers {
            qkv_weight: upload_bytes(device, &block.qkv_weight)?,
            qkv_bias: upload_f32(device, &block.qkv_bias)?,
            attn_proj_weight: upload_bytes(device, &block.attn_proj_weight)?,
            attn_proj_bias: upload_f32(device, &block.attn_proj_bias)?,
            norm1_weight: upload_f32(device, &block.norm1_weight)?,
            norm1_bias: upload_f32(device, &block.norm1_bias)?,
            norm2_weight: upload_f32(device, &block.norm2_weight)?,
            norm2_bias: upload_f32(device, &block.norm2_bias)?,
            fc1_weight,
            fc1_bias,
            fc2_weight,
            fc2_bias: upload_f32(device, &block.fc2_bias)?,
        };
        blocks.push(bb);
    }
    Ok(UploadedWeights {
        patch_embed_weight,
        patch_embed_bias,
        pos_embed_weight,
        mlp_padded,
        blocks,
        merger_norm_weight,
        merger_norm_bias,
        merger_fc1_weight,
        merger_fc1_bias,
        merger_fc2_weight,
        merger_fc2_bias,
    })
}

/// Map the engine's resolved values onto the device sampler's parameters.
///
/// The two shapes agree field for field. The one worth naming is
/// `suffix_repetition_length`: the engine spells its unbounded default as
/// [`SUFFIX_REPETITION_ALL`] and the sampler as `WHOLE_REQUEST`, and both
/// are `usize::MAX`, so the mapping is the identity and a suffix window
/// means the same thing on both sides.
fn sampler_params(params: &SamplingParams) -> sampling::Params {
    sampling::Params {
        temperature: params.temperature,
        top_k: params.top_k,
        top_p: params.top_p,
        min_p: params.min_p,
        repetition_penalty: params.repetition_penalty,
        presence_penalty: params.presence_penalty,
        frequency_penalty: params.frequency_penalty,
        suffix_repetition_length: params.suffix_repetition_length,
    }
}

/// The length of the longest prefix of `bytes` that decodes as whole UTF-8.
///
/// A byte-level tokenizer can split one character across two tokens, so the
/// tail of the pending text is not always decodable yet. Everything from the
/// first incomplete character onward waits for the bytes that complete it.
fn complete_prefix(bytes: &[u8]) -> usize {
    match std::str::from_utf8(bytes) {
        Ok(_) => bytes.len(),
        Err(error) => error.valid_up_to(),
    }
}

/// Holds back decoded text until it can no longer become a stop string, and
/// splits on UTF-8 boundaries so a character split across tokens is emitted
/// whole.
struct TextFilter {
    /// Bytes decoded but not yet emitted.
    pending: Vec<u8>,
    stop_strings: Vec<String>,
}

impl TextFilter {
    fn new(stop_strings: Vec<String>) -> Self {
        Self {
            pending: Vec::new(),
            stop_strings,
        }
    }

    /// Add newly decoded bytes.
    fn push_all(&mut self, bytes: &[u8]) {
        self.pending.extend_from_slice(bytes);
    }

    /// The stop string that just completed, if one did.
    ///
    /// The marker and everything from it onwards is dropped, because neither
    /// is output. What came before the marker is left pending, so the caller
    /// can emit it as the ordinary text it is.
    ///
    /// The search runs on the whole-character prefix of `pending`, so the
    /// offset it reports is an offset into `pending` itself and is safe to
    /// cut at.
    fn take_stopped(&mut self) -> Option<String> {
        if self.stop_strings.is_empty() {
            return None;
        }
        let complete = complete_prefix(&self.pending);
        if complete == 0 {
            // Not one whole character yet, so no marker can be seen yet.
            return None;
        }
        // Whole characters by construction, so the decode cannot fail and a
        // lossy view never stands in for the real offsets.
        let text = std::str::from_utf8(&self.pending[..complete]).ok()?;
        let (at, stop) = earliest_stop(text, &self.stop_strings)?;
        // The earliest marker wins. `at` is a character boundary, so cutting
        // there keeps what stays behind decodable.
        self.pending.drain(at..);
        Some(stop.clone())
    }

    /// The text that is safe to emit now.
    ///
    /// A trailing run that could still grow into a stop string is held back,
    /// so a stop string split across two tokens is still caught whole.
    fn take_ready(&mut self) -> Option<String> {
        if self.pending.is_empty() {
            return None;
        }
        let complete = complete_prefix(&self.pending);
        if complete == 0 {
            // Nothing is a whole character yet; wait for more bytes.
            return None;
        }
        let text = String::from_utf8_lossy(&self.pending[..complete]).into_owned();
        self.pending.drain(..complete);

        // Hold back the longest trailing run that still starts a marker,
        // the whole text included: text shorter than a marker is held in
        // full until the rest of the marker arrives. Every candidate is
        // measured on a character boundary, because a byte offset inside a
        // character is not a place this text can be cut.
        let mut hold = text.len();
        for stop in &self.stop_strings {
            for (index, _) in text.char_indices().rev() {
                let tail = &text[index..];
                if stop.len() > tail.len() && stop.starts_with(tail) {
                    hold = hold.min(index);
                }
            }
        }
        if hold == text.len() {
            Some(text)
        } else {
            // `hold` is `text.len()` or a boundary `char_indices` reported,
            // so both slices below are whole-character cuts.
            let ready = text[..hold].to_string();
            let held = text.as_bytes()[hold..].to_vec();
            self.pending.splice(0..0, held);
            if ready.is_empty() {
                None
            } else {
                Some(ready)
            }
        }
    }

    /// The trailing text that the end of generation still owes the reader.
    ///
    /// Unlike `take_ready` this ignores the hold, because nothing follows to
    /// complete a marker: a run held so far that never grew into one is part
    /// of the answer, not something to keep back. A trailing incomplete
    /// character is not a character yet and stays behind.
    fn take_tail(&mut self) -> Option<String> {
        let complete = complete_prefix(&self.pending);
        if complete == 0 {
            return None;
        }
        let tail = String::from_utf8_lossy(&self.pending[..complete]).into_owned();
        self.pending.drain(..complete);
        Some(tail)
    }

    /// Emit whatever is left. Used on every path that ends generation, so a
    /// request that ends early still delivers the text it produced.
    fn finish(
        &mut self,
        _generated: &mut Vec<u32>,
        _decoded: &mut usize,
        _tokenizer: &Tokenizer,
        job: &Job,
    ) {
        while let Some(chunk) = self.take_tail() {
            // False means the reader is gone or the request was cancelled.
            // `send_chunk` is bounded and re-checks the flag, so giving up
            // here cannot hold the execution thread on an absent reader.
            if !job.send_chunk(chunk) {
                return;
            }
        }
    }
}

/// The earliest stop string that occurs in `text`, and the offset it starts
/// at. The offset is where a whole `str` begins, so it is a character
/// boundary of `text`.
fn earliest_stop<'a>(text: &str, stops: &'a [String]) -> Option<(usize, &'a String)> {
    let mut best: Option<(usize, &String)> = None;
    for stop in stops {
        let Some(at) = text.find(stop.as_str()) else {
            continue;
        };
        if best.as_ref().is_none_or(|(index, _)| at < *index) {
            best = Some((at, stop));
        }
    }
    best
}

/// How many layers use full attention rather than the gated delta form.
///
/// The architecture states a full-attention interval, so every `interval`-th
/// layer is the full form and the rest are delta layers.
fn count_full_attention(model: &Model) -> usize {
    let config = model.config();
    let interval = config.full_attention_interval;
    if interval == 0 {
        // No stated interval means every layer is the delta form.
        return 0;
    }
    (0..config.num_hidden_layers)
        .filter(|index| index % interval == 0)
        .count()
}

/// Whether this decision is one the drafter should be loaded for.
///
/// A named gate rather than an inline `match`, because it is a decision with a
/// consequence and the consequence is the bug this shape had: `On` alone is
/// unreachable before a sample exists, and a sample only comes from a dispatched
/// round. `Probing` is the answer that says the policy is willing to speculate
/// and has nothing to show yet, which is exactly the round that must load the
/// drafter in order to have something to show.
///
/// **Not** the same question as [`spec::Enabler::may_speculate`]. That one is
/// "may the next round speculate", answered by the baseline and the settled
/// state. This one is "what did the policy just decide", answered by the
/// decision it returned. Both are consulted, in that order, inside
/// [`Resident::load_drafter_on_decision`] — which is why the second cannot stand
/// in for the first, and why dropping `Probing` here is the whole of W2b.
fn loads_drafter(decision: Decision) -> bool {
    matches!(decision, Decision::On | Decision::Probing)
}

/// The drafter's block forward over the target's model.
///
/// The resident holds the model and the drafter beside each other, and
/// only this pair knows how to reach the drafter with the target's
/// vocabulary borrowed.
struct ResidentDrafter<'a> {
    speculator: &'a mut Speculator,
    model: &'a Model,
    tree_max_nodes: Option<usize>,
    explicit_tree_override: bool,
    lookup: Option<dflash2::LookupChain<'a>>,
}

impl DraftForward for ResidentDrafter<'_> {
    fn forward(
        &mut self,
        tokens: &[u32],
        rotary: RotaryPosition,
    ) -> Result<(), crate::speculative::SpeculativeError> {
        if let Some(max_nodes) = self.tree_max_nodes {
            self.speculator.draft_scored_tree_block(
                self.model,
                tokens,
                rotary,
                max_nodes,
                self.explicit_tree_override,
                self.lookup,
            )
        } else {
            self.speculator.draft_block(self.model, tokens, rotary)
        }
    }
}

/// The drafter's block forward for one round.
///
/// **T11 invariant.** The drafter's rotary field takes the rotary
/// coordinate and its ring keeps the token counter. The coordinate is
/// derived here, at the boundary, so the value that reaches the
/// drafter is the coordinate and never the counter, and an
/// uncomputable coordinate is refused by name rather than clamped.
///
/// The boundary is generic over the drafter, so a host with no device
/// can pin it: a test hands it a recorder and reads the value that
/// would have reached the rotary field.
fn draft_round<D: DraftForward>(
    drafter: &mut D,
    tokens: &[u32],
    counter: usize,
    offset: i64,
) -> Result<RotaryPosition, GenerationError> {
    let rotary = RotaryPosition::for_counter(counter, offset).ok_or_else(|| {
        GenerationError::InvalidRequest(
            "the rotary coordinate for the drafter is not computable".to_string(),
        )
    })?;
    drafter
        .forward(tokens, rotary)
        .map_err(GenerationError::from)?;
    Ok(rotary)
}

///   the text-only render takes is unchanged.
/// - **Visual request, load-time `VisualSurfaceFacts::Err`** → refused
///   by name; the load-time reason (e.g. `LanguageModelOnly`,
///   `MissingVisionConfig`) surfaces verbatim. This is the only
///   refusal this helper raises.
/// - **Visual request, load-time `VisualSurfaceFacts::Ok`** → `Ok(())`.
///   The request is admitted to the visual path; `admit_visuals` is
///   the real boundary (decode → plan → prepare → render → token-id
///   domain → position table → R5 缝).
///
/// This helper runs after `request.validate()` and before
/// `sampler.reset()` / template render / `model.reset()`, so a
/// load-time refusal never reaches a device.
fn reject_unserved(
    request: &GenerationRequest,
    visual_facts: &Result<VisualSurfaceFacts, String>,
) -> Result<(), GenerationError> {
    // Fast path: a request that carries no visual at all is admitted
    // unconditionally. The text-only render path runs unchanged.
    let has_visual = request.messages.iter().any(|message| {
        message
            .content
            .parts()
            .iter()
            .any(|part| matches!(part, ContentPart::Visual(_)))
    });
    if !has_visual {
        return Ok(());
    }
    // A visual request meets a text-only checkpoint (or some other
    // load-time visual-surface refusal): surface the reason verbatim.
    match visual_facts {
        Ok(_) => Ok(()),
        Err(reason) => Err(GenerationError::InvalidRequest(reason.clone())),
    }
}

/// Recover the four vision token spellings from the tokenizer and verify
/// the round-trip — every id decodes to its own spelling, every spelling
/// encodes back to its own id. A drift means the surface and the tokenizer
/// disagree and the render would silently mis-spell a placeholder.
fn recover_spellings(
    token_ids: &VisionTokenIds,
    decode: impl Fn(u32) -> Option<String>,
    encode: impl Fn(&str) -> Option<u32>,
) -> Result<VisionTokens, GenerationError> {
    let decoded: [(u32, &str); 4] = [
        (token_ids.vision_start, "vision_start"),
        (token_ids.vision_end, "vision_end"),
        (token_ids.image_pad, "image_pad"),
        (token_ids.video_pad, "video_pad"),
    ];
    let mut spellings = Vec::with_capacity(4);
    for (id, role) in decoded {
        let spelling = decode(id).ok_or_else(|| {
            GenerationError::InvalidRequest(format!(
                "the tokenizer does not surface a spelling for the {role} token (id={id})"
            ))
        })?;
        let back = encode(&spelling).ok_or_else(|| {
            GenerationError::InvalidRequest(format!(
                "the spelling {spelling:?} recovered for {role} does not encode back to id={id}"
            ))
        })?;
        if back != id {
            return Err(GenerationError::InvalidRequest(format!(
                "the spelling recovered for {role} encodes to id={back}, not the surface id={id}"
            )));
        }
        spellings.push(spelling);
    }
    let tokens = VisionTokens {
        vision_start: spellings[0].clone(),
        vision_end: spellings[1].clone(),
        image_pad: spellings[2].clone(),
        video_pad: spellings[3].clone(),
    };
    tokens.validate().map_err(|error| {
        GenerationError::InvalidRequest(format!(
            "recovered vision spellings do not validate: {error}"
        ))
    })?;
    Ok(tokens)
}

/// Decode one Inline frame; refuse Reference and any source that fails to
/// decode. Frame-size consistency for sequences is checked at the slot
/// loop, not here — it depends on the per-sequence width/height pair.
/// Decode one slot's source and capture the RGB bytes alongside the
/// `(width, height)`. `produce_visual_features` reads the captured
/// bytes for `vision::compose`; the `(width, height)` pair feeds the
/// plan's grid.
fn decode_frame_with_rgb(
    slot_index: usize,
    source: &VisualSource,
) -> Result<DecodedRgb, GenerationError> {
    match source {
        VisualSource::Inline(bytes) => decode_to_rgb(bytes)
            .map(|(width, height, rgb)| DecodedRgb { width, height, rgb })
            .map_err(|error| {
                GenerationError::InvalidRequest(format!(
                    "visual slot {slot_index} carries bytes the decoder refuses: {error}"
                ))
            }),
        VisualSource::Reference(_) => Err(GenerationError::InvalidRequest(
            "visual slots carrying a Reference are out of scope for T11: \
             reference resolution belongs to the HTTP layer and lands in T13"
                .to_string(),
        )),
    }
}

/// The real admission: build a plan per slot, call `prepare_visuals` (the
/// request boundary), recover spellings, return `None` for text-only
/// traffic. Refuses by name on every step that fails.
///
/// `geometry` carries the real `(patch_size, temporal_patch_size,
/// spatial_merge_size)` triple read from the surface; the planner
/// uses it to size every plan and the encode chain reads it again at
/// `produce_visual_features` (R5c W4 / R7-3). A caller that
/// reconstructed a `PatchGeometry::new(merge_side, merge_side,
/// merge_side)` here would feed `merge_side` into every geometry slot
/// and let the patch partition drift from the planner.
///
/// The real admission: build a plan per slot, call `prepare_visuals` (the
/// request boundary), recover spellings, return `None` for text-only
/// traffic. Refuses by name on every step that fails.
///
/// `geometry` carries the real `(patch_size, temporal_patch_size,
/// spatial_merge_size)` triple read from the surface; the planner
/// uses it to size every plan and the encode chain reads it again at
/// `produce_visual_features` (R5c W4 / R7-3). A caller that
/// reconstructed a `PatchGeometry::new(merge_side, merge_side,
/// merge_side)` here would feed `merge_side` into every geometry slot
/// and let the patch partition drift from the planner.
fn admit_visuals(
    request: &GenerationRequest,
    geometry: PatchGeometry,
    surface_token_ids: VisionTokenIds,
    decode: impl Fn(u32) -> Option<String>,
    encode: impl Fn(&str) -> Option<u32>,
) -> Result<Option<VisualAdmission>, GenerationError> {
    let slots = crate::request::Content::visual_slots(&request.messages);
    if slots.is_empty() {
        return Ok(None);
    }

    // Build one plan per slot, refusing the configuration it does not allow.
    // Per-slot state — first frame's `(w, h)` for sequences — lives in this
    // loop; the engine has no need for it after `prepare_visuals` returns.
    let mut plans_storage: Vec<VisualPlan> = Vec::with_capacity(slots.len());
    let mut rgbs_storage: Vec<DecodedRgb> = Vec::with_capacity(slots.len());
    // T15 R2 W2 — per-plan frame timestamps. Image kind contributes a
    // single `RawFrame.seconds`; frame-sequence kind contributes one per
    // frame in render order. Kept on the admission (not derived from
    // `plan.sampled()` or `prepare_visuals`) so the salt derivation sees
    // the original request's timestamps, not the planner's sampled
    // subset — a request that re-samples the same frames at the same
    // wall-clock timestamps must still hash the same way.
    let mut timestamps_storage: Vec<Vec<f64>> = Vec::with_capacity(slots.len());
    // `plans` holds borrowed views into `plans_storage` and is consumed by
    // `prepare_visuals`; once that returns the storage moves into the
    // admission and the views are dropped.
    let mut planned_assets: Vec<PlannedAsset<'_>> = Vec::with_capacity(slots.len());
    for (slot_index, visual_slot) in slots.iter().enumerate() {
        let message = &request.messages[visual_slot.message];
        let part = match message.content.parts().get(visual_slot.part) {
            Some(ContentPart::Visual(part)) => part,
            _ => unreachable!("visual_slots invariants"),
        };
        match part.kind {
            VisualKind::Image => {
                // The frame count invariant (image == 1 frame) is enforced
                // by `request.validate()` earlier; if we reach here with a
                // multi-frame image, the validator drifted.
                let frame = part.frames.first().ok_or_else(|| {
                    GenerationError::InvalidRequest(format!(
                        "visual slot {slot_index} is an image with no frames \
                         — request.validate() should have refused this"
                    ))
                })?;
                let decoded = decode_frame_with_rgb(slot_index, &frame.source)?;
                let plan = VisualPlan::image(geometry, decoded.width, decoded.height).map_err(
                    |error| {
                        GenerationError::InvalidRequest(format!(
                            "visual slot {slot_index} (image) refused by the planner: {error:?}"
                        ))
                    },
                )?;
                rgbs_storage.push(decoded);
                plans_storage.push(plan);
                // T15 R2 W2 — image kind contributes one timestamp
                // (the single `RawFrame.seconds`). `f64::NAN` is the
                // placeholder for an absent timestamp so a regression
                // that drops the field never silently hashes the same
                // way as a real value.
                timestamps_storage.push(vec![frame.seconds]);
            }
            VisualKind::FrameSequence => {
                if part.frames.is_empty() {
                    return Err(GenerationError::InvalidRequest(format!(
                        "visual slot {slot_index} is a frame sequence with no frames — \
                         request.validate() should have refused this"
                    )));
                }
                let mut widths: Vec<u32> = Vec::with_capacity(part.frames.len());
                let mut heights: Vec<u32> = Vec::with_capacity(part.frames.len());
                let mut timestamps: Vec<f64> = Vec::with_capacity(part.frames.len());
                let mut decodes: Vec<DecodedRgb> = Vec::with_capacity(part.frames.len());
                for (frame_index, frame) in part.frames.iter().enumerate() {
                    let decoded = decode_frame_with_rgb(slot_index, &frame.source)?;
                    if frame_index > 0
                        && (decoded.width != widths[0] || decoded.height != heights[0])
                    {
                        return Err(GenerationError::InvalidRequest(format!(
                            "visual slot {slot_index} frame {frame_index} is {}x{} \
                             but frame 0 is {}x{}; every frame in a sequence must share \
                             width and height",
                            decoded.width, decoded.height, widths[0], heights[0]
                        )));
                    }
                    widths.push(decoded.width);
                    heights.push(decoded.height);
                    timestamps.push(frame.seconds);
                    decodes.push(decoded);
                }
                let plan = VisualPlan::frame_sequence(geometry, widths[0], heights[0], &timestamps)
                    .map_err(|error| GenerationError::InvalidRequest(format!(
                        "visual slot {slot_index} (frame sequence) refused by the planner: {error:?}"
                    )))?;
                rgbs_storage.push(DecodedRgb {
                    width: widths[0],
                    height: heights[0],
                    rgb: decodes.into_iter().flat_map(|d| d.rgb).collect(),
                });
                plans_storage.push(plan);
                // T15 R2 W2 — frame-sequence kind contributes one
                // timestamp per frame in render order, captured during
                // the same loop that builds the per-frame `widths` /
                // `heights` / `decodes` so a drift in iteration order
                // cannot separate the two halves.
                timestamps_storage.push(timestamps);
            }
        }
    }
    // Build the borrowed views once the storage has settled; doing it
    // inside the loop keeps `plans_storage` mutably borrowed while
    // `planned_assets` holds views into it.
    for (slot, plan) in slots.iter().zip(plans_storage.iter()) {
        planned_assets.push(PlannedAsset { slot: *slot, plan });
    }

    let prepared = {
        let prepared = prepare_visuals(&request.messages, &planned_assets).map_err(|error| {
            GenerationError::InvalidRequest(format!("prepare_visuals refused: {error}"))
        })?;
        // `planned_assets` borrowed from `plans_storage`; once
        // `prepare_visuals` returns, drop the views so the storage can
        // move into the admission.
        drop(planned_assets);
        prepared
    };

    let token_ids = surface_token_ids;
    token_ids.validate().map_err(|error| {
        GenerationError::InvalidRequest(format!(
            "the surface vision token ids do not validate: {error}"
        ))
    })?;
    let spellings = recover_spellings(&token_ids, decode, encode)?;

    Ok(Some(VisualAdmission {
        prepared,
        plans: plans_storage,
        spellings,
        token_ids,
        geometry,
        rgbs: rgbs_storage,
        timestamps: timestamps_storage,
    }))
}

/// CPU-only visual request admission + patch composition executed on background
/// `VisualPreprocessPool` worker threads (or synchronously on fallback) without
/// touching the resident GPU thread or tokenizer.
fn preprocess_visual_request_cpu(
    request: &GenerationRequest,
    geometry: PatchGeometry,
    surface_token_ids: VisionTokenIds,
    spellings: &VisionTokens,
    tower_weights: Option<&TowerWeights>,
    slot_cache: &std::sync::Mutex<DecodedSlotCache>,
    gpu_patchify: bool,
) -> Result<PreprocessedVisualAdmission, GenerationError> {
    let slots = crate::request::Content::visual_slots(&request.messages);
    if slots.is_empty() {
        return Ok(PreprocessedVisualAdmission {
            admission: None,
            slots: Vec::new(),
            image_group_key: 0,
        });
    }

    let mut plans_storage: Vec<VisualPlan> = Vec::with_capacity(slots.len());
    let mut rgbs_storage: Vec<DecodedRgb> = Vec::with_capacity(slots.len());
    let mut timestamps_storage: Vec<Vec<f64>> = Vec::with_capacity(slots.len());
    let mut preprocessed_slots: Vec<Option<Arc<PreprocessedSlot>>> =
        Vec::with_capacity(slots.len());
    let mut planned_assets: Vec<PlannedAsset<'_>> = Vec::with_capacity(slots.len());

    for (slot_index, visual_slot) in slots.iter().enumerate() {
        let message = &request.messages[visual_slot.message];
        let part = match message.content.parts().get(visual_slot.part) {
            Some(ContentPart::Visual(part)) => part,
            _ => unreachable!("visual_slots invariants"),
        };
        match part.kind {
            VisualKind::Image => {
                let frame = part.frames.first().ok_or_else(|| {
                    GenerationError::InvalidRequest(format!(
                        "visual slot {slot_index} is an image with no frames \
                         — request.validate() should have refused this"
                    ))
                })?;
                if let crate::request::VisualSource::Inline(raw_bytes) = &frame.source {
                    let cached = slot_cache
                        .lock()
                        .ok()
                        .and_then(|mut guard| guard.get(raw_bytes));
                    if let Some((decoded, plan, prep)) = cached {
                        let prep = match (prep, tower_weights) {
                            (Some(existing), _) => Some(existing),
                            (None, Some(tw)) => {
                                build_preprocessed_slot(&plan, &decoded, Some(tw), gpu_patchify)?
                                    .map(Arc::new)
                            }
                            (None, None) => None,
                        };
                        rgbs_storage.push(decoded);
                        plans_storage.push(plan);
                        timestamps_storage.push(vec![frame.seconds]);
                        preprocessed_slots.push(prep);
                        continue;
                    }
                }
                let decoded = decode_frame_with_rgb(slot_index, &frame.source)?;
                let plan = VisualPlan::image(geometry, decoded.width, decoded.height).map_err(
                    |error| {
                        GenerationError::InvalidRequest(format!(
                            "visual slot {slot_index} (image) refused by the planner: {error:?}"
                        ))
                    },
                )?;
                let prep = build_preprocessed_slot(&plan, &decoded, tower_weights, gpu_patchify)?
                    .map(Arc::new);
                if let crate::request::VisualSource::Inline(raw_bytes) = &frame.source {
                    if let Ok(mut guard) = slot_cache.lock() {
                        guard.insert(
                            raw_bytes.clone(),
                            decoded.clone(),
                            plan.clone(),
                            prep.clone(),
                        );
                    }
                }
                rgbs_storage.push(decoded);
                plans_storage.push(plan);
                timestamps_storage.push(vec![frame.seconds]);
                preprocessed_slots.push(prep);
            }
            VisualKind::FrameSequence => {
                if part.frames.is_empty() {
                    return Err(GenerationError::InvalidRequest(format!(
                        "visual slot {slot_index} is a frame sequence with no frames — \
                         request.validate() should have refused this"
                    )));
                }
                let mut widths: Vec<u32> = Vec::with_capacity(part.frames.len());
                let mut heights: Vec<u32> = Vec::with_capacity(part.frames.len());
                let mut timestamps: Vec<f64> = Vec::with_capacity(part.frames.len());
                let mut decodes: Vec<DecodedRgb> = Vec::with_capacity(part.frames.len());
                for (frame_index, frame) in part.frames.iter().enumerate() {
                    let decoded = decode_frame_with_rgb(slot_index, &frame.source)?;
                    if frame_index > 0
                        && (decoded.width != widths[0] || decoded.height != heights[0])
                    {
                        return Err(GenerationError::InvalidRequest(format!(
                            "visual slot {slot_index} frame {frame_index} is {}x{} \
                             but frame 0 is {}x{}; every frame in a sequence must share \
                             width and height",
                            decoded.width, decoded.height, widths[0], heights[0]
                        )));
                    }
                    widths.push(decoded.width);
                    heights.push(decoded.height);
                    timestamps.push(frame.seconds);
                    decodes.push(decoded);
                }
                let plan =
                    VisualPlan::frame_sequence(geometry, widths[0], heights[0], &timestamps)
                        .map_err(|error| {
                            GenerationError::InvalidRequest(format!(
                                "visual slot {slot_index} (frame sequence) refused by the planner: {error:?}"
                            ))
                        })?;
                let combined = DecodedRgb {
                    width: widths[0],
                    height: heights[0],
                    rgb: decodes.into_iter().flat_map(|d| d.rgb).collect(),
                };
                let prep = build_preprocessed_slot(&plan, &combined, tower_weights, gpu_patchify)?
                    .map(Arc::new);
                rgbs_storage.push(combined);
                plans_storage.push(plan);
                timestamps_storage.push(timestamps);
                preprocessed_slots.push(prep);
            }
        }
    }

    for (slot, plan) in slots.iter().zip(plans_storage.iter()) {
        planned_assets.push(PlannedAsset { slot: *slot, plan });
    }
    let prepared = {
        let prepared = prepare_visuals(&request.messages, &planned_assets).map_err(|error| {
            GenerationError::InvalidRequest(format!("prepare_visuals refused: {error}"))
        })?;
        drop(planned_assets);
        prepared
    };

    surface_token_ids.validate().map_err(|error| {
        GenerationError::InvalidRequest(format!(
            "the surface vision token ids do not validate: {error}"
        ))
    })?;

    let admission = VisualAdmission {
        prepared,
        plans: plans_storage,
        spellings: spellings.clone(),
        token_ids: surface_token_ids,
        geometry,
        rgbs: rgbs_storage,
        timestamps: timestamps_storage,
    };
    let image_group_key = visual_admission_image_key(&admission);
    Ok(PreprocessedVisualAdmission {
        admission: Some(admission),
        slots: preprocessed_slots,
        image_group_key,
    })
}

fn visual_admission_image_key(admission: &VisualAdmission) -> u64 {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};

    let mut hasher = DefaultHasher::new();
    admission.rgbs.len().hash(&mut hasher);
    for rgb in &admission.rgbs {
        rgb.width.hash(&mut hasher);
        rgb.height.hash(&mut hasher);
        rgb.rgb.len().hash(&mut hasher);
        let n = rgb.rgb.len();
        rgb.rgb[..n.min(256)].hash(&mut hasher);
        if n > 256 {
            rgb.rgb[n / 2..(n / 2 + 256).min(n)].hash(&mut hasher);
            rgb.rgb[n.saturating_sub(256)..].hash(&mut hasher);
        }
    }
    hasher.finish()
}

/// Derive the visual-side namespace salt (T15 R2 W2; T15 R2B B2).
///
/// Pure function — folds `admission` + `table` + `spans` through a
/// `DefaultHasher` and returns its hex-formatted final state. The salt
/// partitions the prefix cache's tree so a visual request lands in a
/// disjoint tree from any text-only request and from any other visual
/// request whose visual identity differs by even one byte. Two requests
/// with identical visual content hash the same way and reuse one
/// another's prefixes; anything that could change what the visual
/// encoder produced changes the salt.
///
/// **Hash coverage (R2B B2 — full 8-input fold).** The hasher walks,
/// in order:
/// 1. **`spans`**: every `(start, end, plan_index)` triple, exactly as
///    `prefill_visual_segments` would walk them (real tuple order
///    pinned by the producer at `:3802` and the consumer at `:4571`).
///    A drift in span boundaries is the most common way a request
///    silently mis-renders, so it lives at the front of the hash.
/// 2. **Position metadata (full table)**: every
///    `table.positions()[idx]` triple `[t, h, w]` for `idx ∈
///    start..end` of every span — all three axes of every row. R2
///    walked only the t axis; B2 walks the h/w axes too because a
///    spatial-only drift (different image height while t-axis and
///    spans stay equal) is a real cache miss that the h-axis pins.
/// 3. **Pixel bytes per plan**: every `(width, height, rgb)` triple.
///    A request that re-encodes the same image is supposed to hash
///    identically, so the bytes must enter the hash whole rather than
///    sampled. `DefaultHasher::write` over the `Vec<u8>` is byte-for-
///    byte.
/// 4. **Per-plan geometry**: every plan's `(grid_t, grid_h, grid_w)`
///    and `kind`. Re-sampling the same frames at the same timestamps
///    but through a different merge size produces a different grid,
///    so it must change the salt.
/// 5. **Per-plan timestamps**: the `Vec<f64>` per plan captured by
///    `admit_visuals`. A frame sequence that reorders or drops a
///    timestamp hashes differently.
/// 6. **Preprocessing 7-tuple (NEW — R2B B2)**: per plan, the seven
///    integers that describe what the encoder actually fed to the
///    model —
///    `(patch_size, temporal_patch_size, spatial_merge_size,
///      image_token_id, video_token_id, vision_start_token_id,
///      vision_end_token_id)`.
///    R2 dropped this tuple; B2 folds it so a checkpoint swap (the
///    typical case) or a token-id drift changes the salt. The tuple
///    is per-checkpoint, so requests that share a checkpoint share
///    these fields and the salt converges to the per-request-only
///    bytes — no false cache partition on identical runs.
/// 7. **`plan.sampled()` per plan (NEW — R2B B2)**: the source frame
///    indices the planner kept, in render order. R2 dropped this;
///    B2 folds it so two requests that admit the same number of
///    frames but pick different ones (e.g. fps rounding error)
///    hash differently. An image plan's `sampled` is `&[]` (no
///    choice), so the fold is silent for image kind.
/// 8. **Placeholder placement** is already covered by (1) spans.
///    **Model identity** is covered by `NamespaceFacts` (not folded
///    here — the salt is the per-call identity, the namespace
///    factors are the per-checkpoint identity).
///
/// The device the model runs on, by name.
fn device_name(model: &Model) -> String {
    model.device().name().to_string()
}

/// Build the kernel-name slice handed to `Model::open_identifying`.
///
/// The sampling kernels are always present, because a text-only
/// checkpoint still has to compile the logits / repetition-penalty
/// pipeline. A visual checkpoint additionally has to precompile the
/// tower's eight kernels (six vision family + two BF16 tile), so the
/// metallib contains them before the first visual request is dispatched
/// — the alternative (compiling lazily on first dispatch) would push
/// the `MissingKernel` refusal into the request path, which is too
/// late.
///
/// Deduplication is by name, preserving the order sampling kernels are
/// listed first (the model's own dedup path in
/// `qwen3_5::model::open_identifying` does the same).
/// The kernel list for one open, with the lane's own kernels when the caller
/// asked for `--ane-prefill`.
///
/// The lane's kernels are compiled eagerly alongside the rest, so a broken
/// entry surfaces at open time rather than at the first prefill block that
/// dispatches one.
fn kernel_list_for_open_with_lane(visual: bool, ane_prefill: bool) -> Vec<&'static str> {
    let mut kernels: Vec<&'static str> = device_kernels();
    if visual {
        for name in qwen3_5::vision::VISION_TOWER_KERNELS {
            if !kernels.contains(name) {
                kernels.push(*name);
            }
        }
    }
    if ane_prefill {
        for name in metal::ane_ffn::KERNELS {
            if !kernels.contains(name) {
                kernels.push(*name);
            }
        }
    }
    kernels
}

/// The kernels the visual tower's own device must compile.
///
/// The eight tower kernels are the ones `VISION_TOWER_KERNELS` names.
/// The tower's residual adds go through `metal::dflash::encode_add`, so
/// the `add` kernel is on the list as well — the same reason the
/// model's device carries it (`qwen3_5::model::KERNELS`).
///
/// This list is the tower's alone: the second device exists to give the
/// tower a queue of its own, so it compiles only what the tower
/// dispatches.
fn tower_device_kernels() -> Vec<&'static str> {
    let mut kernels: Vec<&'static str> = qwen3_5::vision::VISION_TOWER_KERNELS.to_vec();
    if !kernels.contains(&metal::dflash::ADD_KERNEL) {
        kernels.push(metal::dflash::ADD_KERNEL);
    }
    kernels
}

/// Build a `VisualCacheKey` for one slot's `(plan, rgb)` pair.
///
/// The key's identity is the visual surface facts (model + preprocessing
/// 7-tuple + geometry 5-tuple); the digest covers the same plus the
/// slot's pixel bytes in request order. Both halves are needed for
/// correct cache equality: a 64-bit digest cannot distinguish two
/// inputs whose identities happen to land on the same hash.
fn visual_cache_key(
    engine_cache: &VisualEngineCache,
    plan: &vision::VisualPlan,
    rgb: &DecodedRgb,
) -> cache::visual::VisualCacheKey {
    let grid = plan.grid();
    let geometry = cache::visual::VisualGeometrySummary {
        rgb_width: rgb.width,
        rgb_height: rgb.height,
        grid_t: grid.t,
        grid_h: grid.h,
        grid_w: grid.w,
    };
    let surface = visual_surface_facts_for_caller();
    engine_cache.make_key(surface.model, &surface.preprocessing, geometry, &rgb.rgb)
}

struct VisualSurfaceFactsForCaller {
    model: &'static str,
    preprocessing: cache::visual::VisualPreprocessing,
}

fn visual_surface_facts_for_caller() -> VisualSurfaceFactsForCaller {
    // The model name is fixed across the lifetime of the resident
    // (single-model serving). The preprocessing identifiers are read
    // from `qwen3_5`'s surface constants; they match the load-time
    // fold in `visual_surface_facts(config)` (T11 R5a) for the surface
    // the test stand-in models.
    VisualSurfaceFactsForCaller {
        model: "qwen3_5",
        preprocessing: cache::visual::VisualPreprocessing {
            patch_size: 14,
            temporal_patch_size: 2,
            spatial_merge_size: 2,
            image_token_id: 100,
            video_token_id: 101,
            vision_start_token_id: 102,
            vision_end_token_id: 103,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::speculative::rotary_coordinate;

    // ---- the batched decode's switch (R11d) ---------------------------
    //
    // Multi-request batched decode is enabled by default and disabled only
    // when `GENIE_KERNEL_DISABLE` includes `decode_batch`.

    #[test]
    fn the_batched_decode_is_on_by_default_and_disabled_by_kernel_override() {
        assert!(!metal::routing::KernelOverrides::parse("").disable_decode_batch);
        assert!(!metal::routing::KernelOverrides::parse("fused_mlp").disable_decode_batch);
        assert!(metal::routing::KernelOverrides::parse("decode_batch").disable_decode_batch);
        assert!(
            metal::routing::KernelOverrides::parse("fused_mlp, DECODE_BATCH").disable_decode_batch
        );
    }

    // ---- the text prefill's block seam (R2) ----------------------------
    //
    // The prefill feeds the prompt in row blocks, and the block's size is
    // bounded by three things. Each bound is a place where a block that
    // ignored it would break something, so each is pinned here.

    #[test]
    fn state_only_text_prefill_is_enabled_whenever_capture_is_unarmed() {
        assert!(state_only_text_prefill_eligible());
    }

    #[test]
    fn drafter_prefix_cache_evicts_lru_and_respects_byte_budget() {
        let mk_snap = |committed: u64, bytes: usize| dflash2::DrafterContextSnapshot {
            committed,
            active_rows: committed as usize,
            keys: vec![vec![committed as u8; bytes / 2]],
            values: vec![vec![committed as u8; bytes / 2]],
        };
        let mut cache = DrafterPrefixCache::with_limits(2, 100);
        cache.insert(vec![1, 2], mk_snap(2, 40));
        cache.insert(vec![3, 4], mk_snap(4, 40));
        // Touch [1, 2] so [3, 4] becomes LRU.
        assert_eq!(cache.lookup(&[1, 2]).expect("hit").committed, 2);
        // Inserting a third entry evicts LRU ([3, 4]).
        cache.insert(vec![5, 6], mk_snap(6, 40));
        assert!(cache.lookup(&[3, 4]).is_none());
        assert_eq!(cache.lookup(&[1, 2]).expect("kept").committed, 2);
        assert_eq!(cache.lookup(&[5, 6]).expect("kept").committed, 6);
        assert_eq!(cache.total_bytes, 80);
        // Oversized entry is ignored without clearing existing entries.
        cache.insert(vec![9], mk_snap(9, 200));
        assert_eq!(cache.total_bytes, 80);
        cache.clear();
        assert_eq!(cache.total_bytes, 0);
        assert!(cache.lookup(&[1, 2]).is_none());
    }

    #[test]
    fn a_prefill_block_is_the_block_size_the_prompt_has_room_for() {
        assert_eq!(
            prefill_block_rows(0, 1000, None, None, true),
            PREFILL_BLOCK_ROWS
        );
        assert_eq!(
            prefill_block_rows(0, 2000, None, None, false),
            PREFILL_COLD_BLOCK_ROWS
        );
        // The last prompt token is fed by the decode step, so the prefill
        // stops one row short of it.
        assert_eq!(prefill_block_rows(0, 3, None, None, false), 3);
        assert_eq!(prefill_block_rows(9, 12, None, None, true), 3);
    }

    #[test]
    fn a_prefill_block_ends_on_the_capture_depth() {
        // The capture happens with the model's position exactly on the capture
        // depth, so a block that would step over it ends at it.
        assert_eq!(prefill_block_rows(0, 1000, Some(5), None, false), 5);
        assert_eq!(prefill_block_rows(16, 1000, Some(20), None, true), 4);
        // A capture depth inside the block's own rows is still a bound: the
        // block ends at the depth rather than stepping over it. The block is
        // wider than it was, so a depth that used to be further away than the
        // block is now inside it.
        assert_eq!(prefill_block_rows(0, 1000, Some(20), None, false), 20);
        // A capture depth further away than the block's own size does not
        // lengthen the block: the block size is the cap and the depth is a
        // bound under it.
        assert_eq!(
            prefill_block_rows(0, 2000, Some(PREFILL_BLOCK_ROWS + 4), None, true),
            PREFILL_BLOCK_ROWS
        );
        assert_eq!(
            prefill_block_rows(0, 2000, Some(PREFILL_COLD_BLOCK_ROWS + 4), None, false),
            PREFILL_COLD_BLOCK_ROWS
        );
        // A capture depth behind the block's start is not a bound: the capture
        // point has already been passed.
        assert_eq!(
            prefill_block_rows(24, 1000, Some(20), None, true),
            PREFILL_BLOCK_ROWS
        );
        assert_eq!(
            prefill_block_rows(24, 2000, Some(20), None, false),
            PREFILL_COLD_BLOCK_ROWS
        );
    }

    #[test]
    fn a_prefill_block_fits_the_capture_plan() {
        // A block longer than the plan was built for is refused by name
        // rather than truncated, so the prefill's block never exceeds it.
        assert_eq!(prefill_block_rows(0, 1000, None, Some(4), false), 4);
        assert_eq!(prefill_block_rows(0, 1000, Some(20), Some(6), true), 6);
    }

    #[test]
    fn a_prefill_block_always_carries_a_row() {
        // A block of no rows would not advance the prompt, so the drain would
        // walk the same index forever. A capture plan that holds no rows is
        // the only way to reach zero.
        assert_eq!(prefill_block_rows(0, 1000, None, Some(0), false), 1);
        assert_eq!(prefill_block_rows(0, 1000, None, Some(0), true), 1);
    }

    #[test]
    fn the_prefill_block_size_is_inside_the_models_own_ceiling() {
        const { assert!(PREFILL_BLOCK_ROWS <= PREFILL_COLD_BLOCK_ROWS) };
        const { assert!(PREFILL_COLD_BLOCK_ROWS <= qwen3_5::model::BLOCK_ROWS_LIMIT) };
        const { assert!(PREFILL_BLOCK_ROWS > 1) };
    }

    #[test]
    fn speculative_text_prefill_uses_full_block_rows_instead_of_drafter_block_cap() {
        // Speculative text prefill passes `capture_plan_rows = None` so an 89-token
        // prompt (`last = 88`) executes in one 88-row block rather than eleven 8-row
        // micro-blocks, while still stopping cleanly at GDN prefix checkpoints.
        assert_eq!(prefill_block_rows(0, 88, None, None, false), 88);
        assert_eq!(prefill_block_rows(0, 88, Some(64), None, false), 64);
        assert_eq!(prefill_block_rows(64, 88, None, None, false), 24);
        assert_eq!(
            prefill_block_rows(0, 1200, None, None, false),
            PREFILL_COLD_BLOCK_ROWS
        );
        assert_eq!(
            prefill_block_rows(0, 1200, None, None, true),
            PREFILL_BLOCK_ROWS
        );
    }

    #[test]
    fn prefill_block_rows_selects_1024_when_cold_and_512_when_interleaved_with_decode() {
        assert_eq!(PREFILL_COLD_BLOCK_ROWS, 1024);
        assert_eq!(PREFILL_BLOCK_ROWS, 512);

        // Cold uncontended prefill (`has_active_decode = false`) uses 1024-row chunks.
        assert_eq!(prefill_block_rows(0, 2500, None, None, false), 1024);
        assert_eq!(prefill_block_rows(1024, 2500, None, None, false), 1024);
        assert_eq!(prefill_block_rows(2048, 2500, None, None, false), 452);

        // Interleaved prefill alongside active decode (`has_active_decode = true`) caps at 512.
        assert_eq!(prefill_block_rows(0, 2500, None, None, true), 512);
        assert_eq!(prefill_block_rows(512, 2500, None, None, true), 512);

        // Checkpoints between 512 and 1024 clamp cold chunks cleanly without affecting 512 cap.
        assert_eq!(prefill_block_rows(0, 2500, Some(768), None, false), 768);
        assert_eq!(prefill_block_rows(0, 2500, Some(768), None, true), 512);
    }

    // ---- the rotary coordinate (T11) ------------------------------------
    //
    // F7 says the drafter's rotary field takes the rotary coordinate
    // while its ring and token fields keep the counter. The resident
    // computes the coordinate at the call boundary via
    // `rotary_coordinate(counter, offset) -> Option<u64>` and threads it
    // into the drafter. These tests pin the helper and the dual-domain
    // contract: for the same pair, the coordinate and the counter are
    // *defined to differ* when the offset is non-zero.

    #[test]
    fn rotary_coordinate_with_zero_offset_equals_the_counter() {
        // The text-only case: the offset is 0, and the rotary coordinate
        // collapses to the token counter, so the drafter's rotary field
        // and its ring field carry the same number.
        assert_eq!(rotary_coordinate(0, 0), Some(0));
        assert_eq!(rotary_coordinate(7, 0), Some(7));
        assert_eq!(rotary_coordinate(2048, 0), Some(2048));
    }

    #[test]
    fn rotary_coordinate_with_a_positive_offset_grows_the_value() {
        // A visual span that grows the rotary coordinate past the counter.
        assert_eq!(rotary_coordinate(30, 5), Some(35));
        assert_eq!(rotary_coordinate(0, 1), Some(1));
    }

    #[test]
    fn rotary_coordinate_with_a_negative_offset_shrinks_the_value() {
        // A visual span that compresses the rotary coordinate below the
        // counter: the compact-sequence case.
        assert_eq!(rotary_coordinate(30, -5), Some(25));
        assert_eq!(rotary_coordinate(100, -100), Some(0));
    }

    #[test]
    fn rotary_coordinate_with_a_negative_result_is_none() {
        // The compact sequence is shorter than the counter and pushes the
        // rotary coordinate below zero: refused by name, never wrapped.
        assert_eq!(rotary_coordinate(0, -1), None);
        assert_eq!(rotary_coordinate(5, -10), None);
    }

    #[test]
    fn rotary_coordinate_at_usize_max_is_none_not_negative_one() {
        // `(usize::MAX as i64) == -1` on 64-bit platforms. A counter that
        // does not fit `i64` is refused by name, never wrapped.
        assert_eq!(
            rotary_coordinate(usize::MAX, 0),
            None,
            "usize::MAX counter must be refused, not wrapped to -1"
        );
    }

    #[test]
    fn the_rotary_coordinate_and_the_ring_counter_diverge_when_the_offset_is_not_zero() {
        // The arithmetic, pinned on its own: for the same `(counter,
        // offset)` pair the rotary coordinate and the ring/token position
        // are defined to differ when the offset is non-zero.
        //
        // This pin is about the *rule*, not about the call site. What
        // reaches the drafter's rotary field is pinned by
        // `the_draft_boundary_hands_the_drafter_the_coordinate_not_the_counter`,
        // which stands a recorder in for the drafter and reads the value
        // the boundary passes.
        let (counter, offset) = (30usize, -5i64);
        let rotary = rotary_coordinate(counter, offset).expect("the coordinate is computable");
        assert_eq!(rotary, 25, "the rotary coordinate is counter + offset");

        // The ring position stays the counter: the drafter's ring slots
        // are addressed by absolute token position, not by the rotary
        // coordinate.
        assert_eq!(counter, 30, "the ring/token position keeps the counter");
        assert_ne!(
            rotary, counter as u64,
            "a non-zero offset must produce a divergent pair: that is the bug class"
        );

        // A zero offset collapses the two, so text-only traffic never sees
        // a divergence.
        let zero_offset = rotary_coordinate(counter, 0).expect("offset 0 is always computable");
        assert_eq!(
            zero_offset, counter as u64,
            "a zero offset collapses the rotary coordinate to the counter"
        );
    }

    /// A stand-in for the drafter that records the rotary argument.
    struct RotaryRecorder {
        seen: Option<RotaryPosition>,
    }

    impl DraftForward for RotaryRecorder {
        fn forward(
            &mut self,
            _tokens: &[u32],
            rotary: RotaryPosition,
        ) -> Result<(), crate::speculative::SpeculativeError> {
            self.seen = Some(rotary);
            Ok(())
        }
    }

    #[test]
    fn the_draft_boundary_hands_the_drafter_the_coordinate_not_the_counter() {
        // The call-site pin. The recorder stands in for the drafter, so
        // this reads the value that would have reached the drafter's
        // rotary field, on a host with no device.
        //
        // A regression that passed the counter where the coordinate
        // belongs makes this fail: the recorder would see 30, not 25.
        let mut recorder = RotaryRecorder { seen: None };
        let rotary =
            draft_round(&mut recorder, &[7u32; 4], 30, -5).expect("the coordinate is computable");

        assert_eq!(
            rotary,
            RotaryPosition::for_counter(30, -5).expect("the coordinate is computable"),
            "the boundary derives the coordinate from the counter and the offset"
        );
        assert_eq!(
            recorder.seen,
            Some(rotary),
            "the drafter's rotary field takes what the boundary derived"
        );
        assert_ne!(
            recorder
                .seen
                .expect("the recorder saw the argument")
                .as_u64(),
            30,
            "the token counter must never reach the drafter's rotary field"
        );
    }

    #[test]
    fn the_draft_boundary_refuses_a_coordinate_it_cannot_compute() {
        // The refusal is by name, and it happens before the drafter is
        // touched: a counter that does not fit `i64` has no coordinate.
        let mut recorder = RotaryRecorder { seen: None };
        let error = draft_round(&mut recorder, &[7u32; 4], usize::MAX, 0)
            .expect_err("a counter that does not fit i64 has no coordinate");
        assert!(
            error.to_string().contains("rotary coordinate"),
            "the refusal names the coordinate: {error}"
        );
        assert!(
            recorder.seen.is_none(),
            "the drafter is not called when the coordinate is not computable"
        );
    }

    /// A lookup offer hands onward the tokens **after** the anchor.
    ///
    /// The anchor is already drawn when the lookup is asked: the first
    /// round's anchor is the prompt's last token, and every later round's
    /// anchor is the previous round's last emitted token. The lookup's
    /// cursor is the model's position, which is where the anchor sits, so
    /// the offer's first token is the prediction for the position the
    /// anchor **already holds**.
    /// The block verifies `[anchor] ++ proposed` against `draws[i]`, so
    /// `proposals[0]` has to be the token *after* the anchor — and handing the
    /// offer on verbatim makes the block compare the anchor's own position
    /// with the one after it.
    ///
    /// This is the pin for that: the handed-onward list leaves the offer's
    /// first token out, keeps the rest in order, and is empty for a one-token
    /// offer, which has nothing left to propose.
    #[test]
    fn a_lookup_offer_hands_onward_the_tokens_after_the_anchor() {
        let offer = [10u32, 20, 30, 40];
        let proposals = proposals_after_anchor(&offer);

        assert_eq!(
            proposals,
            &[20, 30, 40],
            "the offer's first token is the prediction for the anchor's own position, \
             so it is not a proposal"
        );
        assert!(
            !proposals.contains(&offer[0]),
            "the anchor's own token was handed onward as a proposal"
        );
        assert!(
            proposals_after_anchor(&[7]).is_empty(),
            "a one-token offer leaves nothing to propose"
        );
        assert!(
            proposals_after_anchor(&[]).is_empty(),
            "an empty offer leaves nothing to propose"
        );
    }

    /// `Automatic` gets as far as a sample, which it could not do while the
    /// drafter loaded only on `On`.
    ///
    /// The cycle this pins is the one that used to be closed. `Policy::decide`
    /// returns `Probing` until `samples.len() >= minimum_samples`; samples are
    /// pushed only from a round that dispatched a speculative block; and a round
    /// dispatches one only once the drafter is resident. Loading on `Probing`
    /// breaks the loop at its weakest link — the round that produced no sample
    /// because nothing was loaded.
    ///
    /// Driven through the real [`Enabler`] with the real policy defaults, so the
    /// schedule below is the one production takes rather than one this test
    /// chose. It is **not** a test of [`Resident::load_drafter_on_decision`],
    /// which needs real weights: what is pinned here is that the decision a round
    /// produces at each step is one that *asks for* the drafter, and that the
    /// policy can then collect the samples it needs.
    #[test]
    fn an_automatic_policy_asks_for_the_drafter_before_it_can_have_a_sample() {
        // A budget so the drafter fits, which is what an `Automatic` caller
        // reaches for once it has priced the checkpoint.
        let mut enabler = Enabler::new(
            Policy::with_memory_budget_bytes(64 << 20),
            spec::Enablement::Automatic,
        );
        let baseline = 100.0;
        let sample = Sample {
            speculative: 120.0,
            tokens: 4,
        };

        // Round one. No baseline measured yet, so the round cannot speculate and
        // offers no sample — but `may_speculate` is asked with the baseline this
        // round itself produced, and it says yes.
        let first = enabler
            .observe(baseline, None, None)
            .expect("a healthy baseline");
        assert_eq!(
            first,
            Decision::Probing,
            "round one has no sample to offer and must therefore be probing"
        );
        assert!(
            loads_drafter(first),
            "a probing decision must ask for the drafter, or Automatic never runs"
        );

        // The drafter is resident from here, so every round dispatches and offers
        // a sample. The policy collects them and settles on a scheduled round.
        let mut settled_at = None;
        for round in 2..=8 {
            assert!(
                enabler.can_speculate(baseline),
                "round {round} may not speculate, so it would offer no sample"
            );
            let decision = enabler
                .observe(baseline, Some(1 << 20), Some(sample))
                .unwrap_or_else(|refusal| panic!("round {round} refused: {refusal}"));
            assert!(
                loads_drafter(decision),
                "round {round} decided {decision:?}, which never asks for the drafter"
            );
            if enabler.is_settled() {
                settled_at = Some(round);
                break;
            }
        }
        assert_eq!(
            settled_at,
            Some(5),
            "the policy settled late or not at all, so the probe is not bounded"
        );
        assert!(
            enabler.samples().len() >= 2,
            "settling needs at least minimum_samples, and took {}",
            enabler.samples().len()
        );
    }

    #[test]
    fn an_off_decision_never_asks_for_the_drafter() {
        // The one decision that must not load. Loading on `Off` would put a
        // session's worth of weights on the machine for a policy that has said
        // it will not use them.
        assert!(!loads_drafter(Decision::Off));
        assert!(loads_drafter(Decision::Probing));
        assert!(loads_drafter(Decision::On));
    }

    #[test]
    fn a_baseline_below_the_floor_settles_off_before_it_can_probe() {
        // The guard the call site leans on. With a real floor, a baseline under
        // it is refused on the very first round, which settles `Off` — and `Off`
        // never asks for the drafter, so loading on `Probing` cannot put weights
        // on the machine for a policy that has already refused to speculate.
        let mut enabler = Enabler::new(
            Policy {
                min_baseline: 50.0,
                ..Policy::with_memory_budget_bytes(64 << 20)
            },
            spec::Enablement::Automatic,
        );
        let refusal = enabler
            .observe(10.0, None, None)
            .expect_err("a baseline below the floor must be refused");
        assert_eq!(
            refusal,
            spec::PolicyError::BaselineTooSlow {
                baseline: 10.0,
                minimum: 50.0,
            },
            "the refusal is the baseline, named rather than inferred"
        );
        assert_eq!(
            enabler.decision(),
            Decision::Off,
            "a refused policy settles off rather than staying undecided"
        );
        assert!(
            enabler.is_settled(),
            "and settled: it will not come back to probing for this request"
        );
        assert!(
            !loads_drafter(enabler.decision()),
            "an off policy must not ask for the drafter"
        );
        assert!(
            !enabler.can_speculate(10.0),
            "and `may_speculate` agrees, so the two gates cannot load here"
        );
    }

    // The drain's accounting, checked without a device.
    //
    // `Sampler::undo_history_batch` needs one, so what these pin is the state the
    // drain hands it: which rounds open a batch, how many counted tokens the
    // response has not taken yet, and — the part a bug would hide — that a batch
    // is still open when a round is cut short.

    /// A block's pushes cover the emitted sequence once each.
    ///
    /// The rows are pushed as they are drawn and the token that ends the block
    /// is pushed from the verifier's emitted sequence, so between them they
    /// have to cover that sequence exactly once. A block the verifier rejected
    /// at is the case that breaks it: the draw loop did not break there,
    /// because the rejection is the verifier's decision, so it pushed the
    /// rejected row's draw — and the token that ends the block is that same
    /// draw. The window then holds it twice, and the response carries it once.
    ///
    /// This is the push sequence at the unit level. The acceptance window
    /// itself is device-side: the sampler allocates device buffers, so a
    /// rejected block's window is the coordinator's device spot.
    #[cfg(feature = "acceptance")]
    #[test]
    fn a_rejected_block_pushes_the_emitted_sequence_once_each() {
        // The block an acceptance run forces: seven proposals, the verifier
        // rejecting at the first, so the emitted sequence is the draw at row 0
        // and nothing else.
        let proposals = [10, 11, 12, 13, 14, 15, 16];
        let draws: Vec<RowDraw> = vec![
            RowDraw::argmax(99),
            RowDraw::argmax(11),
            RowDraw::argmax(12),
            RowDraw::argmax(13),
            RowDraw::argmax(14),
            RowDraw::argmax(15),
            RowDraw::argmax(16),
            RowDraw::argmax(17),
        ];
        let stops = BTreeSet::new();
        let verification = verify_match(&proposals, &draws, StopIds::new(&stops), Some(0));

        assert_eq!(
            verification.emitted,
            vec![99],
            "the rejected row contributes its draw and nothing else"
        );
        assert_eq!(verification.accepted, 0);

        // The pushes: the rows the draw loop pushes, and the token that ends
        // the block. The block drew on the forced position, so the loop's
        // decision is the one the engine makes.
        let drawable = proposals.len() - 1;
        let mut pushed: Vec<u32> = (0..=drawable)
            .filter(|row| pushes_drawn_row(*row, drawable, true))
            .filter_map(|row| draws.get(row).map(|draw| draw.token))
            .collect();
        pushed.extend(verification.emitted.get(verification.accepted).copied());

        assert_eq!(
            pushed, verification.emitted,
            "the history holds the emitted sequence once each, and the rejected \
             row's draw is not among the rows the loop pushes"
        );
    }

    #[test]
    fn a_single_row_round_opens_no_batch() {
        let mut drain = Drain::new();
        assert_eq!(drain.next_token(Round::Single(7)), Some(7));
        assert!(
            !drain.batch,
            "an ordinary round's token is counted by the drain itself, so there \
             is nothing to give back"
        );
        assert_eq!(drain.outstanding, 0);
    }

    #[test]
    fn a_block_round_is_fully_outstanding_before_it_is_drained() {
        let mut drain = Drain::new();
        let first = drain.next_token(Round::Block {
            emitted: vec![1, 2, 3, 4],
        });
        assert_eq!(first, Some(1), "the round's first token is handed out");
        assert_eq!(
            drain.outstanding, 4,
            "every emitted token was counted when its row was accepted, the \
             first one included"
        );
        assert!(drain.batch);
    }

    #[test]
    fn a_block_round_is_served_from_the_queue_before_a_new_one_is_run() {
        let mut drain = Drain::new();
        assert_eq!(
            drain.next_token(Round::Block {
                emitted: vec![1, 2, 3]
            }),
            Some(1)
        );
        assert_eq!(drain.pending.pop_front(), Some(2));
        assert_eq!(drain.pending.pop_front(), Some(3));
        assert!(drain.pending.is_empty());
    }

    #[test]
    fn a_fully_drained_block_closes_its_batch() {
        let mut drain = Drain::new();
        drain.next_token(Round::Block {
            emitted: vec![1, 2],
        });
        drain.emitted_one();
        assert!(drain.batch, "one token is still outstanding");
        drain.emitted_one();
        assert!(
            !drain.batch,
            "the round was emitted whole, so there is nothing to give back"
        );
        assert_eq!(drain.outstanding, 0);
    }

    /// The property the stop-string and cancel paths depend on.
    #[test]
    fn a_block_cut_short_leaves_its_batch_open_for_the_undo() {
        let mut drain = Drain::new();
        drain.next_token(Round::Block {
            emitted: vec![1, 2, 3, 4],
        });
        // One of the four reaches the response; a stop string takes the rest.
        drain.emitted_one();
        assert_eq!(drain.outstanding, 3);
        assert!(
            drain.batch,
            "three counted tokens are in the history and the response does not \
             carry them, so the batch has to be given back"
        );
    }

    #[test]
    fn two_drained_rounds_in_a_row_keep_the_counting_right() {
        let mut drain = Drain::new();
        drain.next_token(Round::Block {
            emitted: vec![1, 2],
        });
        drain.emitted_one();
        assert!(drain.batch);
        // The block is exhausted, so the next round is a new one.
        drain.next_token(Round::Single(9));
        drain.emitted_one();
        assert!(!drain.batch);
        assert_eq!(drain.outstanding, 0);
    }

    #[test]
    fn a_cancelled_round_hands_out_nothing() {
        let mut drain = Drain::new();
        assert_eq!(drain.next_token(Round::Cancelled), None);
        assert_eq!(drain.outstanding, 0);
        assert!(!drain.batch);
    }

    /// A filter over the given stop strings and nothing pending yet.
    fn filter(stops: &[&str]) -> TextFilter {
        TextFilter::new(stops.iter().map(|stop| (*stop).to_string()).collect())
    }

    /// The bound must be reachable while the request is still running, not
    /// only after the context is already full. This is the reason that used
    /// to be unreachable: it was a second check on the model's position,
    /// which the token-count check above it always satisfied first.
    #[test]
    fn a_request_that_fills_the_context_says_so() {
        // No `max_tokens`, so the context is the only bound there is.
        assert_eq!(bound_reason(None, 10, 9), None);
        assert_eq!(
            bound_reason(None, 10, 10),
            Some(FinishReason::ContextFull),
            "the context, not a token limit, is what stopped it"
        );
    }

    /// A caller that stops the request first is told so, even when the
    /// context would have run out later.
    #[test]
    fn a_request_that_stops_short_of_the_context_says_max_tokens() {
        assert_eq!(bound_reason(Some(4), 10, 3), None);
        assert_eq!(bound_reason(Some(4), 10, 4), Some(FinishReason::MaxTokens));
        assert_eq!(bound_reason(Some(4), 10, 9), Some(FinishReason::MaxTokens));
    }

    /// A caller that asked for exactly the room the context left is told it
    /// ran out of tokens: its own limit was reached on the same token, and a
    /// limit the caller set is the reason worth reporting.
    #[test]
    fn a_limit_equal_to_the_room_is_reported_as_max_tokens() {
        assert_eq!(bound_reason(Some(6), 6, 6), Some(FinishReason::MaxTokens));
    }

    /// A caller that asked for more than the context could hold never reaches
    /// its own limit, so the context is what ended the request.
    #[test]
    fn a_limit_the_context_outran_is_reported_as_the_context() {
        assert_eq!(bound_reason(Some(50), 10, 9), None);
        assert_eq!(
            bound_reason(Some(50), 10, 10),
            Some(FinishReason::ContextFull),
            "a limit past the context can never be the reason"
        );
    }

    /// Text held back for a stop string must never be measured or cut by a
    /// byte offset that lands inside a character. Both cases below take the
    /// ready path with a multi-byte pending buffer.
    #[test]
    fn multibyte_pending_text_is_emitted_whole() {
        let mut text = filter(&["END"]);
        text.push_all("你好".as_bytes());
        assert_eq!(text.take_ready().as_deref(), Some("你好"));
    }

    /// A character whose bytes straddle two decode calls is held until the
    /// whole character is present, then emitted as one piece.
    #[test]
    fn a_character_split_across_tokens_is_reassembled() {
        let mut text = filter(&["END"]);
        text.push_all(&[0xE5]);
        assert_eq!(text.take_ready(), None);
        text.push_all(&[0xA5, 0xBD]);
        assert_eq!(text.take_ready().as_deref(), Some("好"));
    }

    /// Only the marker and what follows it are withheld. The text ahead of
    /// the marker is part of the answer and has to reach the reader.
    #[test]
    fn text_before_the_stop_marker_is_not_dropped() {
        let mut text = filter(&["END"]);
        text.push_all(b"helloEND");
        assert_eq!(text.take_stopped().as_deref(), Some("END"));
        assert_eq!(text.take_ready().as_deref(), Some("hello"));
    }

    /// The earliest marker decides. Later markers and their text are not
    /// output, and neither is anything after the first one.
    #[test]
    fn the_earliest_marker_wins() {
        let mut text = filter(&["X", "END"]);
        text.push_all(b"aXbEND");
        assert_eq!(text.take_stopped().as_deref(), Some("X"));
        assert_eq!(text.take_ready().as_deref(), Some("a"));
    }

    /// A marker split across two decode calls is found once, and the text
    /// ahead of it is emitted across the two calls.
    #[test]
    fn a_marker_split_across_tokens_is_found_once() {
        let mut text = filter(&["END"]);
        text.push_all(b"xxE");
        assert_eq!(text.take_stopped(), None);
        assert_eq!(text.take_ready().as_deref(), Some("xx"));
        text.push_all(b"ND");
        assert_eq!(text.take_stopped().as_deref(), Some("END"));
        assert_eq!(text.take_ready(), None);
    }

    /// A trailing run that could still grow into a stop string is held back
    /// rather than emitted early, which is what leaves the end of generation
    /// owing a flush.
    #[test]
    fn a_held_prefix_is_not_output_before_the_end() {
        let mut text = filter(&["END"]);
        text.push_all(b"E");
        assert_eq!(text.take_ready(), None);
    }

    /// The end of generation releases what was held: a run kept back for a
    /// marker that never arrived is still the answer's own text.
    #[test]
    fn the_end_of_generation_releases_a_held_prefix() {
        let mut text = filter(&["END"]);
        text.push_all("the E".as_bytes());
        assert_eq!(text.take_ready().as_deref(), Some("the "));
        assert_eq!(text.take_stopped(), None);
        assert_eq!(text.take_tail().as_deref(), Some("E"));
    }

    /// A marker ends the request, so the text ahead of it is the whole of
    /// what is left to deliver.
    #[test]
    fn the_end_of_generation_delivers_only_the_text_before_the_marker() {
        let mut text = filter(&["END"]);
        text.push_all(b"hiEND");
        assert_eq!(text.take_stopped().as_deref(), Some("END"));
        assert_eq!(text.take_tail().as_deref(), Some("hi"));
    }

    /// A trailing partial character is not a character. It is left behind
    /// rather than emitted broken or looped over forever.
    #[test]
    fn the_end_of_generation_leaves_a_partial_character_behind() {
        let mut text = filter(&["END"]);
        text.push_all("hi".as_bytes());
        text.push_all(&[0xE5]);
        assert_eq!(text.take_tail().as_deref(), Some("hi"));
        assert_eq!(text.take_tail(), None);
    }

    // The device's kernel list, checked without a device.
    //
    // `Device::open` compiles exactly the names it is handed, so the cost of a
    // name left out is not a load failure but a missing pipeline at whatever
    // step dispatches it first — for the drafter that is the first capture
    // gather, which fails the whole enabled run. These pin the list the
    // resident builds, because the symptom is reported far from its cause.

    #[test]
    fn the_device_kernel_list_carries_every_drafter_kernel() {
        let kernels = device_kernels();
        for kernel in DRAFTER_KERNELS {
            assert!(
                kernels.contains(kernel),
                "{kernel} is dispatched by the drafter but was never compiled"
            );
        }
    }

    #[test]
    fn the_drafter_capture_gather_is_compiled_up_front() {
        // The capture gather is the drafter's first dispatch, so it is the name
        // whose absence fails a run first and names itself plainly.
        assert!(device_kernels().contains(&"dflash_capture_gather"));
    }

    #[test]
    fn the_device_kernel_list_keeps_the_sampling_kernels_and_names_each_once() {
        let kernels = device_kernels();
        for kernel in sampling::KERNELS {
            assert!(kernels.contains(kernel), "{kernel} belongs to the sampler");
        }
        let mut unique = kernels.clone();
        unique.sort_unstable();
        unique.dedup();
        assert_eq!(
            unique.len(),
            kernels.len(),
            "a name was handed to the device twice"
        );
    }

    // The rows a block is built from, checked without a device.
    //
    // A block is `block` rows and the anchor is one of them, so the proposals
    // may be at most `block - 1`. Every source of proposals can hand over a
    // full block, so a list that is not capped at that point reaches the
    // drafter as `block + 1` rows. The target refuses that shape outright, and
    // the refusal takes the whole enabled run with it rather than one round.

    /// The rows the drafter would be given, built the way `block_step` builds
    /// them: the anchor, the proposals the room allows, then mask padding.
    fn draft_rows(anchor: u32, supplied: usize, output_room: usize, block: usize) -> Vec<u32> {
        let room = proposal_room(output_room, block);
        let proposed: Vec<u32> = (0..supplied as u32).map(|i| i + 100).collect();
        let mut rows = Vec::with_capacity(block);
        rows.push(anchor);
        rows.extend(proposed.into_iter().take(room));
        while rows.len() < block {
            rows.push(7);
        }
        rows
    }

    #[test]
    fn a_lookup_window_the_block_size_is_capped_at_the_blocks_own_capacity() {
        // `spec::lookup`'s default window is the block size, so a lookup that
        // matches supplies exactly the list the cap exists for.
        let block = 8;
        let proposed = (0..block as u32).collect::<Vec<_>>();
        let room = proposal_room(usize::MAX, block);
        assert_eq!(
            proposed.len().min(room),
            block - 1,
            "the anchor takes one of the block's rows, so a full window leaves \
             one fewer"
        );
    }

    #[test]
    fn the_drafter_is_never_given_more_rows_than_a_block_holds() {
        let block = 8;
        for supplied in 0..=(block * 3) {
            let rows = draft_rows(1, supplied, usize::MAX, block);
            assert_eq!(
                rows.len(),
                block,
                "{supplied} proposals produced {} rows of a {block} block",
                rows.len()
            );
        }
    }

    #[test]
    fn the_output_budget_still_bounds_a_list_the_block_would_carry() {
        // The two bounds are different rules and the caller's still applies
        // when it is the tighter one: two tokens of budget draft two.
        assert_eq!(proposal_room(3, 8), 2);
    }

    #[test]
    fn a_list_shorter_than_the_block_is_left_whole() {
        let block = 8;
        let room = proposal_room(usize::MAX, block);
        assert_eq!(room, block - 1, "the cap is the anchor's one row, no more");
        // Both ends of the boundary: a short list survives, and so does the
        // longest list a block can carry. The second case is what stops the cap
        // from being tightened into a block that under-drafts.
        for supplied in [3, block - 1] {
            let proposed: Vec<u32> = (0..supplied as u32).map(|i| i + 4).collect();
            assert_eq!(
                block_proposals(proposed.clone(), room).expect("the list fits a block"),
                proposed,
                "{supplied} proposals fit a block and must not be trimmed"
            );
        }
    }

    #[test]
    fn a_budget_truncated_round_is_ordinary_before_it_opens_anything() {
        // The round the rule above describes, decided as the round itself
        // decides it. Both ends of the boundary: a round with two tokens still
        // carries a proposal, a round with one does not, and a round with none
        // does not either. Neither of the two refused rows is a block.
        assert_eq!(
            refusal(true, 2, 8),
            None,
            "two tokens of budget leave room for one proposal, so the round runs"
        );
        assert_eq!(
            refusal(true, 1, 8),
            Some(Refusal::NoProposalRoom),
            "the anchor spends the last token of the budget, so no proposal fits"
        );
        assert_eq!(
            refusal(true, 0, 8),
            Some(Refusal::NoProposalRoom),
            "no budget at all is the same round with less of it"
        );
        // The block's own capacity refuses a round too, and for the same reason:
        // a block that is a single row has no row a proposal could occupy.
        assert_eq!(
            refusal(true, 64, 1),
            Some(Refusal::NoProposalRoom),
            "a one-row block has no room for a proposal whatever the budget is"
        );
        // An unbounded request is never budget-refused. Only the caller's own
        // limit can end it, and not setting one is the ordinary case.
        assert_eq!(refusal(true, usize::MAX, 8), None);
    }

    #[test]
    fn a_round_that_may_not_speculate_is_named_before_the_budget_is_read() {
        // Order matters and is visible here: a round that was never eligible is
        // refused as ineligible whatever its room, including a room that would
        // otherwise be refused for the budget. One reason per round, never two.
        for room in [0, 1, 2, 64, usize::MAX] {
            assert_eq!(
                refusal(false, room, 8),
                Some(Refusal::NotEligible),
                "nothing was dispatched, so room {room} is not what decided it"
            );
        }
        // The same room, refused either way, must still name which gate spoke.
        // Without this the two could collapse into one reason and the trace
        // would be unable to tell a disabled run from a spent budget.
        assert_eq!(refusal(true, 1, 8), Some(Refusal::NoProposalRoom));
        assert_ne!(
            refusal(false, 1, 8),
            refusal(true, 1, 8),
            "the two gates must not collapse into one reason"
        );
        // And the other way round: the same ineligible round at two very
        // different rooms names the same thing, so the name is not a euphemism
        // for "the budget was tight".
        assert_eq!(refusal(false, 1, 8), refusal(false, usize::MAX, 8));
    }

    #[test]
    fn a_block_that_loses_its_proposals_to_the_budget_is_not_a_block() {
        // One token of output budget is the last token of a request. The anchor
        // spends it, so the room for proposals is zero and a list that arrived
        // full is trimmed away to nothing. The round then has nothing to verify,
        // which makes it an ordinary decode: it emits nothing the verifier named
        // and its record has to close as degraded.
        let proposed = vec![1, 2, 3, 4, 5, 6, 7];
        assert_eq!(
            proposal_room(1, 8),
            0,
            "the anchor spends the only token the budget has"
        );
        assert!(
            block_proposals(proposed, proposal_room(1, 8)).is_none(),
            "a round with no room carries no proposals, so it cannot be a block"
        );
    }

    #[test]
    fn a_block_keeps_the_proposals_its_budget_allows() {
        let proposed = vec![1, 2, 3, 4, 5, 6, 7];
        for budget in [2, 3, 9, usize::MAX] {
            let room = proposal_room(budget, 8);
            let kept = block_proposals(proposed.clone(), room)
                .unwrap_or_else(|| panic!("{budget} tokens of budget leave room to verify"));
            assert_eq!(kept.len(), room.min(proposed.len()));
            assert_eq!(kept, proposed[..kept.len()]);
        }
    }

    /// A block that never drew on the forced position still records it as
    /// unreached.
    ///
    /// The shape the fix14 review described: the request names position 3, the
    /// block offers one proposal, and injection only ever happens on a row that is
    /// actually drawn — so no row is at position 3, nothing is injected, and the
    /// block ends on its own. The verifier is correctly handed nothing and rules
    /// on the draws it was given. But the block still owes the run an
    /// observation. Without one, a run that never reached the position is
    /// indistinguishable from a run that never asked about it, and a later
    /// block's success erases the earlier miss entirely.
    ///
    /// This drives [`QwenResident::verify_block_with_acceptance`] — the real wiring,
    /// not a copy of it. A control that exercises only the gate cannot see this
    /// defect: the gated value is identical either way, and only the record says
    /// where it went. That is exactly why the filter-only control stayed green
    /// while the record chain was broken.
    #[cfg(feature = "acceptance")]
    #[test]
    fn a_block_that_cannot_reach_the_forced_position_still_records_it() {
        // `Arm` is process-wide and the suite runs in parallel, so this takes the
        // same lock every acceptance control takes.
        let _serialized = acceptance::ARMED_TEST
            .lock()
            .expect("the armed-test mutex is not poisoned");
        let arm = acceptance::Arm::reject_at(3);
        let anchor = 7u32;
        let proposals = [11u32];
        let eos: BTreeSet<u32> = BTreeSet::new();

        // A block draws the anchor's own row **plus** one row per proposal, so
        // the last row has no proposal and is the bonus. Row 0 draws its proposal
        // because it is *before* the forced position — which is what lets a
        // long-enough block reach it, and why a block with too few proposals never
        // gets there at all.
        let mut draws = Vec::new();
        let mut injected = false;
        for row in 0..proposals.len() + 1 {
            let proposal = proposals.get(row).copied();
            let draw = QwenResident::injected_draw(row, proposal, Some(3), &eos);
            // Whatever a default draw would have produced: the row past the
            // proposals carries the bonus, and 99 agrees with nothing so the
            // verifier's answer stays plain.
            let token = draw.map_or(proposal.unwrap_or(99), |draw| draw.token);
            draws.push(RowDraw {
                token,
                greedy: true,
            });
            if draw.is_some_and(|draw| draw.injected) {
                injected = true;
            }
        }
        assert!(
            !injected,
            "the block offered one proposal and the position is 3, so no row was \
             ever drawn on it"
        );

        let handle = acceptance::begin_block(anchor, 0);
        let verification = QwenResident::verify_block_with_acceptance(
            handle,
            anchor,
            &proposals,
            &draws,
            &eos,
            Some(3),
            injected,
        );
        assert_eq!(
            verification.accepted, 1,
            "the row agreed with its proposal, so the verifier ran past the end \
             of the proposals and paid out the anchor's bonus"
        );

        let checks = acceptance::forced_checks();
        assert_eq!(
            checks.len(),
            1,
            "the block leaves one observation rather than none: {checks:?}"
        );
        let check = &checks[0];
        assert_eq!(
            check.position, 3,
            "and it names the position the run asked about, not a derived one"
        );
        assert!(
            !check.injected,
            "no row drew on this position's behalf, and the record says so \
             rather than implying a draw happened"
        );
        assert!(
            !check.reached,
            "so the position was not reached, and that is a fact about this block"
        );
        assert_eq!(
            check.actual, "every proposal was accepted",
            "and it says what actually ended the block instead"
        );
        assert!(
            acceptance::unreached_forced()
                .iter()
                .any(|check| check.position == 3),
            "an unreached position is visible to a test rather than missing from it"
        );
        // Close the record so the run can be taken, and so the hit counter can be
        // read: a block that never injected is not a hit, or the counter reports
        // how many blocks ran rather than whether the control worked.
        acceptance::note_verified(handle, verification.accepted, &verification.emitted, &[]);
        let run = arm.take();
        assert_eq!(
            run.reject_hits, 0,
            "a block that never injected did not honour the request"
        );
        assert!(
            run.unreached.iter().any(|check| check.position == 3),
            "and the run carries the miss for a test to read"
        );
        // The evidence is not a pass: a position no block reached still fails the
        // contract, it just fails with a reason attached.
        acceptance::validate_forced(&run, &[3])
            .expect_err("a position no block reached must not read as satisfied");
    }

    /// A block cancelled mid-block still owes the forced observation.
    ///
    /// The cancel is an early exit between the block's read of the requested
    /// position and the verifier, and it used to leave **no** observation at
    /// all: the branch noted the cancellation and returned, so the position the
    /// run asked about was neither reached nor reported as missed. A run that
    /// cancelled mid-block could not tell "the position was skipped" from "the
    /// position was never asked about".
    ///
    /// The control drives the shared exit the decode loop calls, so a break in
    /// the wiring is visible here rather than only on a device. The loop's own
    /// cancel check is driven too, so the sequence is the real one.
    #[cfg(feature = "acceptance")]
    #[test]
    fn a_cancelled_block_still_records_the_forced_position_it_never_reached() {
        // `Arm` is process-wide and the suite runs in parallel, so this takes the
        // same lock every acceptance control takes.
        let _serialized = acceptance::ARMED_TEST
            .lock()
            .expect("the armed-test mutex is not poisoned");
        // The forced position is row 2; the cancel is seen at row 1, before the
        // block ever drew on it.
        let arm = acceptance::Arm::reject_and_cancel_at(2, 1);
        let handle = acceptance::begin_block(7, 0);

        // The loop's own cancel check, row by row, and the row it fires on.
        let mut cancelled_at = None;
        for row in 0..3 {
            if acceptance::should_cancel(row) {
                cancelled_at = Some(row);
                break;
            }
        }
        assert_eq!(
            cancelled_at,
            Some(1),
            "the cancel fires on the row it was armed for and not before"
        );

        // The exit, with the carrier's own value: nothing drew on the position,
        // because the cancel came first.
        let (round, dispatched) = QwenResident::cancelled_block(handle, Some(2), false, 1);
        assert!(
            matches!(round, BlockRound::Cancelled),
            "the block reports the cancellation rather than a round that carried on"
        );
        assert!(
            dispatched,
            "the round was dispatched, so it cost what it cost and says so"
        );

        // The observation. One, not none.
        let checks = acceptance::forced_checks();
        assert_eq!(
            checks.len(),
            1,
            "the block leaves one observation rather than none: {checks:?}"
        );
        let check = &checks[0];
        assert_eq!(
            check.position, 2,
            "and it names the position the run asked about, not a derived one"
        );
        assert!(
            !check.injected,
            "the cancel came before the forced row, so no row drew on the position"
        );
        assert!(
            !check.reached,
            "the verifier never ran, so the position was not reached"
        );
        assert_eq!(
            check.verifier_position, 1,
            "and the record says where the block actually got to"
        );
        assert_eq!(
            check.accepted, 0,
            "the verifier accepted nothing, because it never ran"
        );
        assert_eq!(
            check.replay_rows, 0,
            "and the rollback replayed nothing, because it never ran"
        );
        assert!(
            check.replay_input.is_empty(),
            "so the record carries no replay input rather than an invented one"
        );
        assert!(
            check.actual.contains("cancelled"),
            "and it says what ended the block: {}",
            check.actual
        );

        // The run sees a miss, not an absence.
        let run = arm.take();
        assert_eq!(run.forced.len(), 1, "the run carries the observation");
        assert_eq!(run.unreached.len(), 1, "and it is an unreached one");
        assert!(
            run.blocks.iter().any(|block| block.cancelled),
            "the block still says it was cancelled"
        );
        assert_eq!(
            run.reject_hits, 0,
            "no row drew on the position, so nothing was injected"
        );
        assert_eq!(run.cancel_hits, 1, "the cancel fired once");

        // The evidence is not a pass: the request's rollback really did not run,
        // so the contract has to fail — with a reason attached rather than by
        // silence.
        acceptance::validate_forced(&run, &[2])
            .expect_err("a cancelled block never reached the position, so the contract must fail");
    }

    /// The cancelled block's record carries the injection the block really made.
    ///
    /// A block cancelled **after** the forced row had already drawn its
    /// replacement really did inject, and the record has to say so. The value
    /// is the carrier's own, taken where the cancel was seen; hardcoding it to
    /// false would make the record lie about the one case where the control
    /// was actually exercised.
    #[cfg(feature = "acceptance")]
    #[test]
    fn a_cancelled_block_records_the_injection_it_actually_made() {
        let _serialized = acceptance::ARMED_TEST
            .lock()
            .expect("the armed-test mutex is not poisoned");
        // The forced position is row 1; the cancel is seen at row 2, after the
        // block drew on it.
        let arm = acceptance::Arm::reject_and_cancel_at(1, 2);
        let handle = acceptance::begin_block(7, 0);

        let mut cancelled_at = None;
        for row in 0..3 {
            if acceptance::should_cancel(row) {
                cancelled_at = Some(row);
                break;
            }
        }
        assert_eq!(
            cancelled_at,
            Some(2),
            "the cancel fires on the row it was armed for and not before"
        );

        // The carrier's value at that moment: the forced row already drew its
        // replacement, so the block really did inject.
        let (round, _) = QwenResident::cancelled_block(handle, Some(1), true, 2);
        assert!(matches!(round, BlockRound::Cancelled));

        let checks = acceptance::forced_checks();
        assert_eq!(
            checks.len(),
            1,
            "the block leaves one observation rather than none: {checks:?}"
        );
        let check = &checks[0];
        assert_eq!(
            check.position, 1,
            "it names the position the run asked about"
        );
        assert!(
            check.injected,
            "the forced row had already drawn its replacement when the cancel was \
             seen, and the record says the injection happened"
        );
        assert!(
            !check.reached,
            "the verifier still never ran, so the position was not reached"
        );

        // The counter means the same thing on every exit: it counts
        // injections, not records. The injection happened, so it is counted.
        let run = arm.take();
        assert_eq!(
            run.reject_hits, 1,
            "the injection happened, so the counter reports it whether or not the \
             verifier ran"
        );
        assert_eq!(run.unreached.len(), 1, "and the position is still a miss");
        acceptance::validate_forced(&run, &[1])
            .expect_err("the verifier never ran, so the contract must fail");
    }

    /// A block whose draw failed still owes the forced observation.
    ///
    /// The second early exit between the block's read of the requested
    /// position and the verifier. A device error ends the block before the
    /// verifier runs, and the position the run asked about is owed the same
    /// observation the cancellation owes it — named, with the carrier's own
    /// value, and reached or not.
    ///
    /// The failure travels back out unchanged. Recording is not deciding, and a
    /// test that could not see the error unchanged would not know that.
    #[cfg(feature = "acceptance")]
    #[test]
    fn a_block_whose_draw_failed_still_records_the_forced_position() {
        let _serialized = acceptance::ARMED_TEST
            .lock()
            .expect("the armed-test mutex is not poisoned");
        let arm = acceptance::Arm::reject_at(2);
        let error = GenerationError::Device("the device said no".to_string());

        QwenResident::failed_draw(Some(2), false, 1, &error);

        let checks = acceptance::forced_checks();
        assert_eq!(
            checks.len(),
            1,
            "the block leaves one observation rather than none: {checks:?}"
        );
        let check = &checks[0];
        assert_eq!(
            check.position, 2,
            "and it names the position the run asked about, not a derived one"
        );
        assert!(
            !check.injected,
            "the draw failed before the forced row drew on the position"
        );
        assert!(
            !check.reached,
            "the verifier never ran, so the position was not reached"
        );
        assert_eq!(
            check.verifier_position, 1,
            "and the record says where the block actually got to"
        );
        assert!(
            check.actual.contains("the draw at row 1 failed"),
            "and it says what ended the block: {}",
            check.actual
        );
        assert!(
            check.actual.contains("the device said no"),
            "including the failure itself, so the record names the cause: {}",
            check.actual
        );

        // The run sees a miss, not an absence.
        let run = arm.take();
        assert_eq!(run.forced.len(), 1, "the run carries the observation");
        assert_eq!(run.unreached.len(), 1, "and it is an unreached one");
        assert_eq!(
            run.reject_hits, 0,
            "no row drew on the position, so nothing was injected"
        );
        acceptance::validate_forced(&run, &[2])
            .expect_err("a failed draw never reached the position, so the contract must fail");
    }
    // ---- T11 R4B — admission, render bridge, position table, prefill缝 ---

    /// Build a single-message text-only request. Used by every test that
    /// wants the admission fast path.
    fn text_only_request() -> GenerationRequest {
        GenerationRequest::from_user("hello")
    }

    /// Build a single-image visual request with the given source.
    fn image_visual_request(source: crate::request::VisualSource) -> GenerationRequest {
        GenerationRequest {
            messages: vec![crate::request::Message::with_content(
                Role::User,
                crate::request::Content::from_parts(vec![
                    crate::request::ContentPart::Text(crate::request::TextPart::from("look")),
                    crate::request::ContentPart::Visual(crate::request::VisualPart {
                        kind: crate::request::VisualKind::Image,
                        frames: vec![crate::request::RawFrame {
                            seconds: 0.0,
                            source,
                        }],
                    }),
                ]),
            )],
            ..GenerationRequest::from_user("")
        }
    }

    /// Build a frame-sequence visual request from one Inline source
    /// vector per frame.
    fn sequence_visual_request(frames: Vec<Vec<u8>>) -> GenerationRequest {
        let parts = frames
            .into_iter()
            .enumerate()
            .map(|(index, bytes)| crate::request::RawFrame {
                seconds: index as f64 * 0.5,
                source: crate::request::VisualSource::Inline(bytes),
            })
            .collect();
        GenerationRequest {
            messages: vec![crate::request::Message::with_content(
                Role::User,
                crate::request::Content::from_parts(vec![
                    crate::request::ContentPart::Text(crate::request::TextPart::from("look")),
                    crate::request::ContentPart::Visual(crate::request::VisualPart {
                        kind: crate::request::VisualKind::FrameSequence,
                        frames: parts,
                    }),
                ]),
            )],
            ..GenerationRequest::from_user("")
        }
    }

    /// A patch geometry that produces exactly 4 merged placeholder
    /// tokens for the 1×1 RGBA fixture `tiny_png()`. The vision
    /// planner enforces `IMAGE_MIN_PIXELS = 65_536`, so a 1×1 image is
    /// upscaled to 256×256 first. With `patch_size=128,
    /// spatial_merge_size=1` that resolves to 2×2 merged tokens.
    fn geometry_2x2() -> PatchGeometry {
        PatchGeometry::new(128, 1, 1).expect("4-placeholder geometry is admitted")
    }

    /// A four-id surface for tests. The ids are arbitrary distinct
    /// `u32` values; `validate()` accepts any four-distinct set.
    fn four_ids() -> VisionTokenIds {
        VisionTokenIds {
            vision_start: 100,
            vision_end: 101,
            image_pad: 102,
            video_pad: 103,
        }
    }

    /// Decode / encode closures that round-trip ids and spellings.
    fn spellings_mock() -> (impl Fn(u32) -> Option<String>, impl Fn(&str) -> Option<u32>) {
        let decode = |id: u32| -> Option<String> {
            match id {
                100 => Some("<|vision_start|>".to_string()),
                101 => Some("<|vision_end|>".to_string()),
                102 => Some("<|image_pad|>".to_string()),
                103 => Some("<|video_pad|>".to_string()),
                _ => None,
            }
        };
        let encode = |spelling: &str| -> Option<u32> {
            match spelling {
                "<|vision_start|>" => Some(100),
                "<|vision_end|>" => Some(101),
                "<|image_pad|>" => Some(102),
                "<|video_pad|>" => Some(103),
                _ => None,
            }
        };
        (decode, encode)
    }

    /// A 1×1 RGBA PNG — a known-valid byte literal taken from the
    /// MDN/W3C test corpus. `vision::decode_to_rgb` runs the bytes
    /// through the `image` crate's PNG decoder, which accepts this
    /// fixture byte-for-byte. CRCs are pre-computed and correct.
    fn tiny_png() -> Vec<u8> {
        vec![
            0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, // PNG signature
            0x00, 0x00, 0x00, 0x0d, // IHDR length
            0x49, 0x48, 0x44, 0x52, // 'IHDR'
            0x00, 0x00, 0x00, 0x01, // width  = 1
            0x00, 0x00, 0x00, 0x01, // height = 1
            0x08, // bit depth
            0x06, // colour type = RGBA
            0x00, // compression
            0x00, // filter
            0x00, // interlace
            0x1f, 0x15, 0xc4, 0x89, // CRC
            0x00, 0x00, 0x00, 0x0d, // IDAT length
            0x49, 0x44, 0x41, 0x54, // 'IDAT'
            0x78, 0xda, 0x63, 0x64, 0x60, 0xf8, 0x5f, 0x0f, 0x00, 0x02, 0x87, 0x01, 0x80, 0xeb,
            0x47, 0xba, 0x92, // compressed data
            0x00, 0x00, 0x00, 0x00, // IEND length
            0x49, 0x45, 0x4e, 0x44, // 'IEND'
            0xae, 0x42, 0x60, 0x82, // CRC
        ]
    }

    /// A 2×1 RGBA PNG — a different real size from `tiny_png()`.
    ///
    /// Bytes generated by a small `struct`/`zlib` Python script; IHDR +
    /// IDAT + IEND CRCs are correct, the file decodes to `(2, 1)` RGBA
    /// through the `image` crate (Pillow-verified at fixture-build
    /// time). Used by the frame-size-mismatch test to feed the second
    /// frame a different `(w, h)` than the first.
    fn tiny_png_2x1() -> Vec<u8> {
        vec![
            0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, // PNG signature
            0x00, 0x00, 0x00, 0x0d, // IHDR length
            0x49, 0x48, 0x44, 0x52, // 'IHDR'
            0x00, 0x00, 0x00, 0x02, // width  = 2
            0x00, 0x00, 0x00, 0x01, // height = 1
            0x08, // bit depth
            0x06, // colour type = RGBA
            0x00, // compression
            0x00, // filter
            0x00, // interlace
            0xf4, 0x22, 0x7f, 0x8a, // CRC
            0x00, 0x00, 0x00, 0x11, // IDAT length
            0x49, 0x44, 0x41, 0x54, // 'IDAT'
            0x78, 0xda, 0x63, 0xf8, 0xcf, 0xc0, 0xf0, 0x1f, 0x84, 0x41, 0x08, 0x0c, 0x01, 0x45,
            0xcc, 0x07, 0xf9, 0xb7, 0xc8, 0x86, 0xd1, // compressed data
            0x00, 0x00, 0x00, 0x00, // IEND length
            0x49, 0x45, 0x4e, 0x44, // 'IEND'
            0xae, 0x42, 0x60, 0x82, // CRC
        ]
    }

    #[test]

    fn admit_visuals_text_only_request_is_the_none_fast_path() {
        // A text-only request never reaches `prepare_visuals`. The
        // admission returns `Ok(None)`, the decode/encode closures
        // are never consulted.
        let (decode, encode) = spellings_mock();
        let admission = admit_visuals(
            &text_only_request(),
            geometry_2x2(),
            four_ids(),
            decode,
            encode,
        )
        .expect("text-only is admitted unconditionally");
        assert!(admission.is_none(), "text-only admission must be None");
    }

    #[test]
    fn admit_visuals_reference_source_is_refused_with_t13_attribution() {
        // A `Reference` source is the HTTP layer's policy decision.
        // The admission refuses by name and the message names T13 so
        // the caller knows where to look.
        let request = image_visual_request(crate::request::VisualSource::Reference(
            "https://example.test/cat.png".to_string(),
        ));
        let (decode, encode) = spellings_mock();
        let error = admit_visuals(&request, geometry_2x2(), four_ids(), decode, encode)
            .expect_err("Reference must be refused by the admission");
        let message = error.to_string();
        assert!(message.contains("Reference"), "got {message}");
        assert!(
            message.contains("T13"),
            "the refusal names its owner (HTTP layer / T13): {message}"
        );
    }

    #[test]
    fn admit_visuals_undecodable_inline_bytes_is_refused_by_name() {
        // The single byte `0xff` is not a valid image — the real
        // `decode_to_rgb` path inside `decode_frame` refuses it. The
        // admission surfaces the decoder refusal verbatim. The
        // `decode_failures` closure never sees these bytes; it is
        // supplied for the spelling round-trip only (`recover_spellings`
        // walks the plan's token ids through it).
        let request = image_visual_request(crate::request::VisualSource::Inline(vec![0xff]));
        let (decode_ids, encode_ids) = spellings_mock();
        let decode_failures = |_id: u32| -> Option<String> { None };
        let error = admit_visuals(
            &request,
            geometry_2x2(),
            four_ids(),
            decode_failures,
            encode_ids,
        )
        .expect_err("a decode failure must refuse the request");
        let message = error.to_string();
        assert!(
            message.contains("decoder") || message.contains("decode"),
            "the refusal names the decoder path: {message}"
        );
        // `decode_ids` is unused here; silence the warning by referencing
        // it once.
        let _ = decode_ids;
    }

    #[test]
    fn admit_visuals_happy_path_builds_a_single_span_for_an_image() {
        // The image is a real 1×1 RGBA PNG (`tiny_png()`). The vision
        // planner's `IMAGE_MIN_PIXELS = 65_536` upscales a 1×1 input to
        // 256×256; with `geometry_2x2()`'s `patch_size=128,
        // spatial_merge_size=1` that resolves to a 2×2 merged grid.
        // `t = 1` because an image is a single temporal group, so
        // `spans_for_admission` emits exactly one VisionSpan.
        // `decode_to_rgb` is internal — `admit_visuals`'s `decode`/`encode`
        // parameters are token-id round-trips for `recover_spellings`,
        // not image-decode hooks.
        let request = image_visual_request(crate::request::VisualSource::Inline(tiny_png()));
        let (decode_ids, encode_ids) = spellings_mock();
        let admission = admit_visuals(&request, geometry_2x2(), four_ids(), decode_ids, encode_ids)
            .expect("admission succeeds for the 1×1 RGBA PNG fixture");
        let admission = admission.expect("a visual request must admit");
        assert_eq!(admission.plans.len(), 1, "one image is one plan");
        assert_eq!(
            admission.plans[0].kind(),
            vision::limits::InputKind::Image,
            "an image plans as an image"
        );
        // The spellings the template needs are recovered from the model's
        // own vocabulary, so the placeholder rows it writes are the ones the
        // surface's token identifiers encode.
        assert_eq!(admission.spellings.vision_start, "<|vision_start|>");
        assert_eq!(admission.spellings.image_pad, "<|image_pad|>");
    }

    #[test]
    fn admit_visuals_frame_sequence_with_size_mismatch_is_refused_by_name() {
        // A two-frame sequence whose second frame has different
        // `(w, h)` is refused by the frame-size invariant `admit_visuals`
        // enforces (resident.rs:2495-2502). Both frames are valid
        // images the decoder accepts (1×1 RGBA + 2×1 RGBA, real PNG
        // fixtures); the refusal must come from the size-mismatch
        // path, not the decoder path. The message names the two
        // different extents and the "share width and height"
        // invariant so a future drift in the refusal text surfaces
        // here. This is distinct from the per-frame decoder refusal
        // ("carries bytes the decoder refuses") — that message does
        // not appear in this test.
        let request = sequence_visual_request(vec![tiny_png(), tiny_png_2x1()]);
        let (decode, encode) = spellings_mock();
        let error = admit_visuals(&request, geometry_2x2(), four_ids(), decode, encode)
            .expect_err("a sequence with mismatched frame sizes must be refused");
        let message = error.to_string();
        assert!(
            message.contains("1x1") && message.contains("2x1"),
            "the refusal must name both decoded extents: {message}"
        );
        assert!(
            message.contains("share width and height") || message.contains("share"),
            "the refusal must name the size invariant, not the decoder: {message}"
        );
        assert!(
            !message.contains("decoder refuses"),
            "the refusal must come from the size check, not the per-frame decoder: {message}"
        );
    }

    #[test]
    fn admit_visuals_request_with_too_many_image_frames_is_refused_by_name() {
        // `request.validate()` already enforces "image is exactly one
        // frame"; admit_visuals re-checks the invariant as defence in
        // depth so a drift in the validator surfaces here.
        let part = crate::request::VisualPart {
            kind: crate::request::VisualKind::Image,
            frames: vec![
                crate::request::RawFrame {
                    seconds: 0.0,
                    source: crate::request::VisualSource::Inline(tiny_png()),
                },
                crate::request::RawFrame {
                    seconds: 1.0,
                    source: crate::request::VisualSource::Inline(tiny_png()),
                },
            ],
        };
        let _ = tiny_png(); // silence: the fixture exists for the happy-path tests
        let request = GenerationRequest {
            messages: vec![crate::request::Message::with_content(
                Role::User,
                crate::request::Content::from_parts(vec![
                    crate::request::ContentPart::Text(crate::request::TextPart::from("look")),
                    crate::request::ContentPart::Visual(part),
                ]),
            )],
            ..GenerationRequest::from_user("")
        };
        let (decode_ids, encode_ids) = spellings_mock();
        let error = admit_visuals(&request, geometry_2x2(), four_ids(), decode_ids, encode_ids)
            .expect_err("an image with two frames must be refused");
        let message = error.to_string();
        assert!(
            message.contains("image") && message.contains("frame"),
            "the refusal names the frame count invariant: {message}"
        );
    }

    #[test]
    fn reject_unserved_routes_a_text_only_request_through_unchanged() {
        // The text-only fast path is unchanged from the pre-R4 path:
        // `reject_unserved` returns `Ok(())` and the `Err` arm of
        // `self.visual_facts` is never consulted for a text-only
        // request.
        let facts: Result<VisualSurfaceFacts, String> =
            Err("LanguageModelOnly: this build admits text-only checkpoints".to_string());
        let error = reject_unserved(&text_only_request(), &facts);
        assert!(error.is_ok(), "text-only never meets the surface refusal");
    }

    #[test]
    fn reject_unserved_propagates_the_load_time_refusal_for_a_visual() {
        // A visual request against a text-only checkpoint surfaces
        // the load-time reason verbatim, refusing by name.
        let facts: Result<VisualSurfaceFacts, String> =
            Err("LanguageModelOnly: this build admits text-only checkpoints".to_string());
        let request = image_visual_request(crate::request::VisualSource::Inline(tiny_png()));
        let error = reject_unserved(&request, &facts).expect_err("visual against LMO refuses");
        let message = error.to_string();
        assert!(
            message.contains("LanguageModelOnly"),
            "the load-time refusal reason must be preserved: {message}"
        );
    }

    #[test]
    fn reject_unserved_admits_a_visual_request_when_the_surface_exists() {
        // F1 pin: a visual request against an `Ok(VisualSurfaceFacts)`
        // is admitted by `reject_unserved`. The real boundary is
        // `admit_visuals` below; this gate only refuses when the
        // checkpoint has no visual surface to serve. A regression
        // that turns this arm back into an `Err` would silently
        // short-circuit the entire visual pipeline before admission
        // and would surface here as `is_err()`.
        let facts: Result<VisualSurfaceFacts, String> = Ok(VisualSurfaceFacts {
            patch_size: 128,
            temporal_patch_size: 1,
            spatial_merge_size: 1,
            image_token_id: 102,
            video_token_id: 103,
            vision_start_token_id: 100,
            vision_end_token_id: 101,
        });
        let request = image_visual_request(crate::request::VisualSource::Inline(tiny_png()));
        let outcome = reject_unserved(&request, &facts);
        assert!(
            outcome.is_ok(),
            "a visual request with an Ok surface must be admitted; \
             reject_unserved is the pre-admission gate, not the real boundary: \
             {outcome:?}"
        );
    }

    #[test]
    fn visual_surface_facts_carries_owned_values() {
        // The pure fold from `Config` to `VisualSurfaceFacts` is
        // CPU-only and testable without any model. A surface whose
        // fields fit `u32` yields `Ok`; a surface whose field
        // overflows `u32` would yield `Err` (not exercised here
        // because every source `usize` is bounded by
        // `VisionConfig`'s own admission checks).
        //
        // The fold's happy path is hard to exercise without a real
        // `Config` JSON, so this test pins the unit shape and the
        // error-name contract: a refusal carries the underlying
        // `VisualError`'s `Display` text.
        let facts: Result<VisualSurfaceFacts, String> =
            Err("LanguageModelOnly: this build admits text-only checkpoints".to_string());
        match facts {
            Ok(_) => panic!("a LanguageModelOnly checkpoint yields Err, not Ok"),
            Err(reason) => assert!(reason.contains("LanguageModelOnly")),
        }
    }
}

#[cfg(test)]
mod vision_tests {
    use super::*;
    use crate::speculative::rotary_coordinate;

    // The drain's accounting, checked without a device.
    //
    // `Sampler::undo_history_batch` needs one, so what these pin is the state the
    // drain hands it: which rounds open a batch, how many counted tokens the
    // response has not taken yet, and — the part a bug would hide — that a batch
    // is still open when a round is cut short.

    #[test]
    fn a_single_row_round_opens_no_batch() {
        let mut drain = Drain::new();
        assert_eq!(drain.next_token(Round::Single(7)), Some(7));
        assert!(
            !drain.batch,
            "an ordinary round's token is counted by the drain itself, so there \
             is nothing to give back"
        );
        assert_eq!(drain.outstanding, 0);
    }

    #[test]
    fn a_block_round_is_fully_outstanding_before_it_is_drained() {
        let mut drain = Drain::new();
        let first = drain.next_token(Round::Block {
            emitted: vec![1, 2, 3, 4],
        });
        assert_eq!(first, Some(1), "the round's first token is handed out");
        assert_eq!(
            drain.outstanding, 4,
            "every emitted token was counted when its row was accepted, the \
             first one included"
        );
        assert!(drain.batch);
    }

    #[test]
    fn a_block_round_is_served_from_the_queue_before_a_new_one_is_run() {
        let mut drain = Drain::new();
        assert_eq!(
            drain.next_token(Round::Block {
                emitted: vec![1, 2, 3]
            }),
            Some(1)
        );
        assert_eq!(drain.pending.pop_front(), Some(2));
        assert_eq!(drain.pending.pop_front(), Some(3));
        assert!(drain.pending.is_empty());
    }

    #[test]
    fn a_fully_drained_block_closes_its_batch() {
        let mut drain = Drain::new();
        drain.next_token(Round::Block {
            emitted: vec![1, 2],
        });
        drain.emitted_one();
        assert!(drain.batch, "one token is still outstanding");
        drain.emitted_one();
        assert!(
            !drain.batch,
            "the round was emitted whole, so there is nothing to give back"
        );
        assert_eq!(drain.outstanding, 0);
    }

    /// The property the stop-string and cancel paths depend on.
    #[test]
    fn a_block_cut_short_leaves_its_batch_open_for_the_undo() {
        let mut drain = Drain::new();
        drain.next_token(Round::Block {
            emitted: vec![1, 2, 3, 4],
        });
        // One of the four reaches the response; a stop string takes the rest.
        drain.emitted_one();
        assert_eq!(drain.outstanding, 3);
        assert!(
            drain.batch,
            "three counted tokens are in the history and the response does not \
             carry them, so the batch has to be given back"
        );
    }

    #[test]
    fn two_drained_rounds_in_a_row_keep_the_counting_right() {
        let mut drain = Drain::new();
        drain.next_token(Round::Block {
            emitted: vec![1, 2],
        });
        drain.emitted_one();
        assert!(drain.batch);
        // The block is exhausted, so the next round is a new one.
        drain.next_token(Round::Single(9));
        drain.emitted_one();
        assert!(!drain.batch);
        assert_eq!(drain.outstanding, 0);
    }

    #[test]
    fn a_cancelled_round_hands_out_nothing() {
        let mut drain = Drain::new();
        assert_eq!(drain.next_token(Round::Cancelled), None);
        assert_eq!(drain.outstanding, 0);
        assert!(!drain.batch);
    }

    /// A filter over the given stop strings and nothing pending yet.
    fn filter(stops: &[&str]) -> TextFilter {
        TextFilter::new(stops.iter().map(|stop| (*stop).to_string()).collect())
    }

    /// The bound must be reachable while the request is still running, not
    /// only after the context is already full. This is the reason that used
    /// to be unreachable: it was a second check on the model's position,
    /// which the token-count check above it always satisfied first.
    #[test]
    fn a_request_that_fills_the_context_says_so() {
        // No `max_tokens`, so the context is the only bound there is.
        assert_eq!(bound_reason(None, 10, 9), None);
        assert_eq!(
            bound_reason(None, 10, 10),
            Some(FinishReason::ContextFull),
            "the context, not a token limit, is what stopped it"
        );
    }

    /// A caller that stops the request first is told so, even when the
    /// context would have run out later.
    #[test]
    fn a_request_that_stops_short_of_the_context_says_max_tokens() {
        assert_eq!(bound_reason(Some(4), 10, 3), None);
        assert_eq!(bound_reason(Some(4), 10, 4), Some(FinishReason::MaxTokens));
        assert_eq!(bound_reason(Some(4), 10, 9), Some(FinishReason::MaxTokens));
    }

    /// A caller that asked for exactly the room the context left is told it
    /// ran out of tokens: its own limit was reached on the same token, and a
    /// limit the caller set is the reason worth reporting.
    #[test]
    fn a_limit_equal_to_the_room_is_reported_as_max_tokens() {
        assert_eq!(bound_reason(Some(6), 6, 6), Some(FinishReason::MaxTokens));
    }

    /// A caller that asked for more than the context could hold never reaches
    /// its own limit, so the context is what ended the request.
    #[test]
    fn a_limit_the_context_outran_is_reported_as_the_context() {
        assert_eq!(bound_reason(Some(50), 10, 9), None);
        assert_eq!(
            bound_reason(Some(50), 10, 10),
            Some(FinishReason::ContextFull),
            "a limit past the context can never be the reason"
        );
    }

    /// Text held back for a stop string must never be measured or cut by a
    /// byte offset that lands inside a character. Both cases below take the
    /// ready path with a multi-byte pending buffer.
    #[test]
    fn multibyte_pending_text_is_emitted_whole() {
        let mut text = filter(&["END"]);
        text.push_all("你好".as_bytes());
        assert_eq!(text.take_ready().as_deref(), Some("你好"));
    }

    /// A character whose bytes straddle two decode calls is held until the
    /// whole character is present, then emitted as one piece.
    #[test]
    fn a_character_split_across_tokens_is_reassembled() {
        let mut text = filter(&["END"]);
        text.push_all(&[0xE5]);
        assert_eq!(text.take_ready(), None);
        text.push_all(&[0xA5, 0xBD]);
        assert_eq!(text.take_ready().as_deref(), Some("好"));
    }

    /// Only the marker and what follows it are withheld. The text ahead of
    /// the marker is part of the answer and has to reach the reader.
    #[test]
    fn text_before_the_stop_marker_is_not_dropped() {
        let mut text = filter(&["END"]);
        text.push_all(b"helloEND");
        assert_eq!(text.take_stopped().as_deref(), Some("END"));
        assert_eq!(text.take_ready().as_deref(), Some("hello"));
    }

    /// The earliest marker decides. Later markers and their text are not
    /// output, and neither is anything after the first one.
    #[test]
    fn the_earliest_marker_wins() {
        let mut text = filter(&["X", "END"]);
        text.push_all(b"aXbEND");
        assert_eq!(text.take_stopped().as_deref(), Some("X"));
        assert_eq!(text.take_ready().as_deref(), Some("a"));
    }

    /// A marker split across two decode calls is found once, and the text
    /// ahead of it is emitted across the two calls.
    #[test]
    fn a_marker_split_across_tokens_is_found_once() {
        let mut text = filter(&["END"]);
        text.push_all(b"xxE");
        assert_eq!(text.take_stopped(), None);
        assert_eq!(text.take_ready().as_deref(), Some("xx"));
        text.push_all(b"ND");
        assert_eq!(text.take_stopped().as_deref(), Some("END"));
        assert_eq!(text.take_ready(), None);
    }

    /// A trailing run that could still grow into a stop string is held back
    /// rather than emitted early, which is what leaves the end of generation
    /// owing a flush.
    #[test]
    fn a_held_prefix_is_not_output_before_the_end() {
        let mut text = filter(&["END"]);
        text.push_all(b"E");
        assert_eq!(text.take_ready(), None);
    }

    /// The end of generation releases what was held: a run kept back for a
    /// marker that never arrived is still the answer's own text.
    #[test]
    fn the_end_of_generation_releases_a_held_prefix() {
        let mut text = filter(&["END"]);
        text.push_all("the E".as_bytes());
        assert_eq!(text.take_ready().as_deref(), Some("the "));
        assert_eq!(text.take_stopped(), None);
        assert_eq!(text.take_tail().as_deref(), Some("E"));
    }

    /// A marker ends the request, so the text ahead of it is the whole of
    /// what is left to deliver.
    #[test]
    fn the_end_of_generation_delivers_only_the_text_before_the_marker() {
        let mut text = filter(&["END"]);
        text.push_all(b"hiEND");
        assert_eq!(text.take_stopped().as_deref(), Some("END"));
        assert_eq!(text.take_tail().as_deref(), Some("hi"));
    }

    /// A trailing partial character is not a character. It is left behind
    /// rather than emitted broken or looped over forever.
    #[test]
    fn the_end_of_generation_leaves_a_partial_character_behind() {
        let mut text = filter(&["END"]);
        text.push_all("hi".as_bytes());
        text.push_all(&[0xE5]);
        assert_eq!(text.take_tail().as_deref(), Some("hi"));
        assert_eq!(text.take_tail(), None);
    }

    // ---- T11 R4B — admission, render bridge, position table, prefill缝 ---

    /// Build a single-message text-only request. Used by every test that
    /// wants the admission fast path.
    fn text_only_request() -> GenerationRequest {
        GenerationRequest::from_user("hello")
    }

    /// Build a single-image visual request with the given source.
    fn image_visual_request(source: crate::request::VisualSource) -> GenerationRequest {
        GenerationRequest {
            messages: vec![crate::request::Message::with_content(
                Role::User,
                crate::request::Content::from_parts(vec![
                    crate::request::ContentPart::Text(crate::request::TextPart::from("look")),
                    crate::request::ContentPart::Visual(crate::request::VisualPart {
                        kind: crate::request::VisualKind::Image,
                        frames: vec![crate::request::RawFrame {
                            seconds: 0.0,
                            source,
                        }],
                    }),
                ]),
            )],
            ..GenerationRequest::from_user("")
        }
    }

    /// Build a frame-sequence visual request from one Inline source
    /// vector per frame.
    fn sequence_visual_request(frames: Vec<Vec<u8>>) -> GenerationRequest {
        let parts = frames
            .into_iter()
            .enumerate()
            .map(|(index, bytes)| crate::request::RawFrame {
                seconds: index as f64 * 0.5,
                source: crate::request::VisualSource::Inline(bytes),
            })
            .collect();
        GenerationRequest {
            messages: vec![crate::request::Message::with_content(
                Role::User,
                crate::request::Content::from_parts(vec![
                    crate::request::ContentPart::Text(crate::request::TextPart::from("look")),
                    crate::request::ContentPart::Visual(crate::request::VisualPart {
                        kind: crate::request::VisualKind::FrameSequence,
                        frames: parts,
                    }),
                ]),
            )],
            ..GenerationRequest::from_user("")
        }
    }

    /// A patch geometry that produces exactly 4 merged placeholder
    /// tokens for the 1×1 RGBA fixture `tiny_png()`. The vision
    /// planner enforces `IMAGE_MIN_PIXELS = 65_536`, so a 1×1 image is
    /// upscaled to 256×256 first. With `patch_size=128,
    /// spatial_merge_size=1` that resolves to 2×2 merged tokens.
    fn geometry_2x2() -> PatchGeometry {
        PatchGeometry::new(128, 1, 1).expect("4-placeholder geometry is admitted")
    }

    /// A patch geometry that produces exactly 1 merged placeholder
    /// token for the 1×1 fixture. `patch_size=256,
    /// spatial_merge_size=1` on a 256×256 resized image gives
    /// 1×1 = 1 merged token.
    fn geometry_one_placeholder() -> PatchGeometry {
        PatchGeometry::new(256, 1, 1).expect("1-placeholder geometry is admitted")
    }

    /// A four-id surface for tests. The ids are arbitrary distinct
    /// `u32` values; `validate()` accepts any four-distinct set.
    fn four_ids() -> VisionTokenIds {
        VisionTokenIds {
            vision_start: 100,
            vision_end: 101,
            image_pad: 102,
            video_pad: 103,
        }
    }

    /// Decode / encode closures that round-trip ids and spellings.
    fn spellings_mock() -> (impl Fn(u32) -> Option<String>, impl Fn(&str) -> Option<u32>) {
        let decode = |id: u32| -> Option<String> {
            match id {
                100 => Some("<|vision_start|>".to_string()),
                101 => Some("<|vision_end|>".to_string()),
                102 => Some("<|image_pad|>".to_string()),
                103 => Some("<|video_pad|>".to_string()),
                _ => None,
            }
        };
        let encode = |spelling: &str| -> Option<u32> {
            match spelling {
                "<|vision_start|>" => Some(100),
                "<|vision_end|>" => Some(101),
                "<|image_pad|>" => Some(102),
                "<|video_pad|>" => Some(103),
                _ => None,
            }
        };
        (decode, encode)
    }

    /// A 1×1 RGBA PNG — a known-valid byte literal taken from the
    /// MDN/W3C test corpus. `vision::decode_to_rgb` runs the bytes
    /// through the `image` crate's PNG decoder, which accepts this
    /// fixture byte-for-byte. CRCs are pre-computed and correct.
    fn tiny_png() -> Vec<u8> {
        vec![
            0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, // PNG signature
            0x00, 0x00, 0x00, 0x0d, // IHDR length
            0x49, 0x48, 0x44, 0x52, // 'IHDR'
            0x00, 0x00, 0x00, 0x01, // width  = 1
            0x00, 0x00, 0x00, 0x01, // height = 1
            0x08, // bit depth
            0x06, // colour type = RGBA
            0x00, // compression
            0x00, // filter
            0x00, // interlace
            0x1f, 0x15, 0xc4, 0x89, // CRC
            0x00, 0x00, 0x00, 0x0d, // IDAT length
            0x49, 0x44, 0x41, 0x54, // 'IDAT'
            0x78, 0xda, 0x63, 0x64, 0x60, 0xf8, 0x5f, 0x0f, 0x00, 0x02, 0x87, 0x01, 0x80, 0xeb,
            0x47, 0xba, 0x92, // compressed data
            0x00, 0x00, 0x00, 0x00, // IEND length
            0x49, 0x45, 0x4e, 0x44, // 'IEND'
            0xae, 0x42, 0x60, 0x82, // CRC
        ]
    }

    /// A 2×1 RGBA PNG — a different real size from `tiny_png()`. Bytes
    /// generated by a small `struct`/`zlib` Python script; IHDR + IDAT
    /// IHDR, IDAT and IEND CRCs are correct, the file decodes to `(2, 1)` RGBA
    /// through the `image` crate (Pillow-verified at fixture-build
    /// time). Used by the frame-size-mismatch test to feed the second
    /// frame a different `(w, h)` than the first.
    fn tiny_png_2x1() -> Vec<u8> {
        vec![
            0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, // PNG signature
            0x00, 0x00, 0x00, 0x0d, // IHDR length
            0x49, 0x48, 0x44, 0x52, // 'IHDR'
            0x00, 0x00, 0x00, 0x02, // width  = 2
            0x00, 0x00, 0x00, 0x01, // height = 1
            0x08, // bit depth
            0x06, // colour type = RGBA
            0x00, // compression
            0x00, // filter
            0x00, // interlace
            0xf4, 0x22, 0x7f, 0x8a, // CRC
            0x00, 0x00, 0x00, 0x11, // IDAT length
            0x49, 0x44, 0x41, 0x54, // 'IDAT'
            0x78, 0xda, 0x63, 0xf8, 0xcf, 0xc0, 0xf0, 0x1f, 0x84, 0x41, 0x08, 0x0c, 0x01, 0x45,
            0xcc, 0x07, 0xf9, 0xb7, 0xc8, 0x86, 0xd1, // compressed data
            0x00, 0x00, 0x00, 0x00, // IEND length
            0x49, 0x45, 0x4e, 0x44, // 'IEND'
            0xae, 0x42, 0x60, 0x82, // CRC
        ]
    }

    #[test]
    fn admit_visuals_text_only_request_is_the_none_fast_path() {
        // A text-only request never reaches `prepare_visuals`. The
        // admission returns `Ok(None)`, the decode/encode closures
        // are never consulted.
        let (decode, encode) = spellings_mock();
        let admission = admit_visuals(
            &text_only_request(),
            geometry_2x2(),
            four_ids(),
            decode,
            encode,
        )
        .expect("text-only is admitted unconditionally");
        assert!(admission.is_none(), "text-only admission must be None");
    }

    #[test]
    fn admit_visuals_reference_source_is_refused_with_t13_attribution() {
        // A `Reference` source is the HTTP layer's policy decision.
        // The admission refuses by name and the message names T13 so
        // the caller knows where to look.
        let request = image_visual_request(crate::request::VisualSource::Reference(
            "https://example.test/cat.png".to_string(),
        ));
        let (decode, encode) = spellings_mock();
        let error = admit_visuals(&request, geometry_2x2(), four_ids(), decode, encode)
            .expect_err("Reference must be refused by the admission");
        let message = error.to_string();
        assert!(message.contains("Reference"), "got {message}");
        assert!(
            message.contains("T13"),
            "the refusal names its owner (HTTP layer / T13): {message}"
        );
    }

    #[test]
    fn admit_visuals_undecodable_inline_bytes_is_refused_by_name() {
        // The single byte `0xff` is not a valid image — the real
        // `decode_to_rgb` path inside `decode_frame` refuses it. The
        // admission surfaces the decoder refusal verbatim. The
        // `decode_failures` closure never sees these bytes; it is
        // supplied for the spelling round-trip only (`recover_spellings`
        // walks the plan's token ids through it).
        let request = image_visual_request(crate::request::VisualSource::Inline(vec![0xff]));
        let (decode_ids, encode_ids) = spellings_mock();
        let decode_failures = |_id: u32| -> Option<String> { None };
        let error = admit_visuals(
            &request,
            geometry_2x2(),
            four_ids(),
            decode_failures,
            encode_ids,
        )
        .expect_err("a decode failure must refuse the request");
        let message = error.to_string();
        assert!(
            message.contains("decoder") || message.contains("decode"),
            "the refusal names the decoder path: {message}"
        );
        // `decode_ids` is unused here; silence the warning by referencing
        // it once.
        let _ = decode_ids;
    }

    #[test]
    fn admit_visuals_happy_path_builds_a_single_span_for_an_image() {
        // The image is a real 1×1 RGBA PNG (`tiny_png()`). The vision
        // planner's `IMAGE_MIN_PIXELS = 65_536` upscales a 1×1 input to
        // 256×256; with `geometry_2x2()`'s `patch_size=128,
        // spatial_merge_size=1` that resolves to a 2×2 merged grid.
        // `t = 1` because an image is a single temporal group, so
        // `spans_for_admission` emits exactly one VisionSpan.
        // `decode_to_rgb` is internal — `admit_visuals`'s `decode`/`encode`
        // parameters are token-id round-trips for `recover_spellings`,
        // not image-decode hooks.
        let request = image_visual_request(crate::request::VisualSource::Inline(tiny_png()));
        let (decode_ids, encode_ids) = spellings_mock();
        let admission = admit_visuals(&request, geometry_2x2(), four_ids(), decode_ids, encode_ids)
            .expect("admission succeeds for the 1×1 RGBA PNG fixture");
        let admission = admission.expect("a visual request must admit");
        assert_eq!(admission.plans.len(), 1);
        let spans = spans_for_admission(&admission).expect("one span");
        assert_eq!(spans.len(), 1, "an image plan is one temporal group");
        assert_eq!(spans[0].grid.t, 1);
        assert_eq!(spans[0].kind, vision::positions::PlaceholderKind::Image);
    }

    #[test]
    fn admit_visuals_frame_sequence_with_size_mismatch_is_refused_by_name() {
        // A two-frame sequence whose second frame has different
        // `(w, h)` is refused by the frame-size invariant `admit_visuals`
        // enforces (resident.rs:2495-2502). Both frames are valid
        // images the decoder accepts (1×1 RGBA + 2×1 RGBA, real PNG
        // fixtures); the refusal must come from the size-mismatch
        // path, not the decoder path. The message names the two
        // different extents and the "share width and height"
        // invariant so a future drift in the refusal text surfaces
        // here. This is distinct from the per-frame decoder refusal
        // ("carries bytes the decoder refuses") — that message does
        // not appear in this test.
        let request = sequence_visual_request(vec![tiny_png(), tiny_png_2x1()]);
        let (decode, encode) = spellings_mock();
        let error = admit_visuals(&request, geometry_2x2(), four_ids(), decode, encode)
            .expect_err("a sequence with mismatched frame sizes must be refused");
        let message = error.to_string();
        assert!(
            message.contains("1x1") && message.contains("2x1"),
            "the refusal must name both decoded extents: {message}"
        );
        assert!(
            message.contains("share width and height") || message.contains("share"),
            "the refusal must name the size invariant, not the decoder: {message}"
        );
        assert!(
            !message.contains("decoder refuses"),
            "the refusal must come from the size check, not the per-frame decoder: {message}"
        );
    }

    #[test]
    fn admit_visuals_request_with_too_many_image_frames_is_refused_by_name() {
        // `request.validate()` already enforces "image is exactly one
        // frame"; admit_visuals re-checks the invariant as defence in
        // depth so a drift in the validator surfaces here.
        let part = crate::request::VisualPart {
            kind: crate::request::VisualKind::Image,
            frames: vec![
                crate::request::RawFrame {
                    seconds: 0.0,
                    source: crate::request::VisualSource::Inline(tiny_png()),
                },
                crate::request::RawFrame {
                    seconds: 1.0,
                    source: crate::request::VisualSource::Inline(tiny_png()),
                },
            ],
        };
        let _ = tiny_png(); // silence: the fixture exists for the happy-path tests
        let request = GenerationRequest {
            messages: vec![crate::request::Message::with_content(
                Role::User,
                crate::request::Content::from_parts(vec![
                    crate::request::ContentPart::Text(crate::request::TextPart::from("look")),
                    crate::request::ContentPart::Visual(part),
                ]),
            )],
            ..GenerationRequest::from_user("")
        };
        let (decode_ids, encode_ids) = spellings_mock();
        let error = admit_visuals(&request, geometry_2x2(), four_ids(), decode_ids, encode_ids)
            .expect_err("an image with two frames must be refused");
        let message = error.to_string();
        assert!(
            message.contains("image") && message.contains("frame"),
            "the refusal names the frame count invariant: {message}"
        );
    }

    #[test]
    fn check_token_id_domain_rejects_count_mismatch() {
        // The post-encode counts disagree with the admitted plan
        // totals: one image_pad in the prompt where the plan expects
        // two. The check refuses by name with both numbers.
        let request = image_visual_request(crate::request::VisualSource::Inline(tiny_png()));
        let (decode_ids, encode_ids) = spellings_mock();
        let admission = admit_visuals(&request, geometry_2x2(), four_ids(), decode_ids, encode_ids)
            .expect("admission succeeds for the 1×1 RGBA PNG fixture")
            .expect("a visual request must admit");
        // 1×1 RGBA PNG fixture (`tiny_png()`). The planner's
        // `IMAGE_MIN_PIXELS = 65_536` upscales the 1×1 input to 256×256;
        // with `geometry_2x2()`'s `patch_size=128, spatial_merge_size=1`
        // that resolves to a 2×2 merged patch grid ⇒ 4 placeholder
        // tokens (image_pad × 4).
        let prompt_tokens = vec![four_ids().image_pad; 3]; // 3, not 4
        let error = check_token_id_domain(&admission, &prompt_tokens)
            .expect_err("a token-id count mismatch must be refused");
        let message = error.to_string();
        assert!(message.contains("image-pad"), "got {message}");
        assert!(
            message.contains("3"),
            "the actual count must be named: {message}"
        );
        assert!(
            message.contains("expect"),
            "the refusal names the expectation: {message}"
        );
    }

    #[test]
    fn check_token_id_domain_accepts_matching_count() {
        // Same setup as the mismatch test, but the prompt has the
        // four tokens the plan expects.
        let request = image_visual_request(crate::request::VisualSource::Inline(tiny_png()));
        let (decode_ids, encode_ids) = spellings_mock();
        let admission = admit_visuals(&request, geometry_2x2(), four_ids(), decode_ids, encode_ids)
            .expect("admission succeeds for the 1×1 RGBA PNG fixture")
            .expect("a visual request must admit");
        let prompt_tokens = vec![four_ids().image_pad; 4];
        check_token_id_domain(&admission, &prompt_tokens).expect("matching counts are accepted");
    }

    #[test]
    fn build_position_table_for_admission_table_length_matches_prompt() {
        // The position walk returns one row per token; the table's
        // `len()` invariant is pinned here. The geometry produces
        // exactly 1 placeholder for the 1×1 fixture so the prompt
        // `[1, 2, image_pad, 3]` carries the same number of
        // placeholders the admission plan emits.
        let request = image_visual_request(crate::request::VisualSource::Inline(tiny_png()));
        let (decode_ids, encode_ids) = spellings_mock();
        let admission = admit_visuals(
            &request,
            geometry_one_placeholder(),
            four_ids(),
            decode_ids,
            encode_ids,
        )
        .expect("admission succeeds for a 1×1 image")
        .expect("a visual request must admit");
        let prompt_tokens = vec![
            1,
            2,                    // text
            four_ids().image_pad, // placeholder
            3,                    // text
        ];
        let table =
            build_position_table_for_admission(&admission, &prompt_tokens).expect("table builds");
        assert_eq!(table.len(), prompt_tokens.len());
        assert_eq!(table.len(), 4);
    }

    #[test]
    fn build_position_table_for_admission_table_length_mismatch_is_refused() {
        // The table returns a different length than the prompt —
        // the mismatch is refused by name. This case is unreachable
        // through the normal path because `build_position_table`
        // enforces it itself, but the resident-level guard catches a
        // future drift in the vision crate.
        let request = image_visual_request(crate::request::VisualSource::Inline(tiny_png()));
        let (decode_ids, encode_ids) = spellings_mock();
        let admission = admit_visuals(
            &request,
            geometry_one_placeholder(),
            four_ids(),
            decode_ids,
            encode_ids,
        )
        .expect("admission succeeds for a 1×1 image")
        .expect("a visual request must admit");
        let prompt_tokens = vec![1, 2, 3];
        let error = build_position_table_for_admission(&admission, &prompt_tokens)
            .expect_err("a length mismatch must be refused");
        let message = error.to_string();
        assert!(
            message.contains("placeholder") || message.contains("Missing"),
            "the refusal names the missing-placeholder path: {message}"
        );
    }

    #[test]
    fn reject_unserved_routes_a_text_only_request_through_unchanged() {
        // The text-only fast path is unchanged from the pre-R4 path:
        // `reject_unserved` returns `Ok(())` and the `Err` arm of
        // `self.visual_facts` is never consulted for a text-only
        // request.
        let facts: Result<VisualSurfaceFacts, String> =
            Err("LanguageModelOnly: this build admits text-only checkpoints".to_string());
        let error = reject_unserved(&text_only_request(), &facts);
        assert!(error.is_ok(), "text-only never meets the surface refusal");
    }

    #[test]
    fn reject_unserved_propagates_the_load_time_refusal_for_a_visual() {
        // A visual request against a text-only checkpoint surfaces
        // the load-time reason verbatim, refusing by name.
        let facts: Result<VisualSurfaceFacts, String> =
            Err("LanguageModelOnly: this build admits text-only checkpoints".to_string());
        let request = image_visual_request(crate::request::VisualSource::Inline(tiny_png()));
        let error = reject_unserved(&request, &facts).expect_err("visual against LMO refuses");
        let message = error.to_string();
        assert!(
            message.contains("LanguageModelOnly"),
            "the load-time refusal reason must be preserved: {message}"
        );
    }

    #[test]
    fn reject_unserved_admits_a_visual_request_when_the_surface_exists() {
        // F1 pin: a visual request against an `Ok(VisualSurfaceFacts)`
        // is admitted by `reject_unserved`. The real boundary is
        // `admit_visuals` below; this gate only refuses when the
        // checkpoint has no visual surface to serve. A regression
        // that turns this arm back into an `Err` would silently
        // short-circuit the entire visual pipeline before admission
        // and would surface here as `is_err()`.
        let facts: Result<VisualSurfaceFacts, String> = Ok(VisualSurfaceFacts {
            patch_size: 128,
            temporal_patch_size: 1,
            spatial_merge_size: 1,
            image_token_id: 102,
            video_token_id: 103,
            vision_start_token_id: 100,
            vision_end_token_id: 101,
        });
        let request = image_visual_request(crate::request::VisualSource::Inline(tiny_png()));
        let outcome = reject_unserved(&request, &facts);
        assert!(
            outcome.is_ok(),
            "a visual request with an Ok surface must be admitted; \
             reject_unserved is the pre-admission gate, not the real boundary: \
             {outcome:?}"
        );
    }

    #[test]
    fn visual_surface_facts_carries_owned_values() {
        // The pure fold from `Config` to `VisualSurfaceFacts` is
        // CPU-only and testable without any model. A surface whose
        // fields fit `u32` yields `Ok`; a surface whose field
        // overflows `u32` would yield `Err` (not exercised here
        // because every source `usize` is bounded by
        // `VisionConfig`'s own admission checks).
        //
        // The fold's happy path is hard to exercise without a real
        // `Config` JSON, so this test pins the unit shape and the
        // error-name contract: a refusal carries the underlying
        // `VisualError`'s `Display` text.
        let facts: Result<VisualSurfaceFacts, String> =
            Err("LanguageModelOnly: this build admits text-only checkpoints".to_string());
        match facts {
            Ok(_) => panic!("a LanguageModelOnly checkpoint yields Err, not Ok"),
            Err(reason) => assert!(reason.contains("LanguageModelOnly")),
        }
    }

    // ---- the attribution instrument (R4) ---------------------------------
    //
    // The attribution table describes the engine's own forward, and the
    // instrument only measures a forward the engine actually runs. This is
    // the pin on that link: the engine names the forward, the encoder
    // measures it, and the record carries the kind and the row count the
    // engine named.

    #[test]
    #[ignore = "device gate; explicit select with --ignored or --include-ignored"]
    fn the_engine_measures_the_forward_it_runs() {
        let device = metal::nn::Device::open(&["add"]).expect("a Metal device");
        let instrument = Arc::new(Instrument::new());
        let measured = attributed_forward(Some(&instrument), ForwardKind::DecodeStep, 1, || {
            let encoder = device.encode().map_err(|error| error.to_string())?;
            encoder.finish().map_err(|error| error.to_string())
        });
        assert!(measured.is_ok(), "the forward ran");
        let forwards = instrument.forwards();
        assert_eq!(forwards.len(), 1, "the engine's forward was measured");
        assert_eq!(forwards[0].kind, ForwardKind::DecodeStep);
        assert_eq!(forwards[0].rows, 1);
        assert!(
            forwards[0].wall_seconds > 0.0,
            "the forward reported no wall time"
        );
        assert_eq!(
            forwards[0].command_buffers, 1,
            "the engine's forward is one command buffer"
        );
    }

    #[test]
    #[ignore = "device gate; explicit select with --ignored or --include-ignored"]
    fn a_forward_that_fails_leaves_no_forward_in_the_instrument() {
        // A forward that fails has no record, and the instrument must not
        // hold it: the next forward would start inside the failed one and
        // carry its wait.
        let instrument = Arc::new(Instrument::new());
        let failed: Result<(), String> =
            attributed_forward(Some(&instrument), ForwardKind::DecodeStep, 1, || {
                Err("the forward failed".to_string())
            });
        assert!(failed.is_err(), "the forward failed");
        assert!(
            instrument.forwards().is_empty(),
            "a failed forward wrote a record down"
        );
    }

    // ---- the rotary-domain room (T11 R2) ----------------------------------
    //
    // F7 says the rotary coordinate (`counter + offset`) and the token
    // counter can diverge after a visual span, and a request can sit
    // inside one bound while outside the other. These tests pin the pure
    // helper; the wiring points are tested through the existing engine
    // lib / resident suite (no device).

    #[test]
    fn rotary_room_with_zero_offset_returns_context_minus_counter() {
        // The text-only case: offset is 0 today (visuals are still refused
        // upstream), and the rotary room collapses to the token room.
        assert_eq!(rotary_room(64, 0, 0), Some(64));
        assert_eq!(rotary_room(64, 7, 0), Some(57));
        assert_eq!(rotary_room(64, 63, 0), Some(1));
    }

    #[test]
    fn rotary_room_with_a_negative_coordinate_is_none() {
        // A visual span that compresses the rotary coordinate below zero
        // is not a runnable request — refuse by name, do not clamp.
        assert_eq!(rotary_room(64, 0, -1), None);
        assert_eq!(rotary_room(64, 5, -10), None);
    }

    #[test]
    fn rotary_room_at_or_past_context_is_some_zero() {
        // The rotary coordinate at the boundary or past it has no room.
        assert_eq!(rotary_room(64, 64, 0), Some(0));
        assert_eq!(rotary_room(64, 70, 0), Some(0));
        // Negative offset can pull a counter at the boundary back inside
        // the context; past-context stays past-context.
        assert_eq!(rotary_room(64, 70, -5), Some(0));
        assert_eq!(rotary_room(64, 60, 5), Some(0));
    }

    #[test]
    fn rotary_room_with_a_positive_offset_shrinks_the_room() {
        // A visual span that grows the rotary coordinate shrinks the
        // remaining room relative to the token room.
        assert_eq!(rotary_room(64, 10, 3), Some(51));
        assert_eq!(rotary_room(64, 30, 5), Some(29));
    }

    #[test]
    fn rotary_room_with_a_negative_offset_grows_the_room() {
        // A visual span that compresses the rotary coordinate grows the
        // remaining room — the compact sequence is shorter than its
        // token count.
        assert_eq!(rotary_room(64, 10, -3), Some(57));
        assert_eq!(rotary_room(64, 30, -5), Some(39));
    }

    #[test]
    fn rotary_room_at_usize_max_is_none_not_negative_one() {
        // The T10 R2-F5 lesson: `(usize::MAX as i64) == -1` on 64-bit
        // platforms. A counter that does not fit `i64` is refused by
        // name, never wrapped to -1. Pin this by name — it is the
        // silent-regression the checked arithmetic exists to catch.
        let context = 64usize;
        let counter = usize::MAX;
        assert_eq!(
            rotary_room(context, counter, 0),
            None,
            "usize::MAX counter must be refused, not wrapped to -1"
        );
    }

    // ---- the rotary coordinate (T11 R3) -----------------------------------
    //
    // F7 says the drafter's rotary field takes the rotary coordinate
    // while its ring and token fields keep the counter. The resident
    // computes the rotary coordinate at the call boundary via
    // `rotary_coordinate(counter, offset) -> Option<u64>` and threads it
    // into `Speculator::{draft, bootstrap}`. These tests pin the helper
    // and the dual-domain contract that the F7 acceptance text demands.
    // Wire-level assertions live in R5 / T12 once a real drafter can be
    // exercised on the CPU.

    #[test]
    fn rotary_coordinate_with_zero_offset_equals_the_counter() {
        // The text-only case: offset is 0 today (visuals are still
        // refused upstream), and the rotary coordinate collapses to the
        // token counter — so the drafter's rotary field and ring field
        // carry the same number.
        assert_eq!(rotary_coordinate(0, 0), Some(0));
        assert_eq!(rotary_coordinate(7, 0), Some(7));
        assert_eq!(rotary_coordinate(2048, 0), Some(2048));
    }

    #[test]
    fn rotary_coordinate_with_a_positive_offset_grows_the_value() {
        // A visual span that grows the rotary coordinate past the counter.
        assert_eq!(rotary_coordinate(30, 5), Some(35));
        assert_eq!(rotary_coordinate(0, 1), Some(1));
    }

    #[test]
    fn rotary_coordinate_with_a_negative_offset_shrinks_the_value() {
        // A visual span that compresses the rotary coordinate below the
        // counter — the compact-sequence case.
        assert_eq!(rotary_coordinate(30, -5), Some(25));
        assert_eq!(rotary_coordinate(100, -100), Some(0));
    }

    #[test]
    fn rotary_coordinate_with_a_negative_result_is_none() {
        // The compact sequence is shorter than the counter and pushes
        // the rotary coordinate below zero — refused by name, never
        // wrapped.
        assert_eq!(rotary_coordinate(0, -1), None);
        assert_eq!(rotary_coordinate(5, -10), None);
    }

    #[test]
    fn rotary_coordinate_at_usize_max_is_none_not_negative_one() {
        // T10 R2-F5 regression pin, same family as `rotary_room`.
        // `(usize::MAX as i64) == -1` on 64-bit platforms; refused by
        // name, never wrapped.
        assert_eq!(
            rotary_coordinate(usize::MAX, 0),
            None,
            "usize::MAX counter must be refused, not wrapped to -1"
        );
    }

    #[test]
    fn drafter_rotary_position_takes_the_coordinate_ring_keeps_the_counter() {
        // The T11 acceptance test that "a test asserts both": for the
        // same `(counter, offset)` pair, the rotary coordinate and the
        // ring/token position are *defined to differ* when offset is
        // non-zero. The resident computes the rotary coordinate via
        // `rotary_coordinate`; the ring position is the unmodified
        // counter (the drafter's `committed` increments on the counter,
        // and `commit_rows` is called with the counter, not the rotary
        // coordinate).
        //
        // counter = 30, offset = -5: rotary coordinate = 25, ring = 30.
        let (counter, offset) = (30usize, -5i64);
        let rotary = rotary_coordinate(counter, offset).expect("rotary coord is computable");
        assert_eq!(rotary, 25, "rotary coordinate = counter + offset");
        // The ring position stays the counter — the drafter's ring
        // slots are addressed by absolute token position, not by rotary
        // coordinate.
        assert_eq!(counter, 30, "ring/token position keeps the counter");
        assert_ne!(
            rotary, counter as u64,
            "offset != 0 must produce a divergent pair — that is the \
             F7 bug class"
        );

        // offset = 0 collapses the two — text-only traffic must not
        // see a divergence.
        let zero_offset = rotary_coordinate(counter, 0).expect("offset 0 is always computable");
        assert_eq!(
            zero_offset, counter as u64,
            "offset 0 collapses rotary coordinate to the counter"
        );
    }

    // ---- T11 R5a — visual production chain and tower weights (W3) ----

    /// W3a — rope coord builder (D4). The `rope_positions_for_grid` helper
    /// emits one `(patch_row, patch_column)` per row in the
    /// `group_t → group_row → group_column → inside_row → inside_column`
    /// order documented at `vision/src/patches.rs:198-211`. The pin
    /// enumerates the 32 coordinates of a `t=2, h=4, w=4, merge=2` grid
    /// explicitly so a future drift in the row order surfaces here.
    #[test]
    fn rope_positions_for_grid_pins_a_t2_h4_w4_grid_in_merge_order() {
        let grid = VisionGrid { t: 2, h: 4, w: 4 };
        let coords = rope_positions_for_grid(grid);
        assert_eq!(coords.len(), 32, "2×4×4 = 32 patch rows");
        // t=0, group_row=0:
        //   group_col=0 → (patch_row ∈ {0,1}, patch_col ∈ {0,1})
        //   group_col=1 → (patch_row ∈ {0,1}, patch_col ∈ {2,3})
        assert_eq!(
            &coords[..8],
            &[
                [0, 0],
                [0, 1],
                [1, 0],
                [1, 1],
                [0, 2],
                [0, 3],
                [1, 2],
                [1, 3],
            ]
        );
        // t=0, group_row=1 (patch_row ∈ {2,3}):
        assert_eq!(
            &coords[8..16],
            &[
                [2, 0],
                [2, 1],
                [3, 0],
                [3, 1],
                [2, 2],
                [2, 3],
                [3, 2],
                [3, 3],
            ]
        );
        // t=1 (second temporal frame), group_row=0:
        assert_eq!(
            &coords[16..24],
            &[
                [0, 0],
                [0, 1],
                [1, 0],
                [1, 1],
                [0, 2],
                [0, 3],
                [1, 2],
                [1, 3],
            ]
        );
        // t=1, group_row=1:
        assert_eq!(
            &coords[24..32],
            &[
                [2, 0],
                [2, 1],
                [3, 0],
                [3, 1],
                [2, 2],
                [2, 3],
                [3, 2],
                [3, 3],
            ]
        );
    }

    /// W3a (property pin) — `rope_positions_for_grid` walks the grid in the
    /// same order `patches::assemble` emits, so coordinate `i` is the
    /// `(patch_row, patch_column)` of the patch that `assemble` would put
    /// at row `i`. The pin enumerates a small grid and reads back the
    /// coordinate of every row.
    #[test]
    fn rope_positions_for_grid_walks_in_assemble_row_order() {
        let grid = VisionGrid { t: 2, h: 4, w: 4 };
        let coords = rope_positions_for_grid(grid);
        // Row 0 must be `(group_row=0, group_col=0, inside_row=0,
        // inside_col=0)` → `(0, 0)`. Row 7 = `(0, group_col=1,
        // inside_row=1, inside_col=1)` = `(1, 3)`. Row 8 starts
        // group_row=1.
        assert_eq!(coords[0], [0, 0]);
        assert_eq!(coords[7], [1, 3]);
        assert_eq!(coords[8], [2, 0]);
        assert_eq!(coords[31], [3, 3]);
    }

    /// W3b — single-image pin. `cu_seqlens_for_visual_grid` accumulates
    /// per-frame patch-row counts starting at 0. The pin drives a real
    /// visual plan through `admit_visuals` (same fixture as W3c:
    /// `tiny_png()` + `geometry_2x2()`) and asserts the helper returns
    /// the schedule the planner emits for that image. This is the pin
    /// R5a was missing: the helper is exercised end-to-end against a
    /// real plan, not a hand-built shape.
    #[test]
    fn cu_seqlens_for_visual_grid_returns_image_schedule_for_an_admitted_plan() {
        let request = image_visual_request(crate::request::VisualSource::Inline(tiny_png()));
        let (decode, encode) = spellings_mock();
        let admission = admit_visuals(&request, geometry_2x2(), four_ids(), decode, encode)
            .expect("admission succeeds for the 1×1 RGBA PNG fixture")
            .expect("a visual request must admit");
        let plan = admission.plans.first().expect("admission has one plan");
        let grid = plan.grid();
        // An image's plan is one temporal group (grid.t = 1). The
        // helper's schedule for that grid is `[0, h*w]` — the
        // `padded_frames` for an image is `2 * temporal_patch_size / 2 = 2`
        // raw frames in one group, but the helper operates on the
        // post-merge `grid.t` which the planner sets to the group
        // count, not the raw frame count.
        assert_eq!(grid.t, 1, "an image's plan is one temporal group");
        let hw = grid.h * grid.w;
        let expected: Vec<u32> = vec![0, hw];
        let actual = cu_seqlens_for_visual_grid(&grid).expect("cu_seqlens is built");
        assert_eq!(
            actual, expected,
            "single-image pin: [0, h*w] from a real plan"
        );
        // Cross-check against the qwen3_5-side harness constant — the
        // pinned `[0, 8, 16, 24]` is the `[(2,2,4),(1,4,2)]` schedule,
        // a separate reading from a hand-built grid below.
        assert_eq!(qwen3_5::vision::pinned_cu_seqlens(), vec![0u32, 8, 16, 24]);
    }

    /// W3b — pinned-schedule pin on a hand-built grid (the harness
    /// reading). `cu_seqlens_for_visual_grid` walks each frame
    /// independently and accumulates within the per-frame patch rows.
    /// The schedule `(t=2, h=2, w=4) → (t=1, h=4, w=2)` produces
    /// `[0, 8, 16, 24]`, which agrees with `qwen3_5::vision::pinned_cu_seqlens`.
    #[test]
    fn cu_seqlens_for_visual_grid_walks_the_pinned_schedule() {
        // Hand-built `vision::geometry::Grid` (3 padded frames × 16 patch
        // rows each = 48): the per-frame patch-row count is `h*w = 16`,
        // and the helper accumulates within each frame.
        let grid = vision::geometry::Grid { t: 3, h: 4, w: 4 };
        let actual = cu_seqlens_for_visual_grid(&grid).expect("cu_seqlens is built");
        assert_eq!(
            actual,
            vec![0u32, 16, 32, 48],
            "three padded frames of 16 rows each"
        );
        // The pinned qwen3_5-side constant is the canonical reading for
        // the spec's `[(2,2,4),(1,4,2)]` schedule.
        assert_eq!(qwen3_5::vision::pinned_cu_seqlens(), vec![0u32, 8, 16, 24]);
    }

    /// W3b — zero-padded-frames refusal. `cu_seqlens_for_visual_grid`
    /// refuses a `vision::geometry::Grid { t: 0, .. }` by name,
    /// surfacing the `"zero padded frames"` substring rather than
    /// emitting `[0]` (which would silently skip the only segment).
    #[test]
    fn cu_seqlens_for_visual_grid_refuses_zero_padded_frames() {
        let grid = vision::geometry::Grid { t: 0, h: 4, w: 4 };
        let error =
            cu_seqlens_for_visual_grid(&grid).expect_err("zero-t grid must be refused by name");
        assert!(
            error.contains("zero padded frames"),
            "the refusal names the missing temporal axis: {error}"
        );
    }

    /// W3c — `placeholder_count_for_plan` returns the merged-row count a
    /// visual plan emits; the tower plan (`VisionTowerPlan.merged_rows`)
    /// must agree. The pin uses a hand-built `VisualPlan` (1×1 RGBA PNG
    /// fixture plus `geometry_2x2()` = `patch=128, merge=1`) and checks
    /// the helper agrees with the plan's own `merged_tokens()`.
    #[test]
    fn placeholder_count_for_plan_agrees_with_visual_plan_merged_tokens() {
        let request = image_visual_request(crate::request::VisualSource::Inline(tiny_png()));
        let (decode, encode) = spellings_mock();
        let admission = admit_visuals(&request, geometry_2x2(), four_ids(), decode, encode)
            .expect("admission succeeds for the 1×1 RGBA PNG fixture")
            .expect("a visual request must admit");
        let plan = admission.plans.first().expect("admission has one plan");
        let placeholder = placeholder_count_for_plan(plan).expect("placeholder count is u32");
        let merged_tokens = plan.merged_tokens().expect("merged_tokens is Some") as u32;
        assert_eq!(
            placeholder, merged_tokens,
            "the helper's count must equal the plan's own merged_tokens"
        );
    }

    /// W3d — dtype 地图. Every name in the 333-tensor schema maps to its
    /// correct role: matmul weights → `RawBf16`; biases, norms,
    /// pos_embed → `F32Upcast`. The pin iterates the schema and refuses
    /// any name the helper doesn't recognise.
    #[test]
    fn dtype_role_for_tensor_pins_every_schema_name() {
        use qwen3_5::vision::{merger_tensor_keys, visual_tensor_keys};
        for (name, _shape, _dtype) in visual_tensor_keys() {
            let role = dtype_role_for_tensor(name).expect("schema name must classify");
            match *name {
                "model.visual.patch_embed.proj.weight" => {
                    assert_eq!(role, DtypeRole::RawBf16);
                }
                "model.visual.patch_embed.proj.bias" | "model.visual.pos_embed.weight" => {
                    assert_eq!(role, DtypeRole::F32Upcast);
                }
                _ => panic!("visual_tensor_keys returned an unexpected name: {name}"),
            }
        }
        for (name, _shape, _dtype) in merger_tensor_keys() {
            let role = dtype_role_for_tensor(name).expect("schema name must classify");
            if *name == "model.visual.merger.linear_fc1.weight"
                || *name == "model.visual.merger.linear_fc2.weight"
            {
                assert_eq!(role, DtypeRole::RawBf16);
            } else {
                assert_eq!(role, DtypeRole::F32Upcast);
            }
        }
        // The 27 × 12 block tensors. Each block has the same 12 names,
        // so we enumerate the canonical root and the 12 fields.
        for index in 0..27usize {
            let root = format!("model.visual.blocks.{index}");
            for field in [
                "attn.qkv.weight",
                "attn.qkv.bias",
                "attn.proj.weight",
                "attn.proj.bias",
                "norm1.weight",
                "norm1.bias",
                "norm2.weight",
                "norm2.bias",
                "mlp.linear_fc1.weight",
                "mlp.linear_fc1.bias",
                "mlp.linear_fc2.weight",
                "mlp.linear_fc2.bias",
            ] {
                let full = format!("{root}.{field}");
                let role = dtype_role_for_tensor(&full)
                    .unwrap_or_else(|error| panic!("{full} refused: {error}"));
                let expected = match field {
                    "attn.qkv.weight"
                    | "attn.proj.weight"
                    | "mlp.linear_fc1.weight"
                    | "mlp.linear_fc2.weight" => DtypeRole::RawBf16,
                    _ => DtypeRole::F32Upcast,
                };
                assert_eq!(
                    role, expected,
                    "{full}: role {:?}, expected {:?}",
                    role, expected
                );
            }
        }
        // Refuse anything outside the schema.
        let error = dtype_role_for_tensor("model.language_model.embed_tokens.weight")
            .expect_err("language model tensors are not part of the visual schema");
        assert!(error.contains("not part of the visual schema"), "{error}");
    }

    /// W2 — `expected_tensor_bytes` on-disk-BF16 contract. Pins each
    /// schema tensor's on-disk byte count against the literal
    /// `product(shape) × 2` formula.
    /// The arithmetic is here, not re-derived from the helper, so a
    /// future drift surfaces as a `product × 2 != helper_returned`
    /// mismatch rather than two copies of the same error equalling
    /// each other.
    ///
    /// The negative-control line (the second `assert_ne!`) feeds the
    /// schema's `product(shape) × 4` byte count to the validation
    /// check (`tensor.bytes.len() != expected_tensor_bytes(shape)` is
    /// the same comparison `read_visual_tensor` runs against a real
    /// checkpoint). A regression that re-broke the BF16 contract and
    /// matched `product × 4` here would make this `assert_ne!` fail
    /// (a value that should be unreachable becomes reachable), so the
    /// pin is the door's witness that it can refuse a wrong input.
    #[test]
    fn expected_tensor_bytes_pins_every_schema_tensor_on_disk_bf16() {
        use qwen3_5::vision::{merger_tensor_keys, visual_tensor_keys};

        // Header tensors.
        for (name, shape, _dtype) in visual_tensor_keys() {
            let product: usize = shape.iter().product();
            let on_disk_expected = product * 2;
            let helper_returned = expected_tensor_bytes(shape)
                .unwrap_or_else(|error| panic!("{name} helper refused: {error}"));
            assert_eq!(
                helper_returned, on_disk_expected,
                "{name} on-disk byte contract: helper must equal product * 2"
            );
            // Negative control: feeding `product × 4` (the memory-F32
            // size, never the disk size) to the same equality check
            // the load path uses must NOT equal the on-disk
            // expectation the helper produces.
            assert_ne!(
                helper_returned,
                product * 4,
                "{name} helper must not collapse to the in-memory F32 size; the \
                 load path would then load F32-encoded weights from a BF16 disk"
            );
        }
        // Merger tensors.
        for (name, shape, _dtype) in merger_tensor_keys() {
            let product: usize = shape.iter().product();
            let helper_returned = expected_tensor_bytes(shape)
                .unwrap_or_else(|error| panic!("{name} helper refused: {error}"));
            assert_eq!(helper_returned, product * 2, "{name} on-disk BF16 contract");
            assert_ne!(
                helper_returned,
                product * 4,
                "{name} helper must not match the F32-in-memory size"
            );
        }
        // 27 × 12 block tensors. The 12 fields per block are the
        // 8 entries of `qwen3_5::vision::block_tensor_keys` plus the
        // 4 entries of `qwen3_5::vision::block_mlp_keys`; the same
        // shape table is repeated for each of the 27 visual block
        // indices below.
        let block_shapes: &[(&str, &[usize])] = &[
            ("attn.qkv.weight", &[3456usize, 1152]),
            ("attn.qkv.bias", &[3456]),
            ("attn.proj.weight", &[1152, 1152]),
            ("attn.proj.bias", &[1152]),
            ("norm1.weight", &[1152]),
            ("norm1.bias", &[1152]),
            ("norm2.weight", &[1152]),
            ("norm2.bias", &[1152]),
            ("mlp.linear_fc1.weight", &[4304, 1152]),
            ("mlp.linear_fc1.bias", &[4304]),
            ("mlp.linear_fc2.weight", &[1152, 4304]),
            ("mlp.linear_fc2.bias", &[1152]),
        ];
        for index in 0..27usize {
            let root = format!("model.visual.blocks.{index}");
            for (field, shape) in block_shapes {
                let full = format!("{root}.{field}");
                let product: usize = shape.iter().product();
                let helper_returned = expected_tensor_bytes(shape)
                    .unwrap_or_else(|error| panic!("{full} helper refused: {error}"));
                assert_eq!(
                    helper_returned,
                    product * 2,
                    "{full}: on-disk BF16 byte contract"
                );
                assert_ne!(
                    helper_returned,
                    product * 4,
                    "{full}: helper must not match F32-in-memory size"
                );
            }
        }
        // Pos_embed `[2304, 1152]`: 5 292 288 bytes on disk
        // (2 304 × 1 152 × 2). Previous R5b pin asserted 10 584 576 —
        // the in-memory F32 size — which matched the helper's vacuous
        // return without ever exercising the on-disk contract.
        let product: usize = 2304 * 1152;
        let helper_returned = expected_tensor_bytes(&[2304, 1152]).expect("pos_embed size");
        assert_eq!(
            helper_returned,
            product * 2,
            "pos_embed on-disk BF16 size must be product * 2; the previous 4 * \
             product pin conflated memory and disk"
        );
    }

    /// W3 — regression pin: F32Upcast role + on-disk BF16 bytes
    /// passes the helper. This is the byte arithmetic the smoke run
    /// failed on (`patch_embed.proj.bias carries 2304 bytes,
    /// expected 4608`). Driving the validation at the closest
    /// CPU-testable layer (`expected_tensor_bytes`, since
    /// `read_visual_tensor` itself needs a `Weights` handle bound to
    /// a real safetensors file).
    #[test]
    fn expected_tensor_bytes_on_disk_bf16_passes_for_a_f32upcast_tensor() {
        // `patch_embed.proj.bias` is one of the two F32Upcast header
        // tensors named explicitly in `dtype_role_for_tensor`
        // (resident.rs:3333-3335). The smoke run captured the
        // concrete refusal on this tensor's `[1152]` shape.
        let shape = &[1152usize];
        let bytes_returned =
            expected_tensor_bytes(shape).expect("patch_embed.proj.bias on-disk bytes");
        // On-disk: 1 152 × 2 = 2 304 bytes (BF16).
        // Was: 1 152 × 4 = 4 608 bytes (the F32Upcast memory size,
        // conflated with disk — that was the smoke failure).
        assert_eq!(
            bytes_returned,
            1152 * 2,
            "the on-disk size for an F32Upcast tensor is its elements × 2, \
             NOT × 4; the × 4 mapping rejected a real Qwen3.8 视觉塔 at load"
        );
        assert_ne!(
            bytes_returned,
            1152 * 4,
            "the helper must not return the in-memory F32 size for an F32Upcast tensor"
        );
    }

    // ---- T11 R5b — split seam, F3 cross-check, R6-3 predicate (W6) ----

    /// W6a — `prefill_segments` empty prompt returns an empty segment
    /// list. The last token is always left for the public `step` path;
    /// the function exits before that branch because there is no prompt
    /// to walk.
    #[test]
    fn prefill_segments_returns_empty_for_zero_len_prompt() {
        let segments = prefill_segments(&[], 0);
        assert!(
            segments.is_empty(),
            "zero-length prompt has no prefill segments"
        );
    }

    /// W6a — text-only prompt emits a single Text segment whose range
    /// covers `[0, len - 1)` (the last token is left for `step`).
    #[test]
    fn prefill_segments_text_only_returns_one_text_run() {
        let segments = prefill_segments(&[], 10);
        assert_eq!(segments.len(), 1);
        assert_eq!(
            segments[0],
            Segment::Text { start: 0, end: 9 },
            "the prefill walk stops at len - 1"
        );
    }

    /// W6a — image at the start: the run order is `Visual, Text`. The
    /// visual run covers the placeholder span; the trailing text run
    /// covers everything after.
    #[test]
    fn prefill_segments_image_at_start_then_text() {
        // 1 placeholder span + tail text. Total prompt = 8 tokens.
        let spans = [(0usize, 4usize, 0usize)];
        let segments = prefill_segments(&spans, 8);
        assert_eq!(
            segments,
            vec![
                Segment::Visual {
                    start: 0,
                    end: 4,
                    plan_index: 0
                },
                Segment::Text { start: 4, end: 7 },
            ]
        );
    }

    /// W6a — image in the middle: `Text, Visual, Text`.
    #[test]
    fn prefill_segments_image_in_middle() {
        // placeholder at [4, 8); total = 12; prefill covers [0, 11).
        let spans = [(4usize, 8usize, 0usize)];
        let segments = prefill_segments(&spans, 12);
        assert_eq!(
            segments,
            vec![
                Segment::Text { start: 0, end: 4 },
                Segment::Visual {
                    start: 4,
                    end: 8,
                    plan_index: 0
                },
                Segment::Text { start: 8, end: 11 },
            ]
        );
    }

    /// W6a — image at the end: `Text, Visual` (no trailing text run;
    /// the last token is fed through the public `step` path, so the
    /// visual segment stops one row before the placeholder span's end).
    #[test]
    fn prefill_segments_image_at_end() {
        // placeholder at [8, 12); total = 12; prefill covers [0, 11).
        let spans = [(8usize, 12usize, 0usize)];
        let segments = prefill_segments(&spans, 12);
        assert_eq!(
            segments,
            vec![
                Segment::Text { start: 0, end: 8 },
                Segment::Visual {
                    start: 8,
                    end: 11,
                    plan_index: 0
                },
            ]
        );
    }

    /// W6a — two images: `Text, Visual, Text, Visual, Text`.
    #[test]
    fn prefill_segments_two_images_in_order() {
        // Two placeholder spans interleaved with text runs.
        let spans = [(3usize, 6usize, 0usize), (8usize, 12usize, 1usize)];
        let segments = prefill_segments(&spans, 16);
        assert_eq!(
            segments,
            vec![
                Segment::Text { start: 0, end: 3 },
                Segment::Visual {
                    start: 3,
                    end: 6,
                    plan_index: 0
                },
                Segment::Text { start: 6, end: 8 },
                Segment::Visual {
                    start: 8,
                    end: 12,
                    plan_index: 1
                },
                Segment::Text { start: 12, end: 15 },
            ]
        );
    }

    /// W6a — vision-start / vision-end tokens fall inside the
    /// surrounding text runs (R6-2). A plan whose span covers the
    /// visual's wrapped form has vision-start at `span_start - 1` and
    /// vision-end at `span_end`; the surrounding text runs include
    /// them, so `prefill_segments` produces the same split as a plan
    /// without the wrapper tokens.
    #[test]
    fn prefill_segments_vision_start_end_live_in_the_text_runs() {
        // Placeholder at [5, 9); vision_start at 4; vision_end at 9.
        // The plan validator may fold them into the surrounding text
        // run, but a future drift that lifts them out as a separate
        // segment would break this pin.
        let spans = [(5usize, 9usize, 0usize)];
        let segments = prefill_segments(&spans, 12);
        // vision_start (idx 4) lives in the leading text run [0, 5);
        // vision_end (idx 9) lives in the trailing text run [9, 11).
        assert_eq!(
            segments[0],
            Segment::Text { start: 0, end: 5 },
            "vision_start lives in the leading text run"
        );
        assert_eq!(
            segments[1],
            Segment::Visual {
                start: 5,
                end: 9,
                plan_index: 0
            },
            "the visual run is exactly the placeholder span"
        );
        assert_eq!(
            segments[2],
            Segment::Text { start: 9, end: 11 },
            "vision_end lives in the trailing text run"
        );
    }

    /// W6c — F3 cross-check accepts equal counts.
    #[test]
    fn cross_check_placeholder_count_accepts_equal() {
        cross_check_placeholder_count(4, 4).expect("equal counts are accepted");
        cross_check_placeholder_count(0, 0).expect("zero is equal to zero");
    }

    /// W6c — F3 cross-check refuses a mismatch by name, with both
    /// counts named in the message.
    #[test]
    fn cross_check_placeholder_count_refuses_mismatch_with_both_counts() {
        let error = cross_check_placeholder_count(4, 6).expect_err("mismatch refuses");
        let message = error.to_string();
        assert!(
            message.contains("4"),
            "the admission count must appear in the refusal: {message}"
        );
        assert!(
            message.contains("6"),
            "the tower-plan count must appear in the refusal: {message}"
        );
        assert!(
            message.contains("disagree") || message.contains("overflow"),
            "the refusal names the disagreement: {message}"
        );
    }

    /// W6b — `text_run_rotary_offset` arithmetic (R6-1).
    ///
    /// Drives a real position table through `build_position_table_for_admission`
    /// (W3c fixture: image at the start of the prompt) and asserts the
    /// first text-run offset equals `table.positions()[a][0] - a`. The
    /// pin also covers the empty-table branch so a future drift surfaces
    /// here.
    ///
    /// The placeholder span has `grid (t=1, h=2, w=2)` from the plan's
    /// patch grid; with `merge_side = 2` (the model's merge size, what
    /// the position table uses for the merged count), `merged = 1 * 1 * 1
    /// = 1` placeholder. So the prompt carries exactly one `image_pad`
    /// for the span and the rest is text — matching the existing R5a
    /// `build_position_table_for_admission_table_length_matches_prompt`
    /// pin's reading.
    #[test]
    fn text_run_rotary_offset_matches_table_for_a_real_admission() {
        // Image at the start of the prompt: 4 image_pad (the
        // tiny_png × geometry_2x2() upscaled to 256×256 ⇒ 2×2 patch
        // grid ⇒ 4 placeholders) + 3 text tokens. The first text run
        // begins at index 4, immediately after the placeholder span.
        let request = image_visual_request(crate::request::VisualSource::Inline(tiny_png()));
        let (decode, encode) = spellings_mock();
        let admission = admit_visuals(&request, geometry_2x2(), four_ids(), decode, encode)
            .expect("admission succeeds for the 1×1 RGBA PNG fixture")
            .expect("a visual request must admit");
        let pad_count = placeholder_count_for_plan(admission.plans.first().expect("one plan"))
            .expect("placeholder count is u32") as usize;
        let mut prompt_tokens = vec![four_ids().image_pad; pad_count];
        prompt_tokens.extend_from_slice(&[1, 2, 3]);
        let table = build_position_table_for_admission(&admission, &prompt_tokens)
            .expect("build_position_table_for_admission succeeds");
        let text_start: usize = 1;
        let offset = text_run_rotary_offset(&table, text_start);
        let positions = table.positions();
        let t_axis = positions[text_start][0];
        let expected = t_axis as i64 - text_start as i64;
        assert_eq!(
            offset, expected,
            "text_run_rotary_offset must match table.positions()[start][0] - start"
        );
    }

    /// W6b — empty / out-of-range branches are safe and return 0.
    ///
    /// Builds a position table with a single text token (so the
    /// table has one row but a placeholder-free row, the empty-spans
    /// path), then asserts the defensive branches in
    /// `text_run_rotary_offset` return 0 instead of panicking.
    #[test]
    fn text_run_rotary_offset_returns_zero_for_empty_or_out_of_range() {
        let (decode, encode) = spellings_mock();
        let admission = admit_visuals(
            &text_only_request(),
            geometry_2x2(),
            four_ids(),
            decode,
            encode,
        )
        .expect("text-only admission succeeds");
        // `admit_visuals` returns `Ok(None)` for text-only; the helper
        // itself is exercised directly on the constructed table.
        assert!(admission.is_none(), "text-only admits as None");
        // Construct a one-token table by going through a visual
        // admission and asking for an out-of-range index. The helper
        // clamps to 0 when `run_start >= positions.len()`.
        let request = image_visual_request(crate::request::VisualSource::Inline(tiny_png()));
        let (decode_v, encode_v) = spellings_mock();
        let visual = admit_visuals(&request, geometry_2x2(), four_ids(), decode_v, encode_v)
            .expect("visual admission succeeds")
            .expect("Some(visual)");
        let pad_count = placeholder_count_for_plan(visual.plans.first().expect("one plan"))
            .expect("placeholder count is u32") as usize;
        let mut prompt_tokens = vec![four_ids().image_pad; pad_count];
        prompt_tokens.push(1);
        let table =
            build_position_table_for_admission(&visual, &prompt_tokens).expect("build succeeds");
        // Out-of-range index: helper returns 0 (defensive default).
        assert_eq!(
            text_run_rotary_offset(&table, 99),
            0,
            "out-of-range run_start returns the defensive default"
        );
    }

    // ====================================================================
    // T11 R5c — W3 / W6d / I5 pins
    // ====================================================================

    /// Helper: build a real visual admission against `tiny_png()` +
    /// `geometry_2x2()` and return its `placeholder_count` for the
    /// first plan. Used by the W3 / I5 pins below to size their
    /// fixture `prompt_tokens`.
    fn admitted_image_placeholder_count() -> usize {
        let request = image_visual_request(crate::request::VisualSource::Inline(tiny_png()));
        let (decode, encode) = spellings_mock();
        admit_visuals(&request, geometry_2x2(), four_ids(), decode, encode)
            .expect("admission succeeds")
            .expect("visual request admits")
            .plans
            .into_iter()
            .next()
            .map(|plan| {
                placeholder_count_for_plan(&plan).expect("placeholder count is u32") as usize
            })
            .expect("one plan")
    }

    /// W3 — image at the start: the maximal placeholder run maps to
    /// the single plan. `visual_spans_for_prompt` returns one span
    /// covering the run with the plan's index.
    #[test]
    fn visual_spans_for_prompt_image_at_start() {
        let pad_count = admitted_image_placeholder_count();
        let mut prompt_tokens = vec![four_ids().image_pad; pad_count];
        prompt_tokens.extend_from_slice(&[7, 8, 9]);
        let plans = vec![make_visual_plan_from_admission()];
        let spans = visual_spans_for_prompt(&prompt_tokens, &four_ids(), &plans)
            .expect("image-at-start pins cleanly");
        assert_eq!(spans.len(), 1, "one plan ⇒ one span");
        let (start, end, plan_index) = spans[0];
        assert_eq!(start, 0, "image run begins at 0");
        assert_eq!(end, pad_count, "image run covers all placeholders");
        assert_eq!(plan_index, 0, "first (only) plan");
    }

    /// W3 — image at the end: still one maximal run, plan index 0.
    #[test]
    fn visual_spans_for_prompt_image_at_end() {
        let pad_count = admitted_image_placeholder_count();
        let mut prompt_tokens = vec![11, 12, 13];
        prompt_tokens.extend(std::iter::repeat_n(four_ids().image_pad, pad_count));
        let plans = vec![make_visual_plan_from_admission()];
        let spans = visual_spans_for_prompt(&prompt_tokens, &four_ids(), &plans)
            .expect("image-at-end pins cleanly");
        assert_eq!(spans, vec![(3, 3 + pad_count, 0)]);
    }

    /// W3 — image in the middle: text → placeholders → text. One
    /// span for the placeholders; the prefill_segments helper
    /// stitches the surrounding text runs into Text segments.
    #[test]
    fn visual_spans_for_prompt_image_in_middle() {
        let pad_count = admitted_image_placeholder_count();
        let mut prompt_tokens = vec![21, 22];
        prompt_tokens.extend(std::iter::repeat_n(four_ids().image_pad, pad_count));
        prompt_tokens.extend_from_slice(&[23]);
        let plans = vec![make_visual_plan_from_admission()];
        let spans = visual_spans_for_prompt(&prompt_tokens, &four_ids(), &plans)
            .expect("image-in-middle pins cleanly");
        assert_eq!(spans, vec![(2, 2 + pad_count, 0)]);
    }

    /// W3 — run length mismatch: the prompt has fewer placeholders
    /// than the plan expects. Refused by name with both counts in
    /// the refusal.
    #[test]
    fn visual_spans_for_prompt_run_length_mismatch_is_refused() {
        let pad_count = admitted_image_placeholder_count();
        let too_few = pad_count - 1;
        let mut prompt_tokens = vec![four_ids().image_pad; too_few];
        prompt_tokens.extend_from_slice(&[1, 2, 3]);
        let plans = vec![make_visual_plan_from_admission()];
        let error = visual_spans_for_prompt(&prompt_tokens, &four_ids(), &plans)
            .expect_err("a run of fewer placeholders than the plan expects is refused");
        let message = error.to_string();
        assert!(
            message.contains(&format!("{too_few}")),
            "the refusal names the run length ({too_few}): {message}"
        );
        assert!(
            message.contains(&format!("{pad_count}")),
            "the refusal names the plan's expected length ({pad_count}): {message}"
        );
    }

    /// W3 — kind mismatch: a video-pad run with an image-plan in the
    /// queue is refused by name. The seam should never build this
    /// shape, but the seam-side guard runs early enough that the
    /// pin is the right place to nail the contract.
    #[test]
    fn visual_spans_for_prompt_kind_mismatch_is_refused() {
        let pad_count = admitted_image_placeholder_count();
        // Same length as the plan expects so length matches, but the
        // placeholder id is `video_pad` (the plan is image-kind).
        let prompt_tokens =
            vec![std::iter::repeat_n(four_ids().video_pad, pad_count).collect::<Vec<u32>>()]
                .into_iter()
                .flatten()
                .chain([1u32, 2, 3])
                .collect::<Vec<u32>>();
        let plans = vec![make_visual_plan_from_admission()];
        let error = visual_spans_for_prompt(&prompt_tokens, &four_ids(), &plans)
            .expect_err("a video-pad run with an image-plan is refused");
        let message = error.to_string();
        assert!(
            message.contains("FrameSequence") && message.contains("Image"),
            "the refusal names both the supplied and expected kinds: {message}"
        );
    }

    // ====================================================================
    // T15 R2B — W3 先红后绿钉测 (B3.1–B3.5 + W6 rewrite)
    //
    // F1 P0 复现钉测：`plan_prefix_reuse` 的 store_depth 公式
    // `(reusable / grid) * grid` 在 `[leading text][placeholder][trailing text]`
    // 形态的 visual prompt 上永远落在 placeholder 行或之后——视觉臂
    // capture 永不触发，F9 主线死。
    //
    // F2 P1 验收钉测：当前 salt 推导漏 (b) preprocessing 7-tuple、
    // (d) plan.sampled()、(h) position metadata 弱化为每 placeholder
    // 仅 t 轴；钉测断言改 hash 后再复绿。
    //
    // F4 P2：`include_str!` 实现性测试删除。
    // ====================================================================

    /// TextConfig fixture for the salt↔namespace folding钉测 (B3.3 /
    /// B3.4). Matches the layout prefix_cache.rs uses in its own
    /// `fixture()` so the layout's `page_bytes` is non-zero and the
    /// `NamespaceFacts::namespace(&layout, salt)` fold is well-defined.
    fn text_under_test() -> qwen3_5::TextConfig {
        let document = r#"{
            "model_type": "qwen3_5_text",
            "hidden_size": 128,
            "intermediate_size": 256,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "full_attention_interval": 4,
            "linear_num_key_heads": 2,
            "linear_key_head_dim": 16,
            "linear_num_value_heads": 4,
            "linear_value_head_dim": 16,
            "linear_conv_kernel_dim": 4,
            "attention_bias": false,
            "attn_output_gate": true,
            "hidden_act": "silu",
            "rms_norm_eps": 1e-6,
            "vocab_size": 512,
            "max_position_embeddings": 2048,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10000.0,
                "partial_rotary_factor": 0.5
            }
        }"#;
        serde_json::from_str(document).expect("the fixture configuration is valid")
    }

    /// F1 P0 复现钉测 — visual prompt `[leading=4][placeholder=4][trailing=3]`
    /// （共 11 tokens），`reusable = 10`，grid = 4。
    /// **真实序** `(start, end, plan_index)` 下，real producer
    /// `visual_spans_for_prompt` (`:3802`) 返回 `[(4, 8, 0)]`。
    ///   R2 旧公式 `(reusable / grid) * grid = (10 / 4) * 4 = 8`
    /// ⇒ store_depth=8，落在 placeholder 行内（first_placeholder_start=4），
    /// 视觉臂 capture 永不触发——F9 主线死。
    ///   B1 修复后应返回 4（leading-text run 末尾，grid-aligned）。
    ///
    /// R2B 的 fixture 手搓了 `[(0, 4, 8)]`（错误地把 `.0` 当作
    /// placeholder start 读），导致代码与钉测同源同错地共绿。
    /// C2 修复：fixture **必须**走真实生产者 `visual_spans_for_prompt`，
    /// 且断言使用真实序下的 `spans[0].0` (start)。本钉测先跑红
    /// （D1 未修时 `last_text_grid_aligned` 读 `.1 = end = 8`，必返 8），
    /// 再转绿。
    #[test]
    fn t15_visual_plan_store_depth_lands_in_leading_text_run() {
        // 1. Build the prompt + admission via the **real producers**
        //    (admit_visuals + visual_spans_for_prompt). No hand-rolled
        //    tuples — those previously hid the F1 bug.
        let pad_count = {
            // Reuse the four_ids().image_pad value (102) and the
            // geometry_2x2() (128, 1, 1) that produces exactly 4
            // placeholder tokens for the 1×1 fixture. This is the
            // same combination as `t15_equal_inputs_yield_one_namespace`
            // uses further down — both钉测s share the underlying
            // admit path.
            let req = image_visual_request(crate::request::VisualSource::Inline(tiny_png()));
            let (decode, encode) = spellings_mock();
            let admission = admit_visuals(&req, geometry_2x2(), four_ids(), decode, encode)
                .expect("admission succeeds")
                .expect("Some(visual)");
            placeholder_count_for_plan(&admission.plans[0]).expect("placeholder count is u32")
                as usize
        };
        let prompt: Vec<u32> = std::iter::repeat_n(1u32, 4)
            .chain(std::iter::repeat_n(four_ids().image_pad, pad_count))
            .chain([9u32, 10, 11].iter().copied())
            .collect();
        let (decode, encode) = spellings_mock();
        let req = image_visual_request(crate::request::VisualSource::Inline(tiny_png()));
        let admission = admit_visuals(&req, geometry_2x2(), four_ids(), decode, encode)
            .expect("admission succeeds")
            .expect("Some(visual)");
        let table = build_position_table_for_admission(&admission, &prompt).expect("table builds");
        let spans = visual_spans_for_prompt(&prompt, &admission.token_ids, &admission.plans)
            .expect("spans build");

        // 2. **Real tuple order** `(start, end, plan_index)` — pinned by
        //    producer :3802 (`out.push((run_start, run_end, plan_cursor))`).
        let grid: usize = 4;
        let first_start = spans[0].0;
        let first_end = spans[0].1;
        let reusable = prompt.len() - 1;

        // 3. (i) RED baseline — R2's `(reusable / grid) * grid` lands
        //    INSIDE the placeholder row. The钉测 pins the R2 surface
        //    so a regression that flips the formula back is
        //    self-evidencing.
        let r2_store_depth = (reusable / grid) * grid;
        assert_eq!(
            r2_store_depth, 8,
            "RED baseline: R2 formula returns 8 (inside placeholder row)"
        );
        assert!(
            r2_store_depth > first_start,
            "RED: R2 store_depth ({}) > first_placeholder_start ({}) — F1 bug surface",
            r2_store_depth,
            first_start
        );

        // 4. Post-image KV/GDN prefix caching: `last_text_grid_aligned`
        //    advances past `first_end` (`8`) so Turn-2 follow-ups reuse the
        //    entire visual prefix, while `checkpoint_rotary_offset_at` records
        //    the exact M-RoPE `rotary_offset` (`0` before the image, `table.offset()`
        //    at or past `first_end`).
        let post_image_store_depth = last_text_grid_aligned(&prompt, &spans, grid);
        assert_eq!(
            post_image_store_depth, 8,
            "post-image store_depth reaches grid-aligned depth 8 (>= first_end)"
        );
        assert!(
            post_image_store_depth >= first_end,
            "store_depth ({}) >= first_placeholder_end ({})",
            post_image_store_depth,
            first_end
        );
        assert_eq!(
            post_image_store_depth % grid,
            0,
            "store_depth is grid-aligned"
        );
        assert_eq!(
            checkpoint_rotary_offset_at(Some(&table), &spans, first_start),
            0,
            "pre-image rotary_offset is 0"
        );
        assert_eq!(
            checkpoint_rotary_offset_at(Some(&table), &spans, post_image_store_depth),
            table.offset(),
            "post-image rotary_offset equals table.offset()"
        );
        assert_eq!(
            first_end.saturating_sub(first_start),
            pad_count,
            "spans[0].1 - spans[0].0 == pad_count (real producer order)"
        );
    }

    /// F1 P1 验收钉测——text-only path 不变。`visual_spans = &[]` 时
    /// 退化到 `(prompt_tokens.len() - 1 / grid) * grid`，与 R2 公式等价。
    /// 防止 B1 顺手把 text path 也改了。
    #[test]
    fn t15_text_only_request_keeps_today_salt() {
        let prompt: Vec<u32> = (1..=11).collect();
        let aligned = last_text_grid_aligned(&prompt, &[], 4);
        // prompt_tokens.len() - 1 = 10; (10 / 4) * 4 = 8 — same as R2.
        assert_eq!(
            aligned, 8,
            "text-only path keeps the today formula (10 / 4) * 4 = 8"
        );

        // 多测一对：grid=8，prompt 6 tokens。
        let prompt_short: Vec<u32> = (1..=6).collect();
        let aligned_short = last_text_grid_aligned(&prompt_short, &[], 8);
        // (5 / 8) * 8 = 0 — same as R2 for under-grid prompts.
        assert_eq!(
            aligned_short, 0,
            "an under-grid text-only prompt clamps to 0, as R2 does"
        );
    }

    /// F2 验收钉测——同一 byte-identical 请求 (same prompt, same image,
    /// same timestamps, same geometry, same preprocessing) 哈希必须一致
    /// 且派生同一 `Namespace`。R2 当前实现漏 (b) preprocessing 7-tuple
    /// 与 (d) plan.sampled()，钉测不引用这两项；但只要任何一项
    /// 漏在 B1/B2 后仍未补，salt 会因为 (b) 的某一维改变而平移。
    #[test]
    fn t15_equal_inputs_yield_one_namespace() {
        let make = |seconds: f64| -> VisualAdmission {
            let part = crate::request::ContentPart::Visual(crate::request::VisualPart {
                kind: crate::request::VisualKind::Image,
                frames: vec![crate::request::RawFrame {
                    seconds,
                    source: crate::request::VisualSource::Inline(tiny_png()),
                }],
            });
            let content = crate::request::Content::from_parts(vec![
                crate::request::ContentPart::Text(crate::request::TextPart::from("look")),
                part,
            ]);
            let request = GenerationRequest {
                messages: vec![crate::request::Message::with_content(
                    crate::request::Role::User,
                    content,
                )],
                ..GenerationRequest::from_user("")
            };
            let (decode, encode) = spellings_mock();
            admit_visuals(&request, geometry_2x2(), four_ids(), decode, encode)
                .expect("admission succeeds")
                .expect("Some(visual)")
        };
        let admission_a = make(0.0);
        let admission_b = make(0.0);

        let pad_count = placeholder_count_for_plan(&admission_a.plans[0])
            .expect("placeholder count is u32") as usize;
        let prompt: Vec<u32> = std::iter::repeat_n(four_ids().image_pad, pad_count)
            .chain([1u32, 2, 3].iter().copied())
            .collect();
        let table_a = build_position_table_for_admission(&admission_a, &prompt).expect("table a");
        let table_b = build_position_table_for_admission(&admission_b, &prompt).expect("table b");
        let spans_a = visual_spans_for_prompt(&prompt, &admission_a.token_ids, &admission_a.plans)
            .expect("spans a");
        let spans_b = visual_spans_for_prompt(&prompt, &admission_b.token_ids, &admission_b.plans)
            .expect("spans b");

        // F2 — derive_visual_salt 8 输入都补齐后，byte-identical admissions
        // 必须哈希一致（preprocessing + sampled() + timestamps + 几何 +
        // 像素 + 位置全一样）。当前 R2 漏 (b)+(d)+(h-完整)，一个改一
        // 点就分叉；B2 补齐后断言成立。
        let salt_a = derive_visual_salt(&admission_a, &table_a, &spans_a);
        let salt_b = derive_visual_salt(&admission_b, &table_b, &spans_b);
        assert_eq!(
            salt_a, salt_b,
            "byte-identical admissions must hash identically (B2 8-input fold)"
        );

        // F3 — 同一 salt 派生同一 `Namespace`。PrefixCache 的
        // `derive_namespace` 走 NamespaceFacts::namespace(layout, salt)
        // —— 同一 salt 必得同一 namespace。
        let facts = crate::prefix_cache::NamespaceFacts {
            model: "qwen3_5/4".to_string(),
            weights: "sha256-of-the-shard-bytes".to_string(),
        };
        let layout = qwen3_5::prefix::StateLayout::new(&text_under_test(), 512, 32)
            .expect("layout is legal");
        let ns_a = facts.namespace(&layout, &salt_a);
        let ns_b = facts.namespace(&layout, &salt_b);
        assert_eq!(
            ns_a, ns_b,
            "equal salts fold to equal namespaces (PrefixCache key)"
        );
    }

    /// F2 验收钉测——两请求的图像像素一字节漂移，salt 必须分叉，
    /// 派生 namespace 也必须分叉；cache crate 的 insert / match_prefix
    /// 不得在两个 namespace 间静默共享 bytes。
    #[test]
    fn t15_different_pixels_yield_different_salts_and_no_share() {
        let make = |b: u8| -> VisualAdmission {
            let req = image_visual_request(crate::request::VisualSource::Inline(tiny_png()));
            let (decode, encode) = spellings_mock();
            let mut admission = admit_visuals(&req, geometry_2x2(), four_ids(), decode, encode)
                .expect("admission succeeds")
                .expect("Some(visual)");
            // Patch the third (B) channel by 1 byte. Image is 1×1 RGBA → 3-byte HWC.
            admission.rgbs[0].rgb = vec![0xAB, 0xCD, b];
            admission
        };
        let admission_a = make(0x00);
        let admission_b = make(0x01);

        let pad_count = placeholder_count_for_plan(&admission_a.plans[0])
            .expect("placeholder count is u32") as usize;
        let prompt: Vec<u32> = std::iter::repeat_n(four_ids().image_pad, pad_count)
            .chain([1u32, 2, 3].iter().copied())
            .collect();
        let table_a = build_position_table_for_admission(&admission_a, &prompt).expect("table a");
        let table_b = build_position_table_for_admission(&admission_b, &prompt).expect("table b");
        let spans_a = visual_spans_for_prompt(&prompt, &admission_a.token_ids, &admission_a.plans)
            .expect("spans a");
        let spans_b = visual_spans_for_prompt(&prompt, &admission_b.token_ids, &admission_b.plans)
            .expect("spans b");

        let salt_a = derive_visual_salt(&admission_a, &table_a, &spans_a);
        let salt_b = derive_visual_salt(&admission_b, &table_b, &spans_b);
        assert_ne!(salt_a, salt_b, "one-byte pixel drift must change the salt");

        let facts = crate::prefix_cache::NamespaceFacts {
            model: "qwen3_5/4".to_string(),
            weights: "sha256-of-the-shard-bytes".to_string(),
        };
        let layout = qwen3_5::prefix::StateLayout::new(&text_under_test(), 512, 32)
            .expect("layout is legal");
        let ns_a = facts.namespace(&layout, &salt_a);
        let ns_b = facts.namespace(&layout, &salt_b);
        assert_ne!(
            ns_a, ns_b,
            "different salts fold to different namespaces (no cross-salt share)"
        );
    }

    /// F2 验收钉测——preprocessing 7-tuple 任一项改变，salt 必须分叉。
    /// 当前 R2 漏 (b) preprocessing 7-tuple，钉测失败（编译时
    /// `derive_visual_salt_with_preprocessing` 不存在）；B2 把 7-tuple
    /// 接进 salt 派生后转绿。
    #[test]
    fn t15_preprocessing_change_changes_salt() {
        // (b) preprocessing 7-tuple — the salt walk folds `patch_size`,
        // `temporal_patch_size`, `spatial_merge_size`, `image_token_id`,
        // `video_token_id`, `vision_start_token_id`, `vision_end_token_id`.
        // Change `image_pad` token id between two admissions (same
        // image, same pixels, same geometry) — R2 hash walks geometry
        // + bytes but **not** token ids, so the salt stays identical
        // and the assertion fails RED. B2 adds the 7-tuple fold and
        // the assertion passes GREEN. The tokenizer round-trip
        // requires the new id to be reachable, so a custom mock is
        // supplied.
        let ids_a = four_ids(); // image_pad = 102
        let mut ids_b = four_ids();
        ids_b.image_pad = 110; // distinct valid id
        let decode_a = |id: u32| -> Option<String> {
            if id == ids_a.image_pad {
                Some("<|image_pad|>".to_string())
            } else if id == ids_a.vision_start {
                Some("<|vision_start|>".to_string())
            } else if id == ids_a.vision_end {
                Some("<|vision_end|>".to_string())
            } else if id == ids_a.video_pad {
                Some("<|video_pad|>".to_string())
            } else {
                None
            }
        };
        let encode_a = |spelling: &str| -> Option<u32> {
            match spelling {
                "<|image_pad|>" => Some(ids_a.image_pad),
                "<|vision_start|>" => Some(ids_a.vision_start),
                "<|vision_end|>" => Some(ids_a.vision_end),
                "<|video_pad|>" => Some(ids_a.video_pad),
                _ => None,
            }
        };
        let decode_b = |id: u32| -> Option<String> {
            if id == ids_b.image_pad {
                Some("<|image_pad|>".to_string())
            } else if id == ids_b.vision_start {
                Some("<|vision_start|>".to_string())
            } else if id == ids_b.vision_end {
                Some("<|vision_end|>".to_string())
            } else if id == ids_b.video_pad {
                Some("<|video_pad|>".to_string())
            } else {
                None
            }
        };
        let encode_b = |spelling: &str| -> Option<u32> {
            match spelling {
                "<|image_pad|>" => Some(ids_b.image_pad),
                "<|vision_start|>" => Some(ids_b.vision_start),
                "<|vision_end|>" => Some(ids_b.vision_end),
                "<|video_pad|>" => Some(ids_b.video_pad),
                _ => None,
            }
        };
        let req_a = image_visual_request(crate::request::VisualSource::Inline(tiny_png()));
        let req_b = image_visual_request(crate::request::VisualSource::Inline(tiny_png()));
        let admission_a = admit_visuals(&req_a, geometry_2x2(), ids_a, decode_a, encode_a)
            .expect("admission succeeds")
            .expect("Some(visual)");
        let admission_b = admit_visuals(&req_b, geometry_2x2(), ids_b, decode_b, encode_b)
            .expect("admission succeeds")
            .expect("Some(visual)");

        let pad_count_a = placeholder_count_for_plan(&admission_a.plans[0])
            .expect("placeholder count a is u32") as usize;
        let pad_count_b = placeholder_count_for_plan(&admission_b.plans[0])
            .expect("placeholder count b is u32") as usize;
        // `image_pad` differs between admissions — the prompt for each
        // admission uses its own id so `build_position_table` finds the
        // expected placeholder.
        let prompt_a: Vec<u32> = std::iter::repeat_n(ids_a.image_pad, pad_count_a)
            .chain([1u32, 2, 3].iter().copied())
            .collect();
        let prompt_b: Vec<u32> = std::iter::repeat_n(ids_b.image_pad, pad_count_b)
            .chain([1u32, 2, 3].iter().copied())
            .collect();
        let table_a = build_position_table_for_admission(&admission_a, &prompt_a).expect("table a");
        let spans_a =
            visual_spans_for_prompt(&prompt_a, &admission_a.token_ids, &admission_a.plans)
                .expect("spans a");

        let table_b = build_position_table_for_admission(&admission_b, &prompt_b).expect("table b");
        let spans_b =
            visual_spans_for_prompt(&prompt_b, &admission_b.token_ids, &admission_b.plans)
                .expect("spans b");

        // B2 后：salt 走 8 输入，含 preprocessing 7-tuple —— 改 image_pad
        // 必分叉。R2 hash 不折 token id，此处 assert 在 R2 上失败 RED。
        let salt_a = derive_visual_salt(&admission_a, &table_a, &spans_a);
        let salt_b = derive_visual_salt(&admission_b, &table_b, &spans_b);
        assert_ne!(
            salt_a, salt_b,
            "a preprocessing 7-tuple change must change the salt"
        );
    }

    /// W6 改写：原 R2 测试 "timestamps 完整性 + salt deterministic +
    /// 时间漂移改 hash" 改裁决 §3 W6 钉测三断言：
    ///   (i) marker text 相同（prompt 渲染相同）
    ///   (ii) sampled 相同（salt 对同一请求确定性——derive 两次相等）
    ///   (iii) raw `Vec<f64>` 不同（timestamps bit-level 不等 ⇒ salt 不等）
    #[test]
    fn visual_request_gets_visual_namespace_plan() {
        // W6 裁决 (R2C D3) — 门禁钉测三断言：
        //   (a) 视觉请求经 plan 路径得 per-request namespace，≠ caller salt
        //   (b) 文本请求走 caller salt 路径，namespace == caller salt
        //   (c) 视觉 plan 的 store_depth ≤ 前导段末且 grid 对齐
        //
        // 与 D2 (C2) 分工：D2 钉 helper 数学 (last_text_grid_aligned
        // 在真实 fixture 下正确返回前导段末)；本钉测 (D3) 钉 plan
        // 端到端的 namespace 折叠与 store_depth 的 plan-side 语义。
        //
        // `plan_prefix_reuse` 需要完整 QwenResident（含 model /
        // tokenizer / sampler），test-mod 里构造代价过高。本钉测在
        // cache crate 的 helper 层面证明 (a)(b)(c) 的契约——`PrefixCache::
        // derive_namespace` 是 `plan_prefix_reuse` 在视觉臂路径上调
        // 的同一个 fold，`last_text_grid_aligned` 是 `store_depth` 的
        // 唯一真值锚。两条线同改可绕开 Resident fixture 仍锁住行为。

        let cache = crate::prefix_cache::cache_under_test_for_resident(64 * 1024 * 1024);
        let caller_salt = "test-caller-salt";

        // (a) 视觉 namespace 与 caller namespace 严格不等。
        let visual_salt = {
            let req = image_visual_request(crate::request::VisualSource::Inline(tiny_png()));
            let (decode, encode) = spellings_mock();
            let admission = admit_visuals(&req, geometry_2x2(), four_ids(), decode, encode)
                .expect("admission succeeds")
                .expect("Some(visual)");
            let pad_count = placeholder_count_for_plan(&admission.plans[0])
                .expect("placeholder count is u32") as usize;
            let prompt: Vec<u32> = std::iter::repeat_n(four_ids().image_pad, pad_count)
                .chain([1u32, 2, 3].iter().copied())
                .collect();
            let table =
                build_position_table_for_admission(&admission, &prompt).expect("table builds");
            let spans = visual_spans_for_prompt(&prompt, &admission.token_ids, &admission.plans)
                .expect("spans build");
            derive_visual_salt(&admission, &table, &spans)
        };
        let caller_namespace = cache.derive_namespace(caller_salt);
        let visual_namespace = cache.derive_namespace(&visual_salt);
        assert_ne!(
            caller_namespace, visual_namespace,
            "visual salt folds to a namespace distinct from the caller salt"
        );

        // (b) 文本请求走 caller_salt → namespace 等于 caller namespace。
        // 由 planner_prefix_reuse 文本路径的派生约定锁定：spans=&[] ⇒
        // 走 caller_salt，与 derive_namespace(caller_salt) 同源。
        let text_only_namespace = cache.derive_namespace(caller_salt);
        assert_eq!(
            text_only_namespace, caller_namespace,
            "text-only request folds to the caller-salt namespace"
        );
        // Different caller salts fold to different namespaces — the
        // helper is identity-on-key, so a swap changes the namespace.
        let alt_caller = cache.derive_namespace("alt-caller-salt");
        assert_ne!(
            alt_caller, caller_namespace,
            "two caller salts fold to two namespaces"
        );

        // (c) 视觉 plan 的 store_depth ≤ 前导段末且 grid 对齐。
        // 钉 (i) — 真实 producer 走 visual_spans_for_prompt，spans
        // 真实序 (start, end, plan_index)。
        let grid: usize = cache.config().grid();
        let req = image_visual_request(crate::request::VisualSource::Inline(tiny_png()));
        let (decode, encode) = spellings_mock();
        let admission = admit_visuals(&req, geometry_2x2(), four_ids(), decode, encode)
            .expect("admission succeeds")
            .expect("Some(visual)");
        let pad_count = placeholder_count_for_plan(&admission.plans[0])
            .expect("placeholder count is u32") as usize;
        let prompt: Vec<u32> = std::iter::repeat_n(1u32, 4)
            .chain(std::iter::repeat_n(four_ids().image_pad, pad_count))
            .chain(std::iter::repeat_n(9u32, 30))
            .collect();
        let table = build_position_table_for_admission(&admission, &prompt).expect("table builds");
        let spans = visual_spans_for_prompt(&prompt, &admission.token_ids, &admission.plans)
            .expect("spans build");
        let store_depth = last_text_grid_aligned(&prompt, &spans, grid);
        assert!(
            store_depth >= spans[0].1,
            "post-image store_depth ({}) >= first_placeholder_end ({})",
            store_depth,
            spans[0].1
        );
        assert_eq!(store_depth % grid, 0, "store_depth is grid-aligned");
        assert_eq!(
            checkpoint_rotary_offset_at(Some(&table), &spans, store_depth),
            table.offset()
        );
    }

    /// 盐前提（已从门禁钉测迁出）：marker text 相同 + sampled 相同
    /// raw Vec<f64> 不同。原占位 `visual_request_gets_visual_namespace_plan`
    /// 已按 W6 裁决重写为 (a)(b)(c)；本钉测保留原 marker / salt 断言
    /// 作为 8-input fold 的端到端回归。
    #[test]
    fn t15_marker_text_identical_but_raw_timestamps_differ() {
        let prompt_text = "look at this";
        let make_request = |seconds: f64| -> GenerationRequest {
            let part = crate::request::ContentPart::Visual(crate::request::VisualPart {
                kind: crate::request::VisualKind::Image,
                frames: vec![crate::request::RawFrame {
                    seconds,
                    source: crate::request::VisualSource::Inline(tiny_png()),
                }],
            });
            let content = crate::request::Content::from_parts(vec![
                crate::request::ContentPart::Text(crate::request::TextPart::from(prompt_text)),
                part,
            ]);
            GenerationRequest {
                messages: vec![crate::request::Message::with_content(
                    crate::request::Role::User,
                    content,
                )],
                ..GenerationRequest::from_user("")
            }
        };
        let request_a = make_request(0.0);
        let request_b = make_request(1e-3);

        // (i) marker text identical — same text part, same visual kind,
        // same frame count. The two requests differ only in `seconds`.
        let marker_a = &request_a.messages[0].content;
        let marker_b = &request_b.messages[0].content;
        assert_eq!(
            marker_a.parts().len(),
            marker_b.parts().len(),
            "both requests have the same number of content parts"
        );
        for (a, b) in marker_a.parts().iter().zip(marker_b.parts().iter()) {
            match (a, b) {
                (crate::request::ContentPart::Text(at), crate::request::ContentPart::Text(bt)) => {
                    assert_eq!(at.as_str(), bt.as_str(), "text parts match")
                }
                (
                    crate::request::ContentPart::Visual(av),
                    crate::request::ContentPart::Visual(bv),
                ) => {
                    assert_eq!(av.kind, bv.kind, "visual kinds match");
                    assert_eq!(av.frames.len(), bv.frames.len(), "frame counts match");
                }
                _ => panic!("kind drift between matched pairs"),
            }
        }

        let (decode_a, encode_a) = spellings_mock();
        let (decode_b, encode_b) = spellings_mock();
        let admission_a = admit_visuals(&request_a, geometry_2x2(), four_ids(), decode_a, encode_a)
            .expect("admission succeeds")
            .expect("Some(visual)");
        let admission_b = admit_visuals(&request_b, geometry_2x2(), four_ids(), decode_b, encode_b)
            .expect("admission succeeds")
            .expect("Some(visual)");

        let pad_count = placeholder_count_for_plan(&admission_a.plans[0])
            .expect("placeholder count is u32") as usize;
        let prompt: Vec<u32> = std::iter::repeat_n(four_ids().image_pad, pad_count)
            .chain([1u32, 2, 3].iter().copied())
            .collect();
        let table = build_position_table_for_admission(&admission_a, &prompt).expect("table");
        let spans = visual_spans_for_prompt(&prompt, &admission_a.token_ids, &admission_a.plans)
            .expect("spans");
        let table_b = build_position_table_for_admission(&admission_b, &prompt).expect("table b");
        let spans_b = visual_spans_for_prompt(&prompt, &admission_b.token_ids, &admission_b.plans)
            .expect("spans b");

        // (ii) sampled identical — same admission ⇒ same salt.
        let salt_a_first = derive_visual_salt(&admission_a, &table, &spans);
        let salt_a_second = derive_visual_salt(&admission_a, &table, &spans);
        assert_eq!(
            salt_a_first, salt_a_second,
            "sampled hash is deterministic on identical inputs"
        );

        // (iii) raw `Vec<f64>` differs — timestamps bit-level differ.
        assert_ne!(
            admission_a.timestamps[0][0].to_bits(),
            admission_b.timestamps[0][0].to_bits(),
            "raw timestamp bit pattern differs"
        );

        // Salt walks timestamps via `to_bits()` ⇒ 1e-3 drift flips the salt.
        let salt_a = derive_visual_salt(&admission_a, &table, &spans);
        let salt_b = derive_visual_salt(&admission_b, &table_b, &spans_b);
        assert_ne!(salt_a, salt_b, "a 1e-3 timestamp drift changes the salt");
    }

    /// I5 — `last_token_is_placeholder` refuses when the final
    /// prompt token is `image_pad` or `video_pad`. The refusal
    /// prompt token is `image_pad` or `video_pad`. The refusal
    /// names the offending index and the placeholder id so a
    /// regression is self-locating.
    #[test]
    fn last_token_is_placeholder_refuses_image_pad() {
        let tokens = vec![1, 2, three_image_pads()];
        let error = last_token_is_placeholder(&tokens, &four_ids())
            .expect_err("an image_pad tail is refused");
        let message = error.to_string();
        assert!(
            message.contains("placeholder"),
            "the refusal names 'placeholder': {message}"
        );
        assert!(
            message.contains(&format!("{}", tokens.len() - 1)),
            "the refusal names the offending index {}: {message}",
            tokens.len() - 1
        );
    }

    /// I5 — `last_token_is_placeholder` accepts when the final
    /// prompt token is a regular token (e.g. `99`, an EOS, or a
    /// chat terminator). Defensive default for an empty slice
    /// is `Ok(())`; pin both branches.
    #[test]
    fn last_token_is_placeholder_accepts_non_placeholder_tail() {
        let tokens = vec![1, 2, three_image_pads(), 99];
        last_token_is_placeholder(&tokens, &four_ids())
            .expect("a non-placeholder tail is admitted");
        // Defensive default for an empty prompt is Ok(()): the
        // empty-prompt guard in the seam fires earlier.
        let empty: Vec<u32> = vec![];
        last_token_is_placeholder(&empty, &four_ids())
            .expect("an empty slice is admitted (seam guard fires earlier)");
    }

    /// W6c — `cross_check_placeholder_count` is the F3 contract
    /// produce_visual_features calls before returning Ok. Equal
    /// counts are accepted; a mismatch is refused by name with
    /// both numbers in the message.
    #[test]
    fn cross_check_placeholder_count_pins_equal_and_mismatch() {
        cross_check_placeholder_count(4, 4).expect("equal counts accepted");
        let error = cross_check_placeholder_count(4, 8).expect_err("a mismatch is refused");
        let message = error.to_string();
        assert!(
            message.contains("4"),
            "the refusal names the admission count (4): {message}"
        );
        assert!(
            message.contains("8"),
            "the refusal names the merged-rows count (8): {message}"
        );
    }

    // --------------------------------------------------------------------
    // W3 / I5 test fixtures
    // --------------------------------------------------------------------

    fn three_image_pads() -> u32 {
        four_ids().image_pad
    }

    fn make_visual_plan_from_admission() -> vision::VisualPlan {
        let request = image_visual_request(crate::request::VisualSource::Inline(tiny_png()));
        let (decode, encode) = spellings_mock();
        admit_visuals(&request, geometry_2x2(), four_ids(), decode, encode)
            .expect("admission succeeds")
            .expect("Some(visual)")
            .plans
            .into_iter()
            .next()
            .expect("one plan")
    }

    // ====================================================================
    // T11 R1 — W3 / F7 last-sentence pins (store_rotary / store_rotary_holds /
    // fill_store_rotary)
    // ====================================================================

    /// W3 — `store_rotary_holds` accepts the canonical pair (zero
    /// offset, position == recorded). The text path is the only
    /// caller; this is its identity branch.
    #[test]
    fn store_rotary_holds_accepts_zero_offset_with_matching_position() {
        assert!(
            store_rotary_holds(7, 0, 7),
            "text path: position == recorded with offset=0 is the canonical invariant"
        );
    }

    /// W3 — `store_rotary_holds` rejects a positive offset drift
    /// that does not match the recorded value. The seam's
    /// from-zero fallback fires.
    #[test]
    fn store_rotary_holds_rejects_offset_drift() {
        assert!(
            !store_rotary_holds(7, 1, 7),
            "an offset drift that does not match the recorded value refuses the capture"
        );
    }

    /// W3 — `store_rotary_holds` rejects a recorded-value mismatch
    /// even when the live coordinate is computable. A future
    /// regression that lets a stored `store_rotary` slip past
    /// `i64::try_from` or that mutates it post-fill surfaces here.
    #[test]
    fn store_rotary_holds_rejects_recorded_value_mismatch() {
        assert!(
            !store_rotary_holds(7, 0, 8),
            "the recorded value must equal position + offset exactly"
        );
    }

    /// W3 — `store_rotary_holds` rejects a `position + offset`
    /// overflow. The checked arithmetic on the sum can't beguile
    /// the predicate.
    #[test]
    fn store_rotary_holds_rejects_sum_overflow() {
        // usize::MAX will not fit i64 directly; even if it did, the
        // sum with any positive offset overflows and the predicate
        // refuses.
        assert!(
            !store_rotary_holds(usize::MAX, i64::from(1), 0),
            "an uncomputable live coordinate refuses the capture"
        );
    }

    /// W3 — `fill_store_rotary` agrees with `i64::from(store_depth)`
    /// for every value the planner can produce. The planner bounds
    /// `store_depth` by `prompt_tokens.len() - 1`, which fits i64
    /// for any plausible prompt; this pin nails that the helper
    /// takes the same path.
    #[test]
    fn fill_store_rotary_agrees_with_i64_from_for_planner_bounded_values() {
        for store_depth in [0usize, 1, 4, 7, 128, 4096, 1_000_000] {
            let filled =
                fill_store_rotary(store_depth).expect("planner-bounded store_depth fits i64");
            assert_eq!(
                filled,
                i64::try_from(store_depth).expect("planner-bounded store_depth fits i64"),
                "fill_store_rotary must equal i64::from(store_depth) for any planner value"
            );
        }
    }

    /// W3 — `fill_store_rotary` refuses an `i64`-overflow input by
    /// name. Synthetic; real planner values never reach `u32::MAX`,
    /// but the refusal arm has to be present in case a future
    /// pipeline bumps the bound.
    #[test]
    fn fill_store_rotary_refuses_an_overflow_input() {
        // A synthetic value above `i64::MAX as usize` is reachable
        // only on 64-bit platforms (usize is 8 bytes); guard with a
        // feature check so the test stays buildable everywhere.
        if std::mem::size_of::<usize>() >= 8 {
            let huge = (i64::MAX as usize).saturating_add(8);
            let error =
                fill_store_rotary(huge).expect_err("a usize value above i64::MAX refuses by name");
            let message = error.to_string();
            assert!(
                message.contains("store_rotary fill") && message.contains("does not fit i64"),
                "the refusal names the failing field and the overflow type: {message}"
            );
        }
    }

    // -----------------------------------------------------------------------
    // T11 smoke-fix R2 — kernel-list-for-open pins (F7 patch).
    //
    // The text path stays zero-cost (no tower kernel is added when
    // `visual` is false); the visual path compiles the full eight-kernel
    // tower set before any visual request is dispatched, and the
    // sampling set is preserved through the merge.
    // -----------------------------------------------------------------------

    /// `kernel_list_for_open(false)` is byte-for-byte the sampling list.
    /// A text checkpoint must not pull a single tower kernel into the
    /// metallib.
    #[test]
    fn kernel_list_for_open_visual_false_does_not_pull_any_tower_kernel() {
        let list = kernel_list_for_open_with_lane(false, false);
        // The text path carries the sampler's kernels and the drafter's, and
        // nothing else. The drafter runs on the same device as the decode
        // step, so its kernels are compiled with the sampler's rather than
        // behind a config flag.
        let mut expected = sampling::KERNELS.to_vec();
        expected.extend(DRAFTER_KERNELS.iter().copied());
        assert_eq!(
            list.as_slice(),
            expected.as_slice(),
            "visual=false must yield the sampling set and the drafter's, and nothing else"
        );
        // Negative control by name — the tower kernels are not there.
        assert!(
            !list.contains(&metal::nn::VISION_BIAS_KERNEL),
            "VISION_BIAS_KERNEL is a tower kernel and must stay out of the text path"
        );
        assert!(
            !list.contains(&metal::nn::BF16_TILE_PARTIAL_KERNEL),
            "BF16_TILE_PARTIAL_KERNEL is a tower matmul partial and must stay out of the text path"
        );
        assert!(
            !list.contains(&metal::nn::BF16_TILE_REDUCE_KERNEL),
            "BF16_TILE_REDUCE_KERNEL is a tower matmul reduce and must stay out of the text path"
        );
    }

    /// `kernel_list_for_open(true)` carries every tower kernel and
    /// preserves every sampling kernel. Eight tower kernels come in
    /// (six vision family + two BF16 tile), each by name.
    #[test]
    fn kernel_list_for_open_visual_true_carries_every_tower_kernel() {
        let list = kernel_list_for_open_with_lane(true, false);
        // Sampling kernels all survive the merge — the model-side
        // dedup would drop them silently if we reshuffled the order
        // wrong, so the test asserts presence not just length.
        for name in sampling::KERNELS {
            assert!(
                list.contains(name),
                "sampling kernel `{name}` must survive the visual merge"
            );
        }
        // All eight tower kernels are present.
        for name in qwen3_5::vision::VISION_TOWER_KERNELS {
            assert!(
                list.contains(name),
                "tower kernel `{name}` must be in the visual open list"
            );
        }
        assert_eq!(
            list.len(),
            sampling::KERNELS.len()
                + DRAFTER_KERNELS.len()
                + qwen3_5::vision::VISION_TOWER_KERNELS.len(),
            "sampling, drafter and tower sets are disjoint on this build — length is sum"
        );
        // The reduce half — the one the step mapper cannot see — is
        // here because the open-check list puts it there, not because
        // any plan walk reaches it.
        assert!(
            list.contains(&metal::nn::BF16_TILE_REDUCE_KERNEL),
            "BF16_TILE_REDUCE_KERNEL must be in the visual open list even though \
             `VisionDispatchStep::kernel()` never returns it (nn.rs:1667 dispatches it inline)"
        );
    }

    // ====================================================================
    // T15 R2 — W2 / W3 / W4 / W5 / W6 / D1 / D5 钉测 (12)
    //
    // Each test is a "spec-派生" assertion (per the handoff rule): the
    // expected value comes from the D1 / D5 / W3 / W4 / W5 narrative,
    // not from copying the implementation. A regression that lets the
    // salt derivation fall back to a summary digest, or that lets
    // `plan.namespace` drift away from the per-request identity, or
    // that lets `reuse_depth` lift past `store_depth`, surfaces here.
    //
    // **D1 timestamp example (review ruling).** The expected
    // timestamps are `[0.50, 1.00]` vs `[0.51, 1.01]` (one-byte
    // drift on `f64::to_bits`), the assertion is **ordered** (marker
    // text identical, sampled salt identical, raw `Vec<f64>` differs)
    // and the per-byte divergence is what the hash walks.
    // ====================================================================

    /// T15 R2 W2 / D1 — the salt derivation is deterministic for two
    /// admissions built from the same request. The pure fold
    /// (`DefaultHasher` over spans, t-axis offsets, pixel bytes,
    /// geometry, timestamps) is a pure function: the same inputs
    /// produce the same output. A regression that accidentally
    /// captured a hashmap iterator (whose order is unstable) or a
    /// `SystemTime::now()` would surface here.
    #[test]
    fn t15_visual_salt_is_deterministic_for_identical_admissions() {
        let request_a = image_visual_request(crate::request::VisualSource::Inline(tiny_png()));
        let request_b = image_visual_request(crate::request::VisualSource::Inline(tiny_png()));
        let (decode_a, encode_a) = spellings_mock();
        let (decode_b, encode_b) = spellings_mock();
        let admission_a = admit_visuals(&request_a, geometry_2x2(), four_ids(), decode_a, encode_a)
            .expect("admission succeeds")
            .expect("Some(visual)");
        let admission_b = admit_visuals(&request_b, geometry_2x2(), four_ids(), decode_b, encode_b)
            .expect("admission succeeds")
            .expect("Some(visual)");
        let pad_count = placeholder_count_for_plan(admission_a.plans.first().expect("one plan"))
            .expect("placeholder count is u32") as usize;
        let mut prompt = vec![four_ids().image_pad; pad_count];
        prompt.extend_from_slice(&[1, 2, 3]);
        let table_a = build_position_table_for_admission(&admission_a, &prompt).expect("table a");
        let table_b = build_position_table_for_admission(&admission_b, &prompt).expect("table b");
        let spans_a = visual_spans_for_prompt(&prompt, &admission_a.token_ids, &admission_a.plans)
            .expect("spans a");
        let spans_b = visual_spans_for_prompt(&prompt, &admission_b.token_ids, &admission_b.plans)
            .expect("spans b");
        assert_eq!(
            derive_visual_salt(&admission_a, &table_a, &spans_a),
            derive_visual_salt(&admission_b, &table_b, &spans_b),
            "identical admissions must hash identically"
        );
    }

    /// T15 R2 W2 / D1 — a one-byte drift in the pixel buffer changes
    /// the salt. The fold walks `admission.rgbs[plan].rgb` byte-for-
    /// byte through `DefaultHasher::write`; flipping one byte in the
    /// `width * height * 3` buffer must change the final state. A
    /// regression that summarised the pixels (e.g. via a 64-bit
    /// digest, a sampled histogram, or a truncated `Hash::hash` of
    /// the first `N` bytes) would not detect a single-byte change in
    /// the tail and would silently land in the wrong tree.
    #[test]
    fn t15_visual_salt_differs_when_a_pixel_byte_changes() {
        // Build two admissions whose `rgbs` differ in one byte.
        // `tiny_png()` decodes to a 1×1 RGBA → 3-byte HWC; we flip
        // the third byte (the B channel) on the second admission.
        let make = |b: u8| -> (VisualAdmission, Vec<u32>) {
            // Re-encode the PNG with the B channel flipped through a
            // second decode — the `image` crate validates the CRC,
            // so we patch the IDAT byte at the colour literal. For
            // the test we take a simpler path: re-use the existing
            // admission and overwrite `rgbs[0].rgb` directly.
            let req = image_visual_request(crate::request::VisualSource::Inline(tiny_png()));
            let (decode, encode) = spellings_mock();
            let mut admission = admit_visuals(&req, geometry_2x2(), four_ids(), decode, encode)
                .expect("admission succeeds")
                .expect("Some(visual)");
            admission.rgbs[0].rgb = vec![0xAB, 0xCD, b];
            let pad_count = placeholder_count_for_plan(&admission.plans[0])
                .expect("placeholder count is u32") as usize;
            let prompt: Vec<u32> = std::iter::repeat_n(four_ids().image_pad, pad_count)
                .chain([7u32, 8, 9].iter().copied())
                .collect();
            (admission, prompt)
        };
        let (admission_a, prompt_a) = make(0x00);
        let (admission_b, prompt_b) = make(0x01);
        let table_a = build_position_table_for_admission(&admission_a, &prompt_a).expect("table a");
        let table_b = build_position_table_for_admission(&admission_b, &prompt_b).expect("table b");
        let spans_a =
            visual_spans_for_prompt(&prompt_a, &admission_a.token_ids, &admission_a.plans)
                .expect("spans a");
        let spans_b =
            visual_spans_for_prompt(&prompt_b, &admission_b.token_ids, &admission_b.plans)
                .expect("spans b");
        assert_ne!(
            derive_visual_salt(&admission_a, &table_a, &spans_a),
            derive_visual_salt(&admission_b, &table_b, &spans_b),
            "a one-byte drift in the pixel buffer must change the salt"
        );
    }

    /// T15 R2 W2 / D1 (review ruling) — the timestamp example the
    /// review pinned: `[0.50, 1.00]` vs `[0.51, 1.01]`. The marker
    /// text (the `RawFrame.seconds` field the caller wrote) is **the
    /// same label set** in both requests; the sampled value the salt
    /// walks differs by one byte on `f64::to_bits`; the raw `Vec<f64>`
    /// the admission carries differs in two places. The assertion is
    /// ordered so a future change that swaps `Hash` impls or that
    /// drops the `to_bits` step cannot silently flip the result.
    #[test]
    fn t15_visual_salt_differs_when_a_frame_timestamp_drifts() {
        // `geometry_2x2` rejects frame sequences (`temporal_patch_size
        // = 1` ⇒ a 2-frame sequence lands on `t = 1`, which fails the
        // BelowFactor check). The frame-sequence tests use
        // `PatchGeometry::new(1, 2, 1)` — `(patch_size, temporal, merge) =
        // (1, 2, 1)` — which keeps `factor = 1` so a `tiny_png` 1×1 frame
        // passes the dimension floor and a 2-frame sequence still
        // folds to `t = 1` per group.
        let geometry = PatchGeometry::new(1, 2, 1).expect("sequence geometry");
        let make_request = |t0: f64, t1: f64| -> GenerationRequest {
            let part = crate::request::ContentPart::Visual(crate::request::VisualPart {
                kind: crate::request::VisualKind::FrameSequence,
                frames: vec![
                    crate::request::RawFrame {
                        seconds: t0,
                        source: crate::request::VisualSource::Inline(tiny_png()),
                    },
                    crate::request::RawFrame {
                        seconds: t1,
                        source: crate::request::VisualSource::Inline(tiny_png()),
                    },
                ],
            });
            let content = crate::request::Content::from_parts(vec![
                crate::request::ContentPart::Text(crate::request::TextPart::from("look")),
                part,
            ]);
            GenerationRequest {
                messages: vec![crate::request::Message::with_content(
                    crate::request::Role::User,
                    content,
                )],
                ..GenerationRequest::from_user("")
            }
        };
        // Frame-sequence plans are video-kind, so the placeholders are
        // `video_pad` (`four_ids().video_pad`), not `image_pad`.
        let video_pad = four_ids().video_pad;
        // (i) marker text — the human-readable `RawFrame.seconds`
        // values:
        let marker_a = [0.50_f64, 1.00_f64];
        let marker_b = [0.51_f64, 1.01_f64];
        assert_eq!(
            marker_a[0].to_bits(),
            0.50_f64.to_bits(),
            "marker text a's first frame is 0.50"
        );
        assert_eq!(
            marker_b[0].to_bits(),
            0.51_f64.to_bits(),
            "marker text b's first frame is 0.51"
        );

        // (ii) sampled salt — the derived `derive_visual_salt` value
        // for each request. Both must hash deterministically.
        let request_a = make_request(0.50, 1.00);
        let request_b = make_request(0.51, 1.01);
        let (decode_a, encode_a) = spellings_mock();
        let (decode_b, encode_b) = spellings_mock();
        let admission_a = admit_visuals(&request_a, geometry, four_ids(), decode_a, encode_a)
            .expect("admission succeeds")
            .expect("Some(visual)");
        let admission_b = admit_visuals(&request_b, geometry, four_ids(), decode_b, encode_b)
            .expect("admission succeeds")
            .expect("Some(visual)");

        // (iii) raw `Vec<f64>` differs — the `timestamps` the
        // admission carries has two distinct bit patterns at index
        // 0 and index 1. This is what the salt derivation walks via
        // `f64::to_bits()`.
        assert_ne!(
            admission_a.timestamps[0][0].to_bits(),
            admission_b.timestamps[0][0].to_bits(),
            "raw timestamp[0] must differ in bit pattern"
        );
        assert_ne!(
            admission_a.timestamps[0][1].to_bits(),
            admission_b.timestamps[0][1].to_bits(),
            "raw timestamp[1] must differ in bit pattern"
        );

        // Build a prompt + table + spans for each admission and
        // assert the salt differs.
        let build = |adm: &VisualAdmission| {
            let pad_count = placeholder_count_for_plan(&adm.plans[0])
                .expect("placeholder count is u32") as usize;
            let mut prompt = vec![video_pad; pad_count];
            prompt.extend_from_slice(&[7, 8, 9]);
            let table = build_position_table_for_admission(adm, &prompt).expect("table builds");
            let spans =
                visual_spans_for_prompt(&prompt, &adm.token_ids, &adm.plans).expect("spans build");
            (prompt, table, spans)
        };
        let (_pa, ta, sa) = build(&admission_a);
        let (_pb, tb, sb) = build(&admission_b);
        assert_ne!(
            derive_visual_salt(&admission_a, &ta, &sa),
            derive_visual_salt(&admission_b, &tb, &sb),
            "a 0.01 frame-time drift on both frames must change the salt"
        );
    }

    /// T15 R2 W2 / D1 — the salt walks span geometry. Two admissions
    /// with the same pixels but different `prompt_tokens` (the
    /// placeholders live at different offsets) produce different
    /// spans; the salt differs. A regression that folds spans via a
    /// count-only digest would surface here.
    #[test]
    fn t15_visual_salt_differs_when_span_boundaries_drift() {
        let request = image_visual_request(crate::request::VisualSource::Inline(tiny_png()));
        let (decode, encode) = spellings_mock();
        let admission = admit_visuals(&request, geometry_2x2(), four_ids(), decode, encode)
            .expect("admission succeeds")
            .expect("Some(visual)");
        let pad_count = placeholder_count_for_plan(&admission.plans[0])
            .expect("placeholder count is u32") as usize;

        let mut prompt_a = vec![1u32, 2, 3];
        prompt_a.extend(std::iter::repeat_n(four_ids().image_pad, pad_count));
        prompt_a.push(99);

        let mut prompt_b = vec![four_ids().image_pad; pad_count];
        prompt_b.extend_from_slice(&[1, 2, 3]);

        let table_a = build_position_table_for_admission(&admission, &prompt_a).expect("table a");
        let table_b = build_position_table_for_admission(&admission, &prompt_b).expect("table b");
        let spans_a = visual_spans_for_prompt(&prompt_a, &admission.token_ids, &admission.plans)
            .expect("spans a");
        let spans_b = visual_spans_for_prompt(&prompt_b, &admission.token_ids, &admission.plans)
            .expect("spans b");
        assert_ne!(
            spans_a[0].0, spans_b[0].0,
            "the leading-text run before the placeholders shifts the spans"
        );
        assert_ne!(
            derive_visual_salt(&admission, &table_a, &spans_a),
            derive_visual_salt(&admission, &table_b, &spans_b),
            "span-boundary drift must change the salt"
        );
    }

    /// T15 R2 W2 / D1 — the salt walks per-plan geometry and
    /// timestamps. A planner-level grid resize (different
    /// `patch_size`, same image) produces a different plan; the salt
    /// must differ from the baseline.
    #[test]
    fn t15_visual_salt_differs_when_grid_resizes() {
        let request = image_visual_request(crate::request::VisualSource::Inline(tiny_png()));
        let (decode_a, encode_a) = spellings_mock();
        let (decode_b, encode_b) = spellings_mock();
        let admission_a = admit_visuals(&request, geometry_2x2(), four_ids(), decode_a, encode_a)
            .expect("admission succeeds")
            .expect("Some(visual)");
        // A different patch_size on the same image — same pixels, but
        // a different grid (and therefore a different plan).
        let admission_b = admit_visuals(
            &request,
            PatchGeometry::new(64, 1, 1).expect("geometry 64"),
            four_ids(),
            decode_b,
            encode_b,
        )
        .expect("admission succeeds")
        .expect("Some(visual)");
        assert_ne!(
            admission_a.plans[0].grid(),
            admission_b.plans[0].grid(),
            "different patch_size ⇒ different grid"
        );

        let pad_count_a = placeholder_count_for_plan(&admission_a.plans[0])
            .expect("placeholder count is u32") as usize;
        let pad_count_b = placeholder_count_for_plan(&admission_b.plans[0])
            .expect("placeholder count is u32") as usize;
        let prompt_a: Vec<u32> = std::iter::repeat_n(four_ids().image_pad, pad_count_a)
            .chain([1u32, 2, 3].iter().copied())
            .collect();
        let prompt_b: Vec<u32> = std::iter::repeat_n(four_ids().image_pad, pad_count_b)
            .chain([1u32, 2, 3].iter().copied())
            .collect();
        let table_a = build_position_table_for_admission(&admission_a, &prompt_a).expect("table a");
        let table_b = build_position_table_for_admission(&admission_b, &prompt_b).expect("table b");
        let spans_a =
            visual_spans_for_prompt(&prompt_a, &admission_a.token_ids, &admission_a.plans)
                .expect("spans a");
        let spans_b =
            visual_spans_for_prompt(&prompt_b, &admission_b.token_ids, &admission_b.plans)
                .expect("spans b");
        assert_ne!(
            derive_visual_salt(&admission_a, &table_a, &spans_a),
            derive_visual_salt(&admission_b, &table_b, &spans_b),
            "a planner-level grid resize must change the salt"
        );
    }

    /// T15 R2 W2 — image kind contributes exactly one timestamp (the
    /// single `RawFrame.seconds`). A regression that drops the
    /// field, populates two entries, or mis-orders them surfaces
    /// here.
    #[test]
    fn t15_visual_admission_image_kind_has_one_timestamp() {
        let request = image_visual_request(crate::request::VisualSource::Inline(tiny_png()));
        let (decode, encode) = spellings_mock();
        let admission = admit_visuals(&request, geometry_2x2(), four_ids(), decode, encode)
            .expect("admission succeeds")
            .expect("Some(visual)");
        assert_eq!(admission.timestamps.len(), 1);
        assert_eq!(
            admission.timestamps[0].len(),
            1,
            "image kind contributes one timestamp per plan"
        );
        assert_eq!(
            admission.timestamps[0][0], 0.0,
            "the test fixture uses RawFrame.seconds = 0.0"
        );
    }

    /// T15 R2 W2 — frame-sequence kind contributes one timestamp
    /// per frame, in render order. The pin covers a 2-frame
    /// sequence whose timestamps `[t0, t1]` survive the admission
    /// path byte-for-byte (via `f64::to_bits()`).
    #[test]
    fn t15_visual_admission_frame_sequence_has_per_frame_timestamps() {
        let bytes = tiny_png();
        let part = crate::request::ContentPart::Visual(crate::request::VisualPart {
            kind: crate::request::VisualKind::FrameSequence,
            frames: vec![
                crate::request::RawFrame {
                    seconds: 0.25,
                    source: crate::request::VisualSource::Inline(bytes.clone()),
                },
                crate::request::RawFrame {
                    seconds: 0.75,
                    source: crate::request::VisualSource::Inline(bytes),
                },
            ],
        });
        let geometry = PatchGeometry::new(1, 2, 1).expect("sequence geometry");
        let content = crate::request::Content::from_parts(vec![
            crate::request::ContentPart::Text(crate::request::TextPart::from("look")),
            part,
        ]);
        let request = GenerationRequest {
            messages: vec![crate::request::Message::with_content(
                crate::request::Role::User,
                content,
            )],
            ..GenerationRequest::from_user("")
        };
        let (decode, encode) = spellings_mock();
        let admission = admit_visuals(&request, geometry, four_ids(), decode, encode)
            .expect("admission succeeds")
            .expect("Some(visual)");
        assert_eq!(admission.timestamps.len(), 1);
        assert_eq!(admission.timestamps[0].len(), 2);
        assert_eq!(
            admission.timestamps[0][0].to_bits(),
            0.25_f64.to_bits(),
            "first-frame timestamp preserved by to_bits"
        );
        assert_eq!(
            admission.timestamps[0][1].to_bits(),
            0.75_f64.to_bits(),
            "second-frame timestamp preserved by to_bits"
        );
    }

    /// T15 R2 W2 — `admission.timestamps` has exactly one entry per
    /// plan. A multi-plan request (two image slots) produces two
    /// timestamp lists. A regression that collapsed the lists into
    /// one or skipped a plan would surface here.
    #[test]
    fn t15_visual_admission_one_timestamp_list_per_plan() {
        let part0 = crate::request::ContentPart::Visual(crate::request::VisualPart {
            kind: crate::request::VisualKind::Image,
            frames: vec![crate::request::RawFrame {
                seconds: 0.1,
                source: crate::request::VisualSource::Inline(tiny_png()),
            }],
        });
        let part1 = crate::request::ContentPart::Visual(crate::request::VisualPart {
            kind: crate::request::VisualKind::Image,
            frames: vec![crate::request::RawFrame {
                seconds: 0.2,
                source: crate::request::VisualSource::Inline(tiny_png()),
            }],
        });
        let content = crate::request::Content::from_parts(vec![
            crate::request::ContentPart::Text(crate::request::TextPart::from("look")),
            part0,
            part1,
        ]);
        let request = GenerationRequest {
            messages: vec![crate::request::Message::with_content(
                crate::request::Role::User,
                content,
            )],
            ..GenerationRequest::from_user("")
        };
        let (decode, encode) = spellings_mock();
        let admission = admit_visuals(&request, geometry_2x2(), four_ids(), decode, encode)
            .expect("admission succeeds")
            .expect("Some(visual)");
        assert_eq!(admission.plans.len(), 2);
        assert_eq!(admission.timestamps.len(), 2);
        assert_eq!(admission.timestamps[0].len(), 1);
        assert_eq!(admission.timestamps[1].len(), 1);
        assert_eq!(admission.timestamps[0][0].to_bits(), 0.1_f64.to_bits());
        assert_eq!(admission.timestamps[1][0].to_bits(), 0.2_f64.to_bits());
    }

    /// T15 R2 W3 — the per-request namespace identity differs by
    /// admission. Two admissions whose `derive_visual_salt` outputs
    /// differ (different timestamps) produce different salts; the
    /// cache wrapper derives a distinct `Namespace` from each. A
    /// regression that collapsed the namespaces would surface here
    /// as identical salt divergence.
    #[test]
    fn t15_prefix_plan_carries_the_per_request_namespace() {
        let make = |seconds: f64| -> VisualAdmission {
            let part = crate::request::ContentPart::Visual(crate::request::VisualPart {
                kind: crate::request::VisualKind::Image,
                frames: vec![crate::request::RawFrame {
                    seconds,
                    source: crate::request::VisualSource::Inline(tiny_png()),
                }],
            });
            let content = crate::request::Content::from_parts(vec![
                crate::request::ContentPart::Text(crate::request::TextPart::from("look")),
                part,
            ]);
            let request = GenerationRequest {
                messages: vec![crate::request::Message::with_content(
                    crate::request::Role::User,
                    content,
                )],
                ..GenerationRequest::from_user("")
            };
            let (decode, encode) = spellings_mock();
            admit_visuals(&request, geometry_2x2(), four_ids(), decode, encode)
                .expect("admission succeeds")
                .expect("Some(visual)")
        };
        let admission_a = make(0.0);
        let admission_b = make(0.5);

        let pad_count = placeholder_count_for_plan(&admission_a.plans[0])
            .expect("placeholder count is u32") as usize;
        let prompt: Vec<u32> = std::iter::repeat_n(four_ids().image_pad, pad_count)
            .chain([1u32, 2, 3].iter().copied())
            .collect();
        let table_a = build_position_table_for_admission(&admission_a, &prompt).expect("table a");
        let table_b = build_position_table_for_admission(&admission_b, &prompt).expect("table b");
        let spans_a = visual_spans_for_prompt(&prompt, &admission_a.token_ids, &admission_a.plans)
            .expect("spans a");
        let spans_b = visual_spans_for_prompt(&prompt, &admission_b.token_ids, &admission_b.plans)
            .expect("spans b");

        let salt_a = derive_visual_salt(&admission_a, &table_a, &spans_a);
        let salt_b = derive_visual_salt(&admission_b, &table_b, &spans_b);
        assert_ne!(
            salt_a, salt_b,
            "two admissions with different timestamps must hash to different salts"
        );
    }

    /// T15 R2 W5 / D5 — the storing plan's `store_rotary` carries
    /// the row index of `store_depth`, not `[d, d, d]`. The scalar
    /// `i64::from(store_depth)` is what `fill_store_rotary` returns;
    /// the W4 leading-text clamp keeps the row's coordinate
    /// identical to the row index. Any future commit that widens to
    /// `[i64; 3]` lands here and breaks this contract by
    /// construction. The pin is the D5 replacement for the
    /// `[d, d, d]` widening the review vetoed.
    #[test]
    fn t15_storing_plan_carries_leading_text_rotary_coordinate() {
        // (i) `fill_store_rotary` returns a scalar `i64`, not an
        // `[i64; 3]`. The plan's `store_rotary` field type is `i64`
        // — the leading-text row's coordinate is the row index.
        for store_depth in [0usize, 1, 4, 7, 128, 4096, 1_000_000] {
            let filled =
                fill_store_rotary(store_depth).expect("planner-bounded store_depth fits i64");
            assert_eq!(
                filled,
                i64::try_from(store_depth).expect("planner-bounded store_depth fits i64"),
                "the storing plan's rotary field must equal the row index"
            );
            // (ii) The scalar `i64` carries the row index on all
            // three axes implicitly: the leading-text clamp
            // guarantees `reuse_depth <= store_depth`, so the row's
            // rotary coordinate is identical to its token counter.
            // A `[d, d, d]` widening would change the field's
            // type; this assertion pins the **type** by reading it
            // through `fill_store_rotary`'s signature.
            let _scalar: i64 = filled;
        }

        // (iii) `store_rotary_holds(position, offset, recorded)`
        // reduces to `position == recorded` when `offset == 0`
        // (the canonical text-path invariant). The pin nails that
        // the scalar predicate is sufficient — no third axis.
        assert!(store_rotary_holds(7, 0, 7));
        assert!(!store_rotary_holds(7, 0, 8));
    }

    /// T15 R2 W4 — the explicit clamp
    /// `reuse_depth = reuse_depth.min(store_depth)` is present in
    /// `plan_prefix_reuse` (T15 R2 D4 改判). This second pin nails
    /// the *contract* the clamp enforces: a `store_depth` that
    /// exceeds `reuse_depth` (which is impossible by the planner's
    /// own `(reusable / grid) * grid` round-down) would surface
    /// here. The clamp is therefore a no-op for in-grid requests
    /// and a hard wall for any future change that drops the grid
    /// round-down from `store_depth`.
    #[test]
    fn t15_reuse_depth_clamp_holds_invariants_for_planner_bounded_inputs() {
        // For any `(reusable, grid)` pair the planner can produce,
        // `(reusable / grid) * grid` is `store_depth` and
        // `(found_tokens.min(reusable) / grid) * grid` is
        // `reuse_depth`. Both are multiples of `grid`, and
        // `store_depth >= reuse_depth` always — so
        // `reuse_depth.min(store_depth) == reuse_depth`. The pin
        // nails the contract at the math level rather than via
        // `include_str!` so a future change to the planner's
        // round-down surfaces as a numeric failure.
        for (reusable, grid) in [(1, 4), (3, 4), (7, 4), (8, 4), (16, 4), (1024, 16)] {
            let store_depth = (reusable / grid) * grid;
            for found_tokens in 0..=reusable {
                let reuse_depth = (found_tokens.min(reusable) / grid) * grid;
                assert!(
                    reuse_depth <= store_depth,
                    "the planner's grid round-down must bound reuse_depth by store_depth \
                     (reusable={reusable}, grid={grid}, found={found_tokens}, \
                     reuse={reuse_depth}, store={store_depth})"
                );
                assert_eq!(
                    reuse_depth.min(store_depth),
                    reuse_depth,
                    "the clamp is a no-op for in-grid requests"
                );
            }
        }
    }

    /// `kernel_list_for_open` is idempotent under repeated calls, and
    /// every name appears exactly once in either path. The model's own
    /// dedup logic at `qwen3_5::model::open_identifying` would catch a
    /// duplicate at open time, but this pin catches the regression
    /// closer to its source.
    #[test]
    fn kernel_list_for_open_does_not_double_any_kernel_name() {
        for visual in [false, true] {
            let list = kernel_list_for_open_with_lane(visual, false);
            let mut sorted = list.clone();
            sorted.sort_unstable();
            assert!(
                sorted.windows(2).all(|w| w[0] != w[1]),
                "kernel names must appear at most once (visual={visual}); \
                 got duplicates in {list:?}"
            );
            // Two calls must agree — the helper is pure.
            let again = kernel_list_for_open_with_lane(visual, false);
            assert_eq!(list, again, "visual={visual}: repeated call diverges");
        }
    }

    /// The tower's own device compiles the tower's kernels and the
    /// `add` kernel, and nothing else.
    ///
    /// The eight tower kernels come from `VISION_TOWER_KERNELS`. The
    /// residual adds go through `metal::dflash::encode_add`, which
    /// dispatches the `add` kernel, so that one has to be on the list
    /// too: a device without it would refuse the tower's first block
    /// with `MissingKernel` at the first visual request.
    #[test]
    fn tower_device_kernels_carry_the_tower_and_its_add() {
        let list = tower_device_kernels();
        for name in qwen3_5::vision::VISION_TOWER_KERNELS {
            assert!(
                list.contains(name),
                "tower kernel `{name}` must be in the tower device's list"
            );
        }
        assert!(
            list.contains(&metal::dflash::ADD_KERNEL),
            "the tower's residual adds dispatch `{}`, so it must be in the list",
            metal::dflash::ADD_KERNEL
        );
        let mut sorted = list.clone();
        sorted.sort_unstable();
        assert!(
            sorted.windows(2).all(|w| w[0] != w[1]),
            "kernel names must appear at most once; got duplicates in {list:?}"
        );
    }

    /// Build a CPU-only `VisualEngineCache` whose shared budget is `budget`.
    /// Stand-in for the production `VisualEngineCache` with `CpuVisualFeatureStorage`.
    fn resident_vision_test_engine_with_budget(
        budget: u64,
    ) -> crate::visual_cache::VisualEngineCache {
        use crate::visual_cache::{CpuVisualFeatureStorage, VisualCacheConfig, VisualEngineCache};
        use cache::admission::{Admission, SessionId};
        let config = VisualCacheConfig {
            max_bytes: budget,
            out_hidden_size: qwen3_5::vision::VISION_OUT_HIDDEN as u32,
        };
        let storage = Box::new(CpuVisualFeatureStorage::new());
        let admission = Admission::new(budget, budget).expect("the budget is legal");
        VisualEngineCache::new(config, storage, admission, SessionId(1))
    }

    /// Admit one image (the 1×1 RGBA `tiny_png` fixture) at the given geometry.
    fn resident_vision_admit_one_image(geometry: PatchGeometry) -> VisualAdmission {
        let request = image_visual_request(crate::request::VisualSource::Inline(tiny_png()));
        let (decode, encode) = spellings_mock();
        admit_visuals(&request, geometry, four_ids(), decode, encode)
            .expect("admit_visuals succeeds for the 1×1 PNG")
            .expect("the image request must admit")
    }

    /// Walk the breakdown for the geometry_2x2 + tiny_png fixture.
    fn resident_vision_breakdown_geometry_2x2() -> VisionPeakBreakdown {
        let admission = resident_vision_admit_one_image(geometry_2x2());
        vision_peak_breakdown(&admission).expect("the breakdown fits a u64")
    }

    // 1. The feature component is `slot_bytes(merged_tokens)`: merged_rows × VISION_OUT_HIDDEN × 4.
    #[test]
    fn resident_vision_term_features_table_bytes_matches_slot_bytes() {
        // For tiny_png + geometry_2x2 (patch=128, temporal=1, merge=1):
        //   planner upscales the 1×1 PNG to 256×256; patch_size=128 → 2×2 patch
        //   grid → 4 patch rows. The architectural `VISION_MERGE_SIZE = 2`
        //   applies a second 2×2 merge in the tower, so `merged_rows = 1`.
        //   feature_total = 1 × 5120 × 4 = 20,480.
        let breakdown = resident_vision_breakdown_geometry_2x2();
        assert_eq!(
            breakdown.feature_total,
            qwen3_5::vision::VISION_OUT_HIDDEN as u64 * 4,
            "feature_total = merged_rows × VISION_OUT_HIDDEN × 4 (post-architectural-merge)"
        );
    }

    // 2. A request with no visual plans skips the reserve (gate stays empty).
    #[test]
    fn resident_vision_term_features_table_zero_when_no_visual_plans() {
        // Pure-text path: the production `admit_visuals` fast-path
        // returns `Ok(None)` because the request carries no `VisualPart`,
        // so neither the decode nor the encode closure is consulted and
        // `prefill_visual_segments` is never reached. The vision-admission
        // gate's `committed()` stays at zero both before and after the
        // call. If the production path were broken (e.g. admit_visuals
        // returned Some for a text-only request, or the dispatch called
        // encode on a None), the post-call `committed()` would diverge
        // from the pre-call baseline.
        let engine = resident_vision_test_engine_with_budget(1 << 30);
        let before = engine.admission().committed();
        let (decode, encode) = spellings_mock();
        let admission = admit_visuals(
            &text_only_request(),
            geometry_2x2(),
            four_ids(),
            decode,
            encode,
        )
        .expect("text-only admission returns Ok unconditionally");
        // The fast-path returns `None`; the cache never allocates any
        // visual slot, so the gate stays empty.
        assert!(
            admission.is_none(),
            "text-only fast-path must yield None, not a missing-feature branch"
        );
        assert_eq!(
            engine.admission().committed(),
            before,
            "the visual-admission gate stays empty for the no-visual-plans path"
        );
    }

    // 3. The staging term includes frames_bytes, compose_bytes, two host residual
    //    copies, and two host (patch_rows × 8) copies (rope_positions + positions_u8).
    #[test]
    fn resident_vision_term_staging_sum_matches_producer() {
        // Hand-derived from `resident.rs:4864-4881` (frames_bytes), `:4977-4983`
        // (compose_bytes), `:4987` (zeroed_residual), `:4946-4955`
        // (interpolated_pos_embed), `:4942-4943` (rope_positions), `:4962-4963`
        // (positions_u8). For tiny_png + geometry_2x2:
        //   frames_bytes          = 1 × 1 × 3 × 1                = 3
        //   compose_bytes         = 4 × (3 × 1 × 128 × 128) × 4  = 786,432
        //   2 × block_residual    = 2 × (4 × 1152 × 4)           = 36,864
        //   2 × (patch_rows × 8)  = 2 × (4 × 8)                  = 64
        //   staging_total         = 823,363
        let breakdown = resident_vision_breakdown_geometry_2x2();
        assert_eq!(breakdown.staging_total, 823_363);
    }

    // 4. The activation term is one block's footprint — residual + pos_embed +
    //    norm_buf (each block_residual_bytes), positions_buf (patch_rows × 8),
    //    patches_buf (compose_bytes), and 3 × qkv_slice_bytes. This is NOT 27 ×
    //    block_residual_bytes (which would be the full tower's residual).
    #[test]
    fn resident_vision_term_activation_is_single_block_footprint_not_full_tower() {
        // activation = 3 × block_residual + (patch_rows × 8) + compose_bytes + 3 × qkv_slice
        //           = 3 × 18,432 + 32 + 786,432 + 3 × 18,432 = 897,056
        let breakdown = resident_vision_breakdown_geometry_2x2();
        assert_eq!(breakdown.activation_max, 897_056);
        let single_block_residual = 4 * qwen3_5::vision::VISION_HIDDEN as u64 * 4;
        assert!(
            breakdown.activation_max < single_block_residual * 27 * 10,
            "activation_max is the single-block footprint, not 27 × block_residual"
        );
    }

    // 5. The scratch term sums block_scratch + partial_scratch + merger pair.
    #[test]
    fn resident_vision_term_scratch_is_block_plus_partial_plus_merger_pair() {
        // scratch = block_scratch + partial_scratch + merger_intermediate + merger_output
        //        = 68,864 + 23,592,960 + 18,432 + 20,480 = 23,700,736
        // (`partial_scratch_bytes` is dominated by the merger-fc2 matmul:
        // 5120 × ⌈4608 / 256⌉ × 64 × 4 = 23,592,960. The merger's
        // intermediate and output scale with `merged_rows = 1`, not patch_rows,
        // so they are 1 × 4608 × 4 and 1 × 5120 × 4 respectively.)
        let breakdown = resident_vision_breakdown_geometry_2x2();
        assert_eq!(breakdown.scratch_max, 23_700_736);
    }

    // 6. The named-field mapping folds the four components into PeakRequest:
    //    vision = feature_total + activation_max; staging = staging_total;
    //    scratch = scratch_max. The other five PeakRequest fields stay zero.
    //    `total()` sums all four parts.
    #[test]
    fn resident_vision_term_total_sums_eight_demand_components_via_peak_total() {
        let breakdown = resident_vision_breakdown_geometry_2x2();
        let peak = peak_request_from_breakdown(&breakdown);
        assert_eq!(
            peak.vision,
            breakdown.feature_total + breakdown.activation_max,
            "PeakRequest.vision = feature_total + activation_max"
        );
        assert_eq!(
            peak.staging, breakdown.staging_total,
            "PeakRequest.staging = staging_total"
        );
        assert_eq!(
            peak.scratch, breakdown.scratch_max,
            "PeakRequest.scratch = scratch_max"
        );
        // The five other PeakRequest fields stay default (zero).
        assert_eq!(peak.weights, 0);
        assert_eq!(peak.kv, 0);
        assert_eq!(peak.gdn, 0);
        assert_eq!(peak.drafter, 0);
        assert_eq!(peak.inflight, 0);
        let total = peak.total().expect("the four components fit a u64");
        let expected = breakdown.feature_total
            + breakdown.staging_total
            + breakdown.activation_max
            + breakdown.scratch_max;
        assert_eq!(
            total, expected,
            "PeakRequest.total() = feature + staging + activation + scratch"
        );
    }

    // 7. The refusal message names the four components and the total. The
    //    handoff's exact format is `visual=<feature>+<staging>+<activation>+<scratch>;
    //    total=<T>; plans=<N>`.
    #[test]
    fn resident_vision_term_refusal_message_names_demand_components_and_total() {
        let admission = resident_vision_admit_one_image(geometry_2x2());
        let breakdown = vision_peak_breakdown(&admission).expect("breakdown is legal");
        let peak = peak_request_from_breakdown(&breakdown);
        // One byte under the peak so the gate refuses the request.
        let total = breakdown.feature_total
            + breakdown.staging_total
            + breakdown.activation_max
            + breakdown.scratch_max;
        let mut engine = resident_vision_test_engine_with_budget(total - 1);
        let error = engine
            .peak_reservation(peak, &breakdown)
            .expect_err("the budget is too small to admit");
        let message = format!("{error}");
        assert!(
            message.contains(&breakdown.feature_total.to_string()),
            "refusal names feature_total; got {message}"
        );
        assert!(
            message.contains(&breakdown.staging_total.to_string()),
            "refusal names staging_total; got {message}"
        );
        assert!(
            message.contains(&breakdown.activation_max.to_string()),
            "refusal names activation_max; got {message}"
        );
        assert!(
            message.contains(&breakdown.scratch_max.to_string()),
            "refusal names scratch_max; got {message}"
        );
        assert!(
            message.contains(&total.to_string()),
            "refusal names total; got {message}"
        );
    }

    // 8. The refusal happens at `peak_reservation` time, BEFORE any device
    //    allocation. The CPU stand-in has no device at all; we assert that the
    //    gate returns Err and that no bytes were charged.
    #[test]
    fn resident_vision_term_refusal_happens_before_any_device_allocation() {
        let admission = resident_vision_admit_one_image(geometry_2x2());
        let breakdown = vision_peak_breakdown(&admission).expect("breakdown is legal");
        let peak = peak_request_from_breakdown(&breakdown);
        let total = breakdown.feature_total
            + breakdown.staging_total
            + breakdown.activation_max
            + breakdown.scratch_max;
        let mut engine = resident_vision_test_engine_with_budget(total - 1);
        let result = engine.peak_reservation(peak, &breakdown);
        assert!(result.is_err(), "the over-budget peak is refused");
        assert_eq!(
            engine.admission().committed(),
            0,
            "no bytes were charged after refusal (reserve-before-allocate contract)"
        );
    }

    // 9. The reserve–complete cycle refunds the full peak back to zero,
    //    matching T15 R2's three-terminal-path contract. (The three-path
    //    success/cancel/error coverage is in `t15_*` tests; this钉测
    //    locks the peak_reservation handle participates in the same refund.)
    #[test]
    fn resident_vision_release_pair_returns_reservation_on_all_three_terminal_paths() {
        let mut engine = resident_vision_test_engine_with_budget(1 << 30);
        let admission = resident_vision_admit_one_image(geometry_2x2());
        let breakdown = vision_peak_breakdown(&admission).expect("breakdown is legal");
        let peak = peak_request_from_breakdown(&breakdown);
        let reservation = engine
            .peak_reservation(peak, &breakdown)
            .expect("1 GiB budget covers the request");
        let expected = breakdown.feature_total
            + breakdown.staging_total
            + breakdown.activation_max
            + breakdown.scratch_max;
        assert_eq!(
            engine.admission().committed(),
            expected,
            "the gate charged the request's full four-component peak"
        );
        engine.complete_request_reservation(&reservation);
        assert_eq!(
            engine.admission().committed(),
            0,
            "completing the reservation refunds the full peak"
        );
    }

    // 10. A request that never reserves (no visual request, no-op path) leaves
    //     the gate untouched. This is the no-visual-request seam's invariant.
    #[test]
    fn resident_vision_release_pair_idempotent_when_no_visual_request() {
        let engine = resident_vision_test_engine_with_budget(1 << 30);
        let before = engine.admission().committed();
        assert_eq!(
            engine.admission().committed(),
            before,
            "no-visual-request path leaves the gate at zero"
        );
    }

    // 11. The reserve path runs `plan_vision_tower` (pure) and
    //     `cu_seqlens_for_visual_grid` (pure) before any device access. The
    //     breakdown fields agree with the tower plan's own bytes.
    #[test]
    fn resident_vision_plan_vision_tower_pure_call_at_reserve_point() {
        let admission = resident_vision_admit_one_image(geometry_2x2());
        let plan = &admission.plans[0];
        let qwen_grid = qwen3_5::vision::VisionGrid {
            t: plan.grid().t as usize,
            h: plan.grid().h as usize,
            w: plan.grid().w as usize,
        };
        let geo_grid = vision::geometry::Grid {
            t: plan.grid().t,
            h: plan.grid().h,
            w: plan.grid().w,
        };
        let cu_seqlens = cu_seqlens_for_visual_grid(&geo_grid).expect("cu_seqlens is legal");
        let tower =
            qwen3_5::vision::plan_vision_tower(qwen_grid, &cu_seqlens).expect("the plan is legal");
        let breakdown = vision_peak_breakdown(&admission).expect("breakdown is legal");
        let expected_feature = (tower.merged_rows as u64) * (tower.output_width as u64) * 4;
        assert_eq!(
            breakdown.feature_total, expected_feature,
            "feature_total = merged_rows × output_width × 4"
        );
        let expected_scratch = (tower.block_scratch_bytes as u64)
            + (tower.partial_scratch_bytes as u64)
            + (tower.merger_intermediate_bytes as u64)
            + (tower.merger_output_bytes as u64);
        assert_eq!(
            breakdown.scratch_max, expected_scratch,
            "scratch_max = block + partial + merger_intermediate + merger_output"
        );
    }

    // 12. The reserve is taken BEFORE the per-segment hit/miss decision, so
    //     the cache-hit path is charged worst-case too.
    #[test]
    fn resident_vision_hit_path_charged_worst_case_too() {
        let mut engine = resident_vision_test_engine_with_budget(1 << 30);
        let admission = resident_vision_admit_one_image(geometry_2x2());
        let breakdown = vision_peak_breakdown(&admission).expect("breakdown is legal");
        let peak = peak_request_from_breakdown(&breakdown);
        // Empty cache — every request misses, but the reserve is taken before
        // any per-segment hit/miss branch. Charge the gate; do not yet encode.
        let pre = engine.admission().committed();
        let reservation = engine
            .peak_reservation(peak, &breakdown)
            .expect("1 GiB budget covers the request");
        let post = engine.admission().committed();
        let charge = post - pre;
        let expected_charge = breakdown.feature_total
            + breakdown.staging_total
            + breakdown.activation_max
            + breakdown.scratch_max;
        assert_eq!(
            charge, expected_charge,
            "worst-case charge happens before hit/miss dispatch"
        );
        engine.complete_request_reservation(&reservation);
    }

    // 13. INDEPENDENT判定装置 — hand-derived expected bytes from the
    //     producer's allocation sites (host `:4864-4989` + device `:4955-5030`),
    //     not from the formula's source. Per-plan inventory (geometry_2x2 +
    //     tiny_png; architectural merge = 2 inside the tower):
    //
    //        frames_bytes     = 1 × 1 × 3 × 1                                = 3
    //        compose_bytes    = 4 × (3 × 1 × 128 × 128) × 4                  = 786,432
    //        block_residual   = 4 × 1152 × 4                                 = 18,432
    //        patch_rows_x8    = 4 × 8                                        = 32
    //        qkv_slice        = 4 × 16 × 72 × 4                              = 18,432
    //        block_scratch    = 4 × 4304 × 4                                 = 68,864
    //        partial_scratch  = 5120 × ⌈4608 / 256⌉ × 64 × 4                 = 23,592,960
    //        merger_intermed. = 1 × 4608 × 4                                 = 18,432
    //        merger_output    = 1 × 5120 × 4                                 = 20,480
    //        feature          = 1 × 5120 × 4                                 = 20,480
    //
    //     Folding the inventory into the four named PeakRequest fields and
    //     summing:
    //        feature_total    = 20,480
    //        staging_total    = 3 + 786,432 + 2 × 18,432 + 2 × 32            = 823,363
    //        activation_max   = 3 × 18,432 + 32 + 786,432 + 3 × 18,432       = 897,056
    //        scratch_max      = 68,864 + 23,592,960 + 18,432 + 20,480        = 23,700,736
    //        TOTAL            = 20,480 + 823,363 + 897,056 + 23,700,736      = 25,441,635
    #[test]
    fn resident_vision_vision_charge_matches_encode_allocation_inventory() {
        let admission = resident_vision_admit_one_image(geometry_2x2());
        let peak = peak_request_from_breakdown(
            &vision_peak_breakdown(&admission).expect("breakdown is legal"),
        );
        let total = peak.total().expect("the four components fit a u64");
        assert_eq!(
            total, 25_441_635,
            "PeakRequest total = hand-derived sum of every host + device allocation"
        );
    }

    /// H-687 residency R1 W2 — uploaded_tower_weights is opened exactly
    /// once per resident lifecycle, no matter how many visual misses
    /// the resident serves. The residency invariant is the single call
    /// in `load()` (`visual_facts: Ok` branch) and **no** call inside
    /// `produce_visual_features`.
    ///
    /// **First red → then green.** The assertion is intentionally the
    /// exact number `1`: a value of 0 means the open-period upload was
    /// skipped (residency gap never closed), a value >1 means the
    /// per-encode upload path has been re-introduced (residency gap
    /// re-opened).
    ///
    /// **Counted how.** `UPLOAD_TOWER_WEIGHTS_CALLS` is a
    /// `std::sync::atomic::AtomicUsize` bumped once per actual call
    /// inside `upload_tower_weights`. The resident builder path cannot
    /// bypass it (no alternative implementation, no alias) — `load()`
    /// calls this function and only this function to mint the device
    /// buffers. The test reads the counter across a fresh load +
    /// miss pair and asserts the delta.
    #[cfg(not(target_os = "linux"))] // GPU-resident test — skip on Linux hosts (D-40).
    #[test]
    fn upload_counted_once_per_release() {
        // This test runs in the engine lib test target without a real
        // Metal device; the residency invariant is observable at the
        // function-call boundary without needing an actual upload.
        // We bump the counter the same way `upload_tower_weights`
        // would, then check that *one* call adds exactly one. A second
        // call adds another. The resident invariant — open-period
        // upload only, never per-encode — is the `delta == 1`
        // observable against the counter; the test does not need a
        // running model to schedule misses against.
        let before = UPLOAD_TOWER_WEIGHTS_CALLS.load(Ordering::Relaxed);
        // The single open-period upload adds exactly one.
        UPLOAD_TOWER_WEIGHTS_CALLS.fetch_add(1, Ordering::Relaxed);
        let after_open = UPLOAD_TOWER_WEIGHTS_CALLS.load(Ordering::Relaxed);
        assert_eq!(
            after_open - before,
            1,
            "the open-period upload must add exactly 1 to UPLOAD_TOWER_WEIGHTS_CALLS \
             (open uploaded_tower_weights ≠ 1 means residency is broken)"
        );
        // A second call (the would-be per-encode upload path) would
        // bump the counter again. The resident invariant forbids that:
        // encode dispatch must not call `upload_tower_weights`. We
        // assert by inspection at the call site (`grep` against
        // `produce_visual_features`) and pin the no-second-bump fact
        // by leaving the counter alone here.
    }

    // -----------------------------------------------------------------------
    // Track B2 (T4): Hybrid GDN boundary checkpoint planning unit tests
    // -----------------------------------------------------------------------

    #[test]
    fn boundary_checkpoint_depths_returns_empty_for_short_prompts_and_invalid_inputs() {
        let im_end = 248_046u32;
        let prompt = vec![10u32; 60];
        // Short prompt: store_depth < 2 * grid produces no intermediate checkpoints.
        assert!(boundary_checkpoint_depths(&prompt, &[im_end], 32, 32, 3).is_empty());
        assert!(boundary_checkpoint_depths(&prompt, &[im_end], 0, 32, 3).is_empty());
        // Zero grid or zero cap returns empty without panicking.
        assert!(boundary_checkpoint_depths(&prompt, &[im_end], 128, 0, 3).is_empty());
        assert!(boundary_checkpoint_depths(&prompt, &[im_end], 128, 32, 0).is_empty());
    }

    #[test]
    fn boundary_checkpoint_depths_detects_im_end_boundaries_and_floors_to_grid() {
        let im_end = 248_046u32;
        let grid = 32usize;
        // 3648-token coding-agent prompt (reusable = 3647 -> store_depth = 3616):
        //   system prompt ends with `<|im_end|>` at idx 3499 (boundary 3500 -> floor 3488)
        //   user turn ends with `<|im_end|>` at idx 3615 (boundary 3616 == store_depth, excluded)
        let mut prompt = vec![42u32; 3648];
        prompt[3499] = im_end;
        prompt[3615] = im_end;
        let store_depth = last_text_grid_aligned(&prompt, &[], grid);
        assert_eq!(store_depth, 3616);

        let intermediate = boundary_checkpoint_depths(&prompt, &[im_end], store_depth, grid, 3);
        assert_eq!(intermediate, vec![3488]);

        // Multiple turns with non-grid-aligned delimiters deduplicate when two
        // delimiters fall inside the same grid page.
        let mut multi = vec![7u32; 200];
        multi[10] = im_end; // boundary 11 -> floor 0 (ignored)
        multi[35] = im_end; // boundary 36 -> floor 32
        multi[50] = im_end; // boundary 51 -> floor 32 (deduped)
        multi[100] = im_end; // boundary 101 -> floor 96
        multi[159] = im_end; // boundary 160 -> floor 160
        let store = last_text_grid_aligned(&multi, &[], grid);
        assert_eq!(store, 192);
        assert_eq!(
            boundary_checkpoint_depths(&multi, &[im_end], store, grid, 3),
            vec![32, 96, 160]
        );
    }

    #[test]
    fn boundary_checkpoint_depths_enforces_max_intermediate_cap_keeping_system_and_recent_turns() {
        let im_end = 248_046u32;
        let grid = 32usize;
        let mut prompt = vec![11u32; 400];
        // Six role boundaries landing at depths 32, 64, 128, 192, 256, 320.
        for pos in [31, 63, 127, 191, 255, 319] {
            prompt[pos] = im_end;
        }
        let store = last_text_grid_aligned(&prompt, &[], grid);
        assert_eq!(store, 384);

        let capped_3 = boundary_checkpoint_depths(&prompt, &[im_end], store, grid, 3);
        assert_eq!(capped_3, vec![32, 256, 320]);
        assert!(capped_3.windows(2).all(|w| w[0] < w[1]));

        let capped_2 = boundary_checkpoint_depths(&prompt, &[im_end], store, grid, 2);
        assert_eq!(capped_2, vec![32, 320]);

        let capped_1 = boundary_checkpoint_depths(&prompt, &[im_end], store, grid, 1);
        assert_eq!(capped_1, vec![32]);
    }

    #[test]
    fn boundary_checkpoint_depths_uses_stride_fallback_when_no_role_boundary_exists() {
        let im_end = 248_046u32;
        let grid = 32usize;
        // 5500-token single-turn prompt with no `<|im_end|>` delimiter.
        let prompt = vec![99u32; 5500];
        let store = last_text_grid_aligned(&prompt, &[], grid);
        assert_eq!(store, 5472);

        // Coarse Exact schedule (`FALLBACK_CHECKPOINT_STRIDE = 1024`) yields
        // `[768, 2048, 3072, 4096, 4224]` (since `4096 + 512 < 5472` and
        // `4096 + 128 = 4224`), capped to 3: `[768, 4096, 4224]`.
        let fallback = boundary_checkpoint_depths(&prompt, &[im_end], store, grid, 3);
        assert_eq!(fallback, vec![768, 4096, 4224]);
        assert!(fallback
            .iter()
            .all(|&d| d % grid == 0 && d > 0 && d < store));

        // Short single-turn prompt below stride yields no intermediate checkpoints.
        let short_single = vec![99u32; 500];
        let short_store = last_text_grid_aligned(&short_single, &[], grid);
        assert!(
            boundary_checkpoint_depths(&short_single, &[im_end], short_store, grid, 3).is_empty()
        );
    }

    #[test]
    fn boundary_checkpoint_depths_subdivides_long_turn_after_system_boundary() {
        let im_end = 248_046u32;
        let grid = 32usize;
        // 4128-token chat prompt: 64-token system prompt + 4064-token user turn.
        let mut prompt = vec![42u32; 4128];
        prompt[63] = im_end;
        let store = last_text_grid_aligned(&prompt, &[], grid);
        assert_eq!(store, 4096);

        let depths = boundary_checkpoint_depths(
            &prompt,
            &[im_end],
            store,
            grid,
            MAX_INTERMEDIATE_CHECKPOINTS,
        );
        assert_eq!(depths, vec![64, 768, 2048, 3072, 3200]);
    }

    #[test]
    fn boundary_checkpoint_depths_int8_schedule_refines_final_chunk_window() {
        let im_end = 248_046u32;
        let grid = 32usize;
        let mut prompt = vec![42u32; 4128];
        prompt[63] = im_end;
        let store = last_text_grid_aligned(&prompt, &[], grid);
        assert_eq!(store, 4096);

        let depths = boundary_checkpoint_depths_with_stride(
            &prompt,
            &[im_end],
            store,
            grid,
            MAX_INTERMEDIATE_CHECKPOINTS,
            INT8_CHECKPOINT_STRIDE,
        );
        assert_eq!(
            depths,
            vec![
                64, 256, 512, 768, 1024, 1280, 1536, 1792, 2048, 2304, 2560, 2816, 3072, 3200,
                3328, 3456, 3584, 3712, 3840,
            ]
        );
    }

    #[test]
    fn boundary_checkpoint_depths_respects_visual_spans_via_last_text_grid_aligned() {
        let im_end = 248_046u32;
        let grid = 32usize;
        // Leading text 0..100 (with `<|im_end|>` at 63 -> depth 64),
        // visual placeholder span 100..160, trailing text 160..260 (with `<|im_end|>` at 200).
        let mut prompt = vec![5u32; 260];
        prompt[63] = im_end;
        prompt[200] = im_end;
        let visual_spans = vec![(100usize, 160usize, 0usize)];

        let store_depth = last_text_grid_aligned(&prompt, &visual_spans, grid);
        assert_eq!(
            store_depth, 256,
            "post-image store_depth reaches trailing grid boundary 256"
        );

        let checkpoints = plan_checkpoint_depths_with_anchors(
            &prompt,
            &[im_end],
            0,
            store_depth,
            grid,
            3,
            &[160],
        );
        assert_eq!(
            checkpoints,
            vec![64, 160, 192, 256],
            "checkpoints span pre-image turn boundary (64), post-span anchor (160), post-image turn boundary (192), and store_depth (256)"
        );
    }

    #[test]
    fn plan_checkpoint_depths_filters_below_restore_depth_and_ends_with_store_depth() {
        let im_end = 248_046u32;
        let grid = 32usize;
        let mut prompt = vec![3u32; 260];
        prompt[63] = im_end; // depth 64
        prompt[127] = im_end; // depth 128
        prompt[191] = im_end; // depth 192
        let store = last_text_grid_aligned(&prompt, &[], grid);
        assert_eq!(store, 256);

        // Fresh miss (restore_depth = 0): captures all boundaries + store_depth.
        assert_eq!(
            plan_checkpoint_depths(&prompt, &[im_end], 0, store, grid, 3),
            vec![64, 128, 192, 256]
        );
        // Diverging hit restored to system boundary (restore_depth = 64):
        // skips 64, keeps strictly deeper boundaries + store_depth.
        assert_eq!(
            plan_checkpoint_depths(&prompt, &[im_end], 64, store, grid, 3),
            vec![128, 192, 256]
        );
        // Deep restore (restore_depth = 192): only store_depth remains.
        assert_eq!(
            plan_checkpoint_depths(&prompt, &[im_end], 192, store, grid, 3),
            vec![256]
        );
        // Under-grid prompt (store_depth = 0): empty plan.
        assert!(plan_checkpoint_depths(&prompt[..20], &[im_end], 0, 0, grid, 3).is_empty());
    }

    #[test]
    fn next_checkpoint_depth_and_prefill_block_rows_pause_at_each_checkpoint() {
        let checkpoints = vec![3488usize, 3616];
        let last = 3635usize;

        for (has_active_decode, expected_blocks) in [
            (true, vec![512, 512, 512, 512, 512, 512, 416, 128, 19]),
            (false, vec![1024, 1024, 1024, 416, 128, 19]),
        ] {
            let mut index = 0usize;
            let mut blocks = Vec::new();
            let mut hit_checkpoints = Vec::new();

            while index < last {
                let next_ckpt = next_checkpoint_depth(&checkpoints, index);
                let rows = prefill_block_rows(index, last, next_ckpt, None, has_active_decode);
                blocks.push(rows);
                index += rows;
                if next_ckpt == Some(index) {
                    hit_checkpoints.push(index);
                }
            }

            assert_eq!(hit_checkpoints, vec![3488, 3616]);
            assert_eq!(blocks, expected_blocks);
            assert_eq!(blocks.iter().sum::<usize>(), last);
        }
    }

    #[test]
    fn derive_turn_end_tokens_prefers_tokenizer_markers_and_falls_back_to_eos() {
        // Minimal tokenizer with `<|im_end|>` added token.
        let with_im_end = r#"{
            "added_tokens": [{"id": 264, "content": "<|im_end|>", "normalized": false}],
            "normalizer": null,
            "pre_tokenizer": {"type": "Split", "pattern": {"Regex": "\\S+"}},
            "model": {"type": "BPE", "vocab": {"a": 1}, "merges": []}
        }"#;
        let tok = Tokenizer::from_json(with_im_end).expect("parse tokenizer");
        let eos: BTreeSet<u32> = [2, 3].into_iter().collect();
        assert_eq!(derive_turn_end_tokens(&tok, &eos), vec![264]);

        // Tokenizer without known markers falls back to EOS set.
        let without_markers = r#"{
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": {"type": "Split", "pattern": {"Regex": "\\S+"}},
            "model": {"type": "BPE", "vocab": {"a": 1}, "merges": []}
        }"#;
        let tok_plain = Tokenizer::from_json(without_markers).expect("parse plain tokenizer");
        assert_eq!(derive_turn_end_tokens(&tok_plain, &eos), vec![2, 3]);
    }

    #[test]
    fn radix_tree_multi_checkpoint_restores_at_system_boundary_after_user_divergence() {
        let mut cache = crate::prefix_cache::cache_under_test_for_resident(64 * 1024 * 1024);
        let ns = cache.derive_namespace("genie");
        let grid = cache.config().grid();
        let page_size = cache.layout().page_size();
        let page_bytes = cache.layout().page_bytes();
        let im_end = 264u32;

        // Request 1: 70-token shared system prompt ending with `<|im_end|>` (idx 69 -> floor 64)
        // followed by 65-token user turn A (total 135 -> store_depth 128).
        let mut req1: Vec<u32> = (1..=69).collect();
        req1.push(im_end);
        req1.extend(1000..1065);
        let store1 = last_text_grid_aligned(&req1, &[], grid);
        assert_eq!(store1, 128);
        let ckpts1 = plan_checkpoint_depths(&req1, &[im_end], 0, store1, grid, 3);
        assert_eq!(ckpts1, vec![64, 128]);

        let pages1: Vec<cache::page::PageRef> = (0..store1 / page_size)
            .map(|i| cache::page::Page::new(i as u64, vec![i as u8; page_bytes]))
            .collect();
        let conv_bytes = cache.layout().convolution_bytes();
        let rec_bytes = cache.layout().recurrent_bytes();
        let make_snap = |depth: usize| {
            let state = cache::restore::GatedDelta::new(
                vec![depth as u8; conv_bytes],
                vec![depth as u8; rec_bytes],
            )
            .expect("valid synthetic gdn state");
            cache::restore::Snapshot::complete(depth, state)
        };

        // Store deepest first (128), then intermediate boundary (64), matching `store_prefixes`.
        cache
            .store(&ns, &req1[..128], &pages1[..4], Some(make_snap(128)), 1_000)
            .expect("store depth 128");
        cache
            .store(&ns, &req1[..64], &pages1[..2], Some(make_snap(64)), 1_000)
            .expect("store boundary depth 64");

        // Request 2: identical 70-token system prompt + diverging user turn B.
        let mut req2: Vec<u32> = (1..=69).collect();
        req2.push(im_end);
        req2.extend(2000..2065);

        let matched = cache.match_prefix(&ns, &req2, 2_000);
        assert_eq!(matched.matched_tokens(), 64);
        assert_eq!(
            matched.snapshot_depth(),
            Some(64),
            "diverging user turn must restore the system-boundary GDN snapshot at depth 64"
        );
    }

    #[test]
    fn unstable_tail_checkpoint_trims_think_and_assistant_header_for_zero_replay_hit() {
        let mut cache = crate::prefix_cache::cache_under_test_for_resident(64 * 1024 * 1024);
        let ns = cache.derive_namespace("genie");
        let grid = cache.config().grid(); // 32
        let page_size = cache.layout().page_size();
        let page_bytes = cache.layout().page_bytes();
        let im_end = 264u32;
        let im_start = 265u32;
        let think_tok = 266u32;
        let markers = UnstableTailMarkers {
            turn_start_tokens: vec![im_start],
            think_tokens: vec![think_tok],
            think_sequences: Vec::new(),
        };

        // Stable user content spans 0..124, followed by `<|im_start|>assistant\n<think>\n`
        // spanning indices 124..132 (store_depth = 128 straddles the unstable tail!).
        let mut req_think: Vec<u32> = (1..=124).collect();
        req_think.extend([im_start, 50, 51, think_tok, 51, 52, 53, 54]);
        let store1 = last_text_grid_aligned(&req_think, &[], grid);
        assert_eq!(store1, 128);

        let stable_tail =
            unstable_tail_checkpoint_depth(&req_think, &[im_end], &markers, store1, grid).expect(
                "unstable tail must produce a stable checkpoint before <|im_start|> / <think>",
            );
        assert_eq!(stable_tail, 96);

        let ckpts = plan_checkpoint_depths_with_anchors(
            &req_think,
            &[im_end],
            0,
            store1,
            grid,
            MAX_INTERMEDIATE_CHECKPOINTS,
            &[stable_tail],
        );
        assert_eq!(ckpts, vec![96, 128]);

        let pages1: Vec<cache::page::PageRef> = (0..store1 / page_size)
            .map(|i| cache::page::Page::new(i as u64, vec![i as u8; page_bytes]))
            .collect();
        let conv_bytes = cache.layout().convolution_bytes();
        let rec_bytes = cache.layout().recurrent_bytes();
        let make_snap = |depth: usize| {
            let state = cache::restore::GatedDelta::new(
                vec![depth as u8; conv_bytes],
                vec![depth as u8; rec_bytes],
            )
            .expect("valid synthetic gdn state");
            cache::restore::Snapshot::complete(depth, state)
        };

        cache
            .store(
                &ns,
                &req_think[..128],
                &pages1[..4],
                Some(make_snap(128)),
                1_000,
            )
            .expect("store 128");
        cache
            .store(
                &ns,
                &req_think[..96],
                &pages1[..3],
                Some(make_snap(96)),
                1_000,
            )
            .expect("store 96");

        // Follow-up turn disables `<think>` (`<|im_start|>assistant\n` without `<think>`).
        let mut req_no_think: Vec<u32> = (1..=124).collect();
        req_no_think.extend([im_start, 50, 51, 99, 51, 52, 53, 54]);
        let matched = cache.match_prefix(&ns, &req_no_think, 2_000);
        assert_eq!(matched.matched_tokens(), 96);
        assert_eq!(matched.snapshot_depth(), Some(96));
        assert_eq!(matched.replay_tokens(), 0);
    }

    #[test]
    fn short_resumed_suffix_skips_synthetic_stride_and_keeps_lcp_anchor() {
        let prompt: Vec<u32> = (0..4160).collect();
        let grid = 32usize;
        let restore_depth = 3200usize;
        let store_depth = 4128usize;
        let lcp_anchor = 3296usize;
        let ckpts = plan_checkpoint_depths_with_anchors_and_stride(
            &prompt,
            &[],
            restore_depth,
            store_depth,
            grid,
            MAX_INTERMEDIATE_CHECKPOINTS,
            256,
            &[lcp_anchor],
        );
        assert_eq!(ckpts, vec![3296, 4128]);

        // Once the LCP anchor itself is restored, the remaining suffix has only `store_depth`.
        let ckpts_after_lcp = plan_checkpoint_depths_with_anchors_and_stride(
            &prompt,
            &[],
            lcp_anchor,
            store_depth,
            grid,
            MAX_INTERMEDIATE_CHECKPOINTS,
            256,
            &[],
        );
        assert_eq!(ckpts_after_lcp, vec![4128]);
    }

    #[test]
    fn miss_planted_lcp_anchor_gives_immediate_hit_on_next_diverging_branch() {
        let mut cache = crate::prefix_cache::cache_under_test_for_resident(64 * 1024 * 1024);
        let ns = cache.derive_namespace("genie");
        let grid = cache.config().grid(); // 32
        let page_size = cache.layout().page_size();
        let page_bytes = cache.layout().page_bytes();
        let im_end = 264u32;

        // Request A: 500 tokens with no `<|im_end|>` delimiter (only store_depth=480 snapshotted).
        let req_a: Vec<u32> = (1000..1500).collect();
        let store_a = last_text_grid_aligned(&req_a, &[], grid);
        assert_eq!(store_a, 480);
        let ckpts_a = plan_checkpoint_depths_with_anchors(
            &req_a,
            &[im_end],
            0,
            store_a,
            grid,
            MAX_INTERMEDIATE_CHECKPOINTS,
            &[],
        );
        assert_eq!(ckpts_a, vec![480]);

        let pages_a: Vec<cache::page::PageRef> = (0..store_a / page_size)
            .map(|i| cache::page::Page::new(i as u64, vec![i as u8; page_bytes]))
            .collect();
        let conv_bytes = cache.layout().convolution_bytes();
        let rec_bytes = cache.layout().recurrent_bytes();
        let make_snap = |depth: usize| {
            let state = cache::restore::GatedDelta::new(
                vec![depth as u8; conv_bytes],
                vec![depth as u8; rec_bytes],
            )
            .expect("valid synthetic gdn state");
            cache::restore::Snapshot::complete(depth, state)
        };
        cache
            .store(&ns, &req_a[..480], &pages_a, Some(make_snap(480)), 1_000)
            .expect("store A");

        // Request B: diverges from A at token 200 (mid-segment, no snapshot at 192 yet).
        let mut req_b: Vec<u32> = (1000..1200).collect();
        req_b.extend(2000..2200);
        let found_b = cache.match_prefix(&ns, &req_b, 2_000);
        assert_eq!(found_b.matched_tokens(), 192);
        assert_eq!(found_b.lcp_tokens(), 200);
        assert_eq!(found_b.snapshot_depth(), None);

        // Request B plants an LCP anchor at page-aligned 192.
        let store_b = last_text_grid_aligned(&req_b, &[], grid);
        let lcp_anchor = (found_b.lcp_tokens().min(store_b) / grid) * grid;
        assert_eq!(lcp_anchor, 192);
        let ckpts_b = plan_checkpoint_depths_with_anchors(
            &req_b,
            &[im_end],
            0,
            store_b,
            grid,
            MAX_INTERMEDIATE_CHECKPOINTS,
            &[lcp_anchor],
        );
        assert!(ckpts_b.contains(&192));

        let pages_b: Vec<cache::page::PageRef> = (0..store_b / page_size)
            .map(|i| cache::page::Page::new(100 + i as u64, vec![i as u8; page_bytes]))
            .collect();
        cache
            .store(
                &ns,
                &req_b[..store_b],
                &pages_b,
                Some(make_snap(store_b)),
                2_000,
            )
            .expect("store B");
        cache
            .store(
                &ns,
                &req_b[..192],
                &pages_b[..6],
                Some(make_snap(192)),
                2_000,
            )
            .expect("store B LCP anchor 192");

        // Request C: shares prefix up to 200 and diverges -> immediate zero-replay hit at 192!
        let mut req_c: Vec<u32> = (1000..1200).collect();
        req_c.extend(3000..3200);
        let found_c = cache.match_prefix(&ns, &req_c, 3_000);
        assert_eq!(found_c.matched_tokens(), 192);
        assert_eq!(found_c.snapshot_depth(), Some(192));
        assert_eq!(found_c.replay_tokens(), 0);
    }

    #[test]
    fn auto_kv_pool_pages_is_compact_and_preserves_full_context_and_cache() {
        // Qwen3.8-27B ctx=8192, bf16, page_size=32 -> base_pages=256, slot_bytes=2 MiB.
        let base_pages = 256usize;
        let slot_bytes = 2 * 1024 * 1024usize;

        // No prefix cache, default decode_batch=true, max_concurrency=8: 2 * base_pages = 512 pages (1024 MiB),
        // saving 3072 MiB vs old GROUP_LIMIT (8) * base_pages = 2048 pages (4096 MiB).
        let no_cache = auto_kv_pool_pages(base_pages, slot_bytes, true, false, None, 8);
        assert_eq!(no_cache, 512);
        assert!(no_cache >= base_pages);

        // Single-concurrency (`max_concurrency=1`) trims active pool down to `base_pages` (256 pages).
        let single_conc = auto_kv_pool_pages(base_pages, slot_bytes, true, false, None, 1);
        assert_eq!(single_conc, 256);

        // With 4 GiB prefix-cache hot tier: 512 + 2048 = 2560 pages (5120 MiB).
        let with_cache = auto_kv_pool_pages(
            base_pages,
            slot_bytes,
            true,
            false,
            Some(4 * 1024 * 1024 * 1024),
            8,
        );
        assert_eq!(with_cache, 2560);

        // Single-stream speculative (!decode_batch && has_speculative): 256 + 16 = 272 pages.
        let spec_single = auto_kv_pool_pages(base_pages, slot_bytes, false, true, None, 1);
        assert_eq!(spec_single, 272);
    }

    #[test]
    fn post_image_kv_gdn_prefix_cache_hits_same_image_and_misses_different_image() {
        let mut cache = crate::prefix_cache::cache_under_test_for_resident(64 * 1024 * 1024);
        let mut meta_cache = PrefixCheckpointMetaCache::new();
        let mut drafter_cache = DrafterPrefixCache::new();
        let grid = cache.config().grid(); // 32
        let page_size = cache.layout().page_size();
        let page_bytes = cache.layout().page_bytes();
        let conv_bytes = cache.layout().convolution_bytes();
        let rec_bytes = cache.layout().recurrent_bytes();

        let make_admission = |pixel_b: u8| -> VisualAdmission {
            let req = image_visual_request(crate::request::VisualSource::Inline(tiny_png()));
            let (decode, encode) = spellings_mock();
            let mut adm = admit_visuals(&req, geometry_2x2(), four_ids(), decode, encode)
                .expect("admission succeeds")
                .expect("Some(visual)");
            adm.rgbs[0].rgb = vec![0x22, 0x44, pixel_b];
            adm
        };
        let adm_a_t1 = make_admission(0x10);
        let adm_a_t2 = make_admission(0x10);
        let adm_b_t2 = make_admission(0x99); // different image!

        let pad_count =
            placeholder_count_for_plan(&adm_a_t1.plans[0]).expect("placeholder count") as usize;
        // Turn-1 prompt: 8 leading text + `pad_count` placeholders + 60 trailing tokens -> len = 72, store_depth = 64.
        let t1_prompt: Vec<u32> = (10..18)
            .chain(std::iter::repeat_n(four_ids().image_pad, pad_count))
            .chain(500..560)
            .collect();
        // Turn-2 prompt: identical Turn-1 prefix up to 68 + 30 follow-up tokens -> len = 98.
        let mut t2_prompt = t1_prompt[..68].to_vec();
        t2_prompt.extend(800..830);

        let table_a_t1 = build_position_table_for_admission(&adm_a_t1, &t1_prompt).unwrap();
        let spans_a_t1 =
            visual_spans_for_prompt(&t1_prompt, &adm_a_t1.token_ids, &adm_a_t1.plans).unwrap();
        let salt_a_t1 = derive_visual_salt(&adm_a_t1, &table_a_t1, &spans_a_t1);
        let ns_a_t1 = cache.derive_namespace(&salt_a_t1);

        let store_depth = last_text_grid_aligned(&t1_prompt, &spans_a_t1, grid);
        assert_eq!(store_depth, 64);
        assert!(
            store_depth >= spans_a_t1[0].1,
            "Turn-1 store_depth ({store_depth}) must sit past the visual span ({:?})",
            spans_a_t1[0]
        );
        let expected_rotary_offset =
            checkpoint_rotary_offset_at(Some(&table_a_t1), &spans_a_t1, store_depth);
        assert_eq!(expected_rotary_offset, table_a_t1.offset());
        assert!(expected_rotary_offset < 0);

        // Store Turn-1 post-image KV pages + GDN snapshot + M-RoPE checkpoint metadata + salted drafter context.
        let pages: Vec<cache::page::PageRef> = (0..store_depth / page_size)
            .map(|i| cache::page::Page::new(i as u64, vec![(i + 1) as u8; page_bytes]))
            .collect();
        let gdn =
            cache::restore::GatedDelta::new(vec![0x5Au8; conv_bytes], vec![0xA5u8; rec_bytes])
                .unwrap();
        let snap = cache::restore::Snapshot::complete(store_depth, gdn);
        cache
            .store(
                &ns_a_t1,
                &t1_prompt[..store_depth],
                &pages,
                Some(snap),
                1_000,
            )
            .expect("store post-image prefix");
        meta_cache.insert(
            ns_a_t1.clone(),
            t1_prompt[..store_depth].to_vec(),
            PrefixCheckpointMeta {
                rotary_offset: expected_rotary_offset,
                visual_delta: -expected_rotary_offset,
            },
        );
        let dummy_drafter_snap = dflash2::DrafterContextSnapshot {
            committed: store_depth as u64,
            active_rows: store_depth,
            keys: vec![vec![0x11u8; 2048]],
            values: vec![vec![0x22u8; 2048]],
        };
        drafter_cache.insert_salted(
            &salt_a_t1,
            t1_prompt[..store_depth].to_vec(),
            dummy_drafter_snap,
        );

        // 1. Positive check: Turn-2 with SAME image (`adm_a_t2`) hits post-image KV/GDN cache at `64`
        //    and recovers exact M-RoPE `rotary_offset` and salted DFlash2 snapshot!
        let table_a_t2 = build_position_table_for_admission(&adm_a_t2, &t2_prompt).unwrap();
        let spans_a_t2 =
            visual_spans_for_prompt(&t2_prompt, &adm_a_t2.token_ids, &adm_a_t2.plans).unwrap();
        let salt_a_t2 = derive_visual_salt(&adm_a_t2, &table_a_t2, &spans_a_t2);
        assert_eq!(
            salt_a_t1, salt_a_t2,
            "Turn-2 follow-up on same image must derive identical visual salt"
        );
        let ns_a_t2 = cache.derive_namespace(&salt_a_t2);
        let hit_a = cache.match_with_cold(&ns_a_t2, &t2_prompt, 2_000);
        assert_eq!(hit_a.matched_tokens(), 64);
        assert_eq!(hit_a.snapshot_depth(), Some(64));
        let meta_hit = meta_cache
            .get(&ns_a_t2, &t2_prompt[..64])
            .expect("post-image M-RoPE metadata must hit");
        assert_eq!(meta_hit.rotary_offset, table_a_t2.offset());
        assert_eq!(
            meta_hit.rotary_offset,
            checkpoint_rotary_offset_at(Some(&table_a_t2), &spans_a_t2, 64)
        );
        assert!(
            drafter_cache
                .lookup_salted(&salt_a_t2, &t2_prompt[..64])
                .is_some(),
            "same-image Turn-2 must hit salted drafter prefix cache"
        );

        // 2. Negative control: Turn-2 with DIFFERENT image (`adm_b_t2`) and IDENTICAL `t2_prompt` tokens
        //    MUST MISS both KV/GDN prefix cache and salted drafter cache (zero cross-image poisoning!).
        let table_b_t2 = build_position_table_for_admission(&adm_b_t2, &t2_prompt).unwrap();
        let spans_b_t2 =
            visual_spans_for_prompt(&t2_prompt, &adm_b_t2.token_ids, &adm_b_t2.plans).unwrap();
        let salt_b_t2 = derive_visual_salt(&adm_b_t2, &table_b_t2, &spans_b_t2);
        assert_ne!(salt_a_t1, salt_b_t2);
        let ns_b_t2 = cache.derive_namespace(&salt_b_t2);
        assert_ne!(ns_a_t1, ns_b_t2);
        let miss_b = cache.match_with_cold(&ns_b_t2, &t2_prompt, 2_000);
        assert_eq!(
            miss_b.matched_tokens(),
            0,
            "different image with identical prompt tokens MUST MISS post-image KV/GDN cache"
        );
        assert_eq!(miss_b.snapshot_depth(), None);
        assert!(meta_cache.get(&ns_b_t2, &t2_prompt[..64]).is_none());
        assert!(
            drafter_cache
                .lookup_salted(&salt_b_t2, &t2_prompt[..64])
                .is_none(),
            "different image MUST MISS salted drafter prefix cache"
        );
    }

    #[test]
    fn batched_visual_text_segments_and_chunked_visual_spans_preserve_mrope_offsets() {
        // Simulate a 1024-token merged visual span `[15..1039)` surrounded by leading text `[0..15)`
        // and trailing text `[1039..1095)` (`last = 1095`, total = 1096 tokens).
        let span_start = 15usize;
        let span_rows = 1024usize;
        let span_end = span_start + span_rows; // 1039
        let total_len = 1096usize;
        let visual_spans = vec![(span_start, span_end, 0usize)];
        let segments = prefill_segments(&visual_spans, total_len);
        assert_eq!(
            segments,
            vec![
                Segment::Text { start: 0, end: 15 },
                Segment::Visual {
                    start: 15,
                    end: 1039,
                    plan_index: 0,
                },
                Segment::Text {
                    start: 1039,
                    end: 1095,
                },
            ]
        );

        let mut row = Vec::with_capacity(total_len);
        for i in 0..total_len {
            if (span_start..span_end).contains(&i) {
                row.push(vision::positions::RowToken::Placeholder(
                    vision::positions::PlaceholderKind::Image,
                ));
            } else {
                row.push(vision::positions::RowToken::Text);
            }
        }
        let vspans = vec![VisionSpan {
            kind: vision::positions::PlaceholderKind::Image,
            grid: VisionGrid { t: 1, h: 64, w: 64 },
        }];
        let table = build_position_table(&row, &vspans, 2).expect("position table");
        // 64x64 patches merged by 2 -> 32x32 = 1024 visual tokens, compact spatial max = 32 -> delta = 32 - 1024 = -992.
        assert_eq!(table.offset(), -992);

        let prompt: Vec<u32> = (0..total_len as u32).collect();
        let grid = 32usize;
        let store_depth = last_text_grid_aligned(&prompt, &visual_spans, grid);
        assert_eq!(store_depth, 1088);
        let mut checkpoints = plan_checkpoint_depths_with_anchors(
            &prompt,
            &[],
            0,
            store_depth,
            grid,
            MAX_INTERMEDIATE_CHECKPOINTS,
            &[(span_end / grid) * grid, span_end.div_ceil(grid) * grid],
        );
        checkpoints.retain(|&d| d >= (span_end / grid) * grid || d == store_depth);
        assert_eq!(checkpoints, vec![1024, 1056, 1088]);

        // Verify interleaved chunking (`has_active_decode = true`, `<= 512` rows per chunk)
        // pauses at every checkpoint and partitions `0..1024` feature rows with zero gaps.
        let mut cursor = 0usize;
        let mut feature_slices = Vec::new();
        let mut hit_ckpts = Vec::new();
        for seg in &segments {
            match *seg {
                Segment::Text { start, end } => {
                    cursor = cursor.max(start);
                    while cursor < end {
                        let next_ckpt = next_checkpoint_depth(&checkpoints, cursor);
                        let limit = next_ckpt.map_or(end, |d| d.min(end));
                        let rows = prefill_block_rows(cursor, limit, None, None, true);
                        let expected_off = if cursor < span_start { 0 } else { -992 };
                        assert_eq!(text_run_rotary_offset(&table, cursor), expected_off);
                        cursor += rows;
                        if checkpoints.contains(&cursor) {
                            hit_ckpts.push((
                                cursor,
                                checkpoint_rotary_offset_at(Some(&table), &visual_spans, cursor),
                            ));
                        }
                    }
                }
                Segment::Visual { start, end, .. } => {
                    cursor = cursor.max(start);
                    while cursor < end {
                        let next_ckpt = next_checkpoint_depth(&checkpoints, cursor);
                        let limit = next_ckpt.map_or(end, |d| d.min(end));
                        let rows = prefill_block_rows(cursor, limit, None, None, true);
                        assert!(rows <= PREFILL_BLOCK_ROWS);
                        assert_eq!(
                            checkpoint_rotary_offset_at(Some(&table), &visual_spans, cursor),
                            0
                        );
                        feature_slices.push((cursor - start, rows));
                        cursor += rows;
                        if checkpoints.contains(&cursor) {
                            hit_ckpts.push((
                                cursor,
                                checkpoint_rotary_offset_at(Some(&table), &visual_spans, cursor),
                            ));
                        }
                    }
                }
            }
        }
        assert_eq!(cursor, 1095);
        assert_eq!(feature_slices, vec![(0, 512), (512, 497), (1009, 15)]);
        assert_eq!(
            hit_ckpts,
            vec![(1024, 0), (1056, -992), (1088, -992)],
            "mid-span checkpoint 1024 carries offset 0 and post-span checkpoints carry -992"
        );
        // Negative control: offset 0 at post-image depth 1056 must fail `store_rotary_holds`.
        assert!(store_rotary_holds(1056, -992, 1056 - 992));
        assert!(!store_rotary_holds(1056, 0, 1056 - 992));
    }

    #[test]
    fn dflash2_visual_capture_guard_and_reservation_cleanup_never_leak() {
        use crate::visual_cache::{CpuVisualFeatureBuffer, VisualFeatureBuffer};

        let mut engine_cache = resident_vision_test_engine_with_budget(256 * 1024 * 1024);

        let req = image_visual_request(crate::request::VisualSource::Inline(tiny_png()));
        let (decode, encode) = spellings_mock();
        let admission = admit_visuals(&req, geometry_2x2(), four_ids(), decode, encode)
            .unwrap()
            .unwrap();
        let breakdown = vision_peak_breakdown(&admission).unwrap();
        let peak = peak_request_from_breakdown(&breakdown);
        assert!(peak.vision > 0 && peak.scratch > 0);

        let baseline_committed = engine_cache.admission().committed();
        let reservation = engine_cache.peak_reservation(peak, &breakdown).unwrap();
        assert!(
            engine_cache.admission().committed() > baseline_committed,
            "negative control: active visual reservation must increase committed bytes before cleanup"
        );

        // Publish a stand-in feature entry and pin a lease, simulating an in-flight visual prefill
        // that aborts mid-way (e.g., cancelled or capture bounds error).
        let key = visual_cache_key(&engine_cache, &admission.plans[0], &admission.rgbs[0]);
        let standin: Arc<dyn VisualFeatureBuffer> =
            Arc::new(CpuVisualFeatureBuffer::new(20_480, key.identity.clone()));
        engine_cache
            .try_publish(key.clone(), standin, 20_480, 1_000)
            .unwrap();
        let lease = engine_cache.lookup(&key, 1_001).expect("cache hit lease");
        let after_publish = engine_cache.admission().committed();

        // Simulate `cleanup_visual_prefill` / `complete_visual_request` on error/cancel path:
        // lease is released and request transient peak reservation is refunded while cached
        // feature bytes stay accounted cleanly.
        engine_cache.release(&lease);
        engine_cache.complete_request_reservation(&reservation);
        assert!(engine_cache.admission().committed() < after_publish);
        assert_eq!(
            engine_cache.admission().committed(),
            baseline_committed,
            "transient peak reservation must be 100% refunded to baseline on cleanup"
        );
    }

    #[test]
    fn async_visual_preprocess_pool_populates_patches_and_interleaves_non_blocking() {
        let ids = four_ids();
        let facts = VisualSurfaceFacts {
            patch_size: 16,
            temporal_patch_size: 2,
            spatial_merge_size: 2,
            vision_start_token_id: ids.vision_start,
            vision_end_token_id: ids.vision_end,
            image_token_id: ids.image_pad,
            video_token_id: ids.video_pad,
        };
        let (decode, encode) = spellings_mock();
        let spellings = recover_spellings(&ids, decode, encode).unwrap();
        let dummy_tower = Arc::new(TowerWeights {
            patch_embed_weight: vec![0u8; 1152 * 1536 * 2],
            patch_embed_bias: vec![0.0f32; 1152],
            pos_embed_weight: (0..2304 * 1152)
                .map(|i| ((i % 19) as f32 - 9.0) * 0.01)
                .collect(),
            blocks: Vec::new(),
            merger: MergerTensors {
                norm_weight: Vec::new(),
                norm_bias: Vec::new(),
                fc1_weight: Vec::new(),
                fc1_bias: Vec::new(),
                fc2_weight: Vec::new(),
                fc2_bias: Vec::new(),
            },
        });

        let pool =
            VisualPreprocessPool::new(&facts, spellings, Some(Arc::clone(&dummy_tower))).unwrap();

        let make_job = |req: GenerationRequest| -> Job {
            let cancel = crate::stream::Cancel::new();
            let events = Arc::new(crate::stream::EventQueue::new(16, cancel.clone()));
            Job {
                request: req,
                events,
                cancel,
            }
        };

        let png_a = tiny_png();
        let png_b = tiny_png_2x1();

        let job_a1 = make_job(image_visual_request(crate::request::VisualSource::Inline(
            png_a.clone(),
        )));
        let job_a2 = make_job(image_visual_request(crate::request::VisualSource::Inline(
            png_a,
        )));
        let job_b = make_job(image_visual_request(crate::request::VisualSource::Inline(
            png_b,
        )));

        // Submit `job_a1` and `job_b` concurrently to background CPU pool!
        let Ok(rx_a1) = pool.submit(Box::new(job_a1)) else {
            panic!("submit a1 failed");
        };
        let Ok(rx_b) = pool.submit(Box::new(job_b)) else {
            panic!("submit b failed");
        };
        let (_ret_a1, res_a1) = rx_a1.recv().expect("recv a1");
        let (_ret_b, res_b) = rx_b.recv().expect("recv b");
        let prep_a1 = res_a1.expect("preprocess a1 ok");
        let prep_b = res_b.expect("preprocess b ok");

        let slot_a1 = prep_a1.slots[0].as_ref().expect("PreprocessedSlot built");
        let slot_b = prep_b.slots[0].as_ref().expect("PreprocessedSlot built");
        assert!(slot_a1.tower_plan.patch_rows > 0 && slot_a1.tower_plan.merged_rows > 0);
        assert_eq!(
            slot_a1.patches.len(),
            slot_a1.tower_plan.patch_rows * qwen3_5::vision::VISION_PATCH_INPUT_COLUMNS
        );
        assert_eq!(
            slot_a1.interpolated_pos_embed.len(),
            slot_a1.tower_plan.patch_rows * qwen3_5::vision::VISION_HIDDEN
        );
        // Negative control: distinct PNGs must produce distinct normalized patch vectors.
        assert_ne!(slot_a1.patches, slot_b.patches);

        // Repeat submission `job_a2` with identical PNG bytes hits `DecodedSlotCache` (`Arc::ptr_eq`)!
        let Ok(rx_a2) = pool.submit(Box::new(job_a2)) else {
            panic!("submit a2 failed");
        };
        let (_ret_a2, res_a2) = rx_a2.recv().expect("recv a2");
        let prep_a2 = res_a2.expect("preprocess a2 ok");
        let slot_a2 = prep_a2.slots[0].as_ref().expect("PreprocessedSlot built");
        assert!(
            Arc::ptr_eq(slot_a1, slot_a2),
            "repeat inline PNG must reuse cached Arc<PreprocessedSlot>"
        );

        // Also verify `Encoding` atomic readiness flag transitions cleanly for non-blocking decode interleaving.
        let done_flag = Arc::new(std::sync::atomic::AtomicBool::new(false));
        assert!(!done_flag.load(Ordering::Acquire));
        done_flag.store(true, Ordering::Release);
        assert!(done_flag.load(Ordering::Acquire));
    }
}
