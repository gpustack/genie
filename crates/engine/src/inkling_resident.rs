//! Resident execution thread implementation for `Inkling2Loop` (`Inkling-2-Mini`).
//!
//! Owns the uploaded [`Inkling2Model`], optional [`dflash2::Drafter`], GPU
//! [`Sampler`], bounded LRU prefix snapshot cache, and macOS memory-pressure guard
//! on the engine's dedicated execution thread.

use std::any::Any;
use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::fmt;
use std::hash::{Hash, Hasher};
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use cache::cold::{
    ColdConfig, ColdEvent, ColdRestore, ColdTier, NamespaceDigest, RestorePoint,
    DEFAULT_QUEUE_BYTES,
};
use cache::{
    CacheConfig, GatedDelta as CacheGatedDelta, Namespace, Page, PageBacking, PageRef,
    PrefixCache as RadixPrefixCache, Snapshot as CacheSnapshot,
};
use dflash2::config::SelectorSoftcapMode;
use dflash2::model::{BatchContextCommit, BatchDraftLane, DrafterBatchScratch, PendingCommitSpec};
use dflash2::selector::{
    AcceptanceCalibration, CalibrationLabel, DraftTree, LookupAcceptance, LookupAgreement,
    LookupChain, LookupObservation, ScoredDraftTree, CALIBRATION_POSITIONS,
};
use dflash2::{
    Drafter, DrafterContext, DrafterContextSnapshot, DrafterScratch, TargetVocabulary,
    STANDALONE_DRAFTER_KERNELS,
};
use inkling2::model::{Inkling2GpuTreeBuffers, Inkling2GpuTreeCompaction, Inkling2GpuTreeLane};
use inkling2::{
    expand_image_placeholder_tokens, prepare_rgb_image, raw_image_digest, render_chat_prompt,
    ChatContentPart, ChatRenderOptions, ChatRole, ChatToolCall, ChatToolSpec, ChatTurn,
    ChatTurnContent, Inkling2BatchLane, Inkling2Config, Inkling2GpuSession, Inkling2KvConfig,
    Inkling2Model, Inkling2OpenOptions, Inkling2ShortConvCheckpoint, Inkling2TreeLane,
    Inkling2VisualOverride, Inkling2Weights, InklingSpecialTokenIds, InklingStreamAdapter,
    PreparedInklingImage, DEFAULT_MAX_MERGED_TOKENS, MODEL_TYPE, SCONV_TREE_SPEC_CAPACITY,
    TEXT_MODEL_TYPE,
};
use metal::dflash::WalkGate;
use metal::kv_pool::{KvPagePool, PhysicalPage};
use metal::nn::draft_select_tree::{
    encode_draft_select_tree, DraftSelectSoftcapMode, DraftSelectTreeLaneDesc,
    DraftSelectTreeShape, DraftSelectTreeWorkspace, SpecTreeRejectMeta, DRAFT_SELECT_MAX_NODES,
    DRAFT_SELECT_MAX_POSITIONS, DRAFT_SELECT_MAX_TOP_K, DRAFT_SELECT_MAX_WIDTH,
    DRAFT_SELECT_TREE_KERNELS,
};
use metal::nn::{Buffer, GpuError};
use qwen3_5::generation::GenerationDefaults;
use qwen3_5::tokenizer::Tokenizer;
use qwen3_5::{CaptureGeometry as QwenCaptureGeometry, CapturePlan as QwenCapturePlan};
use sampling::verify_match::{verify_match, RowDraw, StopIds};
use sampling::Sampler;
use spec::{
    degrade, verify_tree_greedy_with_stops, Degraded, DeviceReport, Enablement, GateBytes,
    LaneVerifyInput, LookupIndex, LookupWindow, MemoryGate, VerifyBudget, VerifyBudgetConfig,
    VerifyCostRegime,
};

use crate::config::{EngineConfig, EngineOpenOptions, ExpertResidencyPolicy, SpeculativeConfig};
use crate::engine::{ContinuousIntake, Job, PrefixAffinity, Resident};
use crate::error::{invalid, EngineError, GenerationError};
use crate::expert_hotset::{
    init_hotset_tracker_and_prewarm, load_startup_hotset_profile, maybe_save_hotset,
    ExpertHotsetTracker,
};
use crate::info::EngineInfo;
use crate::memory_guard::{MemoryGuard, MemoryPressureLevel, MemoryPressureSource};
use crate::prefix_cache::{cold_refusal_is_ordinary, PrefixCacheConfig};
use crate::qwen3_5_resident::{thinking_budget_might_trigger, AsyncDecodeMode};
use crate::request::{
    ContentPart, GenerationRequest, Message, Role, ToolChoice, VisualKind, VisualSource,
};
use crate::sampling::{
    resolve_sampling_seed, SamplingOverrides, SamplingParams, SamplingResolution,
    SUFFIX_REPETITION_ALL,
};
use crate::speculative::{resolve_spec_reject_chain, to_spec_draft_steps};
use crate::stream::{FinishReason, Outcome};
use crate::thinking::{ThinkingBoundary, ThinkingBudgetState};

const CONFIG_FILE: &str = "config.json";
const TOKENIZER_FILE: &str = "tokenizer.json";
/// Interleaved prefill chunk size when active decode lanes are running concurrently,
/// bounding streaming inter-token latency (ITL).
const PREFILL_BLOCK_ROWS: usize = 512;
/// Minimum rows required for a long-KV (`>= 16K`) chunk to update the `ms/row`
/// EWMA; contended `64+`-row chunks continue updating while tiny deltas (`< 64`)
/// do not skew marginal per-row estimates.
const MIN_LONG_KV_EWMA_OBSERVATION_ROWS: usize = 256;
/// Target contended prefill chunk duration (ms) for 128-expert sparse MoE:
/// amortizes fixed per-chunk expert streaming across `256..=512` rows (`~130..210 ms`)
/// without stalling concurrent decode lanes or entering a sub-256-row MoE thrash loop.
const SPARSE_MOE_CONTENDED_DECODE_GAP_MS: f64 = 240.0;
const SPARSE_MOE_MIN_CONTENDED_ROWS: usize = 256;
const RENDERED_TOKEN_CACHE_CAPACITY: usize = 8;
/// Uncontended MoE prefill chunk size when no decode lanes are active and unified
/// memory pressure is normal (`2112` tokens keeps medium prompts in fewer weight
/// streaming passes while saturating `m128` TensorOps tiles per active expert).
const PREFILL_COLD_BLOCK_ROWS: usize = 2112;
const MAX_INTERMEDIATE_CHECKPOINTS: usize = 32;
const FALLBACK_CHECKPOINT_STRIDE: usize = 256;
const MIN_INTERMEDIATE_CHECKPOINT_GAP: usize = 256;
const MIN_END_MESSAGE_CHECKPOINT_GAP: usize = 128;
/// Cap total hot zero-copy KV page + `ShortConv` checkpoint bytes retained by
/// [`InklingPrefixCache`]'s Radix Tree so multi-turn and long-horizon (128K)
/// Peak RSS stays bounded within `resolve_auto_context`'s 16 GiB upper clamp
/// while holding multi-branch long-context prefixes without hot-tier thrashing.
const MAX_INKLING_PREFIX_CACHE_BYTES: usize = 16 * 1024 * 1024 * 1024;
const PREPARED_IMAGE_CACHE_BUDGET_BYTES: usize = 128 * 1024 * 1024;
const VISUAL_FEATURE_CACHE_BUDGET_BYTES: usize = 256 * 1024 * 1024;
const COLD_PAGE_MAGIC: [u8; 4] = *b"IKPG";
const COLD_PAGE_VERSION: u32 = 1;
const COLD_PAGE_HEADER_BYTES: usize = 20;
const COLD_PAGE_FLAG_HAS_GLOBAL: u8 = 1 << 0;
const COLD_PAGE_FLAG_HAS_LOCAL: u8 = 1 << 1;
const COLD_SHUTDOWN_FLUSH_TIMEOUT: Duration = Duration::from_secs(5);
const MAX_DEFERRED_COLD_PERSISTS: usize = 16;
const COLD_INCREMENTAL_REFRESH_STRIDE_TOKENS: usize = 16_384;
/// Maximum total verify rows that stay on the register-tiled `_m8` Indirect MoE GEMV
/// fast path across Apple8 and Apple10+ GPUs.
const FAST_INDIRECT_MOE_ROW_BUDGET: usize = 8;

/// Environment override (`GENIE_INKLING_SPEC_MAX_PROPOSALS`) tuning the default
/// single-lane proposal cap on Sparse-MoE `Inkling2Loop` targets when
/// `--speculative-max-proposals` is not explicitly set.
const INKLING_SPEC_MAX_PROPOSALS_ENV: &str = "GENIE_INKLING_SPEC_MAX_PROPOSALS";

/// Environment override (`GENIE_INKLING_SPEC_CUM_CONF`) tuning the default
/// cumulative path-confidence gate (`<= 0` disables) on Sparse-MoE `Inkling2Loop`
/// targets when `--speculative-confidence` is not explicitly set.
const INKLING_SPEC_CUM_CONF_ENV: &str = "GENIE_INKLING_SPEC_CUM_CONF";

/// Environment override (`GENIE_INKLING_SPEC_TREE=1`) opting into branching
/// `ScoredDraftTree` verification instead of calibrated linear-chain `VerifyBudget`.
const INKLING_SPEC_TREE_ENV: &str = "GENIE_INKLING_SPEC_TREE";

/// Environment override (`GENIE_INKLING_SPEC_1SYNC=0|false|off`) disabling the
/// single-command-buffer 1-sync/round GPU tree speculative pipeline.
const INKLING_SPEC_1SYNC_ENV: &str = "GENIE_INKLING_SPEC_1SYNC";

fn spec_tree_enabled() -> bool {
    std::env::var(INKLING_SPEC_TREE_ENV).ok().is_none_or(|v| {
        !matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "off"
        )
    })
}

fn spec_1sync_enabled() -> bool {
    std::env::var(INKLING_SPEC_1SYNC_ENV).ok().is_none_or(|v| {
        !matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "off"
        )
    })
}

/// Default `1x` Sparse-MoE proposal ceiling when not overridden on the CLI.
const DEFAULT_INKLING_SINGLE_LANE_MAX_PROPOSALS: usize = 7;

/// Maximum drafted proposals (`W = 16`, 1 anchor + 15 drafted nodes) for non-lookup
/// multi-child stochastic trees at `concurrency <= 2`.
const STOCHASTIC_BRANCH_MAX_NODES: usize = 15;

/// Maximum number of younger shorter prefills allowed to overtake a waiting
/// prefill before it becomes overdue and runs next.
const MAX_PREFILL_OVERTAKES: u32 = 3;

/// Resolve the per-lane speculative proposal cap for `num_lanes >= 2` chain fallback.
///
/// On non-TensorOps GPUs (`!supports_moe_tensor_gemm`, e.g. Apple8 M2 Ultra), capping
/// `num_lanes == 2` total verification rows to [`FAST_INDIRECT_MOE_ROW_BUDGET`] (`8`)
/// avoids Apple8's `9..=16` indirect-GEMV cliff. On Apple10+ TensorOps GPUs (`m16` tile),
/// `2x` up to `16` total rows runs in a single `BM = 16` TensorOps tile.
fn inkling_spec_max_proposals_for_lanes(
    num_lanes: usize,
    draftable_lanes: usize,
    base_max_proposals: usize,
    supports_moe_tensor_gemm: bool,
) -> usize {
    if num_lanes == 2 && !supports_moe_tensor_gemm {
        let anchor_only = num_lanes.saturating_sub(draftable_lanes);
        let per_draftable = FAST_INDIRECT_MOE_ROW_BUDGET
            .saturating_sub(anchor_only)
            .checked_div(draftable_lanes.max(1))
            .unwrap_or(1)
            .saturating_sub(1)
            .max(1);
        base_max_proposals.min(per_draftable)
    } else {
        base_max_proposals
    }
}

/// Plan ordered, page-aligned prefix checkpoint depths strictly after `restored`.
///
/// Captures chat message-end boundaries first (skipping boundaries too close to
/// `restored`, a previous candidate, or `final_depth` so micro-splits never add
/// extra 48-layer weight passes), then fills aligned periodic stride checkpoints
/// matching [`PREFILL_BLOCK_ROWS`] so long single-turn branching prompts reuse
/// prefix snapshots cleanly.
fn plan_inkling_checkpoint_depths(
    prompt_tokens: &[u32],
    end_message: Option<u32>,
    restored: usize,
    page_size: usize,
    max_intermediate: usize,
    stride: usize,
) -> Vec<usize> {
    if prompt_tokens.len() < 2 {
        return Vec::new();
    }
    let page = page_size.max(1);
    let reusable = prompt_tokens.len() - 1;
    let final_depth = (reusable / page) * page;
    if final_depth <= restored {
        return Vec::new();
    }

    let min_end_gap = (stride / 4).min(MIN_END_MESSAGE_CHECKPOINT_GAP).max(page);
    let min_tail_gap = (stride / 2).min(MIN_INTERMEDIATE_CHECKPOINT_GAP).max(page);

    let mut candidates = Vec::new();
    if let Some(end_msg) = end_message {
        for (idx, &tok) in prompt_tokens[..reusable].iter().enumerate().skip(restored) {
            if tok == end_msg {
                let aligned = ((idx + 1) / page) * page;
                let prev = candidates.last().copied().unwrap_or(restored);
                if aligned > restored
                    && aligned < final_depth
                    && aligned.saturating_sub(prev) >= min_end_gap
                    && final_depth.saturating_sub(aligned) >= min_tail_gap
                {
                    candidates.push(aligned);
                }
            }
        }
    }

    if stride > 0 && max_intermediate > 0 {
        let aligned_stride = (stride / page).max(1).saturating_mul(page);
        let last_boundary = candidates.last().copied().unwrap_or(restored);
        if final_depth.saturating_sub(last_boundary) > aligned_stride {
            let mut depth = ((last_boundary / aligned_stride) + 1).saturating_mul(aligned_stride);
            while depth < final_depth && final_depth.saturating_sub(depth) >= min_tail_gap {
                if depth > last_boundary && candidates.last() != Some(&depth) {
                    candidates.push(depth);
                }
                match depth.checked_add(aligned_stride) {
                    Some(next) => depth = next,
                    None => break,
                }
            }
        }
    }

    let mut depths = if max_intermediate == 0 {
        Vec::new()
    } else if candidates.len() <= max_intermediate {
        candidates
    } else {
        let mut selected = Vec::with_capacity(max_intermediate);
        selected.push(candidates[0]);
        if max_intermediate > 1 {
            let tail_start = candidates.len() - (max_intermediate - 1);
            selected.extend_from_slice(&candidates[tail_start..]);
        }
        selected
    };

    depths.push(final_depth);
    depths.sort_unstable();
    depths.dedup();
    depths
}

/// Detect whether `directory/config.json` declares an `Inkling2Loop` checkpoint.
pub(crate) fn is_inkling2_directory(directory: &Path) -> bool {
    let Ok(doc) = std::fs::read_to_string(directory.join(CONFIG_FILE)) else {
        return false;
    };
    let Ok(val) = serde_json::from_str::<serde_json::Value>(&doc) else {
        return false;
    };
    let top_type = val.get("model_type").and_then(serde_json::Value::as_str);
    if matches!(top_type, Some(MODEL_TYPE | TEXT_MODEL_TYPE)) {
        return true;
    }
    let text_type = val
        .get("text_config")
        .and_then(|t| t.get("model_type"))
        .and_then(serde_json::Value::as_str);
    matches!(text_type, Some(MODEL_TYPE | TEXT_MODEL_TYPE))
}

fn inkling_device_kernels() -> Vec<&'static str> {
    let merged = sampling::KERNELS
        .iter()
        .copied()
        .chain(sampling::ARGMAX_KERNELS.iter().copied())
        .chain(STANDALONE_DRAFTER_KERNELS.iter().copied())
        .chain(DRAFT_SELECT_TREE_KERNELS.iter().copied());
    let mut kernels = Vec::new();
    for name in merged {
        if !kernels.contains(&name) {
            kernels.push(name);
        }
    }
    kernels
}

fn decode_batch_enabled() -> bool {
    !metal::routing::KernelOverrides::from_env().disable_decode_batch
}

#[cfg(test)]
static TEST_EMITTED_TOKENS: std::sync::Mutex<Vec<(Vec<u32>, Vec<u32>)>> =
    std::sync::Mutex::new(Vec::new());

#[derive(Debug, Clone, Copy)]
struct PendingInklingCommit {
    slot_row_offset: usize,
    rows: usize,
    rotary_base: u64,
}

struct InklingSpecLane {
    context: DrafterContext,
    pending_commit: Option<PendingInklingCommit>,
}

impl InklingSpecLane {
    fn reset(&mut self) {
        self.context.committed = 0;
        self.pending_commit = None;
    }

    fn defer_commit(&mut self, slot_row_offset: usize, rows: usize, rotary_base: u64) {
        if rows > 0 {
            self.pending_commit = Some(PendingInklingCommit {
                slot_row_offset,
                rows,
                rotary_base,
            });
        }
    }

    fn synced_len(&self) -> usize {
        (self.context.committed as usize).saturating_add(self.pending_commit.map_or(0, |c| c.rows))
    }
}

const INKLING_PRIOR_CALIBRATION: AcceptanceCalibration = AcceptanceCalibration {
    slope: 0.70,
    intercepts: [0.0, -0.35, -0.80, -0.75, -0.75, -0.85, -0.45],
};
const SINGLE_LANE_PRIOR_CALIBRATION: AcceptanceCalibration = AcceptanceCalibration {
    slope: 0.57,
    intercepts: [0.0, -0.43, -0.61, -0.67, -0.73, -0.79, -0.66],
};
const INKLING_CALIBRATION_MAX_LABELS: usize = 4096;
const INKLING_CALIBRATION_REFIT_CYCLES: u64 = 16;
const INKLING_SINGLE_REFIT_CYCLES: u64 = 64;
const INKLING_STALE_DEPTH_CYCLES: u64 = 32;
const INKLING_STALE_DEPTH_RELAX_STEP: f32 = 0.05;

/// Rolling online MAP logistic calibration tracker regularized toward `prior`
/// (avoiding over-optimistic uncalibrated priors across multi-lane vs single-lane verify),
/// with mild stale-depth relaxation so transient bursts of hard prose cannot permanently
/// starve deep tree positions.
struct InklingCalibrationTracker {
    labels: Vec<dflash2::selector::CalibrationLabel>,
    cursor: usize,
    cycles: u64,
    refit_cycles: u64,
    max_drift: f32,
    prior: AcceptanceCalibration,
    current: AcceptanceCalibration,
    cycles_since_observed: [u64; dflash2::selector::CALIBRATION_POSITIONS],
    stale_relax_bonus: [f32; dflash2::selector::CALIBRATION_POSITIONS],
}

fn is_valid_cal_label(label: &dflash2::selector::CalibrationLabel) -> bool {
    label.position < dflash2::selector::CALIBRATION_POSITIONS
        && label.logit_q.is_finite()
        && label.cap.is_finite()
        && label.cap > 0.0
}

impl InklingCalibrationTracker {
    fn new(prior: AcceptanceCalibration, refit_cycles: u64, max_drift: f32) -> Self {
        Self {
            labels: Vec::with_capacity(INKLING_CALIBRATION_MAX_LABELS),
            cursor: 0,
            cycles: 0,
            refit_cycles: refit_cycles.max(1),
            max_drift: max_drift.max(0.0),
            prior,
            current: prior,
            cycles_since_observed: [0; dflash2::selector::CALIBRATION_POSITIONS],
            stale_relax_bonus: [0.0; dflash2::selector::CALIBRATION_POSITIONS],
        }
    }

    fn calibration(&self) -> AcceptanceCalibration {
        let mut cal = self.current;
        for pos in 0..dflash2::selector::CALIBRATION_POSITIONS {
            let bonus = self.stale_relax_bonus[pos];
            if bonus > 0.0 && cal.intercepts[pos] < self.prior.intercepts[pos] {
                cal.intercepts[pos] = (cal.intercepts[pos] + bonus).min(self.prior.intercepts[pos]);
            }
        }
        cal
    }

    fn observe_cycle(&mut self, cycle_labels: &[dflash2::selector::CalibrationLabel]) {
        let mut seen = [false; dflash2::selector::CALIBRATION_POSITIONS];
        for &label in cycle_labels {
            if !is_valid_cal_label(&label) {
                continue;
            }
            seen[label.position] = true;
            if self.labels.len() < INKLING_CALIBRATION_MAX_LABELS {
                self.labels.push(label);
            } else {
                self.labels[self.cursor] = label;
                self.cursor = (self.cursor + 1) % INKLING_CALIBRATION_MAX_LABELS;
            }
        }
        for (pos, &was_seen) in seen.iter().enumerate() {
            if was_seen {
                self.cycles_since_observed[pos] = 0;
                self.stale_relax_bonus[pos] = 0.0;
            } else {
                self.cycles_since_observed[pos] = self.cycles_since_observed[pos].saturating_add(1);
                if self.cycles_since_observed[pos] >= INKLING_STALE_DEPTH_CYCLES
                    && self.cycles_since_observed[pos].is_multiple_of(INKLING_STALE_DEPTH_CYCLES)
                {
                    self.stale_relax_bonus[pos] =
                        (self.stale_relax_bonus[pos] + INKLING_STALE_DEPTH_RELAX_STEP).min(2.0);
                }
            }
        }
        self.cycles = self.cycles.saturating_add(1);
        if self.cycles.is_multiple_of(self.refit_cycles) && !self.labels.is_empty() {
            let mut ordered = Vec::with_capacity(self.labels.len());
            if self.labels.len() == INKLING_CALIBRATION_MAX_LABELS && self.cursor > 0 {
                ordered.extend_from_slice(&self.labels[self.cursor..]);
                ordered.extend_from_slice(&self.labels[..self.cursor]);
            } else {
                ordered.extend_from_slice(&self.labels);
            }
            self.current =
                fit_inkling_calibration(&ordered, self.prior, self.current, self.max_drift);
        }
    }
}

#[allow(clippy::needless_range_loop)]
fn solve_inkling_cal_8(mut a: [[f64; 8]; 8], mut b: [f64; 8]) -> [f64; 8] {
    for col in 0..8 {
        let mut piv = col;
        let mut best = a[col][col].abs();
        for (row, a_row) in a.iter().enumerate().skip(col + 1) {
            let v = a_row[col].abs();
            if v > best {
                best = v;
                piv = row;
            }
        }
        if best <= 1.0e-12 {
            return [0.0; 8];
        }
        if piv != col {
            a.swap(col, piv);
            b.swap(col, piv);
        }
        let diag = a[col][col];
        for row in (col + 1)..8 {
            let f = a[row][col] / diag;
            a[row][col] = 0.0;
            for k in (col + 1)..8 {
                a[row][k] -= f * a[col][k];
            }
            b[row] -= f * b[col];
        }
    }
    let mut x = [0.0f64; 8];
    for row in (0..8).rev() {
        let mut s = b[row];
        for k in (row + 1)..8 {
            s -= a[row][k] * x[k];
        }
        x[row] = s / a[row][row];
    }
    x
}

#[allow(clippy::needless_range_loop)]
fn fit_inkling_calibration(
    labels: &[dflash2::selector::CalibrationLabel],
    prior_cal: AcceptanceCalibration,
    start: AcceptanceCalibration,
    max_drift: f32,
) -> AcceptanceCalibration {
    const POSITIONS: usize = dflash2::selector::CALIBRATION_POSITIONS;
    const PARAMS: usize = 1 + POSITIONS;
    const SLOPE_PREC: f64 = 6.0;
    const INTERCEPT_PREC: f64 = 14.0;

    let mut prior = [0.0f64; PARAMS];
    prior[0] = prior_cal.slope as f64;
    for p in 0..POSITIONS {
        prior[1 + p] = prior_cal.intercepts[p] as f64;
    }

    let mut theta = [0.0f64; PARAMS];
    theta[0] = start.slope as f64;
    for p in 0..POSITIONS {
        theta[1 + p] = start.intercepts[p] as f64;
    }

    let prior_prec = |idx: usize| -> f64 {
        if idx == 0 {
            SLOPE_PREC
        } else {
            INTERCEPT_PREC
        }
    };
    let is_capped = |label: &dflash2::selector::CalibrationLabel, z: f64| -> bool {
        if label.cap >= 1.0 {
            return false;
        }
        let c = (label.cap as f64).clamp(1.0e-6, 1.0 - 1.0e-6);
        z > (c / (1.0 - c)).ln()
    };
    let objective = |th: &[f64; PARAMS]| -> f64 {
        let mut val = 0.0f64;
        for label in labels {
            if !is_valid_cal_label(label) {
                continue;
            }
            let z = th[0] * (label.logit_q as f64) + th[1 + label.position];
            if is_capped(label, z) {
                let c = (label.cap as f64).clamp(1.0e-6, 1.0 - 1.0e-6);
                val -= if label.accepted { c.ln() } else { (-c).ln_1p() };
                continue;
            }
            let margin = if label.accepted { z } else { -z };
            val += if margin > 0.0 {
                (-margin).exp().ln_1p()
            } else {
                -margin + margin.exp().ln_1p()
            };
        }
        for i in 0..PARAMS {
            let diff = th[i] - prior[i];
            val += 0.5 * prior_prec(i) * diff * diff;
        }
        val
    };

    let mut current = objective(&theta);
    for _ in 0..16 {
        let mut grad = [0.0f64; PARAMS];
        let mut hess = [[0.0f64; PARAMS]; PARAMS];
        for label in labels {
            if !is_valid_cal_label(label) {
                continue;
            }
            let b = 1 + label.position;
            let feat = label.logit_q as f64;
            let z = theta[0] * feat + theta[b];
            if is_capped(label, z) {
                continue;
            }
            let p = 1.0 / (1.0 + (-z).exp());
            let res = p - if label.accepted { 1.0 } else { 0.0 };
            let w = p * (1.0 - p);
            grad[0] += res * feat;
            grad[b] += res;
            hess[0][0] += w * feat * feat;
            hess[0][b] += w * feat;
            hess[b][0] += w * feat;
            hess[b][b] += w;
        }
        for i in 0..PARAMS {
            let prec = prior_prec(i);
            grad[i] += prec * (theta[i] - prior[i]);
            hess[i][i] += prec;
        }
        let step = solve_inkling_cal_8(hess, grad);
        let mut scale = 1.0f64;
        let mut moved = false;
        let mut next = theta;
        let mut next_val = current;
        for _ in 0..24 {
            for i in 0..PARAMS {
                next[i] = theta[i] - scale * step[i];
            }
            let v = objective(&next);
            if v.is_finite() && v <= current {
                next_val = v;
                moved = true;
                break;
            }
            scale *= 0.5;
        }
        if !moved {
            break;
        }
        let max_delta = next
            .iter()
            .zip(theta.iter())
            .fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
        theta = next;
        current = next_val;
        if max_delta < 1.0e-6 {
            break;
        }
    }

    let mut intercepts = [0.0f32; POSITIONS];
    for p in 0..POSITIONS {
        let base = prior_cal.intercepts[p];
        intercepts[p] = (theta[1 + p] as f32).clamp(base - max_drift, base + max_drift);
    }
    let s_base = prior_cal.slope;
    AcceptanceCalibration {
        slope: (theta[0] as f32).clamp((s_base - max_drift).max(0.45), s_base + max_drift),
        intercepts,
    }
}

#[allow(clippy::large_enum_variant)]
enum InklingDraftedTree {
    Greedy {
        scored: Option<ScoredDraftTree>,
        tree: DraftTree,
        new_to_raw: Vec<usize>,
    },
    Stochastic {
        sampled: dflash2::SampledDraftTree,
    },
}

#[derive(Debug, Clone, Copy)]
struct LookupChainHint {
    match_tokens: usize,
    avail_len: usize,
    is_stochastic: bool,
}

/// Startup-measured target verify + drafter + global KV scan latencies (ms) at
/// canonical widths (`1x{4, 8, 10, 16}`, `2x{8, 10, 16}`, `BQ=32` vs `BQ=64`
/// global KV scan), replacing hand-tuned `attn_factor` / `moe_scale` ratios with
/// direct per-device hardware measurements.
#[derive(Debug, Clone, Copy)]
struct MeasuredStepCosts {
    w4_ms: f64,
    w8_ms: f64,
    w10_ms: f64,
    w16_ms: f64,
    pair_w8_ms: f64,
    pair_w10_ms: f64,
    pair_w16_ms: f64,
    drafter_1_ms: f64,
    drafter_2_ms: f64,
    gqa_ratio: usize,
    kv_ms_per_1k_bq32: f64,
    kv_ms_per_1k_bq64: f64,
}

impl MeasuredStepCosts {
    fn measure(
        model: &mut Inkling2Model,
        drafter: &Drafter,
        scratch: &mut DrafterScratch,
        max_concurrency: usize,
    ) -> Option<Self> {
        let t = &model.config().text;
        if t.num_hidden_layers < 8 || t.vocab_size == 0 {
            return None;
        }
        let vocab = t.vocab_size;
        let gqa_ratio = (t.num_attention_heads / t.num_key_value_heads.max(1)).max(1);

        let mut session0 = model.new_session_with_spec_capacity(16).ok()?;
        let seed_toks = [1u32, 2, 3, 4, 5, 6, 7, 8];
        let seed_par = [-1i32, 0, 1, 2, 3, 4, 5, 6];
        {
            let mut lanes = [Inkling2TreeLane {
                session: &mut session0,
                tokens: &seed_toks,
                parent: &seed_par,
            }];
            model.forward_trees_with(&mut lanes, |_, _| Ok(())).ok()?;
        }

        let mut time_width_1 = |w: usize| -> Option<f64> {
            let toks: Vec<u32> = (0..w).map(|r| (((r + 1) * 997) % vocab) as u32).collect();
            let par: Vec<i32> = (0..w)
                .map(|r| if r == 0 { -1 } else { (r - 1) as i32 })
                .collect();
            // 1 warmup + 3 timed runs, taking median to filter scheduler jitter.
            let mut samples = [0.0f64; 3];
            for rep in 0..4usize {
                let t0 = Instant::now();
                {
                    let mut lanes = [Inkling2TreeLane {
                        session: &mut session0,
                        tokens: &toks,
                        parent: &par,
                    }];
                    model.forward_trees_with(&mut lanes, |_, _| Ok(())).ok()?;
                }
                let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;
                session0.rewind_tail(w).ok()?;
                if rep > 0 {
                    samples[rep - 1] = elapsed_ms;
                }
            }
            samples.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            Some(samples[1].max(0.5))
        };

        let w4_ms = time_width_1(4)?;
        let w8_ms = time_width_1(8)?;
        let w10_ms = time_width_1(10)?;
        let w16_ms = time_width_1(16)?;

        // Measure 2-lane target verification costs directly when concurrency >= 2.
        let (pair_w8_ms, pair_w10_ms, pair_w16_ms) = if max_concurrency >= 2 {
            let mut session1 = model.new_session_with_spec_capacity(16).ok()?;
            {
                let mut lanes = [Inkling2TreeLane {
                    session: &mut session1,
                    tokens: &seed_toks,
                    parent: &seed_par,
                }];
                model.forward_trees_with(&mut lanes, |_, _| Ok(())).ok()?;
            }
            let mut time_width_2 = |w: usize| -> Option<f64> {
                let toks0: Vec<u32> = (0..w).map(|r| (((r + 1) * 997) % vocab) as u32).collect();
                let toks1: Vec<u32> = (0..w).map(|r| (((r + 101) * 997) % vocab) as u32).collect();
                let par: Vec<i32> = (0..w)
                    .map(|r| if r == 0 { -1 } else { (r - 1) as i32 })
                    .collect();
                let mut samples = [0.0f64; 3];
                for rep in 0..4usize {
                    let t0 = Instant::now();
                    {
                        let mut lanes = [
                            Inkling2TreeLane {
                                session: &mut session0,
                                tokens: &toks0,
                                parent: &par,
                            },
                            Inkling2TreeLane {
                                session: &mut session1,
                                tokens: &toks1,
                                parent: &par,
                            },
                        ];
                        model.forward_trees_with(&mut lanes, |_, _| Ok(())).ok()?;
                    }
                    let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;
                    session0.rewind_tail(w).ok()?;
                    session1.rewind_tail(w).ok()?;
                    if rep > 0 {
                        samples[rep - 1] = elapsed_ms;
                    }
                }
                samples.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                Some(samples[1].max(w8_ms))
            };
            (time_width_2(8)?, time_width_2(10)?, time_width_2(16)?)
        } else {
            (
                w16_ms,
                w16_ms + (w16_ms - w10_ms) * (4.0 / 6.0),
                w16_ms * 1.25,
            )
        };
        drop(session0);

        // Measure fixed per-round drafter latency (`drafter.forward` + `select_tree_scores`).
        let drafter_1_ms = (|| -> Option<f64> {
            let block_size = drafter.config().block_size.max(1);
            let draft_vocab = drafter.geometry().vocab_size;
            let ctx = drafter.new_context(model.device()).ok()?;
            let mut block_tokens = vec![1u32; block_size];
            block_tokens[0] = 2u32.min(draft_vocab.saturating_sub(1) as u32);
            scratch
                .write_validated_tokens(&block_tokens, draft_vocab)
                .ok()?;
            let target_vocab = TargetVocabulary::borrow_inkling2(model.vocabulary_ref());
            let mut samples = [0.0f64; 3];
            for rep in 0..4usize {
                let t0 = Instant::now();
                let enc = model.device().encode().ok()?;
                drafter
                    .forward(&enc, scratch, &ctx, &target_vocab, 0, block_size)
                    .ok()?;
                drafter.select_tree_scores(&enc, scratch).ok()?;
                enc.finish().ok()?;
                let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;
                if rep > 0 {
                    samples[rep - 1] = elapsed_ms;
                }
            }
            drop(ctx);
            samples.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            Some(samples[1].max(0.0))
        })()
        .unwrap_or(0.0);
        // 2-lane drafter executes 2 blocks in parallel; measure directly when possible,
        // otherwise scale modestly from 1-lane drafter overhead.
        let drafter_2_ms = drafter_1_ms * 1.18;

        // Measure global KV scan slopes directly at `W = 8` (`BQ = 32`) and `W = 16` (`BQ = 64`).
        let default_slope = if model.kv_format().element_bytes() >= 2 {
            0.060
        } else {
            0.035
        };
        let (kv_ms_per_1k_bq32, kv_ms_per_1k_bq64) = model
            .measure_verify_kv_slopes(8, 16)
            .unwrap_or((default_slope, default_slope));

        metal::log_debug!(
            metal::log::LogDomain::Speculative,
            model = inkling2::MODEL_TYPE,
            "step costs (measured): w4={w4_ms:.2}ms w8={w8_ms:.2}ms w10={w10_ms:.2}ms w16={w16_ms:.2}ms \
             pair=(2x8:{pair_w8_ms:.2}ms, 2x10:{pair_w10_ms:.2}ms, 2x16:{pair_w16_ms:.2}ms) \
             draft1={drafter_1_ms:.2}ms kv_slope=(bq32:{kv_ms_per_1k_bq32:.4}, bq64:{kv_ms_per_1k_bq64:.4} ms/1K)"
        );
        Some(Self {
            w4_ms,
            w8_ms,
            w10_ms,
            w16_ms,
            pair_w8_ms,
            pair_w10_ms,
            pair_w16_ms,
            drafter_1_ms,
            drafter_2_ms,
            gqa_ratio,
            kv_ms_per_1k_bq32,
            kv_ms_per_1k_bq64,
        })
    }

    #[inline]
    fn base_ms(&self, w: usize) -> f64 {
        let wf = w.max(1) as f64;
        if w <= 4 {
            let slope = ((self.w8_ms - self.w4_ms) / 4.0).max(0.0);
            (self.w4_ms - slope * (4.0 - wf)).max(self.w4_ms * 0.65)
        } else if w <= 8 {
            self.w4_ms + (self.w8_ms - self.w4_ms) * ((wf - 4.0) / 4.0)
        } else if w <= 10 {
            self.w8_ms + (self.w10_ms - self.w8_ms) * ((wf - 8.0) / 2.0)
        } else if w <= 16 {
            self.w10_ms + (self.w16_ms - self.w10_ms) * ((wf - 10.0) / 6.0)
        } else {
            let slope = ((self.w16_ms - self.w10_ms) / 6.0).max(0.0);
            self.w16_ms + slope * (wf - 16.0)
        }
    }

    #[inline]
    fn pair_base_ms(&self, total_rows: usize) -> f64 {
        let rf = total_rows.max(2) as f64;
        if total_rows <= 16 {
            let slope = ((self.pair_w8_ms - self.w8_ms) / 8.0).max(0.0);
            (self.pair_w8_ms - slope * (16.0 - rf)).max(self.w8_ms * 0.8)
        } else if total_rows <= 20 {
            self.pair_w8_ms + (self.pair_w10_ms - self.pair_w8_ms) * ((rf - 16.0) / 4.0)
        } else if total_rows <= 32 {
            self.pair_w10_ms + (self.pair_w16_ms - self.pair_w10_ms) * ((rf - 20.0) / 12.0)
        } else {
            let slope = ((self.pair_w16_ms - self.pair_w10_ms) / 12.0).max(0.0);
            self.pair_w16_ms + slope * (rf - 32.0)
        }
    }

    #[inline]
    fn kv_slope_for_width(&self, max_lane_w: usize, online_kv: Option<(f64, f64, usize)>) -> f64 {
        let use_bq64 = max_lane_w.saturating_mul(self.gqa_ratio.max(1)) > 32;
        let measured = if use_bq64 {
            self.kv_ms_per_1k_bq64
        } else {
            self.kv_ms_per_1k_bq32
        };
        let bq_ratio = if use_bq64 && self.kv_ms_per_1k_bq32 > 1.0e-6 {
            (self.kv_ms_per_1k_bq64 / self.kv_ms_per_1k_bq32).max(1.0)
        } else {
            1.0
        };
        if let Some((_, raw_slope, _)) = online_kv {
            (raw_slope * bq_ratio).clamp(measured * 0.75, measured * 1.50)
        } else {
            measured
        }
    }
}

struct InklingSpeculator {
    drafter: Drafter,
    qwen_capture: QwenCapturePlan,
    scratch: DrafterScratch,
    batch_scratch: Option<DrafterBatchScratch>,
    gpu_tree_ws: Option<DraftSelectTreeWorkspace>,
    measured_step_costs: Option<MeasuredStepCosts>,
    min_proposals: usize,
    max_proposals: usize,
    explicit_max_proposals: Option<usize>,
    single_lane_max_proposals: usize,
    confidence_threshold: Option<f32>,
    cumulative_confidence_gate: bool,
    lookup: LookupWindow,
    suffix_lookup_window: usize,
    lookup_acceptance: LookupAcceptance,
    mask_token_id: u32,
    tree_verify_supported: bool,
    calibration_tracker: InklingCalibrationTracker,
    single_lane_tracker: InklingCalibrationTracker,
    sampled_calibration_tracker: dflash2::selector::CalibrationTracker,
    ema_accept_succ: f32,
    ema_accept_trials: f32,
    verify_budget: VerifyBudget,
}

#[cfg(test)]
fn build_run_lookup_index(
    prompt_tokens: &[u32],
    max_tokens: Option<usize>,
    lookup_window: usize,
) -> LookupIndex {
    if lookup_window == 0 || max_tokens.is_some_and(|m| m <= 1) {
        return LookupIndex::with_window(0);
    }
    LookupIndex::from_tokens_with_window(prompt_tokens, lookup_window)
}

impl InklingSpeculator {
    fn open_and_attach(
        model: &mut Inkling2Model,
        spec_cfg: &SpeculativeConfig,
        context_limit: usize,
        max_concurrency: usize,
        preopened: Option<Drafter>,
    ) -> Result<Option<Self>, EngineError> {
        if spec_cfg.enablement == Enablement::Disabled {
            return Ok(None);
        }
        let attempt =
            Self::try_open_and_attach(model, spec_cfg, context_limit, max_concurrency, preopened);
        match attempt {
            Ok(spec) => Ok(Some(spec)),
            Err(err) if spec_cfg.fail_open => {
                model.clear_capture();
                metal::log_warn!(
                    metal::log::LogDomain::Speculative,
                    model = inkling2::MODEL_TYPE,
                    "drafter skipped ({}): {err}",
                    spec_cfg.drafter.display()
                );
                Ok(None)
            }
            Err(err) => Err(err),
        }
    }

    fn try_open_and_attach(
        model: &mut Inkling2Model,
        spec_cfg: &SpeculativeConfig,
        context_limit: usize,
        max_concurrency: usize,
        preopened: Option<Drafter>,
    ) -> Result<Self, EngineError> {
        let mut drafter = match preopened {
            Some(d) => d,
            None => {
                Drafter::open(&spec_cfg.drafter).map_err(|e| EngineError::Model(e.to_string()))?
            }
        };
        let dcfg = drafter.config().clone();
        let tcfg = &model.config().text;

        if dcfg.hidden_size != tcfg.hidden_size {
            return Err(EngineError::Model(format!(
                "drafter hidden_size ({}) disagrees with Inkling2 hidden_size ({})",
                dcfg.hidden_size, tcfg.hidden_size
            )));
        }
        if dcfg.vocab_size != tcfg.vocab_size {
            return Err(EngineError::Model(format!(
                "drafter vocab_size ({}) disagrees with Inkling2 vocab_size ({})",
                dcfg.vocab_size, tcfg.vocab_size
            )));
        }
        let mask_token_id = dcfg.mask_token_id;
        if (mask_token_id as usize) >= tcfg.vocab_size {
            return Err(EngineError::Model(format!(
                "drafter mask_token_id ({mask_token_id}) exceeds Inkling2 vocab_size ({})",
                tcfg.vocab_size
            )));
        }

        let total_visits = model
            .schedule()
            .total_virtual_layers()
            .map_err(|e| EngineError::Model(e.to_string()))?;
        for &visit_id in &dcfg.target_layer_ids {
            if visit_id > total_visits {
                return Err(EngineError::Model(format!(
                    "drafter target_layer_id {visit_id} exceeds Inkling2 virtual visits {total_visits}"
                )));
            }
        }

        let planned_drafter = drafter
            .planned_resident_bytes()
            .map_err(|e| EngineError::Model(e.to_string()))?;
        if let Some(budget) = spec_cfg.memory_budget_bytes {
            if planned_drafter > budget {
                return Err(EngineError::Model(format!(
                    "drafter needs {planned_drafter} resident bytes, exceeding configured memory_budget_bytes {budget}"
                )));
            }
        }

        let verify_cap = dcfg
            .verify_rows()
            .max(metal::nn::loop_ops::MAX_SHORTCONV_BATCHED_ROWS)
            .saturating_mul(max_concurrency.clamp(1, spec::MAX_VERIFY_LANES));
        let capture_rows =
            (PREFILL_COLD_BLOCK_ROWS + 2 * crate::engine::GROUP_LIMIT).max(verify_cap);
        let capture_bytes = ((dcfg.target_layer_ids.len() + 1) as u64)
            .saturating_mul(capture_rows as u64)
            .saturating_mul(tcfg.hidden_size as u64)
            .saturating_mul(4);
        let global_visits = (0..total_visits)
            .filter(|&v| {
                model
                    .schedule()
                    .physical_layer(v)
                    .map(|p| !tcfg.is_local_layer(p))
                    .unwrap_or(false)
            })
            .count();
        let local_visits = total_visits.saturating_sub(global_visits);
        let kv_elem_bytes = model.kv_format().element_bytes() as u64;
        let kv_scale_per_tok = if model.kv_format() == metal::kv_pool::KvFormat::Int8 {
            (tcfg.num_key_value_heads as u64).saturating_mul(8)
        } else {
            0
        };
        let row_kv_bytes = (tcfg.kv_dim() as u64)
            .saturating_mul(2 * kv_elem_bytes)
            .saturating_add(kv_scale_per_tok);
        let swa_bytes = (local_visits as u64)
            .saturating_mul(tcfg.sliding_window_size as u64)
            .saturating_mul(row_kv_bytes);
        let global_kv_bytes = (global_visits as u64)
            .saturating_mul(context_limit as u64)
            .saturating_mul(row_kv_bytes);
        let gate_bytes = GateBytes {
            drafter: (planned_drafter as u64).saturating_add(capture_bytes),
            target: model.resident_weight_bytes() as u64,
            kv_cache: swa_bytes.saturating_add(global_kv_bytes),
        };
        let dev_report = DeviceReport {
            max_working_set_bytes: model.device().recommended_max_working_set_bytes(),
        };
        let forced = spec::gate::forced_by_environment();
        let decision = MemoryGate::new().evaluate(&gate_bytes, &dev_report, forced);
        if !decision.admitted {
            return Err(EngineError::Device(format!(
                "speculative drafter needs {} bytes (including {} bytes headroom) vs {} bytes recommended working set",
                decision.required, decision.headroom_bytes, decision.available
            )));
        }

        let qwen_geom = QwenCaptureGeometry::checked(
            &dcfg.target_layer_ids,
            capture_rows,
            tcfg.hidden_size,
            total_visits + 1,
        )
        .map_err(|e| EngineError::Model(e.to_string()))?;
        let qwen_capture = QwenCapturePlan::allocate(model.device(), qwen_geom)
            .map_err(|e| EngineError::Device(e.to_string()))?;
        let mut shared_slots = Vec::with_capacity(qwen_capture.slots().len());
        for slot in qwen_capture.slots() {
            shared_slots.push(
                model
                    .device()
                    .buffer_view(slot, 0, slot.len())
                    .map_err(|e| EngineError::Device(e.to_string()))?,
            );
        }
        model
            .configure_external_capture_slots(&dcfg.target_layer_ids, capture_rows, shared_slots)
            .map_err(|e| EngineError::Device(e.to_string()))?;
        drafter
            .upload(model.device())
            .map_err(|e| EngineError::Device(e.to_string()))?;
        let mut scratch = drafter
            .new_scratch(model.device())
            .map_err(|e| EngineError::Device(e.to_string()))?;

        let tree_hard_cap = metal::nn::loop_ops::MAX_SHORTCONV_BATCHED_ROWS - 1;
        let max_prop_cap = dcfg.max_proposals().max(1);
        let max_proposals = spec_cfg
            .max_proposals
            .map_or(max_prop_cap, |m| m.min(max_prop_cap));
        let single_lane_max_proposals = match spec_cfg.max_proposals {
            Some(m) => m.min(tree_hard_cap),
            None => {
                let env_cap = std::env::var(INKLING_SPEC_MAX_PROPOSALS_ENV)
                    .ok()
                    .and_then(|s| s.trim().parse::<usize>().ok())
                    .filter(|&v| v > 0);
                let default_cap = if dcfg.block_size >= 8 {
                    DEFAULT_INKLING_SINGLE_LANE_MAX_PROPOSALS
                } else {
                    max_proposals
                };
                env_cap.unwrap_or(default_cap).min(max_proposals)
            }
        };
        let (confidence_threshold, cumulative_confidence_gate) = match spec_cfg.confidence_threshold
        {
            Some(t) => (Some(t), false),
            None => {
                let env_cum = std::env::var(INKLING_SPEC_CUM_CONF_ENV)
                    .ok()
                    .and_then(|s| s.trim().parse::<f32>().ok());
                match env_cum {
                    Some(v) if v.is_finite() && v > 0.0 => (Some(v), true),
                    _ => (None, false),
                }
            }
        };
        let tree_verify_supported = model.supports_tree_verify();
        let has_moe_tensor = model.device().supports_moe_tensor_gemm();
        let w4a8_active = model.activation_format().uses_w4a8_prefill()
            && model.device().supports_w4a8_tensor_matmul()
            && model.config().text.hidden_size < 512;
        let max_tree_nodes = match spec_cfg.max_proposals {
            Some(explicit) if spec_tree_enabled() && tree_verify_supported => {
                explicit.min(tree_hard_cap)
            }
            _ if spec_tree_enabled()
                && tree_verify_supported
                && has_moe_tensor
                && std::env::var_os(INKLING_SPEC_MAX_PROPOSALS_ENV).is_none()
                && dcfg.block_size >= 8 =>
            {
                tree_hard_cap
            }
            _ => single_lane_max_proposals.max(max_proposals),
        };
        let eff_max_proposals = max_proposals.max(max_tree_nodes);
        let min_proposals = if eff_max_proposals == 0 {
            1
        } else {
            spec_cfg.min_proposals.clamp(1, eff_max_proposals)
        };
        let lookup = LookupWindow::new(spec_cfg.lookup.window, eff_max_proposals.max(1));
        let regime = if has_moe_tensor {
            VerifyCostRegime::looped_moe_128_top8_tensor(w4a8_active)
        } else {
            VerifyCostRegime::looped_moe_128_top8(w4a8_active)
        };
        let verify_budget = VerifyBudget::new(VerifyBudgetConfig {
            max_lanes: max_concurrency.clamp(1, spec::MAX_VERIFY_LANES),
            max_lane_proposals: max_tree_nodes.max(1),
            max_total_rows: capture_rows
                .min(spec::MAX_VERIFY_LANES * metal::nn::loop_ops::MAX_SHORTCONV_BATCHED_ROWS),
            draft_overhead_ratio: if has_moe_tensor { 0.14 } else { 0.15 },
            min_node_probability: if has_moe_tensor { 0.04 } else { 0.10 },
            regime,
        });

        let gpu_tree_ws = if model.device().supports_draft_select_tree()
            && model.device().supports_pack_relpos_gpu_tree_inputs()
        {
            let ws_lanes = max_concurrency.clamp(1, spec::MAX_VERIFY_LANES);
            Some(
                DraftSelectTreeWorkspace::new(model.device(), ws_lanes)
                    .map_err(|e| EngineError::Device(e.to_string()))?,
            )
        } else {
            None
        };

        let measured_step_costs = if tree_verify_supported {
            MeasuredStepCosts::measure(model, &drafter, &mut scratch, max_concurrency)
        } else {
            None
        };

        Ok(Self {
            drafter,
            qwen_capture,
            scratch,
            batch_scratch: None,
            gpu_tree_ws,
            measured_step_costs,
            min_proposals,
            max_proposals,
            explicit_max_proposals: spec_cfg.max_proposals,
            single_lane_max_proposals,
            confidence_threshold,
            cumulative_confidence_gate,
            lookup,
            suffix_lookup_window: spec_cfg.suffix_lookup_window(),
            lookup_acceptance: LookupAcceptance::new(),
            mask_token_id,
            tree_verify_supported,
            calibration_tracker: InklingCalibrationTracker::new(
                INKLING_PRIOR_CALIBRATION,
                INKLING_CALIBRATION_REFIT_CYCLES,
                0.15,
            ),
            single_lane_tracker: InklingCalibrationTracker::new(
                SINGLE_LANE_PRIOR_CALIBRATION,
                INKLING_SINGLE_REFIT_CYCLES,
                0.02,
            ),
            sampled_calibration_tracker: dflash2::selector::CalibrationTracker::new(),
            ema_accept_succ: 3.0,
            ema_accept_trials: 4.0,
            verify_budget,
        })
    }

    fn ensure_shared_capture_rows(
        &mut self,
        model: &mut Inkling2Model,
        min_rows: usize,
    ) -> Result<(), EngineError> {
        let cur_rows = self.qwen_capture.rows();
        if min_rows <= cur_rows
            && model
                .capture_plan()
                .is_some_and(|c| c.max_rows() == cur_rows)
        {
            return Ok(());
        }
        let next_rows = min_rows.max(cur_rows + 1).div_ceil(128) * 128;
        let total_visits = model
            .schedule()
            .total_virtual_layers()
            .map_err(|e| EngineError::Model(e.to_string()))?;
        let geom = QwenCaptureGeometry::checked(
            self.qwen_capture.layers(),
            next_rows,
            self.qwen_capture.width(),
            total_visits + 1,
        )
        .map_err(|e| EngineError::Model(e.to_string()))?;
        let new_plan = QwenCapturePlan::allocate(model.device(), geom)
            .map_err(|e| EngineError::Device(e.to_string()))?;
        let mut shared_slots = Vec::with_capacity(new_plan.slots().len());
        for slot in new_plan.slots() {
            shared_slots.push(
                model
                    .device()
                    .buffer_view(slot, 0, slot.len())
                    .map_err(|e| EngineError::Device(e.to_string()))?,
            );
        }
        model
            .configure_external_capture_slots(new_plan.layers(), next_rows, shared_slots)
            .map_err(|e| EngineError::Device(e.to_string()))?;
        self.qwen_capture = new_plan;
        Ok(())
    }

    fn active_calibration(&self) -> AcceptanceCalibration {
        self.calibration_tracker.calibration()
    }

    fn single_lane_calibration(&self) -> AcceptanceCalibration {
        self.single_lane_tracker.calibration()
    }

    fn observe_calibration_cycle(&mut self, labels: &[dflash2::selector::CalibrationLabel]) {
        self.calibration_tracker.observe_cycle(labels);
    }

    fn observe_single_lane_calibration_cycle(
        &mut self,
        labels: &[dflash2::selector::CalibrationLabel],
    ) {
        self.single_lane_tracker.observe_cycle(labels);
    }

    fn sampled_calibration(&self) -> AcceptanceCalibration {
        self.sampled_calibration_tracker.sampled_calibration()
    }

    fn observe_sampled_calibration_cycle(
        &mut self,
        labels: &[dflash2::selector::CalibrationLabel],
    ) {
        self.sampled_calibration_tracker
            .observe_sampled_cycle(labels);
    }

    /// Online `(base_step_ms, per_pass_ms_per_1k_kv, ref_rows)` measured by
    /// [`VerifyBudget`] when a positive KV-pass slope is available for `num_lanes`.
    fn online_kv_pass_cost(&self, num_lanes: usize) -> Option<(f64, f64, usize)> {
        let per_pass_ms = self.verify_budget.per_pass_ms_per_1k_kv();
        let base_step_ms = self.verify_budget.kv_pass_tracker().base_step_ms();
        if !per_pass_ms.is_finite()
            || per_pass_ms <= 0.0
            || !base_step_ms.is_finite()
            || base_step_ms <= 0.0
        {
            return None;
        }
        let ref_rows = (8 * num_lanes).clamp(num_lanes.max(1), 32);
        Some((base_step_ms, per_pass_ms, ref_rows))
    }

    fn new_lane(&self, device: &metal::nn::Device) -> Result<InklingSpecLane, GenerationError> {
        let context = self
            .drafter
            .new_context(device)
            .map_err(|e| GenerationError::Device(e.to_string()))?;
        Ok(InklingSpecLane {
            context,
            pending_commit: None,
        })
    }

    fn ensure_batch_scratch(
        &mut self,
        device: &metal::nn::Device,
        needed_lanes: usize,
    ) -> Result<&mut DrafterBatchScratch, GenerationError> {
        let needed = needed_lanes.max(2);
        if let Some(bs) = &mut self.batch_scratch {
            bs.ensure_lanes(
                device,
                &self.drafter.geometry(),
                self.drafter.selector_geometry(),
                needed,
            )
            .map_err(|e| GenerationError::Device(e.to_string()))?;
        } else {
            let bs = self
                .drafter
                .new_batch_scratch(device, needed)
                .map_err(|e| GenerationError::Device(e.to_string()))?;
            self.batch_scratch = Some(bs);
        }
        Ok(self.batch_scratch.as_mut().expect("allocated above"))
    }

    fn commit_captured_for_lane(
        &self,
        model: &Inkling2Model,
        lane: &mut InklingSpecLane,
        slot_row_offset: usize,
        rows: usize,
        rotary_base: u64,
    ) -> Result<(), GenerationError> {
        if rows == 0 {
            return Ok(());
        }
        let Some(cap) = model.capture_plan() else {
            return Err(GenerationError::Device(
                "missing Inkling2 capture plan for speculative commit".to_string(),
            ));
        };
        self.drafter
            .commit_captured_slots_batched(
                model.device(),
                &mut lane.context,
                cap.visit_ids(),
                cap.width(),
                cap.max_rows(),
                cap.slots(),
                slot_row_offset,
                rows,
                rotary_base,
            )
            .map_err(|e| GenerationError::Device(e.to_string()))
    }

    fn flush_pending_lanes(
        &mut self,
        model: &Inkling2Model,
        lanes: &mut [&mut InklingSpecLane],
    ) -> Result<(), GenerationError> {
        let mut no_compactions: [inkling2::Inkling2TreeCompaction<'_>; 0] = [];
        self.flush_compactions_and_pending_lanes(model, &mut no_compactions, lanes)
    }

    fn flush_compactions_and_pending_lanes(
        &mut self,
        model: &Inkling2Model,
        compactions: &mut [inkling2::Inkling2TreeCompaction<'_>],
        lanes: &mut [&mut InklingSpecLane],
    ) -> Result<(), GenerationError> {
        let block_size = self.drafter.config().block_size;
        let has_large_commit = lanes.iter().any(|l| {
            l.pending_commit
                .as_ref()
                .is_some_and(|c| c.rows > block_size)
        });
        let mut compactions_done = compactions.is_empty();
        if !compactions_done && has_large_commit {
            model
                .compact_accepted_trees(compactions)
                .map_err(map_model_error)?;
            compactions_done = true;
        }

        let mut small: Vec<(usize, PendingInklingCommit)> = Vec::new();
        for (idx, lane) in lanes.iter_mut().enumerate() {
            if let Some(c) = lane.pending_commit.take() {
                if c.rows > block_size {
                    self.commit_captured_for_lane(
                        model,
                        lane,
                        c.slot_row_offset,
                        c.rows,
                        c.rotary_base,
                    )?;
                } else if c.rows > 0 {
                    small.push((idx, c));
                }
            }
        }
        if small.is_empty() && compactions_done {
            return Ok(());
        }
        if small.is_empty() {
            return model
                .compact_accepted_trees(compactions)
                .map_err(map_model_error);
        }

        let Some(cap) = model.capture_plan() else {
            return Err(GenerationError::Device(
                "missing Inkling2 capture plan for speculative commit".to_string(),
            ));
        };

        if small.len() == 1 {
            let (idx, c) = small[0];
            let enc = model
                .device()
                .encode()
                .map_err(|e| GenerationError::Device(e.to_string()))?;
            let mut had_non_contig = false;
            let comp_res = if !compactions_done {
                match model.encode_compact_accepted_trees(&enc, compactions) {
                    Ok(flag) => {
                        had_non_contig = flag;
                        Ok(())
                    }
                    Err(e) => Err(map_model_error(e)),
                }
            } else {
                Ok(())
            };
            let res = comp_res.and_then(|()| {
                self.drafter
                    .encode_commit_captured_slots_small(
                        &enc,
                        &mut self.scratch,
                        &mut lanes[idx].context,
                        cap.visit_ids(),
                        cap.width(),
                        cap.max_rows(),
                        cap.slots(),
                        c.slot_row_offset,
                        c.rows,
                        c.rotary_base,
                    )
                    .map_err(|e| GenerationError::Device(e.to_string()))
            });
            let fin = enc.finish();
            res?;
            fin.map_err(|e| GenerationError::Device(e.to_string()))?;
            if !compactions_done {
                model
                    .finish_compact_accepted_trees(compactions, had_non_contig)
                    .map_err(map_model_error)?;
            }
            return Ok(());
        }

        // Batched multi-lane commit using `Drafter::flush_commits_batch` (reads
        // `capture_projection` + `kv_fused` weights once across all lanes!):
        if !compactions_done {
            model
                .compact_accepted_trees(compactions)
                .map_err(map_model_error)?;
        }
        let total_rows: usize = small.iter().map(|(_, c)| c.rows).sum();
        let needed_lanes = total_rows.div_ceil(block_size.max(1)).max(2);
        let _ = self.ensure_batch_scratch(model.device(), needed_lanes)?;
        let bs = self.batch_scratch.as_mut().expect("allocated above");
        let mut commit_mask = vec![None; lanes.len()];
        for (idx, c) in small {
            commit_mask[idx] = Some(PendingCommitSpec {
                slot_row_offset: c.slot_row_offset,
                rows: c.rows,
                rotary_base: c.rotary_base,
            });
        }
        let mut batch_commits = Vec::new();
        for (lane, spec_opt) in lanes.iter_mut().zip(commit_mask) {
            if let Some(commit) = spec_opt {
                batch_commits.push(BatchContextCommit {
                    context: &mut lane.context,
                    commit,
                });
            }
        }
        self.drafter
            .flush_commits_batch(model.device(), bs, &self.qwen_capture, &mut batch_commits)
            .map_err(|e| GenerationError::Device(e.to_string()))
    }

    fn fallback_or_truncate(
        &self,
        mut proposals: Vec<u32>,
        history: &[u32],
        cap: usize,
    ) -> Vec<u32> {
        if cap == 0 {
            return Vec::new();
        }
        if proposals.len() > cap {
            proposals.truncate(cap);
        }
        if proposals.len() >= self.min_proposals {
            return proposals;
        }
        match degrade(&self.lookup, history, history.len(), false) {
            Degraded::Verify(mut lookup) => {
                if lookup.tokens.len() > cap {
                    lookup.tokens.truncate(cap);
                }
                lookup.tokens
            }
            Degraded::SingleRow => Vec::new(),
        }
    }

    fn query_lookup_index(
        lookup_index: &LookupIndex,
        anchor: u32,
        cap: usize,
    ) -> Option<spec::SuffixMatch> {
        if cap == 0 || lookup_index.len() < spec::MIN_SUFFIX_MATCH_TOKENS {
            return None;
        }
        if lookup_index.tokens().last() == Some(&anchor) {
            lookup_index.longest_suffix_match(cap)
        } else {
            lookup_index.longest_suffix_match_with_anchor(anchor, cap)
        }
    }

    fn select_lookup_match_for_tree(
        lookup_index: &LookupIndex,
        anchor: u32,
        lookup_cap: usize,
        base_cap: usize,
        is_stochastic: bool,
        acceptance: &LookupAcceptance,
    ) -> (Option<spec::SuffixMatch>, bool) {
        let suffix_match = Self::query_lookup_index(lookup_index, anchor, lookup_cap).filter(|m| {
            m.match_tokens >= spec::MIN_SUFFIX_MATCH_TOKENS
                && acceptance.allows_lookup(is_stochastic, m.match_tokens)
        });
        let is_long_lookup = suffix_match.as_ref().is_some_and(|m| {
            m.proposals.len() > base_cap
                && acceptance.allows_wide_extension(is_stochastic, m.match_tokens)
        });
        (suffix_match, is_long_lookup)
    }

    fn observe_lookup_observations(&mut self, observations: &[LookupObservation]) {
        self.lookup_acceptance.observe_batch(observations);
        self.lookup_acceptance.tick_cycle();
    }

    #[allow(clippy::too_many_arguments)]
    fn draft_single_lane(
        &mut self,
        model: &Inkling2Model,
        lane: &mut InklingSpecLane,
        anchor: u32,
        rotary_pos: u64,
        history: &[u32],
        lookup_index: &LookupIndex,
        max_allowed: usize,
    ) -> Result<Vec<u32>, GenerationError> {
        let cap = self.single_lane_max_proposals.min(max_allowed);
        let block_size = self.drafter.config().block_size;
        if cap == 0 || block_size <= 1 {
            let mut slice = [lane];
            self.flush_pending_lanes(model, &mut slice)?;
            return Ok(Vec::new());
        }
        let vocab_size = self.drafter.geometry().vocab_size;
        if block_size <= 16 {
            let mut stack_tokens = [self.mask_token_id; 16];
            stack_tokens[0] = anchor;
            self.scratch
                .write_validated_tokens(&stack_tokens[..block_size], vocab_size)
                .map_err(|e| GenerationError::Device(e.to_string()))?;
        } else {
            let mut block_tokens = vec![self.mask_token_id; block_size];
            block_tokens[0] = anchor;
            self.scratch
                .write_validated_tokens(&block_tokens, vocab_size)
                .map_err(|e| GenerationError::Device(e.to_string()))?;
        }

        let pending = lane.pending_commit.take();
        if let Some(c) = pending {
            if c.rows > block_size {
                self.commit_captured_for_lane(
                    model,
                    lane,
                    c.slot_row_offset,
                    c.rows,
                    c.rotary_base,
                )?;
            }
        }

        let vocab = TargetVocabulary::borrow_inkling2(model.vocabulary_ref());
        let gate = match self.confidence_threshold {
            Some(t) => WalkGate::stopping_at(t),
            None => WalkGate::OFF,
        };
        let cumulative_gate = self.cumulative_confidence_gate;
        let enc = model
            .device()
            .encode()
            .map_err(|e| GenerationError::Device(e.to_string()))?;
        let commit_res = if let Some(c) = pending.filter(|c| c.rows <= block_size) {
            let Some(cap_plan) = model.capture_plan() else {
                let _ = enc.finish();
                return Err(GenerationError::Device(
                    "missing Inkling2 capture plan for speculative commit".to_string(),
                ));
            };
            self.drafter.encode_commit_captured_slots_small(
                &enc,
                &mut self.scratch,
                &mut lane.context,
                cap_plan.visit_ids(),
                cap_plan.width(),
                cap_plan.max_rows(),
                cap_plan.slots(),
                c.slot_row_offset,
                c.rows,
                c.rotary_base,
            )
        } else {
            Ok(())
        };
        let fwd = commit_res
            .and_then(|()| {
                self.drafter.forward(
                    &enc,
                    &mut self.scratch,
                    &lane.context,
                    &vocab,
                    rotary_pos,
                    block_size,
                )
            })
            .and_then(|()| {
                self.drafter
                    .select_with_gate(&enc, &self.scratch, gate, cumulative_gate)
            });
        let fin = enc.finish();
        fwd.map_err(|e| GenerationError::Device(e.to_string()))?;
        fin.map_err(|e| GenerationError::Device(e.to_string()))?;

        let mut tokens = self
            .drafter
            .read_selected_tokens(&self.scratch)
            .map_err(|e| GenerationError::Device(e.to_string()))?;
        if self.cumulative_confidence_gate && history.len() > spec::MIN_SUFFIX_MATCH_TOKENS {
            let ext_cap = self.max_proposals.min(max_allowed);
            if tokens.len() < ext_cap {
                if let Some(m) = Self::query_lookup_index(lookup_index, anchor, ext_cap) {
                    if self.lookup_acceptance.allows_lookup(false, m.match_tokens)
                        && m.proposals.len() > tokens.len()
                        && m.proposals.starts_with(&tokens)
                    {
                        let cur_len = tokens.len();
                        let max_len = m.proposals.len().min(ext_cap);
                        let base_w = 1 + cur_len;
                        let base_gain = 1.0 + cur_len as f64;
                        let base_cost = f64::from(Self::single_lane_linear_round_cost_for_kv(
                            base_w,
                            history.len(),
                        ))
                        .max(1.0e-6);
                        let prefix_surv = (0..cur_len).fold(1.0f64, |acc, d| {
                            acc * f64::from(self.lookup_acceptance.rate(
                                false,
                                m.match_tokens,
                                d,
                                LookupAgreement::Top,
                            ))
                            .clamp(1.0e-4, 1.0)
                        });
                        let mut best_len = cur_len;
                        let mut best_tps = base_gain / base_cost;
                        for cand_len in (cur_len + 1)..=max_len {
                            let marg = self.lookup_acceptance.marginal_chain_gain_above(
                                false,
                                m.match_tokens,
                                max_len,
                                base_w,
                                1 + cand_len,
                            ) / prefix_surv.max(1.0e-4);
                            let cand_gain = (base_gain + marg).min(1.0 + cand_len as f64);
                            let cand_cost = f64::from(Self::single_lane_linear_round_cost_for_kv(
                                1 + cand_len,
                                history.len(),
                            ))
                            .max(1.0e-6);
                            let tps = cand_gain / cand_cost;
                            if tps > best_tps {
                                best_tps = tps;
                                best_len = cand_len;
                            }
                        }
                        if best_len > cur_len {
                            tokens.extend_from_slice(&m.proposals[cur_len..best_len]);
                            return Ok(self.fallback_or_truncate(tokens, history, ext_cap));
                        }
                    }
                }
            }
        }
        Ok(self.fallback_or_truncate(tokens, history, cap))
    }

    /// Draft speculative chains across `2..=N` lanes in one batched DFlash2 forward,
    /// fusing deferred context commits into the same Metal command buffer.
    fn draft_lanes_batch(
        &mut self,
        model: &Inkling2Model,
        extra_commits: &mut [BatchContextCommit<'_>],
        requests: &mut [(&mut InklingSpecLane, u32, u64, &[u32], usize)],
    ) -> Result<Vec<Vec<u32>>, GenerationError> {
        let block_size = self.drafter.config().block_size;
        if requests.is_empty() || block_size <= 1 {
            return Ok(vec![Vec::new(); requests.len()]);
        }

        let _ = self.ensure_batch_scratch(model.device(), requests.len())?;
        let mask_id = self.mask_token_id;
        let lane_tokens: Vec<Vec<u32>> = requests
            .iter()
            .map(|&(_, anchor, _, _, _)| {
                let mut v = vec![mask_id; block_size];
                v[0] = anchor;
                v
            })
            .collect();

        let gate = match self.confidence_threshold {
            Some(t) => WalkGate::stopping_at(t),
            None => WalkGate::OFF,
        };
        let cumulative_gate = self.cumulative_confidence_gate;
        let vocab = TargetVocabulary::borrow_inkling2(model.vocabulary_ref());
        let raw_chains = {
            let bs = self.batch_scratch.as_mut().expect("allocated above");
            let mut batch_lanes: Vec<BatchDraftLane<'_>> = requests
                .iter_mut()
                .zip(lane_tokens.iter())
                .map(|((lane, _, rpos, _, _), toks)| {
                    let pending_commit = lane.pending_commit.take().map(|c| PendingCommitSpec {
                        slot_row_offset: c.slot_row_offset,
                        rows: c.rows,
                        rotary_base: c.rotary_base,
                    });
                    BatchDraftLane {
                        context: &mut lane.context,
                        pending_commit,
                        tokens: toks,
                        rotary_position: *rpos,
                        allow_vocab_subset: false,
                    }
                })
                .collect();
            self.drafter
                .commit_and_draft_chains_batch_configured(
                    bs,
                    Some(&self.qwen_capture),
                    extra_commits,
                    &mut batch_lanes,
                    &vocab,
                    gate,
                    cumulative_gate,
                )
                .map_err(|e| GenerationError::Device(e.to_string()))?
        };

        let mut out = Vec::with_capacity(requests.len());
        for (raw, &(_, _, _, history, max_allowed)) in raw_chains.into_iter().zip(requests.iter()) {
            let cap = self.max_proposals.min(max_allowed);
            out.push(self.fallback_or_truncate(raw, history, cap));
        }
        Ok(out)
    }

    fn build_calibrated_chain_candidates(
        &self,
        mut tokens: Vec<u32>,
        confs: &[f32],
        anchor: u32,
        lookup_index: &LookupIndex,
        cap: usize,
        cal: AcceptanceCalibration,
    ) -> (Vec<u32>, Vec<f32>, Vec<Option<f32>>) {
        if cap == 0 {
            return (Vec::new(), Vec::new(), Vec::new());
        }
        if tokens.len() > cap {
            tokens.truncate(cap);
        }
        let n_conf = tokens.len().min(confs.len());
        let mut cum = 1.0f32;
        let mut estimates = Vec::with_capacity(cap);
        let mut step_logits = Vec::with_capacity(cap);
        for (pos, &q) in confs[..n_conf].iter().enumerate() {
            let qc = if q.is_finite() {
                q.clamp(1.0e-6, 1.0 - 1.0e-6)
            } else {
                1.0e-6
            };
            let lq = (qc / (1.0 - qc)).ln();
            let p_step = cal.estimate(qc, pos).clamp(0.0, 1.0);
            cum *= p_step;
            estimates.push(cum);
            step_logits.push(Some(lq));
        }
        while estimates.len() < tokens.len() {
            cum *= 0.5;
            estimates.push(cum);
            step_logits.push(None);
        }

        if let Some(m) = Self::query_lookup_index(lookup_index, anchor, cap) {
            if self.lookup_acceptance.allows_lookup(false, m.match_tokens)
                && !m.proposals.is_empty()
            {
                let common = tokens
                    .iter()
                    .zip(m.proposals.iter())
                    .take_while(|(a, b)| a == b)
                    .count();
                for (pos, est) in estimates.iter_mut().enumerate().take(common) {
                    let lk_surv = 0.94f32.powi((pos + 1) as i32);
                    if lk_surv > *est {
                        *est = lk_surv;
                        // Exclude lookup-boosted verbatim edges from neural calibration.
                        step_logits[pos] = None;
                    }
                }
                if common == tokens.len() && m.proposals.len() > tokens.len() {
                    let extra_end = m.proposals.len().min(cap);
                    for (pos, &tok) in m
                        .proposals
                        .iter()
                        .enumerate()
                        .take(extra_end)
                        .skip(tokens.len())
                    {
                        tokens.push(tok);
                        estimates.push(0.92f32.powi((pos + 1) as i32));
                        step_logits.push(None);
                    }
                }
            }
        }
        (tokens, estimates, step_logits)
    }

    fn collect_chain_calibration_labels(
        step_logits: &[Option<f32>],
        proposed_len: usize,
        accepted: usize,
        out: &mut Vec<dflash2::selector::CalibrationLabel>,
    ) {
        if proposed_len == 0 || step_logits.is_empty() {
            return;
        }
        let end = accepted
            .saturating_add(1)
            .min(proposed_len)
            .min(step_logits.len())
            .min(dflash2::selector::CALIBRATION_POSITIONS);
        for (pos, lq_opt) in step_logits.iter().enumerate().take(end) {
            if let Some(logit_q) = *lq_opt {
                out.push(dflash2::selector::CalibrationLabel {
                    position: pos,
                    logit_q,
                    accepted: pos < accepted,
                    cap: 1.0,
                });
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn draft_calibrated_single_lane(
        &mut self,
        model: &Inkling2Model,
        lane: &mut InklingSpecLane,
        anchor: u32,
        rotary_pos: u64,
        history: &[u32],
        lookup_index: &LookupIndex,
        max_allowed: usize,
        remaining_tokens: Option<usize>,
    ) -> Result<(Vec<u32>, Vec<Option<f32>>), GenerationError> {
        let cand_cap = self
            .verify_budget
            .max_candidate_proposals_per_lane(1)
            .min(self.single_lane_max_proposals)
            .min(max_allowed);
        let block_size = self.drafter.config().block_size;
        if cand_cap == 0 || block_size <= 1 {
            let mut slice = [lane];
            self.flush_pending_lanes(model, &mut slice)?;
            return Ok((Vec::new(), Vec::new()));
        }
        let vocab_size = self.drafter.geometry().vocab_size;
        if block_size <= 16 {
            let mut stack_tokens = [self.mask_token_id; 16];
            stack_tokens[0] = anchor;
            self.scratch
                .write_validated_tokens(&stack_tokens[..block_size], vocab_size)
                .map_err(|e| GenerationError::Device(e.to_string()))?;
        } else {
            let mut block_tokens = vec![self.mask_token_id; block_size];
            block_tokens[0] = anchor;
            self.scratch
                .write_validated_tokens(&block_tokens, vocab_size)
                .map_err(|e| GenerationError::Device(e.to_string()))?;
        }

        let pending = lane.pending_commit.take();
        if let Some(c) = pending {
            if c.rows > block_size {
                self.commit_captured_for_lane(
                    model,
                    lane,
                    c.slot_row_offset,
                    c.rows,
                    c.rotary_base,
                )?;
            }
        }

        let vocab = TargetVocabulary::borrow_inkling2(model.vocabulary_ref());
        let enc = model
            .device()
            .encode()
            .map_err(|e| GenerationError::Device(e.to_string()))?;
        let commit_res = if let Some(c) = pending.filter(|c| c.rows <= block_size) {
            let Some(cap_plan) = model.capture_plan() else {
                let _ = enc.finish();
                return Err(GenerationError::Device(
                    "missing Inkling2 capture plan for speculative commit".to_string(),
                ));
            };
            self.drafter.encode_commit_captured_slots_small(
                &enc,
                &mut self.scratch,
                &mut lane.context,
                cap_plan.visit_ids(),
                cap_plan.width(),
                cap_plan.max_rows(),
                cap_plan.slots(),
                c.slot_row_offset,
                c.rows,
                c.rotary_base,
            )
        } else {
            Ok(())
        };
        let fwd = commit_res
            .and_then(|()| {
                self.drafter.forward(
                    &enc,
                    &mut self.scratch,
                    &lane.context,
                    &vocab,
                    rotary_pos,
                    block_size,
                )
            })
            .and_then(|()| {
                self.drafter
                    .select_with_gate(&enc, &self.scratch, WalkGate::OFF, false)
            });
        let fin = enc.finish();
        fwd.map_err(|e| GenerationError::Device(e.to_string()))?;
        fin.map_err(|e| GenerationError::Device(e.to_string()))?;

        let raw_tokens = self
            .drafter
            .read_selected_tokens(&self.scratch)
            .map_err(|e| GenerationError::Device(e.to_string()))?;
        let conf_bytes = if raw_tokens.is_empty() {
            Vec::new()
        } else {
            self.scratch
                .select_confidence
                .read_range(0, raw_tokens.len() * 4)
                .map_err(|e| GenerationError::Device(e.to_string()))?
        };
        let confs: Vec<f32> = conf_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();

        let cal = self.active_calibration();
        let (mut tokens, estimates, mut step_logits) = self.build_calibrated_chain_candidates(
            raw_tokens,
            &confs,
            anchor,
            lookup_index,
            cand_cap,
            cal,
        );
        let plan = self.verify_budget.allocate(&[LaneVerifyInput {
            estimates: &estimates,
            max_proposals: cand_cap,
            remaining_tokens,
        }]);
        let keep = plan
            .proposals_per_lane
            .first()
            .copied()
            .unwrap_or(0)
            .min(tokens.len());
        if keep >= self.min_proposals {
            tokens.truncate(keep);
            step_logits.truncate(keep);
            return Ok((tokens, step_logits));
        }
        match degrade(&self.lookup, history, history.len(), false) {
            Degraded::Verify(mut lk) => {
                if lk.tokens.len() > cand_cap {
                    lk.tokens.truncate(cand_cap);
                }
                let n = lk.tokens.len();
                Ok((lk.tokens, vec![None; n]))
            }
            Degraded::SingleRow => Ok((Vec::new(), Vec::new())),
        }
    }

    #[allow(clippy::type_complexity)]
    fn draft_calibrated_lanes_batch(
        &mut self,
        model: &Inkling2Model,
        total_active_lanes: usize,
        extra_commits: &mut [BatchContextCommit<'_>],
        requests: &mut [(
            usize,
            &mut InklingSpecLane,
            u32,
            u64,
            &[u32],
            &LookupIndex,
            usize,
            Option<usize>,
        )],
        all_remaining: &[Option<usize>],
    ) -> Result<Vec<(Vec<u32>, Vec<Option<f32>>)>, GenerationError> {
        let block_size = self.drafter.config().block_size;
        if requests.is_empty() || block_size <= 1 {
            return Ok(vec![(Vec::new(), Vec::new()); total_active_lanes]);
        }

        let _ = self.ensure_batch_scratch(model.device(), requests.len())?;
        let cand_cap_global = self
            .verify_budget
            .max_candidate_proposals_per_lane(total_active_lanes)
            .min(self.max_proposals);
        let mask_id = self.mask_token_id;
        let lane_tokens: Vec<Vec<u32>> = requests
            .iter()
            .map(|&(_, _, anchor, _, _, _, _, _)| {
                let mut v = vec![mask_id; block_size];
                v[0] = anchor;
                v
            })
            .collect();

        let vocab = TargetVocabulary::borrow_inkling2(model.vocabulary_ref());
        let positions = self.drafter.selector_geometry().positions;
        let conf_stride = (positions * 4).div_ceil(16) * 16;
        let (raw_chains, conf_bytes) = {
            let bs = self.batch_scratch.as_mut().expect("allocated above");
            let mut batch_lanes: Vec<BatchDraftLane<'_>> = requests
                .iter_mut()
                .zip(lane_tokens.iter())
                .map(|((_, lane, _, rpos, _, _, _, _), toks)| {
                    let pending_commit = lane.pending_commit.take().map(|c| PendingCommitSpec {
                        slot_row_offset: c.slot_row_offset,
                        rows: c.rows,
                        rotary_base: c.rotary_base,
                    });
                    BatchDraftLane {
                        context: &mut lane.context,
                        pending_commit,
                        tokens: toks,
                        rotary_position: *rpos,
                        allow_vocab_subset: false,
                    }
                })
                .collect();
            let chains = self
                .drafter
                .commit_and_draft_chains_batch_configured(
                    bs,
                    Some(&self.qwen_capture),
                    extra_commits,
                    &mut batch_lanes,
                    &vocab,
                    WalkGate::OFF,
                    false,
                )
                .map_err(|e| GenerationError::Device(e.to_string()))?;
            let cb = bs
                .select_confidence
                .read_range(0, requests.len() * conf_stride)
                .map_err(|e| GenerationError::Device(e.to_string()))?;
            (chains, cb)
        };

        let cal = self.active_calibration();
        let mut cands_by_active: Vec<Option<(Vec<u32>, Vec<f32>, Vec<Option<f32>>, usize)>> =
            vec![None; total_active_lanes];
        let mut history_by_active: Vec<Option<(&[u32], usize)>> = vec![None; total_active_lanes];

        for (req_idx, (raw, &(act_idx, _, anchor, _, history, lookup_index, max_allowed, _))) in
            raw_chains.into_iter().zip(requests.iter()).enumerate()
        {
            let cap = cand_cap_global.min(max_allowed);
            let n_conf = raw.len().min(positions);
            let c_slice = &conf_bytes[req_idx * conf_stride..][..n_conf * 4];
            let confs: Vec<f32> = c_slice
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect();
            let (toks, ests, logits) =
                self.build_calibrated_chain_candidates(raw, &confs, anchor, lookup_index, cap, cal);
            cands_by_active[act_idx] = Some((toks, ests, logits, cap));
            history_by_active[act_idx] = Some((history, cap));
        }

        let budget_inputs: Vec<LaneVerifyInput<'_>> = (0..total_active_lanes)
            .map(|i| match &cands_by_active[i] {
                Some((_, ests, _, cap)) => LaneVerifyInput {
                    estimates: ests,
                    max_proposals: *cap,
                    remaining_tokens: all_remaining[i],
                },
                None => LaneVerifyInput {
                    estimates: &[],
                    max_proposals: 0,
                    remaining_tokens: all_remaining[i],
                },
            })
            .collect();
        let plan = self.verify_budget.allocate(&budget_inputs);

        let mut out = Vec::with_capacity(total_active_lanes);
        for i in 0..total_active_lanes {
            let keep = plan.proposals_per_lane.get(i).copied().unwrap_or(0);
            match cands_by_active[i].take() {
                Some((mut toks, _, mut logits, _)) if keep >= self.min_proposals => {
                    let k = keep.min(toks.len());
                    toks.truncate(k);
                    logits.truncate(k);
                    out.push((toks, logits));
                }
                Some(_) => {
                    if let Some((history, cap)) = history_by_active[i] {
                        match degrade(&self.lookup, history, history.len(), false) {
                            Degraded::Verify(mut lk) => {
                                let lk_cap = cap.min(2);
                                if lk.tokens.len() > lk_cap {
                                    lk.tokens.truncate(lk_cap);
                                }
                                let n = lk.tokens.len();
                                out.push((lk.tokens, vec![None; n]));
                            }
                            Degraded::SingleRow => out.push((Vec::new(), Vec::new())),
                        }
                    } else {
                        out.push((Vec::new(), Vec::new()));
                    }
                }
                None => out.push((Vec::new(), Vec::new())),
            }
        }
        Ok(out)
    }

    fn chain_to_linear_tree(anchor: u32, proposals: &[u32]) -> DraftTree {
        let w = 1 + proposals.len();
        let mut tokens = Vec::with_capacity(w);
        tokens.push(anchor);
        tokens.extend_from_slice(proposals);
        let parent: Vec<i32> = (0..w).map(|i| i as i32 - 1).collect();
        let depths: Vec<u32> = (0..w).map(|i| i as u32).collect();
        let mut children = vec![Vec::new(); w];
        for r in 1..w {
            children[r - 1].push(r);
        }
        DraftTree {
            tokens,
            parent,
            depths,
            children,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn draft_single_sampled_chain(
        &mut self,
        model: &Inkling2Model,
        session: &mut Inkling2GpuSession,
        mut pending_compaction: Option<PendingTreeCompaction>,
        lane: &mut InklingSpecLane,
        anchor: u32,
        rotary_pos: u64,
        max_allowed: usize,
        cfg: dflash2::DraftSampleConfig,
    ) -> Result<Option<dflash2::SampledDraftChain>, GenerationError> {
        let block_size = self.drafter.config().block_size;
        let cap = self
            .single_lane_max_proposals
            .min(max_allowed)
            .min(block_size.saturating_sub(1));
        if cap == 0 || block_size <= 1 {
            let mut slice = [lane];
            if let Some(ptc) = pending_compaction.take() {
                let mut single = [inkling2::Inkling2TreeCompaction {
                    session,
                    snapshot: &ptc.snapshot,
                    accepted_rows: &ptc.accepted_rows,
                    capture_row_offset: ptc.capture_row_offset,
                }];
                self.flush_compactions_and_pending_lanes(model, &mut single, &mut slice)?;
            } else {
                self.flush_pending_lanes(model, &mut slice)?;
            }
            return Ok(None);
        }

        let vocab_size = self.drafter.geometry().vocab_size;
        let mut block_tokens = vec![self.mask_token_id; block_size];
        block_tokens[0] = anchor;
        self.scratch
            .write_validated_tokens(&block_tokens, vocab_size)
            .map_err(|e| GenerationError::Device(e.to_string()))?;

        let pending = lane.pending_commit.take();
        if let Some(c) = pending {
            if c.rows > block_size {
                if let Some(ptc) = pending_compaction.take() {
                    model
                        .compact_accepted_tree(session, &ptc.snapshot, &ptc.accepted_rows)
                        .map_err(map_model_error)?;
                }
                self.commit_captured_for_lane(
                    model,
                    lane,
                    c.slot_row_offset,
                    c.rows,
                    c.rotary_base,
                )?;
            }
        }

        let vocab = TargetVocabulary::borrow_inkling2(model.vocabulary_ref());
        let enc = model
            .device()
            .encode()
            .map_err(|e| GenerationError::Device(e.to_string()))?;
        let mut had_non_contig = false;
        let comp_res: Result<(), GenerationError> = if let Some(ref ptc) = pending_compaction {
            let single = [inkling2::Inkling2TreeCompaction {
                session,
                snapshot: &ptc.snapshot,
                accepted_rows: &ptc.accepted_rows,
                capture_row_offset: ptc.capture_row_offset,
            }];
            match model.encode_compact_accepted_trees(&enc, &single) {
                Ok(flag) => {
                    had_non_contig = flag;
                    Ok(())
                }
                Err(e) => Err(map_model_error(e)),
            }
        } else {
            Ok(())
        };
        let commit_res = comp_res.and_then(|()| {
            if let Some(c) = pending.filter(|c| c.rows <= block_size) {
                let Some(cap_plan) = model.capture_plan() else {
                    return Err(GenerationError::Device(
                        "missing Inkling2 capture plan for speculative commit".to_string(),
                    ));
                };
                self.drafter
                    .encode_commit_captured_slots_small(
                        &enc,
                        &mut self.scratch,
                        &mut lane.context,
                        cap_plan.visit_ids(),
                        cap_plan.width(),
                        cap_plan.max_rows(),
                        cap_plan.slots(),
                        c.slot_row_offset,
                        c.rows,
                        c.rotary_base,
                    )
                    .map_err(|e| GenerationError::Device(e.to_string()))
            } else {
                Ok(())
            }
        });
        let fwd = commit_res
            .and_then(|()| {
                self.drafter
                    .forward(
                        &enc,
                        &mut self.scratch,
                        &lane.context,
                        &vocab,
                        rotary_pos,
                        block_size,
                    )
                    .map_err(|e| GenerationError::Device(e.to_string()))
            })
            .and_then(|()| {
                self.drafter
                    .select_tree_scores(&enc, &self.scratch)
                    .map_err(|e| GenerationError::Device(e.to_string()))
            });
        let fin = enc.finish();
        fwd?;
        fin.map_err(|e| GenerationError::Device(e.to_string()))?;
        if let Some(ptc) = pending_compaction.take() {
            let mut single = [inkling2::Inkling2TreeCompaction {
                session,
                snapshot: &ptc.snapshot,
                accepted_rows: &ptc.accepted_rows,
                capture_row_offset: ptc.capture_row_offset,
            }];
            model
                .finish_compact_accepted_trees(&mut single, had_non_contig)
                .map_err(map_model_error)?;
        }

        let chain = self
            .drafter
            .read_sampled_draft_chain(&self.scratch, anchor, cap, cfg)
            .map_err(|e| GenerationError::Device(e.to_string()))?;
        if chain.drafted() == 0 {
            return Ok(None);
        }
        Ok(Some(chain))
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn draft_single_scored_tree(
        &mut self,
        model: &Inkling2Model,
        session: &mut Inkling2GpuSession,
        mut pending_compaction: Option<PendingTreeCompaction>,
        lane: &mut InklingSpecLane,
        anchor: u32,
        rotary_pos: u64,
        history: &[u32],
        lookup_index: &LookupIndex,
        max_allowed: usize,
        remaining_tokens: Option<usize>,
        num_active_lanes: usize,
        sample_cfg: Option<dflash2::DraftSampleConfig>,
    ) -> Result<Option<InklingDraftedTree>, GenerationError> {
        let max_tree_cap = metal::nn::loop_ops::MAX_SHORTCONV_BATCHED_ROWS - 1;
        let budget_lane_cap = self
            .verify_budget
            .max_candidate_proposals_per_lane(num_active_lanes);
        let lookup_max = match self.explicit_max_proposals {
            Some(explicit) => explicit.min(max_tree_cap).min(max_allowed),
            None if num_active_lanes <= 2 && self.tree_verify_supported => max_tree_cap
                .min(self.verify_budget.config().max_lane_proposals)
                .max(budget_lane_cap)
                .min(max_allowed),
            None => budget_lane_cap.min(max_allowed),
        };
        let base_cand_cap = self
            .single_lane_max_proposals
            .min(budget_lane_cap)
            .min(lookup_max);
        let block_size = self.drafter.config().block_size;
        if base_cand_cap == 0 || block_size <= 1 {
            let mut slice = [lane];
            if let Some(ptc) = pending_compaction.take() {
                let mut single = [inkling2::Inkling2TreeCompaction {
                    session,
                    snapshot: &ptc.snapshot,
                    accepted_rows: &ptc.accepted_rows,
                    capture_row_offset: ptc.capture_row_offset,
                }];
                self.flush_compactions_and_pending_lanes(model, &mut single, &mut slice)?;
            } else {
                self.flush_pending_lanes(model, &mut slice)?;
            }
            return Ok(None);
        }

        let vocab_size = self.drafter.geometry().vocab_size;
        if block_size <= 16 {
            let mut stack_tokens = [self.mask_token_id; 16];
            stack_tokens[0] = anchor;
            self.scratch
                .write_validated_tokens(&stack_tokens[..block_size], vocab_size)
                .map_err(|e| GenerationError::Device(e.to_string()))?;
        } else {
            let mut block_tokens = vec![self.mask_token_id; block_size];
            block_tokens[0] = anchor;
            self.scratch
                .write_validated_tokens(&block_tokens, vocab_size)
                .map_err(|e| GenerationError::Device(e.to_string()))?;
        }

        let pending = lane.pending_commit.take();
        if let Some(c) = pending {
            if c.rows > block_size {
                if let Some(ptc) = pending_compaction.take() {
                    model
                        .compact_accepted_tree(session, &ptc.snapshot, &ptc.accepted_rows)
                        .map_err(map_model_error)?;
                }
                self.commit_captured_for_lane(
                    model,
                    lane,
                    c.slot_row_offset,
                    c.rows,
                    c.rotary_base,
                )?;
            }
        }

        let vocab = TargetVocabulary::borrow_inkling2(model.vocabulary_ref());
        let enc = model
            .device()
            .encode()
            .map_err(|e| GenerationError::Device(e.to_string()))?;
        let mut had_non_contig = false;
        let comp_res: Result<(), GenerationError> = if let Some(ref ptc) = pending_compaction {
            let single = [inkling2::Inkling2TreeCompaction {
                session,
                snapshot: &ptc.snapshot,
                accepted_rows: &ptc.accepted_rows,
                capture_row_offset: ptc.capture_row_offset,
            }];
            match model.encode_compact_accepted_trees(&enc, &single) {
                Ok(flag) => {
                    had_non_contig = flag;
                    Ok(())
                }
                Err(e) => Err(map_model_error(e)),
            }
        } else {
            Ok(())
        };
        let commit_res = comp_res.and_then(|()| {
            if let Some(c) = pending.filter(|c| c.rows <= block_size) {
                let Some(cap_plan) = model.capture_plan() else {
                    return Err(GenerationError::Device(
                        "missing Inkling2 capture plan for speculative commit".to_string(),
                    ));
                };
                self.drafter
                    .encode_commit_captured_slots_small(
                        &enc,
                        &mut self.scratch,
                        &mut lane.context,
                        cap_plan.visit_ids(),
                        cap_plan.width(),
                        cap_plan.max_rows(),
                        cap_plan.slots(),
                        c.slot_row_offset,
                        c.rows,
                        c.rotary_base,
                    )
                    .map_err(|e| GenerationError::Device(e.to_string()))
            } else {
                Ok(())
            }
        });
        let fwd = commit_res
            .and_then(|()| {
                self.drafter
                    .forward(
                        &enc,
                        &mut self.scratch,
                        &lane.context,
                        &vocab,
                        rotary_pos,
                        block_size,
                    )
                    .map_err(|e| GenerationError::Device(e.to_string()))
            })
            .and_then(|()| {
                self.drafter
                    .select_tree_scores(&enc, &self.scratch)
                    .map_err(|e| GenerationError::Device(e.to_string()))
            });
        let fin = enc.finish();
        fwd?;
        fin.map_err(|e| GenerationError::Device(e.to_string()))?;
        if let Some(ptc) = pending_compaction.take() {
            let mut single = [inkling2::Inkling2TreeCompaction {
                session,
                snapshot: &ptc.snapshot,
                accepted_rows: &ptc.accepted_rows,
                capture_row_offset: ptc.capture_row_offset,
            }];
            model
                .finish_compact_accepted_trees(&mut single, had_non_contig)
                .map_err(map_model_error)?;
        }

        let is_stochastic = sample_cfg.is_some();
        let (suffix_match, is_long_lookup) = Self::select_lookup_match_for_tree(
            lookup_index,
            anchor,
            lookup_max,
            base_cand_cap,
            is_stochastic,
            &self.lookup_acceptance,
        );
        // Extract up to `lookup_max` (`15` on TensorOps targets, `7` on non-TensorOps) calibrated
        // best-first candidates so off-spine branches never crowd out deep greedy-spine slots, and
        // price `w = 2..=8` (`_m8`) vs `w = 9..=16` (`c2_r16` + 2nd `b8` Split-KV pass) against
        // calibrated Apple10 TensorOps sunk-drafter round latencies.
        let cand_cap = match &suffix_match {
            Some(m) if is_long_lookup => m.proposals.len().min(lookup_max),
            _ => base_cand_cap,
        };
        let raw_cand_cap = if !is_long_lookup
            && (num_active_lanes == 1 || (is_stochastic && num_active_lanes <= 2))
            && self.tree_verify_supported
        {
            cand_cap.max(lookup_max).max(15)
        } else {
            cand_cap
        };
        let lookup_prop_cap = raw_cand_cap.max(lookup_max);
        let lookup_ref = suffix_match.as_ref().map(|m| {
            LookupChain::with_acceptance(
                m.match_tokens,
                &m.proposals[..m.proposals.len().min(lookup_prop_cap)],
                &self.lookup_acceptance,
            )
        });
        let calibration = if num_active_lanes == 1 {
            self.single_lane_calibration()
        } else {
            self.active_calibration()
        };
        let scored = self
            .drafter
            .read_scored_draft_tree(&self.scratch, anchor, raw_cand_cap, calibration, lookup_ref)
            .map_err(|e| GenerationError::Device(e.to_string()))?
            .with_sampled_calibration(self.sampled_calibration());

        let rem_max = remaining_tokens
            .map_or(lookup_max, |rem| rem.saturating_sub(1))
            .min(lookup_max);

        if let Some(cfg) = sample_cfg {
            let draft_slots = block_size.saturating_sub(1);
            let lookup_avail_nodes = suffix_match.as_ref().map_or(0, |m| m.proposals.len());
            let max_cand = if let Some(explicit) = self.explicit_max_proposals {
                explicit.min(max_tree_cap).min(rem_max)
            } else if self.tree_verify_supported && num_active_lanes <= 2 {
                STOCHASTIC_BRANCH_MAX_NODES
                    .max(cand_cap)
                    .max(lookup_avail_nodes)
                    .min(max_tree_cap)
                    .min(rem_max)
            } else {
                cand_cap.min(rem_max)
            };
            let est = scored.stochastic_node_estimates(cfg, max_cand);
            let online_kv = self.online_kv_pass_cost(1);
            let keep_nodes = match self.explicit_max_proposals {
                Some(explicit) => explicit.min(max_cand).min(est.len()),
                None if num_active_lanes <= 2 && self.confidence_threshold.is_none() => {
                    Self::select_single_lane_stochastic_nodes_for_budget(
                        &est,
                        max_cand,
                        self.min_proposals,
                        history.len(),
                        draft_slots,
                        lookup_avail_nodes,
                        model.kv_format(),
                        online_kv,
                    )
                }
                None => {
                    let plan = self.verify_budget.allocate_with_contexts(
                        &[LaneVerifyInput {
                            estimates: &est,
                            max_proposals: max_cand,
                            remaining_tokens,
                        }],
                        1,
                        &[history.len()],
                    );
                    plan.proposals_per_lane.first().copied().unwrap_or(0)
                }
            };
            if keep_nodes >= self.min_proposals {
                let sampled = scored.to_stochastic_tree(keep_nodes, cfg);
                if sampled.drafted() >= self.min_proposals {
                    return Ok(Some(InklingDraftedTree::Stochastic { sampled }));
                }
            }
            return match degrade(&self.lookup, history, history.len(), false) {
                Degraded::Verify(mut lk) => {
                    if lk.tokens.len() > base_cand_cap {
                        lk.tokens.truncate(base_cand_cap);
                    }
                    if lk.tokens.is_empty() {
                        Ok(None)
                    } else {
                        let sampled = Self::chain_to_sampled_tree(anchor, &lk.tokens);
                        Ok(Some(InklingDraftedTree::Stochastic { sampled }))
                    }
                }
                Degraded::SingleRow => Ok(None),
            };
        }

        if let Some(explicit) = self.explicit_max_proposals {
            let keep = explicit
                .min(max_tree_cap)
                .min(rem_max)
                .min(scored.max_drafted());
            if keep >= self.min_proposals {
                let (raw_tree, raw_map) = scored.to_tree_with_labels(keep);
                let (tree, new_to_raw) = Self::reorder_tree_greedy_spine_first(&raw_tree, &raw_map);
                return Ok(Some(InklingDraftedTree::Greedy {
                    scored: Some(scored),
                    tree,
                    new_to_raw,
                }));
            }
        } else if !is_long_lookup && num_active_lanes == 1 && self.confidence_threshold.is_none() {
            let linear_cap = base_cand_cap.min(rem_max);
            let branch_cap = if self.tree_verify_supported {
                max_tree_cap.min(rem_max).max(linear_cap)
            } else {
                linear_cap
            };
            if let Some((tree, new_to_raw)) = Self::select_single_lane_verify_tree(
                &scored,
                linear_cap,
                branch_cap,
                self.min_proposals,
                history.len() >= 512,
            ) {
                return Ok(Some(InklingDraftedTree::Greedy {
                    scored: Some(scored),
                    tree,
                    new_to_raw,
                }));
            }
        } else {
            let estimates = scored.node_estimates();
            let capped_estimates = &estimates[..estimates.len().min(cand_cap)];
            let plan = self.verify_budget.allocate_with_contexts(
                &[LaneVerifyInput {
                    estimates: capped_estimates,
                    max_proposals: cand_cap,
                    remaining_tokens,
                }],
                1,
                &[history.len()],
            );
            let plan_keep = plan.proposals_per_lane.first().copied().unwrap_or(0);
            if plan_keep >= self.min_proposals {
                let (tree, new_to_raw) = scored.to_tree_with_labels(plan_keep);
                return Ok(Some(InklingDraftedTree::Greedy {
                    scored: Some(scored),
                    tree,
                    new_to_raw,
                }));
            }
        }
        match degrade(&self.lookup, history, history.len(), false) {
            Degraded::Verify(mut lk) => {
                if lk.tokens.len() > base_cand_cap {
                    lk.tokens.truncate(base_cand_cap);
                }
                if lk.tokens.is_empty() {
                    Ok(None)
                } else {
                    let tree = Self::chain_to_linear_tree(anchor, &lk.tokens);
                    Ok(Some(InklingDraftedTree::Greedy {
                        scored: None,
                        tree,
                        new_to_raw: Vec::new(),
                    }))
                }
            }
            Degraded::SingleRow => Ok(None),
        }
    }

    fn chain_to_sampled_tree(anchor: u32, proposals: &[u32]) -> dflash2::SampledDraftTree {
        let tree = Self::chain_to_linear_tree(anchor, proposals);
        let w = tree.width();
        let mut nodes = Vec::with_capacity(w);
        for r in 0..w {
            if r + 1 < w {
                let tok = tree.tokens[r + 1];
                nodes.push(dflash2::SampledTreeNode {
                    cand_ids: vec![tok],
                    children: vec![dflash2::SampledTreeChild {
                        child_row: r + 1,
                        cand_slot: 0,
                        cand_probs: vec![1.0],
                    }],
                });
            } else {
                nodes.push(dflash2::SampledTreeNode::default());
            }
        }
        dflash2::SampledDraftTree {
            tree,
            nodes,
            lookup_feedback: None,
        }
    }

    #[cfg(test)]
    fn select_single_lane_stochastic_nodes(
        estimates: &[f32],
        max_nodes: usize,
        min_proposals: usize,
        kv_tokens: usize,
    ) -> usize {
        Self::select_single_lane_stochastic_nodes_for_drafter(
            estimates,
            max_nodes,
            min_proposals,
            kv_tokens,
            7,
            0,
            metal::kv_pool::KvFormat::Int8,
        )
    }

    #[cfg(test)]
    fn select_single_lane_stochastic_nodes_for_drafter(
        estimates: &[f32],
        max_nodes: usize,
        min_proposals: usize,
        kv_tokens: usize,
        draft_slots: usize,
        lookup_avail_nodes: usize,
        kv_format: metal::kv_pool::KvFormat,
    ) -> usize {
        Self::select_single_lane_stochastic_nodes_for_budget(
            estimates,
            max_nodes,
            min_proposals,
            kv_tokens,
            draft_slots,
            lookup_avail_nodes,
            kv_format,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn select_single_lane_stochastic_nodes_for_budget(
        estimates: &[f32],
        max_nodes: usize,
        min_proposals: usize,
        kv_tokens: usize,
        draft_slots: usize,
        lookup_avail_nodes: usize,
        kv_format: metal::kv_pool::KvFormat,
        online_kv_pass_cost: Option<(f64, f64, usize)>,
    ) -> usize {
        // Multi-child stochastic trees scale up to `STOCHASTIC_BRANCH_MAX_NODES` (`W = 16`)
        // on pure drafter candidates and up to `lookup_avail_nodes` (`W <= 32`) when a
        // lookup continuation chain provides calibrated nodes whose marginal `cum_e / step_cost`
        // strictly beats smaller `W`.
        let slot_cap = if draft_slots <= 7 {
            max_nodes.min(STOCHASTIC_BRANCH_MAX_NODES.max(lookup_avail_nodes))
        } else {
            max_nodes
        };
        let cap = slot_cap.min(estimates.len());
        if cap < min_proposals {
            return 0;
        }
        let step_cost = |w: usize| -> f64 {
            if let Some((base_step_ms, per_pass_ms, ref_rows)) = online_kv_pass_cost {
                if kv_tokens > 0 {
                    let ref_rel = f64::from(Self::single_lane_tree_round_cost_for_kv_and_format(
                        ref_rows.max(1),
                        0,
                        kv_format,
                    ))
                    .max(1.0e-3);
                    let w_rel = f64::from(Self::single_lane_tree_round_cost_for_kv_and_format(
                        w, 0, kv_format,
                    ))
                    .max(1.0e-3);
                    let compute_ms = base_step_ms * (w_rel / ref_rel);
                    // `BQ=32` covers `w <= 10` in one tile (`GQA=3`), `BQ=64` covers
                    // `w = 11..=21` in one tile (~1.25x KV cost), and `w = 22..=32` uses
                    // two `BQ=64` tiles (~2.0x KV cost).
                    let attn_factor = if w <= 10 {
                        1.0
                    } else if w <= 21 {
                        1.25
                    } else {
                        2.0
                    };
                    let passes_1k = attn_factor * (kv_tokens as f64 / 1_000.0);
                    return (compute_ms + per_pass_ms * passes_1k).max(1.0e-6);
                }
            }
            f64::from(Self::single_lane_tree_round_cost_for_kv_and_format(
                w, kv_tokens, kv_format,
            ))
            .max(1.0e-6)
        };
        let mut cum_e = 1.0f64;
        let mut best_k = 0usize;
        let mut best_eff = 1.0f64 / step_cost(1);
        for (idx, &est) in estimates.iter().take(cap).enumerate() {
            let k = idx + 1;
            if !est.is_finite() || est < 0.06 {
                break;
            }
            cum_e += f64::from(est.clamp(0.0, 1.0));
            if k < min_proposals {
                continue;
            }
            let eff = cum_e / step_cost(1 + k);
            if eff > best_eff {
                best_eff = eff;
                best_k = k;
            }
        }
        best_k
    }

    fn single_lane_linear_round_cost(w: usize, long_ctx: bool) -> f32 {
        Self::single_lane_linear_round_cost_for_kv(w, if long_ctx { 1024 } else { 0 })
    }

    fn single_lane_linear_round_cost_for_kv(w: usize, kv_tokens: usize) -> f32 {
        Self::single_lane_linear_round_cost_for_kv_and_format(
            w,
            kv_tokens,
            metal::kv_pool::KvFormat::Int8,
        )
    }

    fn single_lane_linear_round_cost_for_kv_and_format(
        w: usize,
        kv_tokens: usize,
        kv_format: metal::kv_pool::KvFormat,
    ) -> f32 {
        let rows = w.max(1);
        if rows == 1 {
            return 1.0;
        }
        if rows <= 8 {
            return 1.14 + 0.052 * ((rows - 2) as f32);
        }
        let deep_kv = kv_tokens >= 8_192;
        let long_ctx = kv_tokens >= 512;
        let wide_kv_bytes = kv_format.element_bytes() >= 2;
        // Crossing `w = 8 -> 16` switches from skinny projections and single-pass
        // GQA Split-KV into wider MoE tiles and multi-group attention, with
        // higher KV bandwidth pressure when `kv_format` uses >= 2 bytes/element.
        let (base9, slope9) = if deep_kv && wide_kv_bytes {
            (1.78f32, 0.040f32)
        } else if deep_kv {
            (1.55f32, 0.030f32)
        } else if long_ctx {
            (1.49f32, 0.025f32)
        } else {
            (1.52f32, 0.0285f32)
        };
        let mut c = base9 + slope9 * ((rows.min(16) - 9) as f32);
        if rows > 16 {
            let r17 = rows.min(21) - 16;
            c += 0.10 + 0.038 * (r17 as f32);
        }
        if rows > 21 {
            // Second `BQ = 64` GQA Split-KV `q_block` doubles global KV DRAM reads.
            let r22 = rows.min(32) - 21;
            let (q2_base, q2_slope) = if deep_kv && wide_kv_bytes {
                (0.26f32, 0.052f32)
            } else {
                (0.18f32, 0.042f32)
            };
            c += q2_base + q2_slope * (r22 as f32);
        }
        if rows > 32 {
            let r33 = rows - 32;
            c += 0.22 + 0.048 * (r33 as f32);
        }
        c
    }

    fn single_lane_tree_round_cost(w: usize, long_ctx: bool) -> f32 {
        Self::single_lane_tree_round_cost_for_kv(w, if long_ctx { 1024 } else { 0 })
    }

    fn single_lane_tree_round_cost_for_kv(w: usize, kv_tokens: usize) -> f32 {
        Self::single_lane_tree_round_cost_for_kv_and_format(
            w,
            kv_tokens,
            metal::kv_pool::KvFormat::Int8,
        )
    }

    fn single_lane_tree_round_cost_for_kv_and_format(
        w: usize,
        kv_tokens: usize,
        kv_format: metal::kv_pool::KvFormat,
    ) -> f32 {
        Self::single_lane_linear_round_cost_for_kv_and_format(w, kv_tokens, kv_format)
            + if w <= 8 { 0.010 } else { 0.015 }
    }

    fn two_lane_tree_round_cost_for_kv(
        total_rows: usize,
        max_kv_tokens: usize,
        kv_format: metal::kv_pool::KvFormat,
    ) -> f32 {
        let rows = total_rows.max(2);
        let deep_kv = max_kv_tokens >= 8_192;
        let long_ctx = max_kv_tokens >= 512;
        let wide_kv_bytes = kv_format.element_bytes() >= 2;
        if rows <= 2 {
            1.0
        } else if rows <= 16 {
            if long_ctx {
                1.29 + 0.0185 * ((rows - 3) as f32)
            } else {
                1.31 + 0.0195 * ((rows - 3) as f32)
            }
        } else if rows <= 32 {
            let (base17, slope17) = if deep_kv && wide_kv_bytes {
                (1.74f32, 0.032f32)
            } else if deep_kv {
                (1.59f32, 0.0235f32)
            } else if long_ctx {
                (1.56f32, 0.0245f32)
            } else {
                (1.59f32, 0.0255f32)
            };
            base17 + slope17 * ((rows - 17) as f32)
        } else if deep_kv && wide_kv_bytes {
            2.26 + 0.036 * ((rows - 33) as f32)
        } else if deep_kv {
            2.12 + 0.032 * ((rows - 33) as f32)
        } else if long_ctx {
            1.97 + 0.028 * ((rows - 33) as f32)
        } else {
            2.01 + 0.029 * ((rows - 33) as f32)
        }
    }

    #[cfg(test)]
    fn select_two_lane_stochastic_proposals_for_kv(
        est_vecs: &[Vec<f32>],
        lane_caps: &[usize],
        min_proposals: usize,
        max_total_rows: usize,
        max_kv_tokens: usize,
        kv_format: metal::kv_pool::KvFormat,
    ) -> Vec<usize> {
        Self::select_two_lane_stochastic_proposals_for_budget(
            est_vecs,
            lane_caps,
            min_proposals,
            max_total_rows,
            [max_kv_tokens, max_kv_tokens],
            kv_format,
            None,
        )
    }

    fn select_two_lane_stochastic_proposals_for_budget(
        est_vecs: &[Vec<f32>],
        lane_caps: &[usize],
        min_proposals: usize,
        max_total_rows: usize,
        lane_kv_tokens: [usize; 2],
        kv_format: metal::kv_pool::KvFormat,
        online_kv_pass_cost: Option<(f64, f64, usize)>,
    ) -> Vec<usize> {
        debug_assert_eq!(est_vecs.len(), 2);
        debug_assert_eq!(lane_caps.len(), 2);
        let max_lane_cap = metal::nn::loop_ops::MAX_SHORTCONV_BATCHED_ROWS - 1;
        let row_limit =
            max_total_rows.clamp(2, 2 * metal::nn::loop_ops::MAX_SHORTCONV_BATCHED_ROWS);
        let caps = [
            lane_caps[0].min(est_vecs[0].len()).min(max_lane_cap),
            lane_caps[1].min(est_vecs[1].len()).min(max_lane_cap),
        ];
        let max_kv_tokens = lane_kv_tokens[0].max(lane_kv_tokens[1]);
        let pair_cost = |cur: [usize; 2]| -> f64 {
            let total_rows = 2 + cur[0] + cur[1];
            if let Some((base_step_ms, per_pass_ms, ref_rows)) = online_kv_pass_cost {
                if max_kv_tokens > 0 {
                    let ref_rel = f64::from(Self::two_lane_tree_round_cost_for_kv(
                        ref_rows.max(2),
                        0,
                        kv_format,
                    ))
                    .max(1.0e-3);
                    let w_rel = f64::from(Self::two_lane_tree_round_cost_for_kv(
                        total_rows, 0, kv_format,
                    ))
                    .max(1.0e-3);
                    let compute_ms = base_step_ms * (w_rel / ref_rel);
                    let passes_1k = (spec::verify_budget::kv_passes_for_rows(1 + cur[0]) as f64)
                        * (lane_kv_tokens[0] as f64 / 1_000.0)
                        + (spec::verify_budget::kv_passes_for_rows(1 + cur[1]) as f64)
                            * (lane_kv_tokens[1] as f64 / 1_000.0);
                    return (compute_ms + per_pass_ms * passes_1k).max(1.0e-6);
                }
            }
            f64::from(Self::two_lane_tree_round_cost_for_kv(
                total_rows,
                max_kv_tokens,
                kv_format,
            ))
            .max(1.0e-6)
        };
        let mut cur = [0usize; 2];
        let mut best = [0usize; 2];
        let mut sum_e = 2.0f64;
        let mut best_eff = 2.0f64 / pair_cost([0, 0]);
        while 2 + cur[0] + cur[1] < row_limit {
            let next_a = (cur[0] < caps[0])
                .then(|| est_vecs[0][cur[0]])
                .filter(|p| p.is_finite() && *p >= 0.06);
            let next_b = (cur[1] < caps[1])
                .then(|| est_vecs[1][cur[1]])
                .filter(|p| p.is_finite() && *p >= 0.06);
            let (pick, p) = match (next_a, next_b) {
                (Some(pa), Some(pb)) => {
                    if pa > pb || (pa == pb && cur[0] <= cur[1]) {
                        (0usize, pa)
                    } else {
                        (1usize, pb)
                    }
                }
                (Some(pa), None) => (0usize, pa),
                (None, Some(pb)) => (1usize, pb),
                (None, None) => break,
            };
            cur[pick] += 1;
            sum_e += f64::from(p.clamp(0.0, 1.0));
            let valid = (cur[0] == 0 || cur[0] >= min_proposals)
                && (cur[1] == 0 || cur[1] >= min_proposals);
            if valid {
                let eff = sum_e / pair_cost(cur);
                if eff > best_eff {
                    best_eff = eff;
                    best = cur;
                }
            }
        }
        vec![best[0], best[1]]
    }

    /// Reorder `tree` so the primary greedy spine (`min_by_key(new_to_raw)` from root) occupies
    /// contiguous leading indices `0..spine_len`, followed by off-spine branches in topological
    /// parent-before-child order. Whenever target verification stays on the greedy spine,
    /// `accepted_rows == [0, 1, ..., j]` (`is_contiguous_prefix == true`), avoiding GPU tree
    /// compaction (`O(1)` CPU `rewind_keep` instead).
    fn reorder_tree_greedy_spine_first(
        tree: &DraftTree,
        new_to_raw: &[usize],
    ) -> (DraftTree, Vec<usize>) {
        let w = tree.width();
        if w <= 2 {
            return (tree.clone(), new_to_raw.to_vec());
        }
        let mut on_spine = vec![false; w];
        let mut order = Vec::with_capacity(w);
        let mut cur = 0usize;
        on_spine[0] = true;
        order.push(0);
        while let Some(&best_child) = tree.children[cur]
            .iter()
            .min_by_key(|&&c| new_to_raw.get(c).copied().unwrap_or(usize::MAX))
        {
            on_spine[best_child] = true;
            order.push(best_child);
            cur = best_child;
        }
        if order.len() == w || order.iter().enumerate().all(|(i, &r)| i == r) {
            return (tree.clone(), new_to_raw.to_vec());
        }
        for (r, &is_sp) in on_spine.iter().enumerate().skip(1) {
            if !is_sp {
                order.push(r);
            }
        }
        let mut old_to_new = vec![0usize; w];
        for (new_idx, &old_r) in order.iter().enumerate() {
            old_to_new[old_r] = new_idx;
        }
        let mut tokens = Vec::with_capacity(w);
        let mut parent = Vec::with_capacity(w);
        let mut depths = Vec::with_capacity(w);
        let mut children = vec![Vec::new(); w];
        let mut out_raw = Vec::with_capacity(w);
        for (new_idx, &old_r) in order.iter().enumerate() {
            tokens.push(tree.tokens[old_r]);
            depths.push(tree.depths[old_r]);
            out_raw.push(new_to_raw[old_r]);
            let old_p = tree.parent[old_r];
            if old_p < 0 {
                parent.push(-1);
            } else {
                let new_p = old_to_new[old_p as usize];
                parent.push(new_p as i32);
                children[new_p].push(new_idx);
            }
        }
        (
            DraftTree {
                tokens,
                parent,
                depths,
                children,
            },
            out_raw,
        )
    }

    fn extract_greedy_spine_subtree(
        scored: &ScoredDraftTree,
        max_keep: usize,
        min_est: f32,
    ) -> Option<(DraftTree, Vec<usize>, f32)> {
        if max_keep == 0 || scored.max_drafted() == 0 {
            return None;
        }
        let (full_tree, full_new_to_raw) = scored.to_tree_with_labels(scored.max_drafted());
        let w = full_tree.width();
        if w <= 1 {
            return None;
        }
        let estimates = scored.node_estimates();
        let node_est = |r: usize| -> f32 {
            full_new_to_raw
                .get(r)
                .and_then(|&raw| raw.checked_sub(1))
                .and_then(|idx| estimates.get(idx).copied())
                .unwrap_or(0.0)
        };
        let mut spine = Vec::with_capacity(1 + max_keep);
        spine.push(0usize);
        let mut cur = 0usize;
        let mut expected = 1.0f32;
        while spine.len() <= max_keep {
            let Some(&best_child) = full_tree.children[cur]
                .iter()
                .min_by_key(|&&c| full_new_to_raw.get(c).copied().unwrap_or(usize::MAX))
            else {
                break;
            };
            let est = node_est(best_child);
            if est < min_est {
                break;
            }
            spine.push(best_child);
            expected += est;
            cur = best_child;
        }
        if spine.len() <= 1 {
            return None;
        }
        let out_w = spine.len();
        let mut tokens = Vec::with_capacity(out_w);
        let mut new_to_raw = Vec::with_capacity(out_w);
        for &old_r in &spine {
            tokens.push(full_tree.tokens[old_r]);
            new_to_raw.push(full_new_to_raw[old_r]);
        }
        let parent: Vec<i32> = (0..out_w).map(|i| i as i32 - 1).collect();
        let depths: Vec<u32> = (0..out_w).map(|i| i as u32).collect();
        let mut children = vec![Vec::new(); out_w];
        for r in 1..out_w {
            children[r - 1].push(r);
        }
        Some((
            DraftTree {
                tokens,
                parent,
                depths,
                children,
            },
            new_to_raw,
            expected,
        ))
    }

    /// Select an optimal verify subtree for single-lane Sparse-MoE decoding from a wider
    /// (`<= 15`-proposal) calibrated `scored` tree by maximizing expected emitted tokens
    /// per round millisecond across:
    /// 1. All prefixes `1..=target_cap` of the true greedy spine (`forward_lanes_with`,
    ///    fused `shortconv_kv_pair_batched` + O(1) CPU rewind), and
    /// 2. Branched trees extending that optimal greedy spine with high-probability off-spine
    ///    alternatives (`forward_trees_with` + deferred compaction, `~1.20x` verify cost).
    fn select_single_lane_verify_tree(
        scored: &ScoredDraftTree,
        linear_cap: usize,
        branch_cap: usize,
        min_proposals: usize,
        long_ctx: bool,
    ) -> Option<(DraftTree, Vec<usize>)> {
        let max_cap = branch_cap.max(linear_cap);
        if max_cap == 0 || scored.max_drafted() == 0 {
            return None;
        }
        let (full_tree, full_new_to_raw) = scored.to_tree_with_labels(scored.max_drafted());
        let w = full_tree.width();
        if w <= 1 {
            return None;
        }
        let estimates = scored.node_estimates();
        let node_est = |r: usize| -> f32 {
            full_new_to_raw
                .get(r)
                .and_then(|&raw| raw.checked_sub(1))
                .and_then(|idx| estimates.get(idx).copied())
                .unwrap_or(0.0)
        };

        let mut greedy_spine = Vec::with_capacity(1 + max_cap);
        greedy_spine.push(0usize);
        let mut cur = 0usize;
        while greedy_spine.len() <= max_cap {
            let Some(&best_child) = full_tree.children[cur]
                .iter()
                .min_by_key(|&&c| full_new_to_raw.get(c).copied().unwrap_or(usize::MAX))
            else {
                break;
            };
            greedy_spine.push(best_child);
            cur = best_child;
        }

        // 1. Optimal linear greedy-spine prefix (`w <= 1 + linear_cap`) maximizing `E / cost`:
        let mut cur_e = 1.0f32;
        let mut best_k = 0usize;
        let mut best_linear_eff = 1.0f32;
        let spine_lin_end = greedy_spine.len().min(1 + linear_cap);
        for (step_idx, &r) in greedy_spine[..spine_lin_end].iter().enumerate().skip(1) {
            let est = node_est(r);
            if est < 0.10 {
                break;
            }
            cur_e += est;
            let eff = cur_e / Self::single_lane_linear_round_cost(1 + step_idx, long_ctx);
            if eff >= best_linear_eff {
                best_linear_eff = eff;
                best_k = step_idx;
            }
        }

        // 2. Evaluate both:
        //    (a) Best-first `ScoredDraftTree` subtrees (`scored.to_tree_with_labels(k)` reordered
        //        greedy-spine-first) across `k = min_proposals..=max_tree_k` — allowing high-confidence
        //        fork children (`est = 0.20..0.45`) to beat low-confidence spine tails inside `_m8`
        //        (`w <= 8`) or expand into a single `BM = 16` TensorOps tile when strictly faster; and
        //    (b) Spine-preserving `greedy_spine[0..=best_k]` + top off-spine fork nodes up to `max_tree_k`.
        let max_tree_k = branch_cap.min(scored.max_drafted());
        let mut best_choice: Option<(DraftTree, Vec<usize>, f32)> = None;
        let min_gain_eff = best_linear_eff * 1.001;
        let min_fork_est = if long_ctx { 0.12 } else { 0.16 };

        if max_tree_k >= min_proposals {
            let mut cum_bf_e = 1.0f32;
            for (idx, &est) in estimates.iter().take(max_tree_k).enumerate() {
                let k_now = idx + 1;
                if est < 0.10 {
                    break;
                }
                cum_bf_e += est;
                if k_now < min_proposals {
                    continue;
                }
                let (raw_t, raw_m) = scored.to_tree_with_labels(k_now);
                let is_branched = raw_t.children.iter().any(|c| c.len() > 1);
                let cost = if is_branched {
                    Self::single_lane_tree_round_cost(1 + k_now, long_ctx)
                } else {
                    Self::single_lane_linear_round_cost(1 + k_now, long_ctx)
                };
                let eff = cum_bf_e / cost;
                let threshold = best_choice.as_ref().map_or(min_gain_eff, |(_, _, be)| *be);
                if eff > threshold {
                    let (ord_t, ord_m) = if is_branched {
                        Self::reorder_tree_greedy_spine_first(&raw_t, &raw_m)
                    } else {
                        (raw_t, raw_m)
                    };
                    best_choice = Some((ord_t, ord_m, eff));
                }
            }
        }

        if best_k >= 1 && best_k < max_tree_k {
            let mut in_sub = vec![false; w];
            let mut sub_order = Vec::with_capacity(1 + max_tree_k);
            let mut sub_e = 1.0f32;
            in_sub[0] = true;
            sub_order.push(0usize);
            for &r in &greedy_spine[1..=best_k] {
                in_sub[r] = true;
                sub_order.push(r);
                sub_e += node_est(r);
            }
            let mut best_sub_len = sub_order.len();
            let mut best_sub_eff = best_choice.as_ref().map_or(min_gain_eff, |(_, _, be)| *be);
            while sub_order.len() <= max_tree_k {
                let mut best_cand: Option<(usize, f32, usize)> = None;
                for r in 1..w {
                    if in_sub[r] {
                        continue;
                    }
                    let p = full_tree.parent[r];
                    if p < 0 || !in_sub[p as usize] {
                        continue;
                    }
                    let est = node_est(r);
                    if est < min_fork_est {
                        continue;
                    }
                    let raw_ord = full_new_to_raw.get(r).copied().unwrap_or(usize::MAX);
                    let replace = match best_cand {
                        None => true,
                        Some((_, b_est, b_raw)) => est > b_est || (est == b_est && raw_ord < b_raw),
                    };
                    if replace {
                        best_cand = Some((r, est, raw_ord));
                    }
                }
                let Some((cand_r, cand_est, _)) = best_cand else {
                    break;
                };
                in_sub[cand_r] = true;
                sub_order.push(cand_r);
                sub_e += cand_est;
                let k_now = sub_order.len() - 1;
                if k_now >= min_proposals {
                    let eff = sub_e / Self::single_lane_tree_round_cost(sub_order.len(), long_ctx);
                    if eff > best_sub_eff {
                        best_sub_eff = eff;
                        best_sub_len = sub_order.len();
                    }
                }
            }
            if best_sub_len > 1 + best_k {
                sub_order.truncate(best_sub_len);
                let mut old_to_new = vec![usize::MAX; w];
                for (new_idx, &old_r) in sub_order.iter().enumerate() {
                    old_to_new[old_r] = new_idx;
                }
                let mut tokens = Vec::with_capacity(best_sub_len);
                let mut parent = Vec::with_capacity(best_sub_len);
                let mut depths = Vec::with_capacity(best_sub_len);
                let mut children = vec![Vec::new(); best_sub_len];
                let mut out_raw = Vec::with_capacity(best_sub_len);
                for (new_idx, &old_r) in sub_order.iter().enumerate() {
                    tokens.push(full_tree.tokens[old_r]);
                    depths.push(full_tree.depths[old_r]);
                    out_raw.push(full_new_to_raw[old_r]);
                    let old_p = full_tree.parent[old_r];
                    if old_p < 0 {
                        parent.push(-1);
                    } else {
                        let new_p = old_to_new[old_p as usize];
                        parent.push(new_p as i32);
                        children[new_p].push(new_idx);
                    }
                }
                let raw_sub = DraftTree {
                    tokens,
                    parent,
                    depths,
                    children,
                };
                return Some(Self::reorder_tree_greedy_spine_first(&raw_sub, &out_raw));
            }
        }
        if let Some((best_t, best_m, _)) = best_choice {
            return Some((best_t, best_m));
        }

        if best_k < min_proposals {
            return None;
        }
        let chain_slice = &greedy_spine[..=best_k];
        let out_w = chain_slice.len();
        let mut tokens = Vec::with_capacity(out_w);
        let mut new_to_raw = Vec::with_capacity(out_w);
        for &old_r in chain_slice {
            tokens.push(full_tree.tokens[old_r]);
            new_to_raw.push(full_new_to_raw[old_r]);
        }
        let parent: Vec<i32> = (0..out_w).map(|i| i as i32 - 1).collect();
        let depths: Vec<u32> = (0..out_w).map(|i| i as u32).collect();
        let mut children = vec![Vec::new(); out_w];
        for r in 1..out_w {
            children[r - 1].push(r);
        }
        Some((
            DraftTree {
                tokens,
                parent,
                depths,
                children,
            },
            new_to_raw,
        ))
    }

    fn draft_sampled_chains_batch(
        &mut self,
        model: &Inkling2Model,
        total_active_lanes: usize,
        extra_commits: &mut [BatchContextCommit<'_>],
        requests: &mut [(
            usize,
            &mut InklingSpecLane,
            u32,
            u64,
            usize,
            dflash2::DraftSampleConfig,
        )],
    ) -> Result<Vec<Option<dflash2::SampledDraftChain>>, GenerationError> {
        let block_size = self.drafter.config().block_size;
        if requests.is_empty() || block_size <= 1 {
            return Ok((0..total_active_lanes).map(|_| None).collect());
        }
        let _ = self.ensure_batch_scratch(model.device(), requests.len())?;
        let mask_id = self.mask_token_id;
        let max_prop = self.max_proposals.min(block_size.saturating_sub(1));
        let mut lane_tokens = Vec::with_capacity(requests.len());
        let mut max_steps_per_lane = Vec::with_capacity(requests.len());
        let mut cfgs = Vec::with_capacity(requests.len());
        for &(_, _, anchor, _, max_allowed, cfg) in requests.iter() {
            let mut v = vec![mask_id; block_size];
            v[0] = anchor;
            lane_tokens.push(v);
            max_steps_per_lane.push(max_prop.min(max_allowed).max(1));
            cfgs.push(cfg);
        }
        let vocab = TargetVocabulary::borrow_inkling2(model.vocabulary_ref());
        let chains = {
            let bs = self.batch_scratch.as_mut().expect("allocated above");
            let mut batch_lanes: Vec<BatchDraftLane<'_>> = requests
                .iter_mut()
                .zip(lane_tokens.iter())
                .map(|((_, lane, _, rpos, _, _), toks)| {
                    let pending_commit = lane.pending_commit.take().map(|c| PendingCommitSpec {
                        slot_row_offset: c.slot_row_offset,
                        rows: c.rows,
                        rotary_base: c.rotary_base,
                    });
                    BatchDraftLane {
                        context: &mut lane.context,
                        pending_commit,
                        tokens: toks,
                        rotary_position: *rpos,
                        allow_vocab_subset: false,
                    }
                })
                .collect();
            self.drafter
                .commit_and_draft_sampled_chains_batch(
                    bs,
                    Some(&self.qwen_capture),
                    extra_commits,
                    &mut batch_lanes,
                    &vocab,
                    &max_steps_per_lane,
                    &cfgs,
                )
                .map_err(|e| GenerationError::Device(e.to_string()))?
        };
        let mut out = vec![None; total_active_lanes];
        for (chain, &(act_idx, _, _, _, _, _)) in chains.into_iter().zip(requests.iter()) {
            if chain.drafted() > 0 {
                out[act_idx] = Some(chain);
            }
        }
        Ok(out)
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn draft_scored_trees_batch(
        &mut self,
        model: &Inkling2Model,
        compactions: &mut [inkling2::Inkling2TreeCompaction<'_>],
        total_active_lanes: usize,
        extra_commits: &mut [BatchContextCommit<'_>],
        requests: &mut [(
            usize,
            &mut InklingSpecLane,
            u32,
            u64,
            &[u32],
            &LookupIndex,
            usize,
            Option<usize>,
        )],
        all_remaining: &[Option<usize>],
        sample_cfgs: &[Option<dflash2::DraftSampleConfig>],
    ) -> Result<Vec<Option<InklingDraftedTree>>, GenerationError> {
        let block_size = self.drafter.config().block_size;
        if requests.is_empty() || block_size <= 1 {
            if !compactions.is_empty() {
                model
                    .compact_accepted_trees(compactions)
                    .map_err(map_model_error)?;
            }
            return Ok((0..total_active_lanes).map(|_| None).collect());
        }

        let _ = self.ensure_batch_scratch(model.device(), requests.len())?;
        let max_tree_cap = metal::nn::loop_ops::MAX_SHORTCONV_BATCHED_ROWS - 1;
        let cand_cap_global = match self.explicit_max_proposals {
            Some(exp) => exp.min(max_tree_cap),
            None => self
                .verify_budget
                .max_candidate_proposals_per_lane(total_active_lanes),
        };
        let lookup_cap_global = if total_active_lanes <= 2 {
            max_tree_cap
        } else {
            11
        }
        .min(self.verify_budget.config().max_lane_proposals)
        .max(cand_cap_global);
        let base_lane_cap = if total_active_lanes <= 2 && self.tree_verify_supported {
            cand_cap_global
        } else {
            self.max_proposals.min(cand_cap_global)
        };
        let mask_id = self.mask_token_id;
        let mut lane_tokens = Vec::with_capacity(requests.len());
        let mut anchors = Vec::with_capacity(requests.len());
        let mut max_nodes_per_lane = Vec::with_capacity(requests.len());
        let mut suffix_matches = Vec::with_capacity(requests.len());
        let mut lane_kv_tokens = vec![0usize; total_active_lanes];

        for &(act_idx, _, anchor, _, history, lookup_index, max_allowed, _) in requests.iter() {
            let mut v = vec![mask_id; block_size];
            v[0] = anchor;
            lane_tokens.push(v);
            anchors.push(anchor);
            if act_idx < lane_kv_tokens.len() {
                lane_kv_tokens[act_idx] = history.len();
            }
            let lookup_lim = lookup_cap_global.min(max_allowed);
            if lookup_lim == 0 {
                max_nodes_per_lane.push(0);
                suffix_matches.push(None);
                continue;
            }
            let is_stochastic = sample_cfgs.get(act_idx).and_then(|c| *c).is_some();
            let base_lcap = base_lane_cap.min(max_allowed).max(1);
            let (sm, _) = Self::select_lookup_match_for_tree(
                lookup_index,
                anchor,
                lookup_lim,
                base_lcap,
                is_stochastic,
                &self.lookup_acceptance,
            );
            let lookup_tail_gain = sm.as_ref().map_or(0.0, |m| {
                self.lookup_acceptance.marginal_chain_gain_above(
                    is_stochastic,
                    m.match_tokens,
                    m.proposals.len(),
                    1 + base_lcap,
                    1 + m.proposals.len().min(lookup_lim),
                )
            });
            let lcap = match &sm {
                Some(m) if lookup_tail_gain > 0.20 => m.proposals.len().min(lookup_lim),
                _ if self.explicit_max_proposals.is_some() => lookup_lim,
                _ if is_stochastic && total_active_lanes <= 2 && self.tree_verify_supported => {
                    STOCHASTIC_BRANCH_MAX_NODES.max(base_lcap).min(lookup_lim)
                }
                _ => base_lcap,
            };
            max_nodes_per_lane.push(lcap);
            suffix_matches.push(sm);
        }

        let lookup_refs: Vec<Option<LookupChain<'_>>> = suffix_matches
            .iter()
            .zip(max_nodes_per_lane.iter())
            .map(|(opt, &lcap)| {
                opt.as_ref().map(|m| {
                    LookupChain::with_acceptance(
                        m.match_tokens,
                        &m.proposals[..m.proposals.len().min(lcap)],
                        &self.lookup_acceptance,
                    )
                })
            })
            .collect();
        let calibration = self.active_calibration();
        let sampled_calibration = self.sampled_calibration();
        let vocab = TargetVocabulary::borrow_inkling2(model.vocabulary_ref());
        let active_slots = max_nodes_per_lane
            .iter()
            .copied()
            .max()
            .unwrap_or(1)
            .clamp(1, self.drafter.selector_geometry().positions);

        // Fuse any pending tree compaction, deferred multi-lane drafter context
        // commits, batched drafter forward, and selector scoring into ONE Metal CB.
        let scored_trees = {
            let bs = self.batch_scratch.as_mut().expect("allocated above");
            let mut batch_lanes: Vec<BatchDraftLane<'_>> = requests
                .iter_mut()
                .zip(lane_tokens.iter())
                .map(|((_, lane, _, rpos, _, _, _, _), toks)| {
                    let pending_commit = lane.pending_commit.take().map(|c| PendingCommitSpec {
                        slot_row_offset: c.slot_row_offset,
                        rows: c.rows,
                        rotary_base: c.rotary_base,
                    });
                    BatchDraftLane {
                        context: &mut lane.context,
                        pending_commit,
                        tokens: toks,
                        rotary_position: *rpos,
                        allow_vocab_subset: false,
                    }
                })
                .collect();
            let prepared = self
                .drafter
                .prepare_batch_tree_scores(
                    bs,
                    extra_commits,
                    &mut batch_lanes,
                    &vocab,
                    active_slots,
                )
                .map_err(|e| GenerationError::Device(e.to_string()))?;
            let enc = model
                .device()
                .encode()
                .map_err(|e| GenerationError::Device(e.to_string()))?;
            let mut had_non_contig = false;
            let comp_res: Result<(), GenerationError> = if !compactions.is_empty() {
                match model.encode_compact_accepted_trees(&enc, compactions) {
                    Ok(flag) => {
                        had_non_contig = flag;
                        Ok(())
                    }
                    Err(e) => Err(map_model_error(e)),
                }
            } else {
                Ok(())
            };
            let draft_res = comp_res.and_then(|()| {
                self.drafter
                    .encode_batch_tree_scores(
                        &enc,
                        bs,
                        &prepared,
                        Some(&self.qwen_capture),
                        extra_commits,
                        &mut batch_lanes,
                        &vocab,
                        "draft_scored_trees_batch",
                    )
                    .map_err(|e| GenerationError::Device(e.to_string()))
            });
            let fin = enc.finish();
            draft_res?;
            fin.map_err(|e| GenerationError::Device(e.to_string()))?;
            if !compactions.is_empty() {
                model
                    .finish_compact_accepted_trees(compactions, had_non_contig)
                    .map_err(map_model_error)?;
            }
            self.drafter
                .read_scored_trees_batch_with_lookup(
                    bs,
                    &prepared,
                    &anchors,
                    &max_nodes_per_lane,
                    calibration,
                    Some(sampled_calibration),
                    &lookup_refs,
                )
                .map_err(|e| GenerationError::Device(e.to_string()))?
        };

        let mut scored_by_active: Vec<Option<(ScoredDraftTree, usize)>> =
            vec![None; total_active_lanes];
        for ((scored, &lcap), &(act_idx, _, _, _, _, _, _, _)) in scored_trees
            .into_iter()
            .zip(max_nodes_per_lane.iter())
            .zip(requests.iter())
        {
            scored_by_active[act_idx] = Some((scored, lcap));
        }

        let mut unique_sigs = [0u64; spec::MAX_VERIFY_LANES];
        let mut distinct_lanes = 0usize;
        for (idx, slot) in scored_by_active.iter().enumerate() {
            let sig = match slot {
                Some((sc, _)) => {
                    let first_tok = if sc.max_drafted() > 0 {
                        sc.to_tree_with_labels(1)
                            .0
                            .tokens
                            .get(1)
                            .copied()
                            .unwrap_or(u32::MAX)
                    } else {
                        u32::MAX - (idx as u32)
                    };
                    (u64::from(sc.anchor()) << 32) | u64::from(first_tok)
                }
                None => (u64::MAX << 32) | (idx as u64),
            };
            if !unique_sigs[..distinct_lanes].contains(&sig) && distinct_lanes < unique_sigs.len() {
                unique_sigs[distinct_lanes] = sig;
                distinct_lanes += 1;
            }
        }
        let use_shared_tree_ests = distinct_lanes <= 1 && total_active_lanes > 1;
        let est_vecs: Vec<Vec<f32>> = (0..total_active_lanes)
            .map(
                |i| match (&scored_by_active[i], sample_cfgs.get(i).and_then(|c| *c)) {
                    (Some((sc, cap)), Some(cfg)) => sc.stochastic_node_estimates(cfg, *cap),
                    (Some((sc, cap)), None) => {
                        let est = sc.node_estimates();
                        est[..est.len().min(*cap)].to_vec()
                    }
                    (None, _) => Vec::new(),
                },
            )
            .collect();

        let proposals_per_lane: Vec<usize> = if let Some(explicit) = self.explicit_max_proposals {
            let max_total = self
                .verify_budget
                .config()
                .max_total_rows
                .max(total_active_lanes);
            let mut out: Vec<usize> = (0..total_active_lanes)
                .map(|i| {
                    let rem_cap = all_remaining[i].map_or(usize::MAX, |r| r.saturating_sub(1));
                    est_vecs[i]
                        .len()
                        .min(explicit.min(max_tree_cap))
                        .min(rem_cap)
                })
                .collect();
            while total_active_lanes + out.iter().sum::<usize>() > max_total {
                let Some((victim, _)) = out.iter().enumerate().filter(|(_, &c)| c > 0).min_by(
                    |&(a, &ca), &(b, &cb)| {
                        est_vecs[a][ca - 1]
                            .total_cmp(&est_vecs[b][cb - 1])
                            .then_with(|| cb.cmp(&ca))
                    },
                ) else {
                    break;
                };
                out[victim] -= 1;
            }
            out
        } else if total_active_lanes == 2
            && distinct_lanes == 2
            && self.confidence_threshold.is_none()
            && self.tree_verify_supported
            && model.device().supports_moe_tensor_gemm()
            && sample_cfgs.iter().take(2).any(|c| c.is_some())
        {
            let lane_caps: Vec<usize> = (0..2)
                .map(|i| {
                    let rem_cap = all_remaining[i].map_or(usize::MAX, |r| r.saturating_sub(1));
                    scored_by_active[i]
                        .as_ref()
                        .map_or(0, |(_, cap)| *cap)
                        .min(max_tree_cap)
                        .min(rem_cap)
                })
                .collect();
            let pair_kv_tokens = [
                lane_kv_tokens.first().copied().unwrap_or(0),
                lane_kv_tokens.get(1).copied().unwrap_or(0),
            ];
            let max_total = self.verify_budget.config().max_total_rows.max(2);
            let online_kv = self.online_kv_pass_cost(2);
            Self::select_two_lane_stochastic_proposals_for_budget(
                &est_vecs,
                &lane_caps,
                self.min_proposals,
                max_total,
                pair_kv_tokens,
                model.kv_format(),
                online_kv,
            )
        } else {
            let budget_inputs: Vec<LaneVerifyInput<'_>> = (0..total_active_lanes)
                .map(|i| match &scored_by_active[i] {
                    Some((_, cap)) => LaneVerifyInput {
                        estimates: &est_vecs[i],
                        max_proposals: *cap,
                        remaining_tokens: all_remaining[i],
                    },
                    None => LaneVerifyInput {
                        estimates: &[],
                        max_proposals: 0,
                        remaining_tokens: all_remaining[i],
                    },
                })
                .collect();
            self.verify_budget
                .allocate_with_contexts(&budget_inputs, distinct_lanes.max(1), &lane_kv_tokens)
                .proposals_per_lane
        };

        let mut history_by_active: Vec<Option<(u32, &[u32], usize)>> =
            vec![None; total_active_lanes];
        for &(act_idx, _, anchor, _, history, _, max_allowed, _) in requests.iter() {
            history_by_active[act_idx] = Some((anchor, history, cand_cap_global.min(max_allowed)));
        }

        let min_spine_est = if total_active_lanes >= 5 { 0.13 } else { 0.11 };
        let mut spine_choices: Vec<Option<(DraftTree, Vec<usize>, f32)>> =
            Vec::with_capacity(total_active_lanes);
        let mut branch_choices: Vec<Option<(DraftTree, Vec<usize>, f32)>> =
            Vec::with_capacity(total_active_lanes);
        let mut sum_spine_e = 0.0f32;
        let mut sum_branch_e = 0.0f32;
        for (i, slot) in scored_by_active.iter().enumerate().take(total_active_lanes) {
            let keep = proposals_per_lane.get(i).copied().unwrap_or(0);
            if sample_cfgs.get(i).and_then(|c| *c).is_some() {
                spine_choices.push(None);
                branch_choices.push(None);
                continue;
            }
            if let Some((ref scored, _)) = *slot {
                if keep >= self.min_proposals {
                    let ests = scored.node_estimates();
                    let br_e = 1.0f32 + ests.iter().take(keep).copied().sum::<f32>();
                    let (raw_tree, raw_map) = scored.to_tree_with_labels(keep);
                    let (br_tree, br_map) =
                        Self::reorder_tree_greedy_spine_first(&raw_tree, &raw_map);
                    let sp_opt = Self::extract_greedy_spine_subtree(scored, keep, min_spine_est)
                        .filter(|(tr, _, _)| tr.width() > self.min_proposals);
                    let sp_e = sp_opt.as_ref().map_or(1.0, |(_, _, e)| *e);
                    sum_spine_e += sp_e;
                    sum_branch_e += br_e;
                    spine_choices.push(sp_opt);
                    branch_choices.push(Some((br_tree, br_map, br_e)));
                    continue;
                }
            }
            sum_spine_e += 1.0;
            sum_branch_e += 1.0;
            spine_choices.push(None);
            branch_choices.push(None);
        }
        let branch_overhead = if use_shared_tree_ests {
            1.020
        } else if total_active_lanes <= 4 {
            1.028
        } else {
            1.090
        };
        let allow_batch_branches =
            self.explicit_max_proposals.is_some() || sum_branch_e > sum_spine_e * branch_overhead;

        let mut result = Vec::with_capacity(total_active_lanes);
        for i in 0..total_active_lanes {
            if let Some(cfg) = sample_cfgs.get(i).and_then(|c| *c) {
                let keep = proposals_per_lane.get(i).copied().unwrap_or(0);
                if let Some((scored, _)) = scored_by_active[i].take() {
                    if keep >= self.min_proposals {
                        let sampled = scored.to_stochastic_tree(keep, cfg);
                        if sampled.drafted() >= self.min_proposals {
                            result.push(Some(InklingDraftedTree::Stochastic { sampled }));
                            continue;
                        }
                    }
                    if let Some((anchor, history, cap)) = history_by_active[i] {
                        match degrade(&self.lookup, history, history.len(), false) {
                            Degraded::Verify(mut lk) => {
                                let lk_cap = cap.min(2);
                                if lk.tokens.len() > lk_cap {
                                    lk.tokens.truncate(lk_cap);
                                }
                                if lk.tokens.is_empty() {
                                    result.push(None);
                                } else {
                                    let sampled = Self::chain_to_sampled_tree(anchor, &lk.tokens);
                                    result.push(Some(InklingDraftedTree::Stochastic { sampled }));
                                }
                            }
                            Degraded::SingleRow => result.push(None),
                        }
                    } else {
                        result.push(None);
                    }
                } else {
                    result.push(None);
                }
                continue;
            }

            let chosen_tree = if allow_batch_branches {
                branch_choices[i].take()
            } else {
                spine_choices[i].take().or_else(|| branch_choices[i].take())
            };
            match (scored_by_active[i].take(), chosen_tree) {
                (Some((scored, _)), Some((tree, new_to_raw, _))) => {
                    result.push(Some(InklingDraftedTree::Greedy {
                        scored: Some(scored),
                        tree,
                        new_to_raw,
                    }));
                }
                (Some(_), None) => {
                    if let Some((anchor, history, cap)) = history_by_active[i] {
                        match degrade(&self.lookup, history, history.len(), false) {
                            Degraded::Verify(mut lk) => {
                                let lk_cap = cap.min(2);
                                if lk.tokens.len() > lk_cap {
                                    lk.tokens.truncate(lk_cap);
                                }
                                if lk.tokens.is_empty() {
                                    result.push(None);
                                } else {
                                    let tree = Self::chain_to_linear_tree(anchor, &lk.tokens);
                                    result.push(Some(InklingDraftedTree::Greedy {
                                        scored: None,
                                        tree,
                                        new_to_raw: Vec::new(),
                                    }));
                                }
                            }
                            Degraded::SingleRow => result.push(None),
                        }
                    } else {
                        result.push(None);
                    }
                }
                (None, _) => result.push(None),
            }
        }
        Ok(result)
    }

    fn can_use_1sync_tree_gpu(&self, model: &Inkling2Model, num_lanes: usize) -> bool {
        if num_lanes == 0
            || num_lanes > metal::nn::loop_ops::MAX_BATCHED_STATE_LANES
            || !self.tree_verify_supported
            || self.confidence_threshold.is_some()
            || self.drafter.config().block_size <= 1
        {
            return false;
        }
        let sel = self.drafter.selector_geometry();
        if sel.positions == 0
            || sel.positions > DRAFT_SELECT_MAX_POSITIONS
            || sel.candidates == 0
            || sel.candidates > DRAFT_SELECT_MAX_TOP_K
        {
            return false;
        }
        let Some(ws) = self.gpu_tree_ws.as_ref() else {
            return false;
        };
        if num_lanes > ws.max_lanes {
            return false;
        }
        model.device().supports_draft_select_tree()
            && model.device().supports_pack_relpos_gpu_tree_inputs()
    }

    fn lookup_rates_table(&self, is_stochastic: bool, match_tokens: usize) -> [[f32; 4]; 6] {
        self.lookup_acceptance
            .rate_table(is_stochastic, match_tokens)
    }

    fn gpu_softcap_mode(&self) -> DraftSelectSoftcapMode {
        match self.drafter.config().selector_softcap_mode {
            SelectorSoftcapMode::BeforeCorrection => DraftSelectSoftcapMode::BeforeCorrection,
            SelectorSoftcapMode::AfterCorrection => DraftSelectSoftcapMode::AfterCorrection,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_gpu_tree_lane_desc(
        &self,
        num_active_lanes: usize,
        anchor: u32,
        max_nodes: usize,
        slots: usize,
        sample_cfg: Option<dflash2::DraftSampleConfig>,
        suffix_match: Option<&spec::SuffixMatch>,
        marginal_cost_floor: f32,
        min_nodes: usize,
    ) -> DraftSelectTreeLaneDesc {
        let top_k = self.drafter.selector_geometry().candidates;
        let max_nodes = max_nodes.min(DRAFT_SELECT_MAX_NODES);
        let slots = slots.min(DRAFT_SELECT_MAX_POSITIONS);
        let mut desc = match sample_cfg {
            Some(cfg) => {
                let cal = self.sampled_calibration();
                DraftSelectTreeLaneDesc::stochastic(
                    anchor,
                    max_nodes,
                    slots,
                    top_k,
                    cfg.temperature,
                    cfg.top_k,
                    cfg.top_p,
                    cfg.min_p,
                    cfg.seed,
                    cfg.step_base,
                    cal.slope,
                    cal.intercepts,
                )
            }
            None => {
                let cal = if num_active_lanes == 1 {
                    self.single_lane_calibration()
                } else {
                    self.active_calibration()
                };
                DraftSelectTreeLaneDesc::greedy(
                    anchor,
                    max_nodes,
                    slots,
                    top_k,
                    cal.slope,
                    cal.intercepts,
                )
            }
        }
        .with_softcap(
            self.drafter.config().final_logit_softcapping,
            self.gpu_softcap_mode(),
        )
        .with_marginal_cost_pruning(marginal_cost_floor, min_nodes);
        if let Some(m) = suffix_match {
            let is_stochastic = sample_cfg.is_some();
            let take = m.proposals.len().min(max_nodes);
            if take > 0 && m.match_tokens >= spec::MIN_SUFFIX_MATCH_TOKENS {
                desc = desc.with_lookup(
                    m.match_tokens,
                    &m.proposals[..take],
                    self.lookup_rates_table(is_stochastic, m.match_tokens),
                );
            }
        }
        desc
    }

    fn accept_prob(&self) -> f32 {
        (self.ema_accept_succ / self.ema_accept_trials.max(1.0e-3)).clamp(0.15, 0.96)
    }

    fn observe_1sync_accept(&mut self, accepted_drafts: usize, max_depth: usize) {
        let depth = max_depth.max(accepted_drafts);
        let censored = depth > 0 && accepted_drafts >= depth;
        let trials = accepted_drafts + usize::from(!censored);
        if trials == 0 {
            return;
        }
        self.ema_accept_succ = 0.85 * self.ema_accept_succ + (accepted_drafts as f32);
        self.ema_accept_trials = 0.85 * self.ema_accept_trials + (trials as f32);
    }

    /// Expected emitted tokens for a tree of `n` draft nodes (`W = 1 + n`) given
    /// right-censored per-step geometric acceptance probability `p`.
    fn expected_1sync_tree_gain(n: usize, p: f64, is_compact_drafter: bool) -> f64 {
        let d = if is_compact_drafter { n.min(7) } else { n };
        let chain = if p >= 0.999 {
            1.0 + d as f64
        } else {
            (1.0 - p.powi((d + 1) as i32)) / (1.0 - p)
        };
        if n <= 7 || !is_compact_drafter {
            return chain.min(1.0 + n as f64);
        }
        // Extra nodes (`W = 9..=16`) add depth-1/depth-2 fallback sibling branches whose
        // value scales with observed chain length above the low-acceptance floor (`ema > 1.25`).
        let extra = (n - 7) as f64;
        let active_ema = ((chain - 1.0).max(0.0) - 1.25).max(0.0);
        let b1 = 0.22 * (extra / 2.0).clamp(0.0, 1.0);
        let b2 = 0.10 * ((extra - 2.0) / 2.0).clamp(0.0, 1.0);
        let b3 = 0.08 * ((extra - 4.0) / 4.0).clamp(0.0, 1.0);
        let branch_sum = active_ema * (b1 + b2 + b3);
        (chain + branch_sum).min(1.0 + n as f64)
    }

    #[inline]
    fn expected_1sync_lane_tokens(
        n: usize,
        p: f64,
        is_compact_drafter: bool,
        lookup: Option<LookupChainHint>,
        lookup_acceptance: &LookupAcceptance,
    ) -> f64 {
        match lookup {
            Some(h) => lookup_acceptance.expected_tree_total_tokens(
                h.is_stochastic,
                h.match_tokens,
                h.avail_len,
                1 + n,
                |d| Self::expected_1sync_tree_gain(d, p, is_compact_drafter),
            ),
            None => Self::expected_1sync_tree_gain(n, p, is_compact_drafter),
        }
    }

    #[inline]
    fn single_lane_1sync_cost(
        w: usize,
        kv_tokens: usize,
        kv_format: metal::kv_pool::KvFormat,
        online_kv: Option<(f64, f64, usize)>,
        measured_costs: Option<MeasuredStepCosts>,
    ) -> (f64, f64) {
        if let Some(mc) = measured_costs {
            let base_w = (mc.base_ms(w) + mc.drafter_1_ms).max(0.5);
            let prev_w_idx = w.saturating_sub(1).max(1);
            let prev_w = (mc.base_ms(prev_w_idx) + mc.drafter_1_ms).max(0.5);
            let kv_slope = mc.kv_slope_for_width(w, online_kv);
            let prev_kv_slope = mc.kv_slope_for_width(prev_w_idx, online_kv);
            let gqa = mc.gqa_ratio.max(1);
            let flat = w.saturating_mul(gqa);
            let prev_flat = prev_w_idx.saturating_mul(gqa);
            let kv_passes = if flat <= 64 {
                1.0
            } else {
                1.0 + ((flat - 64) as f64) / 64.0
            };
            let prev_kv_passes = if prev_flat <= 64 {
                1.0
            } else {
                1.0 + ((prev_flat - 64) as f64) / 64.0
            };
            let kv_1k = kv_tokens as f64 / 1_000.0;
            let kv_cost = kv_slope * kv_passes * kv_1k;
            let prev_kv_cost = prev_kv_slope * prev_kv_passes * kv_1k;
            let total = (base_w + kv_cost).max(1.0e-6);
            let delta = ((base_w + kv_cost) - (prev_w + prev_kv_cost)).max(0.0);
            return (total, delta);
        }
        let moe_frac =
            |rows: usize| -> f64 { 1.0 - (120.0f64 / 128.0f64).powi(rows.clamp(1, 64) as i32) };
        let moe_scale = |rows: usize, ref_rows: usize| -> f64 {
            let f_r = moe_frac(rows);
            let f_ref = moe_frac(ref_rows).max(1.0e-3);
            let gemv_adj = if rows <= 4 { 0.97 } else { 1.0 };
            (0.58 + 0.42 * (f_r / f_ref)) * gemv_adj
        };
        let attn_factor = if w <= 10 {
            1.0
        } else if w <= 16 {
            1.15
        } else {
            1.35
        };
        if let Some((base_ms, raw_per_pass_ms, ref_rows)) = online_kv {
            if kv_tokens > 0 {
                let ref_r = ref_rows.max(1);
                let scale = moe_scale(w, ref_r);
                let max_slope = if kv_format.element_bytes() >= 2 {
                    base_ms * 0.030
                } else {
                    base_ms * 0.015
                };
                let per_pass_ms = raw_per_pass_ms.min(max_slope);
                let total = (base_ms * scale
                    + per_pass_ms * attn_factor * (kv_tokens as f64 / 1_000.0))
                    .max(1.0e-6);
                let delta_moe = base_ms
                    * 0.24
                    * ((moe_frac(w) - moe_frac(w.saturating_sub(1).max(1))).max(0.0)
                        / moe_frac(ref_r).max(1.0e-3));
                return (total, delta_moe);
            }
        }
        let base = f64::from(Self::single_lane_tree_round_cost_for_kv_and_format(
            8, 0, kv_format,
        ))
        .max(1.0e-3);
        let kv_term = (f64::from(Self::single_lane_tree_round_cost_for_kv_and_format(
            8, kv_tokens, kv_format,
        )) - base)
            .max(0.0);
        let total = (base * moe_scale(w, 8) + kv_term * attn_factor).max(1.0e-6);
        let delta_moe = base
            * 0.24
            * ((moe_frac(w) - moe_frac(w.saturating_sub(1).max(1))).max(0.0)
                / moe_frac(8).max(1.0e-3));
        (total, delta_moe)
    }

    /// Whether a suffix-lookup match exceeding the 1-sync `W = 16` (`15`-node) descriptor
    /// cap yields strictly higher expected throughput on the 2-sync `W = 17..=32` tree
    /// path after accounting for the second command-buffer synchronization and KV pass cost.
    #[allow(clippy::too_many_arguments)]
    fn should_yield_1sync_to_wide_2sync_for_budget(
        lookup_acceptance: &LookupAcceptance,
        lookup: LookupChainHint,
        max_2sync_nodes: usize,
        kv_tokens: usize,
        kv_format: metal::kv_pool::KvFormat,
        online_kv: Option<(f64, f64, usize)>,
        measured_costs: Option<MeasuredStepCosts>,
        p_draft: f64,
        is_compact_drafter: bool,
    ) -> bool {
        let cap_nodes = lookup.avail_len.min(max_2sync_nodes);
        if cap_nodes <= DRAFT_SELECT_MAX_NODES {
            return false;
        }
        let p = p_draft.clamp(0.15, 0.96);
        let gain_16 = Self::expected_1sync_lane_tokens(
            DRAFT_SELECT_MAX_NODES,
            p,
            is_compact_drafter,
            Some(lookup),
            lookup_acceptance,
        );
        let (cost_16, _) = Self::single_lane_1sync_cost(
            1 + DRAFT_SELECT_MAX_NODES,
            kv_tokens,
            kv_format,
            online_kv,
            measured_costs,
        );
        let tps_16 = gain_16 / cost_16;
        // Second command buffer + host tree readback adds ~2% round overhead on top of
        // `single_lane_1sync_cost(w, kv)`.
        const EXTRA_SYNC_OVERHEAD: f64 = 1.02;
        for n in (DRAFT_SELECT_MAX_NODES + 1)..=cap_nodes {
            let gain_w = Self::expected_1sync_lane_tokens(
                n,
                p,
                is_compact_drafter,
                Some(lookup),
                lookup_acceptance,
            );
            let (cost_w, _) = Self::single_lane_1sync_cost(
                1 + n,
                kv_tokens,
                kv_format,
                online_kv,
                measured_costs,
            );
            if gain_w / (cost_w * EXTRA_SYNC_OVERHEAD) > tps_16 {
                return true;
            }
        }
        false
    }

    fn should_yield_1sync_to_wide_2sync(
        &self,
        num_lanes: usize,
        lookup: LookupChainHint,
        max_2sync_nodes: usize,
        kv_tokens: usize,
        kv_format: metal::kv_pool::KvFormat,
        lane_accept_prob: f32,
    ) -> bool {
        Self::should_yield_1sync_to_wide_2sync_for_budget(
            &self.lookup_acceptance,
            lookup,
            max_2sync_nodes,
            kv_tokens,
            kv_format,
            self.online_kv_pass_cost(num_lanes),
            self.measured_step_costs,
            f64::from(lane_accept_prob),
            self.drafter.config().block_size <= 8,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn choose_1sync_single_lane_for_budget(
        explicit_max_proposals: Option<usize>,
        lookup_acceptance: &LookupAcceptance,
        is_compact_drafter: bool,
        default_accept_prob: f32,
        online_kv: Option<(f64, f64, usize)>,
        measured_costs: Option<MeasuredStepCosts>,
        max_allowed: usize,
        remaining_tokens: Option<usize>,
        kv_tokens: usize,
        kv_format: metal::kv_pool::KvFormat,
        lookup: Option<LookupChainHint>,
        lane_accept_prob: Option<f32>,
    ) -> (usize, f32) {
        let rem_cap = remaining_tokens
            .map_or(DRAFT_SELECT_MAX_NODES, |rem| rem.saturating_sub(1))
            .min(max_allowed)
            .min(DRAFT_SELECT_MAX_NODES);
        if rem_cap == 0 {
            return (0, 0.0);
        }
        if let Some(explicit) = explicit_max_proposals {
            return (explicit.min(rem_cap), 0.0);
        }
        let p = f64::from(
            lane_accept_prob
                .unwrap_or(default_accept_prob)
                .clamp(0.15, 0.96),
        );
        if rem_cap == 1 {
            let (cost_w, delta_w) =
                Self::single_lane_1sync_cost(2, kv_tokens, kv_format, online_kv, measured_costs);
            let gain = Self::expected_1sync_lane_tokens(
                1,
                p,
                is_compact_drafter,
                lookup,
                lookup_acceptance,
            );
            let floor = DraftSelectTreeLaneDesc::compute_marginal_cost_floor(delta_w, cost_w, gain);
            return (1, floor);
        }
        // Hardware tile floor: `q6_matmul_sg_tensor_sk4_r8` / `split5_sk4_r8` (`rows <= 8`),
        // `relpos_paged_int8_tensor_gqa_split` (`b8`), and `block_size = 8` drafter all run
        // flat across `W <= 8`, so pricing searches `n in min_n..=rem_cap` (`min_n = min(7, rem_cap)`).
        let min_n = 7usize.min(rem_cap);
        let mut best_nodes = min_n;
        let mut best_tps = f64::NEG_INFINITY;
        let mut best_gain = 1.0f64;
        let mut best_cost = 1.0f64;
        let mut best_delta = 0.0f64;
        for n in min_n..=rem_cap {
            let w = 1 + n;
            let gain = Self::expected_1sync_lane_tokens(
                n,
                p,
                is_compact_drafter,
                lookup,
                lookup_acceptance,
            );
            let (cost_w, delta_w) =
                Self::single_lane_1sync_cost(w, kv_tokens, kv_format, online_kv, measured_costs);
            let tps = gain / cost_w;
            if tps > best_tps {
                best_tps = tps;
                best_nodes = n;
                best_gain = gain;
                best_cost = cost_w;
                best_delta = delta_w;
            }
        }
        let floor =
            DraftSelectTreeLaneDesc::compute_marginal_cost_floor(best_delta, best_cost, best_gain);
        (best_nodes, floor)
    }

    /// Choose fixed pre-draft per-lane `(max_nodes, marginal_cost_floor)` (`W = 1 + max_nodes <= 16`)
    /// for single-lane 1-sync/round speculative tree verification.
    fn plan_1sync_single_lane(
        &self,
        max_allowed: usize,
        remaining_tokens: Option<usize>,
        kv_tokens: usize,
        kv_format: metal::kv_pool::KvFormat,
        lookup: Option<LookupChainHint>,
        lane_accept_prob: Option<f32>,
    ) -> (usize, f32) {
        Self::choose_1sync_single_lane_for_budget(
            self.explicit_max_proposals,
            &self.lookup_acceptance,
            self.drafter.config().block_size <= 8,
            self.accept_prob(),
            self.online_kv_pass_cost(1),
            self.measured_step_costs,
            max_allowed,
            remaining_tokens,
            kv_tokens,
            kv_format,
            lookup,
            lane_accept_prob,
        )
    }

    /// Choose fixed pre-draft per-lane `max_nodes` (`W = 1 + max_nodes <= 16`) for
    /// single-lane 1-sync/round speculative tree verification.
    #[cfg(test)]
    fn choose_1sync_single_lane_max_nodes(
        &self,
        max_allowed: usize,
        remaining_tokens: Option<usize>,
        kv_tokens: usize,
        kv_format: metal::kv_pool::KvFormat,
        lookup: Option<LookupChainHint>,
        lane_accept_prob: Option<f32>,
    ) -> usize {
        self.plan_1sync_single_lane(
            max_allowed,
            remaining_tokens,
            kv_tokens,
            kv_format,
            lookup,
            lane_accept_prob,
        )
        .0
    }

    #[allow(clippy::too_many_arguments)]
    fn choose_1sync_multi_lane_for_budget(
        explicit_max_proposals: Option<usize>,
        lookup_acceptance: &LookupAcceptance,
        is_compact_drafter: bool,
        default_accept_prob: f32,
        online_kv: Option<(f64, f64, usize)>,
        measured_costs: Option<MeasuredStepCosts>,
        per_lane_budget_cap: usize,
        num_lanes: usize,
        proposal_rooms: &[usize],
        remaining_tokens: &[Option<usize>],
        kv_tokens: &[usize],
        kv_format: metal::kv_pool::KvFormat,
        lookups: &[Option<LookupChainHint>],
        lane_accept_probs: Option<&[f32]>,
    ) -> (Vec<usize>, Vec<f32>) {
        let mut caps = Vec::with_capacity(num_lanes);
        for i in 0..num_lanes {
            let rem_cap = remaining_tokens[i]
                .map_or(DRAFT_SELECT_MAX_NODES, |rem| rem.saturating_sub(1))
                .min(proposal_rooms[i])
                .min(DRAFT_SELECT_MAX_NODES);
            caps.push(rem_cap);
        }
        if let Some(explicit) = explicit_max_proposals {
            return (
                caps.into_iter().map(|c| explicit.min(c)).collect(),
                vec![0.0; num_lanes],
            );
        }

        let lane_p = |i: usize| -> f64 {
            f64::from(
                lane_accept_probs
                    .and_then(|e| e.get(i).copied())
                    .unwrap_or(default_accept_prob)
                    .clamp(0.15, 0.96),
            )
        };
        let lane_lookup =
            |i: usize| -> Option<LookupChainHint> { lookups.get(i).copied().flatten() };

        if num_lanes == 2 {
            let max_kv = kv_tokens[0].max(kv_tokens[1]);
            let moe_frac =
                |rows: usize| -> f64 { 1.0 - (120.0f64 / 128.0f64).powi(rows.clamp(1, 64) as i32) };
            let moe_scale = |rows: usize, ref_rows: usize| -> f64 {
                let f_r = moe_frac(rows);
                let f_ref = moe_frac(ref_rows).max(1.0e-3);
                0.55 + 0.45 * (f_r / f_ref)
            };
            let lane_attn_f = |w: usize| -> f64 {
                if w <= 10 {
                    1.0
                } else if w <= 16 {
                    1.15
                } else {
                    1.35
                }
            };
            let pair_cost = |w0: usize, w1: usize| -> (f64, f64) {
                let total_rows = w0 + w1;
                if let Some(mc) = measured_costs {
                    let base_t = (mc.pair_base_ms(total_rows) + mc.drafter_2_ms).max(0.5);
                    let prev_t = (mc.pair_base_ms(total_rows.saturating_sub(1).max(2))
                        + mc.drafter_2_ms)
                        .max(0.5);
                    let max_w = w0.max(w1);
                    let kv_slope = mc.kv_slope_for_width(max_w, online_kv);
                    let kv_1k = (kv_tokens[0] + kv_tokens[1]) as f64 / 1_000.0;
                    let total = (base_t + kv_slope * kv_1k).max(1.0e-6);
                    let delta = (base_t - prev_t).max(0.0);
                    return (total, delta);
                }
                let weighted_kv = lane_attn_f(w0) * (kv_tokens[0] as f64)
                    + lane_attn_f(w1) * (kv_tokens[1] as f64);
                if let Some((base_ms, raw_per_pass_ms, ref_rows)) = online_kv {
                    if max_kv > 0 {
                        let ref_r = ref_rows.max(2);
                        let scale = moe_scale(total_rows, ref_r);
                        let max_slope = if kv_format.element_bytes() >= 2 {
                            base_ms * 0.030
                        } else {
                            base_ms * 0.015
                        };
                        let per_pass_ms = raw_per_pass_ms.min(max_slope);
                        let kv_1k = weighted_kv / 1_000.0;
                        let total = (base_ms * scale + per_pass_ms * kv_1k).max(1.0e-6);
                        let delta = base_ms
                            * 0.25
                            * ((moe_frac(total_rows)
                                - moe_frac(total_rows.saturating_sub(1).max(2)))
                            .max(0.0)
                                / moe_frac(ref_r).max(1.0e-3));
                        return (total, delta);
                    }
                }
                let base =
                    f64::from(Self::two_lane_tree_round_cost_for_kv(16, 0, kv_format)).max(1.0e-3);
                let kv_term =
                    (f64::from(Self::two_lane_tree_round_cost_for_kv(24, max_kv, kv_format))
                        - f64::from(Self::two_lane_tree_round_cost_for_kv(24, 0, kv_format)))
                    .max(0.0);
                let kv_scale = weighted_kv / (2.0 * (max_kv.max(1) as f64));
                let total =
                    (base * moe_scale(total_rows, 16) + kv_term * kv_scale.max(0.5)).max(1.0e-6);
                let delta = base
                    * 0.25
                    * ((moe_frac(total_rows) - moe_frac(total_rows.saturating_sub(1).max(2)))
                        .max(0.0)
                        / moe_frac(16).max(1.0e-3));
                (total, delta)
            };

            let p0 = lane_p(0);
            let p1 = lane_p(1);
            let l0 = lane_lookup(0);
            let l1 = lane_lookup(1);

            let mut gains0 = [1.0f64; DRAFT_SELECT_MAX_NODES + 1];
            let mut gains1 = [1.0f64; DRAFT_SELECT_MAX_NODES + 1];
            for (n, slot) in gains0.iter_mut().enumerate().take(caps[0] + 1).skip(1) {
                *slot = Self::expected_1sync_lane_tokens(
                    n,
                    p0,
                    is_compact_drafter,
                    l0,
                    lookup_acceptance,
                );
            }
            for (n, slot) in gains1.iter_mut().enumerate().take(caps[1] + 1).skip(1) {
                *slot = Self::expected_1sync_lane_tokens(
                    n,
                    p1,
                    is_compact_drafter,
                    l1,
                    lookup_acceptance,
                );
            }

            if caps[0] == 0 || caps[1] == 0 {
                return (vec![caps[0], caps[1]], vec![0.0, 0.0]);
            }

            let min_n0 = 7usize.min(caps[0]);
            let min_n1 = 7usize.min(caps[1]);
            let mut best = [min_n0, min_n1];
            let mut best_tps = f64::NEG_INFINITY;
            let mut best_cost = 1.0f64;
            let mut best_delta = 0.0f64;
            for (n0, &gain0) in gains0.iter().enumerate().take(caps[0] + 1).skip(min_n0) {
                for (n1, &gain1) in gains1.iter().enumerate().take(caps[1] + 1).skip(min_n1) {
                    let gain = gain0 + gain1;
                    let (cost, delta) = pair_cost(1 + n0, 1 + n1);
                    let tps = gain / cost;
                    if tps > best_tps {
                        best_tps = tps;
                        best = [n0, n1];
                        best_cost = cost;
                        best_delta = delta;
                    }
                }
            }
            let f0 = DraftSelectTreeLaneDesc::compute_marginal_cost_floor(
                best_delta,
                best_cost,
                gains0[best[0]],
            );
            let f1 = DraftSelectTreeLaneDesc::compute_marginal_cost_floor(
                best_delta,
                best_cost,
                gains1[best[1]],
            );
            return (vec![best[0], best[1]], vec![f0, f1]);
        }

        // General `c >= 3`: allocate up to `num_lanes * per_lane_cap` total proposals
        // dynamically across lanes by marginal `gain / batch_cost`.
        let per_lane_cap = per_lane_budget_cap.clamp(1, DRAFT_SELECT_MAX_NODES);
        let max_total_proposals = (num_lanes * per_lane_cap)
            .max(num_lanes)
            .min(caps.iter().sum());
        let mut nodes: Vec<usize> = caps.iter().map(|&c| usize::from(c > 0)).collect();
        let mut gain_tables: Vec<[f64; DRAFT_SELECT_MAX_NODES + 1]> = Vec::with_capacity(num_lanes);
        for (i, &cap_i) in caps.iter().enumerate().take(num_lanes) {
            let p_i = lane_p(i);
            let l_i = lane_lookup(i);
            let mut tbl = [1.0f64; DRAFT_SELECT_MAX_NODES + 1];
            for (n, slot) in tbl.iter_mut().enumerate().take(cap_i + 1).skip(1) {
                *slot = Self::expected_1sync_lane_tokens(
                    n,
                    p_i,
                    is_compact_drafter,
                    l_i,
                    lookup_acceptance,
                );
            }
            gain_tables.push(tbl);
        }
        let batch_cost = |cur_nodes: &[usize]| -> (f64, f64) {
            let total_rows: usize = cur_nodes.iter().map(|&n| 1 + n).sum();
            let any_bq64 = cur_nodes.iter().any(|&n| 1 + n > 10);
            let attn_f = if any_bq64 { 1.25 } else { 1.0 };
            let moe_frac = |rows: usize| -> f64 {
                1.0 - (120.0f64 / 128.0f64).powi(rows.clamp(1, 128) as i32)
            };
            let ref_r = (num_lanes * 4).max(num_lanes);
            let f_ref = moe_frac(ref_r).max(1.0e-3);
            let scale = 0.42 + 0.58 * (moe_frac(total_rows) / f_ref);
            let sum_kv_1k: f64 = kv_tokens.iter().map(|&k| k as f64 / 1_000.0).sum();
            let kv_weight = if kv_format.element_bytes() >= 2 {
                0.008
            } else {
                0.004
            };
            let total = (scale + kv_weight * attn_f * sum_kv_1k).max(1.0e-6);
            let delta = 0.25
                * ((moe_frac(total_rows) - moe_frac(total_rows.saturating_sub(1).max(num_lanes)))
                    .max(0.0)
                    / f_ref);
            (total, delta)
        };
        let mut cur_gain: f64 = nodes
            .iter()
            .enumerate()
            .map(|(i, &n)| gain_tables[i][n])
            .sum();
        let (mut cur_cost, mut cur_delta) = batch_cost(&nodes);
        let mut cur_tps = cur_gain / cur_cost;
        loop {
            let used: usize = nodes.iter().sum();
            if used >= max_total_proposals {
                break;
            }
            let rem = max_total_proposals - used;
            let mut best_step: Option<(usize, usize, f64, f64, f64, f64)> = None;
            for i in 0..num_lanes {
                let max_n = caps[i].min(nodes[i] + rem);
                for cand_n in (nodes[i] + 1)..=max_n {
                    let next_gain = cur_gain - gain_tables[i][nodes[i]] + gain_tables[i][cand_n];
                    let prev_n = nodes[i];
                    nodes[i] = cand_n;
                    let (next_cost, next_delta) = batch_cost(&nodes);
                    nodes[i] = prev_n;
                    let next_tps = next_gain / next_cost;
                    if next_tps > cur_tps
                        && best_step.is_none_or(|(_, _, _, _, _, bt)| next_tps > bt)
                    {
                        best_step = Some((i, cand_n, next_gain, next_cost, next_delta, next_tps));
                    }
                }
            }
            if let Some((wi, wn, wg, wc, wd, wt)) = best_step {
                nodes[wi] = wn;
                cur_gain = wg;
                cur_cost = wc;
                cur_delta = wd;
                cur_tps = wt;
            } else {
                break;
            }
        }
        let floors: Vec<f32> = nodes
            .iter()
            .enumerate()
            .map(|(i, &n)| {
                DraftSelectTreeLaneDesc::compute_marginal_cost_floor(
                    cur_delta,
                    cur_cost,
                    gain_tables[i][n],
                )
            })
            .collect();
        (nodes, floors)
    }

    #[allow(clippy::too_many_arguments)]
    fn plan_1sync_multi_lane(
        &self,
        num_lanes: usize,
        proposal_rooms: &[usize],
        remaining_tokens: &[Option<usize>],
        kv_tokens: &[usize],
        kv_format: metal::kv_pool::KvFormat,
        lookups: &[Option<LookupChainHint>],
        lane_accept_probs: Option<&[f32]>,
    ) -> (Vec<usize>, Vec<f32>) {
        let per_lane_cap = self
            .verify_budget
            .max_candidate_proposals_per_lane(num_lanes)
            .min(DRAFT_SELECT_MAX_NODES);
        Self::choose_1sync_multi_lane_for_budget(
            self.explicit_max_proposals,
            &self.lookup_acceptance,
            self.drafter.config().block_size <= 8,
            self.accept_prob(),
            self.online_kv_pass_cost(num_lanes),
            self.measured_step_costs,
            per_lane_cap,
            num_lanes,
            proposal_rooms,
            remaining_tokens,
            kv_tokens,
            kv_format,
            lookups,
            lane_accept_probs,
        )
    }

    /// Choose fixed pre-draft per-lane `max_nodes` (`W_i = 1 + max_nodes_i <= 16`) for
    /// multi-lane (`c >= 2`) 1-sync/round speculative tree verification.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    fn choose_1sync_multi_lane_max_nodes(
        &self,
        num_lanes: usize,
        proposal_rooms: &[usize],
        remaining_tokens: &[Option<usize>],
        kv_tokens: &[usize],
        kv_format: metal::kv_pool::KvFormat,
        lookups: &[Option<LookupChainHint>],
        lane_accept_probs: Option<&[f32]>,
    ) -> Vec<usize> {
        self.plan_1sync_multi_lane(
            num_lanes,
            proposal_rooms,
            remaining_tokens,
            kv_tokens,
            kv_format,
            lookups,
            lane_accept_probs,
        )
        .0
    }

    fn read_gpu_tree_from_ws(
        ws: &DraftSelectTreeWorkspace,
        lane_idx: usize,
        fixed_width: usize,
    ) -> DraftTree {
        let width_bytes = ws.verify_width.as_bytes();
        let raw_w = u32::from_le_bytes([
            width_bytes[lane_idx * 4],
            width_bytes[lane_idx * 4 + 1],
            width_bytes[lane_idx * 4 + 2],
            width_bytes[lane_idx * 4 + 3],
        ]) as usize;
        let actual_w = raw_w.clamp(1, fixed_width.min(DRAFT_SELECT_MAX_WIDTH));
        let base = lane_idx * DRAFT_SELECT_MAX_WIDTH;
        let tok_bytes = ws.verify_tokens.as_bytes();
        let par_bytes = ws.verify_parent.as_bytes();
        let dep_bytes = ws.verify_depths.as_bytes();

        let mut tokens = Vec::with_capacity(actual_w);
        let mut parent = Vec::with_capacity(actual_w);
        let mut depths = Vec::with_capacity(actual_w);
        let mut children = vec![Vec::new(); actual_w];

        for r in 0..actual_w {
            let off = (base + r) * 4;
            tokens.push(u32::from_le_bytes([
                tok_bytes[off],
                tok_bytes[off + 1],
                tok_bytes[off + 2],
                tok_bytes[off + 3],
            ]));
            let p = i32::from_le_bytes([
                par_bytes[off],
                par_bytes[off + 1],
                par_bytes[off + 2],
                par_bytes[off + 3],
            ]);
            parent.push(p);
            depths.push(u32::from_le_bytes([
                dep_bytes[off],
                dep_bytes[off + 1],
                dep_bytes[off + 2],
                dep_bytes[off + 3],
            ]));
            if r > 0 && p >= 0 && (p as usize) < r {
                children[p as usize].push(r);
            }
        }
        DraftTree {
            tokens,
            parent,
            depths,
            children,
        }
    }

    fn collect_sampled_labels_from_gpu_meta(
        ws: &DraftSelectTreeWorkspace,
        lane_idx: usize,
        tree: &DraftTree,
        accepted_rows: &[usize],
        target_next: &[u32],
    ) -> Vec<CalibrationLabel> {
        let meta_off = SpecTreeRejectMeta::lane_byte_offset(lane_idx);
        let meta_raw = &ws.spec_meta.as_bytes()
            [meta_off..meta_off + metal::nn::draft_select_tree::SPEC_TREE_REJECT_META_BYTES];
        let Ok(meta) = SpecTreeRejectMeta::from_bytes(meta_raw) else {
            return Vec::new();
        };
        let w = tree.width();
        let mut out = Vec::new();
        for &parent_row in accepted_rows {
            if parent_row >= w || parent_row >= target_next.len() {
                continue;
            }
            let num_cands = meta.row_meta[parent_row][0] as usize;
            let num_children = meta.row_meta[parent_row][1] as usize;
            let edge_offset = meta.row_meta[parent_row][2] as usize;
            if num_children == 0
                || num_cands <= 1
                || edge_offset >= DRAFT_SELECT_MAX_WIDTH
                || edge_offset + num_children > DRAFT_SELECT_MAX_WIDTH
            {
                continue;
            }
            let base_probs = &meta.cand_probs[edge_offset];
            let selected = target_next[parent_row];
            let mut rem_cap = 1.0f32;
            for j in 0..num_children {
                let child_row = meta.edge_meta[edge_offset + j][0] as usize;
                let cand_slot = meta.edge_meta[edge_offset + j][1] as usize;
                if child_row >= w {
                    continue;
                }
                let pos = (tree.depths[child_row] as usize).saturating_sub(1);
                if pos >= CALIBRATION_POSITIONS {
                    continue;
                }
                let q = base_probs.get(cand_slot).copied().unwrap_or(0.0);
                if q > 0.0 && q <= 1.0 && rem_cap > 0.0 {
                    let qc = q.clamp(1.0e-6, 1.0 - 1.0e-6);
                    let logit_q = (qc / (1.0 - qc)).ln();
                    let accepted = tree.tokens[child_row] == selected;
                    out.push(CalibrationLabel {
                        position: pos,
                        logit_q,
                        accepted,
                        cap: rem_cap.clamp(0.0, 1.0),
                    });
                    rem_cap = (rem_cap - q).max(0.0);
                }
            }
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn collect_lookup_obs_from_selector_bufs(
        &self,
        ids_buf: &Buffer,
        unary_buf: &Buffer,
        pairs_buf: &Buffer,
        ids_byte_off: usize,
        unary_byte_off: usize,
        pairs_byte_off: usize,
        slots: usize,
        top_k: usize,
        suffix_match: &spec::SuffixMatch,
        emitted_tokens: &[u32],
        is_stochastic: bool,
    ) -> Vec<LookupObservation> {
        if suffix_match.match_tokens < spec::MIN_SUFFIX_MATCH_TOKENS
            || suffix_match.proposals.is_empty()
            || emitted_tokens.is_empty()
        {
            return Vec::new();
        }
        let ids_raw = ids_buf.as_bytes();
        let unary_raw = unary_buf.as_bytes();
        let pairs_raw = pairs_buf.as_bytes();
        let softcap = self.drafter.config().final_logit_softcapping;
        let mode = self.drafter.config().selector_softcap_mode;
        let read_u32 = |raw: &[u8], off: usize| -> u32 {
            u32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]])
        };
        let read_f32 = |raw: &[u8], off: usize| -> f32 {
            f32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]])
        };
        let score_edge = |u: f32, p: f32| -> f32 {
            match softcap {
                Some(cap) if cap > 0.0 && cap.is_finite() => match mode {
                    SelectorSoftcapMode::BeforeCorrection => cap * (u / cap).tanh() + p,
                    SelectorSoftcapMode::AfterCorrection => cap * ((u + p) / cap).tanh(),
                },
                _ => u + p,
            }
        };

        let limit = suffix_match.proposals.len().min(emitted_tokens.len());
        let mut out = Vec::with_capacity(limit);
        let mut parent_cand_opt = (slots > 0 && top_k > 0).then_some(0usize);
        for (depth, (&emitted, &ltok)) in emitted_tokens
            .iter()
            .zip(suffix_match.proposals.iter())
            .take(limit)
            .enumerate()
        {
            let agreement = if depth < slots && top_k > 0 {
                let mut cand_pos = None;
                let mut best_k = 0usize;
                let mut best_s = f32::NEG_INFINITY;
                let mut top_tok = None;
                for k in 0..top_k {
                    let cid = read_u32(ids_raw, ids_byte_off + (depth * top_k + k) * 4);
                    if cand_pos.is_none() && cid == ltok {
                        cand_pos = Some(k);
                    }
                    if let Some(pc) = parent_cand_opt {
                        let u = read_f32(unary_raw, unary_byte_off + (depth * top_k + k) * 4);
                        let p = read_f32(
                            pairs_raw,
                            pairs_byte_off + ((depth * top_k + pc) * top_k + k) * 4,
                        );
                        let s = score_edge(u, p);
                        if s.is_finite() && s > best_s {
                            best_s = s;
                            best_k = k;
                            top_tok = Some(cid);
                        }
                    } else if k == 0 {
                        top_tok = Some(cid);
                    }
                }
                let agr = if top_tok == Some(ltok) {
                    LookupAgreement::Top
                } else if cand_pos.is_some() {
                    LookupAgreement::Candidate
                } else {
                    LookupAgreement::Absent
                };
                parent_cand_opt = cand_pos;
                let _ = best_k;
                agr
            } else {
                parent_cand_opt = None;
                LookupAgreement::Unknown
            };
            let accepted = emitted == ltok;
            out.push(LookupObservation {
                is_stochastic,
                match_tokens: suffix_match.match_tokens,
                depth,
                agreement,
                accepted,
            });
            if !accepted {
                break;
            }
        }
        out
    }
}

/// Content-addressed identity of one visual span inside a tokenized prompt,
/// ensuring two distinct images with identical placeholder lengths never alias
/// inside [`InklingPrefixCache`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct VisualPrefixSpan {
    start: usize,
    len: usize,
    digest: [u8; 32],
}

/// Bounded LRU cache of decoded & patchified [`PreparedInklingImage`] keyed by
/// raw encoded image SHA-256 bytes, giving zero-decode cache hits on Turn 2+ reuse.
struct InklingPreparedImageCache {
    budget_bytes: usize,
    live_bytes: usize,
    entries: VecDeque<([u8; 32], Arc<PreparedInklingImage>, usize)>,
}

impl InklingPreparedImageCache {
    fn new(budget_bytes: usize) -> Self {
        Self {
            budget_bytes,
            live_bytes: 0,
            entries: VecDeque::new(),
        }
    }

    fn get(&mut self, raw_digest: &[u8; 32]) -> Option<Arc<PreparedInklingImage>> {
        let pos = self.entries.iter().position(|(k, _, _)| k == raw_digest)?;
        let entry = self.entries.remove(pos)?;
        let img = Arc::clone(&entry.1);
        self.entries.push_back(entry);
        Some(img)
    }

    fn insert(&mut self, raw_digest: [u8; 32], image: Arc<PreparedInklingImage>) {
        let bytes = image.patches_bf16.len();
        if bytes > self.budget_bytes {
            return;
        }
        if let Some(pos) = self.entries.iter().position(|(k, _, _)| *k == raw_digest) {
            if let Some((_, _, old_bytes)) = self.entries.remove(pos) {
                self.live_bytes = self.live_bytes.saturating_sub(old_bytes);
            }
        }
        while self.live_bytes.saturating_add(bytes) > self.budget_bytes {
            let Some((_, _, evicted_bytes)) = self.entries.pop_front() else {
                break;
            };
            self.live_bytes = self.live_bytes.saturating_sub(evicted_bytes);
        }
        self.live_bytes = self.live_bytes.saturating_add(bytes);
        self.entries.push_back((raw_digest, image, bytes));
    }

    fn evict_fraction(&mut self, fraction: f64) {
        if self.entries.is_empty() || fraction <= 0.0 {
            return;
        }
        if fraction >= 1.0 {
            self.entries.clear();
            self.live_bytes = 0;
            return;
        }
        let remove = ((self.entries.len() as f64) * fraction).ceil() as usize;
        for _ in 0..remove.min(self.entries.len()) {
            if let Some((_, _, b)) = self.entries.pop_front() {
                self.live_bytes = self.live_bytes.saturating_sub(b);
            }
        }
    }
}

/// Bounded LRU cache of encoded GPU visual feature buffers (`[merged, hidden]` FP32),
/// keyed by [`PreparedInklingImage::digest`].
struct InklingVisualFeatureCache {
    budget_bytes: usize,
    live_bytes: usize,
    entries: VecDeque<([u8; 32], Arc<Buffer>, usize)>,
}

impl InklingVisualFeatureCache {
    fn new(budget_bytes: usize) -> Self {
        Self {
            budget_bytes,
            live_bytes: 0,
            entries: VecDeque::new(),
        }
    }

    fn get(&mut self, digest: &[u8; 32]) -> Option<Arc<Buffer>> {
        let pos = self.entries.iter().position(|(k, _, _)| k == digest)?;
        let entry = self.entries.remove(pos)?;
        let buf = Arc::clone(&entry.1);
        self.entries.push_back(entry);
        Some(buf)
    }

    fn insert(&mut self, digest: [u8; 32], buf: Arc<Buffer>) {
        let bytes = buf.len();
        if bytes > self.budget_bytes {
            return;
        }
        if let Some(pos) = self.entries.iter().position(|(k, _, _)| *k == digest) {
            if let Some((_, _, old_bytes)) = self.entries.remove(pos) {
                self.live_bytes = self.live_bytes.saturating_sub(old_bytes);
            }
        }
        while self.live_bytes.saturating_add(bytes) > self.budget_bytes {
            let Some((_, _, evicted_bytes)) = self.entries.pop_front() else {
                break;
            };
            self.live_bytes = self.live_bytes.saturating_sub(evicted_bytes);
        }
        self.live_bytes = self.live_bytes.saturating_add(bytes);
        self.entries.push_back((digest, buf, bytes));
    }

    fn evict_fraction(&mut self, fraction: f64) {
        if self.entries.is_empty() || fraction <= 0.0 {
            return;
        }
        if fraction >= 1.0 {
            self.entries.clear();
            self.live_bytes = 0;
            return;
        }
        let remove = ((self.entries.len() as f64) * fraction).ceil() as usize;
        for _ in 0..remove.min(self.entries.len()) {
            if let Some((_, _, b)) = self.entries.pop_front() {
                self.live_bytes = self.live_bytes.saturating_sub(b);
            }
        }
    }
}

/// Dual-tier zero-copy [`PageBacking`] storing one `Global` [`PhysicalPage`] (`[p * P .. (p + 1) * P)`)
/// and an optional `Local` SWA [`PhysicalPage`] (populated only for pages inside at least one
/// Radix checkpoint's active `sliding_window`, allowing older SWA pages to return immediately
/// to `local_kv_pool`'s free list).
#[derive(Debug)]
struct InklingPageBacking {
    global: Option<Arc<PhysicalPage>>,
    local: Mutex<Option<Arc<PhysicalPage>>>,
}

impl InklingPageBacking {
    fn new(global: Option<Arc<PhysicalPage>>, local: Option<Arc<PhysicalPage>>) -> Self {
        Self {
            global,
            local: Mutex::new(local),
        }
    }

    fn global_page(&self) -> Option<Arc<PhysicalPage>> {
        self.global.as_ref().map(Arc::clone)
    }

    fn local_page(&self) -> Option<Arc<PhysicalPage>> {
        self.local
            .lock()
            .expect("InklingPageBacking lock poisoned")
            .as_ref()
            .map(Arc::clone)
    }

    fn ensure_local_page(&self, page: &Arc<PhysicalPage>) {
        let mut guard = self.local.lock().expect("InklingPageBacking lock poisoned");
        if guard.is_none() {
            *guard = Some(Arc::clone(page));
        }
    }
}

impl PageBacking for InklingPageBacking {
    fn len(&self) -> usize {
        let g = self.global.as_ref().map_or(0, |p| p.len());
        let l = self
            .local
            .lock()
            .expect("InklingPageBacking lock poisoned")
            .as_ref()
            .map_or(0, |p| p.len());
        g.saturating_add(l)
    }

    fn as_bytes(&self) -> &[u8] {
        self.global.as_ref().map_or(&[], |p| p.as_bytes())
    }

    fn slot_id(&self) -> Option<u32> {
        self.global.as_ref().map(|p| p.slot_id())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Map image placeholder spans `[start .. start + len)` onto deterministic high-bit
/// content-addressed keys (`0x8000_0000 | hash31(digest, len, offset)`) that never
/// collide with vocabulary token IDs (`< 2^31`), enabling pre-image text sharing,
/// multi-image multi-turn reuse, and strict non-aliasing in a single Radix Tree.
fn build_cache_key_tokens<'a>(
    prompt_tokens: &'a [u32],
    visual_spans: &[VisualPrefixSpan],
) -> Cow<'a, [u32]> {
    if visual_spans.is_empty() {
        return Cow::Borrowed(prompt_tokens);
    }
    let mut keys = prompt_tokens.to_vec();
    for span in visual_spans {
        let d0 = u64::from_le_bytes(span.digest[0..8].try_into().unwrap());
        let d1 = u64::from_le_bytes(span.digest[8..16].try_into().unwrap());
        let d2 = u64::from_le_bytes(span.digest[16..24].try_into().unwrap());
        let d3 = u64::from_le_bytes(span.digest[24..32].try_into().unwrap());
        let base_seed = d0
            ^ d1.rotate_left(17)
            ^ d2.rotate_left(34)
            ^ d3.rotate_left(51)
            ^ (span.len as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        for k in 0..span.len {
            let pos = span.start.saturating_add(k);
            if pos >= keys.len() {
                break;
            }
            let mut z = base_seed.wrapping_add((k as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9));
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^= z >> 31;
            keys[pos] = 0x8000_0000u32 | ((z as u32) & 0x7fff_ffff);
        }
    }
    Cow::Owned(keys)
}

fn encode_drafter_snapshot_opt(snap: Option<&DrafterContextSnapshot>) -> Vec<u8> {
    let Some(ds) = snap else {
        return vec![0u8];
    };
    let payload_bytes: usize = ds
        .keys
        .iter()
        .chain(ds.values.iter())
        .map(|b| 4 + b.len())
        .sum();
    let mut out = Vec::with_capacity(1 + 8 + 8 + 4 + payload_bytes);
    out.push(1u8);
    out.extend_from_slice(&ds.committed.to_le_bytes());
    out.extend_from_slice(&(ds.active_rows as u64).to_le_bytes());
    out.extend_from_slice(&(ds.keys.len() as u32).to_le_bytes());
    for (k, v) in ds.keys.iter().zip(ds.values.iter()) {
        out.extend_from_slice(&(k.len() as u32).to_le_bytes());
        out.extend_from_slice(k);
        out.extend_from_slice(&(v.len() as u32).to_le_bytes());
        out.extend_from_slice(v);
    }
    out
}

fn decode_drafter_snapshot_for_depth(
    bytes: &[u8],
    depth: usize,
) -> Result<Option<DrafterContextSnapshot>, ()> {
    Ok(decode_drafter_snapshot_opt(bytes)?.filter(|ds| ds.committed as usize == depth))
}

/// Whether a prefill chunk must capture and commit hidden states to the
/// drafter's KV ring.
///
/// Even `max_tokens == Some(1)` warmup / prefix-building requests must keep
/// `lane.context.committed` synchronized across every chunk up to their final
/// planned prefix checkpoint (`has_remaining_ckpts`), so restoring that
/// checkpoint in a later turn preserves `synced_len() == snap_pos` and enables
/// speculative decoding immediately.
const fn prefill_needs_spec_commit(
    has_spec: bool,
    has_lane: bool,
    has_remaining_ckpts: bool,
    max_tokens: Option<u32>,
) -> bool {
    has_spec && has_lane && (has_remaining_ckpts || !matches!(max_tokens, Some(m) if m <= 1))
}

fn decode_drafter_snapshot_opt(bytes: &[u8]) -> Result<Option<DrafterContextSnapshot>, ()> {
    let Some(&tag) = bytes.first() else {
        return Err(());
    };
    if tag == 0 {
        return if bytes.len() == 1 { Ok(None) } else { Err(()) };
    }
    if tag != 1 || bytes.len() < 21 {
        return Err(());
    }
    let committed = u64::from_le_bytes(bytes[1..9].try_into().map_err(|_| ())?);
    let active_rows = usize::try_from(u64::from_le_bytes(bytes[9..17].try_into().map_err(|_| ())?))
        .map_err(|_| ())?;
    let layers = u32::from_le_bytes(bytes[17..21].try_into().map_err(|_| ())?) as usize;
    let mut cursor = 21usize;
    let mut keys = Vec::with_capacity(layers.min(64));
    let mut values = Vec::with_capacity(layers.min(64));
    for _ in 0..layers {
        let mut take = |buf: &[u8]| -> Result<Vec<u8>, ()> {
            if cursor.saturating_add(4) > buf.len() {
                return Err(());
            }
            let len =
                u32::from_le_bytes(buf[cursor..cursor + 4].try_into().map_err(|_| ())?) as usize;
            cursor += 4;
            if cursor.saturating_add(len) > buf.len() {
                return Err(());
            }
            let v = buf[cursor..cursor + len].to_vec();
            cursor += len;
            Ok(v)
        };
        keys.push(take(bytes)?);
        values.push(take(bytes)?);
    }
    if cursor != bytes.len() {
        return Err(());
    }
    Ok(Some(DrafterContextSnapshot {
        committed,
        active_rows,
        keys,
        values,
    }))
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum InklingColdPageError {
    PayloadTooLarge { kind: &'static str, len: usize },
    TruncatedHeader { len: usize },
    InvalidMagic,
    UnsupportedVersion { found: u32 },
    InvalidFlags { flags: u8 },
    NonZeroReserved,
    UnexpectedLengthForAbsent { kind: &'static str, len: usize },
    LengthMismatch { expected: usize, found: usize },
}

impl fmt::Display for InklingColdPageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PayloadTooLarge { kind, len } => {
                write!(f, "cold {kind} page slice too large ({len} bytes)")
            }
            Self::TruncatedHeader { len } => {
                write!(
                    f,
                    "cold page payload header truncated ({len} < {COLD_PAGE_HEADER_BYTES} bytes)"
                )
            }
            Self::InvalidMagic => f.write_str("invalid cold page payload magic"),
            Self::UnsupportedVersion { found } => {
                write!(f, "unsupported cold page payload version {found}")
            }
            Self::InvalidFlags { flags } => {
                write!(f, "invalid cold page payload flags 0x{flags:02x}")
            }
            Self::NonZeroReserved => f.write_str("non-zero reserved bytes in cold page header"),
            Self::UnexpectedLengthForAbsent { kind, len } => {
                write!(
                    f,
                    "cold page header declares {len} bytes for absent {kind} slice"
                )
            }
            Self::LengthMismatch { expected, found } => {
                write!(
                    f,
                    "cold page payload length mismatch: expected {expected} bytes, found {found}"
                )
            }
        }
    }
}

impl std::error::Error for InklingColdPageError {}

/// Deterministic versioned per-page cold-tier payload carrying a `Global` KV
/// page byte slice and an optional `Local` SWA KV page byte slice.
#[derive(Debug, Clone, PartialEq, Eq)]
struct InklingColdPagePayload<'a> {
    global: Option<&'a [u8]>,
    local: Option<&'a [u8]>,
}

impl<'a> InklingColdPagePayload<'a> {
    fn to_bytes(&self) -> Result<Vec<u8>, InklingColdPageError> {
        let mut flags = 0u8;
        let global_bytes = match self.global {
            Some(bytes) => {
                flags |= COLD_PAGE_FLAG_HAS_GLOBAL;
                bytes
            }
            None => &[],
        };
        let local_bytes = match self.local {
            Some(bytes) => {
                flags |= COLD_PAGE_FLAG_HAS_LOCAL;
                bytes
            }
            None => &[],
        };
        let global_len = u32::try_from(global_bytes.len()).map_err(|_| {
            InklingColdPageError::PayloadTooLarge {
                kind: "global",
                len: global_bytes.len(),
            }
        })?;
        let local_len = u32::try_from(local_bytes.len()).map_err(|_| {
            InklingColdPageError::PayloadTooLarge {
                kind: "local",
                len: local_bytes.len(),
            }
        })?;
        let total = COLD_PAGE_HEADER_BYTES
            .checked_add(global_bytes.len())
            .and_then(|n| n.checked_add(local_bytes.len()))
            .ok_or(InklingColdPageError::PayloadTooLarge {
                kind: "combined",
                len: usize::MAX,
            })?;
        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(&COLD_PAGE_MAGIC);
        out.extend_from_slice(&COLD_PAGE_VERSION.to_le_bytes());
        out.push(flags);
        out.extend_from_slice(&[0u8; 3]);
        out.extend_from_slice(&global_len.to_le_bytes());
        out.extend_from_slice(&local_len.to_le_bytes());
        out.extend_from_slice(global_bytes);
        out.extend_from_slice(local_bytes);
        Ok(out)
    }

    fn from_bytes(bytes: &'a [u8]) -> Result<Self, InklingColdPageError> {
        if bytes.len() < COLD_PAGE_HEADER_BYTES {
            return Err(InklingColdPageError::TruncatedHeader { len: bytes.len() });
        }
        if bytes[0..4] != COLD_PAGE_MAGIC {
            return Err(InklingColdPageError::InvalidMagic);
        }
        let version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        if version != COLD_PAGE_VERSION {
            return Err(InklingColdPageError::UnsupportedVersion { found: version });
        }
        let flags = bytes[8];
        if flags & !(COLD_PAGE_FLAG_HAS_GLOBAL | COLD_PAGE_FLAG_HAS_LOCAL) != 0 {
            return Err(InklingColdPageError::InvalidFlags { flags });
        }
        if bytes[9..12] != [0u8; 3] {
            return Err(InklingColdPageError::NonZeroReserved);
        }
        let has_global = (flags & COLD_PAGE_FLAG_HAS_GLOBAL) != 0;
        let has_local = (flags & COLD_PAGE_FLAG_HAS_LOCAL) != 0;
        let global_len = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;
        let local_len = u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]) as usize;
        if !has_global && global_len != 0 {
            return Err(InklingColdPageError::UnexpectedLengthForAbsent {
                kind: "global",
                len: global_len,
            });
        }
        if !has_local && local_len != 0 {
            return Err(InklingColdPageError::UnexpectedLengthForAbsent {
                kind: "local",
                len: local_len,
            });
        }
        let global_end = COLD_PAGE_HEADER_BYTES.checked_add(global_len).ok_or(
            InklingColdPageError::LengthMismatch {
                expected: usize::MAX,
                found: bytes.len(),
            },
        )?;
        let local_end =
            global_end
                .checked_add(local_len)
                .ok_or(InklingColdPageError::LengthMismatch {
                    expected: usize::MAX,
                    found: bytes.len(),
                })?;
        if local_end != bytes.len() {
            return Err(InklingColdPageError::LengthMismatch {
                expected: local_end,
                found: bytes.len(),
            });
        }
        let global = has_global.then_some(&bytes[COLD_PAGE_HEADER_BYTES..global_end]);
        let local = has_local.then_some(&bytes[global_end..local_end]);
        Ok(Self { global, local })
    }
}

use crate::prefix_cache::{
    cold_record_namespace, cold_unix_ms, ColdCheckpointFingerprint, COLD_ADOPT_POLL_INTERVAL,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ColdPersistMode {
    Skip,
    Immediate,
    Defer,
}

struct InklingColdState {
    tier: ColdTier,
    outstanding: Option<u64>,
    ready: Option<ColdRestore>,
    in_flight_writes: HashMap<u64, ColdCheckpointFingerprint>,
    persisted: HashSet<ColdCheckpointFingerprint>,
    deferred_persists: VecDeque<(bool, Vec<u32>)>,
}

struct InklingRadixRestored {
    depth: usize,
    global_pages: Vec<Arc<PhysicalPage>>,
    local_base_page: usize,
    local_pages: Vec<Arc<PhysicalPage>>,
    shortconv: Inkling2ShortConvCheckpoint,
    drafter: Option<DrafterContextSnapshot>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum InklingPrefixEntryKind {
    Ordinary,
    Checkpoint,
}

#[derive(Clone, Debug)]
struct TrackedInklingPrefix {
    with_drafter: bool,
    key_tokens: Vec<u32>,
    kind: InklingPrefixEntryKind,
    last_access_ms: u64,
    recency_seq: u64,
    intermediate_depths: Vec<usize>,
}

/// Zero-copy Radix prefix cache backed by [`cache::PrefixCache`] + dual-tier
/// [`KvPagePool`] physical pages (`Global` `[0..depth)` + `Local` SWA `[depth - W .. depth)`)
/// and compact exact-FP32 [`Inkling2ShortConvCheckpoint`] sidecars, with optional
/// [`ColdTier`] SSD spillover and restart recovery.
struct InklingPrefixCache {
    page_size: usize,
    hot_bytes: usize,
    sliding_window: usize,
    kv_format: metal::kv_pool::KvFormat,
    salt: String,
    model_key: String,
    weights_key: String,
    epoch: Instant,
    next_page_id: u64,
    inner: RadixPrefixCache,
    cold: Option<InklingColdState>,
    tracked_entries: Vec<TrackedInklingPrefix>,
    next_recency_seq: u64,
    max_protected_branches: usize,
}

impl InklingPrefixCache {
    fn new(cfg: &PrefixCacheConfig) -> Self {
        let page_size = cfg.page_size.max(1);
        let configured = usize::try_from(cfg.hot_bytes).unwrap_or(usize::MAX);
        let hot_bytes = configured.min(MAX_INKLING_PREFIX_CACHE_BYTES);
        let cache_cfg = CacheConfig::new(page_size, page_size, hot_bytes as u64, cfg.ttl_ms.max(1))
            .expect("page_size >= 1 produces a valid checkpoint grid");
        let inner = RadixPrefixCache::new(cache_cfg).expect("validated CacheConfig builds tree");
        Self {
            page_size,
            hot_bytes,
            sliding_window: 1024,
            kv_format: metal::kv_pool::KvFormat::Bf16,
            salt: cfg.salt.clone(),
            model_key: "inkling2_loop".to_string(),
            weights_key: "default".to_string(),
            epoch: Instant::now(),
            next_page_id: 1,
            inner,
            cold: None,
            tracked_entries: Vec::new(),
            next_recency_seq: 0,
            max_protected_branches: 1,
        }
    }

    fn with_max_protected_branches(mut self, max_protected_branches: usize) -> Self {
        self.max_protected_branches = max_protected_branches.max(1);
        self
    }

    fn with_model_facts(
        mut self,
        sliding_window: usize,
        kv_format: metal::kv_pool::KvFormat,
        model_key: String,
        weights_key: String,
    ) -> Self {
        self.sliding_window = sliding_window;
        self.kv_format = kv_format;
        self.model_key = model_key;
        self.weights_key = weights_key;
        self
    }

    fn open_cold(
        &mut self,
        cfg: &PrefixCacheConfig,
        cold_dir_optional: bool,
    ) -> Result<(), EngineError> {
        if cfg.cold_disk_quota == Some(0) {
            return Err(EngineError::Model(
                "the cold tier disk quota is refused: the cold tier disk quota must be at least 1 byte"
                    .to_string(),
            ));
        }
        if cfg.cold_dir.is_none() && cfg.cold_disk_quota.is_some() {
            return Err(EngineError::Model(
                "the cold tier disk quota is refused: cold_disk_quota requires cold_dir to be set"
                    .to_string(),
            ));
        }
        let Some(base_root) = &cfg.cold_dir else {
            self.cold = None;
            return Ok(());
        };
        if base_root.as_os_str().is_empty() {
            return Err(EngineError::Model(
                "the cold tier directory is refused: the cold tier directory must not be empty"
                    .to_string(),
            ));
        }

        let instance_ns = self.instance_namespace();
        let scoped_root = base_root.join(NamespaceDigest::of(&instance_ns).as_hex());
        let disk_quota = cfg
            .cold_disk_quota
            .unwrap_or(PrefixCacheConfig::DEFAULT_COLD_DISK_QUOTA);
        let queue_bytes = disk_quota.max(DEFAULT_QUEUE_BYTES);
        let cold_cfg = ColdConfig::builder()
            .persistent_restore()
            .root(scoped_root)
            .disk_quota(disk_quota)
            .queue_bytes(queue_bytes)
            .write_delay_ms(0)
            .page_size(self.page_size)
            .grid(self.page_size)
            .file_prepare(metal::io::configure_cold_file_nocache)
            .build()
            .map_err(|err| {
                EngineError::Model(format!("the cold tier configuration is refused: {err}"))
            })?;

        match ColdTier::open(cold_cfg) {
            Ok(tier) => {
                crate::prefix_cache::write_cold_scope_metadata(
                    tier.config().root(),
                    &self.model_key,
                );
                self.cold = Some(InklingColdState {
                    tier,
                    outstanding: None,
                    ready: None,
                    in_flight_writes: HashMap::new(),
                    persisted: HashSet::new(),
                    deferred_persists: VecDeque::new(),
                });
                Ok(())
            }
            Err(err) if cold_dir_optional => {
                metal::log_warn!(
                    metal::log::LogDomain::Cache,
                    model = self.model_key,
                    "default cold prefix cache '{}' unavailable ({err}); continuing with hot tier only",
                    base_root.display()
                );
                self.cold = None;
                Ok(())
            }
            Err(err) => Err(EngineError::Model(format!(
                "the cold tier refused an operation: {err}"
            ))),
        }
    }

    fn cold_root(&self) -> Option<&Path> {
        self.cold.as_ref().and_then(|state| state.tier.root())
    }

    fn now_ms(&self) -> u64 {
        u64::try_from(self.epoch.elapsed().as_millis()).unwrap_or(u64::MAX)
    }

    fn layout_tag(&self, with_drafter: bool) -> String {
        if with_drafter {
            format!(
                "global-local-{}-w{}-p{}+dflash2",
                self.kv_format.as_str(),
                self.sliding_window,
                self.page_size
            )
        } else {
            format!(
                "global-local-{}-w{}-p{}",
                self.kv_format.as_str(),
                self.sliding_window,
                self.page_size
            )
        }
    }

    fn instance_namespace(&self) -> Namespace {
        let layout_tag = self.layout_tag(false);
        Namespace::new(&self.model_key, &self.weights_key, &layout_tag).with_salt(&self.salt)
    }

    fn namespace(&self, with_drafter: bool) -> Namespace {
        let layout_tag = self.layout_tag(with_drafter);
        Namespace::new(&self.model_key, &self.weights_key, &layout_tag).with_salt(&self.salt)
    }

    fn cold_namespace(&self, with_drafter: bool, key_tokens: &[u32]) -> Namespace {
        let hot_ns = self.namespace(with_drafter);
        cold_record_namespace(&hot_ns, key_tokens, cache::cold::MIN_RESTORE_TOKENS)
    }

    fn evict_fraction(&mut self, fraction: f64) -> cache::evict::GcReport {
        if fraction <= 0.0 {
            return cache::evict::GcReport {
                live_bytes: self.inner.stats().live_bytes,
                ..cache::evict::GcReport::default()
            };
        }
        let clamped = (fraction as f32).clamp(0.0, 1.0);
        let rep = self.inner.evict_fraction(clamped).unwrap_or_default();
        self.prune_dead_tracked_entries();
        rep
    }

    fn next_seq(&mut self) -> u64 {
        self.next_recency_seq = self.next_recency_seq.saturating_add(1);
        self.next_recency_seq
    }

    fn prune_dead_tracked_entries(&mut self) {
        let ns_plain = self.namespace(false);
        let ns_draft = self.namespace(true);
        let inner = &self.inner;
        self.tracked_entries.retain_mut(|entry| {
            let ns = if entry.with_drafter {
                &ns_draft
            } else {
                &ns_plain
            };
            if entry.key_tokens.is_empty()
                || inner.match_depth_hint(ns, &entry.key_tokens) < entry.key_tokens.len()
            {
                return false;
            }
            entry
                .intermediate_depths
                .retain(|&d| d < entry.key_tokens.len());
            true
        });
    }

    fn record_tracked_entry(
        &mut self,
        with_drafter: bool,
        stored_tokens: &[u32],
        now_ms: u64,
        kind: InklingPrefixEntryKind,
    ) {
        if stored_tokens.is_empty() {
            return;
        }
        self.prune_dead_tracked_entries();
        let seq = self.next_seq();
        if let Some(existing) = self.tracked_entries.iter_mut().find(|entry| {
            entry.with_drafter == with_drafter && entry.key_tokens.as_slice() == stored_tokens
        }) {
            existing.last_access_ms = now_ms;
            existing.recency_seq = seq;
            if kind == InklingPrefixEntryKind::Ordinary {
                existing.kind = InklingPrefixEntryKind::Ordinary;
            }
            return;
        }
        let mut inherited_depths: Vec<usize> = Vec::new();
        for anc in &self.tracked_entries {
            if anc.with_drafter == with_drafter
                && anc.key_tokens.len() < stored_tokens.len()
                && stored_tokens.starts_with(&anc.key_tokens)
            {
                inherited_depths.extend_from_slice(&anc.intermediate_depths);
                if anc.kind == InklingPrefixEntryKind::Checkpoint {
                    inherited_depths.push(anc.key_tokens.len());
                }
            }
        }
        inherited_depths.sort_unstable();
        inherited_depths.dedup();
        inherited_depths.retain(|&d| d > 0 && d < stored_tokens.len());
        if kind == InklingPrefixEntryKind::Checkpoint {
            for desc in &mut self.tracked_entries {
                if desc.with_drafter == with_drafter
                    && desc.key_tokens.len() > stored_tokens.len()
                    && desc.key_tokens.starts_with(stored_tokens)
                    && !desc.intermediate_depths.contains(&stored_tokens.len())
                {
                    desc.intermediate_depths.push(stored_tokens.len());
                    desc.intermediate_depths.sort_unstable();
                }
            }
        }
        self.tracked_entries.push(TrackedInklingPrefix {
            with_drafter,
            key_tokens: stored_tokens.to_vec(),
            kind,
            last_access_ms: now_ms,
            recency_seq: seq,
            intermediate_depths: inherited_depths,
        });
    }

    fn touch_tracked_prefix(&mut self, with_drafter: bool, matched_tokens: &[u32], now_ms: u64) {
        if matched_tokens.is_empty() {
            return;
        }
        let seq = self.next_seq();
        for entry in &mut self.tracked_entries {
            if entry.with_drafter == with_drafter && entry.key_tokens.as_slice() == matched_tokens {
                entry.last_access_ms = now_ms;
                entry.recency_seq = seq;
            }
        }
    }

    fn live_leaf_indices(&self) -> Vec<usize> {
        let mut leaves = Vec::new();
        for (i, entry) in self.tracked_entries.iter().enumerate() {
            let has_descendant = self.tracked_entries.iter().enumerate().any(|(j, other)| {
                i != j
                    && other.with_drafter == entry.with_drafter
                    && other.key_tokens.len() > entry.key_tokens.len()
                    && other.key_tokens.starts_with(&entry.key_tokens)
            });
            if !has_descendant {
                leaves.push(i);
            }
        }
        leaves
    }

    /// Whether two tracked entries belong to the same conversation branch (sharing
    /// at least 75% of the shorter entry's token prefix, e.g. multi-turn replay tails
    /// that diverge only in the newly generated assistant suffix).
    fn same_conversation_branch(&self, a: usize, b: usize) -> bool {
        let ea = &self.tracked_entries[a];
        let eb = &self.tracked_entries[b];
        if ea.with_drafter != eb.with_drafter {
            return false;
        }
        let min_len = ea.key_tokens.len().min(eb.key_tokens.len());
        if min_len < self.page_size {
            return false;
        }
        let common = ea
            .key_tokens
            .iter()
            .zip(eb.key_tokens.iter())
            .take_while(|(x, y)| x == y)
            .count();
        common.saturating_mul(4) >= min_len.saturating_mul(3)
    }

    /// Whether `victim` is a superseded sibling tail of a conversation that already
    /// has a newer or deeper live entry in RAM sharing at least 75% of its prefix.
    /// Evicting such a tail only releases its short divergent suffix while the shared
    /// conversation trunk remains hot, so persisting the whole prefix to ColdTier would
    /// waste CPU time and evict distinct conversations from disk quota.
    fn is_superseded_sibling_leaf(&self, victim: usize) -> bool {
        let Some(v) = self.tracked_entries.get(victim) else {
            return false;
        };
        self.tracked_entries.iter().enumerate().any(|(j, other)| {
            j != victim
                && self.same_conversation_branch(victim, j)
                && (other.recency_seq > v.recency_seq
                    || other.key_tokens.len() > v.key_tokens.len())
        })
    }

    /// Select up to `max_protected_branches` distinct live leaf resume points,
    /// prioritizing one newest `Ordinary` leaf per distinct conversation first so
    /// divergent turn tails of one active session never crowd out concurrent sessions,
    /// then filling any remaining slots with secondary `Ordinary` or `Checkpoint` leaves.
    fn select_resume_point_indices(&self, leaves: &[usize]) -> Vec<usize> {
        let limit = self.max_protected_branches.max(1);
        let mut ordinary: Vec<usize> = leaves
            .iter()
            .copied()
            .filter(|&i| self.tracked_entries[i].kind == InklingPrefixEntryKind::Ordinary)
            .collect();
        ordinary.sort_by(|&a, &b| {
            let ea = &self.tracked_entries[a];
            let eb = &self.tracked_entries[b];
            (eb.recency_seq, eb.key_tokens.len()).cmp(&(ea.recency_seq, ea.key_tokens.len()))
        });
        let mut selected = Vec::with_capacity(limit);
        let mut secondary = Vec::new();
        for idx in ordinary {
            if selected.len() >= limit {
                break;
            }
            if selected
                .iter()
                .any(|&s| self.same_conversation_branch(idx, s))
            {
                secondary.push(idx);
            } else {
                selected.push(idx);
            }
        }
        for idx in secondary {
            if selected.len() >= limit {
                break;
            }
            selected.push(idx);
        }
        if selected.len() >= limit {
            return selected;
        }
        let mut checkpoints: Vec<usize> = leaves
            .iter()
            .copied()
            .filter(|&i| self.tracked_entries[i].kind != InklingPrefixEntryKind::Ordinary)
            .collect();
        checkpoints.sort_by(|&a, &b| {
            let ea = &self.tracked_entries[a];
            let eb = &self.tracked_entries[b];
            (eb.recency_seq, eb.key_tokens.len()).cmp(&(ea.recency_seq, ea.key_tokens.len()))
        });
        let need = limit.saturating_sub(selected.len());
        selected.extend(checkpoints.into_iter().take(need));
        selected
    }

    #[cfg(test)]
    fn select_resume_point_index(&self, leaves: &[usize]) -> Option<usize> {
        self.select_resume_point_indices(leaves).first().copied()
    }

    #[cfg(test)]
    fn resume_point_tokens(&self) -> Option<&[u32]> {
        let leaves = self.live_leaf_indices();
        let idx = self.select_resume_point_index(&leaves)?;
        Some(self.tracked_entries[idx].key_tokens.as_slice())
    }

    #[cfg(test)]
    fn protected_resume_point_tokens(&self) -> Vec<&[u32]> {
        let leaves = self.live_leaf_indices();
        self.select_resume_point_indices(&leaves)
            .into_iter()
            .map(|idx| self.tracked_entries[idx].key_tokens.as_slice())
            .collect()
    }

    fn lock_entries_temporarily(&mut self, indices: &[usize]) -> Vec<cache::PrefixLease> {
        let mut leases = Vec::with_capacity(indices.len());
        for &idx in indices {
            if let Some(entry) = self.tracked_entries.get(idx) {
                let ns = self.namespace(entry.with_drafter);
                let matched = self
                    .inner
                    .match_prefix(&ns, &entry.key_tokens, entry.last_access_ms);
                if matched.matched_tokens() > 0 {
                    leases.push(self.inner.lock(&matched));
                }
            }
        }
        leases
    }

    fn release_temporary_leases(&mut self, leases: Vec<cache::PrefixLease>) {
        for lease in leases {
            let _ = self.inner.release(lease);
        }
    }

    fn entry_has_freeable_payload(&mut self, idx: usize) -> bool {
        let baseline = self.inner.stats().retained_bytes;
        if baseline == 0 {
            return true;
        }
        let with_drafter = self.tracked_entries[idx].with_drafter;
        let tokens = self.tracked_entries[idx].key_tokens.clone();
        let access_ms = self.tracked_entries[idx].last_access_ms;
        let ns = self.namespace(with_drafter);
        let probe = self.inner.match_prefix(&ns, &tokens, access_ms);
        let after = self.inner.stats().retained_bytes;
        drop(probe);
        after > baseline
    }

    fn estimated_exclusive_entry_bytes(&mut self, target_idx: usize) -> u64 {
        let page_size = self.page_size.max(1);
        let with_drafter = self.tracked_entries[target_idx].with_drafter;
        let tokens = self.tracked_entries[target_idx].key_tokens.clone();
        let access_ms = self.tracked_entries[target_idx].last_access_ms;
        let intermediate = self.tracked_entries[target_idx].intermediate_depths.clone();
        let mut shared_depth = 0usize;
        for (j, other) in self.tracked_entries.iter().enumerate() {
            if j == target_idx || other.with_drafter != with_drafter {
                continue;
            }
            let common = tokens
                .iter()
                .zip(other.key_tokens.iter())
                .take_while(|(a, b)| a == b)
                .count();
            shared_depth = shared_depth.max((common / page_size) * page_size);
        }
        let shared_pages = shared_depth / page_size;
        let ns = self.namespace(with_drafter);
        let matched = self.inner.match_prefix(&ns, &tokens, access_ms);
        let mut bytes: u64 = matched
            .pages()
            .iter()
            .skip(shared_pages)
            .map(|p| p.bytes() as u64)
            .sum();
        if let Some(snap) = matched.snapshot().filter(|s| s.depth() > shared_depth) {
            bytes = bytes.saturating_add(snap.bytes());
        }
        drop(matched);
        for d in intermediate {
            if d > shared_depth && d < tokens.len() {
                let sub = self.inner.match_prefix(&ns, &tokens[..d], access_ms);
                if let Some(snap) = sub.snapshot().filter(|s| s.depth() == d) {
                    bytes = bytes.saturating_add(snap.bytes());
                }
            }
        }
        bytes
    }

    /// Persist a tracked entry to `ColdTier` with `hot_resident = false` before
    /// evicting it from RAM so subsequent turns can restore cleanly from SSD.
    fn persist_tracked_entry_to_cold(&mut self, idx: usize) {
        if self.cold.is_none() {
            return;
        }
        let Some(entry) = self.tracked_entries.get(idx).cloned() else {
            return;
        };
        let depth = entry.key_tokens.len();
        if depth == 0 {
            return;
        }
        let hot_ns = self.namespace(entry.with_drafter);
        let matched = self
            .inner
            .match_prefix(&hot_ns, &entry.key_tokens, entry.last_access_ms);
        if matched.matched_tokens() != depth {
            return;
        }
        let Some(snapshot) = matched.snapshot().filter(|s| s.depth() == depth).cloned() else {
            return;
        };
        let pages: Vec<PageRef> = matched.pages().to_vec();
        drop(matched);
        let cold_ns = self.cold_namespace(entry.with_drafter, &entry.key_tokens);
        self.persist_checkpoint_to_cold(
            &cold_ns,
            &entry.key_tokens,
            &pages,
            &snapshot,
            false,
            cold_unix_ms(),
        );
    }

    /// Evict a single tracked leaf while locking all other tracked entries.
    fn evict_one_tracked_leaf(
        &mut self,
        victim: usize,
        persist_cold: bool,
        trigger: &str,
        role: &str,
    ) -> cache::evict::GcReport {
        if victim >= self.tracked_entries.len() {
            return cache::evict::GcReport::default();
        }
        let victim_kind = self.tracked_entries[victim].kind;
        let victim_depth = self.tracked_entries[victim].key_tokens.len();
        if persist_cold {
            self.persist_tracked_entry_to_cold(victim);
        }
        let lock_indices: Vec<usize> = (0..self.tracked_entries.len())
            .filter(|&j| j != victim)
            .collect();
        let leases = self.lock_entries_temporarily(&lock_indices);
        let rep = self.inner.evict_fraction(1.0).unwrap_or_default();
        self.release_temporary_leases(leases);
        if rep.evicted > 0 {
            self.tracked_entries.remove(victim);
            if victim_kind == InklingPrefixEntryKind::Ordinary {
                metal::log_debug!(
                    metal::log::LogDomain::Cache,
                    model = self.model_key,
                    "evict_ordinary_leaf trigger={trigger} role={role} depth={victim_depth} evicted={} persist_cold={persist_cold} live_bytes={} budget_bytes={}",
                    rep.evicted,
                    self.inner.stats().live_bytes,
                    self.hot_bytes,
                );
            }
        }
        rep
    }

    /// Strip intermediate ancestor snapshots and detach expired sliding-window
    /// `local_page` references strictly above branch fork points while keeping
    /// all live conversation leaf resume points intact.
    ///
    /// When `strip_superseded_ordinary` is `false`, only `Checkpoint` ancestors
    /// are stripped; when `true`, superseded linear `Ordinary` turn ancestors
    /// strictly above any shared fork point are also stripped.
    fn strip_branch_ancestors(
        &mut self,
        max_shed_bytes: u64,
        cap_bytes: u64,
        strip_superseded_ordinary: bool,
        pool_target: Option<(&KvPagePool, &KvPagePool, usize, usize)>,
    ) -> cache::evict::GcReport {
        if max_shed_bytes == 0 || cap_bytes == 0 {
            return cache::evict::GcReport::default();
        }
        self.prune_dead_tracked_entries();
        let mut leaf_indices = self.live_leaf_indices();
        leaf_indices.sort_by_key(|&i| {
            let e = &self.tracked_entries[i];
            (e.last_access_ms, e.recency_seq)
        });
        let leaf_keys: Vec<(bool, Vec<u32>)> = leaf_indices
            .into_iter()
            .map(|i| {
                let e = &self.tracked_entries[i];
                (e.with_drafter, e.key_tokens.clone())
            })
            .collect();

        let page_size = self.page_size.max(1);
        let mut total_evicted = 0usize;
        let mut total_evicted_bytes = 0u64;
        let mut total_freed_bytes = 0u64;
        let mut shed_bytes = 0u64;

        for (leaf_with_drafter, leaf_tokens) in leaf_keys {
            if shed_bytes >= cap_bytes || shed_bytes >= max_shed_bytes {
                break;
            }
            if let Some((g_pool, l_pool, need_g, need_l)) = pool_target {
                if g_pool.free_pages() >= need_g && l_pool.free_pages() >= need_l {
                    break;
                }
            }
            let Some(leaf_idx) = self
                .tracked_entries
                .iter()
                .position(|e| e.with_drafter == leaf_with_drafter && e.key_tokens == leaf_tokens)
            else {
                continue;
            };
            let leaf_access = self.tracked_entries[leaf_idx].last_access_ms;
            let mut protected_floor = 0usize;
            for (j, other) in self.tracked_entries.iter().enumerate() {
                if j == leaf_idx || other.with_drafter != leaf_with_drafter {
                    continue;
                }
                if leaf_tokens.starts_with(&other.key_tokens) {
                    if !strip_superseded_ordinary && other.kind == InklingPrefixEntryKind::Ordinary
                    {
                        protected_floor = protected_floor.max(other.key_tokens.len());
                    }
                } else {
                    let common = leaf_tokens
                        .iter()
                        .zip(other.key_tokens.iter())
                        .take_while(|(a, b)| a == b)
                        .count();
                    protected_floor = protected_floor.max((common / page_size) * page_size);
                }
            }

            let mut removable_depths: Vec<usize> = self.tracked_entries[leaf_idx]
                .intermediate_depths
                .iter()
                .copied()
                .filter(|&d| d > protected_floor && d < leaf_tokens.len())
                .collect();
            let mut ordinary_depths = HashSet::new();
            for (j, other) in self.tracked_entries.iter().enumerate() {
                if j == leaf_idx || other.with_drafter != leaf_with_drafter {
                    continue;
                }
                let kind_removable =
                    strip_superseded_ordinary || other.kind == InklingPrefixEntryKind::Checkpoint;
                if kind_removable
                    && other.key_tokens.len() > protected_floor
                    && other.key_tokens.len() < leaf_tokens.len()
                    && leaf_tokens.starts_with(&other.key_tokens)
                {
                    removable_depths.push(other.key_tokens.len());
                    if other.kind == InklingPrefixEntryKind::Ordinary {
                        ordinary_depths.insert(other.key_tokens.len());
                    }
                }
            }
            removable_depths.sort_unstable();
            removable_depths.dedup();

            let leaf_ns = self.namespace(leaf_with_drafter);
            let full_match = self.inner.match_prefix(&leaf_ns, &leaf_tokens, leaf_access);
            if full_match.matched_tokens() < leaf_tokens.len() {
                continue;
            }
            let pages = full_match.pages().to_vec();
            let leaf_snap = full_match
                .snapshot()
                .filter(|s| s.depth() == leaf_tokens.len())
                .cloned();
            drop(full_match);

            let mut snap_entries: Vec<(usize, CacheSnapshot)> = Vec::new();
            for &d in &removable_depths {
                let sub = self
                    .inner
                    .match_prefix(&leaf_ns, &leaf_tokens[..d], leaf_access);
                if let Some(s) = sub.snapshot().filter(|s| s.depth() == d).cloned() {
                    snap_entries.push((d, s));
                }
            }

            let mut dropped_depths = HashSet::new();
            let mut stripped_snap_bytes = 0u64;
            for &(d, ref s) in &snap_entries {
                let sb = s.bytes();
                if stripped_snap_bytes.saturating_add(sb)
                    > max_shed_bytes.saturating_sub(shed_bytes)
                {
                    break;
                }
                if shed_bytes.saturating_add(stripped_snap_bytes) >= cap_bytes {
                    break;
                }
                dropped_depths.insert(d);
                stripped_snap_bytes = stripped_snap_bytes.saturating_add(sb);
            }

            // Compute pages still covered by the sliding window of the leaf or any
            // retained ancestor snapshot; pages strictly past `protected_floor`
            // outside those windows can drop their `local_page` immediately.
            let num_pages = leaf_tokens.len() / page_size;
            let protected_floor_pages = (protected_floor / page_size).min(num_pages);
            let mut local_needed = vec![false; num_pages];
            let mark_window = |depth: usize, needed: &mut [bool]| {
                let end_page = (depth / page_size).min(needed.len());
                let start_page =
                    (depth.saturating_sub(self.sliding_window) / page_size).min(end_page);
                for flag in &mut needed[start_page..end_page] {
                    *flag = true;
                }
            };
            mark_window(leaf_tokens.len(), &mut local_needed);
            for &(d, _) in &snap_entries {
                if !dropped_depths.contains(&d) {
                    mark_window(d, &mut local_needed);
                }
            }
            for (j, other) in self.tracked_entries.iter().enumerate() {
                if j == leaf_idx || other.with_drafter != leaf_with_drafter {
                    continue;
                }
                if other.key_tokens.len() < leaf_tokens.len()
                    && leaf_tokens.starts_with(&other.key_tokens)
                    && !dropped_depths.contains(&other.key_tokens.len())
                {
                    mark_window(other.key_tokens.len(), &mut local_needed);
                }
            }

            let mut rebuilt_pages = Vec::with_capacity(pages.len());
            let mut dropped_local_bytes = 0u64;
            let mut dropped_local_pages = 0usize;
            for (p_idx, page_ref) in pages.iter().enumerate() {
                let can_strip_local = p_idx >= protected_floor_pages
                    && p_idx < local_needed.len()
                    && !local_needed[p_idx];
                if can_strip_local {
                    if let Some(backing) = page_ref
                        .backing()
                        .and_then(|b| b.as_any().downcast_ref::<InklingPageBacking>())
                    {
                        if let Some(lp) = backing.local_page() {
                            let lb = lp.len() as u64;
                            let next_shed = stripped_snap_bytes
                                .saturating_add(dropped_local_bytes)
                                .saturating_add(lb);
                            if next_shed <= max_shed_bytes.saturating_sub(shed_bytes) {
                                let pid = self.next_page_id;
                                self.next_page_id += 1;
                                rebuilt_pages.push(Page::from_backing(
                                    pid,
                                    Arc::new(InklingPageBacking::new(backing.global_page(), None)),
                                ));
                                dropped_local_bytes = dropped_local_bytes.saturating_add(lb);
                                dropped_local_pages += 1;
                                continue;
                            }
                        }
                    }
                }
                rebuilt_pages.push(Arc::clone(page_ref));
            }

            if dropped_depths.is_empty() && dropped_local_pages == 0 {
                continue;
            }

            if strip_superseded_ordinary && self.cold.is_some() {
                if let Some(&(d, ref snap)) = snap_entries
                    .iter()
                    .filter(|&&(d, _)| dropped_depths.contains(&d) && ordinary_depths.contains(&d))
                    .max_by_key(|&&(d, _)| d)
                {
                    let n_pages = d / page_size;
                    if n_pages <= pages.len() {
                        let cold_ns = self.cold_namespace(leaf_with_drafter, &leaf_tokens[..d]);
                        let persist_now = cold_unix_ms();
                        self.poll_cold(persist_now);
                        let cold_digest = NamespaceDigest::of(&cold_ns);
                        let refresh_floor =
                            d.saturating_sub(COLD_INCREMENTAL_REFRESH_STRIDE_TOKENS);
                        let already_covered = self.cold.as_ref().is_some_and(|state| {
                            state
                                .in_flight_writes
                                .values()
                                .any(|fp| fp.digest == cold_digest && fp.depth >= refresh_floor)
                                || state
                                    .tier
                                    .adopt_candidate_bytes_deeper(
                                        &cold_ns,
                                        refresh_floor.saturating_sub(1),
                                        usize::MAX,
                                    )
                                    .is_some()
                        });
                        if !already_covered {
                            self.persist_checkpoint_to_cold(
                                &cold_ns,
                                &leaf_tokens[..d],
                                &pages[..n_pages],
                                snap,
                                false,
                                persist_now,
                            );
                        }
                    }
                }
            }

            let lock_indices: Vec<usize> = (0..self.tracked_entries.len())
                .filter(|&j| {
                    j != leaf_idx && {
                        let other = &self.tracked_entries[j];
                        !(other.with_drafter == leaf_with_drafter
                            && other.key_tokens.len() > protected_floor
                            && other.key_tokens.len() < leaf_tokens.len()
                            && leaf_tokens.starts_with(&other.key_tokens)
                            && (dropped_depths.contains(&other.key_tokens.len())
                                || (strip_superseded_ordinary
                                    || other.kind == InklingPrefixEntryKind::Checkpoint)))
                    }
                })
                .collect();
            let leases = self.lock_entries_temporarily(&lock_indices);
            let _ = self.inner.evict_fraction(1.0);
            let reinserted = self
                .inner
                .insert(&leaf_ns, &leaf_tokens, &rebuilt_pages, leaf_snap)
                .is_ok();
            if reinserted {
                for (d, snap) in snap_entries {
                    if !dropped_depths.contains(&d) {
                        let _ = self.inner.attach_checkpoint(&leaf_ns, &leaf_tokens, snap);
                    }
                }
                drop(self.inner.match_prefix(&leaf_ns, &leaf_tokens, leaf_access));
            }
            self.release_temporary_leases(leases);
            drop(rebuilt_pages);
            drop(pages);
            let reclaim = self.inner.evict_fraction(0.0).unwrap_or_default();

            if reinserted {
                let drop_count = dropped_depths
                    .len()
                    .max(usize::from(dropped_local_pages > 0));
                if let Some(entry) = self
                    .tracked_entries
                    .iter_mut()
                    .find(|e| e.with_drafter == leaf_with_drafter && e.key_tokens == leaf_tokens)
                {
                    entry
                        .intermediate_depths
                        .retain(|d| !dropped_depths.contains(d));
                }
                self.tracked_entries.retain(|other| {
                    !(other.with_drafter == leaf_with_drafter
                        && dropped_depths.contains(&other.key_tokens.len())
                        && other.key_tokens.len() < leaf_tokens.len()
                        && leaf_tokens.starts_with(&other.key_tokens)
                        && (strip_superseded_ordinary
                            || other.kind == InklingPrefixEntryKind::Checkpoint))
                });
                let total_step_bytes = stripped_snap_bytes.saturating_add(dropped_local_bytes);
                shed_bytes = shed_bytes.saturating_add(total_step_bytes);
                total_evicted += drop_count;
                total_evicted_bytes = total_evicted_bytes.saturating_add(total_step_bytes);
                total_freed_bytes = total_freed_bytes.saturating_add(reclaim.freed_bytes);
            }
        }

        cache::evict::GcReport {
            evicted: total_evicted,
            evicted_bytes: total_evicted_bytes,
            freed_bytes: total_freed_bytes,
            retained_bytes: 0,
            live_bytes: self.inner.stats().live_bytes,
            skipped: 0,
        }
    }

    /// Reclaim GPU KV pool pages in staged order so up to `max_protected_branches`
    /// distinct conversation resume points stay hot in RAM:
    /// 1. Strip disposable intermediate `Checkpoint` ancestors + expired `local_page`s.
    /// 2. Strip superseded linear `Ordinary` ancestors + expired `local_page`s.
    /// 3. Evict standalone disposable `Checkpoint` leaves (excluding protected branches).
    /// 4. Evict unprotected `Ordinary` leaves (persisting to `ColdTier` first).
    /// 5. Only if the pool is still below `needed_global`/`needed_local`, persist and
    ///    evict the oldest protected leaf so the active request can make forward progress.
    fn reclaim_for_pool_headroom(
        &mut self,
        global_pool: &Arc<KvPagePool>,
        local_pool: &Arc<KvPagePool>,
        needed_global: usize,
        needed_local: usize,
    ) {
        let now_ms = self.now_ms();
        self.poll_cold(cold_unix_ms());
        self.drain_deferred_cold_persists();
        let _ = self.inner.gc(now_ms);
        let _ = self.inner.evict_fraction(0.0);

        let satisfied = |g: &Arc<KvPagePool>, l: &Arc<KvPagePool>| -> bool {
            g.free_pages() >= needed_global && l.free_pages() >= needed_local
        };
        if satisfied(global_pool, local_pool) {
            return;
        }

        // Stage 1: Strip disposable intermediate `Checkpoint` ancestors + expired local pages.
        let pool_target = Some((
            global_pool.as_ref(),
            local_pool.as_ref(),
            needed_global,
            needed_local,
        ));
        let _ = self.strip_branch_ancestors(u64::MAX, u64::MAX, false, pool_target);
        if satisfied(global_pool, local_pool) {
            return;
        }

        // Stage 2: Strip superseded linear `Ordinary` ancestors + expired local pages.
        let _ = self.strip_branch_ancestors(u64::MAX, u64::MAX, true, pool_target);
        if satisfied(global_pool, local_pool) {
            return;
        }

        // Stage 3: Evict standalone disposable `Checkpoint` leaves (excluding protected branches).
        loop {
            if satisfied(global_pool, local_pool) {
                break;
            }
            self.prune_dead_tracked_entries();
            let leaves = self.live_leaf_indices();
            let protected = self.select_resume_point_indices(&leaves);
            let mut candidates: Vec<usize> = leaves
                .iter()
                .copied()
                .filter(|&i| {
                    !protected.contains(&i)
                        && self.tracked_entries[i].kind == InklingPrefixEntryKind::Checkpoint
                })
                .collect();
            candidates.sort_by_key(|&i| {
                let e = &self.tracked_entries[i];
                (e.last_access_ms, e.recency_seq)
            });
            let Some(victim) = candidates
                .into_iter()
                .find(|&cand| self.entry_has_freeable_payload(cand))
            else {
                break;
            };
            let rep = self.evict_one_tracked_leaf(
                victim,
                false,
                "reclaim_for_pool_headroom:stage3",
                "unprotected_checkpoint",
            );
            if rep.evicted == 0 {
                break;
            }
        }
        if satisfied(global_pool, local_pool) {
            return;
        }

        // Stage 4: Evict unprotected `Ordinary` leaves oldest-first (persisting distinct
        // conversations to ColdTier, while skipping redundant cold writes for superseded
        // same-conversation sibling tails).
        let mut evicted_any_ordinary = false;
        loop {
            if satisfied(global_pool, local_pool) {
                break;
            }
            self.prune_dead_tracked_entries();
            let leaves = self.live_leaf_indices();
            let protected = self.select_resume_point_indices(&leaves);
            let mut candidates: Vec<usize> = leaves
                .iter()
                .copied()
                .filter(|&i| !protected.contains(&i))
                .collect();
            candidates.sort_by_key(|&i| {
                let e = &self.tracked_entries[i];
                (e.last_access_ms, e.recency_seq)
            });
            let Some(victim) = candidates
                .into_iter()
                .find(|&cand| self.entry_has_freeable_payload(cand))
            else {
                break;
            };
            let persist_cold = !self.is_superseded_sibling_leaf(victim);
            let rep = self.evict_one_tracked_leaf(
                victim,
                persist_cold,
                "reclaim_for_pool_headroom:stage4",
                "unprotected_ordinary",
            );
            if rep.evicted == 0 {
                break;
            }
            evicted_any_ordinary = true;
        }
        // Evicting divergent turn tails unpins their shared-trunk fork points; re-strip
        // newly expired local SWA pages before falling back to Stage 5 protected eviction.
        if evicted_any_ordinary && !satisfied(global_pool, local_pool) {
            let _ = self.strip_branch_ancestors(u64::MAX, u64::MAX, true, pool_target);
        }
        if satisfied(global_pool, local_pool) {
            return;
        }

        // Stage 5: Last resort when the physical pool cannot simultaneously hold
        // active execution plus all protected branches — persist oldest protected
        // leaf to ColdTier before evicting it so it restores cleanly on return.
        loop {
            if satisfied(global_pool, local_pool) {
                break;
            }
            self.prune_dead_tracked_entries();
            let mut leaves = self.live_leaf_indices();
            leaves.sort_by_key(|&i| {
                let e = &self.tracked_entries[i];
                (e.last_access_ms, e.recency_seq)
            });
            let Some(victim) = leaves
                .into_iter()
                .find(|&cand| self.entry_has_freeable_payload(cand))
            else {
                break;
            };
            let victim_depth = self.tracked_entries[victim].key_tokens.len();
            let victim_role = match self.tracked_entries[victim].kind {
                InklingPrefixEntryKind::Ordinary => "protected_ordinary",
                InklingPrefixEntryKind::Checkpoint => "protected_checkpoint",
            };
            let persist_cold = !self.is_superseded_sibling_leaf(victim);
            let rep = self.evict_one_tracked_leaf(
                victim,
                persist_cold,
                "reclaim_for_pool_headroom:stage5",
                victim_role,
            );
            if rep.evicted == 0 {
                break;
            }
            metal::log_debug!(
                metal::log::LogDomain::Cache,
                model = self.model_key,
                "reclaim_for_pool_headroom trigger=stage5 role={victim_role} depth={victim_depth} evicted={} persist_cold={persist_cold} live_bytes={} budget_bytes={} global_free={}/{} local_free={}/{}",
                rep.evicted,
                self.inner.stats().live_bytes,
                self.hot_bytes,
                global_pool.free_pages(),
                needed_global,
                local_pool.free_pages(),
                needed_local,
            );
        }
        if satisfied(global_pool, local_pool) {
            return;
        }

        // Fallback for any untracked entries still occupying pool pages.
        for frac in [0.10f64, 0.25, 0.50, 1.0] {
            if satisfied(global_pool, local_pool) || self.inner.stats().live_bytes == 0 {
                break;
            }
            let rep = self.evict_fraction(frac);
            if rep.evicted > 0 {
                metal::log_debug!(
                    metal::log::LogDomain::Cache,
                    model = self.model_key,
                    "reclaim_for_pool_headroom trigger=stage5_untracked_fallback role=untracked frac={frac:.2} evicted={} live_bytes={} budget_bytes={} global_free={}/{} local_free={}/{}",
                    rep.evicted,
                    rep.live_bytes,
                    self.hot_bytes,
                    global_pool.free_pages(),
                    needed_global,
                    local_pool.free_pages(),
                    needed_local,
                );
            }
        }
    }

    /// Bring `live_bytes` back within `hot_bytes` without letting blind tree GC
    /// evict protected branch resume points before disposable checkpoints or
    /// superseded linear ancestors are shed.
    fn reclaim_for_hot_budget(&mut self) {
        self.reclaim_for_hot_budget_with_headroom(0);
    }

    /// Bring `live_bytes` back within `hot_bytes - headroom_bytes` in staged order:
    /// disposable checkpoints and superseded ancestors first, then unprotected leaves,
    /// and finally (only on true overflow) persisting oldest protected leaves to
    /// `ColdTier` before evicting them so blind `self.inner.gc` does not drop them
    /// without a cold backup.
    fn reclaim_for_hot_budget_with_headroom(&mut self, headroom_bytes: u64) {
        let hot_limit = self.hot_bytes as u64;
        let target_limit = hot_limit.saturating_sub(headroom_bytes);
        if self.inner.stats().live_bytes <= target_limit {
            return;
        }
        let _ = self.strip_branch_ancestors(u64::MAX, u64::MAX, false, None);
        if self.inner.stats().live_bytes <= target_limit {
            return;
        }
        let _ = self.strip_branch_ancestors(u64::MAX, u64::MAX, true, None);
        if self.inner.stats().live_bytes <= target_limit {
            return;
        }
        let mut evicted_any_ordinary = false;
        for checkpoint_only in [true, false] {
            loop {
                if self.inner.stats().live_bytes <= target_limit {
                    return;
                }
                self.prune_dead_tracked_entries();
                let leaves = self.live_leaf_indices();
                let protected = self.select_resume_point_indices(&leaves);
                let mut candidates: Vec<usize> = leaves
                    .iter()
                    .copied()
                    .filter(|&i| {
                        !protected.contains(&i)
                            && (!checkpoint_only
                                || self.tracked_entries[i].kind
                                    == InklingPrefixEntryKind::Checkpoint)
                    })
                    .collect();
                candidates.sort_by_key(|&i| {
                    let e = &self.tracked_entries[i];
                    (e.last_access_ms, e.recency_seq)
                });
                let Some(victim) = candidates
                    .into_iter()
                    .find(|&cand| self.entry_has_freeable_payload(cand))
                else {
                    break;
                };
                let persist_cold = !checkpoint_only && !self.is_superseded_sibling_leaf(victim);
                let role = if checkpoint_only {
                    "unprotected_checkpoint"
                } else {
                    "unprotected_ordinary"
                };
                let rep = self.evict_one_tracked_leaf(
                    victim,
                    persist_cold,
                    "reclaim_for_hot_budget",
                    role,
                );
                if rep.evicted == 0 {
                    break;
                }
                if !checkpoint_only {
                    evicted_any_ordinary = true;
                }
            }
        }
        if evicted_any_ordinary && self.inner.stats().live_bytes > target_limit {
            let _ = self.strip_branch_ancestors(u64::MAX, u64::MAX, true, None);
        }
        if self.inner.stats().live_bytes > target_limit {
            let live_before = self.inner.stats().live_bytes;
            let mut evicted_count = 0usize;
            let mut evicted_depths = Vec::new();
            while self.inner.stats().live_bytes > target_limit {
                self.prune_dead_tracked_entries();
                let mut leaves = self.live_leaf_indices();
                leaves.sort_by_key(|&i| {
                    let e = &self.tracked_entries[i];
                    (e.last_access_ms, e.recency_seq)
                });
                let Some(victim) = leaves
                    .into_iter()
                    .find(|&cand| self.entry_has_freeable_payload(cand))
                else {
                    break;
                };
                let victim_depth = self.tracked_entries[victim].key_tokens.len();
                let victim_role = match self.tracked_entries[victim].kind {
                    InklingPrefixEntryKind::Ordinary => "protected_ordinary",
                    InklingPrefixEntryKind::Checkpoint => "protected_checkpoint",
                };
                let persist_cold = !self.is_superseded_sibling_leaf(victim);
                let rep = self.evict_one_tracked_leaf(
                    victim,
                    persist_cold,
                    "reclaim_for_hot_budget:overflow",
                    victim_role,
                );
                if rep.evicted == 0 {
                    break;
                }
                evicted_count += rep.evicted;
                evicted_depths.push(victim_depth);
            }
            metal::log_debug!(
                metal::log::LogDomain::Cache,
                model = self.model_key,
                "reclaim_for_hot_budget trigger=overflow role=protected_leaf evicted={evicted_count} depths={evicted_depths:?} live_bytes={live_before}->{} budget_bytes={hot_limit} target_bytes={target_limit}",
                self.inner.stats().live_bytes,
            );
        }
    }

    fn evict_warn_bytes(&mut self, max_shed_bytes: u64) -> cache::evict::GcReport {
        let initial = self.inner.evict_fraction(0.0).unwrap_or_default();
        self.prune_dead_tracked_entries();
        let stats = self.inner.stats();
        let freeable = stats.live_bytes.saturating_sub(stats.retained_bytes);
        let cap_bytes = if freeable == 0 || max_shed_bytes == 0 {
            0
        } else {
            ((freeable as f64 * crate::memory_guard::WARN_DEFICIT_SHED_FRACTION).floor() as u64)
                .clamp(1, max_shed_bytes)
        };
        if cap_bytes == 0 {
            return cache::evict::GcReport {
                live_bytes: self.inner.stats().live_bytes,
                ..initial
            };
        }

        let mut total_evicted = 0usize;
        let mut total_evicted_bytes = 0u64;
        let mut total_freed_bytes = initial.freed_bytes;
        let mut total_retained_bytes = 0u64;
        let mut total_skipped = 0usize;
        let mut shed_bytes = 0u64;

        // Pass 1a: Evict standalone disposable `Checkpoint` leaves (excluding protected branches).
        loop {
            if shed_bytes >= cap_bytes {
                break;
            }
            self.prune_dead_tracked_entries();
            let leaves = self.live_leaf_indices();
            let protected = self.select_resume_point_indices(&leaves);
            let mut candidates: Vec<usize> = leaves
                .iter()
                .copied()
                .filter(|&i| {
                    !protected.contains(&i)
                        && self.tracked_entries[i].kind == InklingPrefixEntryKind::Checkpoint
                })
                .collect();
            candidates.sort_by_key(|&i| {
                let e = &self.tracked_entries[i];
                (e.last_access_ms, e.recency_seq)
            });
            let mut chosen = None;
            for cand in candidates {
                if self.entry_has_freeable_payload(cand) {
                    chosen = Some(cand);
                    break;
                }
            }
            let Some(victim) = chosen else {
                break;
            };
            let est_bytes = self.estimated_exclusive_entry_bytes(victim);
            if est_bytes > max_shed_bytes.saturating_sub(shed_bytes) {
                break;
            }
            if shed_bytes > 0 && shed_bytes.saturating_add(est_bytes) > cap_bytes {
                break;
            }
            let rep = self.evict_one_tracked_leaf(
                victim,
                false,
                "evict_warn_bytes:pass1a",
                "unprotected_checkpoint",
            );
            if rep.evicted == 0 {
                break;
            }
            shed_bytes = shed_bytes.saturating_add(rep.evicted_bytes);
            total_evicted += rep.evicted;
            total_evicted_bytes = total_evicted_bytes.saturating_add(rep.evicted_bytes);
            total_freed_bytes = total_freed_bytes.saturating_add(rep.freed_bytes);
            total_retained_bytes = total_retained_bytes.saturating_add(rep.retained_bytes);
            total_skipped = total_skipped.max(rep.skipped);
        }

        // Pass 1b: Strip disposable intermediate `Checkpoint` ancestors + expired local pages.
        if shed_bytes < cap_bytes {
            let rep = self.strip_branch_ancestors(
                max_shed_bytes.saturating_sub(shed_bytes),
                cap_bytes.saturating_sub(shed_bytes),
                false,
                None,
            );
            shed_bytes = shed_bytes.saturating_add(rep.evicted_bytes);
            total_evicted += rep.evicted;
            total_evicted_bytes = total_evicted_bytes.saturating_add(rep.evicted_bytes);
            total_freed_bytes = total_freed_bytes.saturating_add(rep.freed_bytes);
        }

        // Pass 1c: Strip superseded linear `Ordinary` ancestors + expired local pages.
        if shed_bytes < cap_bytes {
            let rep = self.strip_branch_ancestors(
                max_shed_bytes.saturating_sub(shed_bytes),
                cap_bytes.saturating_sub(shed_bytes),
                true,
                None,
            );
            shed_bytes = shed_bytes.saturating_add(rep.evicted_bytes);
            total_evicted += rep.evicted;
            total_evicted_bytes = total_evicted_bytes.saturating_add(rep.evicted_bytes);
            total_freed_bytes = total_freed_bytes.saturating_add(rep.freed_bytes);
        }

        // Pass 2: Evict oldest unprotected `Ordinary` leaves while protecting up to
        // `max_protected_branches` distinct conversation resume points.
        loop {
            if shed_bytes >= cap_bytes {
                break;
            }
            self.prune_dead_tracked_entries();
            let leaves = self.live_leaf_indices();
            let protected = self.select_resume_point_indices(&leaves);
            let mut candidates: Vec<usize> = leaves
                .iter()
                .copied()
                .filter(|&i| !protected.contains(&i))
                .collect();
            candidates.sort_by_key(|&i| {
                let e = &self.tracked_entries[i];
                (e.last_access_ms, e.recency_seq)
            });
            let mut chosen = None;
            for cand in candidates {
                if self.entry_has_freeable_payload(cand) {
                    chosen = Some(cand);
                    break;
                }
            }
            let Some(victim) = chosen else {
                total_skipped = total_skipped.max(leaves.len());
                break;
            };
            let est_bytes = self.estimated_exclusive_entry_bytes(victim);
            if est_bytes > max_shed_bytes.saturating_sub(shed_bytes) {
                break;
            }
            if shed_bytes > 0 && shed_bytes.saturating_add(est_bytes) > cap_bytes {
                break;
            }
            let persist_cold = !self.is_superseded_sibling_leaf(victim);
            let rep = self.evict_one_tracked_leaf(
                victim,
                persist_cold,
                "evict_warn_bytes:pass2",
                "unprotected_ordinary",
            );
            if rep.evicted == 0 {
                total_skipped = total_skipped.max(rep.skipped);
                break;
            }
            shed_bytes = shed_bytes.saturating_add(rep.evicted_bytes);
            total_evicted += rep.evicted;
            total_evicted_bytes = total_evicted_bytes.saturating_add(rep.evicted_bytes);
            total_freed_bytes = total_freed_bytes.saturating_add(rep.freed_bytes);
            total_retained_bytes = total_retained_bytes.saturating_add(rep.retained_bytes);
            total_skipped = total_skipped.max(rep.skipped);
        }

        self.prune_dead_tracked_entries();
        cache::evict::GcReport {
            evicted: total_evicted,
            evicted_bytes: total_evicted_bytes,
            freed_bytes: total_freed_bytes,
            retained_bytes: total_retained_bytes,
            live_bytes: self.inner.stats().live_bytes,
            skipped: total_skipped,
        }
    }

    fn stats(&self) -> cache::Stats {
        self.inner.stats()
    }

    fn poll_cold(&mut self, now_ms: u64) {
        let Some(state) = self.cold.as_mut() else {
            return;
        };
        for event in state.tier.tick(now_ms) {
            match event {
                ColdEvent::Persisted { request, .. } => {
                    if let Some(fp) = state.in_flight_writes.remove(&request) {
                        state.persisted.retain(|existing| {
                            !(existing.digest == fp.digest && existing.depth == fp.depth)
                        });
                        state.persisted.insert(fp);
                    }
                }
                ColdEvent::WriteFailed { request, .. } => {
                    state.in_flight_writes.remove(&request);
                }
                ColdEvent::Adopted {
                    request, restore, ..
                } => {
                    if restore.invalidated() > 0 {
                        let digest = NamespaceDigest::of(restore.namespace());
                        state.persisted.retain(|fp| fp.digest != digest);
                    }
                    if state.outstanding == Some(request) {
                        state.outstanding = None;
                        if restore.depth() > 0 {
                            state.ready = Some(*restore);
                        }
                    }
                }
                ColdEvent::Collected { .. } => {
                    state.persisted.clear();
                }
                ColdEvent::CollectFailed { .. } | ColdEvent::WriteRatePaused { .. } => {}
            }
        }
    }

    fn drain_deferred_cold_persists(&mut self) {
        let pending: Vec<(bool, Vec<u32>)> = match self.cold.as_mut() {
            Some(state) if !state.deferred_persists.is_empty() => {
                state.deferred_persists.drain(..).collect()
            }
            _ => return,
        };
        let hot_now_ms = self.now_ms();
        let cold_now_ms = cold_unix_ms();
        for (with_drafter, key_tokens) in pending {
            let depth = key_tokens.len();
            let hot_ns = self.namespace(with_drafter);
            let matched = self.inner.match_prefix(&hot_ns, &key_tokens, hot_now_ms);
            if matched.matched_tokens() != depth {
                continue;
            }
            let Some(snapshot) = matched.snapshot().filter(|s| s.depth() == depth).cloned() else {
                continue;
            };
            let pages: Vec<PageRef> = matched.pages().to_vec();
            drop(matched);
            let cold_ns = self.cold_namespace(with_drafter, &key_tokens);
            self.persist_checkpoint_to_cold(
                &cold_ns,
                &key_tokens,
                &pages,
                &snapshot,
                true,
                cold_now_ms,
            );
        }
    }

    fn persist_checkpoint_to_cold(
        &mut self,
        cold_ns: &Namespace,
        tokens: &[u32],
        pages: &[PageRef],
        snapshot: &CacheSnapshot,
        hot_resident: bool,
        now_ms: u64,
    ) {
        self.poll_cold(now_ms);
        let Some(state) = self.cold.as_mut() else {
            return;
        };
        let depth = tokens.len();
        if depth < state.tier.config().min_tokens() || !depth.is_multiple_of(self.page_size) {
            return;
        }
        let num_pages = depth / self.page_size;
        if pages.len() < num_pages {
            return;
        }
        let fingerprint = ColdCheckpointFingerprint::of(cold_ns, tokens);
        if state.in_flight_writes.values().any(|fp| fp == &fingerprint) {
            return;
        }
        if state.persisted.contains(&fingerprint) {
            if state.tier.contains_record(cold_ns, depth) {
                return;
            }
            state.persisted.remove(&fingerprint);
        }
        if state.tier.has_record_at_or_deeper(cold_ns, depth) {
            return;
        }

        // Coalesce minor turn-by-turn cold refreshes when the prefix is already
        // live in `hot_bytes` and this conversation bucket already has an
        // in-flight or persisted checkpoint within `COLD_INCREMENTAL_REFRESH_STRIDE_TOKENS`,
        // avoiding full-prefix CPU serialization and preserving `disk_quota` for
        // concurrent conversations.
        let refresh_floor = depth.saturating_sub(COLD_INCREMENTAL_REFRESH_STRIDE_TOKENS);
        if hot_resident
            && (state
                .in_flight_writes
                .values()
                .any(|fp| fp.digest == fingerprint.digest && fp.depth >= refresh_floor)
                || state
                    .tier
                    .adopt_candidate_bytes_deeper(cold_ns, refresh_floor, usize::MAX)
                    .is_some())
        {
            return;
        }

        let local_base_page =
            (depth.saturating_sub(self.sliding_window) / self.page_size).min(num_pages);
        let mut cold_pages = Vec::with_capacity(num_pages);
        for (p_idx, page_ref) in pages[..num_pages].iter().enumerate() {
            let Some(backing) = page_ref
                .backing()
                .and_then(|b| b.as_any().downcast_ref::<InklingPageBacking>())
            else {
                return;
            };
            let Some(gp) = backing.global_page() else {
                return;
            };
            let lp = if p_idx >= local_base_page {
                match backing.local_page() {
                    Some(lp) => Some(lp),
                    None => return,
                }
            } else {
                None
            };
            let payload = InklingColdPagePayload {
                global: Some(gp.as_bytes()),
                local: lp.as_deref().map(PhysicalPage::as_bytes),
            };
            let Ok(encoded) = payload.to_bytes() else {
                return;
            };
            cold_pages.push(Page::new(p_idx as u64, encoded));
        }

        let demand = RestorePoint::disk_demand_of(cold_ns, depth, &cold_pages, Some(snapshot));
        let reservation = match state.tier.reserve(demand) {
            Ok(res) => res,
            Err(cache::cold::ColdError::QuotaExceeded { .. })
                if hot_resident
                    && (state
                        .tier
                        .adopt_candidate_bytes_deeper(cold_ns, refresh_floor, usize::MAX)
                        .is_some()
                        || (depth >= 2 * COLD_INCREMENTAL_REFRESH_STRIDE_TOKENS
                            && state
                                .tier
                                .adopt_candidate_bytes_deeper(cold_ns, depth / 2, usize::MAX)
                                .is_some())) =>
            {
                return;
            }
            Err(cache::cold::ColdError::QuotaExceeded { .. }) => {
                match state.tier.reserve_evicting_for(demand, Some(cold_ns)) {
                    Ok(res) => res,
                    Err(err) => {
                        if !cold_refusal_is_ordinary(&err) {
                            metal::log_warn!(
                                metal::log::LogDomain::Cache,
                                model = self.model_key,
                                "cold tier declined reservation: {err}"
                            );
                        }
                        return;
                    }
                }
            }
            Err(err) => {
                if !cold_refusal_is_ordinary(&err) {
                    metal::log_warn!(
                        metal::log::LogDomain::Cache,
                        model = self.model_key,
                        "cold tier declined reservation: {err}"
                    );
                }
                return;
            }
        };
        let point = match RestorePoint::new(
            cold_ns,
            tokens,
            &cold_pages,
            Some(snapshot.clone()),
            self.page_size,
            self.page_size,
        ) {
            Ok(pt) => pt,
            Err(err) => {
                if !cold_refusal_is_ordinary(&err) {
                    metal::log_warn!(
                        metal::log::LogDomain::Cache,
                        model = self.model_key,
                        "cold tier declined restore point: {err}"
                    );
                }
                return;
            }
        };
        match state.tier.submit(point, reservation, now_ms) {
            Ok(request) => {
                state.in_flight_writes.insert(request, fingerprint);
                self.poll_cold(now_ms);
            }
            Err(err) => {
                if !cold_refusal_is_ordinary(&err) {
                    metal::log_warn!(
                        metal::log::LogDomain::Cache,
                        model = self.model_key,
                        "cold tier declined submission: {err}"
                    );
                }
            }
        }
    }

    fn spill_hot_leaves_to_cold_for_shutdown(&mut self) {
        let Some(state) = self.cold.as_mut() else {
            return;
        };
        state.deferred_persists.clear();
        self.prune_dead_tracked_entries();
        let mut leaves = self.live_leaf_indices();
        leaves.sort_by(|&a, &b| {
            let ea = &self.tracked_entries[a];
            let eb = &self.tracked_entries[b];
            (eb.last_access_ms, eb.recency_seq).cmp(&(ea.last_access_ms, ea.recency_seq))
        });
        for idx in leaves {
            if self.tracked_entries[idx].kind == InklingPrefixEntryKind::Ordinary
                && !self.is_superseded_sibling_leaf(idx)
            {
                self.persist_tracked_entry_to_cold(idx);
            }
        }
    }

    fn shutdown_cold(&mut self) {
        if self.cold.is_some() {
            // RAM hot cache is about to be destroyed (e.g. model unload/swap);
            // spill distinct live leaves with `hot_resident = false` so turns
            // within the incremental refresh stride are preserved on SSD.
            self.spill_hot_leaves_to_cold_for_shutdown();
        }
        let Some(mut state) = self.cold.take() else {
            return;
        };
        if state.tier.pending_entries() > 0 {
            let flush_ms = cold_unix_ms()
                .saturating_add(state.tier.config().write_delay_ms())
                .saturating_add(1);
            let deadline = Instant::now() + COLD_SHUTDOWN_FLUSH_TIMEOUT;
            while state.tier.pending_entries() > 0 && Instant::now() < deadline {
                let _ = state.tier.tick(flush_ms);
                if state.tier.pending_entries() == 0 {
                    break;
                }
                std::thread::sleep(Duration::from_millis(2));
            }
        }
        state.tier.shutdown();
    }

    fn extract_hot_restore(
        &self,
        matched: &cache::Restore,
        require_drafter: bool,
    ) -> Option<InklingRadixRestored> {
        let snap = matched.snapshot()?;
        let depth = snap.depth();
        if depth == 0 || !depth.is_multiple_of(self.page_size) {
            return None;
        }
        let shortconv = Inkling2ShortConvCheckpoint::from_bytes(&snap.state().convolution).ok()?;
        if shortconv.seq_len() != depth {
            return None;
        }
        let drafter = decode_drafter_snapshot_for_depth(&snap.state().recurrent, depth).ok()?;
        if require_drafter && drafter.is_none() {
            return None;
        }

        let num_pages = depth / self.page_size;
        if matched.pages().len() < num_pages {
            return None;
        }
        let local_base_page =
            (depth.saturating_sub(self.sliding_window) / self.page_size).min(num_pages);
        let mut global_pages = Vec::with_capacity(num_pages);
        let mut local_pages = Vec::with_capacity(num_pages - local_base_page);
        for (p_idx, page_ref) in matched.pages()[..num_pages].iter().enumerate() {
            let backing = page_ref
                .backing()?
                .as_any()
                .downcast_ref::<InklingPageBacking>()?;
            if let Some(gp) = backing.global_page() {
                global_pages.push(gp);
            } else if num_pages > 0 {
                return None;
            }
            if p_idx >= local_base_page {
                local_pages.push(backing.local_page()?);
            }
        }

        Some(InklingRadixRestored {
            depth,
            global_pages,
            local_base_page,
            local_pages,
            shortconv,
            drafter,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn materialize_and_promote_cold(
        &mut self,
        hot_ns: &Namespace,
        query_tokens: &[u32],
        restore: &ColdRestore,
        require_drafter: bool,
        global_pool: &Arc<KvPagePool>,
        local_pool: &Arc<KvPagePool>,
        now_ms: u64,
    ) -> Option<InklingRadixRestored> {
        let depth = restore.depth();
        if depth == 0
            || depth > query_tokens.len()
            || !depth.is_multiple_of(self.page_size)
            || !query_tokens.starts_with(restore.tokens())
        {
            return None;
        }
        let snap = restore.snapshot()?;
        if snap.depth() != depth {
            return None;
        }
        let shortconv = match Inkling2ShortConvCheckpoint::from_bytes(&snap.state().convolution) {
            Ok(sc) if sc.seq_len() == depth => sc,
            _ => return None,
        };
        let drafter = decode_drafter_snapshot_for_depth(&snap.state().recurrent, depth).ok()?;
        if require_drafter && drafter.is_none() {
            return None;
        }

        let num_pages = depth / self.page_size;
        if restore.pages().len() < num_pages {
            return None;
        }
        let local_base_page =
            (depth.saturating_sub(self.sliding_window) / self.page_size).min(num_pages);
        let global_slot_bytes = global_pool.layout().slot_bytes();
        let local_slot_bytes = local_pool.layout().slot_bytes();

        // Validate every page payload before evicting hot entries or allocating GPU slots.
        let mut decoded_pages: Vec<(&[u8], Option<&[u8]>)> = Vec::with_capacity(num_pages);
        for (p_idx, page_ref) in restore.pages()[..num_pages].iter().enumerate() {
            let payload = InklingColdPagePayload::from_bytes(page_ref.as_bytes()).ok()?;
            let g_bytes = payload.global?;
            if g_bytes.len() != global_slot_bytes {
                return None;
            }
            let l_bytes = if p_idx >= local_base_page {
                let lb = payload.local?;
                if lb.len() != local_slot_bytes {
                    return None;
                }
                Some(lb)
            } else {
                if let Some(lb) = payload.local {
                    if lb.len() != local_slot_bytes {
                        return None;
                    }
                }
                None
            };
            decoded_pages.push((g_bytes, l_bytes));
        }

        // Check how many fresh GPU slots are needed while reusing any hot prefix pages.
        let (mut reuse_count, mut needed_global, mut needed_local) = {
            let existing = self
                .inner
                .match_prefix(hot_ns, &query_tokens[..depth], now_ms);
            let existing_pages = existing.pages();
            let mut reusable = 0usize;
            let mut missing_local_in_reused = 0usize;
            for (p_idx, page_ref) in existing_pages.iter().take(num_pages).enumerate() {
                let Some(backing) = page_ref
                    .backing()
                    .and_then(|b| b.as_any().downcast_ref::<InklingPageBacking>())
                else {
                    break;
                };
                if backing.global_page().is_none() {
                    break;
                }
                if p_idx >= local_base_page && backing.local_page().is_none() {
                    missing_local_in_reused += 1;
                }
                reusable += 1;
            }
            let new_global = num_pages - reusable;
            let new_local_tail = num_pages.saturating_sub(reusable.max(local_base_page));
            (
                reusable,
                new_global,
                missing_local_in_reused + new_local_tail,
            )
        };

        if global_pool.free_pages() < needed_global || local_pool.free_pages() < needed_local {
            self.reclaim_for_pool_headroom(global_pool, local_pool, needed_global, needed_local);
            // Recompute reuse count after eviction.
            let existing = self
                .inner
                .match_prefix(hot_ns, &query_tokens[..depth], now_ms);
            let existing_pages = existing.pages();
            let mut reusable = 0usize;
            let mut missing_local_in_reused = 0usize;
            for (p_idx, page_ref) in existing_pages.iter().take(num_pages).enumerate() {
                let Some(backing) = page_ref
                    .backing()
                    .and_then(|b| b.as_any().downcast_ref::<InklingPageBacking>())
                else {
                    break;
                };
                if backing.global_page().is_none() {
                    break;
                }
                if p_idx >= local_base_page && backing.local_page().is_none() {
                    missing_local_in_reused += 1;
                }
                reusable += 1;
            }
            reuse_count = reusable;
            needed_global = num_pages - reuse_count;
            needed_local = missing_local_in_reused
                + num_pages.saturating_sub(reuse_count.max(local_base_page));
            if global_pool.free_pages() < needed_global || local_pool.free_pages() < needed_local {
                return None;
            }
        }

        // Materialize all GPU physical pages before mutating any shared backing or the tree.
        let existing_pages: Vec<PageRef> = {
            let existing = self
                .inner
                .match_prefix(hot_ns, &query_tokens[..depth], now_ms);
            existing.pages()[..reuse_count].to_vec()
        };
        let mut global_pages = Vec::with_capacity(num_pages);
        let mut local_pages = Vec::with_capacity(num_pages - local_base_page);
        let mut reused_local_updates: Vec<(usize, Arc<PhysicalPage>)> = Vec::new();
        let mut fresh_pages: Vec<(Arc<PhysicalPage>, Option<Arc<PhysicalPage>>)> =
            Vec::with_capacity(num_pages - reuse_count);

        for (p_idx, &(g_bytes, l_bytes_opt)) in decoded_pages.iter().enumerate() {
            if p_idx < reuse_count {
                let backing = existing_pages[p_idx]
                    .backing()?
                    .as_any()
                    .downcast_ref::<InklingPageBacking>()?;
                let gp = backing.global_page()?;
                global_pages.push(gp);
                if p_idx >= local_base_page {
                    if let Some(lp) = backing.local_page() {
                        local_pages.push(lp);
                    } else {
                        let lb = l_bytes_opt?;
                        let lp = Arc::new(local_pool.allocate().ok()?);
                        lp.write_bytes(lb).ok()?;
                        reused_local_updates.push((p_idx, Arc::clone(&lp)));
                        local_pages.push(lp);
                    }
                }
            } else {
                let gp = Arc::new(global_pool.allocate().ok()?);
                gp.write_bytes(g_bytes).ok()?;
                let lp = if p_idx >= local_base_page {
                    let lb = l_bytes_opt?;
                    let page = Arc::new(local_pool.allocate().ok()?);
                    page.write_bytes(lb).ok()?;
                    local_pages.push(Arc::clone(&page));
                    Some(page)
                } else {
                    None
                };
                global_pages.push(Arc::clone(&gp));
                fresh_pages.push((gp, lp));
            }
        }

        for (p_idx, lp) in reused_local_updates {
            if let Some(backing) = existing_pages[p_idx]
                .backing()
                .and_then(|b| b.as_any().downcast_ref::<InklingPageBacking>())
            {
                backing.ensure_local_page(&lp);
            }
        }

        let mut tree_pages = Vec::with_capacity(num_pages);
        for page_ref in existing_pages {
            tree_pages.push(page_ref);
        }
        for (gp, lp) in fresh_pages {
            let pid = self.next_page_id;
            self.next_page_id += 1;
            tree_pages.push(Page::from_backing(
                pid,
                Arc::new(InklingPageBacking::new(Some(gp), lp)),
            ));
        }

        let incoming_bytes: u64 = tree_pages
            .iter()
            .skip(reuse_count)
            .map(|p| p.bytes() as u64)
            .sum::<u64>()
            .saturating_add(snap.bytes());
        let hot_limit = self.hot_bytes as u64;
        if self.inner.stats().live_bytes.saturating_add(incoming_bytes) > hot_limit {
            self.reclaim_for_hot_budget_with_headroom(incoming_bytes);
            if self.inner.stats().live_bytes.saturating_add(incoming_bytes) > hot_limit {
                let _ = self.inner.gc_with_headroom(now_ms, incoming_bytes);
            }
        }
        if self.inner.stats().live_bytes.saturating_add(incoming_bytes) <= hot_limit
            && self
                .inner
                .insert(
                    hot_ns,
                    &query_tokens[..depth],
                    &tree_pages,
                    Some(snap.clone()),
                )
                .is_ok()
        {
            drop(
                self.inner
                    .match_prefix(hot_ns, &query_tokens[..depth], now_ms),
            );
            self.record_tracked_entry(
                require_drafter,
                &query_tokens[..depth],
                now_ms,
                InklingPrefixEntryKind::Ordinary,
            );
        }
        drop(tree_pages);

        Some(InklingRadixRestored {
            depth,
            global_pages,
            local_base_page,
            local_pages,
            shortconv,
            drafter,
        })
    }

    fn probe_longest_match(
        &mut self,
        prompt_tokens: &[u32],
        visual_spans: &[VisualPrefixSpan],
        require_drafter: bool,
        global_pool: &Arc<KvPagePool>,
        local_pool: &Arc<KvPagePool>,
        allow_cold_wait: bool,
    ) -> Option<InklingRadixRestored> {
        if prompt_tokens.len() < 2 {
            return None;
        }
        let reusable = prompt_tokens.len() - 1;
        let query_len = (reusable / self.page_size) * self.page_size;
        if query_len == 0 {
            return None;
        }
        let now_ms = self.now_ms();
        self.poll_cold(cold_unix_ms());
        self.drain_deferred_cold_persists();
        let _ = self.inner.gc(now_ms);

        let hot_ns = self.namespace(require_drafter);
        let key_tokens = build_cache_key_tokens(prompt_tokens, visual_spans);
        let query_tokens = &key_tokens[..query_len];
        let matched = self.inner.match_prefix(&hot_ns, query_tokens, now_ms);
        let ram_hit = self.extract_hot_restore(&matched, require_drafter);
        drop(matched);
        let ram_depth = ram_hit.as_ref().map_or(0, |h| h.depth);
        if ram_depth > 0 {
            self.touch_tracked_prefix(require_drafter, &query_tokens[..ram_depth], now_ms);
        }
        if ram_depth >= query_len {
            return ram_hit;
        }

        let cold_ns = self.cold_namespace(require_drafter, query_tokens);
        // If this conversation already has an in-flight SSD persistence deeper than `ram_depth`
        // (e.g. just spilled during another branch's eviction), wait boundedly for the write to
        // land so `ColdTier` adoption restores the full checkpoint instead of re-prefilling.
        if allow_cold_wait {
            let cold_digest = NamespaceDigest::of(&cold_ns);
            let has_deeper_write = self.cold.as_ref().is_some_and(|state| {
                state.in_flight_writes.values().any(|fp| {
                    fp.digest == cold_digest && fp.depth > ram_depth && fp.depth <= query_len
                })
            });
            if has_deeper_write {
                let write_deadline = Instant::now() + cache::cold::MIN_ADOPT_TIMEOUT;
                while Instant::now() < write_deadline {
                    self.poll_cold(cold_unix_ms());
                    let still_writing = self.cold.as_ref().is_some_and(|state| {
                        state.in_flight_writes.values().any(|fp| {
                            fp.digest == cold_digest
                                && fp.depth > ram_depth
                                && fp.depth <= query_len
                        })
                    });
                    if !still_writing {
                        break;
                    }
                    std::thread::sleep(COLD_ADOPT_POLL_INTERVAL);
                }
            }
        }
        let Some((min_tokens, suggested, has_ready, has_outstanding)) =
            self.cold.as_ref().map(|state| {
                (
                    state.tier.config().min_tokens(),
                    state
                        .tier
                        .suggested_adopt_timeout_deeper(&cold_ns, ram_depth, query_len),
                    state.ready.is_some(),
                    state.outstanding.is_some(),
                )
            })
        else {
            return ram_hit;
        };
        if query_len < min_tokens || (suggested.is_none() && !has_ready && !has_outstanding) {
            return ram_hit;
        }

        let matches_request = |restore: &ColdRestore| -> bool {
            restore.namespace() == &cold_ns
                && restore.depth() > ram_depth
                && restore.depth() <= query_len
                && query_tokens.starts_with(restore.tokens())
        };

        let mut candidate = self.cold.as_mut().and_then(|state| {
            let ready = state.ready.take()?;
            matches_request(&ready).then_some(ready)
        });

        if candidate.is_none()
            && allow_cold_wait
            && (suggested.is_some() || self.cold.as_ref().is_some_and(|c| c.outstanding.is_some()))
        {
            let timeout = suggested.unwrap_or(cache::cold::MIN_ADOPT_TIMEOUT);
            let deadline = Instant::now() + timeout;
            // If an earlier timed-out adoption is still outstanding, wait boundedly for it to clear.
            while self.cold.as_ref().is_some_and(|c| c.outstanding.is_some())
                && Instant::now() < deadline
            {
                self.poll_cold(cold_unix_ms());
                if self.cold.as_ref().is_none_or(|c| c.outstanding.is_none()) {
                    break;
                }
                std::thread::sleep(COLD_ADOPT_POLL_INTERVAL);
            }
            candidate = self.cold.as_mut().and_then(|state| {
                let ready = state.ready.take()?;
                matches_request(&ready).then_some(ready)
            });

            if candidate.is_none() && suggested.is_some() && Instant::now() < deadline {
                let adopt_now = cold_unix_ms();
                let issued = if let Some(state) = self.cold.as_mut() {
                    if state.outstanding.is_none() {
                        match self.inner.adopt_cold(
                            &mut state.tier,
                            &cold_ns,
                            query_tokens,
                            adopt_now,
                        ) {
                            Ok(req_id) => {
                                state.outstanding = Some(req_id);
                                true
                            }
                            Err(err) => {
                                if !cold_refusal_is_ordinary(&err) {
                                    metal::log_warn!(
                                        metal::log::LogDomain::Cache,
                                        model = self.model_key,
                                        "cold tier refused adoption: {err}"
                                    );
                                }
                                false
                            }
                        }
                    } else {
                        false
                    }
                } else {
                    false
                };

                if issued {
                    while self.cold.as_ref().is_some_and(|c| c.outstanding.is_some()) {
                        self.poll_cold(cold_unix_ms());
                        if self.cold.as_ref().is_none_or(|c| c.outstanding.is_none()) {
                            break;
                        }
                        if Instant::now() >= deadline {
                            break;
                        }
                        std::thread::sleep(COLD_ADOPT_POLL_INTERVAL);
                    }
                    candidate = self.cold.as_mut().and_then(|state| {
                        let ready = state.ready.take()?;
                        matches_request(&ready).then_some(ready)
                    });
                }
            }
        }

        if let Some(restore) = candidate {
            let promote_now = self.now_ms();
            if let Some(cold_hit) = self.materialize_and_promote_cold(
                &hot_ns,
                query_tokens,
                &restore,
                require_drafter,
                global_pool,
                local_pool,
                promote_now,
            ) {
                return Some(cold_hit);
            }
            metal::log_warn!(
                metal::log::LogDomain::Cache,
                model = self.model_key,
                "cold prefix restore at depth {} failed validation or page materialization; falling back cleanly",
                restore.depth()
            );
        }

        ram_hit
    }

    fn probe_affinity(
        &self,
        prompt_tokens: &[u32],
        visual_spans: &[VisualPrefixSpan],
        with_drafter: bool,
    ) -> PrefixAffinity {
        if prompt_tokens.len() < 2 {
            return PrefixAffinity::default();
        }
        let reusable = prompt_tokens.len() - 1;
        let query_len = (reusable / self.page_size) * self.page_size;
        let key_tokens = build_cache_key_tokens(prompt_tokens, visual_spans);
        let matched_tokens = if query_len > 0 {
            let ns = self.namespace(with_drafter);
            self.inner.match_depth_hint(&ns, &key_tokens[..query_len])
        } else {
            0
        };
        let prefix_hash = if key_tokens.len() >= self.page_size {
            let mut hasher = std::collections::hash_map::DefaultHasher::new();
            self.salt.hash(&mut hasher);
            key_tokens[..self.page_size].hash(&mut hasher);
            hasher.finish()
        } else {
            0
        };
        PrefixAffinity {
            matched_tokens,
            prefix_hash,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn insert_checkpoint(
        &mut self,
        prompt_tokens: &[u32],
        visual_spans: &[VisualPrefixSpan],
        depth: usize,
        session: &Inkling2GpuSession,
        shortconv: &Inkling2ShortConvCheckpoint,
        drafter: Option<&DrafterContextSnapshot>,
        with_drafter: bool,
        cold_mode: ColdPersistMode,
    ) {
        if depth == 0 || depth > prompt_tokens.len() || !depth.is_multiple_of(self.page_size) {
            return;
        }
        if with_drafter && drafter.is_none() {
            return;
        }
        let num_pages = depth / self.page_size;
        let Ok(global_pages) = session.export_global_pages(num_pages) else {
            return;
        };
        let Ok((local_win_start, local_win_pages)) = session.export_local_window_pages(depth)
        else {
            return;
        };
        if local_win_start.saturating_add(local_win_pages.len()) != num_pages {
            return;
        }

        let now_ms = self.now_ms();
        let _ = self.inner.gc(now_ms);
        let ns = self.namespace(with_drafter);
        let key_tokens = build_cache_key_tokens(prompt_tokens, visual_spans);
        let pages: Vec<PageRef> = {
            let existing = self.inner.match_prefix(&ns, &key_tokens[..depth], now_ms);
            let existing_pages = existing.pages();
            let reuse_count = existing_pages.len().min(num_pages);

            let mut out = Vec::with_capacity(num_pages);
            for (p_idx, page_ref) in existing_pages.iter().take(reuse_count).enumerate() {
                if p_idx >= local_win_start {
                    if let Some(backing) = page_ref
                        .backing()
                        .and_then(|b| b.as_any().downcast_ref::<InklingPageBacking>())
                    {
                        backing.ensure_local_page(&local_win_pages[p_idx - local_win_start]);
                    }
                }
                out.push(Arc::clone(page_ref));
            }
            for p_idx in reuse_count..num_pages {
                let gp = Some(Arc::clone(&global_pages[p_idx]));
                let lp = (p_idx >= local_win_start)
                    .then(|| Arc::clone(&local_win_pages[p_idx - local_win_start]));
                let pid = self.next_page_id;
                self.next_page_id += 1;
                out.push(Page::from_backing(
                    pid,
                    Arc::new(InklingPageBacking::new(gp, lp)),
                ));
            }
            out
        };

        let snapshot = CacheSnapshot::complete(
            depth,
            CacheGatedDelta {
                convolution: shortconv.to_bytes(),
                recurrent: encode_drafter_snapshot_opt(drafter),
            },
        );
        let hot_resident = self
            .inner
            .insert(&ns, &key_tokens[..depth], &pages, Some(snapshot.clone()))
            .is_ok();
        if hot_resident {
            // `Tree::insert` initializes new segments with `last_access = 0`; touch the
            // newly inserted path at `now_ms` before running `gc` so checkpoints inserted
            // after `now_ms > ttl_ms` are not treated as stale or cold leaves.
            drop(self.inner.match_prefix(&ns, &key_tokens[..depth], now_ms));
            let terminal_depth = (prompt_tokens.len().saturating_sub(1) / self.page_size)
                .saturating_mul(self.page_size);
            let kind = if depth >= terminal_depth {
                InklingPrefixEntryKind::Ordinary
            } else {
                InklingPrefixEntryKind::Checkpoint
            };
            self.record_tracked_entry(with_drafter, &key_tokens[..depth], now_ms, kind);
        }

        match cold_mode {
            ColdPersistMode::Skip => {}
            ColdPersistMode::Immediate => {
                let cold_ns = self.cold_namespace(with_drafter, &key_tokens[..depth]);
                self.persist_checkpoint_to_cold(
                    &cold_ns,
                    &key_tokens[..depth],
                    &pages,
                    &snapshot,
                    hot_resident,
                    cold_unix_ms(),
                );
            }
            ColdPersistMode::Defer => {
                if let Some(state) = self.cold.as_mut() {
                    if depth >= state.tier.config().min_tokens() {
                        if state.deferred_persists.len() >= MAX_DEFERRED_COLD_PERSISTS {
                            state.deferred_persists.pop_front();
                        }
                        state
                            .deferred_persists
                            .push_back((with_drafter, key_tokens[..depth].to_vec()));
                    }
                }
            }
        }

        drop(pages);
        self.reclaim_for_hot_budget();
        let _ = self.inner.gc(now_ms);
    }
}

impl Drop for InklingPrefixCache {
    fn drop(&mut self) {
        self.shutdown_cold();
    }
}

#[cfg(test)]
mod inkling_prefix_cache_cold_wave1_tests {
    use super::*;

    #[test]
    fn inkling_prefix_cache_uses_unix_ms_and_2048_token_cold_bucketing() {
        assert!(
            cold_unix_ms() >= 1_700_000_000_000,
            "ColdTier timestamps must use real Unix epoch milliseconds"
        );
        let cfg = PrefixCacheConfig {
            page_size: 32,
            gdn_chunk: 1,
            hot_bytes: 32 * 1024 * 1024,
            ttl_ms: 60_000,
            admission_total_bytes: 64 * 1024 * 1024,
            admission_session_bytes: 64 * 1024 * 1024,
            salt: "wave1".to_string(),
            cold_dir: None,
            cold_disk_quota: None,
        };
        let cache = InklingPrefixCache::new(&cfg).with_model_facts(
            1024,
            metal::kv_pool::KvFormat::Bf16,
            "inkling2/4/2".to_string(),
            "w1".to_string(),
        );
        let mut a: Vec<u32> = (0..2112).collect();
        let mut b = a.clone();
        b[2080] = 999_999;
        assert_eq!(
            cache.cold_namespace(false, &a),
            cache.cold_namespace(false, &b),
            "prefixes sharing the first 2048 tokens must map to the same cold bucket"
        );
        a[64] = 777_777;
        assert_ne!(
            cache.cold_namespace(false, &a),
            cache.cold_namespace(false, &b),
            "prefixes diverging inside the first 2048 tokens must map to disjoint cold buckets"
        );
    }

    #[test]
    fn max_tokens_1_prefill_keeps_drafter_synced_and_rejects_mismatched_depth() {
        // Multi-chunk `max_tokens = 1` warmup requests with pending prefix checkpoints
        // must still commit drafter context on non-checkpoint chunks so the snapshot
        // depth matches `ds.committed`.
        assert!(prefill_needs_spec_commit(true, true, true, Some(1)));
        assert!(!prefill_needs_spec_commit(true, true, false, Some(1)));
        assert!(prefill_needs_spec_commit(true, true, false, Some(16)));
        assert!(prefill_needs_spec_commit(true, true, false, None));
        assert!(!prefill_needs_spec_commit(false, true, true, None));

        let good = DrafterContextSnapshot {
            committed: 49_056,
            active_rows: 4096,
            keys: vec![vec![1u8; 8]],
            values: vec![vec![2u8; 8]],
        };
        let encoded_good = encode_drafter_snapshot_opt(Some(&good));
        assert!(decode_drafter_snapshot_for_depth(&encoded_good, 49_056)
            .unwrap()
            .is_some());
        assert!(decode_drafter_snapshot_for_depth(&encoded_good, 68_608)
            .unwrap()
            .is_none());
    }

    #[test]
    fn inkling_cold_persistence_coalesces_incremental_turns_and_preserves_sibling() {
        let Ok(device) = metal::nn::Device::open(&[]) else {
            return;
        };
        let cold_dir = std::env::temp_dir().join(format!(
            "inkling-cold-coalesce-preserve-sibling-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&cold_dir);
        std::fs::create_dir_all(&cold_dir).expect("cold dir");

        let pool_layout =
            metal::kv_pool::KvPoolLayout::new(metal::kv_pool::KvFormat::Int8, 2, 32, 2, 64)
                .expect("pool layout");
        let global_pool =
            Arc::new(metal::kv_pool::KvPagePool::new(&device, pool_layout, 512).expect("g pool"));
        let local_pool =
            Arc::new(metal::kv_pool::KvPagePool::new(&device, pool_layout, 512).expect("l pool"));

        let base_depth = cache::cold::MIN_RESTORE_TOKENS; // 2048 tokens = 64 pages
        let make_tree_pages = |seed: u64, count: usize| -> Vec<PageRef> {
            (0..count)
                .map(|idx| {
                    let gp = Arc::new(global_pool.allocate().expect("alloc gp"));
                    let lp = Arc::new(local_pool.allocate().expect("alloc lp"));
                    Page::from_backing(
                        seed + idx as u64,
                        Arc::new(InklingPageBacking::new(Some(gp), Some(lp))),
                    )
                })
                .collect()
        };
        let make_snap = |depth: usize| {
            CacheSnapshot::complete(
                depth,
                CacheGatedDelta::new(vec![1u8; 64], vec![2u8; 64]).expect("valid snapshot blobs"),
            )
        };

        // Measure exact on-disk byte demand of one 2048-token checkpoint and
        // size `disk_quota` to hold two conversations cleanly, but not a third.
        let probe_pages = make_tree_pages(1, 64);
        let probe_snap = make_snap(base_depth);
        let probe_payload = InklingColdPagePayload {
            global: Some(&vec![0u8; pool_layout.slot_bytes()]),
            local: Some(&vec![0u8; pool_layout.slot_bytes()]),
        }
        .to_bytes()
        .expect("encode cold page");
        let cold_probe_pages: Vec<PageRef> = (0..64)
            .map(|i| Page::new(i, probe_payload.clone()))
            .collect();
        let dummy_ns = Namespace::new("inkling2/4/2", "w1", "layout").with_salt("s");
        let one_demand = RestorePoint::disk_demand_of(
            &dummy_ns,
            base_depth,
            &cold_probe_pages,
            Some(&probe_snap),
        );
        drop(probe_pages);

        let cfg = PrefixCacheConfig {
            page_size: 32,
            gdn_chunk: 1,
            hot_bytes: 64 * 1024 * 1024,
            ttl_ms: 60_000,
            admission_total_bytes: 128 * 1024 * 1024,
            admission_session_bytes: 128 * 1024 * 1024,
            salt: "coalesce".to_string(),
            cold_dir: Some(cold_dir.clone()),
            cold_disk_quota: Some(one_demand * 2 + 16 * 1024),
        };
        let mut cache = InklingPrefixCache::new(&cfg).with_model_facts(
            1024,
            metal::kv_pool::KvFormat::Int8,
            "inkling2/4/2".to_string(),
            "w1".to_string(),
        );
        cache.open_cold(&cfg, false).expect("open cold tier");

        let conv_b: Vec<u32> = (50_000..50_000 + base_depth as u32).collect();
        let conv_a: Vec<u32> = (10_000..10_000 + base_depth as u32).collect();
        let pages_b = make_tree_pages(1_000, 64);
        let pages_a = make_tree_pages(2_000, 64);
        let ns_b = cache.cold_namespace(false, &conv_b);
        let ns_a = cache.cold_namespace(false, &conv_a);

        cache.persist_checkpoint_to_cold(
            &ns_b,
            &conv_b,
            &pages_b,
            &make_snap(base_depth),
            true,
            100,
        );
        cache.persist_checkpoint_to_cold(
            &ns_a,
            &conv_a,
            &pages_a,
            &make_snap(base_depth),
            true,
            200,
        );
        for _ in 0..400 {
            cache.poll_cold(200);
            if cache
                .cold
                .as_ref()
                .is_some_and(|s| s.tier.counters().persisted >= 2)
            {
                break;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(cache.cold.as_ref().unwrap().tier.counters().persisted, 2);

        // Conversation A advances by +256 tokens (`hot_resident = true`, within
        // `COLD_INCREMENTAL_REFRESH_STRIDE_TOKENS`): must coalesce without
        // writing a 3rd record or evicting Conversation B from SSD!
        let mut conv_a_t2 = conv_a.clone();
        conv_a_t2.extend(80_000..80_256);
        let pages_a_t2 = make_tree_pages(3_000, 72);
        cache.persist_checkpoint_to_cold(
            &ns_a,
            &conv_a_t2,
            &pages_a_t2,
            &make_snap(base_depth + 256),
            true,
            300,
        );
        cache.poll_cold(300);
        assert_eq!(
            cache.cold.as_ref().unwrap().tier.counters().evicted,
            0,
            "incremental hot turn must not evict sibling Conversation B from Cold Tier SSD"
        );
        assert!(
            cache
                .cold
                .as_ref()
                .unwrap()
                .tier
                .contains_record(&ns_b, base_depth),
            "Conversation B's Cold Tier record must remain intact on disk"
        );

        cache.shutdown_cold();
        let _ = std::fs::remove_dir_all(&cold_dir);
    }

    #[test]
    fn shutdown_cold_spills_incremental_hot_leaf_within_refresh_stride() {
        let Ok(device) = metal::nn::Device::open(&[]) else {
            return;
        };
        let cold_dir = std::env::temp_dir().join(format!(
            "inkling-cold-shutdown-spill-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&cold_dir);
        std::fs::create_dir_all(&cold_dir).expect("cold dir");

        let pool_layout =
            metal::kv_pool::KvPoolLayout::new(metal::kv_pool::KvFormat::Int8, 2, 32, 2, 64)
                .expect("pool layout");
        let global_pool =
            Arc::new(metal::kv_pool::KvPagePool::new(&device, pool_layout, 512).expect("g pool"));
        let local_pool =
            Arc::new(metal::kv_pool::KvPagePool::new(&device, pool_layout, 512).expect("l pool"));

        let base_depth = cache::cold::MIN_RESTORE_TOKENS; // 2048 tokens = 64 pages
        let turn2_depth = base_depth + 256; // +256 < COLD_INCREMENTAL_REFRESH_STRIDE_TOKENS (16384)
        let make_tree_pages = |seed: u64, count: usize| -> Vec<PageRef> {
            (0..count)
                .map(|idx| {
                    let gp = Arc::new(global_pool.allocate().expect("alloc gp"));
                    let lp = Arc::new(local_pool.allocate().expect("alloc lp"));
                    Page::from_backing(
                        seed + idx as u64,
                        Arc::new(InklingPageBacking::new(Some(gp), Some(lp))),
                    )
                })
                .collect()
        };
        let make_snap = |depth: usize| {
            CacheSnapshot::complete(
                depth,
                CacheGatedDelta::new(vec![1u8; 64], vec![2u8; 64]).expect("valid snapshot blobs"),
            )
        };

        let cfg = PrefixCacheConfig {
            page_size: 32,
            gdn_chunk: 1,
            hot_bytes: 256 * 1024 * 1024,
            ttl_ms: 60_000,
            admission_total_bytes: 512 * 1024 * 1024,
            admission_session_bytes: 512 * 1024 * 1024,
            salt: "shutdown-spill".to_string(),
            cold_dir: Some(cold_dir.clone()),
            cold_disk_quota: Some(64 * 1024 * 1024),
        };

        let conv_t1: Vec<u32> = (10_000..10_000 + base_depth as u32).collect();
        let mut conv_t2 = conv_t1.clone();
        conv_t2.extend(80_000..80_256);

        // Session 1: persist turn 1 (2048), then insert turn 2 (2304) in hot RAM
        // (within the 16K refresh stride so hot persist coalesces/skips it).
        // Calling `shutdown_cold()` (model unload/swap) MUST spill turn 2 to SSD!
        {
            let mut cache = InklingPrefixCache::new(&cfg).with_model_facts(
                1024,
                metal::kv_pool::KvFormat::Int8,
                "inkling2/4/2".to_string(),
                "w1".to_string(),
            );
            cache.open_cold(&cfg, false).expect("open cold tier");
            let hot_ns = cache.namespace(false);
            let pages_t1 = make_tree_pages(1_000, base_depth / 32);
            let snap_t1 = make_snap(base_depth);
            cache
                .inner
                .insert(&hot_ns, &conv_t1, &pages_t1, Some(snap_t1.clone()))
                .expect("insert turn 1");
            cache.record_tracked_entry(false, &conv_t1, 100, InklingPrefixEntryKind::Ordinary);
            let cold_ns = cache.cold_namespace(false, &conv_t1);
            cache.persist_checkpoint_to_cold(&cold_ns, &conv_t1, &pages_t1, &snap_t1, true, 100);
            for _ in 0..400 {
                cache.poll_cold(100);
                if cache
                    .cold
                    .as_ref()
                    .is_some_and(|s| s.tier.counters().persisted >= 1)
                {
                    break;
                }
                std::thread::sleep(Duration::from_millis(2));
            }
            assert_eq!(cache.cold.as_ref().unwrap().tier.counters().persisted, 1);

            let pages_t2 = make_tree_pages(2_000, turn2_depth / 32);
            let snap_t2 = make_snap(turn2_depth);
            cache
                .inner
                .insert(&hot_ns, &conv_t2, &pages_t2, Some(snap_t2.clone()))
                .expect("insert turn 2");
            cache.record_tracked_entry(false, &conv_t2, 200, InklingPrefixEntryKind::Ordinary);
            // Hot-resident write is coalesced because +256 < 16384 stride.
            cache.persist_checkpoint_to_cold(&cold_ns, &conv_t2, &pages_t2, &snap_t2, true, 200);
            assert!(
                !cache
                    .cold
                    .as_ref()
                    .unwrap()
                    .tier
                    .contains_record(&cold_ns, turn2_depth),
                "turn 2 is initially hot-only before model unload"
            );

            // Unload model -> shutdown_cold MUST spill turn 2 to SSD!
            cache.shutdown_cold();
        }

        // Session 2 (fresh wake with empty hot RAM): turn 2 MUST be on SSD!
        {
            let mut reopened = InklingPrefixCache::new(&cfg).with_model_facts(
                1024,
                metal::kv_pool::KvFormat::Int8,
                "inkling2/4/2".to_string(),
                "w1".to_string(),
            );
            reopened.open_cold(&cfg, false).expect("reopen cold tier");
            let cold_ns = reopened.cold_namespace(false, &conv_t2);
            assert!(
                reopened
                    .cold
                    .as_ref()
                    .unwrap()
                    .tier
                    .contains_record(&cold_ns, turn2_depth),
                "shutdown_cold must spill incremental hot leaf ({turn2_depth} tokens) to SSD so model wake avoids re-prefill"
            );
            reopened.shutdown_cold();
        }
        let _ = std::fs::remove_dir_all(&cold_dir);
    }
}

/// UTF-8 and stop-string holdback filter matching [`crate::qwen3_5_resident`]'s streaming contract.
struct StreamTextFilter {
    pending: Vec<u8>,
    stop_strings: Vec<String>,
}

impl StreamTextFilter {
    fn new(stop_strings: Vec<String>) -> Self {
        Self {
            pending: Vec::new(),
            stop_strings,
        }
    }

    fn push_all(&mut self, bytes: &[u8]) {
        self.pending.extend_from_slice(bytes);
    }

    fn take_stopped(&mut self) -> Option<String> {
        if self.stop_strings.is_empty() {
            return None;
        }
        let complete = complete_utf8_prefix(&self.pending);
        if complete == 0 {
            return None;
        }
        let text = std::str::from_utf8(&self.pending[..complete]).ok()?;
        let (at, stop) = earliest_stop_match(text, &self.stop_strings)?;
        self.pending.drain(at..);
        Some(stop.to_string())
    }

    fn take_ready(&mut self) -> Option<String> {
        if self.pending.is_empty() {
            return None;
        }
        let complete = complete_utf8_prefix(&self.pending);
        if complete == 0 {
            return None;
        }
        let text = String::from_utf8_lossy(&self.pending[..complete]).into_owned();
        self.pending.drain(..complete);

        let mut hold = text.len();
        for stop in &self.stop_strings {
            if stop.is_empty() {
                continue;
            }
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

    fn take_tail(&mut self) -> Option<String> {
        let complete = complete_utf8_prefix(&self.pending);
        if complete == 0 {
            return None;
        }
        let text = String::from_utf8_lossy(&self.pending[..complete]).into_owned();
        self.pending.drain(..complete);
        if text.is_empty() {
            None
        } else {
            Some(text)
        }
    }
}

fn complete_utf8_prefix(bytes: &[u8]) -> usize {
    match std::str::from_utf8(bytes) {
        Ok(_) => bytes.len(),
        Err(err) => {
            if err.error_len().is_some() {
                bytes.len()
            } else {
                err.valid_up_to()
            }
        }
    }
}

fn earliest_stop_match<'a>(text: &str, stops: &'a [String]) -> Option<(usize, &'a str)> {
    let mut best: Option<(usize, &'a str)> = None;
    for stop in stops {
        if stop.is_empty() {
            continue;
        }
        if let Some(at) = text.find(stop.as_str()) {
            match best {
                None => best = Some((at, stop.as_str())),
                Some((best_at, _)) if at < best_at => best = Some((at, stop.as_str())),
                _ => {}
            }
        }
    }
    best
}

struct PreparedVisualSpan {
    key: VisualPrefixSpan,
    image: Arc<PreparedInklingImage>,
}

struct ResolvedVisualSpan {
    key: VisualPrefixSpan,
    features: Option<Arc<Buffer>>,
}

struct TokenizedPrompt {
    tokens: Vec<u32>,
    is_chat: bool,
    visual_spans: Vec<PreparedVisualSpan>,
}

struct PrefillTask {
    job: Job,
    session: Inkling2GpuSession,
    sampler: Sampler,
    spec_lane: Option<InklingSpecLane>,
    prompt_tokens: Vec<u32>,
    visual_spans: Vec<ResolvedVisualSpan>,
    is_chat: bool,
    cached_tokens: usize,
    cache_creation_tokens: usize,
    checkpoints: Vec<usize>,
    ckpt_idx: usize,
    cursor: usize,
    prefill_end: usize,
    submission_order: u64,
    overtaken: u32,
    lookup_index: crate::scheduler_policy::AsyncLookupIndex,
}

struct PendingPrefillCheckpoints {
    visual_keys: Vec<VisualPrefixSpan>,
    entries: Vec<(usize, Inkling2ShortConvCheckpoint)>,
    full_committed: u64,
    with_drafter: bool,
    decode_hold: usize,
}

struct PendingPrefillSpecCommit {
    slot_offset: usize,
    chunk_start: usize,
    chunk_len: usize,
    extra_slot_offset: usize,
    extra_rows: usize,
}

struct PendingTreeCompaction {
    snapshot: inkling2::Inkling2GpuSnapshot,
    accepted_rows: Vec<usize>,
    capture_row_offset: usize,
}

struct ActiveRun {
    job: Job,
    session: Inkling2GpuSession,
    sampler: Sampler,
    spec_lane: Option<InklingSpecLane>,
    pending_prefill_spec: Option<PendingPrefillSpecCommit>,
    pending_checkpoints: Option<PendingPrefillCheckpoints>,
    pending_tree_compaction: Option<PendingTreeCompaction>,
    prompt_len: usize,
    cached_tokens: usize,
    cache_creation_tokens: usize,
    max_tokens: Option<usize>,
    chat_adapter: Option<InklingStreamAdapter>,
    text_filter: StreamTextFilter,
    all_tokens: Vec<u32>,
    lookup_index: crate::scheduler_policy::AsyncLookupIndex,
    generated: Vec<u32>,
    anchor: u32,
    queued: VecDeque<u32>,
    thinking_budget: Option<ThinkingBudgetState>,
    ignore_eos: bool,
    ema_accept_succ: f32,
    ema_accept_trials: f32,
    spec_stats: crate::scheduler_policy::SpecRunStats,
}

impl ActiveRun {
    fn accept_prob(&self) -> f32 {
        (self.ema_accept_succ / self.ema_accept_trials.max(1.0e-3)).clamp(0.15, 0.96)
    }

    fn observe_accept_rate(&mut self, accepted_drafts: usize, max_depth: usize) {
        let depth = max_depth.max(accepted_drafts);
        let censored = depth > 0 && accepted_drafts >= depth;
        let trials = accepted_drafts + usize::from(!censored);
        if trials == 0 {
            return;
        }
        self.ema_accept_succ = 0.80 * self.ema_accept_succ + (accepted_drafts as f32);
        self.ema_accept_trials = 0.80 * self.ema_accept_trials + (trials as f32);
    }

    fn logical_seq_len(&self) -> usize {
        match &self.pending_tree_compaction {
            Some(p) => p.snapshot.seq_len() + p.accepted_rows.len(),
            None => self.session.seq_len(),
        }
    }

    fn should_flush_checkpoints_early(&self, speculator: &Option<InklingSpeculator>) -> bool {
        let Some(p) = &self.pending_checkpoints else {
            return false;
        };
        if self.generated.len().saturating_add(16) >= p.decode_hold {
            return true;
        }
        if p.with_drafter {
            if let (Some(spec), Some(lane)) = (speculator.as_ref(), self.spec_lane.as_ref()) {
                if lane.synced_len().saturating_add(32) >= spec.drafter.geometry().sliding_window {
                    return true;
                }
            }
        }
        false
    }
}

enum AdmitOutcome {
    Settled,
    Prefilling(Box<PrefillTask>),
    Active(Box<ActiveRun>),
}

/// Empty EOS set used when a request sets `ignore_eos = true`.
static EMPTY_EOS: BTreeSet<u32> = BTreeSet::new();

struct CachedRenderedTokens {
    rendered: String,
    tokens: Vec<u32>,
    end_message_boundaries: Vec<(usize, usize)>,
}

struct RenderedPromptTokenCache {
    entries: VecDeque<CachedRenderedTokens>,
    capacity: usize,
}

fn collect_end_message_boundaries(
    rendered: &str,
    tokens: &[u32],
    end_message_id: Option<u32>,
) -> Option<Vec<(usize, usize)>> {
    let end_id = end_message_id?;
    let tok_str = inkling2::chat::TOK_END_MESSAGE;
    let byte_ends: Vec<usize> = rendered
        .match_indices(tok_str)
        .map(|(pos, _)| pos + tok_str.len())
        .collect();
    let tok_ends: Vec<usize> = tokens
        .iter()
        .enumerate()
        .filter_map(|(idx, &tok)| (tok == end_id).then_some(idx + 1))
        .collect();
    if byte_ends.len() != tok_ends.len() {
        return None;
    }
    Some(byte_ends.into_iter().zip(tok_ends).collect())
}

impl RenderedPromptTokenCache {
    fn new(capacity: usize) -> Self {
        Self {
            entries: VecDeque::with_capacity(capacity),
            capacity,
        }
    }

    fn insert_front(&mut self, item: CachedRenderedTokens) {
        if self.capacity == 0 || item.tokens.is_empty() {
            return;
        }
        if self.entries.len() >= self.capacity {
            self.entries.pop_back();
        }
        self.entries.push_front(item);
    }

    fn encode_rendered(
        &mut self,
        tokenizer: &Tokenizer,
        end_message_id: Option<u32>,
        rendered: &str,
    ) -> Result<Vec<u32>, GenerationError> {
        let mut exact_hit: Option<usize> = None;
        let mut best_prefix: Option<(usize, usize, usize)> = None;
        for (idx, entry) in self.entries.iter().enumerate() {
            let common_bytes = entry
                .rendered
                .as_bytes()
                .iter()
                .zip(rendered.as_bytes())
                .take_while(|(a, b)| a == b)
                .count();
            if common_bytes == rendered.len() && entry.rendered.len() == rendered.len() {
                exact_hit = Some(idx);
                break;
            }
            let pos = entry
                .end_message_boundaries
                .partition_point(|&(b, _)| b <= common_bytes);
            if pos > 0 {
                let (byte_end, tok_end) = entry.end_message_boundaries[pos - 1];
                if byte_end > 0 && best_prefix.is_none_or(|(_, best_b, _)| byte_end > best_b) {
                    best_prefix = Some((idx, byte_end, tok_end));
                }
            }
        }

        if let Some(idx) = exact_hit {
            if idx > 0 {
                if let Some(hit) = self.entries.remove(idx) {
                    self.entries.push_front(hit);
                }
            }
            return Ok(self.entries[0].tokens.clone());
        }

        if let Some((idx, byte_end, tok_end)) = best_prefix {
            let suffix_str = &rendered[byte_end..];
            let suffix_tokens = if suffix_str.is_empty() {
                Vec::new()
            } else {
                tokenizer
                    .encode(suffix_str)
                    .map_err(|e| GenerationError::Tokenizer(e.to_string()))?
            };
            if let Some(rel_bounds) =
                collect_end_message_boundaries(suffix_str, &suffix_tokens, end_message_id)
            {
                let mut tokens = Vec::with_capacity(tok_end + suffix_tokens.len());
                tokens.extend_from_slice(&self.entries[idx].tokens[..tok_end]);
                tokens.extend_from_slice(&suffix_tokens);
                let keep_count = self.entries[idx]
                    .end_message_boundaries
                    .partition_point(|&(b, _)| b <= byte_end);
                let mut boundaries = Vec::with_capacity(keep_count + rel_bounds.len());
                boundaries
                    .extend_from_slice(&self.entries[idx].end_message_boundaries[..keep_count]);
                for (rb, rt) in rel_bounds {
                    boundaries.push((byte_end + rb, tok_end + rt));
                }
                self.insert_front(CachedRenderedTokens {
                    rendered: rendered.to_owned(),
                    tokens: tokens.clone(),
                    end_message_boundaries: boundaries,
                });
                return Ok(tokens);
            }
        }

        let tokens = tokenizer
            .encode(rendered)
            .map_err(|e| GenerationError::Tokenizer(e.to_string()))?;
        let end_message_boundaries =
            collect_end_message_boundaries(rendered, &tokens, end_message_id).unwrap_or_default();
        self.insert_front(CachedRenderedTokens {
            rendered: rendered.to_owned(),
            tokens: tokens.clone(),
            end_message_boundaries,
        });
        Ok(tokens)
    }
}

fn task_prefill_chunk_budget(
    tracker: &crate::scheduler_policy::PrefillLatencyTracker,
    uncontended: bool,
    critical_pressure: bool,
    cursor_kv_tokens: usize,
) -> (usize, bool) {
    if uncontended {
        return (PREFILL_COLD_BLOCK_ROWS, true);
    }
    if critical_pressure {
        return (PREFILL_BLOCK_ROWS, false);
    }
    let block_cap = tracker.contended_chunk_rows(
        crate::scheduler_policy::MAX_CONTENDED_CHUNK_ROWS,
        cursor_kv_tokens,
        1,
        PREFILL_COLD_BLOCK_ROWS,
    );
    (block_cap, false)
}

fn should_observe_prefill_ewma(rows: usize, kv_tokens: usize) -> bool {
    kv_tokens < crate::scheduler_policy::SHORT_KV_MAX_TOKENS
        || rows >= MIN_LONG_KV_EWMA_OBSERVATION_ROWS
}

/// Runnable prefill task summary for SRPT scheduling with bounded overtake aging.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SrptPrefillCandidate {
    slot_index: usize,
    remaining_prefill_tokens: usize,
    submission_order: u64,
    overtaken: u32,
    is_visual_leader: bool,
}

/// Order runnable prefill tasks so:
/// 1. Visual checkpoint leaders blocking same-image peers go first (oldest first).
/// 2. Overdue tasks (`overtaken >= max_overtakes`) go ahead of non-overdue tasks,
///    oldest `submission_order` first.
/// 3. Non-overdue tasks run by smallest `remaining_prefill_tokens` (SRPT),
///    breaking ties by oldest `submission_order`.
fn prefill_leads_before(
    a: &SrptPrefillCandidate,
    b: &SrptPrefillCandidate,
    max_overtakes: u32,
) -> bool {
    if a.is_visual_leader != b.is_visual_leader {
        return a.is_visual_leader;
    }
    if a.is_visual_leader && b.is_visual_leader {
        return a.submission_order < b.submission_order;
    }
    let a_overdue = a.overtaken >= max_overtakes;
    let b_overdue = b.overtaken >= max_overtakes;
    if a_overdue != b_overdue {
        return a_overdue;
    }
    if !a_overdue && a.remaining_prefill_tokens != b.remaining_prefill_tokens {
        return a.remaining_prefill_tokens < b.remaining_prefill_tokens;
    }
    a.submission_order < b.submission_order
}

/// Select the leading prefill slot under [`prefill_leads_before`].
fn select_srpt_prefill_slot(
    candidates: &[SrptPrefillCandidate],
    max_overtakes: u32,
) -> Option<usize> {
    let mut best = candidates.first()?;
    for cand in candidates.iter().skip(1) {
        if prefill_leads_before(cand, best, max_overtakes) {
            best = cand;
        }
    }
    Some(best.slot_index)
}

/// Increment `overtaken` (capped at `max_overtakes`) for every waiting prefill
/// submitted strictly earlier than `youngest_served_order`.
fn record_prefill_overtakes(
    waiting: &mut VecDeque<PrefillTask>,
    youngest_served_order: u64,
    max_overtakes: u32,
) {
    for task in waiting.iter_mut() {
        if task.submission_order < youngest_served_order && task.overtaken < max_overtakes {
            task.overtaken += 1;
        }
    }
}

pub(crate) struct InklingResident {
    tokenizer: Tokenizer,
    specials: InklingSpecialTokenIds,
    model: Inkling2Model,
    free_sessions: Vec<Inkling2GpuSession>,
    free_samplers: Vec<Sampler>,
    free_spec_lanes: Vec<InklingSpecLane>,
    speculator: Option<InklingSpeculator>,
    spec_max_lanes: usize,
    prefix_cache: Option<InklingPrefixCache>,
    expert_hotset: Option<ExpertHotsetTracker>,
    planned_uma_bytes: u64,
    rendered_token_cache: RefCell<RenderedPromptTokenCache>,
    prepared_image_cache: RefCell<InklingPreparedImageCache>,
    visual_feature_cache: InklingVisualFeatureCache,
    memory_guard: MemoryGuard,
    eos: BTreeSet<u32>,
    mask_eos_on_ignore_eos: bool,
    thinking_boundary: Option<ThinkingBoundary>,
    startup_overrides: SamplingOverrides,
    model_sampling: SamplingOverrides,
    async_decode: AsyncDecodeMode,
    info: EngineInfo,
    prefill_latency: crate::scheduler_policy::PrefillLatencyTracker,
    time_debt: crate::scheduler_policy::TimeDebtController,
    next_prefill_order: u64,
    #[cfg(test)]
    decode_forward_count: usize,
    #[cfg(test)]
    spec_1sync_steps: usize,
    #[cfg(test)]
    disable_1sync_for_test: bool,
    #[cfg(all(test, feature = "device-tests"))]
    speculative_batch_steps: usize,
}

#[cfg(test)]
pub(crate) fn load_inkling_with_pressure(
    directory: &Path,
    config: &EngineConfig,
    pressure: Arc<dyn MemoryPressureSource>,
) -> Result<Box<dyn Resident>, EngineError> {
    load_inkling_with_pressure_and_options(
        directory,
        config,
        pressure,
        EngineOpenOptions::default(),
    )
}

pub(crate) fn load_inkling_with_pressure_and_options(
    directory: &Path,
    config: &EngineConfig,
    pressure: Arc<dyn MemoryPressureSource>,
    options: EngineOpenOptions,
) -> Result<Box<dyn Resident>, EngineError> {
    let resident = load_inkling_resident_with_options(directory, config, pressure, options)?;
    Ok(Box::new(resident))
}

#[cfg(test)]
pub(crate) fn load_inkling_resident(
    directory: &Path,
    config: &EngineConfig,
    pressure: Arc<dyn MemoryPressureSource>,
) -> Result<InklingResident, EngineError> {
    load_inkling_resident_with_options(directory, config, pressure, EngineOpenOptions::default())
}

pub(crate) fn load_inkling_resident_with_options(
    directory: &Path,
    config: &EngineConfig,
    pressure: Arc<dyn MemoryPressureSource>,
    options: EngineOpenOptions,
) -> Result<InklingResident, EngineError> {
    let tokenizer_doc = std::fs::read_to_string(directory.join(TOKENIZER_FILE)).map_err(|err| {
        EngineError::Model(format!(
            "cannot read {}: {err}",
            directory.join(TOKENIZER_FILE).display()
        ))
    })?;
    let tokenizer = Tokenizer::from_json(&tokenizer_doc)
        .map_err(|err| EngineError::Model(format!("{TOKENIZER_FILE}: {err}")))?;
    let specials = InklingSpecialTokenIds::from_lookup(|tok| tokenizer.id_of(tok));
    let thinking_boundary = ThinkingBoundary::from_inkling2(
        specials.content_thinking,
        specials.end_message,
        specials.message_model,
        specials.content_text,
    );

    let inkling_cfg = Inkling2Config::from_path(&directory.join(CONFIG_FILE))
        .map_err(|err| EngineError::Model(format!("{CONFIG_FILE}: {err}")))?;
    let vocab_eff = inkling_cfg.text.effective_vocab_size();

    config
        .overrides
        .validate_banned("EngineConfig.overrides", vocab_eff)
        .map_err(|err| EngineError::InvalidConfig(err.to_string()))?;

    let defaults =
        GenerationDefaults::read(directory).map_err(|err| EngineError::Model(err.to_string()))?;
    let gen_stops = GenerationDefaults::eos_ids(directory)
        .map_err(|err| EngineError::Model(err.to_string()))?;
    let mut eos = gen_stops.0;
    eos.extend(inkling_cfg.stop_ids());
    if let Some(end_id) = specials.end_sampling {
        eos.insert(end_id);
    }

    let model_sampling = if config.ignore_model_generation_config {
        SamplingOverrides::default()
    } else {
        SamplingOverrides {
            temperature: defaults.temperature,
            top_k: defaults.top_k,
            top_p: defaults.top_p,
            min_p: defaults.min_p,
            repetition_penalty: defaults.repetition_penalty,
            presence_penalty: defaults.presence_penalty,
            frequency_penalty: defaults.frequency_penalty,
            banned_tokens: None,
            suffix_repetition_length: None,
            do_sample: defaults.do_sample,
        }
    };

    let page_size = config
        .prefix_cache
        .as_ref()
        .map_or(metal::kv_pool::DEFAULT_KV_PAGE_SIZE, |c| c.page_size.max(1));
    let hot_bytes_capped = config.prefix_cache.as_ref().map_or(0u64, |c| {
        c.hot_bytes.min(MAX_INKLING_PREFIX_CACHE_BYTES as u64)
    });
    let mut kv_cfg = Inkling2KvConfig {
        kv_format: config.kv_format,
        page_size,
        context_limit: config.context,
        max_concurrency: config.max_concurrency,
        global_pages: None,
        local_pages: None,
        prefix_hot_bytes: hot_bytes_capped,
    };
    if let Some(pool_bytes) = config.kv_pool_bytes {
        let schedule = inkling_cfg
            .loop_schedule()
            .map_err(|e| EngineError::Model(e.to_string()))?;
        let total_visits = schedule
            .total_virtual_layers()
            .map_err(|e| EngineError::Model(e.to_string()))?;
        let global_v = (0..total_visits)
            .filter(|&v| {
                schedule
                    .physical_layer(v)
                    .map(|p| !inkling_cfg.text.is_local_layer(p))
                    .unwrap_or(false)
            })
            .count();
        let local_v = total_visits.saturating_sub(global_v);
        let g_slot = metal::kv_pool::KvPoolLayout::new(
            config.kv_format,
            global_v.max(1),
            page_size,
            inkling_cfg.text.num_key_value_heads,
            inkling_cfg.text.head_dim,
        )
        .map_err(|e| EngineError::Device(e.to_string()))?
        .slot_bytes();
        let l_slot = metal::kv_pool::KvPoolLayout::new(
            config.kv_format,
            local_v.max(1),
            page_size,
            inkling_cfg.text.num_key_value_heads,
            inkling_cfg.text.head_dim,
        )
        .map_err(|e| EngineError::Device(e.to_string()))?
        .slot_bytes();
        let total_v = (global_v + local_v).max(1) as u64;
        let g_budget = pool_bytes.saturating_mul(global_v as u64) / total_v;
        let l_budget = pool_bytes.saturating_sub(g_budget);
        let min_ctx_pages = config.context.div_ceil(page_size).max(1);
        let min_win_pages = inkling_cfg
            .text
            .sliding_window_size
            .min(config.context)
            .div_ceil(page_size)
            .saturating_add(2);
        kv_cfg.global_pages = Some(if global_v == 0 {
            1
        } else {
            (g_budget as usize / g_slot.max(1)).max(min_ctx_pages)
        });
        kv_cfg.local_pages = Some(if local_v == 0 {
            1
        } else {
            (l_budget as usize / l_slot.max(1)).max(min_win_pages)
        });
    }

    let mut preopened_drafter: Option<Drafter> = None;
    let mut drafter_reserve_bytes = 0usize;
    let mut skip_speculator = false;
    if let Some(scfg) = config
        .speculative
        .as_ref()
        .filter(|s| s.enablement != Enablement::Disabled)
    {
        match Drafter::open(&scfg.drafter)
            .and_then(|d| d.planned_resident_bytes().map(|bytes| (d, bytes)))
        {
            Ok((drafter, bytes)) => {
                drafter_reserve_bytes = bytes;
                preopened_drafter = Some(drafter);
            }
            Err(err) if scfg.fail_open => {
                metal::log_warn!(
                    metal::log::LogDomain::Speculative,
                    model = inkling2::MODEL_TYPE,
                    "drafter skipped ({}): {err}",
                    scfg.drafter.display()
                );
                skip_speculator = true;
            }
            Err(err) => return Err(EngineError::Model(err.to_string())),
        }
    }
    let model_key = format!(
        "inkling2/{}/{}",
        inkling_cfg.text.num_hidden_layers, inkling_cfg.text.loop_config.num_passes
    );
    let (pre_weight_identity, startup_hotset) = if !matches!(
        options.expert_residency,
        ExpertResidencyPolicy::ForceResident
    ) {
        if let Some(pcfg) = config.prefix_cache.as_ref() {
            if let Some(base_root) = pcfg.cold_dir.as_deref() {
                match Inkling2Weights::open(directory).and_then(|w| w.weight_identity()) {
                    Ok(id) => {
                        let layout_tag = format!(
                            "global-local-{}-w{}-p{}",
                            config.kv_format.as_str(),
                            inkling_cfg.text.sliding_window_size,
                            pcfg.page_size
                        );
                        let instance_ns =
                            Namespace::new(&model_key, &id, &layout_tag).with_salt(&pcfg.salt);
                        let scoped_root =
                            base_root.join(NamespaceDigest::of(&instance_ns).as_hex());
                        let profile = load_startup_hotset_profile(
                            options.expert_residency,
                            Some(base_root),
                            std::slice::from_ref(&scoped_root),
                            &id,
                            inkling_cfg.text.num_hidden_layers,
                            inkling_cfg.text.n_routed_experts,
                            inkling_cfg.text.num_experts_per_tok,
                        );
                        (Some(id), profile)
                    }
                    Err(err) => {
                        metal::log_warn!(
                            metal::log::LogDomain::Metal,
                            model = inkling2::MODEL_TYPE,
                            "startup expert-hotset identity probe failed ({err}); continuing cold"
                        );
                        (None, None)
                    }
                }
            } else {
                (None, None)
            }
        } else {
            (None, None)
        }
    } else {
        (None, None)
    };

    let extra_kernels = inkling_device_kernels();
    let (mut model, weight_identity) = Inkling2Model::open_with_options(
        directory,
        Inkling2OpenOptions::new()
            .with_kv_config(kv_cfg)
            .with_extra_kernels(&extra_kernels)
            .with_compute_identity(config.prefix_cache.is_some() && pre_weight_identity.is_none())
            .with_residency_policy(options.expert_residency)
            .with_auto_expert_pool_cap_bytes(options.auto_expert_pool_cap_bytes)
            .with_hotset_profile(startup_hotset.as_ref())
            .with_extra_reserve_bytes(drafter_reserve_bytes),
    )
    .map_err(|err| match err {
        inkling2::ModelError::Gpu(g) => EngineError::Device(g.to_string()),
        other => EngineError::Model(other.to_string()),
    })?;
    model.set_activation_format(config.activation_format);

    let initial_session = model
        .new_session_with_spec_capacity(SCONV_TREE_SPEC_CAPACITY)
        .map_err(|err| EngineError::Device(err.to_string()))?;
    let initial_sampler = Sampler::new(model.device(), vocab_eff)
        .map_err(|err| EngineError::Device(err.to_string()))?;

    let speculator = if skip_speculator {
        None
    } else {
        match &config.speculative {
            Some(spec_cfg) => InklingSpeculator::open_and_attach(
                &mut model,
                spec_cfg,
                config.context,
                config.max_concurrency,
                preopened_drafter,
            )?,
            None => None,
        }
    };
    let mut free_spec_lanes = Vec::new();
    if let Some(spec) = &speculator {
        let lane = spec
            .new_lane(model.device())
            .map_err(|err| EngineError::Device(err.to_string()))?;
        free_spec_lanes.push(lane);
    }

    let spec_max_lanes = if speculator.is_some() {
        let probed_default =
            match model.device().probe_spec_roofline() {
                Ok(profile) => {
                    metal::log_debug!(
                    metal::log::LogDomain::Metal,
                    model = inkling2::MODEL_TYPE,
                    "roofline probe ({}): t8={:.1}us t16={:.1}us t32={:.1}us -> spec_max_lanes={}",
                    if profile.from_cache { "cached" } else { "measured" },
                    profile.t8_us,
                    profile.t16_us,
                    profile.t32_us,
                    profile.recommended_spec_max_lanes,
                );
                    profile.recommended_spec_max_lanes
                }
                Err(err) => {
                    let fallback = if model.device().supports_tensor_matmul() {
                        crate::speculative::DEFAULT_SPEC_MAX_LANES
                    } else {
                        2
                    };
                    metal::log_warn!(
                        metal::log::LogDomain::Metal,
                        model = inkling2::MODEL_TYPE,
                        "roofline probe skipped ({err}); falling back to spec_max_lanes={fallback}"
                    );
                    fallback
                }
            };
        crate::speculative::spec_max_lanes_with_default(probed_default)
    } else {
        crate::speculative::DEFAULT_SPEC_MAX_LANES
    };

    let weights_key = pre_weight_identity
        .or(weight_identity)
        .unwrap_or_else(|| "default".to_string());
    let prefix_cache = match &config.prefix_cache {
        Some(cfg) => {
            let mut cache = InklingPrefixCache::new(cfg)
                .with_model_facts(
                    inkling_cfg.text.sliding_window_size,
                    config.kv_format,
                    model_key,
                    weights_key.clone(),
                )
                .with_max_protected_branches(config.max_concurrency.max(2));
            cache.open_cold(cfg, options.cold_dir_optional)?;
            Some(cache)
        }
        None => None,
    };
    let cold_root = prefix_cache
        .as_ref()
        .and_then(|cache| cache.cold_root().map(Path::to_path_buf));
    let expert_hotset = init_hotset_tracker_and_prewarm(
        inkling2::MODEL_TYPE,
        model.is_expert_streamed(),
        options.expert_residency,
        cold_root.as_deref(),
        &weights_key,
        model
            .expert_hotset_geometry()
            .map(|(l, e)| (l, e, inkling_cfg.text.num_experts_per_tok)),
        startup_hotset.as_ref(),
        |profile| model.prewarm_expert_hotset(profile),
    );
    let planned_uma_bytes = (model.resident_weight_bytes() as u64)
        .saturating_add(drafter_reserve_bytes as u64)
        .saturating_add(hot_bytes_capped);
    let full_attn_layers = inkling_cfg
        .text
        .num_hidden_layers
        .saturating_sub(inkling_cfg.text.local_layer_ids.len());

    let info = EngineInfo {
        hidden_size: inkling_cfg.text.hidden_size,
        num_hidden_layers: inkling_cfg.text.num_hidden_layers,
        full_attention_layers: full_attn_layers,
        vocab_size: vocab_eff,
        context: config.context,
        max_context: inkling_cfg.text.model_max_length,
        queue_capacity: config.queue_capacity,
        max_concurrency: config.max_concurrency,
        sampling: SamplingResolution::resolve(
            &SamplingOverrides::default(),
            &config.overrides,
            &model_sampling,
        )
        .params,
        eos_token_ids: eos.iter().copied().collect(),
        device_name: model.device().name().to_string(),
    };

    if config.gpu_keepalive {
        model
            .device()
            .start_gpu_keepalive()
            .map_err(|err| EngineError::Device(err.to_string()))?;
    }

    let speculative_summary = if speculator.is_some() {
        let drafter = config
            .speculative
            .as_ref()
            .map(|s| crate::startup_log::drafter_label(&s.drafter))
            .unwrap_or_else(|| "unknown".to_string());
        crate::startup_log::SpeculativeSummary::Dflash2 {
            drafter,
            spec_max_lanes,
        }
    } else {
        let reason = match &config.speculative {
            None => "no drafter",
            Some(s) if s.enablement == Enablement::Disabled => "disabled",
            Some(_) => "drafter refused or skipped",
        };
        crate::startup_log::SpeculativeSummary::Off {
            reason: reason.to_string(),
        }
    };
    let prefix_cache_summary = match &config.prefix_cache {
        Some(prefix_cfg) => crate::startup_log::PrefixCacheSummary::On {
            page_size: prefix_cfg.page_size,
            hot_budget_bytes: hot_bytes_capped,
            cold_tier: prefix_cache
                .as_ref()
                .and_then(|cache| cache.cold_root().map(|p| p.display().to_string())),
        },
        None => crate::startup_log::PrefixCacheSummary::Off,
    };
    crate::startup_log::StartupEntryLog {
        device: crate::startup_log::DeviceSummary::from_device(model.device()),
        model: crate::startup_log::ModelSummary {
            model_type: MODEL_TYPE.to_string(),
            topology: crate::startup_log::ModelTopology::SparseMoe,
            context: config.context,
            concurrency: config.max_concurrency,
        },
        precision: crate::startup_log::PrecisionSummary {
            weight_format: crate::startup_log::detect_weight_format(directory),
            kv_format: config.kv_format.to_string(),
            activation_format: config.activation_format.to_string(),
        },
        prefill_acceleration: crate::startup_log::PrefillAccelerationSummary::gpu_non_dense(),
        experts: Some(
            crate::startup_log::ExpertResidencySummary::from_residency_plan(model.residency_plan()),
        ),
        ple: None,
        speculative: speculative_summary,
        prefix_cache: prefix_cache_summary,
    }
    .emit();

    Ok(InklingResident {
        tokenizer,
        specials,
        model,
        free_sessions: vec![initial_session],
        free_samplers: vec![initial_sampler],
        free_spec_lanes,
        speculator,
        spec_max_lanes,
        prefix_cache,
        expert_hotset,
        planned_uma_bytes,
        prepared_image_cache: RefCell::new(InklingPreparedImageCache::new(
            PREPARED_IMAGE_CACHE_BUDGET_BYTES,
        )),
        visual_feature_cache: InklingVisualFeatureCache::new(VISUAL_FEATURE_CACHE_BUDGET_BYTES),
        memory_guard: MemoryGuard::new(pressure),
        eos,
        mask_eos_on_ignore_eos: options.mask_eos_on_ignore_eos,
        thinking_boundary,
        startup_overrides: config.overrides.clone(),
        model_sampling,
        async_decode: AsyncDecodeMode::from_disable_flag(options.disable_async_schedule),
        info,
        prefill_latency: crate::scheduler_policy::PrefillLatencyTracker::new(
            SPARSE_MOE_CONTENDED_DECODE_GAP_MS,
        )
        .with_min_contended_rows(SPARSE_MOE_MIN_CONTENDED_ROWS),
        time_debt: crate::scheduler_policy::TimeDebtController::default(),
        next_prefill_order: 0,
        rendered_token_cache: RefCell::new(RenderedPromptTokenCache::new(
            RENDERED_TOKEN_CACHE_CAPACITY,
        )),
        #[cfg(test)]
        decode_forward_count: 0,
        #[cfg(test)]
        spec_1sync_steps: 0,
        #[cfg(test)]
        disable_1sync_for_test: false,
        #[cfg(all(test, feature = "device-tests"))]
        speculative_batch_steps: 0,
    })
}

fn to_sampler_params(p: SamplingParams) -> sampling::Params {
    let has_penalty =
        p.repetition_penalty != 1.0 || p.presence_penalty != 0.0 || p.frequency_penalty != 0.0;
    let suffix_repetition_length = if !cfg!(feature = "acceptance") && !has_penalty {
        0
    } else if p.suffix_repetition_length == SUFFIX_REPETITION_ALL {
        sampling::WHOLE_REQUEST
    } else {
        p.suffix_repetition_length
    };
    sampling::Params {
        temperature: p.temperature,
        top_k: p.top_k,
        top_p: p.top_p,
        min_p: p.min_p,
        repetition_penalty: p.repetition_penalty,
        presence_penalty: p.presence_penalty,
        frequency_penalty: p.frequency_penalty,
        suffix_repetition_length,
    }
}

fn map_gpu_error(err: GpuError) -> GenerationError {
    match err {
        GpuError::NoCandidates => GenerationError::NoCandidates,
        other => GenerationError::Device(other.to_string()),
    }
}

fn map_model_error(err: inkling2::ModelError) -> GenerationError {
    match err {
        inkling2::ModelError::Gpu(g) => map_gpu_error(g),
        inkling2::ModelError::TokenOutOfVocabulary { token, vocab_size } => invalid(format!(
            "prompt or draft token {token} is outside the vocabulary of {vocab_size}"
        )),
        other => GenerationError::Device(other.to_string()),
    }
}

fn convert_messages<'a>(
    messages: &'a [Message],
    has_vision: bool,
) -> Result<(Vec<ChatTurn>, Vec<&'a [u8]>), GenerationError> {
    let mut turns = Vec::with_capacity(messages.len());
    let mut raw_images: Vec<&'a [u8]> = Vec::new();
    for msg in messages {
        let role = match msg.role {
            Role::System => ChatRole::System,
            Role::User => ChatRole::User,
            Role::Assistant => ChatRole::Assistant,
            Role::Tool => ChatRole::Tool,
        };
        let parts = msg.content.parts();
        let has_any_visual = parts
            .iter()
            .any(|part| matches!(part, ContentPart::Visual(_)));
        let content = if !has_any_visual && parts.len() <= 1 {
            let text = parts
                .first()
                .map(|p| match p {
                    ContentPart::Text(t) => t.as_str().to_string(),
                    ContentPart::Visual(_) => unreachable!(),
                })
                .unwrap_or_default();
            ChatTurnContent::Text(text)
        } else {
            let mut items = Vec::with_capacity(parts.len());
            for p in parts {
                match p {
                    ContentPart::Text(t) => {
                        items.push(ChatContentPart::Text(t.as_str().to_string()));
                    }
                    ContentPart::Visual(visual) => {
                        if !has_vision {
                            return Err(GenerationError::Unsupported(
                                "this model has no vision configuration; visual inputs are not supported"
                                    .to_string(),
                            ));
                        }
                        if visual.kind != VisualKind::Image {
                            return Err(GenerationError::Unsupported(
                                "Inkling 2 supports image inputs only; frame sequences are not supported"
                                    .to_string(),
                            ));
                        }
                        if visual.frames.len() != 1 {
                            return Err(invalid(format!(
                                "image part must carry exactly 1 frame, found {}",
                                visual.frames.len()
                            )));
                        }
                        let bytes = match &visual.frames[0].source {
                            VisualSource::Inline(bytes) => bytes.as_slice(),
                            VisualSource::Reference(_) => {
                                return Err(invalid(
                                    "unresolved visual reference; inline image bytes are required",
                                ));
                            }
                        };
                        raw_images.push(bytes);
                        items.push(ChatContentPart::Image);
                    }
                }
            }
            ChatTurnContent::Parts(items)
        };

        let mut tool_calls = Vec::with_capacity(msg.tool_calls.len());
        for tc in &msg.tool_calls {
            let args = tc
                .arguments
                .as_object()
                .cloned()
                .ok_or_else(|| invalid("tool call arguments must be a JSON object"))?;
            tool_calls.push(ChatToolCall {
                id: Some(tc.id.clone()),
                name: tc.name.clone(),
                arguments: args,
            });
        }

        turns.push(ChatTurn {
            role,
            name: msg.name.clone(),
            tool_call_id: msg.tool_call_id.clone(),
            content,
            reasoning_content: msg.reasoning_content.clone(),
            tool_calls,
        });
    }
    Ok((turns, raw_images))
}

impl InklingResident {
    fn effective_eos(&self, ignore_eos: bool) -> &BTreeSet<u32> {
        if ignore_eos {
            &EMPTY_EOS
        } else {
            &self.eos
        }
    }

    fn prepare_raw_images(
        &self,
        raw_images: &[&[u8]],
    ) -> Result<Vec<Arc<PreparedInklingImage>>, GenerationError> {
        if raw_images.is_empty() {
            return Ok(Vec::new());
        }
        let vis_cfg = self.model.vision_config().ok_or_else(|| {
            GenerationError::Unsupported(
                "this model has no vision configuration; visual inputs are not supported"
                    .to_string(),
            )
        })?;

        let raw_digests: Vec<[u8; 32]> = raw_images.iter().map(|b| raw_image_digest(b)).collect();
        let mut results: Vec<Option<Arc<PreparedInklingImage>>> = vec![None; raw_images.len()];
        let mut misses: Vec<(usize, [u8; 32], &[u8])> = Vec::new();
        {
            let mut cache = self.prepared_image_cache.borrow_mut();
            for (idx, (&bytes, &digest)) in raw_images.iter().zip(raw_digests.iter()).enumerate() {
                if let Some(hit) = cache.get(&digest) {
                    results[idx] = Some(hit);
                } else {
                    misses.push((idx, digest, bytes));
                }
            }
        }

        let decode_one = |bytes: &[u8]| -> Result<Arc<PreparedInklingImage>, GenerationError> {
            let (width, height, rgb) = vision::decode::decode_to_rgb(bytes)
                .map_err(|e| invalid(format!("image decode failed: {e}")))?;
            let prepared =
                prepare_rgb_image(&rgb, width, height, vis_cfg, DEFAULT_MAX_MERGED_TOKENS)
                    .map_err(|e| invalid(format!("image preprocessing failed: {e}")))?;
            Ok(Arc::new(prepared))
        };

        type DecodedImageItem = (usize, [u8; 32], Arc<PreparedInklingImage>);
        let decoded: Vec<DecodedImageItem> = if misses.len() <= 1 || !self.async_decode.is_full() {
            let mut out = Vec::with_capacity(misses.len());
            for (idx, digest, bytes) in misses {
                out.push((idx, digest, decode_one(bytes)?));
            }
            out
        } else {
            // Decode and patchify multiple cold images concurrently across CPU cores.
            let mut joined: Vec<Result<DecodedImageItem, GenerationError>> =
                Vec::with_capacity(misses.len());
            std::thread::scope(|scope| {
                let handles: Vec<_> = misses
                    .into_iter()
                    .map(|(idx, digest, bytes)| {
                        scope.spawn(move || decode_one(bytes).map(|img| (idx, digest, img)))
                    })
                    .collect();
                for handle in handles {
                    match handle.join() {
                        Ok(res) => joined.push(res),
                        Err(_) => joined.push(Err(GenerationError::Device(
                            "image preprocessing worker panicked".to_string(),
                        ))),
                    }
                }
            });
            let mut out = Vec::with_capacity(joined.len());
            for item in joined {
                out.push(item?);
            }
            out
        };

        if !decoded.is_empty() {
            let mut cache = self.prepared_image_cache.borrow_mut();
            for (idx, digest, img) in decoded {
                cache.insert(digest, Arc::clone(&img));
                results[idx] = Some(img);
            }
        }

        Ok(results
            .into_iter()
            .map(|opt| opt.expect("every image slot populated"))
            .collect())
    }

    fn render_and_tokenize(
        &self,
        request: &GenerationRequest,
    ) -> Result<TokenizedPrompt, GenerationError> {
        if let Some(raw_prompt) = &request.prompt {
            let tokens = self
                .tokenizer
                .encode(raw_prompt)
                .map_err(|e| GenerationError::Tokenizer(e.to_string()))?;
            if tokens.is_empty() {
                return Err(invalid("the prompt tokenized to zero tokens"));
            }
            return Ok(TokenizedPrompt {
                tokens,
                is_chat: false,
                visual_spans: Vec::new(),
            });
        }

        let (turns, raw_images) = convert_messages(&request.messages, self.model.has_vision())?;
        let prepared_images = self.prepare_raw_images(&raw_images)?;
        let include_tools = request.tool_choice != Some(ToolChoice::None);
        let tools = if include_tools {
            request
                .tools
                .iter()
                .map(|t| ChatToolSpec {
                    tool_type: "function".to_string(),
                    name: t.name.clone(),
                    description: t.description.clone().unwrap_or_default(),
                    parameters: t
                        .parameters
                        .clone()
                        .unwrap_or_else(|| serde_json::json!({"type": "object"})),
                })
                .collect()
        } else {
            Vec::new()
        };
        let opts = ChatRenderOptions {
            tools,
            reasoning_effort: request.reasoning_effort.clone(),
            enable_thinking: request.enable_thinking,
        };
        let rendered = render_chat_prompt(&turns, &opts).map_err(|e| invalid(e.to_string()))?;
        let raw_tokens = self.rendered_token_cache.borrow_mut().encode_rendered(
            &self.tokenizer,
            self.specials.end_message,
            &rendered,
        )?;
        if raw_tokens.is_empty() {
            return Err(invalid("rendered chat prompt produced zero tokens"));
        }

        if prepared_images.is_empty() {
            return Ok(TokenizedPrompt {
                tokens: raw_tokens,
                is_chat: true,
                visual_spans: Vec::new(),
            });
        }

        let placeholder_id = self
            .model
            .config()
            .image_token_id
            .or(self.specials.image_placeholder)
            .ok_or_else(|| {
                GenerationError::Tokenizer(
                    "tokenizer is missing image placeholder token '<|unused_200054|>'".to_string(),
                )
            })?;
        let merged_counts: Vec<usize> = prepared_images
            .iter()
            .map(|img| img.grid.merged_tokens())
            .collect();
        let (tokens, spans) =
            expand_image_placeholder_tokens(&raw_tokens, placeholder_id, &merged_counts)
                .map_err(|e| invalid(e.to_string()))?;

        let visual_spans = spans
            .into_iter()
            .zip(prepared_images)
            .map(|((start, len), image)| PreparedVisualSpan {
                key: VisualPrefixSpan {
                    start,
                    len,
                    digest: image.digest,
                },
                image,
            })
            .collect();

        Ok(TokenizedPrompt {
            tokens,
            is_chat: true,
            visual_spans,
        })
    }

    fn planned_checkpoint_depths(&self, prompt_tokens: &[u32], restored: usize) -> Vec<usize> {
        let Some(cache) = &self.prefix_cache else {
            return Vec::new();
        };
        plan_inkling_checkpoint_depths(
            prompt_tokens,
            self.specials.end_message,
            restored,
            cache.page_size,
            MAX_INTERMEDIATE_CHECKPOINTS,
            FALLBACK_CHECKPOINT_STRIDE,
        )
    }

    fn pool_cap(&self) -> usize {
        self.info.max_concurrency.max(1)
    }

    fn checkout_session(&mut self) -> Result<Inkling2GpuSession, GenerationError> {
        if let Some(mut session) = self.free_sessions.pop() {
            session.reset();
            return Ok(session);
        }
        self.model
            .new_session_with_spec_capacity(SCONV_TREE_SPEC_CAPACITY)
            .map_err(map_model_error)
    }

    fn recycle_session(&mut self, mut session: Inkling2GpuSession) {
        if self.free_sessions.len() < self.pool_cap()
            && session.reset_and_shrink(&self.model).is_ok()
        {
            self.free_sessions.push(session);
        }
    }

    fn checkout_sampler(&mut self) -> Result<Sampler, GenerationError> {
        if let Some(sampler) = self.free_samplers.pop() {
            return Ok(sampler);
        }
        Sampler::new(self.model.device(), self.info.vocab_size).map_err(map_gpu_error)
    }

    fn recycle_sampler(&mut self, sampler: Sampler) {
        if self.free_samplers.len() < self.pool_cap() {
            self.free_samplers.push(sampler);
        }
    }

    fn checkout_spec_lane(&mut self) -> Result<Option<InklingSpecLane>, GenerationError> {
        let Some(spec) = &self.speculator else {
            return Ok(None);
        };
        if let Some(mut lane) = self.free_spec_lanes.pop() {
            lane.reset();
            return Ok(Some(lane));
        }
        spec.new_lane(self.model.device()).map(Some)
    }

    fn recycle_spec_lane(&mut self, lane: Option<InklingSpecLane>) {
        if let Some(mut l) = lane {
            l.reset();
            if self.free_spec_lanes.len() < self.pool_cap() {
                self.free_spec_lanes.push(l);
            }
        }
    }

    fn recycle_prefill_task(&mut self, task: PrefillTask) {
        self.recycle_session(task.session);
        self.recycle_sampler(task.sampler);
        self.recycle_spec_lane(task.spec_lane);
    }

    fn recycle_active_run(&mut self, mut run: ActiveRun) {
        run.pending_prefill_spec = None;
        run.pending_tree_compaction = None;
        if run.pending_checkpoints.take().is_some() {
            run.session.reclaim_expired_swa_pages();
        }
        self.recycle_session(run.session);
        self.recycle_sampler(run.sampler);
        self.recycle_spec_lane(run.spec_lane);
    }

    fn flush_run_pending_prefill_spec(
        model: &Inkling2Model,
        speculator: &Option<InklingSpeculator>,
        run: &mut ActiveRun,
    ) -> Result<(), GenerationError> {
        let Some(pspec) = run.pending_prefill_spec.take() else {
            return Ok(());
        };
        if let (Some(spec), Some(lane)) = (speculator.as_ref(), run.spec_lane.as_mut()) {
            let block_sz = spec.drafter.config().block_size;
            if pspec.extra_rows == 0
                || pspec.slot_offset.saturating_add(pspec.chunk_len) == pspec.extra_slot_offset
            {
                let total_rows = pspec.chunk_len.saturating_add(pspec.extra_rows);
                if total_rows <= block_sz {
                    lane.defer_commit(pspec.slot_offset, total_rows, pspec.chunk_start as u64);
                } else {
                    spec.commit_captured_for_lane(
                        model,
                        lane,
                        pspec.slot_offset,
                        total_rows,
                        pspec.chunk_start as u64,
                    )?;
                }
            } else {
                if pspec.chunk_len > 0 {
                    spec.commit_captured_for_lane(
                        model,
                        lane,
                        pspec.slot_offset,
                        pspec.chunk_len,
                        pspec.chunk_start as u64,
                    )?;
                }
                let extra_base = pspec.chunk_start.saturating_add(pspec.chunk_len) as u64;
                if pspec.extra_rows <= block_sz {
                    lane.defer_commit(pspec.extra_slot_offset, pspec.extra_rows, extra_base);
                } else {
                    spec.commit_captured_for_lane(
                        model,
                        lane,
                        pspec.extra_slot_offset,
                        pspec.extra_rows,
                        extra_base,
                    )?;
                }
            }
        }
        Ok(())
    }

    fn flush_run_pending_checkpoints(
        prefix_cache: &mut Option<InklingPrefixCache>,
        speculator: &Option<InklingSpeculator>,
        run: &mut ActiveRun,
        allow_cold_persist: bool,
    ) {
        let Some(pending) = run.pending_checkpoints.take() else {
            return;
        };
        let prompt_tokens = &run.all_tokens[..run.prompt_len];
        let last_idx = pending.entries.len().saturating_sub(1);
        let cold_mode_for = |idx: usize| -> ColdPersistMode {
            if idx != last_idx {
                ColdPersistMode::Skip
            } else if allow_cold_persist {
                ColdPersistMode::Immediate
            } else {
                ColdPersistMode::Defer
            }
        };
        if pending.with_drafter {
            if let (Some(spec), Some(lane), Some(cache)) = (
                speculator.as_ref(),
                run.spec_lane.as_mut(),
                prefix_cache.as_mut(),
            ) {
                let saved_committed = lane.context.committed.max(pending.full_committed);
                let geom = spec.drafter.geometry();
                for (idx, (d, sconv)) in pending.entries.iter().enumerate() {
                    lane.context.committed = *d as u64;
                    if let Ok(dsnap) = lane.context.snapshot(&geom) {
                        cache.insert_checkpoint(
                            prompt_tokens,
                            &pending.visual_keys,
                            *d,
                            &run.session,
                            sconv,
                            Some(&dsnap),
                            true,
                            cold_mode_for(idx),
                        );
                    }
                }
                lane.context.committed = saved_committed;
            }
        } else if let Some(cache) = prefix_cache.as_mut() {
            for (idx, (d, sconv)) in pending.entries.iter().enumerate() {
                cache.insert_checkpoint(
                    prompt_tokens,
                    &pending.visual_keys,
                    *d,
                    &run.session,
                    sconv,
                    None,
                    false,
                    cold_mode_for(idx),
                );
            }
        }
        run.session.reclaim_expired_swa_pages();
    }

    fn promote_prefill_task(&self, task: PrefillTask) -> ActiveRun {
        let prompt_len = task.prompt_tokens.len();
        let max_tokens = task.job.request.max_tokens.map(|m| m as usize);
        let ignore_eos = task.job.request.ignore_eos;
        let starts_in_thinking = task.job.request.enable_thinking != Some(false);
        let chat_adapter = task
            .is_chat
            .then(|| InklingStreamAdapter::new(self.specials, starts_in_thinking));
        let text_filter = StreamTextFilter::new(task.job.request.stop.clone().unwrap_or_default());
        let anchor = task.prompt_tokens[prompt_len - 1];
        let thinking_budget = self.thinking_boundary.as_ref().and_then(|boundary| {
            boundary.build_budget_state(
                task.is_chat,
                task.job.request.enable_thinking,
                task.job.request.thinking_budget,
                &task.prompt_tokens,
            )
        });
        let mut lookup_index = task.lookup_index;
        let _ = lookup_index.poll_ready();
        ActiveRun {
            job: task.job,
            session: task.session,
            sampler: task.sampler,
            spec_lane: task.spec_lane,
            pending_prefill_spec: None,
            pending_checkpoints: None,
            pending_tree_compaction: None,
            prompt_len,
            cached_tokens: task.cached_tokens,
            cache_creation_tokens: task.cache_creation_tokens,
            max_tokens,
            chat_adapter,
            text_filter,
            all_tokens: task.prompt_tokens,
            lookup_index,
            generated: Vec::new(),
            anchor,
            queued: VecDeque::new(),
            thinking_budget,
            ignore_eos,
            ema_accept_succ: 3.0,
            ema_accept_trials: 4.0,
            spec_stats: crate::scheduler_policy::SpecRunStats::default(),
        }
    }

    fn ensure_kv_pool_headroom(&mut self, needed_tokens: usize) {
        let page = self.model.page_size().max(1);
        let needed_global = needed_tokens.div_ceil(page).saturating_add(4);
        // Local SWA layers hold at most one sliding window plus the active prefill/verify
        // chunk and holdback; capping `needed_local` prevents a multi-thousand-token
        // global delta from demanding more pages than `local_kv_pool` physically owns
        // and flushing protected multi-branch prefix entries.
        let swa_window_tokens = self
            .prefix_cache
            .as_ref()
            .map_or(1024usize, |c| c.sliding_window);
        let max_local_tokens = swa_window_tokens.saturating_add(2048);
        let g_pool = self.model.global_kv_pool();
        let l_pool = self.model.local_kv_pool();
        let local_capacity = l_pool.free_pages().saturating_add(l_pool.used_pages());
        let needed_local = needed_tokens
            .min(max_local_tokens)
            .div_ceil(page)
            .saturating_add(4)
            .min(local_capacity.saturating_sub(1).max(1));
        if g_pool.free_pages() >= needed_global && l_pool.free_pages() >= needed_local {
            return;
        }
        let Some(cache) = &mut self.prefix_cache else {
            return;
        };
        cache.reclaim_for_pool_headroom(g_pool, l_pool, needed_global, needed_local);
    }

    fn prewarm_pending_images(&self, pending: &VecDeque<Job>, max_jobs: usize) {
        if !self.model.has_vision() || max_jobs < 2 {
            return;
        }
        let mut raw_images: Vec<&[u8]> = Vec::new();
        for job in pending.iter().take(max_jobs) {
            if job.is_cancelled() || job.request.prompt.is_some() {
                continue;
            }
            for msg in &job.request.messages {
                for part in msg.content.parts() {
                    if let ContentPart::Visual(visual) = part {
                        if visual.kind == VisualKind::Image && visual.frames.len() == 1 {
                            if let VisualSource::Inline(bytes) = &visual.frames[0].source {
                                raw_images.push(bytes.as_slice());
                            }
                        }
                    }
                }
            }
        }
        if raw_images.len() >= 2 {
            let _ = self.prepare_raw_images(&raw_images);
        }
    }

    fn admit_job(
        &mut self,
        job: Job,
        total_in_flight: usize,
        intake: &mut Option<&mut ContinuousIntake<'_>>,
    ) -> AdmitOutcome {
        let events = Arc::clone(&job.events);
        let forget = |intake: &mut Option<&mut ContinuousIntake<'_>>| {
            if let Some(i) = intake.as_deref_mut() {
                i.forget_job(&events);
            }
        };

        if let Err(err) = job.request.validate() {
            job.fail(err);
            forget(intake);
            return AdmitOutcome::Settled;
        }
        if job.is_cancelled() {
            job.finish(Outcome::new(FinishReason::Cancelled, 0, 0, None));
            forget(intake);
            return AdmitOutcome::Settled;
        }

        let vocab_eff = self.info.vocab_size;
        if let Err(err) = job
            .request
            .sampling
            .validate_banned("GenerationRequest.sampling", vocab_eff)
        {
            job.fail(err);
            forget(intake);
            return AdmitOutcome::Settled;
        }

        let tokenized = match self.render_and_tokenize(&job.request) {
            Ok(tok) => tok,
            Err(err) => {
                job.fail(err);
                forget(intake);
                return AdmitOutcome::Settled;
            }
        };
        let prompt_tokens = tokenized.tokens;
        let is_chat = tokenized.is_chat;
        let prepared_visuals = tokenized.visual_spans;
        let prompt_len = prompt_tokens.len();
        let context_limit = self.info.context;
        if prompt_len >= context_limit {
            job.fail(GenerationError::PromptTooLong {
                prompt_tokens: prompt_len,
                context: context_limit,
            });
            forget(intake);
            return AdmitOutcome::Settled;
        }
        let prefill_end = prompt_len - 1;
        for span in &prepared_visuals {
            if span.key.start.saturating_add(span.key.len) > prefill_end {
                job.fail(invalid(
                    "visual placeholder span must end before the final prompt token",
                ));
                forget(intake);
                return AdmitOutcome::Settled;
            }
        }
        job.mark_admitted();

        let mut session = match self.checkout_session() {
            Ok(s) => s,
            Err(err) => {
                job.fail(err);
                forget(intake);
                return AdmitOutcome::Settled;
            }
        };
        let mut sampler = match self.checkout_sampler() {
            Ok(s) => s,
            Err(err) => {
                self.recycle_session(session);
                job.fail(err);
                forget(intake);
                return AdmitOutcome::Settled;
            }
        };
        let skip_spec_for_prefill_only =
            self.prefix_cache.is_none() && job.request.max_tokens.is_some_and(|m| m <= 1);
        let mut spec_lane = if skip_spec_for_prefill_only {
            None
        } else {
            match self.checkout_spec_lane() {
                Ok(l) => l,
                Err(err) => {
                    self.recycle_session(session);
                    self.recycle_sampler(sampler);
                    job.fail(err);
                    forget(intake);
                    return AdmitOutcome::Settled;
                }
            }
        };

        let resolved = SamplingResolution::resolve(
            &job.request.sampling,
            &self.startup_overrides,
            &self.model_sampling,
        );
        let mut banned_set: BTreeSet<u32> = resolved.banned_tokens.into_iter().collect();
        if self.mask_eos_on_ignore_eos && job.request.ignore_eos {
            banned_set.extend(self.eos.iter().copied());
        }
        let seed = resolve_sampling_seed(job.request.seed);
        if let Err(err) = sampler.reset(to_sampler_params(resolved.params), &banned_set, seed) {
            self.recycle_session(session);
            self.recycle_sampler(sampler);
            self.recycle_spec_lane(spec_lane);
            job.fail(map_gpu_error(err));
            forget(intake);
            return AdmitOutcome::Settled;
        }
        if !sampler.can_batch_rows() {
            for &tok in &prompt_tokens {
                sampler.push_history(tok);
            }
        }

        let visual_keys: Vec<VisualPrefixSpan> = prepared_visuals.iter().map(|s| s.key).collect();
        let has_spec = self.speculator.is_some();
        let mut cached_tokens = 0usize;
        let restored = self.prefix_cache.as_mut().and_then(|cache| {
            cache.probe_longest_match(
                &prompt_tokens,
                &visual_keys,
                has_spec,
                self.model.global_kv_pool(),
                self.model.local_kv_pool(),
                true,
            )
        });
        if let Some(hit) = restored {
            if let Err(err) = session.restore_paged_prefix(
                &self.model,
                hit.depth,
                &hit.global_pages,
                hit.local_base_page,
                &hit.local_pages,
                &hit.shortconv,
            ) {
                self.recycle_session(session);
                self.recycle_sampler(sampler);
                self.recycle_spec_lane(spec_lane);
                job.fail(map_model_error(err));
                forget(intake);
                return AdmitOutcome::Settled;
            }
            if let (Some(spec), Some(lane)) = (&self.speculator, &mut spec_lane) {
                lane.pending_commit = None;
                if let Some(ds) = &hit.drafter {
                    let geom = spec.drafter.geometry();
                    if let Err(err) = lane.context.restore(ds, &geom) {
                        self.recycle_session(session);
                        self.recycle_sampler(sampler);
                        self.recycle_spec_lane(spec_lane);
                        job.fail(GenerationError::Device(err.to_string()));
                        forget(intake);
                        return AdmitOutcome::Settled;
                    }
                } else {
                    lane.reset();
                }
            }
            cached_tokens = hit.depth;
        }

        // Only encode visual spans that actually extend past `cached_tokens`
        // (zero ViT GPU work on Turn 2+ prefix-cache hits!).
        let mut resolved_visuals = Vec::with_capacity(prepared_visuals.len());
        for span in prepared_visuals {
            let needs_features = span.key.start.saturating_add(span.key.len) > cached_tokens;
            let features = if needs_features {
                if let Some(hit) = self.visual_feature_cache.get(&span.key.digest) {
                    Some(hit)
                } else {
                    match self.model.encode_image(&span.image) {
                        Ok(buf) => {
                            let shared = Arc::new(buf);
                            self.visual_feature_cache
                                .insert(span.key.digest, Arc::clone(&shared));
                            Some(shared)
                        }
                        Err(err) => {
                            self.recycle_session(session);
                            self.recycle_sampler(sampler);
                            self.recycle_spec_lane(spec_lane);
                            job.fail(map_model_error(err));
                            forget(intake);
                            return AdmitOutcome::Settled;
                        }
                    }
                }
            } else {
                None
            };
            resolved_visuals.push(ResolvedVisualSpan {
                key: span.key,
                features,
            });
        }

        let min_fanout_cached = self
            .prefix_cache
            .as_ref()
            .map_or(64, |c| c.page_size.saturating_mul(2));
        let allow_cache_writes = self.prefix_cache.is_some()
            && !(total_in_flight >= 4 && cached_tokens >= min_fanout_cached);
        let checkpoints = if allow_cache_writes {
            let mut depths = self.planned_checkpoint_depths(&prompt_tokens, cached_tokens);
            if !visual_keys.is_empty() {
                // Skip intermediate stride checkpoints strictly inside an indivisible image
                // placeholder span (`s.start < d < s.start + s.len`), where no valid prompt
                // can diverge.
                depths.retain(|&d| {
                    !visual_keys
                        .iter()
                        .any(|s| d > s.start && d < s.start.saturating_add(s.len))
                });
            }
            depths
        } else {
            Vec::new()
        };
        let lookup_window = self
            .speculator
            .as_ref()
            .map_or(0, |spec| spec.suffix_lookup_window);
        let lookup_index = crate::scheduler_policy::AsyncLookupIndex::new(
            &prompt_tokens,
            job.request.max_tokens.map(|m| m as usize),
            lookup_window,
        );
        self.next_prefill_order = self.next_prefill_order.saturating_add(1);
        let submission_order = self.next_prefill_order;
        let task = PrefillTask {
            job,
            session,
            sampler,
            spec_lane,
            prompt_tokens,
            visual_spans: resolved_visuals,
            is_chat,
            cached_tokens,
            cache_creation_tokens: 0,
            checkpoints,
            ckpt_idx: 0,
            cursor: cached_tokens,
            prefill_end,
            submission_order,
            overtaken: 0,
            lookup_index,
        };
        if task.cursor >= task.prefill_end {
            AdmitOutcome::Active(Box::new(self.promote_prefill_task(task)))
        } else {
            AdmitOutcome::Prefilling(Box::new(task))
        }
    }

    /// Re-probe [`InklingPrefixCache`] for a queued prefill task before scheduling its first
    /// chunk so concurrent Turn-2+ requests immediately inherit checkpoints published by an
    /// earlier request in the same burst (eliminating redundant serial prefills and letting
    /// remaining suffixes pack into a single batched `step_prefill_text_group` pass).
    fn try_advance_prefill_task_from_cache(&mut self, task: &mut PrefillTask) {
        if self.prefix_cache.is_none()
            || task.cursor != task.cached_tokens
            || task.cursor >= task.prefill_end
        {
            return;
        }
        let visual_keys: Vec<VisualPrefixSpan> = task.visual_spans.iter().map(|s| s.key).collect();
        let has_spec = self.speculator.is_some();
        let Some(hit) = self
            .prefix_cache
            .as_mut()
            .and_then(|cache| {
                cache.probe_longest_match(
                    &task.prompt_tokens,
                    &visual_keys,
                    has_spec,
                    self.model.global_kv_pool(),
                    self.model.local_kv_pool(),
                    false,
                )
            })
            .filter(|h| h.depth > task.cursor && h.depth <= task.prefill_end)
        else {
            return;
        };
        if task
            .session
            .restore_paged_prefix(
                &self.model,
                hit.depth,
                &hit.global_pages,
                hit.local_base_page,
                &hit.local_pages,
                &hit.shortconv,
            )
            .is_err()
        {
            return;
        }
        if let (Some(spec), Some(lane)) = (&self.speculator, &mut task.spec_lane) {
            lane.pending_commit = None;
            if let Some(ds) = &hit.drafter {
                let geom = spec.drafter.geometry();
                if lane.context.restore(ds, &geom).is_err() {
                    lane.reset();
                }
            } else {
                lane.reset();
            }
        }
        task.cached_tokens = hit.depth;
        task.cursor = hit.depth;
        while task.ckpt_idx < task.checkpoints.len() && task.checkpoints[task.ckpt_idx] <= hit.depth
        {
            task.ckpt_idx += 1;
        }
        for span in &mut task.visual_spans {
            if span.key.start.saturating_add(span.key.len) <= hit.depth {
                span.features = None;
            }
        }
    }

    fn next_prefill_plan(
        task: &PrefillTask,
        block_rows: usize,
        balanced: bool,
    ) -> (usize, bool, bool) {
        let prompt_len = task.prompt_tokens.len();
        let remaining_all = prompt_len.saturating_sub(task.cursor);
        let can_fuse_token0 = task.job.request.max_tokens != Some(0) && remaining_all <= block_rows;
        let chunk_end = if can_fuse_token0 {
            prompt_len
        } else {
            let chunk_rows = crate::scheduler_policy::plan_prefill_chunk_rows(
                task.cursor,
                task.prefill_end,
                None,
                None,
                block_rows,
                balanced,
            );
            (task.cursor + chunk_rows)
                .min(task.prefill_end)
                .max(task.cursor + 1)
        };
        let has_visual = task
            .visual_spans
            .iter()
            .any(|s| task.cursor < s.key.start + s.key.len && chunk_end > s.key.start);
        (chunk_end, can_fuse_token0, has_visual)
    }

    fn flush_active_pending_commits(
        prefix_cache: &mut Option<InklingPrefixCache>,
        speculator: &mut Option<InklingSpeculator>,
        model: &Inkling2Model,
        active: &mut [ActiveRun],
    ) -> Result<(), GenerationError> {
        for run in active.iter_mut() {
            if run.pending_prefill_spec.is_some() {
                Self::flush_run_pending_prefill_spec(model, speculator, run)?;
            }
            if run.should_flush_checkpoints_early(speculator) {
                Self::flush_run_pending_checkpoints(prefix_cache, speculator, run, false);
            }
        }
        let mut taken_ptcs: Vec<(usize, PendingTreeCompaction)> = Vec::new();
        for (i, run) in active.iter_mut().enumerate() {
            if let Some(ptc) = run.pending_tree_compaction.take() {
                taken_ptcs.push((i, ptc));
            }
        }
        let Some(spec) = speculator.as_mut() else {
            if !taken_ptcs.is_empty() {
                let mut comps = Vec::with_capacity(taken_ptcs.len());
                let mut rest: &mut [ActiveRun] = active;
                let mut prev = 0usize;
                for (idx, ptc) in &taken_ptcs {
                    let (_, after_prev) = rest.split_at_mut(*idx - prev);
                    let (cur, tail) = after_prev.split_first_mut().unwrap();
                    rest = tail;
                    prev = *idx + 1;
                    comps.push(inkling2::Inkling2TreeCompaction {
                        session: &mut cur.session,
                        snapshot: &ptc.snapshot,
                        accepted_rows: &ptc.accepted_rows,
                        capture_row_offset: ptc.capture_row_offset,
                    });
                }
                model
                    .compact_accepted_trees(&mut comps)
                    .map_err(map_model_error)?;
            }
            return Ok(());
        };
        let mut comps: Vec<inkling2::Inkling2TreeCompaction<'_>> =
            Vec::with_capacity(taken_ptcs.len());
        let mut lanes: Vec<&mut InklingSpecLane> = Vec::new();
        let mut ptc_iter = taken_ptcs.iter().peekable();
        for (idx, run) in active.iter_mut().enumerate() {
            if let Some((_, ptc)) = ptc_iter.next_if(|(p_idx, _)| *p_idx == idx) {
                comps.push(inkling2::Inkling2TreeCompaction {
                    session: &mut run.session,
                    snapshot: &ptc.snapshot,
                    accepted_rows: &ptc.accepted_rows,
                    capture_row_offset: ptc.capture_row_offset,
                });
            }
            if let Some(lane) = run.spec_lane.as_mut() {
                if lane.pending_commit.is_some() {
                    lanes.push(lane);
                }
            }
        }
        if comps.is_empty() && lanes.is_empty() {
            return Ok(());
        }
        spec.flush_compactions_and_pending_lanes(model, &mut comps, &mut lanes)
    }

    fn framing_self_spec_pair(&self, task: &PrefillTask, chunk_end: usize) -> Option<[u32; 2]> {
        if !task.is_chat
            || task.job.request.enable_thinking == Some(false)
            || !task.sampler.is_greedy()
            || !task.sampler.can_batch_rows()
            || task.job.request.max_tokens.is_some_and(|m| m < 3)
            || chunk_end.saturating_add(2) > self.info.context
            || task.session.sconv_ring_slots() < task.session.sconv_max_lags().saturating_add(2)
        {
            return None;
        }
        let msg_id = self
            .specials
            .message_model
            .filter(|id| !self.eos.contains(id))?;
        let think_id = self
            .specials
            .content_thinking
            .filter(|id| !self.eos.contains(id))?;
        Some([msg_id, think_id])
    }

    fn resolve_framing_prefill_draws(
        session: &mut Inkling2GpuSession,
        sampler: &mut Sampler,
        msg_id: u32,
        think_id: u32,
    ) -> Result<(Vec<u32>, usize), GenerationError> {
        let mut outcomes = sampler
            .read_draw_rows_outcomes(3)
            .map_err(map_gpu_error)?
            .into_iter();
        let d0 = match outcomes.next() {
            Some(Ok(t)) => t,
            Some(Err(GpuError::NoCandidates)) | None => return Err(GenerationError::NoCandidates),
            Some(Err(other)) => return Err(map_gpu_error(other)),
        };
        if d0 == msg_id {
            match outcomes.next() {
                Some(Ok(d1)) if d1 == think_id => match outcomes.next() {
                    Some(Ok(d2)) => return Ok((vec![msg_id, think_id, d2], 2)),
                    Some(Err(GpuError::NoCandidates)) | None => {
                        session.rewind_tail(1).map_err(map_model_error)?;
                        return Ok((vec![msg_id, think_id], 1));
                    }
                    Some(Err(other)) => return Err(map_gpu_error(other)),
                },
                Some(Ok(d1)) => {
                    session.rewind_tail(1).map_err(map_model_error)?;
                    return Ok((vec![msg_id, d1], 1));
                }
                Some(Err(GpuError::NoCandidates)) | None => {
                    session.rewind_tail(2).map_err(map_model_error)?;
                    return Ok((vec![msg_id], 0));
                }
                Some(Err(other)) => return Err(map_gpu_error(other)),
            }
        }
        session.rewind_tail(2).map_err(map_model_error)?;
        Ok((vec![d0], 0))
    }

    #[allow(clippy::too_many_arguments)]
    fn step_single_prefill_chunk(
        &mut self,
        mut task: PrefillTask,
        chunk_end: usize,
        is_fused_final: bool,
        visual_overrides: &[Inkling2VisualOverride<'_>],
        active: &mut Vec<ActiveRun>,
        prefilling: &mut VecDeque<PrefillTask>,
        intake: &mut Option<&mut ContinuousIntake<'_>>,
    ) {
        let chunk_start = task.cursor;
        let chunk_len = chunk_end - chunk_start;
        let framing_pair = is_fused_final
            .then(|| self.framing_self_spec_pair(&task, chunk_end))
            .flatten();
        let spec_tail = if framing_pair.is_some() { 2 } else { 0 };

        let mut ckpt_depths = Vec::new();
        let mut rel_depths = Vec::new();
        for &d in &task.checkpoints[task.ckpt_idx..] {
            if d > chunk_start && d <= chunk_end && d <= task.prefill_end {
                ckpt_depths.push(d);
                rel_depths.push(d - chunk_start);
            } else if d > chunk_end {
                break;
            }
        }
        let decode_hold =
            if is_fused_final && !ckpt_depths.is_empty() && self.prefix_cache.is_some() {
                task.job
                    .request
                    .max_tokens
                    .map_or(256, |m| (m as usize).saturating_add(64).min(512))
            } else {
                0
            };
        let holdback = ckpt_depths.first().map_or(0usize, |&first_d| {
            chunk_end
                .saturating_add(spec_tail)
                .saturating_sub(first_d)
                .saturating_add(decode_hold)
                .saturating_add(32)
        });
        self.ensure_kv_pool_headroom(chunk_len.saturating_add(spec_tail).saturating_add(holdback));
        if holdback > 0 {
            task.session.set_checkpoint_holdback_tokens(holdback);
        }

        let has_remaining_ckpts = task.ckpt_idx < task.checkpoints.len();
        let needs_spec_commit = prefill_needs_spec_commit(
            self.speculator.is_some(),
            task.spec_lane.is_some(),
            has_remaining_ckpts,
            task.job.request.max_tokens,
        );
        if needs_spec_commit {
            self.model.set_capture_enabled(true);
            let min_cap_rows = chunk_len.saturating_add(spec_tail).saturating_add(2);
            if let Some(spec) = &mut self.speculator {
                let _ = spec.ensure_shared_capture_rows(&mut self.model, min_cap_rows);
            } else {
                let _ = self.model.ensure_capture_rows(min_cap_rows);
            }
        } else {
            self.model.set_capture_enabled(false);
        }

        let mut early_stream_state: Option<(Option<InklingStreamAdapter>, StreamTextFilter)> = None;
        let mut sent_early_chunk = false;
        let mut deferred_prefill_spec: Option<PendingPrefillSpecCommit> = None;
        let mut deferred_checkpoints: Option<PendingPrefillCheckpoints> = None;
        let step_res: Result<Option<Vec<u32>>, GenerationError> = (|| {
            let chunk = &task.prompt_tokens[chunk_start..chunk_end];
            let fwd_t0 = std::time::Instant::now();
            let (drawn_opt, committed_extra, sconv_ckpts) = if is_fused_final {
                if let Some([msg_id, think_id]) = framing_pair {
                    let mut ext_chunk = Vec::with_capacity(chunk.len() + 2);
                    ext_chunk.extend_from_slice(chunk);
                    ext_chunk.push(msg_id);
                    ext_chunk.push(think_id);
                    let sampler = &mut task.sampler;
                    let ckpts = self
                        .model
                        .forward_visual_last_k_logits_with_checkpoints_and_sampler(
                            &mut task.session,
                            &ext_chunk,
                            visual_overrides,
                            &rel_depths,
                            3,
                            |enc, logits| sampler.encode_draw_rows(enc, logits, 0, 3, 0),
                        )
                        .map_err(map_model_error)?;
                    let (toks, extra) = Self::resolve_framing_prefill_draws(
                        &mut task.session,
                        &mut task.sampler,
                        msg_id,
                        think_id,
                    )?;
                    #[cfg(test)]
                    {
                        self.decode_forward_count += 1;
                    }
                    (Some(toks), extra, ckpts)
                } else {
                    let sampler = &mut task.sampler;
                    let ckpts = self
                        .model
                        .forward_visual_last_logit_with_checkpoints_and_sampler(
                            &mut task.session,
                            chunk,
                            visual_overrides,
                            &rel_depths,
                            |enc, logits| sampler.encode_row(enc, logits, 0, 0),
                        )
                        .map_err(map_model_error)?;
                    let drawn = task.sampler.chosen().map_err(map_gpu_error)?;
                    #[cfg(test)]
                    {
                        self.decode_forward_count += 1;
                    }
                    (Some(vec![drawn]), 0, ckpts)
                }
            } else {
                let ckpts = self
                    .model
                    .prefill_state_only_with_checkpoints(
                        &mut task.session,
                        chunk,
                        visual_overrides,
                        &rel_depths,
                    )
                    .map_err(map_model_error)?;
                (None, 0, ckpts)
            };

            let fwd_elapsed_ms = fwd_t0.elapsed().as_secs_f64() * 1000.0;
            if !active.is_empty() {
                self.time_debt.record_contended_prefill(fwd_elapsed_ms);
            }
            let eff_chunk_len = chunk_len.saturating_add(committed_extra);
            if should_observe_prefill_ewma(eff_chunk_len, chunk_start) {
                self.prefill_latency
                    .observe_at_kv(eff_chunk_len, chunk_start, fwd_elapsed_ms);
            }
            let eff_chunk_end = chunk_end.saturating_add(committed_extra);

            // Stream non-terminal initial token(s) immediately before post-prefill drafter commit
            // and checkpoint snapshot copies so TTFT never waits on background cache work.
            if let Some(ref drawn_toks) = drawn_opt {
                if (!ckpt_depths.is_empty() || needs_spec_commit)
                    && (task.visual_spans.is_empty() || !needs_spec_commit || eff_chunk_len > 900)
                    && !task.job.is_cancelled()
                    && (task.job.request.ignore_eos
                        || drawn_toks.iter().all(|t| !self.eos.contains(t)))
                    && task
                        .job
                        .request
                        .max_tokens
                        .is_none_or(|m| (m as usize) > drawn_toks.len())
                    && task.job.request.stop.as_ref().is_none_or(Vec::is_empty)
                {
                    let mut all_pieces_ok = true;
                    let starts_in_thinking = task.job.request.enable_thinking != Some(false);
                    let mut adapter = task
                        .is_chat
                        .then(|| InklingStreamAdapter::new(self.specials, starts_in_thinking));
                    let mut filter = StreamTextFilter::new(Vec::new());
                    for &dt in drawn_toks {
                        match self.tokenizer.decode_bytes(&[dt]) {
                            Ok(piece) => {
                                if let Some(ad) = &mut adapter {
                                    let mut adapted = Vec::new();
                                    ad.push_token(dt, &piece, &mut adapted);
                                    filter.push_all(&adapted);
                                } else {
                                    filter.push_all(&piece);
                                }
                            }
                            Err(_) => {
                                all_pieces_ok = false;
                                break;
                            }
                        }
                    }
                    if all_pieces_ok {
                        let mut cancelled = false;
                        if let Some(chunk_text) = filter.take_ready() {
                            if !task.job.send_chunk(chunk_text) {
                                cancelled = true;
                            } else {
                                sent_early_chunk = true;
                            }
                        }
                        if !cancelled {
                            early_stream_state = Some((adapter, filter));
                        }
                    }
                }
            }

            let has_spec = self.speculator.is_some();
            let visual_keys: Vec<VisualPrefixSpan> = if ckpt_depths.is_empty() {
                Vec::new()
            } else {
                task.visual_spans.iter().map(|s| s.key).collect()
            };
            let can_defer_spec_past_tok0 = is_fused_final
                && !sent_early_chunk
                && early_stream_state.is_some()
                && needs_spec_commit
                && active.is_empty()
                && prefilling.is_empty()
                && self
                    .model
                    .capture_plan()
                    .is_some_and(|c| eff_chunk_len.saturating_add(1) <= c.max_rows())
                && self.speculator.as_ref().is_some_and(|s| {
                    eff_chunk_end.saturating_add(decode_hold).saturating_add(32)
                        <= s.drafter.geometry().sliding_window
                });
            let can_coalesce_spec_ckpts = needs_spec_commit
                && !ckpt_depths.is_empty()
                && self
                    .speculator
                    .as_ref()
                    .is_some_and(|s| eff_chunk_end <= s.drafter.geometry().sliding_window);
            let defer_checkpoints_past_decode = is_fused_final
                && task.cached_tokens == 0
                && !ckpt_depths.is_empty()
                && self.prefix_cache.is_some()
                && active.is_empty()
                && prefilling.is_empty()
                && (!has_spec
                    || (can_coalesce_spec_ckpts
                        && self.speculator.as_ref().is_some_and(|s| {
                            eff_chunk_end.saturating_add(decode_hold).saturating_add(32)
                                <= s.drafter.geometry().sliding_window
                        })));
            if can_defer_spec_past_tok0 {
                deferred_prefill_spec = Some(PendingPrefillSpecCommit {
                    slot_offset: 0,
                    chunk_start,
                    chunk_len: eff_chunk_len,
                    extra_slot_offset: eff_chunk_len,
                    extra_rows: 0,
                });
                if !ckpt_depths.is_empty() {
                    if let Some(&last_d) = ckpt_depths.last() {
                        task.cache_creation_tokens = last_d.saturating_sub(task.cached_tokens);
                    }
                    task.ckpt_idx += ckpt_depths.len();
                    deferred_checkpoints = Some(PendingPrefillCheckpoints {
                        visual_keys,
                        entries: ckpt_depths.iter().copied().zip(sconv_ckpts).collect(),
                        full_committed: eff_chunk_end as u64,
                        with_drafter: true,
                        decode_hold,
                    });
                }
            } else if can_coalesce_spec_ckpts {
                if let (Some(spec), Some(lane)) = (&self.speculator, &mut task.spec_lane) {
                    spec.commit_captured_for_lane(
                        &self.model,
                        lane,
                        0,
                        eff_chunk_len,
                        chunk_start as u64,
                    )?;
                    let full_committed = lane.context.committed;
                    if defer_checkpoints_past_decode {
                        if let Some(&last_d) = ckpt_depths.last() {
                            task.cache_creation_tokens = last_d.saturating_sub(task.cached_tokens);
                        }
                        task.ckpt_idx += ckpt_depths.len();
                        deferred_checkpoints = Some(PendingPrefillCheckpoints {
                            visual_keys,
                            entries: ckpt_depths.iter().copied().zip(sconv_ckpts).collect(),
                            full_committed,
                            with_drafter: true,
                            decode_hold,
                        });
                    } else {
                        let geom = spec.drafter.geometry();
                        let last_idx = ckpt_depths.len().saturating_sub(1);
                        for (idx, (&d, sconv)) in
                            ckpt_depths.iter().zip(sconv_ckpts.iter()).enumerate()
                        {
                            lane.context.committed = d as u64;
                            let dsnap = lane.context.snapshot(&geom).ok();
                            if let Some(ds) = dsnap.as_ref() {
                                if let Some(cache) = &mut self.prefix_cache {
                                    let terminal_depth =
                                        (task.prompt_tokens.len().saturating_sub(1)
                                            / cache.page_size)
                                            .saturating_mul(cache.page_size);
                                    let cold_mode = if idx == last_idx && d >= terminal_depth {
                                        ColdPersistMode::Immediate
                                    } else {
                                        ColdPersistMode::Skip
                                    };
                                    cache.insert_checkpoint(
                                        &task.prompt_tokens,
                                        &visual_keys,
                                        d,
                                        &task.session,
                                        sconv,
                                        Some(ds),
                                        true,
                                        cold_mode,
                                    );
                                    task.cache_creation_tokens =
                                        d.saturating_sub(task.cached_tokens);
                                }
                            }
                            task.ckpt_idx += 1;
                        }
                        lane.context.committed = full_committed;
                    }
                }
            } else if defer_checkpoints_past_decode {
                if let Some(&last_d) = ckpt_depths.last() {
                    task.cache_creation_tokens = last_d.saturating_sub(task.cached_tokens);
                }
                task.ckpt_idx += ckpt_depths.len();
                deferred_checkpoints = Some(PendingPrefillCheckpoints {
                    visual_keys,
                    entries: ckpt_depths.iter().copied().zip(sconv_ckpts).collect(),
                    full_committed: 0,
                    with_drafter: false,
                    decode_hold,
                });
            } else {
                let mut committed_rel = 0usize;
                let last_idx = ckpt_depths.len().saturating_sub(1);
                for (idx, (&d, sconv)) in ckpt_depths.iter().zip(sconv_ckpts.iter()).enumerate() {
                    let rel_d = d - chunk_start;
                    let dsnap =
                        if let (Some(spec), Some(lane)) = (&self.speculator, &mut task.spec_lane) {
                            spec.commit_captured_for_lane(
                                &self.model,
                                lane,
                                committed_rel,
                                rel_d - committed_rel,
                                (chunk_start + committed_rel) as u64,
                            )?;
                            committed_rel = rel_d;
                            lane.context.snapshot(&spec.drafter.geometry()).ok()
                        } else {
                            None
                        };
                    if !has_spec || dsnap.is_some() {
                        if let Some(cache) = &mut self.prefix_cache {
                            let terminal_depth = (task.prompt_tokens.len().saturating_sub(1)
                                / cache.page_size)
                                .saturating_mul(cache.page_size);
                            let cold_mode = if idx == last_idx && d >= terminal_depth {
                                ColdPersistMode::Immediate
                            } else {
                                ColdPersistMode::Skip
                            };
                            cache.insert_checkpoint(
                                &task.prompt_tokens,
                                &visual_keys,
                                d,
                                &task.session,
                                sconv,
                                dsnap.as_ref(),
                                has_spec,
                                cold_mode,
                            );
                            task.cache_creation_tokens = d.saturating_sub(task.cached_tokens);
                        }
                    }
                    task.ckpt_idx += 1;
                }
                if needs_spec_commit && committed_rel < eff_chunk_len {
                    if let (Some(spec), Some(lane)) = (&self.speculator, &mut task.spec_lane) {
                        let tail_rows = eff_chunk_len - committed_rel;
                        let block_sz = spec.drafter.config().block_size;
                        if is_fused_final && tail_rows <= block_sz {
                            lane.defer_commit(
                                committed_rel,
                                tail_rows,
                                (chunk_start + committed_rel) as u64,
                            );
                        } else {
                            spec.commit_captured_for_lane(
                                &self.model,
                                lane,
                                committed_rel,
                                tail_rows,
                                (chunk_start + committed_rel) as u64,
                            )?;
                        }
                    }
                }
            }
            if deferred_checkpoints.is_none() && !ckpt_depths.is_empty() {
                task.session.reclaim_expired_swa_pages();
            }
            Ok(drawn_opt)
        })();
        if !needs_spec_commit {
            self.model.set_capture_enabled(true);
        }

        match step_res {
            Ok(Some(drawn_toks)) => {
                task.cursor = chunk_end;
                let mut run = self.promote_prefill_task(task);
                run.pending_prefill_spec = deferred_prefill_spec;
                run.pending_checkpoints = deferred_checkpoints;
                if let Some((adapter, filter)) = early_stream_state {
                    run.chat_adapter = adapter;
                    run.text_filter = filter;
                    for tok in drawn_toks {
                        run.generated.push(tok);
                        run.all_tokens.push(tok);
                        run.lookup_index.push_token(tok);
                        run.sampler.push_history(tok);
                        run.anchor = tok;
                    }
                } else {
                    run.queued.extend(drawn_toks);
                }
                active.push(run);
            }
            Ok(None) => {
                task.cursor = chunk_end;
                if task.cursor >= task.prefill_end {
                    let run = self.promote_prefill_task(task);
                    active.push(run);
                } else {
                    prefilling.push_back(task);
                }
            }
            Err(err) => {
                let events = Arc::clone(&task.job.events);
                task.job.fail(err);
                if let Some(i) = intake.as_deref_mut() {
                    i.forget_job(&events);
                }
                self.recycle_prefill_task(task);
            }
        }
    }

    fn step_prefill_visual_chunk(
        &mut self,
        task: PrefillTask,
        chunk_end: usize,
        is_fused_final: bool,
        active: &mut Vec<ActiveRun>,
        prefilling: &mut VecDeque<PrefillTask>,
        intake: &mut Option<&mut ContinuousIntake<'_>>,
    ) {
        if !active.is_empty() {
            if let Err(err) = Self::flush_active_pending_commits(
                &mut self.prefix_cache,
                &mut self.speculator,
                &self.model,
                active,
            ) {
                let events = Arc::clone(&task.job.events);
                task.job.fail(err);
                if let Some(i) = intake.as_deref_mut() {
                    i.forget_job(&events);
                }
                self.recycle_prefill_task(task);
                return;
            }
        }
        let chunk_start = task.cursor;
        let spans_clone: Vec<(usize, usize, Option<Arc<Buffer>>)> = task
            .visual_spans
            .iter()
            .filter_map(|span| {
                let ov_start = chunk_start.max(span.key.start);
                let ov_end = chunk_end.min(span.key.start + span.key.len);
                (ov_start < ov_end).then(|| (ov_start, ov_end - ov_start, span.features.clone()))
            })
            .collect();
        let mut resolved_refs: Vec<(usize, usize, usize, Arc<Buffer>)> =
            Vec::with_capacity(spans_clone.len());
        for (ov_start, rows, feat_opt) in spans_clone {
            let Some(features) = feat_opt else {
                let events = Arc::clone(&task.job.events);
                task.job.fail(GenerationError::Device(
                    "missing encoded visual features for uncached prefill chunk".to_string(),
                ));
                if let Some(i) = intake.as_deref_mut() {
                    i.forget_job(&events);
                }
                self.recycle_prefill_task(task);
                return;
            };
            let span_start = task
                .visual_spans
                .iter()
                .find(|s| ov_start >= s.key.start && ov_start < s.key.start + s.key.len)
                .map_or(ov_start, |s| s.key.start);
            resolved_refs.push((
                ov_start - chunk_start,
                ov_start - span_start,
                rows,
                features,
            ));
        }
        let visual_overrides: Vec<Inkling2VisualOverride<'_>> = resolved_refs
            .iter()
            .map(|(dst_off, src_off, rows, buf)| Inkling2VisualOverride {
                dst_row_offset: *dst_off,
                features: buf.as_ref(),
                src_row_offset: *src_off,
                rows: *rows,
            })
            .collect();

        self.step_single_prefill_chunk(
            task,
            chunk_end,
            is_fused_final,
            &visual_overrides,
            active,
            prefilling,
            intake,
        );
    }

    fn step_prefill_text_group(
        &mut self,
        mut group: Vec<(PrefillTask, usize, bool)>,
        active: &mut Vec<ActiveRun>,
        prefilling: &mut VecDeque<PrefillTask>,
        intake: &mut Option<&mut ContinuousIntake<'_>>,
    ) {
        if group.is_empty() {
            return;
        }
        if !active.is_empty() {
            if let Err(err) = Self::flush_active_pending_commits(
                &mut self.prefix_cache,
                &mut self.speculator,
                &self.model,
                active,
            ) {
                for (task, _, _) in group {
                    let events = Arc::clone(&task.job.events);
                    task.job.fail(GenerationError::Device(err.to_string()));
                    if let Some(i) = intake.as_deref_mut() {
                        i.forget_job(&events);
                    }
                    self.recycle_prefill_task(task);
                }
                return;
            }
        }

        if group.len() == 1 {
            let (task, chunk_end, is_fused_final) = group.pop().unwrap();
            self.step_single_prefill_chunk(
                task,
                chunk_end,
                is_fused_final,
                &[],
                active,
                prefilling,
                intake,
            );
            return;
        }

        let num_lanes = group.len();
        let group_framing = group
            .first()
            .and_then(|(t0, end0, f0)| (*f0).then(|| self.framing_self_spec_pair(t0, *end0)))
            .flatten()
            .filter(|_| {
                group
                    .iter()
                    .all(|(t, end, f)| *f && self.framing_self_spec_pair(t, *end).is_some())
            });
        let spec_tail = if group_framing.is_some() { 2 } else { 0 };
        let mut row_offsets = Vec::with_capacity(num_lanes);
        let mut row_counts = Vec::with_capacity(num_lanes);
        let mut chunk_starts = Vec::with_capacity(num_lanes);
        let mut total_rows = 0usize;
        #[cfg(test)]
        let mut any_fused_final = false;
        for (task, chunk_end, is_fused_final) in &group {
            let rows = (chunk_end - task.cursor) + spec_tail;
            row_offsets.push(total_rows);
            row_counts.push(rows);
            chunk_starts.push(task.cursor);
            total_rows += rows;
            #[cfg(test)]
            {
                any_fused_final |= *is_fused_final;
            }
            #[cfg(not(test))]
            let _ = is_fused_final;
        }
        self.ensure_kv_pool_headroom(total_rows);
        let any_needs_spec = self.speculator.is_some()
            && group.iter().any(|(task, _, is_fused)| {
                task.spec_lane.is_some()
                    && (!*is_fused
                        || task.ckpt_idx < task.checkpoints.len()
                        || task.job.request.max_tokens.is_none_or(|m| m > 1))
            });
        let can_defer_group_spec = any_needs_spec
            && active.is_empty()
            && prefilling.is_empty()
            && group.iter().all(|(task, chunk_end, is_fused)| {
                *is_fused
                    && task.spec_lane.is_some()
                    && task.job.request.max_tokens.is_none_or(|m| m > 1)
                    && self.speculator.as_ref().is_some_and(|s| {
                        chunk_end.saturating_add(spec_tail).saturating_add(32)
                            <= s.drafter.geometry().sliding_window
                    })
            });
        if can_defer_group_spec {
            let min_cap_rows = total_rows.saturating_add(2 * num_lanes);
            if let Some(spec) = &mut self.speculator {
                let _ = spec.ensure_shared_capture_rows(&mut self.model, min_cap_rows);
            } else {
                let _ = self.model.ensure_capture_rows(min_cap_rows);
            }
        }
        if !any_needs_spec {
            self.model.set_capture_enabled(false);
        }

        let fwd_t0 = std::time::Instant::now();
        let fwd_res = if let Some([msg_id, think_id]) = group_framing {
            let ext_chunks: Vec<Vec<u32>> = group
                .iter()
                .map(|(task, chunk_end, _)| {
                    let slice = &task.prompt_tokens[task.cursor..*chunk_end];
                    let mut v = Vec::with_capacity(slice.len() + 2);
                    v.extend_from_slice(slice);
                    v.push(msg_id);
                    v.push(think_id);
                    v
                })
                .collect();
            let mut batch_lanes = Vec::with_capacity(num_lanes);
            let mut samplers = Vec::with_capacity(num_lanes);
            for ((task, _, _), ext) in group.iter_mut().zip(ext_chunks.iter()) {
                batch_lanes.push(Inkling2BatchLane {
                    session: &mut task.session,
                    tokens: ext,
                });
                samplers.push(&mut task.sampler);
            }
            self.model
                .forward_lanes_last_k_logits_with(&mut batch_lanes, 3, |enc, logits| {
                    for (i, sampler) in samplers.iter_mut().enumerate() {
                        sampler.encode_draw_rows(enc, logits, 3 * i, 3, 0)?;
                    }
                    Ok(())
                })
                .map_err(map_model_error)
        } else {
            let mut batch_lanes = Vec::with_capacity(num_lanes);
            let mut samplers = Vec::with_capacity(num_lanes);
            let mut fused_flags = Vec::with_capacity(num_lanes);
            for (task, chunk_end, is_fused_final) in &mut group {
                let slice = &task.prompt_tokens[task.cursor..*chunk_end];
                batch_lanes.push(Inkling2BatchLane {
                    session: &mut task.session,
                    tokens: slice,
                });
                samplers.push(&mut task.sampler);
                fused_flags.push(*is_fused_final);
            }
            self.model
                .forward_lanes_last_logits_with(&mut batch_lanes, |enc, logits| {
                    for i in 0..num_lanes {
                        if fused_flags[i] {
                            samplers[i].encode_row(enc, logits, i, 0)?;
                        }
                    }
                    Ok(())
                })
                .map_err(map_model_error)
        };
        if !any_needs_spec {
            self.model.set_capture_enabled(true);
        }

        if let Err(err) = fwd_res {
            let msg = err.to_string();
            for (task, _, _) in group {
                let events = Arc::clone(&task.job.events);
                task.job.fail(GenerationError::Device(msg.clone()));
                if let Some(i) = intake.as_deref_mut() {
                    i.forget_job(&events);
                }
                self.recycle_prefill_task(task);
            }
            return;
        }
        let fwd_elapsed_ms = fwd_t0.elapsed().as_secs_f64() * 1000.0;
        if !active.is_empty() {
            self.time_debt.record_contended_prefill(fwd_elapsed_ms);
        }
        let group_max_kv = group
            .iter()
            .map(|(task, _, _)| task.cursor)
            .max()
            .unwrap_or(0);
        if should_observe_prefill_ewma(total_rows, group_max_kv) {
            self.prefill_latency
                .observe_at_kv(total_rows, group_max_kv, fwd_elapsed_ms);
        }

        #[cfg(test)]
        if any_fused_final {
            self.decode_forward_count += 1;
        }

        let defer_group_ok = can_defer_group_spec
            && self
                .model
                .capture_plan()
                .is_some_and(|c| total_rows.saturating_add(2 * num_lanes) <= c.max_rows());

        for (i, (mut task, chunk_end, is_fused_final)) in group.into_iter().enumerate() {
            let base_rows = chunk_end - chunk_starts[i];
            let drawn_res: Result<Option<(Vec<u32>, usize)>, GenerationError> =
                if let Some([msg_id, think_id]) = group_framing {
                    Self::resolve_framing_prefill_draws(
                        &mut task.session,
                        &mut task.sampler,
                        msg_id,
                        think_id,
                    )
                    .map(Some)
                } else if is_fused_final {
                    task.sampler
                        .chosen()
                        .map(|t0| Some((vec![t0], 0)))
                        .map_err(map_gpu_error)
                } else {
                    Ok(None)
                };
            let drawn_opt = match drawn_res {
                Ok(v) => v,
                Err(err) => {
                    let events = Arc::clone(&task.job.events);
                    task.job.fail(err);
                    if let Some(i_ref) = intake.as_deref_mut() {
                        i_ref.forget_job(&events);
                    }
                    self.recycle_prefill_task(task);
                    continue;
                }
            };
            let eff_rows = base_rows + drawn_opt.as_ref().map_or(0, |(_, ex)| *ex);
            let lane_needs_spec = !is_fused_final
                || task.ckpt_idx < task.checkpoints.len()
                || task.job.request.max_tokens.is_none_or(|m| m > 1);
            let mut deferred_pspec: Option<PendingPrefillSpecCommit> = None;
            let commit_res = if lane_needs_spec {
                if defer_group_ok {
                    deferred_pspec = Some(PendingPrefillSpecCommit {
                        slot_offset: row_offsets[i],
                        chunk_start: chunk_starts[i],
                        chunk_len: eff_rows,
                        extra_slot_offset: total_rows + 2 * i,
                        extra_rows: 0,
                    });
                    Ok(())
                } else if let (Some(spec), Some(lane)) = (&self.speculator, &mut task.spec_lane) {
                    let block_sz = spec.drafter.config().block_size;
                    if is_fused_final && eff_rows <= block_sz {
                        lane.defer_commit(row_offsets[i], eff_rows, chunk_starts[i] as u64);
                        Ok(())
                    } else {
                        spec.commit_captured_for_lane(
                            &self.model,
                            lane,
                            row_offsets[i],
                            eff_rows,
                            chunk_starts[i] as u64,
                        )
                    }
                } else {
                    Ok(())
                }
            } else {
                Ok(())
            };
            if let Err(err) = commit_res {
                let events = Arc::clone(&task.job.events);
                task.job.fail(err);
                if let Some(i_ref) = intake.as_deref_mut() {
                    i_ref.forget_job(&events);
                }
                self.recycle_prefill_task(task);
                continue;
            }
            task.cursor = chunk_end;
            if let Some((toks, _)) = drawn_opt {
                let mut run = self.promote_prefill_task(task);
                run.pending_prefill_spec = deferred_pspec;
                run.queued.extend(toks);
                active.push(run);
            } else if task.cursor >= task.prefill_end {
                let run = self.promote_prefill_task(task);
                active.push(run);
            } else {
                prefilling.push_back(task);
            }
        }
    }

    fn finish_active_run(
        &mut self,
        mut run: ActiveRun,
        mut finish_reason: FinishReason,
        mut matched_stop: Option<String>,
        intake: &mut Option<&mut ContinuousIntake<'_>>,
    ) {
        let events = Arc::clone(&run.job.events);
        if finish_reason != FinishReason::Cancelled {
            if let Some(adapter) = &mut run.chat_adapter {
                let mut flush_bytes = Vec::new();
                adapter.finish(&mut flush_bytes);
                if !flush_bytes.is_empty() {
                    run.text_filter.push_all(&flush_bytes);
                    if matched_stop.is_none() {
                        if let Some(stop) = run.text_filter.take_stopped() {
                            matched_stop = Some(stop);
                            finish_reason = FinishReason::StopString;
                        }
                    }
                }
            }
            if let Some(tail) = run.text_filter.take_tail() {
                if !run.job.send_chunk(tail) {
                    finish_reason = FinishReason::Cancelled;
                }
            }
        }
        let generated_count = run.generated.len();
        #[cfg(test)]
        {
            let prompt_key = run.all_tokens[..run.prompt_len].to_vec();
            TEST_EMITTED_TOKENS
                .lock()
                .unwrap()
                .push((prompt_key, run.generated.clone()));
        }
        #[cfg(feature = "acceptance")]
        let generated = std::mem::take(&mut run.generated);
        #[cfg_attr(not(feature = "acceptance"), allow(unused_mut))]
        let mut outcome =
            Outcome::new(finish_reason, run.prompt_len, generated_count, matched_stop)
                .with_cache_usage(run.cached_tokens, run.cache_creation_tokens);
        #[cfg(feature = "acceptance")]
        {
            outcome.token_ids = Some(generated);
        }
        run.spec_stats
            .emit_summary("inkling2", run.prompt_len, generated_count);
        run.job.finish(outcome);
        if let Some(i) = intake.as_deref_mut() {
            i.forget_job(&events);
        }
        // Populate `prefix_cache` immediately after signaling stream completion so client
        // `eof_ms` never blocks on copying `DrafterContext` snapshots, while the very next
        // request admitted on this resident thread still sees every checkpoint hot in cache.
        if finish_reason != FinishReason::Cancelled {
            let _ = Self::flush_run_pending_prefill_spec(&self.model, &self.speculator, &mut run);
            Self::flush_run_pending_checkpoints(
                &mut self.prefix_cache,
                &self.speculator,
                &mut run,
                true,
            );
            if let Some(cache) = &mut self.prefix_cache {
                cache.drain_deferred_cold_persists();
            }
        }
        self.recycle_active_run(run);
        self.maybe_save_expert_hotset(false);
    }

    fn maybe_save_expert_hotset(&mut self, force_shutdown: bool) {
        let routed_tokens = self.model.expert_hotset_routed_tokens();
        let model = &self.model;
        maybe_save_hotset(
            &mut self.expert_hotset,
            inkling2::MODEL_TYPE,
            routed_tokens,
            force_shutdown,
            |digest, min_tokens| model.export_expert_hotset(digest, min_tokens),
        );
    }

    fn fail_active_run(
        &mut self,
        run: ActiveRun,
        err: GenerationError,
        intake: &mut Option<&mut ContinuousIntake<'_>>,
    ) {
        let events = Arc::clone(&run.job.events);
        run.job.fail(err);
        if let Some(i) = intake.as_deref_mut() {
            i.forget_job(&events);
        }
        self.recycle_active_run(run);
    }

    /// Whether heavyweight 1-step GPU lookahead double-buffered decode (`Full`)
    /// is eligible at the resident level (plain non-speculative decode with
    /// resident MoE weights and no active hidden-state capture).
    fn can_use_full_lookahead(&self) -> bool {
        self.async_decode.is_full()
            && self.speculator.is_none()
            && self.model.supports_lookahead_decode()
    }

    /// Drain emitted tokens on `active`, settling and recycling any finished,
    /// cancelled, or failed lanes in-place.
    fn drain_and_settle_active(
        &mut self,
        active: &mut Vec<ActiveRun>,
        intake: &mut Option<&mut ContinuousIntake<'_>>,
    ) {
        let context_limit = self.info.context;
        let mut idx = 0usize;
        while idx < active.len() {
            enum RunState {
                Live,
                Finish(FinishReason, Option<String>),
                Fail(GenerationError),
            }

            let state = {
                let run = &mut active[idx];
                if run.job.is_cancelled() {
                    RunState::Finish(FinishReason::Cancelled, None)
                } else {
                    let mut st = RunState::Live;
                    while let Some(tok) = run.queued.pop_front() {
                        if run.job.is_cancelled() {
                            st = RunState::Finish(FinishReason::Cancelled, None);
                            break;
                        }
                        if !run.ignore_eos && self.eos.contains(&tok) {
                            st = RunState::Finish(FinishReason::Eos, None);
                            break;
                        }
                        let piece = match self.tokenizer.decode_bytes(&[tok]) {
                            Ok(bytes) => bytes,
                            Err(err) => {
                                st = RunState::Fail(GenerationError::Tokenizer(err.to_string()));
                                break;
                            }
                        };
                        if let Some(adapter) = &mut run.chat_adapter {
                            let mut adapted = Vec::new();
                            adapter.push_token(tok, &piece, &mut adapted);
                            run.text_filter.push_all(&adapted);
                        } else {
                            run.text_filter.push_all(&piece);
                        }
                        run.generated.push(tok);
                        run.all_tokens.push(tok);
                        run.lookup_index.push_token(tok);
                        run.sampler.push_history(tok);
                        run.anchor = tok;

                        if let Some(stop) = run.text_filter.take_stopped() {
                            st = RunState::Finish(FinishReason::StopString, Some(stop));
                            break;
                        }
                        if let Some(chunk_text) = run.text_filter.take_ready() {
                            if !run.job.send_chunk(chunk_text) {
                                st = RunState::Finish(FinishReason::Cancelled, None);
                                break;
                            }
                            if run.pending_prefill_spec.is_some() {
                                if let Err(err) = Self::flush_run_pending_prefill_spec(
                                    &self.model,
                                    &self.speculator,
                                    run,
                                ) {
                                    st = RunState::Fail(err);
                                    break;
                                }
                            }
                        } else if run.pending_prefill_spec.is_some() && run.generated.len() >= 16 {
                            if let Err(err) = Self::flush_run_pending_prefill_spec(
                                &self.model,
                                &self.speculator,
                                run,
                            ) {
                                st = RunState::Fail(err);
                                break;
                            }
                        }
                        if matches!(st, RunState::Live)
                            && run.should_flush_checkpoints_early(&self.speculator)
                        {
                            Self::flush_run_pending_checkpoints(
                                &mut self.prefix_cache,
                                &self.speculator,
                                run,
                                false,
                            );
                        }
                        if let Some(limit) = run.max_tokens {
                            if run.generated.len() >= limit {
                                st = RunState::Finish(FinishReason::MaxTokens, None);
                                break;
                            }
                        }
                        if let Some(tb) = &mut run.thinking_budget {
                            if tb.observe_token(tok)
                                == crate::thinking::ThinkingStepOutcome::TriggerClose
                            {
                                break;
                            }
                        }
                    }

                    if matches!(st, RunState::Live) {
                        if let Some(limit) = run.max_tokens {
                            if run.generated.len() >= limit {
                                st = RunState::Finish(FinishReason::MaxTokens, None);
                            }
                        }
                    }
                    if matches!(st, RunState::Live) && run.session.seq_len() >= context_limit {
                        st = RunState::Finish(FinishReason::ContextFull, None);
                    }
                    st
                }
            };

            match state {
                RunState::Live => idx += 1,
                RunState::Finish(reason, stop) => {
                    let run = active.remove(idx);
                    self.finish_active_run(run, reason, stop, intake);
                }
                RunState::Fail(err) => {
                    let run = active.remove(idx);
                    self.fail_active_run(run, err, intake);
                }
            }
        }
        self.inject_pending_thinking_closures(active, intake);
    }

    fn inject_pending_thinking_closures(
        &mut self,
        active: &mut Vec<ActiveRun>,
        intake: &mut Option<&mut ContinuousIntake<'_>>,
    ) {
        if !active.iter().any(|r| {
            r.thinking_budget
                .as_ref()
                .is_some_and(|tb| tb.has_pending_close())
        }) {
            return;
        }
        if let Err(err) = Self::flush_active_pending_commits(
            &mut self.prefix_cache,
            &mut self.speculator,
            &self.model,
            active,
        ) {
            let msg = err.to_string();
            for run in active.drain(..) {
                self.fail_active_run(run, GenerationError::Device(msg.clone()), intake);
            }
            return;
        }
        let context_limit = self.info.context;
        let mut idx = 0usize;
        while idx < active.len() {
            let needs_close = active[idx]
                .thinking_budget
                .as_ref()
                .is_some_and(|tb| tb.has_pending_close());
            if !needs_close {
                idx += 1;
                continue;
            }
            enum CloseOutcome {
                Live,
                Finish(FinishReason, Option<String>),
                Fail(GenerationError),
            }
            let outcome = (|| -> CloseOutcome {
                let run = &mut active[idx];
                let Some(tb) = run.thinking_budget.as_mut() else {
                    return CloseOutcome::Live;
                };
                let inject_all = tb.take_pending_close();
                if inject_all.is_empty() {
                    return CloseOutcome::Live;
                }
                let out_room = run
                    .max_tokens
                    .map_or(usize::MAX, |m| m.saturating_sub(run.generated.len()));
                let ctx_room = context_limit.saturating_sub(run.session.seq_len());
                let room = out_room.min(ctx_room);
                if room == 0 {
                    return CloseOutcome::Live;
                }
                let k_eff = inject_all.len().min(room);
                let inject = &inject_all[..k_eff];

                let mut to_feed = Vec::with_capacity(k_eff);
                to_feed.push(run.anchor);
                to_feed.extend_from_slice(&inject[..k_eff - 1]);

                let pre_pos = run.session.seq_len();
                let synced = run
                    .spec_lane
                    .as_ref()
                    .is_some_and(|l| l.synced_len() == pre_pos);
                self.ensure_kv_pool_headroom(k_eff);
                let run = &mut active[idx];
                if let Err(err) = self
                    .model
                    .prefill_state_only(&mut run.session, &to_feed)
                    .map_err(map_model_error)
                {
                    return CloseOutcome::Fail(err);
                }
                if synced {
                    if let (Some(spec), Some(lane)) = (&self.speculator, &mut run.spec_lane) {
                        if let Err(err) = spec.commit_captured_for_lane(
                            &self.model,
                            lane,
                            0,
                            k_eff,
                            pre_pos as u64,
                        ) {
                            return CloseOutcome::Fail(err);
                        }
                    }
                } else if let Some(lane) = &mut run.spec_lane {
                    lane.reset();
                }

                for &tok in inject {
                    if !run.ignore_eos && self.eos.contains(&tok) {
                        return CloseOutcome::Finish(FinishReason::Eos, None);
                    }
                    let piece = match self.tokenizer.decode_bytes(&[tok]) {
                        Ok(bytes) => bytes,
                        Err(err) => {
                            return CloseOutcome::Fail(GenerationError::Tokenizer(err.to_string()));
                        }
                    };
                    if let Some(adapter) = &mut run.chat_adapter {
                        let mut adapted = Vec::new();
                        adapter.push_token(tok, &piece, &mut adapted);
                        run.text_filter.push_all(&adapted);
                    } else {
                        run.text_filter.push_all(&piece);
                    }
                    run.generated.push(tok);
                    run.all_tokens.push(tok);
                    run.lookup_index.push_token(tok);
                    run.sampler.push_history(tok);
                    run.anchor = tok;

                    if let Some(stop) = run.text_filter.take_stopped() {
                        return CloseOutcome::Finish(FinishReason::StopString, Some(stop));
                    }
                    if let Some(chunk_text) = run.text_filter.take_ready() {
                        if !run.job.send_chunk(chunk_text) {
                            return CloseOutcome::Finish(FinishReason::Cancelled, None);
                        }
                    }
                    if let Some(limit) = run.max_tokens {
                        if run.generated.len() >= limit {
                            return CloseOutcome::Finish(FinishReason::MaxTokens, None);
                        }
                    }
                }
                if run.session.seq_len() >= context_limit {
                    return CloseOutcome::Finish(FinishReason::ContextFull, None);
                }
                CloseOutcome::Live
            })();

            match outcome {
                CloseOutcome::Live => idx += 1,
                CloseOutcome::Finish(reason, stop) => {
                    let run = active.remove(idx);
                    self.finish_active_run(run, reason, stop, intake);
                }
                CloseOutcome::Fail(err) => {
                    let run = active.remove(idx);
                    self.fail_active_run(run, err, intake);
                }
            }
        }
    }

    fn resolve_verify_draws_sequential(
        device: &metal::nn::Device,
        eos: &BTreeSet<u32>,
        sampler: &mut Sampler,
        logits_buf: &metal::nn::Buffer,
        proposals: &[u32],
        width: usize,
        step_base: u64,
    ) -> Result<(Vec<u32>, usize), GenerationError> {
        sampler.begin_history_batch();
        let mut accepted = 0usize;
        let mut out_tokens = Vec::with_capacity(width);
        for r in 0..width {
            let enc = match device.encode() {
                Ok(e) => e,
                Err(err) => {
                    sampler.undo_history_batch();
                    return Err(map_gpu_error(err));
                }
            };
            let enc_res = sampler.encode_row(&enc, logits_buf, r, step_base + r as u64);
            let fin_res = enc.finish();
            if let Err(err) = enc_res.and(fin_res) {
                sampler.undo_history_batch();
                return Err(map_gpu_error(err));
            }
            let drawn = match sampler.chosen() {
                Ok(t) => t,
                Err(err) => {
                    sampler.undo_history_batch();
                    return Err(map_gpu_error(err));
                }
            };
            out_tokens.push(drawn);
            if eos.contains(&drawn) || r == proposals.len() {
                break;
            }
            if drawn == proposals[r] {
                accepted += 1;
                sampler.push_history(drawn);
            } else {
                break;
            }
        }
        sampler.undo_history_batch();
        Ok((out_tokens, accepted))
    }

    fn resolve_verify_draws_from_outcomes(
        eos: &BTreeSet<u32>,
        greedy: bool,
        outcomes: Vec<Result<u32, GpuError>>,
        proposals: &[u32],
    ) -> Result<(Vec<u32>, usize), GenerationError> {
        let mut draws = Vec::with_capacity(outcomes.len());
        let mut no_cand_at_first = false;
        for (idx, res) in outcomes.into_iter().enumerate() {
            match res {
                Ok(tok) => draws.push(if greedy {
                    RowDraw::argmax(tok)
                } else {
                    RowDraw::sampled(tok)
                }),
                Err(GpuError::NoCandidates) => {
                    if idx == 0 {
                        no_cand_at_first = true;
                    }
                    break;
                }
                Err(other) => return Err(map_gpu_error(other)),
            }
        }
        if no_cand_at_first || draws.is_empty() {
            return Err(GenerationError::NoCandidates);
        }
        // Never pass empty proposals into `verify_match` (e.g. `out_room == 1` anchor lane).
        if proposals.is_empty() {
            return Ok((vec![draws[0].token], 0));
        }
        let ver = verify_match(
            proposals,
            &draws,
            StopIds::new(eos),
            #[cfg(feature = "acceptance")]
            None,
        );
        Ok((ver.emitted, ver.accepted))
    }

    fn try_step_single_speculative_1sync(
        &mut self,
        run: &mut ActiveRun,
        snap_pos: usize,
        max_spec_proposals: usize,
        remaining_opt: Option<usize>,
        step_base: u64,
    ) -> Result<bool, GenerationError> {
        if !spec_1sync_enabled() {
            return Ok(false);
        }
        #[cfg(test)]
        if self.disable_1sync_for_test {
            return Ok(false);
        }
        let is_stochastic = !run.sampler.is_greedy();
        if is_stochastic && !run.sampler.can_use_gpu_meta_tree_reject() {
            return Ok(false);
        }
        if run.spec_lane.is_none() {
            return Ok(false);
        }
        let Some(spec) = self.speculator.as_mut() else {
            return Ok(false);
        };
        if !spec.can_use_1sync_tree_gpu(&self.model, 1) {
            return Ok(false);
        }

        let wide_tree_cap =
            (metal::nn::loop_ops::MAX_SHORTCONV_BATCHED_ROWS - 1).min(max_spec_proposals);
        let max_tree_cap = DRAFT_SELECT_MAX_NODES.min(max_spec_proposals);
        let base_cap = spec.single_lane_max_proposals.min(max_tree_cap);
        let (mut suffix_match, _) = InklingSpeculator::select_lookup_match_for_tree(
            run.lookup_index.as_ready_or_empty(),
            run.anchor,
            wide_tree_cap,
            base_cap,
            is_stochastic,
            &spec.lookup_acceptance,
        );
        let kv_format = self.model.kv_format();
        let lane_prob = run.accept_prob();
        // Yield to the 2-sync `W <= 32` tree path only when `E[gain(W)] / cost_2sync(W, kv)`
        // strictly beats the 1-sync `W <= 16` ceiling.
        let max_2sync_nodes = remaining_opt.map_or(wide_tree_cap, |rem| {
            rem.saturating_sub(1).min(wide_tree_cap)
        });
        if spec.explicit_max_proposals.is_none()
            && max_2sync_nodes > DRAFT_SELECT_MAX_NODES
            && suffix_match.as_ref().is_some_and(|m| {
                spec.should_yield_1sync_to_wide_2sync(
                    1,
                    LookupChainHint {
                        match_tokens: m.match_tokens,
                        avail_len: m.proposals.len(),
                        is_stochastic,
                    },
                    max_2sync_nodes,
                    snap_pos,
                    kv_format,
                    lane_prob,
                )
            })
        {
            return Ok(false);
        }
        if let Some(m) = suffix_match.as_mut() {
            m.proposals.truncate(max_tree_cap);
            if self.mask_eos_on_ignore_eos && run.ignore_eos {
                if let Some(cut) = m.proposals.iter().position(|t| self.eos.contains(t)) {
                    m.proposals.truncate(cut);
                }
                if m.proposals.is_empty() {
                    suffix_match = None;
                }
            }
        }
        let lookup_hint = suffix_match.as_ref().map(|m| LookupChainHint {
            match_tokens: m.match_tokens,
            avail_len: m.proposals.len(),
            is_stochastic,
        });
        let (max_nodes, _marginal_cost_floor) = spec.plan_1sync_single_lane(
            max_spec_proposals,
            remaining_opt,
            snap_pos,
            kv_format,
            lookup_hint,
            Some(lane_prob),
        );
        if max_nodes == 0 {
            return Ok(false);
        }
        let fixed_w = 1 + max_nodes;
        let block_size = spec.drafter.config().block_size;
        let sel = spec.drafter.selector_geometry();
        let vocab_size = spec.drafter.geometry().vocab_size;

        // Flush unaligned host-ring compaction or oversized (> block_size) commit if present.
        if run.pending_tree_compaction.is_some() && !run.session.has_sconv_arena() {
            if let Some(ptc) = run.pending_tree_compaction.take() {
                self.model
                    .compact_accepted_tree(&mut run.session, &ptc.snapshot, &ptc.accepted_rows)
                    .map_err(map_model_error)?;
            }
        }
        let lane_has_large_commit = run
            .spec_lane
            .as_ref()
            .and_then(|l| l.pending_commit)
            .is_some_and(|c| c.rows > block_size);
        if lane_has_large_commit {
            if let Some(ptc) = run.pending_tree_compaction.take() {
                self.model
                    .compact_accepted_tree(&mut run.session, &ptc.snapshot, &ptc.accepted_rows)
                    .map_err(map_model_error)?;
            }
            if let Some(lane) = run.spec_lane.as_mut() {
                if let Some(c) = lane.pending_commit.take() {
                    spec.commit_captured_for_lane(
                        &self.model,
                        lane,
                        c.slot_row_offset,
                        c.rows,
                        c.rotary_base,
                    )?;
                }
            }
        }

        // Stage drafter block tokens `[anchor, mask, ...]`.
        if block_size <= 16 {
            let mut stack_tokens = [spec.mask_token_id; 16];
            stack_tokens[0] = run.anchor;
            spec.scratch
                .write_validated_tokens(&stack_tokens[..block_size], vocab_size)
                .map_err(|e| GenerationError::Device(e.to_string()))?;
        } else {
            let mut block_tokens = vec![spec.mask_token_id; block_size];
            block_tokens[0] = run.anchor;
            spec.scratch
                .write_validated_tokens(&block_tokens, vocab_size)
                .map_err(|e| GenerationError::Device(e.to_string()))?;
        }

        let sample_cfg = is_stochastic.then(|| {
            let p = run.sampler.params();
            dflash2::DraftSampleConfig {
                temperature: p.temperature,
                top_k: p.top_k,
                top_p: p.top_p,
                min_p: p.min_p,
                seed: run.sampler.seed(),
                step_base,
            }
        });
        // Target verify executes the fixed `fixed_w = 1 + max_nodes` grid already
        // priced by `plan_1sync_single_lane`, so keep all paid candidates (`floor = 0.0`).
        let mut lane_desc = spec.build_gpu_tree_lane_desc(
            1,
            run.anchor,
            max_nodes,
            sel.positions,
            sample_cfg,
            suffix_match.as_ref(),
            0.0,
            1,
        );
        if self.mask_eos_on_ignore_eos && run.ignore_eos && !self.eos.is_empty() {
            let eos_mask: Vec<u32> = self.eos.iter().copied().collect();
            lane_desc = lane_desc.with_eos_mask(&eos_mask);
        }
        spec.gpu_tree_ws
            .as_mut()
            .expect("checked in can_use_1sync_tree_gpu")
            .write_lane_descs(&[lane_desc])
            .map_err(map_gpu_error)?;

        let ptc_opt = run.pending_tree_compaction.take();
        let spec_lane = run.spec_lane.as_mut().expect("checked above");
        let pending_commit = spec_lane.pending_commit.take();
        let shape = DraftSelectTreeShape::new(1, sel.positions, sel.candidates, is_stochastic)
            .map_err(map_gpu_error)?;

        let t_round = Instant::now();
        let mut snapshots = {
            let drafter = &spec.drafter;
            let scratch = &mut spec.scratch;
            let gpu_ws = spec
                .gpu_tree_ws
                .as_ref()
                .expect("checked in can_use_1sync_tree_gpu");
            let gpu_tree_bufs = Inkling2GpuTreeBuffers {
                verify_tokens: &gpu_ws.verify_tokens,
                verify_parent: &gpu_ws.verify_parent,
                verify_depths: &gpu_ws.verify_depths,
                verify_anc_masks: &gpu_ws.verify_anc_masks,
                verify_width: &gpu_ws.verify_width,
            };
            let spec_meta_buf = &gpu_ws.spec_meta;
            let mut gpu_lane = [Inkling2GpuTreeLane {
                session: &mut run.session,
                width: fixed_w,
                pending_compaction: ptc_opt.as_ref().map(|ptc| Inkling2GpuTreeCompaction {
                    snapshot: &ptc.snapshot,
                    accepted_rows: &ptc.accepted_rows,
                    capture_row_offset: ptc.capture_row_offset,
                }),
            }];
            let sampler = &mut run.sampler;
            self.model
                .forward_tree_batched_from_gpu_tree_with(
                    &mut gpu_lane,
                    gpu_tree_bufs,
                    |enc, vocab_ref, cap_plan| {
                        if let Some(c) = pending_commit {
                            let cap = cap_plan.ok_or_else(|| {
                                GpuError::Encode(
                                    "missing Inkling2 capture plan for 1-sync speculative commit"
                                        .to_owned(),
                                )
                            })?;
                            drafter
                                .encode_commit_captured_slots_small(
                                    enc,
                                    scratch,
                                    &mut spec_lane.context,
                                    cap.visit_ids(),
                                    cap.width(),
                                    cap.max_rows(),
                                    cap.slots(),
                                    c.slot_row_offset,
                                    c.rows,
                                    c.rotary_base,
                                )
                                .map_err(|e| GpuError::Encode(e.to_string()))?;
                        }
                        let vocab = TargetVocabulary::borrow_inkling2(vocab_ref);
                        drafter
                            .forward(
                                enc,
                                scratch,
                                &spec_lane.context,
                                &vocab,
                                snap_pos as u64,
                                block_size,
                            )
                            .map_err(|e| GpuError::Encode(e.to_string()))?;
                        drafter
                            .select_tree_scores(enc, scratch)
                            .map_err(|e| GpuError::Encode(e.to_string()))?;
                        encode_draft_select_tree(
                            enc,
                            shape,
                            gpu_ws.buffers(
                                &scratch.select_ids,
                                &scratch.select_unary,
                                &scratch.select_pairs,
                            ),
                        )
                    },
                    |enc, logits| {
                        if is_stochastic {
                            sampler.encode_spec_tree_reject_rows_from_gpu_meta(
                                enc,
                                logits,
                                0,
                                spec_meta_buf,
                                0,
                                fixed_w,
                                step_base,
                            )
                        } else {
                            sampler.encode_draw_rows(enc, logits, 0, fixed_w, step_base)
                        }
                    },
                )
                .map_err(map_model_error)?
        };
        let round_us = t_round.elapsed().as_secs_f64() * 1.0e6;
        #[cfg(test)]
        {
            self.decode_forward_count += 1;
            self.spec_1sync_steps += 1;
        }

        let snapshot = snapshots.pop().expect("one snapshot for single lane");
        let gpu_ws = spec
            .gpu_tree_ws
            .as_ref()
            .expect("checked in can_use_1sync_tree_gpu");
        let tree = InklingSpeculator::read_gpu_tree_from_ws(gpu_ws, 0, fixed_w);
        let actual_w = tree.width();
        let empty_eos = BTreeSet::new();
        let eos_stops = if run.ignore_eos {
            &empty_eos
        } else {
            &self.eos
        };

        let (accepted_rows, emitted, sampled_labels) = if is_stochastic {
            let outcomes = run
                .sampler
                .read_spec_tree_reject_outcomes_from_gpu_meta(actual_w)
                .map_err(map_gpu_error)?;
            let walk = crate::speculative::resolve_spec_tree_walk(&tree, &outcomes, eos_stops)?;
            let mut target_next = vec![0u32; actual_w];
            for (&row, &tok) in walk.accepted_rows.iter().zip(walk.emitted.iter()) {
                if row < target_next.len() {
                    target_next[row] = tok;
                }
            }
            let labels = InklingSpeculator::collect_sampled_labels_from_gpu_meta(
                gpu_ws,
                0,
                &tree,
                &walk.accepted_rows,
                &target_next,
            );
            (walk.accepted_rows, walk.emitted, labels)
        } else {
            let outcomes = run
                .sampler
                .read_draw_rows_outcomes(actual_w)
                .map_err(map_gpu_error)?;
            let mut target_next = Vec::with_capacity(actual_w);
            for (idx, res) in outcomes.into_iter().enumerate() {
                match res {
                    Ok(tok) => target_next.push(tok),
                    Err(GpuError::NoCandidates) if idx == 0 => {
                        return Err(GenerationError::NoCandidates);
                    }
                    Err(GpuError::NoCandidates) => target_next.push(tree.tokens[0]),
                    Err(other) => return Err(map_gpu_error(other)),
                }
            }
            let ver = verify_tree_greedy_with_stops(&tree, &target_next, StopIds::new(eos_stops));
            (ver.accepted_rows, ver.emitted_tokens, Vec::new())
        };

        let lookup_obs = suffix_match.as_ref().map_or_else(Vec::new, |m| {
            spec.collect_lookup_obs_from_selector_bufs(
                &spec.scratch.select_ids,
                &spec.scratch.select_unary,
                &spec.scratch.select_pairs,
                0,
                0,
                0,
                sel.positions,
                sel.candidates,
                m,
                &emitted,
                is_stochastic,
            )
        });
        spec.verify_budget
            .observe_step_with_contexts(&[fixed_w], &[snap_pos], round_us);
        let accepted_drafts = accepted_rows.len().saturating_sub(1);
        let max_depth = tree.depths.iter().copied().max().unwrap_or(0) as usize;
        spec.observe_1sync_accept(accepted_drafts, max_depth);
        run.observe_accept_rate(accepted_drafts, max_depth);
        run.spec_stats
            .record_round(true, false, fixed_w, emitted.len(), round_us);
        spec.observe_lookup_observations(&lookup_obs);
        if !sampled_labels.is_empty() {
            spec.observe_sampled_calibration_cycle(&sampled_labels);
        }

        let keep_inputs = accepted_rows.len();
        let is_contiguous_prefix = accepted_rows.iter().enumerate().all(|(idx, &r)| idx == r);
        if !is_contiguous_prefix {
            run.pending_tree_compaction = Some(PendingTreeCompaction {
                snapshot,
                accepted_rows,
                capture_row_offset: 0,
            });
        } else if keep_inputs < fixed_w {
            run.session
                .rewind_keep(&snapshot, keep_inputs)
                .map_err(map_model_error)?;
        }
        if let Some(lane) = &mut run.spec_lane {
            lane.defer_commit(0, keep_inputs, snap_pos as u64);
        }
        run.queued.extend(emitted);
        Ok(true)
    }

    fn try_step_batch_speculative_1sync(
        &mut self,
        active: &mut Vec<ActiveRun>,
        intake: &mut Option<&mut ContinuousIntake<'_>>,
        proposal_rooms: &[usize],
        all_remaining: &[Option<usize>],
        sample_cfgs: &[Option<dflash2::DraftSampleConfig>],
    ) -> Result<bool, GenerationError> {
        if !spec_1sync_enabled() {
            return Ok(false);
        }
        #[cfg(test)]
        if self.disable_1sync_for_test {
            return Ok(false);
        }
        let num_lanes = active.len();
        if num_lanes < 2 || proposal_rooms.contains(&0) {
            return Ok(false);
        }
        if !active
            .iter()
            .all(|r| r.sampler.is_greedy() || r.sampler.can_use_gpu_meta_tree_reject())
        {
            return Ok(false);
        }
        {
            let Some(spec) = self.speculator.as_mut() else {
                return Ok(false);
            };
            if !spec.can_use_1sync_tree_gpu(&self.model, num_lanes) {
                return Ok(false);
            }
            let sel = spec.drafter.selector_geometry();
            if !(sel.positions * sel.candidates).is_multiple_of(4) {
                return Ok(false);
            }
            let _ = spec.ensure_batch_scratch(self.model.device(), num_lanes)?;
        }

        // Flush any pending prefill commits, early checkpoints, or unaligned-arena compactions.
        for run in active.iter_mut() {
            if run.pending_prefill_spec.is_some() {
                Self::flush_run_pending_prefill_spec(&self.model, &self.speculator, run)?;
            }
            if run.should_flush_checkpoints_early(&self.speculator) {
                if let Some(ptc) = run.pending_tree_compaction.take() {
                    self.model
                        .compact_accepted_tree(&mut run.session, &ptc.snapshot, &ptc.accepted_rows)
                        .map_err(map_model_error)?;
                }
                Self::flush_run_pending_checkpoints(
                    &mut self.prefix_cache,
                    &self.speculator,
                    run,
                    false,
                );
            } else if run.pending_tree_compaction.is_some() && !run.session.has_sconv_arena() {
                if let Some(ptc) = run.pending_tree_compaction.take() {
                    self.model
                        .compact_accepted_tree(&mut run.session, &ptc.snapshot, &ptc.accepted_rows)
                        .map_err(map_model_error)?;
                }
            }
        }

        let spec = self.speculator.as_mut().expect("checked above");
        let block_size = spec.drafter.config().block_size;
        let sel = spec.drafter.selector_geometry();
        let snap_positions: Vec<usize> = active.iter().map(ActiveRun::logical_seq_len).collect();
        let step_bases: Vec<u64> = active.iter().map(|r| r.generated.len() as u64).collect();
        let is_stochastic_lane: Vec<bool> = sample_cfgs.iter().map(Option::is_some).collect();
        let any_stochastic = is_stochastic_lane.iter().any(|&s| s);

        let mut suffix_matches = Vec::with_capacity(num_lanes);
        let mut lookup_hints = Vec::with_capacity(num_lanes);
        let mut kv_tokens = Vec::with_capacity(num_lanes);
        let kv_format = self.model.kv_format();
        let base_cap_global = spec
            .verify_budget
            .max_candidate_proposals_per_lane(num_lanes)
            .min(DRAFT_SELECT_MAX_NODES);
        for (i, run) in active.iter().enumerate() {
            kv_tokens.push(snap_positions[i]);
            let wide_lookup_lim =
                (metal::nn::loop_ops::MAX_SHORTCONV_BATCHED_ROWS - 1).min(proposal_rooms[i]);
            let lookup_lim = DRAFT_SELECT_MAX_NODES.min(proposal_rooms[i]);
            let base_lcap = base_cap_global.min(lookup_lim).max(1);
            let (mut sm, _) = InklingSpeculator::select_lookup_match_for_tree(
                run.lookup_index.as_ready_or_empty(),
                run.anchor,
                wide_lookup_lim,
                base_lcap,
                is_stochastic_lane[i],
                &spec.lookup_acceptance,
            );
            let max_2sync_i = all_remaining[i].map_or(wide_lookup_lim, |rem| {
                rem.saturating_sub(1).min(wide_lookup_lim)
            });
            if spec.explicit_max_proposals.is_none()
                && max_2sync_i > DRAFT_SELECT_MAX_NODES
                && sm.as_ref().is_some_and(|m| {
                    spec.should_yield_1sync_to_wide_2sync(
                        num_lanes,
                        LookupChainHint {
                            match_tokens: m.match_tokens,
                            avail_len: m.proposals.len(),
                            is_stochastic: is_stochastic_lane[i],
                        },
                        max_2sync_i,
                        snap_positions[i],
                        kv_format,
                        run.accept_prob(),
                    )
                })
            {
                return Ok(false);
            }
            if let Some(m) = sm.as_mut() {
                m.proposals.truncate(lookup_lim);
                if self.mask_eos_on_ignore_eos && run.ignore_eos {
                    if let Some(cut) = m.proposals.iter().position(|t| self.eos.contains(t)) {
                        m.proposals.truncate(cut);
                    }
                    if m.proposals.is_empty() {
                        sm = None;
                    }
                }
            }
            let hint = sm.as_ref().map(|m| LookupChainHint {
                match_tokens: m.match_tokens,
                avail_len: m.proposals.len(),
                is_stochastic: is_stochastic_lane[i],
            });
            suffix_matches.push(sm);
            lookup_hints.push(hint);
        }

        let lane_probs: Vec<f32> = active.iter().map(ActiveRun::accept_prob).collect();
        let (max_nodes_per_lane, _marginal_cost_floors) = spec.plan_1sync_multi_lane(
            num_lanes,
            proposal_rooms,
            all_remaining,
            &kv_tokens,
            kv_format,
            &lookup_hints,
            Some(&lane_probs),
        );
        if max_nodes_per_lane.contains(&0) {
            return Ok(false);
        }
        let fixed_widths: Vec<usize> = max_nodes_per_lane.iter().map(|&n| 1 + n).collect();
        let mut lane_offsets = Vec::with_capacity(num_lanes);
        let mut total_rows = 0usize;
        for &w in &fixed_widths {
            lane_offsets.push(total_rows);
            total_rows += w;
        }
        let active_slots = max_nodes_per_lane
            .iter()
            .copied()
            .max()
            .unwrap_or(1)
            .clamp(1, sel.positions);

        let mask_id = spec.mask_token_id;
        let mut lane_tokens = Vec::with_capacity(num_lanes);
        let mut lane_descs = Vec::with_capacity(num_lanes);
        for (i, run) in active.iter().enumerate() {
            let mut toks = vec![mask_id; block_size];
            toks[0] = run.anchor;
            lane_tokens.push(toks);
            let mut desc = spec.build_gpu_tree_lane_desc(
                num_lanes,
                run.anchor,
                max_nodes_per_lane[i],
                active_slots,
                sample_cfgs[i],
                suffix_matches[i].as_ref(),
                0.0,
                1,
            );
            if self.mask_eos_on_ignore_eos && run.ignore_eos && !self.eos.is_empty() {
                let eos_mask: Vec<u32> = self.eos.iter().copied().collect();
                desc = desc.with_eos_mask(&eos_mask);
            }
            lane_descs.push(desc);
        }
        spec.gpu_tree_ws
            .as_mut()
            .expect("checked in can_use_1sync_tree_gpu")
            .write_lane_descs(&lane_descs)
            .map_err(map_gpu_error)?;

        let taken_ptcs: Vec<Option<PendingTreeCompaction>> = active
            .iter_mut()
            .map(|r| r.pending_tree_compaction.take())
            .collect();
        let shape =
            DraftSelectTreeShape::new(num_lanes, sel.positions, sel.candidates, any_stochastic)
                .map_err(map_gpu_error)?;

        let t_round = Instant::now();
        let snapshots = {
            let mut gpu_tree_lanes = Vec::with_capacity(num_lanes);
            let mut batch_lanes = Vec::with_capacity(num_lanes);
            let mut samplers = Vec::with_capacity(num_lanes);
            for (i, run) in active.iter_mut().enumerate() {
                let slane = run.spec_lane.as_mut().expect("checked above");
                let pending_commit = slane.pending_commit.take().map(|c| PendingCommitSpec {
                    slot_row_offset: c.slot_row_offset,
                    rows: c.rows,
                    rotary_base: c.rotary_base,
                });
                batch_lanes.push(BatchDraftLane {
                    context: &mut slane.context,
                    pending_commit,
                    tokens: &lane_tokens[i],
                    rotary_position: snap_positions[i] as u64,
                    allow_vocab_subset: false,
                });
                gpu_tree_lanes.push(Inkling2GpuTreeLane {
                    session: &mut run.session,
                    width: fixed_widths[i],
                    pending_compaction: taken_ptcs[i].as_ref().map(|ptc| {
                        Inkling2GpuTreeCompaction {
                            snapshot: &ptc.snapshot,
                            accepted_rows: &ptc.accepted_rows,
                            capture_row_offset: ptc.capture_row_offset,
                        }
                    }),
                });
                samplers.push(&mut run.sampler);
            }

            let drafter = &spec.drafter;
            let qwen_capture = &spec.qwen_capture;
            let bs = spec.batch_scratch.as_mut().expect("allocated above");
            let prepared = {
                let vocab = TargetVocabulary::borrow_inkling2(self.model.vocabulary_ref());
                drafter
                    .prepare_batch_tree_scores(bs, &mut [], &mut batch_lanes, &vocab, active_slots)
                    .map_err(|e| GenerationError::Device(e.to_string()))?
            };
            let gpu_ws = spec
                .gpu_tree_ws
                .as_ref()
                .expect("checked in can_use_1sync_tree_gpu");
            let gpu_tree_bufs = Inkling2GpuTreeBuffers {
                verify_tokens: &gpu_ws.verify_tokens,
                verify_parent: &gpu_ws.verify_parent,
                verify_depths: &gpu_ws.verify_depths,
                verify_anc_masks: &gpu_ws.verify_anc_masks,
                verify_width: &gpu_ws.verify_width,
            };
            let spec_meta_buf = &gpu_ws.spec_meta;

            self.model
                .forward_tree_batched_from_gpu_tree_with(
                    &mut gpu_tree_lanes,
                    gpu_tree_bufs,
                    |enc, vocab_ref, _cap_plan| {
                        let vocab = TargetVocabulary::borrow_inkling2(vocab_ref);
                        drafter
                            .encode_batch_tree_scores(
                                enc,
                                bs,
                                &prepared,
                                Some(qwen_capture),
                                &mut [],
                                &mut batch_lanes,
                                &vocab,
                                "try_step_batch_speculative_1sync",
                            )
                            .map_err(|e| GpuError::Encode(e.to_string()))?;
                        encode_draft_select_tree(
                            enc,
                            shape,
                            gpu_ws.buffers(&bs.select_ids, &bs.select_unary, &bs.select_pairs),
                        )
                    },
                    |enc, logits| {
                        for i in 0..num_lanes {
                            if is_stochastic_lane[i] {
                                samplers[i].encode_spec_tree_reject_rows_from_gpu_meta(
                                    enc,
                                    logits,
                                    lane_offsets[i],
                                    spec_meta_buf,
                                    SpecTreeRejectMeta::lane_byte_offset(i),
                                    fixed_widths[i],
                                    step_bases[i],
                                )?;
                            } else {
                                samplers[i].encode_draw_rows(
                                    enc,
                                    logits,
                                    lane_offsets[i],
                                    fixed_widths[i],
                                    step_bases[i],
                                )?;
                            }
                        }
                        Ok(())
                    },
                )
                .map_err(map_model_error)?
        };
        let round_us = t_round.elapsed().as_secs_f64() * 1.0e6;
        #[cfg(test)]
        {
            self.decode_forward_count += 1;
            self.spec_1sync_steps += 1;
        }

        let mut failed_lanes: Vec<(usize, GenerationError)> = Vec::new();
        let mut all_sampled_labels = Vec::new();
        let mut all_lookup_obs = Vec::new();
        let mut accepted_rows_all: Vec<Option<Vec<usize>>> = vec![None; num_lanes];
        let mut emitted_all: Vec<Option<Vec<u32>>> = vec![None; num_lanes];
        let mut max_depths_all: Vec<usize> = vec![0; num_lanes];
        let mut lane_accept_obs: Vec<(usize, usize)> = Vec::with_capacity(num_lanes);

        {
            let spec = self.speculator.as_ref().expect("checked above");
            let gpu_ws = spec
                .gpu_tree_ws
                .as_ref()
                .expect("checked in can_use_1sync_tree_gpu");
            let bs = spec.batch_scratch.as_ref().expect("allocated above");
            let id_stride = sel.positions * sel.candidates * 4;
            let pair_stride = id_stride * sel.candidates;
            for i in 0..num_lanes {
                let tree = InklingSpeculator::read_gpu_tree_from_ws(gpu_ws, i, fixed_widths[i]);
                let actual_w = tree.width();
                let max_depth = tree.depths.iter().copied().max().unwrap_or(0) as usize;
                max_depths_all[i] = max_depth;
                let eos_stops = self.effective_eos(active[i].ignore_eos);
                if is_stochastic_lane[i] {
                    let outcomes = match active[i]
                        .sampler
                        .read_spec_tree_reject_outcomes_from_gpu_meta(actual_w)
                    {
                        Ok(o) => o,
                        Err(e) => {
                            failed_lanes.push((i, map_gpu_error(e)));
                            continue;
                        }
                    };
                    let walk = match crate::speculative::resolve_spec_tree_walk(
                        &tree, &outcomes, eos_stops,
                    ) {
                        Ok(w) => w,
                        Err(e) => {
                            failed_lanes.push((i, e));
                            continue;
                        }
                    };
                    let mut target_next = vec![0u32; actual_w];
                    for (&row, &tok) in walk.accepted_rows.iter().zip(walk.emitted.iter()) {
                        if row < target_next.len() {
                            target_next[row] = tok;
                        }
                    }
                    all_sampled_labels.extend(
                        InklingSpeculator::collect_sampled_labels_from_gpu_meta(
                            gpu_ws,
                            i,
                            &tree,
                            &walk.accepted_rows,
                            &target_next,
                        ),
                    );
                    if let Some(m) = suffix_matches[i].as_ref() {
                        all_lookup_obs.extend(spec.collect_lookup_obs_from_selector_bufs(
                            &bs.select_ids,
                            &bs.select_unary,
                            &bs.select_pairs,
                            i * id_stride,
                            i * id_stride,
                            i * pair_stride,
                            active_slots,
                            sel.candidates,
                            m,
                            &walk.emitted,
                            true,
                        ));
                    }
                    lane_accept_obs.push((walk.accepted_rows.len().saturating_sub(1), max_depth));
                    accepted_rows_all[i] = Some(walk.accepted_rows);
                    emitted_all[i] = Some(walk.emitted);
                } else {
                    let outcomes = match active[i].sampler.read_draw_rows_outcomes(actual_w) {
                        Ok(o) => o,
                        Err(e) => {
                            failed_lanes.push((i, map_gpu_error(e)));
                            continue;
                        }
                    };
                    let mut target_next = Vec::with_capacity(actual_w);
                    let mut failed_first = false;
                    let mut fatal_err: Option<GenerationError> = None;
                    for (r_idx, res) in outcomes.into_iter().enumerate() {
                        match res {
                            Ok(tok) => target_next.push(tok),
                            Err(GpuError::NoCandidates) if r_idx == 0 => {
                                failed_first = true;
                                break;
                            }
                            Err(GpuError::NoCandidates) => target_next.push(tree.tokens[0]),
                            Err(other) => {
                                fatal_err = Some(map_gpu_error(other));
                                break;
                            }
                        }
                    }
                    if let Some(err) = fatal_err {
                        failed_lanes.push((i, err));
                        continue;
                    }
                    if failed_first || target_next.len() < actual_w {
                        failed_lanes.push((i, GenerationError::NoCandidates));
                        continue;
                    }
                    let ver =
                        verify_tree_greedy_with_stops(&tree, &target_next, StopIds::new(eos_stops));
                    if let Some(m) = suffix_matches[i].as_ref() {
                        all_lookup_obs.extend(spec.collect_lookup_obs_from_selector_bufs(
                            &bs.select_ids,
                            &bs.select_unary,
                            &bs.select_pairs,
                            i * id_stride,
                            i * id_stride,
                            i * pair_stride,
                            active_slots,
                            sel.candidates,
                            m,
                            &ver.emitted_tokens,
                            false,
                        ));
                    }
                    lane_accept_obs.push((ver.accepted_rows.len().saturating_sub(1), max_depth));
                    accepted_rows_all[i] = Some(ver.accepted_rows);
                    emitted_all[i] = Some(ver.emitted_tokens);
                }
            }
        }

        if let Some(spec) = &mut self.speculator {
            spec.verify_budget
                .observe_step_with_contexts(&fixed_widths, &snap_positions, round_us);
            for &(accepted, depth) in &lane_accept_obs {
                spec.observe_1sync_accept(accepted, depth);
            }
            if !all_sampled_labels.is_empty() {
                spec.observe_sampled_calibration_cycle(&all_sampled_labels);
            }
            spec.observe_lookup_observations(&all_lookup_obs);
        }

        let mut snapshots_iter: Vec<Option<inkling2::Inkling2GpuSnapshot>> =
            snapshots.into_iter().map(Some).collect();
        for (i, run) in active.iter_mut().enumerate() {
            if let Some(acc_rows) = accepted_rows_all[i].take() {
                let fixed_w = fixed_widths[i];
                let keep_len = acc_rows.len();
                let accepted_drafts = keep_len.saturating_sub(1);
                run.observe_accept_rate(accepted_drafts, max_depths_all[i]);
                let emitted_len = emitted_all[i].as_ref().map_or(keep_len, Vec::len);
                run.spec_stats
                    .record_round(true, false, fixed_w, emitted_len, round_us);
                let is_contiguous_prefix = acc_rows.iter().enumerate().all(|(idx, &r)| idx == r);
                let snap = snapshots_iter[i].take().expect("one snapshot per lane");
                if !is_contiguous_prefix {
                    run.pending_tree_compaction = Some(PendingTreeCompaction {
                        snapshot: snap,
                        accepted_rows: acc_rows,
                        capture_row_offset: lane_offsets[i],
                    });
                } else if keep_len < fixed_w {
                    run.session
                        .rewind_keep(&snap, keep_len)
                        .map_err(map_model_error)?;
                }
                if let Some(emitted) = emitted_all[i].take() {
                    if let Some(slane) = &mut run.spec_lane {
                        slane.defer_commit(lane_offsets[i], keep_len, snap_positions[i] as u64);
                    }
                    run.queued.extend(emitted);
                }
            }
        }

        for (idx, err) in failed_lanes.into_iter().rev() {
            let run = active.remove(idx);
            self.fail_active_run(run, err, intake);
        }
        #[cfg(all(test, feature = "device-tests"))]
        {
            self.speculative_batch_steps += 1;
        }
        Ok(true)
    }

    fn step_single_speculative(&mut self, run: &mut ActiveRun) -> Result<(), GenerationError> {
        let _ = run.lookup_index.poll_ready();
        if let Some(mut pspec) = run.pending_prefill_spec.take() {
            let expected_seq = pspec
                .chunk_start
                .saturating_add(pspec.chunk_len)
                .saturating_add(pspec.extra_rows);
            let rem_room = run
                .max_tokens
                .map_or(usize::MAX, |m| m.saturating_sub(run.generated.len()));
            let max_cap = self.model.capture_plan().map_or(0, |c| c.max_rows());
            if pspec.extra_rows == 0
                && run.session.seq_len() == expected_seq
                && rem_room >= 2
                && expected_seq.saturating_add(2) <= self.info.context
                && pspec.chunk_len.saturating_add(2) <= max_cap
                && run.chat_adapter.is_some()
                && run.job.request.enable_thinking != Some(false)
                && self.specials.message_model == Some(run.anchor)
                && run.sampler.is_greedy()
                && run.sampler.can_batch_rows()
            {
                if let Some(think_id) = self
                    .specials
                    .content_thinking
                    .filter(|id| !self.eos.contains(id))
                {
                    let pair = [run.anchor, think_id];
                    let step_base = run.generated.len() as u64;
                    let snap = run.session.snapshot_for_draft(2);
                    self.model.set_capture_row_offset(pspec.chunk_len);
                    let t_verify = Instant::now();
                    let fwd_res = {
                        let mut batch_lane = [Inkling2BatchLane {
                            session: &mut run.session,
                            tokens: &pair,
                        }];
                        let sampler = &mut run.sampler;
                        self.model
                            .forward_lanes_with(&mut batch_lane, |enc, logits| {
                                sampler.encode_draw_rows(enc, logits, 0, 2, step_base)
                            })
                    };
                    self.model.set_capture_row_offset(0);
                    fwd_res.map_err(map_model_error)?;
                    let verify_us = t_verify.elapsed().as_secs_f64() * 1.0e6;
                    if let Some(spec) = &mut self.speculator {
                        spec.verify_budget.observe_step(1, 2, verify_us);
                    }
                    #[cfg(test)]
                    {
                        self.decode_forward_count += 1;
                    }
                    let mut outcomes = run
                        .sampler
                        .read_draw_rows_outcomes(2)
                        .map_err(map_gpu_error)?
                        .into_iter();
                    let d0 = match outcomes.next() {
                        Some(Ok(t)) => t,
                        Some(Err(GpuError::NoCandidates)) | None => {
                            return Err(GenerationError::NoCandidates);
                        }
                        Some(Err(other)) => return Err(map_gpu_error(other)),
                    };
                    if d0 == think_id {
                        if let Some(Ok(d1)) = outcomes.next() {
                            pspec.extra_rows = 2;
                            run.pending_prefill_spec = Some(pspec);
                            run.queued.push_back(d0);
                            run.queued.push_back(d1);
                            return Ok(());
                        }
                    }
                    run.session.rewind_keep(&snap, 1).map_err(map_model_error)?;
                    pspec.extra_rows = 1;
                    run.pending_prefill_spec = Some(pspec);
                    run.queued.push_back(d0);
                    return Ok(());
                }
            }
            if pspec.extra_rows == 0
                && (self.speculator.is_none() || run.spec_lane.is_none())
                && rem_room >= 1
                && expected_seq < self.info.context
                && pspec
                    .chunk_len
                    .saturating_add(pspec.extra_rows)
                    .saturating_add(1)
                    <= max_cap
                && run.session.seq_len() == expected_seq
            {
                let anchor = run.anchor;
                let step_base = run.generated.len() as u64;
                let cap_off = pspec.chunk_len.saturating_add(pspec.extra_rows);
                self.model.set_capture_row_offset(cap_off);
                let t_verify = Instant::now();
                let fwd_res = {
                    let mut batch_lane = [Inkling2BatchLane {
                        session: &mut run.session,
                        tokens: std::slice::from_ref(&anchor),
                    }];
                    let sampler = &mut run.sampler;
                    self.model
                        .forward_lanes_with(&mut batch_lane, |enc, logits| {
                            sampler.encode_row(enc, logits, 0, step_base)
                        })
                };
                self.model.set_capture_row_offset(0);
                fwd_res.map_err(map_model_error)?;
                let verify_us = t_verify.elapsed().as_secs_f64() * 1.0e6;
                if let Some(spec) = &mut self.speculator {
                    spec.verify_budget.observe_step(1, 1, verify_us);
                }
                #[cfg(test)]
                {
                    self.decode_forward_count += 1;
                }
                let tok = run.sampler.chosen().map_err(map_gpu_error)?;
                pspec.extra_rows += 1;
                run.pending_prefill_spec = Some(pspec);
                run.queued.push_back(tok);
                return Ok(());
            }
            run.pending_prefill_spec = Some(pspec);
            Self::flush_run_pending_prefill_spec(&self.model, &self.speculator, run)?;
        }
        if run.should_flush_checkpoints_early(&self.speculator) {
            if let Some(ptc) = run.pending_tree_compaction.take() {
                self.model
                    .compact_accepted_tree(&mut run.session, &ptc.snapshot, &ptc.accepted_rows)
                    .map_err(map_model_error)?;
            }
            Self::flush_run_pending_checkpoints(
                &mut self.prefix_cache,
                &self.speculator,
                run,
                false,
            );
        }
        let context_limit = self.info.context;
        let snap_pos = run.logical_seq_len();
        let context_room = context_limit - snap_pos;
        let remaining_opt = run
            .max_tokens
            .map(|m| m.saturating_sub(run.generated.len()));
        let output_room = remaining_opt.unwrap_or(usize::MAX);
        let max_spec_proposals = context_room.min(output_room).saturating_sub(1);

        let was_synced = run
            .spec_lane
            .as_ref()
            .is_some_and(|l| l.synced_len() == snap_pos);
        if !was_synced {
            if let Some(ptc) = run.pending_tree_compaction.take() {
                self.model
                    .compact_accepted_tree(&mut run.session, &ptc.snapshot, &ptc.accepted_rows)
                    .map_err(map_model_error)?;
            }
            if let Some(lane) = &mut run.spec_lane {
                lane.reset();
            }
        }

        let step_base = run.generated.len() as u64;

        let use_tree = spec_tree_enabled()
            && self.model.device().supports_moe_tensor_gemm()
            && self
                .speculator
                .as_ref()
                .is_some_and(|s| s.tree_verify_supported)
            && run.sampler.can_batch_rows();

        let use_sampled_chain = !use_tree
            && !run.sampler.is_greedy()
            && run.sampler.can_batch_rows()
            && self.speculator.is_some();
        if use_sampled_chain && was_synced && max_spec_proposals >= 1 {
            let ptc_opt = run.pending_tree_compaction.take();
            let p = run.sampler.params();
            let cfg = dflash2::DraftSampleConfig {
                temperature: p.temperature,
                top_k: p.top_k,
                top_p: p.top_p,
                min_p: p.min_p,
                seed: run.sampler.seed(),
                step_base,
            };
            let drafted_chain = if let (Some(spec), Some(lane)) =
                (&mut self.speculator, &mut run.spec_lane)
            {
                spec.draft_single_sampled_chain(
                    &self.model,
                    &mut run.session,
                    ptc_opt,
                    lane,
                    run.anchor,
                    snap_pos as u64,
                    max_spec_proposals,
                    cfg,
                )?
            } else {
                if let Some(ptc) = ptc_opt {
                    self.model
                        .compact_accepted_tree(&mut run.session, &ptc.snapshot, &ptc.accepted_rows)
                        .map_err(map_model_error)?;
                }
                None
            };
            if let Some(chain) = drafted_chain {
                let chain_tokens = chain.tokens();
                let w = chain_tokens.len();
                let spec_steps = to_spec_draft_steps(&chain);
                let snapshot = run.session.snapshot_for_draft(w);
                let t_verify = Instant::now();
                {
                    let mut batch_lane = [Inkling2BatchLane {
                        session: &mut run.session,
                        tokens: &chain_tokens,
                    }];
                    let sampler = &mut run.sampler;
                    self.model
                        .forward_lanes_with(&mut batch_lane, |enc, logits| {
                            sampler.encode_spec_reject_rows(enc, logits, 0, &spec_steps, step_base)
                        })
                        .map_err(map_model_error)?;
                }
                let verify_us = t_verify.elapsed().as_secs_f64() * 1.0e6;
                #[cfg(test)]
                {
                    self.decode_forward_count += 1;
                }
                let (outcomes, bonus) = run
                    .sampler
                    .read_spec_reject_outcomes(&spec_steps)
                    .map_err(map_gpu_error)?;
                let eos_stops = self.effective_eos(run.ignore_eos);
                let (emitted, keep_inputs) =
                    resolve_spec_reject_chain(&outcomes, bonus, eos_stops)?;
                if let Some(spec) = &mut self.speculator {
                    spec.verify_budget
                        .observe_step_with_contexts(&[w], &[snap_pos], verify_us);
                }
                run.spec_stats
                    .record_round(false, true, w, emitted.len(), verify_us);
                if keep_inputs < w {
                    run.session
                        .rewind_keep(&snapshot, keep_inputs)
                        .map_err(map_model_error)?;
                }
                if let Some(lane) = &mut run.spec_lane {
                    lane.defer_commit(0, keep_inputs, snap_pos as u64);
                }
                run.queued.extend(emitted);
                return Ok(());
            }
        }

        if use_tree && was_synced && max_spec_proposals >= 1 {
            if self.try_step_single_speculative_1sync(
                run,
                snap_pos,
                max_spec_proposals,
                remaining_opt,
                step_base,
            )? {
                return Ok(());
            }
            let ptc_opt = run.pending_tree_compaction.take();
            let sample_cfg = (!run.sampler.is_greedy()).then(|| {
                let p = run.sampler.params();
                dflash2::DraftSampleConfig {
                    temperature: p.temperature,
                    top_k: p.top_k,
                    top_p: p.top_p,
                    min_p: p.min_p,
                    seed: run.sampler.seed(),
                    step_base,
                }
            });
            let drafted = if let (Some(spec), Some(lane)) =
                (&mut self.speculator, &mut run.spec_lane)
            {
                spec.draft_single_scored_tree(
                    &self.model,
                    &mut run.session,
                    ptc_opt,
                    lane,
                    run.anchor,
                    snap_pos as u64,
                    &run.all_tokens,
                    run.lookup_index.as_ready_or_empty(),
                    max_spec_proposals,
                    remaining_opt,
                    1,
                    sample_cfg,
                )?
            } else {
                if let Some(ptc) = ptc_opt {
                    self.model
                        .compact_accepted_tree(&mut run.session, &ptc.snapshot, &ptc.accepted_rows)
                        .map_err(map_model_error)?;
                }
                None
            };
            match drafted {
                Some(InklingDraftedTree::Stochastic { sampled }) => {
                    let w = sampled.width();
                    let is_linear_tree = sampled.is_chain();
                    let spec_nodes = crate::speculative::to_spec_tree_nodes(&sampled);
                    let tree_steps: Vec<u64> = sampled
                        .tree
                        .depths
                        .iter()
                        .map(|&d| step_base + u64::from(d))
                        .collect();
                    let snapshot = run.session.snapshot_for_draft(w);
                    let t_verify = Instant::now();
                    if is_linear_tree {
                        let mut batch_lane = [Inkling2BatchLane {
                            session: &mut run.session,
                            tokens: &sampled.tree.tokens,
                        }];
                        let sampler = &mut run.sampler;
                        self.model
                            .forward_lanes_with(&mut batch_lane, |enc, logits| {
                                sampler.encode_spec_tree_reject_rows(
                                    enc,
                                    logits,
                                    0,
                                    &spec_nodes,
                                    &tree_steps,
                                )
                            })
                            .map_err(map_model_error)?;
                    } else {
                        let mut tree_lane = [Inkling2TreeLane {
                            session: &mut run.session,
                            tokens: &sampled.tree.tokens,
                            parent: &sampled.tree.parent,
                        }];
                        let sampler = &mut run.sampler;
                        self.model
                            .forward_trees_with(&mut tree_lane, |enc, logits| {
                                sampler.encode_spec_tree_reject_rows(
                                    enc,
                                    logits,
                                    0,
                                    &spec_nodes,
                                    &tree_steps,
                                )
                            })
                            .map_err(map_model_error)?;
                    }
                    let verify_us = t_verify.elapsed().as_secs_f64() * 1.0e6;
                    #[cfg(test)]
                    {
                        self.decode_forward_count += 1;
                    }

                    let outcomes = run
                        .sampler
                        .read_spec_tree_reject_outcomes(&spec_nodes)
                        .map_err(map_gpu_error)?;
                    let eos_stops = self.effective_eos(run.ignore_eos);
                    let walk = crate::speculative::resolve_spec_tree_walk(
                        &sampled.tree,
                        &outcomes,
                        eos_stops,
                    )?;
                    run.spec_stats
                        .record_round(false, true, w, walk.emitted.len(), verify_us);
                    if let Some(spec) = &mut self.speculator {
                        spec.verify_budget
                            .observe_step_with_contexts(&[w], &[snap_pos], verify_us);
                        let lookup_obs = sampled.collect_lookup_observations(&walk.emitted);
                        spec.observe_lookup_observations(&lookup_obs);
                        let mut target_next = vec![0u32; w];
                        for (&row, &tok) in walk.accepted_rows.iter().zip(walk.emitted.iter()) {
                            if row < target_next.len() {
                                target_next[row] = tok;
                            }
                        }
                        let sampled_labels =
                            sampled.collect_labels(&walk.accepted_rows, &target_next);
                        if !sampled_labels.is_empty() {
                            spec.observe_sampled_calibration_cycle(&sampled_labels);
                        }
                    }

                    let keep_inputs = walk.accepted_rows.len();
                    let is_contiguous_prefix = walk
                        .accepted_rows
                        .iter()
                        .enumerate()
                        .all(|(idx, &r)| idx == r);
                    if !is_contiguous_prefix {
                        run.pending_tree_compaction = Some(PendingTreeCompaction {
                            snapshot,
                            accepted_rows: walk.accepted_rows,
                            capture_row_offset: 0,
                        });
                    } else if keep_inputs < w {
                        run.session
                            .rewind_keep(&snapshot, keep_inputs)
                            .map_err(map_model_error)?;
                    }
                    if let Some(lane) = &mut run.spec_lane {
                        lane.defer_commit(0, keep_inputs, snap_pos as u64);
                    }
                    run.queued.extend(walk.emitted);
                    return Ok(());
                }
                Some(InklingDraftedTree::Greedy {
                    scored: scored_opt,
                    tree,
                    new_to_raw,
                }) => {
                    let w = tree.width();
                    let is_linear_tree = tree
                        .parent
                        .iter()
                        .enumerate()
                        .all(|(idx, &p)| p == idx as i32 - 1);
                    let snapshot = run.session.snapshot_for_draft(w);
                    let t_verify = Instant::now();
                    if is_linear_tree {
                        let mut batch_lane = [Inkling2BatchLane {
                            session: &mut run.session,
                            tokens: &tree.tokens,
                        }];
                        let sampler = &mut run.sampler;
                        self.model
                            .forward_lanes_with(&mut batch_lane, |enc, logits| {
                                sampler.encode_draw_rows(enc, logits, 0, w, step_base)
                            })
                            .map_err(map_model_error)?;
                    } else {
                        let mut tree_lane = [Inkling2TreeLane {
                            session: &mut run.session,
                            tokens: &tree.tokens,
                            parent: &tree.parent,
                        }];
                        let tree_steps: Vec<u64> =
                            tree.depths.iter().map(|&d| step_base + d as u64).collect();
                        let sampler = &mut run.sampler;
                        self.model
                            .forward_trees_with(&mut tree_lane, |enc, logits| {
                                sampler.encode_draw_rows_with_steps(enc, logits, 0, &tree_steps)
                            })
                            .map_err(map_model_error)?;
                    }
                    let verify_us = t_verify.elapsed().as_secs_f64() * 1.0e6;
                    #[cfg(test)]
                    {
                        self.decode_forward_count += 1;
                    }

                    let outcomes = run
                        .sampler
                        .read_draw_rows_outcomes(w)
                        .map_err(map_gpu_error)?;
                    let mut target_next = Vec::with_capacity(w);
                    for (idx, res) in outcomes.into_iter().enumerate() {
                        match res {
                            Ok(tok) => target_next.push(tok),
                            Err(GpuError::NoCandidates) if idx == 0 => {
                                return Err(GenerationError::NoCandidates);
                            }
                            Err(GpuError::NoCandidates) => {
                                target_next.push(tree.tokens[0]);
                            }
                            Err(other) => return Err(map_gpu_error(other)),
                        }
                    }
                    let ver = verify_tree_greedy_with_stops(
                        &tree,
                        &target_next,
                        StopIds::new(self.effective_eos(run.ignore_eos)),
                    );
                    run.spec_stats.record_round(
                        false,
                        true,
                        w,
                        ver.emitted_tokens.len(),
                        verify_us,
                    );
                    if let Some(spec) = &mut self.speculator {
                        spec.verify_budget
                            .observe_step_with_contexts(&[w], &[snap_pos], verify_us);
                        if let Some(scored) = &scored_opt {
                            let labels = scored.collect_labels(
                                &tree,
                                &new_to_raw,
                                &ver.accepted_rows,
                                &target_next,
                            );
                            spec.observe_single_lane_calibration_cycle(&labels);
                            let lookup_obs =
                                scored.collect_lookup_observations(&ver.emitted_tokens, false);
                            spec.observe_lookup_observations(&lookup_obs);
                        } else {
                            spec.observe_lookup_observations(&[]);
                        }
                    }

                    let keep_inputs = ver.accepted_rows.len();
                    let is_contiguous_prefix = ver
                        .accepted_rows
                        .iter()
                        .enumerate()
                        .all(|(idx, &r)| idx == r);
                    if !is_contiguous_prefix {
                        run.pending_tree_compaction = Some(PendingTreeCompaction {
                            snapshot,
                            accepted_rows: ver.accepted_rows,
                            capture_row_offset: 0,
                        });
                    } else if keep_inputs < w {
                        run.session
                            .rewind_keep(&snapshot, keep_inputs)
                            .map_err(map_model_error)?;
                    }
                    if let Some(lane) = &mut run.spec_lane {
                        lane.defer_commit(0, keep_inputs, snap_pos as u64);
                    }
                    run.queued.extend(ver.emitted_tokens);
                    return Ok(());
                }
                None => {}
            }

            // `draft_single_scored_tree` already flushed any pending compaction + commit and chose 1-row decode:
            let anchor = run.anchor;
            let t_verify = Instant::now();
            {
                let mut batch_lane = [Inkling2BatchLane {
                    session: &mut run.session,
                    tokens: std::slice::from_ref(&anchor),
                }];
                let sampler = &mut run.sampler;
                self.model
                    .forward_lanes_with(&mut batch_lane, |enc, logits| {
                        sampler.encode_row(enc, logits, 0, step_base)
                    })
                    .map_err(map_model_error)?;
            }
            let verify_us = t_verify.elapsed().as_secs_f64() * 1.0e6;
            if let Some(spec) = &mut self.speculator {
                spec.verify_budget
                    .observe_step_with_contexts(&[1], &[snap_pos], verify_us);
            }
            #[cfg(test)]
            {
                self.decode_forward_count += 1;
            }
            let tok = run.sampler.chosen().map_err(map_gpu_error)?;
            if let Some(lane) = &mut run.spec_lane {
                lane.defer_commit(0, 1, snap_pos as u64);
            }
            run.queued.push_back(tok);
            return Ok(());
        }

        if let Some(ptc) = run.pending_tree_compaction.take() {
            if let Some(spec) = &mut self.speculator {
                let mut single = [inkling2::Inkling2TreeCompaction {
                    session: &mut run.session,
                    snapshot: &ptc.snapshot,
                    accepted_rows: &ptc.accepted_rows,
                    capture_row_offset: ptc.capture_row_offset,
                }];
                let mut no_lanes: [&mut InklingSpecLane; 0] = [];
                spec.flush_compactions_and_pending_lanes(&self.model, &mut single, &mut no_lanes)?;
            } else {
                self.model
                    .compact_accepted_tree(&mut run.session, &ptc.snapshot, &ptc.accepted_rows)
                    .map_err(map_model_error)?;
            }
        }

        let use_calibrated_chain = run.sampler.can_batch_rows()
            && self
                .speculator
                .as_ref()
                .is_some_and(|s| s.confidence_threshold.is_none());
        let (proposals, step_logits) = if was_synced && max_spec_proposals >= 1 {
            if let (Some(spec), Some(lane)) = (&mut self.speculator, &mut run.spec_lane) {
                if use_calibrated_chain {
                    spec.draft_calibrated_single_lane(
                        &self.model,
                        lane,
                        run.anchor,
                        snap_pos as u64,
                        &run.all_tokens,
                        run.lookup_index.as_ready_or_empty(),
                        max_spec_proposals,
                        remaining_opt,
                    )?
                } else {
                    let toks = spec.draft_single_lane(
                        &self.model,
                        lane,
                        run.anchor,
                        snap_pos as u64,
                        &run.all_tokens,
                        run.lookup_index.as_ready_or_empty(),
                        max_spec_proposals,
                    )?;
                    (toks, Vec::new())
                }
            } else {
                (Vec::new(), Vec::new())
            }
        } else {
            if let (Some(spec), Some(lane)) = (&mut self.speculator, &mut run.spec_lane) {
                let mut slice = [lane];
                spec.flush_pending_lanes(&self.model, &mut slice)?;
            }
            (Vec::new(), Vec::new())
        };

        if proposals.is_empty() {
            let anchor = run.anchor;
            let t_verify = Instant::now();
            {
                let mut batch_lane = [Inkling2BatchLane {
                    session: &mut run.session,
                    tokens: std::slice::from_ref(&anchor),
                }];
                let sampler = &mut run.sampler;
                self.model
                    .forward_lanes_with(&mut batch_lane, |enc, logits| {
                        sampler.encode_row(enc, logits, 0, step_base)
                    })
                    .map_err(map_model_error)?;
            }
            let verify_us = t_verify.elapsed().as_secs_f64() * 1.0e6;
            if let Some(spec) = &mut self.speculator {
                spec.verify_budget
                    .observe_step_with_contexts(&[1], &[snap_pos], verify_us);
            }
            #[cfg(test)]
            {
                self.decode_forward_count += 1;
            }
            let tok = run.sampler.chosen().map_err(map_gpu_error)?;
            if was_synced {
                if let Some(lane) = &mut run.spec_lane {
                    lane.defer_commit(0, 1, snap_pos as u64);
                }
            }
            run.queued.push_back(tok);
            return Ok(());
        }

        let mut verify_input = Vec::with_capacity(1 + proposals.len());
        verify_input.push(run.anchor);
        verify_input.extend_from_slice(&proposals);
        let w = verify_input.len();
        let snapshot = run.session.snapshot_for_draft(w);
        let can_batch = run.sampler.can_batch_rows();

        let t_verify = Instant::now();
        {
            let mut batch_lane = [Inkling2BatchLane {
                session: &mut run.session,
                tokens: &verify_input,
            }];
            let sampler = &mut run.sampler;
            self.model
                .forward_lanes_with(&mut batch_lane, |enc, logits| {
                    if can_batch {
                        sampler.encode_draw_rows(enc, logits, 0, w, step_base)
                    } else {
                        Ok(())
                    }
                })
                .map_err(map_model_error)?;
        }
        let verify_us = t_verify.elapsed().as_secs_f64() * 1.0e6;
        if let Some(spec) = &mut self.speculator {
            spec.verify_budget
                .observe_step_with_contexts(&[w], &[snap_pos], verify_us);
        }
        #[cfg(test)]
        {
            self.decode_forward_count += 1;
        }

        let eos_stops = self.effective_eos(run.ignore_eos);
        let (mut emitted, mut accepted) = if can_batch {
            let outcomes = run
                .sampler
                .read_draw_rows_outcomes(w)
                .map_err(map_gpu_error)?;
            Self::resolve_verify_draws_from_outcomes(
                eos_stops,
                run.sampler.is_greedy(),
                outcomes,
                &proposals,
            )?
        } else {
            let logits_buf = self.model.logits_buffer_rows(w).map_err(map_model_error)?;
            Self::resolve_verify_draws_sequential(
                self.model.device(),
                eos_stops,
                &mut run.sampler,
                &logits_buf,
                &proposals,
                w,
                step_base,
            )?
        };
        if let Some(tb) = run.thinking_budget.as_ref() {
            let keep_len = tb.preview_keep_len(&emitted);
            if keep_len < emitted.len() {
                emitted.truncate(keep_len);
                accepted = keep_len.saturating_sub(1);
            }
        }

        let keep_inputs = 1 + accepted;
        if use_calibrated_chain && !step_logits.is_empty() {
            if let Some(spec) = &mut self.speculator {
                let mut labels = Vec::with_capacity(proposals.len());
                InklingSpeculator::collect_chain_calibration_labels(
                    &step_logits,
                    proposals.len(),
                    accepted,
                    &mut labels,
                );
                if !labels.is_empty() {
                    spec.observe_calibration_cycle(&labels);
                }
            }
        }
        if keep_inputs < w {
            run.session
                .rewind_keep(&snapshot, keep_inputs)
                .map_err(map_model_error)?;
        }
        if was_synced {
            if let Some(lane) = &mut run.spec_lane {
                lane.defer_commit(0, keep_inputs, snap_pos as u64);
            }
        }
        run.queued.extend(emitted);
        Ok(())
    }

    /// Attempt one multi-lane batched DFlash2 draft + shared target verification step
    /// across `active` (`2..=max_spec_lanes`). Returns `Ok(false)` when ineligible so
    /// the caller falls back cleanly to batched 1-token decode.
    fn try_step_speculative_batch(
        &mut self,
        active: &mut Vec<ActiveRun>,
        intake: &mut Option<&mut ContinuousIntake<'_>>,
    ) -> Result<bool, GenerationError> {
        let max_lanes = crate::speculative::spec_max_lanes_with_default(self.spec_max_lanes);
        if active.len() < 2 || active.len() > max_lanes {
            return Ok(false);
        }
        let Some(block_size) = self
            .speculator
            .as_ref()
            .map(|s| s.drafter.config().block_size)
        else {
            return Ok(false);
        };
        if block_size <= 1 {
            return Ok(false);
        }

        let context_limit = self.info.context;
        // Fast multi-lane 2-token chat framing self-speculation (`[<|message_model|>, <|content_thinking|>]`)
        // right after packed prefill before any DFlash2 commit/draft runs, cutting multi-lane TTFT!
        if let Some(think_id) = self
            .specials
            .content_thinking
            .filter(|id| !self.eos.contains(id))
        {
            let max_cap = self.model.capture_plan().map_or(0, |c| c.max_rows());
            let base_extra_off = active
                .first()
                .and_then(|r| r.pending_prefill_spec.as_ref())
                .map(|p| p.extra_slot_offset);
            let can_batch_framing = base_extra_off.is_some_and(|base_off| {
                base_off.saturating_add(2 * active.len()) <= max_cap
                    && active.iter().enumerate().all(|(idx, r)| {
                        !r.job.is_cancelled()
                            && r.pending_tree_compaction.is_none()
                            && r.generated.len() == 1
                            && r.chat_adapter.is_some()
                            && r.job.request.enable_thinking != Some(false)
                            && self.specials.message_model == Some(r.anchor)
                            && r.sampler.is_greedy()
                            && r.sampler.can_batch_rows()
                            && r.max_tokens
                                .map_or(usize::MAX, |m| m.saturating_sub(r.generated.len()))
                                >= 2
                            && r.session.seq_len().saturating_add(2) <= context_limit
                            && r.pending_prefill_spec.as_ref().is_some_and(|p| {
                                p.extra_rows == 0
                                    && p.extra_slot_offset == base_off + 2 * idx
                                    && r.session.seq_len() == p.chunk_start + p.chunk_len
                            })
                    })
            });
            if can_batch_framing {
                let num_lanes = active.len();
                let base_off = base_extra_off.unwrap();
                let pairs: Vec<[u32; 2]> = active.iter().map(|r| [r.anchor, think_id]).collect();
                let step_bases: Vec<u64> =
                    active.iter().map(|r| r.generated.len() as u64).collect();
                let snapshots: Vec<inkling2::Inkling2GpuSnapshot> = active
                    .iter()
                    .map(|r| r.session.snapshot_for_draft(2))
                    .collect();
                self.model.set_capture_row_offset(base_off);
                let t_verify = Instant::now();
                let fwd_res = {
                    let mut batch_lanes = Vec::with_capacity(num_lanes);
                    let mut samplers = Vec::with_capacity(num_lanes);
                    for (run, pair) in active.iter_mut().zip(pairs.iter()) {
                        batch_lanes.push(Inkling2BatchLane {
                            session: &mut run.session,
                            tokens: pair,
                        });
                        samplers.push(&mut run.sampler);
                    }
                    self.model
                        .forward_lanes_with(&mut batch_lanes, |enc, logits| {
                            for i in 0..num_lanes {
                                samplers[i].encode_draw_rows(
                                    enc,
                                    logits,
                                    2 * i,
                                    2,
                                    step_bases[i],
                                )?;
                            }
                            Ok(())
                        })
                };
                self.model.set_capture_row_offset(0);
                fwd_res.map_err(map_model_error)?;
                let verify_us = t_verify.elapsed().as_secs_f64() * 1.0e6;
                if let Some(spec) = &mut self.speculator {
                    spec.verify_budget
                        .observe_step(num_lanes, 2 * num_lanes, verify_us);
                }
                #[cfg(test)]
                {
                    self.decode_forward_count += 1;
                }
                let mut failed_lanes: Vec<(usize, GenerationError)> = Vec::new();
                for (i, run) in active.iter_mut().enumerate() {
                    let mut outcomes = match run.sampler.read_draw_rows_outcomes(2) {
                        Ok(o) => o.into_iter(),
                        Err(e) => {
                            failed_lanes.push((i, map_gpu_error(e)));
                            continue;
                        }
                    };
                    let d0 = match outcomes.next() {
                        Some(Ok(t)) => t,
                        Some(Err(GpuError::NoCandidates)) | None => {
                            failed_lanes.push((i, GenerationError::NoCandidates));
                            continue;
                        }
                        Some(Err(other)) => {
                            failed_lanes.push((i, map_gpu_error(other)));
                            continue;
                        }
                    };
                    if d0 == think_id {
                        if let Some(Ok(d1)) = outcomes.next() {
                            if let Some(pspec) = &mut run.pending_prefill_spec {
                                pspec.extra_rows = 2;
                            }
                            run.queued.push_back(d0);
                            run.queued.push_back(d1);
                            continue;
                        }
                    }
                    if let Err(e) = run.session.rewind_keep(&snapshots[i], 1) {
                        failed_lanes.push((i, map_model_error(e)));
                        continue;
                    }
                    if let Some(pspec) = &mut run.pending_prefill_spec {
                        pspec.extra_rows = 1;
                    }
                    run.queued.push_back(d0);
                }
                for (idx, err) in failed_lanes.into_iter().rev() {
                    let run = active.remove(idx);
                    self.fail_active_run(run, err, intake);
                }
                #[cfg(all(test, feature = "device-tests"))]
                {
                    self.speculative_batch_steps += 1;
                }
                return Ok(true);
            }
        }

        let mut proposal_rooms = Vec::with_capacity(active.len());
        for run in active.iter() {
            if run.job.is_cancelled() {
                return Ok(false);
            }
            let pos = run.logical_seq_len();
            let out_room = run
                .max_tokens
                .map_or(usize::MAX, |m| m.saturating_sub(run.generated.len()));
            if out_room == 0 {
                return Ok(false);
            }
            let needed_ctx = if out_room >= 2 { block_size } else { 1 };
            if pos.saturating_add(needed_ctx) > context_limit {
                return Ok(false);
            }
            let Some(slane) = &run.spec_lane else {
                return Ok(false);
            };
            let synced_expected = match &run.pending_prefill_spec {
                Some(p) => p
                    .chunk_start
                    .saturating_add(p.chunk_len)
                    .saturating_add(p.extra_rows),
                None => slane.synced_len(),
            };
            if synced_expected != pos {
                return Ok(false);
            }
            let prop_room = (context_limit - pos).min(out_room).saturating_sub(1);
            proposal_rooms.push(prop_room);
        }
        if !proposal_rooms.iter().any(|&r| r >= 1) {
            return Ok(false);
        }

        let num_lanes = active.len();
        let draftable_count = proposal_rooms.iter().filter(|&&r| r >= 1).count();
        for run in active.iter_mut() {
            let _ = run.lookup_index.poll_ready();
        }

        let use_tree = spec_tree_enabled()
            && self.model.device().supports_moe_tensor_gemm()
            && self
                .speculator
                .as_ref()
                .is_some_and(|s| s.tree_verify_supported)
            && num_lanes <= metal::nn::loop_ops::MAX_BATCHED_STATE_LANES
            && active.iter().all(|r| r.sampler.can_batch_rows());

        if use_tree {
            let all_remaining: Vec<Option<usize>> = active
                .iter()
                .map(|r| r.max_tokens.map(|m| m.saturating_sub(r.generated.len())))
                .collect();
            let sample_cfgs: Vec<Option<dflash2::DraftSampleConfig>> = active
                .iter()
                .map(|r| {
                    (!r.sampler.is_greedy()).then(|| {
                        let p = r.sampler.params();
                        dflash2::DraftSampleConfig {
                            temperature: p.temperature,
                            top_k: p.top_k,
                            top_p: p.top_p,
                            min_p: p.min_p,
                            seed: r.sampler.seed(),
                            step_base: r.generated.len() as u64,
                        }
                    })
                })
                .collect();

            if draftable_count == num_lanes
                && self.try_step_batch_speculative_1sync(
                    active,
                    intake,
                    &proposal_rooms,
                    &all_remaining,
                    &sample_cfgs,
                )?
            {
                return Ok(true);
            }

            let drafted_trees = if draftable_count == 1 {
                let idx = proposal_rooms.iter().position(|&r| r >= 1).unwrap();
                // Flush prefill-scale commits and any non-draftable lanes' deferred work first,
                // keeping the single draftable lane's tree compaction + commit fused inside
                // `draft_single_scored_tree`'s single Metal command buffer.
                for run in active.iter_mut() {
                    if run.pending_prefill_spec.is_some() {
                        Self::flush_run_pending_prefill_spec(&self.model, &self.speculator, run)?;
                    }
                    if run.should_flush_checkpoints_early(&self.speculator) {
                        Self::flush_run_pending_checkpoints(
                            &mut self.prefix_cache,
                            &self.speculator,
                            run,
                            false,
                        );
                    }
                }
                let mut other_ptcs: Vec<(usize, PendingTreeCompaction)> = Vec::new();
                for (i, run) in active.iter_mut().enumerate() {
                    if i != idx {
                        if let Some(ptc) = run.pending_tree_compaction.take() {
                            other_ptcs.push((i, ptc));
                        }
                    }
                }
                {
                    let spec = self.speculator.as_mut().expect("checked above");
                    let mut comps = Vec::with_capacity(other_ptcs.len());
                    let mut other_lanes: Vec<&mut InklingSpecLane> = Vec::new();
                    let mut ptc_iter = other_ptcs.iter().peekable();
                    for (i, run) in active.iter_mut().enumerate() {
                        if i == idx {
                            continue;
                        }
                        if let Some((_, ptc)) = ptc_iter.next_if(|(p_idx, _)| *p_idx == i) {
                            comps.push(inkling2::Inkling2TreeCompaction {
                                session: &mut run.session,
                                snapshot: &ptc.snapshot,
                                accepted_rows: &ptc.accepted_rows,
                                capture_row_offset: ptc.capture_row_offset,
                            });
                        }
                        if let Some(lane) = run.spec_lane.as_mut() {
                            if lane.pending_commit.is_some() {
                                other_lanes.push(lane);
                            }
                        }
                    }
                    if !comps.is_empty() || !other_lanes.is_empty() {
                        spec.flush_compactions_and_pending_lanes(
                            &self.model,
                            &mut comps,
                            &mut other_lanes,
                        )?;
                    }
                }
                let run = &mut active[idx];
                let rpos = run.logical_seq_len() as u64;
                let ptc_opt = run.pending_tree_compaction.take();
                let spec = self.speculator.as_mut().expect("checked above");
                let lane = run.spec_lane.as_mut().expect("checked above");
                let single = spec.draft_single_scored_tree(
                    &self.model,
                    &mut run.session,
                    ptc_opt,
                    lane,
                    run.anchor,
                    rpos,
                    &run.all_tokens,
                    run.lookup_index.as_ready_or_empty(),
                    proposal_rooms[idx],
                    all_remaining[idx],
                    num_lanes,
                    sample_cfgs[idx],
                )?;
                let mut v: Vec<Option<InklingDraftedTree>> = (0..num_lanes).map(|_| None).collect();
                v[idx] = single;
                v
            } else {
                // Keep per-step tree compactions and deferred drafter commits fused inside
                // `draft_scored_trees_batch`'s single Metal command buffer.
                for run in active.iter_mut() {
                    if run.pending_prefill_spec.is_some() {
                        Self::flush_run_pending_prefill_spec(&self.model, &self.speculator, run)?;
                    }
                    if run.should_flush_checkpoints_early(&self.speculator) {
                        Self::flush_run_pending_checkpoints(
                            &mut self.prefix_cache,
                            &self.speculator,
                            run,
                            false,
                        );
                    }
                }
                let logical_seq_lens: Vec<usize> =
                    active.iter().map(ActiveRun::logical_seq_len).collect();
                let taken_ptcs: Vec<Option<PendingTreeCompaction>> = active
                    .iter_mut()
                    .map(|r| r.pending_tree_compaction.take())
                    .collect();
                let spec = self.speculator.as_mut().expect("checked above");
                let mut comps = Vec::new();
                let mut extra_commits = Vec::new();
                let mut reqs = Vec::with_capacity(draftable_count);
                for (idx, ((run, &room), ptc_opt)) in active
                    .iter_mut()
                    .zip(proposal_rooms.iter())
                    .zip(taken_ptcs.iter())
                    .enumerate()
                {
                    if let Some(ptc) = ptc_opt {
                        comps.push(inkling2::Inkling2TreeCompaction {
                            session: &mut run.session,
                            snapshot: &ptc.snapshot,
                            accepted_rows: &ptc.accepted_rows,
                            capture_row_offset: ptc.capture_row_offset,
                        });
                    }
                    let rpos = logical_seq_lens[idx] as u64;
                    let anchor = run.anchor;
                    let history: &[u32] = &run.all_tokens;
                    let lookup_index = run.lookup_index.as_ready_or_empty();
                    let lane = run.spec_lane.as_mut().expect("checked above");
                    if room >= 1 {
                        reqs.push((
                            idx,
                            lane,
                            anchor,
                            rpos,
                            history,
                            lookup_index,
                            room,
                            all_remaining[idx],
                        ));
                    } else if let Some(c) = lane.pending_commit.take() {
                        if c.rows > 0 {
                            extra_commits.push(BatchContextCommit {
                                context: &mut lane.context,
                                commit: PendingCommitSpec {
                                    slot_row_offset: c.slot_row_offset,
                                    rows: c.rows,
                                    rotary_base: c.rotary_base,
                                },
                            });
                        }
                    }
                }
                spec.draft_scored_trees_batch(
                    &self.model,
                    &mut comps,
                    num_lanes,
                    &mut extra_commits,
                    &mut reqs,
                    &all_remaining,
                    &sample_cfgs,
                )?
            };

            if drafted_trees.iter().all(Option::is_none) {
                return Ok(false);
            }

            let mut trees_per_lane = Vec::with_capacity(num_lanes);
            let mut scored_per_lane = Vec::with_capacity(num_lanes);
            let mut maps_per_lane = Vec::with_capacity(num_lanes);
            let mut sampled_per_lane: Vec<Option<dflash2::SampledDraftTree>> =
                Vec::with_capacity(num_lanes);
            let mut spec_nodes_per_lane: Vec<Option<Vec<sampling::SpecTreeNode>>> =
                Vec::with_capacity(num_lanes);
            let mut lane_offsets = Vec::with_capacity(num_lanes);
            let mut snap_positions = Vec::with_capacity(num_lanes);
            let mut snapshots = Vec::with_capacity(num_lanes);
            let mut step_bases = Vec::with_capacity(num_lanes);
            let mut total_rows = 0usize;

            for (run, item) in active.iter().zip(drafted_trees) {
                let (sc_opt, tree, map, sampled_opt, spec_nodes_opt) = match item {
                    Some(InklingDraftedTree::Greedy {
                        scored,
                        tree,
                        new_to_raw,
                    }) => (scored, tree, new_to_raw, None, None),
                    Some(InklingDraftedTree::Stochastic { sampled }) => {
                        let nodes = crate::speculative::to_spec_tree_nodes(&sampled);
                        let tree = sampled.tree.clone();
                        (None, tree, Vec::new(), Some(sampled), Some(nodes))
                    }
                    None if !run.sampler.is_greedy() => {
                        let sampled = InklingSpeculator::chain_to_sampled_tree(run.anchor, &[]);
                        let nodes = crate::speculative::to_spec_tree_nodes(&sampled);
                        let tree = sampled.tree.clone();
                        (None, tree, Vec::new(), Some(sampled), Some(nodes))
                    }
                    None => (
                        None,
                        InklingSpeculator::chain_to_linear_tree(run.anchor, &[]),
                        Vec::new(),
                        None,
                        None,
                    ),
                };
                let w = tree.width();
                lane_offsets.push(total_rows);
                total_rows += w;
                snap_positions.push(run.session.seq_len());
                snapshots.push(run.session.snapshot_for_draft(w));
                step_bases.push(run.generated.len() as u64);
                trees_per_lane.push(tree);
                scored_per_lane.push(sc_opt);
                maps_per_lane.push(map);
                sampled_per_lane.push(sampled_opt);
                spec_nodes_per_lane.push(spec_nodes_opt);
            }

            let all_linear = trees_per_lane.iter().all(|tr| {
                tr.parent
                    .iter()
                    .enumerate()
                    .all(|(idx, &p)| p == idx as i32 - 1)
            });
            let t_verify = Instant::now();
            if all_linear {
                let mut batch_lanes = Vec::with_capacity(num_lanes);
                let mut samplers = Vec::with_capacity(num_lanes);
                for (run, tree) in active.iter_mut().zip(trees_per_lane.iter()) {
                    batch_lanes.push(Inkling2BatchLane {
                        session: &mut run.session,
                        tokens: &tree.tokens,
                    });
                    samplers.push(&mut run.sampler);
                }
                self.model
                    .forward_lanes_with(&mut batch_lanes, |enc, logits| {
                        for i in 0..num_lanes {
                            if let Some(ref spec_nodes) = spec_nodes_per_lane[i] {
                                let tree_steps: Vec<u64> = trees_per_lane[i]
                                    .depths
                                    .iter()
                                    .map(|&d| step_bases[i] + u64::from(d))
                                    .collect();
                                samplers[i].encode_spec_tree_reject_rows(
                                    enc,
                                    logits,
                                    lane_offsets[i],
                                    spec_nodes,
                                    &tree_steps,
                                )?;
                            } else {
                                samplers[i].encode_draw_rows(
                                    enc,
                                    logits,
                                    lane_offsets[i],
                                    trees_per_lane[i].width(),
                                    step_bases[i],
                                )?;
                            }
                        }
                        Ok(())
                    })
                    .map_err(map_model_error)?;
            } else {
                let mut tree_lanes = Vec::with_capacity(num_lanes);
                let mut samplers = Vec::with_capacity(num_lanes);
                for (run, tree) in active.iter_mut().zip(trees_per_lane.iter()) {
                    tree_lanes.push(Inkling2TreeLane {
                        session: &mut run.session,
                        tokens: &tree.tokens,
                        parent: &tree.parent,
                    });
                    samplers.push(&mut run.sampler);
                }
                self.model
                    .forward_trees_with(&mut tree_lanes, |enc, logits| {
                        for i in 0..num_lanes {
                            let tree_steps: Vec<u64> = trees_per_lane[i]
                                .depths
                                .iter()
                                .map(|&d| step_bases[i] + u64::from(d))
                                .collect();
                            if let Some(ref spec_nodes) = spec_nodes_per_lane[i] {
                                samplers[i].encode_spec_tree_reject_rows(
                                    enc,
                                    logits,
                                    lane_offsets[i],
                                    spec_nodes,
                                    &tree_steps,
                                )?;
                            } else {
                                samplers[i].encode_draw_rows_with_steps(
                                    enc,
                                    logits,
                                    lane_offsets[i],
                                    &tree_steps,
                                )?;
                            }
                        }
                        Ok(())
                    })
                    .map_err(map_model_error)?;
            }
            let verify_us = t_verify.elapsed().as_secs_f64() * 1.0e6;
            if let Some(spec) = &mut self.speculator {
                let lane_rows: Vec<usize> = trees_per_lane.iter().map(DraftTree::width).collect();
                spec.verify_budget.observe_step_with_contexts(
                    &lane_rows,
                    &snap_positions,
                    verify_us,
                );
            }
            #[cfg(test)]
            {
                self.decode_forward_count += 1;
            }

            let mut accepted_rows_all: Vec<Option<Vec<usize>>> = vec![None; num_lanes];
            let mut emitted_all: Vec<Option<Vec<u32>>> = vec![None; num_lanes];
            let mut all_labels = Vec::new();
            let mut all_sampled_labels = Vec::new();
            let mut all_lookup_obs = Vec::new();
            let mut failed_lanes: Vec<(usize, GenerationError)> = Vec::new();

            for i in 0..num_lanes {
                if let Some(ref spec_nodes) = spec_nodes_per_lane[i] {
                    let outcomes =
                        match active[i].sampler.read_spec_tree_reject_outcomes(spec_nodes) {
                            Ok(o) => o,
                            Err(e) => {
                                failed_lanes.push((i, map_gpu_error(e)));
                                continue;
                            }
                        };
                    let eos_stops = self.effective_eos(active[i].ignore_eos);
                    match crate::speculative::resolve_spec_tree_walk(
                        &trees_per_lane[i],
                        &outcomes,
                        eos_stops,
                    ) {
                        Ok(walk) => {
                            if let Some(sampled) = &sampled_per_lane[i] {
                                all_lookup_obs
                                    .extend(sampled.collect_lookup_observations(&walk.emitted));
                                let mut target_next = vec![0u32; sampled.width()];
                                for (&row, &tok) in
                                    walk.accepted_rows.iter().zip(walk.emitted.iter())
                                {
                                    if row < target_next.len() {
                                        target_next[row] = tok;
                                    }
                                }
                                all_sampled_labels.extend(
                                    sampled.collect_labels(&walk.accepted_rows, &target_next),
                                );
                            }
                            accepted_rows_all[i] = Some(walk.accepted_rows);
                            emitted_all[i] = Some(walk.emitted);
                        }
                        Err(err) => {
                            failed_lanes.push((i, err));
                        }
                    }
                    continue;
                }

                let w = trees_per_lane[i].width();
                let outcomes = match active[i].sampler.read_draw_rows_outcomes(w) {
                    Ok(o) => o,
                    Err(e) => {
                        failed_lanes.push((i, map_gpu_error(e)));
                        continue;
                    }
                };
                let mut target_next = Vec::with_capacity(w);
                let mut failed_first = false;
                let mut fatal_err: Option<GenerationError> = None;
                for (r_idx, res) in outcomes.into_iter().enumerate() {
                    match res {
                        Ok(tok) => target_next.push(tok),
                        Err(GpuError::NoCandidates) if r_idx == 0 => {
                            failed_first = true;
                            break;
                        }
                        Err(GpuError::NoCandidates) => {
                            target_next.push(trees_per_lane[i].tokens[0]);
                        }
                        Err(other) => {
                            fatal_err = Some(map_gpu_error(other));
                            break;
                        }
                    }
                }
                if let Some(err) = fatal_err {
                    failed_lanes.push((i, err));
                    continue;
                }
                if failed_first || target_next.len() < w {
                    failed_lanes.push((i, GenerationError::NoCandidates));
                    continue;
                }
                let ver = verify_tree_greedy_with_stops(
                    &trees_per_lane[i],
                    &target_next,
                    StopIds::new(self.effective_eos(active[i].ignore_eos)),
                );
                if let Some(sc) = &scored_per_lane[i] {
                    all_labels.extend(sc.collect_labels(
                        &trees_per_lane[i],
                        &maps_per_lane[i],
                        &ver.accepted_rows,
                        &target_next,
                    ));
                    all_lookup_obs
                        .extend(sc.collect_lookup_observations(&ver.emitted_tokens, false));
                }
                accepted_rows_all[i] = Some(ver.accepted_rows);
                emitted_all[i] = Some(ver.emitted_tokens);
            }

            if let Some(spec) = &mut self.speculator {
                if !all_labels.is_empty() {
                    spec.observe_calibration_cycle(&all_labels);
                }
                if !all_sampled_labels.is_empty() {
                    spec.observe_sampled_calibration_cycle(&all_sampled_labels);
                }
                spec.observe_lookup_observations(&all_lookup_obs);
            }

            // Defer GPU compaction for lanes that diverged onto a non-contiguous side branch
            // so it fuses with next cycle's `flush_active_pending_commits` in a single encoder;
            // lanes that truncated early along the contiguous prefix `0..k` rewind in O(1) on CPU!
            let mut snapshots_iter: Vec<Option<inkling2::Inkling2GpuSnapshot>> =
                snapshots.into_iter().map(Some).collect();
            for (i, run) in active.iter_mut().enumerate() {
                if let Some(acc_rows) = accepted_rows_all[i].take() {
                    let w = trees_per_lane[i].width();
                    let keep_len = acc_rows.len();
                    let is_contiguous_prefix =
                        acc_rows.iter().enumerate().all(|(idx, &r)| idx == r);
                    let snap = snapshots_iter[i].take().expect("one snapshot per lane");
                    if !is_contiguous_prefix {
                        run.pending_tree_compaction = Some(PendingTreeCompaction {
                            snapshot: snap,
                            accepted_rows: acc_rows,
                            capture_row_offset: lane_offsets[i],
                        });
                    } else if keep_len < w {
                        run.session
                            .rewind_keep(&snap, keep_len)
                            .map_err(map_model_error)?;
                    }
                    if let Some(emitted) = emitted_all[i].take() {
                        if let Some(slane) = &mut run.spec_lane {
                            slane.defer_commit(lane_offsets[i], keep_len, snap_positions[i] as u64);
                        }
                        run.queued.extend(emitted);
                    }
                }
            }

            for (idx, err) in failed_lanes.into_iter().rev() {
                let run = active.remove(idx);
                self.fail_active_run(run, err, intake);
            }
            #[cfg(all(test, feature = "device-tests"))]
            {
                self.speculative_batch_steps += 1;
            }
            return Ok(true);
        }

        if draftable_count <= 1 {
            Self::flush_active_pending_commits(
                &mut self.prefix_cache,
                &mut self.speculator,
                &self.model,
                active,
            )?;
        } else {
            let mut taken_ptcs: Vec<(usize, PendingTreeCompaction)> = Vec::new();
            for (i, run) in active.iter_mut().enumerate() {
                if run.pending_prefill_spec.is_some() {
                    Self::flush_run_pending_prefill_spec(&self.model, &self.speculator, run)?;
                }
                if run.should_flush_checkpoints_early(&self.speculator) {
                    Self::flush_run_pending_checkpoints(
                        &mut self.prefix_cache,
                        &self.speculator,
                        run,
                        false,
                    );
                }
                if let Some(ptc) = run.pending_tree_compaction.take() {
                    taken_ptcs.push((i, ptc));
                }
            }
            if !taken_ptcs.is_empty() {
                let mut comps = Vec::with_capacity(taken_ptcs.len());
                let mut rest: &mut [ActiveRun] = active;
                let mut prev = 0usize;
                for (idx, ptc) in &taken_ptcs {
                    let (_, after_prev) = rest.split_at_mut(*idx - prev);
                    let (cur, tail) = after_prev.split_first_mut().unwrap();
                    rest = tail;
                    prev = *idx + 1;
                    comps.push(inkling2::Inkling2TreeCompaction {
                        session: &mut cur.session,
                        snapshot: &ptc.snapshot,
                        accepted_rows: &ptc.accepted_rows,
                        capture_row_offset: ptc.capture_row_offset,
                    });
                }
                self.model
                    .compact_accepted_trees(&mut comps)
                    .map_err(map_model_error)?;
            }
        }

        // Fallback stochastic chain when `!use_tree` (e.g. `GENIE_SPEC_TREE=0`):
        let all_sampled_chain = active
            .iter()
            .all(|r| !r.sampler.is_greedy() && r.sampler.can_batch_rows());
        if all_sampled_chain && draftable_count >= 1 {
            let drafted_chains: Vec<Option<dflash2::SampledDraftChain>> = {
                let spec = self.speculator.as_mut().expect("checked above");
                let mut extra_commits = Vec::new();
                let mut reqs = Vec::with_capacity(draftable_count);
                for (idx, (run, &room)) in active.iter_mut().zip(proposal_rooms.iter()).enumerate()
                {
                    let rpos = run.session.seq_len() as u64;
                    let anchor = run.anchor;
                    let p = run.sampler.params();
                    let cfg = dflash2::DraftSampleConfig {
                        temperature: p.temperature,
                        top_k: p.top_k,
                        top_p: p.top_p,
                        min_p: p.min_p,
                        seed: run.sampler.seed(),
                        step_base: run.generated.len() as u64,
                    };
                    let lane = run.spec_lane.as_mut().expect("checked above");
                    if room >= 1 {
                        reqs.push((idx, lane, anchor, rpos, room, cfg));
                    } else if let Some(c) = lane.pending_commit.take() {
                        if c.rows > 0 {
                            extra_commits.push(BatchContextCommit {
                                context: &mut lane.context,
                                commit: PendingCommitSpec {
                                    slot_row_offset: c.slot_row_offset,
                                    rows: c.rows,
                                    rotary_base: c.rotary_base,
                                },
                            });
                        }
                    }
                }
                spec.draft_sampled_chains_batch(
                    &self.model,
                    num_lanes,
                    &mut extra_commits,
                    &mut reqs,
                )?
            };
            if drafted_chains.iter().any(Option::is_some) {
                let mut tokens_per_lane: Vec<Vec<u32>> = Vec::with_capacity(num_lanes);
                let mut steps_per_lane: Vec<Option<Vec<sampling::SpecDraftStep>>> =
                    Vec::with_capacity(num_lanes);
                let mut lane_offsets = Vec::with_capacity(num_lanes);
                let mut snap_positions = Vec::with_capacity(num_lanes);
                let mut snapshots = Vec::with_capacity(num_lanes);
                let mut step_bases = Vec::with_capacity(num_lanes);
                let mut total_rows = 0usize;
                for (run, opt_chain) in active.iter().zip(drafted_chains.iter()) {
                    let (toks, steps_opt) = match opt_chain {
                        Some(ch) => (ch.tokens(), Some(to_spec_draft_steps(ch))),
                        None => (vec![run.anchor], None),
                    };
                    let w = toks.len();
                    lane_offsets.push(total_rows);
                    total_rows += w;
                    snap_positions.push(run.session.seq_len());
                    snapshots.push(run.session.snapshot_for_draft(w));
                    step_bases.push(run.generated.len() as u64);
                    tokens_per_lane.push(toks);
                    steps_per_lane.push(steps_opt);
                }
                let t_verify = Instant::now();
                {
                    let mut batch_lanes = Vec::with_capacity(num_lanes);
                    let mut samplers = Vec::with_capacity(num_lanes);
                    for (run, toks) in active.iter_mut().zip(tokens_per_lane.iter()) {
                        batch_lanes.push(Inkling2BatchLane {
                            session: &mut run.session,
                            tokens: toks,
                        });
                        samplers.push(&mut run.sampler);
                    }
                    self.model
                        .forward_lanes_with(&mut batch_lanes, |enc, logits| {
                            for i in 0..num_lanes {
                                if let Some(steps) = &steps_per_lane[i] {
                                    samplers[i].encode_spec_reject_rows(
                                        enc,
                                        logits,
                                        lane_offsets[i],
                                        steps,
                                        step_bases[i],
                                    )?;
                                } else {
                                    samplers[i].encode_draw_rows(
                                        enc,
                                        logits,
                                        lane_offsets[i],
                                        1,
                                        step_bases[i],
                                    )?;
                                }
                            }
                            Ok(())
                        })
                        .map_err(map_model_error)?;
                }
                let verify_us = t_verify.elapsed().as_secs_f64() * 1.0e6;
                if let Some(spec) = &mut self.speculator {
                    spec.verify_budget
                        .observe_step(num_lanes, total_rows, verify_us);
                }
                #[cfg(test)]
                {
                    self.decode_forward_count += 1;
                }
                let mut failed_lanes: Vec<(usize, GenerationError)> = Vec::new();
                let mut snapshots_iter: Vec<Option<inkling2::Inkling2GpuSnapshot>> =
                    snapshots.into_iter().map(Some).collect();
                for (i, run) in active.iter_mut().enumerate() {
                    let w = tokens_per_lane[i].len();
                    let res: Result<(Vec<u32>, usize), GenerationError> =
                        if let Some(steps) = &steps_per_lane[i] {
                            match run.sampler.read_spec_reject_outcomes(steps) {
                                Ok((outcomes, bonus)) => resolve_spec_reject_chain(
                                    &outcomes,
                                    bonus,
                                    self.effective_eos(run.ignore_eos),
                                ),
                                Err(e) => Err(map_gpu_error(e)),
                            }
                        } else {
                            match run.sampler.read_draw_rows_outcomes(1) {
                                Ok(mut v) => match v.pop() {
                                    Some(Ok(tok)) => Ok((vec![tok], 1)),
                                    Some(Err(GpuError::NoCandidates)) | None => {
                                        Err(GenerationError::NoCandidates)
                                    }
                                    Some(Err(e)) => Err(map_gpu_error(e)),
                                },
                                Err(e) => Err(map_gpu_error(e)),
                            }
                        };
                    match res {
                        Ok((emitted, keep_len)) => {
                            let snap = snapshots_iter[i].take().expect("one snapshot per lane");
                            if keep_len < w {
                                run.session
                                    .rewind_keep(&snap, keep_len)
                                    .map_err(map_model_error)?;
                            }
                            if let Some(slane) = &mut run.spec_lane {
                                slane.defer_commit(
                                    lane_offsets[i],
                                    keep_len,
                                    snap_positions[i] as u64,
                                );
                            }
                            run.queued.extend(emitted);
                        }
                        Err(err) => failed_lanes.push((i, err)),
                    }
                }
                for (idx, err) in failed_lanes.into_iter().rev() {
                    let run = active.remove(idx);
                    self.fail_active_run(run, err, intake);
                }
                #[cfg(all(test, feature = "device-tests"))]
                {
                    self.speculative_batch_steps += 1;
                }
                return Ok(true);
            }
        }

        // 2. Calibrated linear-chain speculative drafting (`VerifyBudget` + `CalibrationTracker`):
        let use_calibrated_chain = active.iter().all(|r| r.sampler.can_batch_rows())
            && self
                .speculator
                .as_ref()
                .is_some_and(|s| s.confidence_threshold.is_none());
        let all_remaining: Vec<Option<usize>> = active
            .iter()
            .map(|r| r.max_tokens.map(|m| m.saturating_sub(r.generated.len())))
            .collect();
        let budget_lane_cap = self.speculator.as_ref().map_or(1, |s| {
            s.verify_budget.max_candidate_proposals_per_lane(num_lanes)
        });
        let lane_prop_cap = inkling_spec_max_proposals_for_lanes(
            num_lanes,
            draftable_count,
            self.speculator
                .as_ref()
                .map_or(1, |s| s.max_proposals)
                .min(budget_lane_cap),
            self.model.device().supports_moe_tensor_gemm(),
        );
        let mut per_lane_proposals = vec![Vec::new(); active.len()];
        let mut per_lane_logits: Vec<Vec<Option<f32>>> = vec![Vec::new(); active.len()];
        if draftable_count == 1 {
            let idx = proposal_rooms.iter().position(|&r| r >= 1).unwrap();
            let run = &mut active[idx];
            let rpos = run.session.seq_len() as u64;
            let spec = self.speculator.as_mut().expect("checked above");
            let lane = run.spec_lane.as_mut().expect("checked above");
            if use_calibrated_chain {
                let (toks, logits) = spec.draft_calibrated_single_lane(
                    &self.model,
                    lane,
                    run.anchor,
                    rpos,
                    &run.all_tokens,
                    run.lookup_index.as_ready_or_empty(),
                    proposal_rooms[idx].min(lane_prop_cap),
                    all_remaining[idx],
                )?;
                per_lane_proposals[idx] = toks;
                per_lane_logits[idx] = logits;
            } else {
                per_lane_proposals[idx] = spec.draft_single_lane(
                    &self.model,
                    lane,
                    run.anchor,
                    rpos,
                    &run.all_tokens,
                    run.lookup_index.as_ready_or_empty(),
                    proposal_rooms[idx].min(lane_prop_cap),
                )?;
            }
        } else if use_calibrated_chain {
            let drafted = {
                let spec = self.speculator.as_mut().expect("checked above");
                let mut extra_commits = Vec::new();
                let mut reqs = Vec::with_capacity(draftable_count);
                for (idx, (run, &room)) in active.iter_mut().zip(proposal_rooms.iter()).enumerate()
                {
                    let rpos = run.session.seq_len() as u64;
                    let anchor = run.anchor;
                    let history: &[u32] = &run.all_tokens;
                    let lookup_index = run.lookup_index.as_ready_or_empty();
                    let lane = run.spec_lane.as_mut().expect("checked above");
                    if room >= 1 {
                        reqs.push((
                            idx,
                            lane,
                            anchor,
                            rpos,
                            history,
                            lookup_index,
                            room.min(lane_prop_cap),
                            all_remaining[idx],
                        ));
                    } else if let Some(c) = lane.pending_commit.take() {
                        if c.rows > 0 {
                            extra_commits.push(BatchContextCommit {
                                context: &mut lane.context,
                                commit: PendingCommitSpec {
                                    slot_row_offset: c.slot_row_offset,
                                    rows: c.rows,
                                    rotary_base: c.rotary_base,
                                },
                            });
                        }
                    }
                }
                spec.draft_calibrated_lanes_batch(
                    &self.model,
                    num_lanes,
                    &mut extra_commits,
                    &mut reqs,
                    &all_remaining,
                )?
            };
            for (idx, (toks, logits)) in drafted.into_iter().enumerate() {
                per_lane_proposals[idx] = toks;
                per_lane_logits[idx] = logits;
            }
        } else {
            let mut draft_indices = Vec::with_capacity(draftable_count);
            let chains = {
                let spec = self.speculator.as_mut().expect("checked above");
                let mut extra_commits = Vec::new();
                let mut reqs = Vec::with_capacity(draftable_count);
                for (idx, (run, &room)) in active.iter_mut().zip(proposal_rooms.iter()).enumerate()
                {
                    let rpos = run.session.seq_len() as u64;
                    let anchor = run.anchor;
                    let history: &[u32] = &run.all_tokens;
                    let lane = run.spec_lane.as_mut().expect("checked above");
                    if room >= 1 {
                        draft_indices.push(idx);
                        reqs.push((lane, anchor, rpos, history, room.min(lane_prop_cap)));
                    } else if let Some(c) = lane.pending_commit.take() {
                        if c.rows > 0 {
                            extra_commits.push(BatchContextCommit {
                                context: &mut lane.context,
                                commit: PendingCommitSpec {
                                    slot_row_offset: c.slot_row_offset,
                                    rows: c.rows,
                                    rotary_base: c.rotary_base,
                                },
                            });
                        }
                    }
                }
                spec.draft_lanes_batch(&self.model, &mut extra_commits, &mut reqs)?
            };
            for (idx, chain) in draft_indices.into_iter().zip(chains) {
                per_lane_proposals[idx] = chain;
            }
        }

        if per_lane_proposals.iter().all(Vec::is_empty) {
            return Ok(false);
        }

        // 3. Build per-lane verification inputs (`[anchor]` for `out_room == 1` lanes!)
        // and capture bounded snapshots before the shared target forward.
        let num_lanes = active.len();
        let mut verify_inputs = Vec::with_capacity(num_lanes);
        let mut lane_offsets = Vec::with_capacity(num_lanes);
        let mut snap_positions = Vec::with_capacity(num_lanes);
        let mut snapshots = Vec::with_capacity(num_lanes);
        let mut step_bases = Vec::with_capacity(num_lanes);
        let mut can_batch_flags = Vec::with_capacity(num_lanes);
        let mut total_rows = 0usize;

        for (run, props) in active.iter().zip(per_lane_proposals.iter()) {
            let mut toks = Vec::with_capacity(1 + props.len());
            toks.push(run.anchor);
            toks.extend_from_slice(props);
            let w = toks.len();
            lane_offsets.push(total_rows);
            total_rows += w;
            snap_positions.push(run.session.seq_len());
            snapshots.push(run.session.snapshot_for_draft(w));
            step_bases.push(run.generated.len() as u64);
            can_batch_flags.push(run.sampler.can_batch_rows());
            verify_inputs.push(toks);
        }

        // 4. Shared target verification forward + fused GPU sampling on one encoder.
        let vocab_eff = self.info.vocab_size;
        let t_verify = Instant::now();
        {
            let mut batch_lanes = Vec::with_capacity(num_lanes);
            let mut samplers = Vec::with_capacity(num_lanes);
            for (run, toks) in active.iter_mut().zip(verify_inputs.iter()) {
                batch_lanes.push(Inkling2BatchLane {
                    session: &mut run.session,
                    tokens: toks,
                });
                samplers.push(&mut run.sampler);
            }
            self.model
                .forward_lanes_with(&mut batch_lanes, |enc, logits| {
                    for i in 0..num_lanes {
                        if can_batch_flags[i] {
                            let w = verify_inputs[i].len();
                            samplers[i].encode_draw_rows(
                                enc,
                                logits,
                                lane_offsets[i],
                                w,
                                step_bases[i],
                            )?;
                        }
                    }
                    Ok(())
                })
                .map_err(map_model_error)?;
        }
        let verify_us = t_verify.elapsed().as_secs_f64() * 1.0e6;
        if let Some(spec) = &mut self.speculator {
            spec.verify_budget
                .observe_step(num_lanes, total_rows, verify_us);
        }
        #[cfg(test)]
        {
            self.decode_forward_count += 1;
        }

        // 5. Resolve verification per lane, rewind rejected speculative tails, and
        // stage deferred context commits at each lane's capture row offset.
        let full_logits = if can_batch_flags.iter().any(|&b| !b) {
            Some(
                self.model
                    .logits_buffer_rows(total_rows)
                    .map_err(map_model_error)?,
            )
        } else {
            None
        };

        let mut all_cal_labels = Vec::new();
        let mut failed_lanes: Vec<(usize, GenerationError)> = Vec::new();
        for i in 0..num_lanes {
            let w = verify_inputs[i].len();
            let props = &per_lane_proposals[i];
            let eos_stops = self.effective_eos(active[i].ignore_eos);
            let res = if can_batch_flags[i] {
                match active[i].sampler.read_draw_rows_outcomes(w) {
                    Ok(outcomes) => Self::resolve_verify_draws_from_outcomes(
                        eos_stops,
                        active[i].sampler.is_greedy(),
                        outcomes,
                        props,
                    ),
                    Err(e) => Err(map_gpu_error(e)),
                }
            } else {
                let logits_all = full_logits.as_ref().expect("fetched above");
                match logits_all.f32_rows(lane_offsets[i], w, vocab_eff) {
                    Ok(lane_logits) => Self::resolve_verify_draws_sequential(
                        self.model.device(),
                        eos_stops,
                        &mut active[i].sampler,
                        &lane_logits,
                        props,
                        w,
                        step_bases[i],
                    ),
                    Err(e) => Err(map_gpu_error(e)),
                }
            };

            match res {
                Ok((mut emitted, mut accepted)) => {
                    if use_calibrated_chain && !per_lane_logits[i].is_empty() {
                        InklingSpeculator::collect_chain_calibration_labels(
                            &per_lane_logits[i],
                            props.len(),
                            accepted,
                            &mut all_cal_labels,
                        );
                    }
                    if let Some(tb) = active[i].thinking_budget.as_ref() {
                        let keep_len = tb.preview_keep_len(&emitted);
                        if keep_len < emitted.len() {
                            emitted.truncate(keep_len);
                            accepted = keep_len.saturating_sub(1);
                        }
                    }
                    let keep_inputs = 1 + accepted;
                    if keep_inputs < w {
                        if let Err(err) = active[i]
                            .session
                            .rewind_keep(&snapshots[i], keep_inputs)
                            .map_err(map_model_error)
                        {
                            failed_lanes.push((i, err));
                            continue;
                        }
                    }
                    if let Some(slane) = &mut active[i].spec_lane {
                        slane.defer_commit(lane_offsets[i], keep_inputs, snap_positions[i] as u64);
                    }
                    active[i].queued.extend(emitted);
                }
                Err(err) => {
                    failed_lanes.push((i, err));
                }
            }
        }
        if !all_cal_labels.is_empty() {
            if let Some(spec) = &mut self.speculator {
                spec.observe_calibration_cycle(&all_cal_labels);
            }
        }

        for (idx, err) in failed_lanes.into_iter().rev() {
            let run = active.remove(idx);
            self.fail_active_run(run, err, intake);
        }
        #[cfg(all(test, feature = "device-tests"))]
        {
            self.speculative_batch_steps += 1;
        }
        Ok(true)
    }

    fn step_decode_lanes(
        &mut self,
        active: &mut Vec<ActiveRun>,
        intake: &mut Option<&mut ContinuousIntake<'_>>,
    ) -> Result<(), GenerationError> {
        if active.is_empty() {
            return Ok(());
        }

        if decode_batch_enabled() && active.len() >= 2 {
            Self::flush_active_pending_commits(
                &mut self.prefix_cache,
                &mut self.speculator,
                &self.model,
                active,
            )?;
            let num_lanes = active.len();
            let pre_positions: Vec<usize> = active.iter().map(|r| r.session.seq_len()).collect();
            let was_synced: Vec<bool> = active
                .iter()
                .zip(pre_positions.iter())
                .map(|(r, &pos)| r.spec_lane.as_ref().is_some_and(|l| l.synced_len() == pos))
                .collect();
            let anchors: Vec<u32> = active.iter().map(|r| r.anchor).collect();
            let steps: Vec<u64> = active.iter().map(|r| r.generated.len() as u64).collect();

            {
                let mut batch_lanes = Vec::with_capacity(num_lanes);
                let mut samplers = Vec::with_capacity(num_lanes);
                for (run, anchor_ref) in active.iter_mut().zip(anchors.iter()) {
                    batch_lanes.push(Inkling2BatchLane {
                        session: &mut run.session,
                        tokens: std::slice::from_ref(anchor_ref),
                    });
                    samplers.push(&mut run.sampler);
                }
                self.model
                    .forward_lanes_with(&mut batch_lanes, |enc, logits| {
                        for (row, sampler) in samplers.iter_mut().enumerate() {
                            sampler.encode_row(enc, logits, row, steps[row])?;
                        }
                        Ok(())
                    })
                    .map_err(map_model_error)?;
            }
            #[cfg(test)]
            {
                self.decode_forward_count += 1;
            }

            let mut failed_lanes: Vec<(usize, GenerationError)> = Vec::new();
            for row in 0..num_lanes {
                match active[row].sampler.chosen() {
                    Ok(tok) => {
                        if let Some(slane) = &mut active[row].spec_lane {
                            if was_synced[row] {
                                slane.defer_commit(row, 1, pre_positions[row] as u64);
                            } else {
                                slane.reset();
                            }
                        }
                        active[row].queued.push_back(tok);
                    }
                    Err(err) => failed_lanes.push((row, map_gpu_error(err))),
                }
            }
            for (idx, err) in failed_lanes.into_iter().rev() {
                let run = active.remove(idx);
                self.fail_active_run(run, err, intake);
            }
            return Ok(());
        }

        // Sequential 1-lane-at-a-time fallback (`active.len() == 1` or `decode_batch` disabled).
        let mut idx = 0usize;
        while idx < active.len() {
            Self::flush_active_pending_commits(
                &mut self.prefix_cache,
                &mut self.speculator,
                &self.model,
                active,
            )?;
            let step_res = (|| -> Result<(u32, Option<u32>), GenerationError> {
                let run = &mut active[idx];
                let pre_pos = run.session.seq_len();
                let synced = run
                    .spec_lane
                    .as_ref()
                    .is_some_and(|l| l.synced_len() == pre_pos);
                let anchor = run.anchor;
                let eff_gen = run.generated.len();
                let step = eff_gen as u64;
                let rem_room = run
                    .max_tokens
                    .map_or(usize::MAX, |m| m.saturating_sub(eff_gen));
                if eff_gen == 1
                    && rem_room >= 2
                    && pre_pos.saturating_add(2) <= self.info.context
                    && run.chat_adapter.is_some()
                    && run.job.request.enable_thinking != Some(false)
                    && self.specials.message_model == Some(anchor)
                    && run.sampler.is_greedy()
                    && run.sampler.can_batch_rows()
                {
                    if let Some(think_id) = self
                        .specials
                        .content_thinking
                        .filter(|id| !self.eos.contains(id))
                    {
                        let pair = [anchor, think_id];
                        let snap = run.session.snapshot_for_draft(2);
                        {
                            let mut batch_lane = [Inkling2BatchLane {
                                session: &mut run.session,
                                tokens: &pair,
                            }];
                            let sampler = &mut run.sampler;
                            self.model
                                .forward_lanes_with(&mut batch_lane, |enc, logits| {
                                    sampler.encode_draw_rows(enc, logits, 0, 2, step)
                                })
                                .map_err(map_model_error)?;
                        }
                        let mut outcomes = run
                            .sampler
                            .read_draw_rows_outcomes(2)
                            .map_err(map_gpu_error)?
                            .into_iter();
                        let d0 = match outcomes.next() {
                            Some(Ok(t)) => t,
                            Some(Err(GpuError::NoCandidates)) | None => {
                                return Err(GenerationError::NoCandidates);
                            }
                            Some(Err(other)) => return Err(map_gpu_error(other)),
                        };
                        if d0 == think_id {
                            if let Some(Ok(d1)) = outcomes.next() {
                                if let Some(slane) = &mut run.spec_lane {
                                    if synced {
                                        slane.defer_commit(0, 2, pre_pos as u64);
                                    } else {
                                        slane.reset();
                                    }
                                }
                                return Ok((d0, Some(d1)));
                            }
                        }
                        run.session.rewind_keep(&snap, 1).map_err(map_model_error)?;
                        if let Some(slane) = &mut run.spec_lane {
                            if synced {
                                slane.defer_commit(0, 1, pre_pos as u64);
                            } else {
                                slane.reset();
                            }
                        }
                        return Ok((d0, None));
                    }
                }
                {
                    let mut batch_lane = [Inkling2BatchLane {
                        session: &mut run.session,
                        tokens: std::slice::from_ref(&anchor),
                    }];
                    let sampler = &mut run.sampler;
                    self.model
                        .forward_lanes_with(&mut batch_lane, |enc, logits| {
                            sampler.encode_row(enc, logits, 0, step)
                        })
                        .map_err(map_model_error)?;
                }
                let tok = run.sampler.chosen().map_err(map_gpu_error)?;
                if let Some(slane) = &mut run.spec_lane {
                    if synced {
                        slane.defer_commit(0, 1, pre_pos as u64);
                    } else {
                        slane.reset();
                    }
                }
                Ok((tok, None))
            })();
            #[cfg(test)]
            if step_res.is_ok() {
                self.decode_forward_count += 1;
            }
            match step_res {
                Ok((t0, t1_opt)) => {
                    active[idx].queued.push_back(t0);
                    if let Some(t1) = t1_opt {
                        active[idx].queued.push_back(t1);
                    }
                    idx += 1;
                }
                Err(err) => {
                    let run = active.remove(idx);
                    self.fail_active_run(run, err, intake);
                }
            }
        }
        Ok(())
    }

    fn can_enter_lookahead_decode(
        &self,
        active: &[ActiveRun],
        prefilling: &VecDeque<PrefillTask>,
        pending: &VecDeque<Job>,
    ) -> bool {
        if !self.can_use_full_lookahead()
            || !prefilling.is_empty()
            || !pending.is_empty()
            || active.is_empty()
        {
            return false;
        }
        if active.len() > 1 && (!decode_batch_enabled() || active.len() > 8) {
            return false;
        }
        if active.len() == 1 {
            let run = &active[0];
            let eff_gen = run.generated.len();
            let rem_room = run
                .max_tokens
                .map_or(usize::MAX, |m| m.saturating_sub(eff_gen));
            let uses_thinking_pair_fast_path = eff_gen == 1
                && rem_room >= 2
                && run.session.seq_len().saturating_add(2) <= self.info.context
                && run.chat_adapter.is_some()
                && run.job.request.enable_thinking != Some(false)
                && self.specials.message_model == Some(run.anchor)
                && run.sampler.is_greedy()
                && run.sampler.can_batch_rows()
                && self
                    .specials
                    .content_thinking
                    .is_some_and(|id| !self.eos.contains(&id));
            if uses_thinking_pair_fast_path {
                return false;
            }
        }
        let context_limit = self.info.context;
        active.iter().all(|run| {
            run.sampler.can_batch_rows()
                && run.queued.is_empty()
                && run.pending_prefill_spec.is_none()
                && run.pending_checkpoints.is_none()
                && run.spec_lane.is_none()
                && !run.job.is_cancelled()
                && run
                    .max_tokens
                    .is_none_or(|limit| run.generated.len() < limit)
                && run.session.seq_len() < context_limit
                && run
                    .thinking_budget
                    .as_ref()
                    .is_none_or(|tb| !tb.has_pending_close())
        })
    }

    #[allow(clippy::too_many_lines)]
    fn run_lookahead_decode_lanes(
        &mut self,
        active: &mut Vec<ActiveRun>,
        pending: &mut VecDeque<Job>,
        intake: &mut Option<&mut ContinuousIntake<'_>>,
    ) -> Result<(), GenerationError> {
        enum LookaheadLaneState {
            Live,
            TriggerThinkingClose,
            Finish(FinishReason, Option<String>),
            Fail(GenerationError),
        }

        let cap = self.pool_cap();
        let num_lanes = active.len();
        let mut cur_slot = 0usize;
        let anchors: Vec<u32> = active.iter().map(|r| r.anchor).collect();
        let steps: Vec<u64> = active.iter().map(|r| r.generated.len() as u64).collect();

        let mut pending_cur = {
            let mut batch_lanes = Vec::with_capacity(num_lanes);
            let mut samplers = Vec::with_capacity(num_lanes);
            for (run, anchor_ref) in active.iter_mut().zip(anchors.iter()) {
                batch_lanes.push(Inkling2BatchLane {
                    session: &mut run.session,
                    tokens: std::slice::from_ref(anchor_ref),
                });
                samplers.push(&mut run.sampler);
            }
            self.model
                .forward_lanes_slot_deferred(&mut batch_lanes, cur_slot, |enc, logits| {
                    for (row, sampler) in samplers.iter_mut().enumerate() {
                        sampler.encode_row_to_slot(enc, logits, row, steps[row], cur_slot)?;
                    }
                    Ok(())
                })
                .map_err(map_model_error)?
        };
        #[cfg(test)]
        {
            self.decode_forward_count += 1;
        }

        loop {
            let free_slots = cap.saturating_sub(num_lanes + pending.len());
            if free_slots > 0 {
                if let Some(i) = intake.as_deref_mut() {
                    let newly_admitted = i.try_admit(self, free_slots);
                    pending.extend(newly_admitted);
                }
            }

            let context_limit = self.info.context;
            let can_lookahead = pending.is_empty()
                && active.iter().all(|run| {
                    !run.job.is_cancelled()
                        && run
                            .max_tokens
                            .is_none_or(|limit| run.generated.len() + 1 < limit)
                        && run.session.seq_len().saturating_add(2) <= context_limit
                        && run
                            .thinking_budget
                            .as_ref()
                            .is_none_or(|tb| !thinking_budget_might_trigger(tb, 1))
                });

            let next_slot = 1 - cur_slot;
            let pending_next = if can_lookahead {
                self.ensure_kv_pool_headroom(num_lanes.saturating_mul(8));
                let token_bufs: Vec<metal::nn::Buffer> = active
                    .iter()
                    .map(|r| r.sampler.chosen_buffer(cur_slot).clone())
                    .collect();
                let next_steps: Vec<u64> = active
                    .iter()
                    .map(|r| (r.generated.len() + 1) as u64)
                    .collect();
                let next_res = if num_lanes == 1 {
                    let run = &mut active[0];
                    let sampler = &mut run.sampler;
                    self.model.forward_single_lane_from_token_buf_deferred(
                        &mut run.session,
                        &token_bufs[0],
                        1,
                        next_slot,
                        |enc, logits| sampler.encode_to_slot(enc, logits, next_steps[0], next_slot),
                    )
                } else {
                    let mut sessions = Vec::with_capacity(num_lanes);
                    let mut samplers = Vec::with_capacity(num_lanes);
                    for run in active.iter_mut() {
                        sessions.push(&mut run.session);
                        samplers.push(&mut run.sampler);
                    }
                    self.model.forward_lanes_from_token_bufs_deferred(
                        &mut sessions,
                        &token_bufs,
                        1,
                        next_slot,
                        |enc, logits| {
                            for (row, sampler) in samplers.iter_mut().enumerate() {
                                sampler.encode_row_to_slot(
                                    enc,
                                    logits,
                                    row,
                                    next_steps[row],
                                    next_slot,
                                )?;
                            }
                            Ok(())
                        },
                    )
                };
                match next_res {
                    Ok(d) => {
                        #[cfg(test)]
                        {
                            self.decode_forward_count += 1;
                        }
                        Some(d)
                    }
                    Err(err) => {
                        let _ = self.model.finish_deferred_lanes(pending_cur, &mut []);
                        return Err(map_model_error(err));
                    }
                }
            } else {
                None
            };

            let wait_cur = {
                let mut sessions: Vec<&mut Inkling2GpuSession> =
                    active.iter_mut().map(|r| &mut r.session).collect();
                self.model.finish_deferred_lanes(pending_cur, &mut sessions)
            };
            if let Err(err) = wait_cur {
                if let Some(pn) = pending_next {
                    let _ = self.model.finish_deferred_lanes(pn, &mut []);
                }
                return Err(map_model_error(err));
            }

            let mut lane_states = Vec::with_capacity(num_lanes);
            for run in active.iter_mut() {
                let st = match run.sampler.chosen_at(cur_slot) {
                    Err(err) => LookaheadLaneState::Fail(map_gpu_error(err)),
                    Ok(tok) => {
                        if run.job.is_cancelled() {
                            LookaheadLaneState::Finish(FinishReason::Cancelled, None)
                        } else if !run.ignore_eos && self.eos.contains(&tok) {
                            LookaheadLaneState::Finish(FinishReason::Eos, None)
                        } else {
                            match self.tokenizer.decode_bytes(&[tok]) {
                                Err(err) => LookaheadLaneState::Fail(GenerationError::Tokenizer(
                                    err.to_string(),
                                )),
                                Ok(piece) => {
                                    if let Some(adapter) = &mut run.chat_adapter {
                                        let mut adapted = Vec::new();
                                        adapter.push_token(tok, &piece, &mut adapted);
                                        run.text_filter.push_all(&adapted);
                                    } else {
                                        run.text_filter.push_all(&piece);
                                    }
                                    run.generated.push(tok);
                                    run.all_tokens.push(tok);
                                    run.lookup_index.push_token(tok);
                                    run.sampler.push_history(tok);
                                    run.anchor = tok;

                                    if let Some(stop) = run.text_filter.take_stopped() {
                                        LookaheadLaneState::Finish(
                                            FinishReason::StopString,
                                            Some(stop),
                                        )
                                    } else if run
                                        .text_filter
                                        .take_ready()
                                        .is_some_and(|chunk_text| !run.job.send_chunk(chunk_text))
                                    {
                                        LookaheadLaneState::Finish(FinishReason::Cancelled, None)
                                    } else if run
                                        .max_tokens
                                        .is_some_and(|limit| run.generated.len() >= limit)
                                    {
                                        LookaheadLaneState::Finish(FinishReason::MaxTokens, None)
                                    } else if run.thinking_budget.as_mut().is_some_and(|tb| {
                                        tb.observe_token(tok)
                                            == crate::thinking::ThinkingStepOutcome::TriggerClose
                                    }) {
                                        LookaheadLaneState::TriggerThinkingClose
                                    } else if run.session.seq_len() >= context_limit {
                                        LookaheadLaneState::Finish(FinishReason::ContextFull, None)
                                    } else {
                                        LookaheadLaneState::Live
                                    }
                                }
                            }
                        }
                    }
                };
                lane_states.push(st);
            }

            let all_live = lane_states
                .iter()
                .all(|st| matches!(st, LookaheadLaneState::Live));
            if all_live && pending.is_empty() {
                if let Some(pn) = pending_next {
                    self.enforce_memory_pressure();
                    pending_cur = pn;
                    cur_slot = next_slot;
                    continue;
                }
            }

            if let Some(pn) = pending_next {
                let wait_next = {
                    let mut selective: Vec<Option<&mut Inkling2GpuSession>> = active
                        .iter_mut()
                        .zip(lane_states.iter())
                        .map(|(r, st)| {
                            matches!(st, LookaheadLaneState::Live).then_some(&mut r.session)
                        })
                        .collect();
                    self.model
                        .finish_deferred_lanes_selective(pn, &mut selective)
                };
                wait_next.map_err(map_model_error)?;

                for (row, st) in lane_states.iter_mut().enumerate() {
                    if matches!(st, LookaheadLaneState::Live) {
                        match active[row].sampler.chosen_at(next_slot) {
                            Ok(next_tok) => active[row].queued.push_back(next_tok),
                            Err(err) => *st = LookaheadLaneState::Fail(map_gpu_error(err)),
                        }
                    }
                }
            }

            let mut any_thinking_close = false;
            for (row, st) in lane_states.into_iter().enumerate().rev() {
                match st {
                    LookaheadLaneState::Live => {}
                    LookaheadLaneState::TriggerThinkingClose => {
                        any_thinking_close = true;
                    }
                    LookaheadLaneState::Finish(reason, stop) => {
                        let run = active.remove(row);
                        self.finish_active_run(run, reason, stop, intake);
                    }
                    LookaheadLaneState::Fail(err) => {
                        let run = active.remove(row);
                        self.fail_active_run(run, err, intake);
                    }
                }
            }
            if any_thinking_close {
                self.inject_pending_thinking_closures(active, intake);
            }
            return Ok(());
        }
    }

    fn fail_all_in_flight(
        &mut self,
        err: GenerationError,
        active: &mut Vec<ActiveRun>,
        prefilling: &mut VecDeque<PrefillTask>,
        pending: &mut VecDeque<Job>,
        intake: &mut Option<&mut ContinuousIntake<'_>>,
    ) {
        let msg = err.to_string();
        for run in active.drain(..) {
            self.fail_active_run(run, GenerationError::Device(msg.clone()), intake);
        }
        while let Some(task) = prefilling.pop_front() {
            let events = Arc::clone(&task.job.events);
            task.job.fail(GenerationError::Device(msg.clone()));
            if let Some(i) = intake.as_deref_mut() {
                i.forget_job(&events);
            }
            self.recycle_prefill_task(task);
        }
        while let Some(job) = pending.pop_front() {
            let events = Arc::clone(&job.events);
            job.mark_started();
            job.fail(GenerationError::Device(msg.clone()));
            if let Some(i) = intake.as_deref_mut() {
                i.forget_job(&events);
            }
        }
    }

    fn serve_continuous(
        &mut self,
        first_batch: Vec<Job>,
        mut intake: Option<&mut ContinuousIntake<'_>>,
    ) {
        let cap = self.pool_cap();
        let mut pending: VecDeque<Job> = first_batch.into_iter().collect();
        let mut prefilling: VecDeque<PrefillTask> = VecDeque::new();
        let mut active: Vec<ActiveRun> = Vec::new();

        loop {
            self.enforce_memory_pressure();

            // 1. Drain any pending output tokens and settle finished / cancelled lanes.
            self.drain_and_settle_active(&mut active, &mut intake);

            // 2. Admit waiting requests up to `max_concurrency` (`active + prefilling <= cap`).
            let initial_free = cap.saturating_sub(active.len() + prefilling.len());
            if initial_free > pending.len() {
                if let Some(i) = intake.as_deref_mut() {
                    let newly_admitted = i.try_admit(self, initial_free - pending.len());
                    pending.extend(newly_admitted);
                    // Coalesce simultaneous HTTP micro-bursts (`2x / 4x / 8x` arriving within
                    // `< 1 ms` over localhost TCP) when idle so all lanes enter `pending`
                    // together (`burst_total == N` -> 1 packed prefill pass + parallel image prep).
                    if cap >= 2
                        && active.is_empty()
                        && prefilling.is_empty()
                        && (1..cap).contains(&pending.len())
                    {
                        let has_visual = |j: &Job| {
                            j.request.prompt.is_none()
                                && j.request.messages.iter().any(|msg| {
                                    msg.content
                                        .parts()
                                        .iter()
                                        .any(|part| matches!(part, ContentPart::Visual(_)))
                                })
                        };
                        let warm_visual = !self.visual_feature_cache.entries.is_empty();
                        let mut idle_polls = 0usize;
                        let mut any_images = pending.iter().any(has_visual);
                        for step in 0..480usize {
                            if step >= 48 && !any_images {
                                break;
                            }
                            std::thread::sleep(std::time::Duration::from_micros(if step == 0 {
                                200
                            } else {
                                380
                            }));
                            let rem = cap.saturating_sub(pending.len());
                            if rem == 0 {
                                break;
                            }
                            let more = i.try_admit(self, rem);
                            let got_more = !more.is_empty();
                            if got_more && !any_images {
                                any_images = more.iter().any(has_visual);
                            }
                            pending.extend(more);
                            if pending.len() >= cap {
                                break;
                            }
                            if got_more {
                                idle_polls = 0;
                            } else {
                                idle_polls += 1;
                                if pending.len() <= 1 {
                                    let first_cap = if !any_images {
                                        1
                                    } else if warm_visual {
                                        8
                                    } else {
                                        3
                                    };
                                    if idle_polls >= first_cap {
                                        break;
                                    }
                                } else {
                                    let multi_cap = if !any_images { 11 } else { 125 };
                                    if idle_polls >= multi_cap {
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if !active.is_empty() && !pending.is_empty() {
                for run in active.iter_mut() {
                    if run.pending_checkpoints.is_some() {
                        let _ = Self::flush_run_pending_prefill_spec(
                            &self.model,
                            &self.speculator,
                            run,
                        );
                        Self::flush_run_pending_checkpoints(
                            &mut self.prefix_cache,
                            &self.speculator,
                            run,
                            true,
                        );
                    }
                }
            }
            let admit_count = cap
                .saturating_sub(active.len() + prefilling.len())
                .min(pending.len());
            if admit_count >= 2 {
                self.prewarm_pending_images(&pending, admit_count);
            }
            let burst_total = active.len() + prefilling.len() + admit_count;
            while active.len() + prefilling.len() < cap {
                if pending.is_empty() {
                    let free_slots = cap - (active.len() + prefilling.len());
                    if let Some(i) = intake.as_deref_mut() {
                        let newly_admitted = i.try_admit(self, free_slots);
                        pending.extend(newly_admitted);
                    }
                }
                let Some(job) = pending.pop_front() else {
                    break;
                };
                job.mark_started();
                let in_flight =
                    burst_total.max(active.len() + prefilling.len() + pending.len() + 1);
                let t_admit = Instant::now();
                let had_active_decode = !active.is_empty();
                match self.admit_job(job, in_flight, &mut intake) {
                    AdmitOutcome::Settled => {}
                    AdmitOutcome::Prefilling(task) => prefilling.push_back(*task),
                    AdmitOutcome::Active(run) => active.push(*run),
                }
                if had_active_decode {
                    let admit_ms = t_admit.elapsed().as_secs_f64() * 1_000.0;
                    // Credit expensive prefix-cache/SSD restore latency into decode time
                    // debt so active decoders run before the newly admitted prefill chunk.
                    if admit_ms >= 25.0 {
                        self.time_debt.record_contended_prefill(admit_ms);
                    }
                }
            }

            if active.is_empty() && prefilling.is_empty() && pending.is_empty() {
                break;
            }

            // 3. Prefill scheduling:
            // - When `active` is empty (no live decode streams yet) and unified memory
            //   pressure is normal, advance up to `PREFILL_COLD_BLOCK_ROWS` rows
            //   per pass with balanced tail splitting.
            // - When `active` is non-empty, size contended chunks around `150 ms`
            //   within `[64, 2048]` and hold prefill while `time_debt` owes
            //   back-to-back decode rounds (`decode_share * prefill_ms`).
            self.time_debt.drop_if_uncontended(!active.is_empty());
            let critical_pressure = self.memory_guard.level() == MemoryPressureLevel::Critical;
            let uncontended = active.is_empty() && !critical_pressure;
            let hold_prefill_for_decode = !active.is_empty() && self.time_debt.owes_decode();
            let mut max_prefill_passes = if active.is_empty() {
                prefilling.len()
            } else if hold_prefill_for_decode {
                0
            } else {
                usize::from(!prefilling.is_empty())
            };
            let mut prefill_passes = 0usize;
            while prefill_passes < max_prefill_passes {
                if uncontended && !active.is_empty() {
                    break;
                }
                let next_idx = if prefilling.len() <= 1 {
                    0
                } else {
                    let candidates: Vec<SrptPrefillCandidate> = prefilling
                        .iter()
                        .enumerate()
                        .map(|(i, t)| {
                            let has_pending_vis = t.visual_spans.iter().any(|s| {
                                t.cursor < s.key.start.saturating_add(s.key.len)
                                    && t.prefill_end > s.key.start
                            });
                            let is_visual_leader = has_pending_vis
                                && prefilling.iter().enumerate().any(|(j, other)| {
                                    j != i
                                        && other.visual_spans.iter().any(|os| {
                                            t.visual_spans
                                                .iter()
                                                .any(|ts| ts.key.digest == os.key.digest)
                                        })
                                });
                            SrptPrefillCandidate {
                                slot_index: i,
                                remaining_prefill_tokens: t.prefill_end.saturating_sub(t.cursor),
                                submission_order: t.submission_order,
                                overtaken: t.overtaken,
                                is_visual_leader,
                            }
                        })
                        .collect();
                    select_srpt_prefill_slot(&candidates, MAX_PREFILL_OVERTAKES).unwrap_or(0)
                };
                let Some(mut task) = prefilling.remove(next_idx) else {
                    break;
                };
                if task.job.is_cancelled() {
                    let events = Arc::clone(&task.job.events);
                    let prompt_len = task.prompt_tokens.len();
                    task.job.finish(
                        Outcome::new(FinishReason::Cancelled, prompt_len, 0, None)
                            .with_cache_usage(task.cached_tokens, task.cache_creation_tokens),
                    );
                    if let Some(i) = intake.as_deref_mut() {
                        i.forget_job(&events);
                    }
                    self.recycle_prefill_task(task);
                    continue;
                }
                self.try_advance_prefill_task_from_cache(&mut task);
                prefill_passes += 1;
                let (task_block_cap, task_balanced) = task_prefill_chunk_budget(
                    &self.prefill_latency,
                    uncontended,
                    critical_pressure,
                    task.cursor,
                );
                let (chunk_end, is_fused_final, has_visual) =
                    Self::next_prefill_plan(&task, task_block_cap, task_balanced);
                if has_visual {
                    task.overtaken = 0;
                    record_prefill_overtakes(
                        &mut prefilling,
                        task.submission_order,
                        MAX_PREFILL_OVERTAKES,
                    );
                    self.step_prefill_visual_chunk(
                        task,
                        chunk_end,
                        is_fused_final,
                        &mut active,
                        &mut prefilling,
                        &mut intake,
                    );
                } else {
                    // Deduplicate any uncached page-aligned common prefix shared across >= 2
                    // queued multi-branch requests (e.g. shared Turn-1 assistant reply + Turn-2
                    // prompt prefix before per-branch suffixes) so the shared pages are prefilled
                    // and committed to `InklingPrefixCache` once rather than `N` times.
                    if self.prefix_cache.is_some() && !prefilling.is_empty() {
                        let page = self.model.page_size().max(1);
                        let base_cursor = task.cursor;
                        let task_max_aligned =
                            ((task.prefill_end / page) * page).min(base_cursor + task_block_cap);
                        if task_max_aligned >= base_cursor + page {
                            let mut matching_peers = 0usize;
                            let mut shared_end = task_max_aligned;
                            for peer in &prefilling {
                                if peer.job.is_cancelled()
                                    || peer.cursor != base_cursor
                                    || peer.prefill_end < base_cursor + page
                                {
                                    continue;
                                }
                                if (!task.visual_spans.is_empty() || !peer.visual_spans.is_empty())
                                    && !task
                                        .visual_spans
                                        .iter()
                                        .map(|s| s.key)
                                        .eq(peer.visual_spans.iter().map(|s| s.key))
                                {
                                    continue;
                                }
                                let peer_lim = ((peer.prefill_end / page) * page).min(shared_end);
                                if peer_lim < base_cursor + page {
                                    continue;
                                }
                                let a = &task.prompt_tokens[base_cursor..peer_lim];
                                let b = &peer.prompt_tokens[base_cursor..peer_lim];
                                let lcp =
                                    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count();
                                let aligned_end = ((base_cursor + lcp) / page) * page;
                                let peer_vis_overlap = peer.visual_spans.iter().any(|s| {
                                    base_cursor < s.key.start + s.key.len
                                        && aligned_end > s.key.start
                                });
                                if !peer_vis_overlap && aligned_end >= base_cursor + page {
                                    matching_peers += 1;
                                    shared_end = shared_end.min(aligned_end);
                                }
                            }
                            let shared_rows = shared_end.saturating_sub(base_cursor);
                            if matching_peers >= 1
                                && shared_rows >= page
                                && matching_peers.saturating_mul(shared_rows) >= 64
                            {
                                while task.ckpt_idx < task.checkpoints.len()
                                    && task.checkpoints[task.ckpt_idx] <= base_cursor
                                {
                                    task.ckpt_idx += 1;
                                }
                                if task.checkpoints.get(task.ckpt_idx) != Some(&shared_end) {
                                    task.checkpoints.insert(task.ckpt_idx, shared_end);
                                }
                                if active.is_empty() {
                                    max_prefill_passes = max_prefill_passes.saturating_add(1);
                                }
                                task.overtaken = 0;
                                record_prefill_overtakes(
                                    &mut prefilling,
                                    task.submission_order,
                                    MAX_PREFILL_OVERTAKES,
                                );
                                self.step_single_prefill_chunk(
                                    task,
                                    shared_end,
                                    false,
                                    &[],
                                    &mut active,
                                    &mut prefilling,
                                    &mut intake,
                                );
                                continue;
                            }
                        }
                    }

                    let mut packed_rows = chunk_end - task.cursor;
                    let can_pack_cached_burst = decode_batch_enabled()
                        && !prefilling.is_empty()
                        && (task.cached_tokens > 0 || task.cursor > 0)
                        && packed_rows <= 160;
                    if can_pack_cached_burst {
                        task.ckpt_idx = task.checkpoints.len();
                    }
                    let first_has_ckpt = task
                        .checkpoints
                        .get(task.ckpt_idx)
                        .is_some_and(|&d| d > task.cursor && d <= chunk_end);
                    let pack_cap = if !first_has_ckpt && packed_rows <= 160 && !critical_pressure {
                        PREFILL_COLD_BLOCK_ROWS
                    } else {
                        task_block_cap
                    };
                    let mut group = vec![(task, chunk_end, is_fused_final)];
                    if decode_batch_enabled() && !first_has_ckpt && packed_rows < pack_cap {
                        let mut skipped = VecDeque::new();
                        while let Some(mut next_task) = prefilling.pop_front() {
                            if next_task.job.is_cancelled() {
                                let events = Arc::clone(&next_task.job.events);
                                let prompt_len = next_task.prompt_tokens.len();
                                next_task.job.finish(
                                    Outcome::new(FinishReason::Cancelled, prompt_len, 0, None)
                                        .with_cache_usage(
                                            next_task.cached_tokens,
                                            next_task.cache_creation_tokens,
                                        ),
                                );
                                if let Some(i) = intake.as_deref_mut() {
                                    i.forget_job(&events);
                                }
                                self.recycle_prefill_task(next_task);
                                continue;
                            }
                            self.try_advance_prefill_task_from_cache(&mut next_task);
                            let (next_block_cap, _) = task_prefill_chunk_budget(
                                &self.prefill_latency,
                                false,
                                critical_pressure,
                                next_task.cursor,
                            );
                            let (n_end, n_fused, n_vis) =
                                Self::next_prefill_plan(&next_task, next_block_cap, false);
                            let n_rows = n_end - next_task.cursor;
                            if !n_vis
                                && (next_task.cached_tokens > 0 || next_task.cursor > 0)
                                && n_rows <= 160
                            {
                                next_task.ckpt_idx = next_task.checkpoints.len();
                            }
                            let next_has_ckpt = next_task
                                .checkpoints
                                .get(next_task.ckpt_idx)
                                .is_some_and(|&d| d > next_task.cursor && d <= n_end);
                            // Avoid delaying a finishing short prefill with an unfinished
                            // deep-KV peer's full-context attention scan.
                            let deep_kv_non_finishing =
                                is_fused_final && !n_fused && next_task.cursor >= 8_192;
                            if !n_vis
                                && !next_has_ckpt
                                && !deep_kv_non_finishing
                                && packed_rows + n_rows <= pack_cap
                            {
                                packed_rows += n_rows;
                                group.push((next_task, n_end, n_fused));
                                if packed_rows == pack_cap {
                                    break;
                                }
                            } else {
                                skipped.push_back(next_task);
                            }
                        }
                        while let Some(s) = skipped.pop_back() {
                            prefilling.push_front(s);
                        }
                    }
                    let mut youngest_served_order = 0u64;
                    for (served_task, _, _) in &mut group {
                        served_task.overtaken = 0;
                        youngest_served_order =
                            youngest_served_order.max(served_task.submission_order);
                    }
                    record_prefill_overtakes(
                        &mut prefilling,
                        youngest_served_order,
                        MAX_PREFILL_OVERTAKES,
                    );
                    self.step_prefill_text_group(group, &mut active, &mut prefilling, &mut intake);
                }
            }

            // Settle any newly promoted lane that has `max_tokens == Some(0)`, cancelled,
            // or already emitted Token 0 via fused final prefill.
            if prefill_passes > 0 || active.iter().any(|r| !r.queued.is_empty()) {
                self.drain_and_settle_active(&mut active, &mut intake);
            }
            if active.is_empty() {
                continue;
            }

            self.ensure_kv_pool_headroom(active.len().saturating_mul(8));

            // 4. Advance active decode / speculative verification lanes together.
            // Keep isolated-`InklingSpecLane` speculation active while concurrent
            // requests are chunk-prefilling (`step_prefill_*` flushes any active
            // deferred commits before writing into the shared capture buffer).
            let decode_t0 = Instant::now();
            let step_outcome: Result<(), GenerationError> = if active.len() == 1
                && self.speculator.is_some()
                && (prefilling.is_empty() || active[0].spec_lane.is_some())
            {
                let res = self.step_single_speculative(&mut active[0]);
                if let Err(err) = res {
                    let run = active.remove(0);
                    self.fail_active_run(run, err, &mut intake);
                }
                Ok(())
            } else if active.len() >= 2 && decode_batch_enabled() && self.speculator.is_some() {
                match self.try_step_speculative_batch(&mut active, &mut intake) {
                    Ok(true) => Ok(()),
                    Ok(false) => self.step_decode_lanes(&mut active, &mut intake),
                    Err(err) => Err(err),
                }
            } else if self.can_enter_lookahead_decode(&active, &prefilling, &pending) {
                self.run_lookahead_decode_lanes(&mut active, &mut pending, &mut intake)
            } else {
                self.step_decode_lanes(&mut active, &mut intake)
            };
            self.time_debt
                .record_decode_round(decode_t0.elapsed().as_secs_f64() * 1000.0);

            if let Err(err) = step_outcome {
                self.fail_all_in_flight(
                    err,
                    &mut active,
                    &mut prefilling,
                    &mut pending,
                    &mut intake,
                );
                break;
            }

            self.drain_and_settle_active(&mut active, &mut intake);
            self.time_debt.drop_if_uncontended(!active.is_empty());
        }
        self.maybe_save_expert_hotset(false);
    }

    fn enforce_memory_pressure(&mut self) {
        let had_prior_warn = self.memory_guard.has_prior_warn_shed();
        match self.memory_guard.enforce(None) {
            None => {}
            Some(crate::memory_guard::ShedAction::TrimWarn(_)) => {
                if let Some(cache) = &mut self.prefix_cache {
                    let live_before = cache.stats().live_bytes;
                    let floor = (cache.hot_bytes as f64
                        * crate::memory_guard::WARN_LIVE_FLOOR_FRACTION)
                        as u64;
                    if !had_prior_warn || live_before > floor {
                        let rep = cache.evict_warn_bytes(crate::memory_guard::WARN_MAX_SHED_BYTES);
                        if rep.evicted > 0 {
                            metal::log_warn!(
                                metal::log::LogDomain::Cache,
                                model = inkling2::MODEL_TYPE,
                                "memory_pressure trigger=TrimWarn evicted={} live_bytes={live_before}->{} budget_bytes={} floor_bytes={floor}",
                                rep.evicted,
                                rep.live_bytes,
                                cache.hot_bytes
                            );
                        }
                    }
                }
                self.free_sessions.truncate(4);
                self.free_samplers.truncate(4);
                self.free_spec_lanes.truncate(4);
            }
            Some(crate::memory_guard::ShedAction::ClearCritical(_)) => {
                if let Some(cache) = &mut self.prefix_cache {
                    let live_before = cache.stats().live_bytes;
                    let leaf_depths: Vec<usize> = cache
                        .live_leaf_indices()
                        .into_iter()
                        .map(|i| cache.tracked_entries[i].key_tokens.len())
                        .collect();
                    let rep = cache.evict_fraction(1.0);
                    if rep.evicted > 0 || live_before > 0 {
                        metal::log_warn!(
                            metal::log::LogDomain::Cache,
                            model = inkling2::MODEL_TYPE,
                            "memory_pressure trigger=ClearCritical evicted={} depths={leaf_depths:?} live_bytes={live_before}->{} budget_bytes={}",
                            rep.evicted,
                            rep.live_bytes,
                            cache.hot_bytes
                        );
                    }
                }
                self.visual_feature_cache.evict_fraction(1.0);
                self.prepared_image_cache.borrow_mut().evict_fraction(1.0);
                self.free_sessions.truncate(1);
                self.free_samplers.truncate(1);
                self.free_spec_lanes.truncate(1);
                let _ = self.model.trim_workspace(PREFILL_BLOCK_ROWS);
            }
        }
    }
}

impl Drop for InklingResident {
    fn drop(&mut self) {
        self.maybe_save_expert_hotset(true);
    }
}

impl Resident for InklingResident {
    fn info(&self) -> EngineInfo {
        self.info.clone()
    }

    fn planned_uma_bytes(&self) -> Option<u64> {
        Some(self.planned_uma_bytes)
    }

    fn run(&mut self, job: Job) {
        self.serve_continuous(vec![job], None);
    }

    fn run_group(&mut self, jobs: Vec<Job>) {
        self.serve_continuous(jobs, None);
    }

    fn run_continuous(&mut self, first_batch: Vec<Job>, intake: &mut ContinuousIntake<'_>) {
        self.serve_continuous(first_batch, Some(intake));
    }

    fn is_lpm_enabled(&self) -> bool {
        self.prefix_cache.is_some()
    }

    fn prefix_affinity(&self, request: &GenerationRequest) -> PrefixAffinity {
        let Some(cache) = &self.prefix_cache else {
            return PrefixAffinity::default();
        };
        let Ok(tokenized) = self.render_and_tokenize(request) else {
            return PrefixAffinity::default();
        };
        let visual_keys: Vec<VisualPrefixSpan> =
            tokenized.visual_spans.iter().map(|s| s.key).collect();
        cache.probe_affinity(&tokenized.tokens, &visual_keys, self.speculator.is_some())
    }

    fn on_memory_pressure(&mut self) {
        self.enforce_memory_pressure();
    }

    #[cfg(test)]
    fn decode_forwards(&self) -> usize {
        self.decode_forward_count
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::path::{Path, PathBuf};

    use serde_json::json;

    use crate::{
        ActivationFormat, Engine, EngineConfig, FinishReason, GenerationRequest, KvFormat,
        PrefixCacheConfig, SamplingOverrides, SpeculativeConfig, StreamEvent,
    };

    fn f32_to_bf16_rne(val: f32) -> u16 {
        let bits = val.to_bits();
        let lsb = (bits >> 16) & 1;
        ((bits.wrapping_add(0x7FFF + lsb)) >> 16) as u16
    }

    fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
        vals.iter()
            .flat_map(|&v| f32_to_bf16_rne(v).to_le_bytes())
            .collect()
    }

    fn f32_bytes(vals: &[f32]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    struct SafetensorsWriter {
        entries: BTreeMap<String, serde_json::Value>,
        payload: Vec<u8>,
    }

    impl SafetensorsWriter {
        fn new() -> Self {
            Self {
                entries: BTreeMap::new(),
                payload: Vec::new(),
            }
        }

        fn add(&mut self, name: &str, dtype: &str, shape: &[usize], bytes: &[u8]) {
            let start = self.payload.len();
            self.payload.extend_from_slice(bytes);
            let end = self.payload.len();
            self.entries.insert(
                name.to_string(),
                json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [start, end],
                }),
            );
        }

        fn add_bf16_det(&mut self, name: &str, shape: &[usize], seed: u64, scale: f32) {
            let n: usize = shape.iter().product();
            let mut state = seed | 1;
            let vals: Vec<f32> = (0..n)
                .map(|_| {
                    state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
                    let mut z = state;
                    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                    z ^= z >> 31;
                    let u = ((z >> 40) as f32) * (1.0 / ((1u32 << 24) as f32));
                    (u * 2.0 - 1.0) * scale
                })
                .collect();
            self.add(name, "BF16", shape, &bf16_bytes(&vals));
        }

        fn add_norm(&mut self, name: &str, len: usize) {
            self.add(name, "BF16", &[len], &bf16_bytes(&vec![1.0f32; len]));
        }

        fn add_f32_const(&mut self, name: &str, shape: &[usize], val: f32) {
            let n: usize = shape.iter().product();
            self.add(name, "F32", shape, &f32_bytes(&vec![val; n]));
        }

        fn save(&self, path: &Path) {
            let hdr = serde_json::to_vec(&self.entries).unwrap();
            let mut buf = (hdr.len() as u64).to_le_bytes().to_vec();
            buf.extend_from_slice(&hdr);
            buf.extend_from_slice(&self.payload);
            std::fs::write(path, buf).unwrap();
        }
    }

    fn write_minimal_tokenizer(dir: &Path) {
        let mut vocab = serde_json::Map::new();
        let mut byte_to_char = ['\0'; 256];
        let mut assigned = [false; 256];
        for b in (0x21..=0x7Eu8).chain(0xA1..=0xACu8).chain(0xAE..=0xFFu8) {
            byte_to_char[b as usize] = b as char;
            assigned[b as usize] = true;
        }
        let mut next_cp = 256u32;
        for b in 0..256usize {
            if !assigned[b] {
                byte_to_char[b] = char::from_u32(next_cp).unwrap();
                next_cp += 1;
            }
            vocab.insert(byte_to_char[b].to_string(), json!(b as u32));
        }
        let specials = [
            (256u32, "<|endoftext|>"),
            (257, "<|message_user|>"),
            (258, "<|message_model|>"),
            (259, "<|message_system|>"),
            (260, "<|message_tool|>"),
            (261, "<|content_text|>"),
            (262, "<|content_model_end_sampling|>"),
            (263, "<|content_thinking|>"),
            (264, "<|end_message|>"),
            (265, "<|content_xml|>"),
            (266, "<|content_invoke_tool_json|>"),
            (267, "<|mask|>"),
        ];
        let added: Vec<serde_json::Value> = specials
            .iter()
            .map(|(id, content)| {
                json!({
                    "id": id,
                    "content": content,
                    "single_word": false,
                    "lstrip": false,
                    "rstrip": false,
                    "normalized": false,
                    "special": true
                })
            })
            .collect();
        let doc = json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": added,
            "normalizer": null,
            "pre_tokenizer": {
                "type": "Split",
                "pattern": {"Regex": "."}
            },
            "post_processor": null,
            "decoder": {
                "type": "ByteLevel",
                "add_prefix_space": false,
                "trim_offsets": true,
                "use_regex": true
            },
            "model": {
                "type": "BPE",
                "dropout": null,
                "unk_token": null,
                "continuing_subword_prefix": null,
                "end_of_word_suffix": null,
                "fuse_unk": false,
                "byte_fallback": false,
                "ignore_merges": false,
                "vocab": vocab,
                "merges": []
            }
        });
        std::fs::write(dir.join("tokenizer.json"), doc.to_string()).unwrap();
    }

    /// Write a synthetic `Inkling2Loop` + matching `DFlash2` drafter (`hidden_size = 64`
    /// or `128`, with `AttentionSplit::COMPILED` `[32, 8, 128]` for DFlash2).
    fn write_synthetic_inkling_and_dflash(tag: &str) -> (PathBuf, PathBuf) {
        let base = std::env::temp_dir().join(format!(
            "genie-engine-inkling2-{tag}-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&base);
        let model_dir = base.join("model");
        let draft_dir = base.join("drafter");
        std::fs::create_dir_all(&model_dir).unwrap();
        std::fs::create_dir_all(&draft_dir).unwrap();

        let d = 64usize;
        let vocab_pad = 320usize;
        let vocab_eff = 268usize; // > 267 (<|mask|>)
        let num_layers = 4usize; // prelude [0], core [1..3) x 2 passes, coda [3] -> 6 virtual visits

        let cfg = json!({
            "architectures": ["Inkling2LoopForConditionalGeneration"],
            "model_type": "inkling2_loop",
            "eos_token_id": 262,
            "text_config": {
                "model_type": "inkling2_loop_text",
                "model_max_length": 256,
                "hidden_size": d,
                "num_hidden_layers": num_layers,
                "vocab_size": vocab_pad,
                "unpadded_vocab_size": vocab_eff,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 16,
                "d_rel": 8,
                "rel_extent": 8,
                "log_scaling_n_floor": 2,
                "log_scaling_alpha": 0.12,
                "rms_norm_eps": 1e-6,
                "qk_l2_clip_threshold": 22.627416997969522,
                "rel_l2_clip_threshold": 8.0,
                "local_layer_ids": [0, 2],
                "sconv_kernel_size": 4,
                "final_logit_softcapping": 30.0,
                "sliding_window_size": 8,
                "n_layers_per_attn_res_block": 2,
                "attn_res_normalize_values": true,
                "n_routed_experts": 4,
                "num_experts_per_tok": 2,
                "intermediate_size": 64,
                "mlp_gate_softcap": 4.0,
                "mlp_up_softcap": 25.0,
                "route_scale": 8.0,
                "use_gate_bias": true,
                "loop_config": {
                    "core_start": 1,
                    "core_end": 3,
                    "num_passes": 2,
                    "gate_rank": 16,
                    "is_varloop": false
                }
            }
        });
        std::fs::write(model_dir.join("config.json"), cfg.to_string()).unwrap();
        write_minimal_tokenizer(&model_dir);

        let mut sw = SafetensorsWriter::new();
        sw.add_bf16_det(
            "model.language_model.embed_tokens.weight",
            &[vocab_pad, d],
            10,
            0.3,
        );
        sw.add_norm("model.language_model.embed_norm.weight", d);
        sw.add_norm("model.language_model.norm.weight", d);
        sw.add_bf16_det("lm_head.weight", &[vocab_pad, d], 20, 0.3);
        sw.add_f32_const("model.language_model.final_input.query", &[d], 0.1);
        sw.add_f32_const("model.language_model.message_input.query", &[2, 4, d], 0.1);

        for l in 0..num_layers {
            let p = format!("model.language_model.layers.{l}");
            let is_local = l == 0 || l == 2;
            if is_local {
                sw.add_norm(&format!("{p}.input_layernorm.weight"), d);
                if l > 0 {
                    sw.add_f32_const(&format!("{p}.attention_input.query"), &[d], 0.1);
                }
                sw.add_bf16_det(
                    &format!("{p}.self_attn.k_sconv.conv1d.weight"),
                    &[32, 4, 1],
                    30 + l as u64,
                    0.2,
                );
                sw.add_bf16_det(
                    &format!("{p}.self_attn.v_sconv.conv1d.weight"),
                    &[32, 4, 1],
                    40 + l as u64,
                    0.2,
                );
            } else {
                sw.add_norm(&format!("{p}.q_input_layernorm.weight"), d);
                sw.add_norm(&format!("{p}.k_input_layernorm.weight"), d);
                sw.add_norm(&format!("{p}.v_input_layernorm.weight"), d);
                sw.add_f32_const(&format!("{p}.attention_input.query"), &[3, d], 0.1);
                sw.add_bf16_det(
                    &format!("{p}.self_attn.k_sconv.static_weight"),
                    &[4, 32],
                    50 + l as u64,
                    0.2,
                );
                sw.add_bf16_det(
                    &format!("{p}.self_attn.v_sconv.static_weight"),
                    &[4, 32],
                    60 + l as u64,
                    0.2,
                );
                sw.add_bf16_det(
                    &format!("{p}.self_attn.k_sconv.weight_proj.weight"),
                    &[8, d],
                    70 + l as u64,
                    0.2,
                );
                sw.add_bf16_det(
                    &format!("{p}.self_attn.v_sconv.weight_proj.weight"),
                    &[8, d],
                    80 + l as u64,
                    0.2,
                );
            }
            sw.add_f32_const(&format!("{p}.mlp_input.query"), &[d], 0.1);
            sw.add_bf16_det(
                &format!("{p}.self_attn.q_proj.weight"),
                &[64, d],
                100 + l as u64,
                0.2,
            );
            sw.add_bf16_det(
                &format!("{p}.self_attn.k_proj.weight"),
                &[32, d],
                110 + l as u64,
                0.2,
            );
            sw.add_bf16_det(
                &format!("{p}.self_attn.v_proj.weight"),
                &[32, d],
                120 + l as u64,
                0.2,
            );
            sw.add_bf16_det(
                &format!("{p}.self_attn.r_proj.weight"),
                &[32, d],
                130 + l as u64,
                0.2,
            );
            sw.add_bf16_det(
                &format!("{p}.self_attn.sink_proj.weight"),
                &[4, d],
                140 + l as u64,
                0.2,
            );
            sw.add_bf16_det(
                &format!("{p}.self_attn.gate_proj.weight"),
                &[64, d],
                150 + l as u64,
                0.2,
            );
            sw.add_bf16_det(
                &format!("{p}.self_attn.o_proj.weight"),
                &[d, 64],
                160 + l as u64,
                0.2,
            );
            sw.add_f32_const(&format!("{p}.self_attn.q_l2_clip.scale"), &[64], 1.0);
            sw.add_f32_const(&format!("{p}.self_attn.rel_l2_clip.scale"), &[32], 1.0);
            sw.add_bf16_det(
                &format!("{p}.self_attn.rel_logits_proj.proj"),
                &[8, 8],
                170 + l as u64,
                0.2,
            );
            sw.add_bf16_det(
                &format!("{p}.post_attention_convolution.conv1d.weight"),
                &[d, 4, 1],
                180 + l as u64,
                0.2,
            );
            sw.add_bf16_det(
                &format!("{p}.post_mlp_convolution.conv1d.weight"),
                &[d, 4, 1],
                190 + l as u64,
                0.2,
            );
            sw.add_norm(&format!("{p}.post_attention_layernorm.weight"), d);
            sw.add_bf16_det(
                &format!("{p}.mlp.gate.weight"),
                &[4, d],
                200 + l as u64,
                0.2,
            );
            sw.add_f32_const(&format!("{p}.mlp.gate.e_score_correction_bias"), &[4], 0.0);
            sw.add_bf16_det(
                &format!("{p}.mlp.experts.gate_up_proj.weight"),
                &[4, 128, d],
                210 + l as u64,
                0.2,
            );
            sw.add_bf16_det(
                &format!("{p}.mlp.experts.down_proj.weight"),
                &[4, d, 64],
                220 + l as u64,
                0.2,
            );

            if (1..3).contains(&l) {
                for role in [
                    "q_message_gate",
                    "k_message_gate",
                    "v_message_gate",
                    "mlp_message_gate",
                ] {
                    sw.add_bf16_det(
                        &format!("{p}.{role}.down_proj.weight"),
                        &[16, 2 * d],
                        230 + l as u64,
                        0.2,
                    );
                    sw.add_bf16_det(
                        &format!("{p}.{role}.forget_gate_proj.weight"),
                        &[d, 16],
                        240 + l as u64,
                        0.2,
                    );
                    sw.add_bf16_det(
                        &format!("{p}.{role}.message_gate_proj.weight"),
                        &[d, 16],
                        250 + l as u64,
                        0.2,
                    );
                }
            }
        }
        sw.save(&model_dir.join("model.safetensors"));

        // Matching DFlash2 drafter (`num_target_layers = 6`, `target_layer_ids = [0, 3, 6]`,
        // `final_logit_softcapping = 30.0`, `selector_softcap_mode = "after_correction"`):
        let dflash_cfg = json!({
            "architectures": ["DFlash2DraftModel"],
            "dtype": "bfloat16",
            "hidden_size": d,
            "intermediate_size": 128,
            "is_causal": false,
            "max_position_embeddings": 256,
            "num_attention_heads": 32,
            "num_hidden_layers": 1,
            "num_key_value_heads": 8,
            "num_target_layers": 6,
            "sliding_window": 64,
            "tie_word_embeddings": false,
            "vocab_size": vocab_pad,
            "rope_parameters": {
                "rope_theta": 10000.0,
                "rope_type": "default"
            },
            "dflash_config": {
                "block_size": 4,
                "conv_group_size": 16,
                "conv_kernel_size": 2,
                "mask_token_id": 267,
                "selector_rank": 32,
                "selector_top_k": 4,
                "target_layer_ids": [0, 3, 6],
                "final_logit_softcapping": 30.0,
                "selector_softcap_mode": "after_correction"
            }
        });
        std::fs::write(draft_dir.join("config.json"), dflash_cfg.to_string()).unwrap();

        let mut dw = SafetensorsWriter::new();
        let groups = d / 16; // 4
        let dyn_w = 2 * 2 * groups; // 16
        dw.add_bf16_det("fc.weight", &[d, 3 * d], 301, 0.2);
        dw.add_norm("hidden_norm.weight", d);
        dw.add_norm("norm.weight", d);
        dw.add_bf16_det(
            "candidate_selector.hidden_projection.weight",
            &[32, d],
            302,
            0.2,
        );
        dw.add_bf16_det(
            "candidate_selector.predecessor_codebook",
            &[vocab_pad, 32],
            303,
            0.2,
        );
        dw.add_bf16_det(
            "candidate_selector.successor_codebook",
            &[vocab_pad, 32],
            304,
            0.2,
        );

        dw.add_norm("layers.0.input_layernorm.weight", d);
        dw.add_bf16_det("layers.0.self_attn.q_proj.weight", &[4096, d], 310, 0.15);
        dw.add_bf16_det("layers.0.self_attn.k_proj.weight", &[1024, d], 311, 0.15);
        dw.add_bf16_det("layers.0.self_attn.v_proj.weight", &[1024, d], 312, 0.15);
        dw.add_norm("layers.0.self_attn.q_norm.weight", 128);
        dw.add_norm("layers.0.self_attn.k_norm.weight", 128);
        dw.add_bf16_det("layers.0.self_attn.o_proj.weight", &[d, 4096], 313, 0.15);
        dw.add_bf16_det("layers.0.attention_conv.base_kernel", &[2, 2, d], 314, 0.1);
        dw.add_bf16_det(
            "layers.0.attention_conv.kernel_projection.weight",
            &[dyn_w, d],
            315,
            0.1,
        );
        dw.add_norm("layers.0.post_attention_layernorm.weight", d);
        dw.add_bf16_det("layers.0.mlp_conv.base_kernel", &[2, 2, d], 316, 0.1);
        dw.add_bf16_det(
            "layers.0.mlp_conv.kernel_projection.weight",
            &[dyn_w, d],
            317,
            0.1,
        );
        dw.add_bf16_det("layers.0.mlp.gate_proj.weight", &[128, d], 318, 0.15);
        dw.add_bf16_det("layers.0.mlp.up_proj.weight", &[128, d], 319, 0.15);
        dw.add_bf16_det("layers.0.mlp.down_proj.weight", &[d, 128], 320, 0.15);
        dw.save(&draft_dir.join("model.safetensors"));

        (model_dir, draft_dir)
    }

    fn collect_stream(stream: crate::Stream) -> (String, crate::Outcome) {
        let mut text = String::new();
        while let Some(ev) = stream.next_event() {
            match ev {
                StreamEvent::Chunk { text: c } => text.push_str(&c),
                StreamEvent::Done(out) => return (text, out),
                StreamEvent::Failed(err) => panic!("stream failed unexpectedly: {err}"),
            }
        }
        panic!("stream ended without Done");
    }

    fn take_emitted_ids(prompt_tokens: &[u32], expected_len: usize) -> Vec<u32> {
        let mut guard = super::TEST_EMITTED_TOKENS.lock().unwrap();
        let pos = guard
            .iter()
            .position(|(p, g)| p.as_slice() == prompt_tokens && g.len() == expected_len)
            .unwrap_or_else(|| {
                panic!(
                    "missing recorded emitted tokens for prompt_len={} expected_len={expected_len}",
                    prompt_tokens.len()
                )
            });
        guard.remove(pos).1
    }

    #[cfg(feature = "device-tests")]
    static INKLING_GPU_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[cfg(feature = "device-tests")]
    #[test]
    fn inkling2_engine_auto_detects_caches_prefixes_and_matches_dflash2_greedy_100_percent() {
        let _gpu_guard = INKLING_GPU_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let (model_dir, draft_dir) = write_synthetic_inkling_and_dflash("e2e");
        let base_dir = model_dir.parent().unwrap().to_path_buf();

        let prefix_cfg = PrefixCacheConfig {
            page_size: 4,
            gdn_chunk: 1,
            hot_bytes: 64 * 1024 * 1024,
            ttl_ms: 60_000,
            admission_total_bytes: 128 * 1024 * 1024,
            admission_session_bytes: 128 * 1024 * 1024,
            salt: "test".to_string(),
            cold_dir: None,
            cold_disk_quota: None,
        };

        // 1. Baseline Engine (no speculative, with prefix cache):
        let base_engine = Engine::open(
            &model_dir,
            EngineConfig {
                context: 128,
                queue_capacity: 4,
                max_concurrency: 2,
                ignore_model_generation_config: true,
                overrides: SamplingOverrides {
                    temperature: Some(0.0),
                    ..Default::default()
                },
                prefix_cache: Some(prefix_cfg.clone()),
                speculative: None,
                disable_ane_accelerate: true,
                kv_format: KvFormat::Fp32,
                kv_pool_bytes: None,
                activation_format: ActivationFormat::Fp32,
                gpu_keepalive: false,
                max_images: crate::config::DEFAULT_MAX_IMAGES,
                extra_gguf_shards: Vec::new(),
                mmproj_path: None,
                disable_vision: false,
            },
        )
        .expect("Engine opens Inkling2 checkpoint via auto-detection");

        let info = base_engine.info();
        assert_eq!(info.hidden_size, 64);
        assert_eq!(info.num_hidden_layers, 4);
        assert_eq!(info.full_attention_layers, 2);
        assert_eq!(info.vocab_size, 268);

        let mut req1 = GenerationRequest::from_prompt("abcdefghij");
        req1.max_tokens = Some(12);
        req1.sampling.temperature = Some(0.0);
        let (base_text_1, base_out_1) =
            collect_stream(base_engine.submit(req1).expect("submits req1"));
        assert_eq!(base_out_1.finish_reason, FinishReason::MaxTokens);
        assert_eq!(base_out_1.generated_tokens, 12);
        assert_eq!(base_out_1.cached_tokens, 0);
        assert_eq!(base_out_1.cache_creation_tokens, 8); // floor((10 - 1) / 4) * 4 = 8

        // Repeat same prompt -> hits prefix cache (8 tokens cached) and matches 100%!
        let mut req2 = GenerationRequest::from_prompt("abcdefghij");
        req2.max_tokens = Some(12);
        req2.sampling.temperature = Some(0.0);
        let (base_text_2, base_out_2) =
            collect_stream(base_engine.submit(req2).expect("submits req2"));
        assert_eq!(base_out_2.cached_tokens, 8);
        assert_eq!(base_text_2, base_text_1);

        // Chat request via InklingChatTemplate + InklingStreamAdapter:
        let mut chat_req = GenerationRequest::from_user("hi");
        chat_req.max_tokens = Some(8);
        chat_req.sampling.temperature = Some(0.0);
        let (chat_base_text, chat_base_out) =
            collect_stream(base_engine.submit(chat_req).expect("submits chat"));
        assert_eq!(chat_base_out.generated_tokens, 8);
        base_engine.shutdown();

        // 2. Speculative Engine (+DFlash2 with post-final-norm capture & after_correction softcap):
        let mut spec_cfg = SpeculativeConfig::new(&draft_dir);
        spec_cfg.enablement = spec::Enablement::Forced;
        spec_cfg.min_proposals = 1;

        let spec_engine = Engine::open(
            &model_dir,
            EngineConfig {
                context: 128,
                queue_capacity: 4,
                max_concurrency: 2,
                ignore_model_generation_config: true,
                overrides: SamplingOverrides {
                    temperature: Some(0.0),
                    ..Default::default()
                },
                prefix_cache: Some(prefix_cfg),
                speculative: Some(spec_cfg),
                disable_ane_accelerate: true,
                kv_format: KvFormat::Fp32,
                kv_pool_bytes: None,
                activation_format: ActivationFormat::Fp32,
                gpu_keepalive: false,
                max_images: crate::config::DEFAULT_MAX_IMAGES,
                extra_gguf_shards: Vec::new(),
                mmproj_path: None,
                disable_vision: false,
            },
        )
        .expect("Engine opens Inkling2 + DFlash2 drafter");

        let mut sreq1 = GenerationRequest::from_prompt("abcdefghij");
        sreq1.max_tokens = Some(12);
        sreq1.sampling.temperature = Some(0.0);
        let (spec_text_1, spec_out_1) =
            collect_stream(spec_engine.submit(sreq1).expect("submits sreq1"));
        assert_eq!(spec_out_1.generated_tokens, 12);
        assert_eq!(
            spec_text_1, base_text_1,
            "DFlash2 speculative greedy output MUST match baseline 100.0%"
        );

        // Second speculative run hits both Inkling2 + DrafterContext prefix cache and still matches 100%!
        let mut sreq2 = GenerationRequest::from_prompt("abcdefghij");
        sreq2.max_tokens = Some(12);
        sreq2.sampling.temperature = Some(0.0);
        let (spec_text_2, spec_out_2) =
            collect_stream(spec_engine.submit(sreq2).expect("submits sreq2"));
        assert_eq!(spec_out_2.cached_tokens, 8);
        assert_eq!(spec_text_2, base_text_1);

        // Speculative chat request also matches baseline chat 100.0%!
        let mut schat = GenerationRequest::from_user("hi");
        schat.max_tokens = Some(8);
        schat.sampling.temperature = Some(0.0);
        let (chat_spec_text, _) = collect_stream(spec_engine.submit(schat).expect("submits schat"));
        assert_eq!(chat_spec_text, chat_base_text);

        spec_engine.shutdown();
        let _ = std::fs::remove_dir_all(&base_dir);
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn inkling2_continuous_batching_2x_4x_8x_matches_1x_greedy_with_prefix_cache_and_cancel() {
        let _gpu_guard = INKLING_GPU_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        use crate::engine::Job;
        use crate::memory_guard::{MemoryPressureLevel, MemoryPressureSource};
        use crate::stream::{Cancel, EventQueue};
        use qwen3_5::tokenizer::Tokenizer;
        use std::sync::Arc;

        struct NormalPressure;
        impl MemoryPressureSource for NormalPressure {
            fn level(&self) -> MemoryPressureLevel {
                MemoryPressureLevel::Normal
            }
        }

        let (model_dir, _draft_dir) = write_synthetic_inkling_and_dflash("cb-base");
        let base_dir = model_dir.parent().unwrap().to_path_buf();
        let tok_json = std::fs::read_to_string(model_dir.join("tokenizer.json")).unwrap();
        let tok = Tokenizer::from_json(&tok_json).unwrap();

        let prompts = [
            "shared_system_header_0123456789:alpha",
            "shared_system_header_0123456789:bravo_long",
            "prompt_two_distinct_xyzw",
            "shared_system_header_0123456789:charlie",
            "short_five",
            "another_unique_sequence_abcdef_01234",
            "shared_system_header_0123456789:echo_seven",
            "eighth_lane_input_987654321",
        ];

        let make_cfg = |max_conc: usize, prefix_cache: Option<PrefixCacheConfig>| EngineConfig {
            context: 192,
            queue_capacity: 16,
            max_concurrency: max_conc,
            ignore_model_generation_config: true,
            overrides: SamplingOverrides {
                temperature: Some(0.0),
                ..Default::default()
            },
            prefix_cache,
            speculative: None,
            disable_ane_accelerate: true,
            kv_format: KvFormat::Fp32,
            kv_pool_bytes: None,
            activation_format: ActivationFormat::Fp32,
            gpu_keepalive: false,
            max_images: crate::config::DEFAULT_MAX_IMAGES,
            extra_gguf_shards: Vec::new(),
            mmproj_path: None,
            disable_vision: false,
        };

        // 1. Serial 1x greedy oracle across all 8 prompts (`max_tokens = 12`).
        let prompt_toks: Vec<Vec<u32>> = prompts.iter().map(|p| tok.encode(p).unwrap()).collect();
        let serial_engine =
            Engine::open(&model_dir, make_cfg(1, None)).expect("opens 1x serial engine");
        let mut oracle: Vec<(String, Vec<u32>)> = Vec::with_capacity(prompts.len());
        for (idx, &p) in prompts.iter().enumerate() {
            let mut req = GenerationRequest::from_prompt(p);
            req.max_tokens = Some(12);
            req.sampling.temperature = Some(0.0);
            let (text, out) = collect_stream(serial_engine.submit(req).unwrap());
            assert_eq!(out.finish_reason, FinishReason::MaxTokens);
            assert_eq!(out.generated_tokens, 12);
            let ids = take_emitted_ids(&prompt_toks[idx], 12);
            oracle.push((text, ids));
        }
        serial_engine.shutdown();

        // 2. Direct Resident `decode_forwards()` verification: 4 lanes x 6 tokens runs exactly 6
        // shared decode forwards instead of 24 serial forwards.
        {
            let mut resident = super::load_inkling_with_pressure(
                &model_dir,
                &make_cfg(8, None),
                Arc::new(NormalPressure),
            )
            .unwrap();
            let mut jobs = Vec::new();
            let mut streams = Vec::new();
            for &p in &prompts[..4] {
                let mut req = GenerationRequest::from_prompt(p);
                req.max_tokens = Some(6);
                req.sampling.temperature = Some(0.0);
                let cancel = Cancel::new();
                let events = Arc::new(EventQueue::new(32, cancel.clone()));
                let stream = crate::Stream::new(Arc::clone(&events), cancel.clone());
                jobs.push(Job {
                    request: req,
                    events,
                    cancel,
                });
                streams.push(stream);
            }
            resident.run_group(jobs);
            assert_eq!(
                resident.decode_forwards(),
                6,
                "4 concurrent 6-token lanes must share exactly 6 batched decode forwards"
            );
            for (i, s) in streams.into_iter().enumerate() {
                let (_t, out) = collect_stream(s);
                assert_eq!(out.generated_tokens, 6);
                assert_eq!(take_emitted_ids(&prompt_toks[i], 6), oracle[i].1[..6]);
            }
        }

        // 3. 2x, 4x, 8x concurrent baseline decode without prefix cache matches 1x 100% bit-for-bit.
        let cb_engine =
            Engine::open(&model_dir, make_cfg(8, None)).expect("opens 8x continuous batch engine");
        for conc in [2usize, 4, 8] {
            let mut streams = Vec::with_capacity(conc);
            for &p in &prompts[..conc] {
                let mut req = GenerationRequest::from_prompt(p);
                req.max_tokens = Some(12);
                req.sampling.temperature = Some(0.0);
                streams.push(cb_engine.submit(req).unwrap());
            }
            for (i, stream) in streams.into_iter().enumerate() {
                let (text, out) = collect_stream(stream);
                assert_eq!(out.generated_tokens, 12);
                assert_eq!(
                    take_emitted_ids(&prompt_toks[i], 12),
                    oracle[i].1,
                    "{conc}x baseline token_ids mismatch on lane {i}"
                );
                assert_eq!(
                    text, oracle[i].0,
                    "{conc}x baseline text mismatch on lane {i}"
                );
            }
        }

        // 4. Early-finishing (`max_tokens = 3`) + mid-flight cancelled lanes do not perturb
        // co-scheduled 12-token lanes and release slots cleanly.
        {
            let mut streams = Vec::with_capacity(6);
            for (i, &p) in prompts[..6].iter().enumerate() {
                let mut req = GenerationRequest::from_prompt(p);
                req.max_tokens = Some(if i == 1 { 3 } else { 12 });
                req.sampling.temperature = Some(0.0);
                streams.push(cb_engine.submit(req).unwrap());
            }
            streams[2].cancel();
            streams[4].cancel();
            for (i, stream) in streams.into_iter().enumerate() {
                let (text, out) = collect_stream(stream);
                if i == 2 || i == 4 {
                    assert!(
                        matches!(
                            out.finish_reason,
                            FinishReason::Cancelled | FinishReason::MaxTokens
                        ),
                        "unexpected finish_reason {:?} on cancelled lane {i}",
                        out.finish_reason
                    );
                } else if i == 1 {
                    assert_eq!(out.generated_tokens, 3);
                    assert_eq!(take_emitted_ids(&prompt_toks[i], 3), oracle[i].1[..3]);
                } else {
                    assert_eq!(take_emitted_ids(&prompt_toks[i], 12), oracle[i].1);
                    assert_eq!(text, oracle[i].0);
                }
            }
        }
        cb_engine.shutdown();

        // 5. 2x, 4x, 8x concurrent baseline decode WITH prefix cache + LPM scheduling matches 1x 100%.
        let prefix_cfg = PrefixCacheConfig {
            page_size: 8,
            gdn_chunk: 1,
            hot_bytes: 64 * 1024 * 1024,
            ttl_ms: 60_000,
            admission_total_bytes: 128 * 1024 * 1024,
            admission_session_bytes: 128 * 1024 * 1024,
            salt: "cb-prefix".to_string(),
            cold_dir: None,
            cold_disk_quota: None,
        };
        let cached_engine = Engine::open(&model_dir, make_cfg(8, Some(prefix_cfg)))
            .expect("opens 8x cached continuous batch engine");
        // Warm the shared prefix once so subsequent 2x/4x/8x bursts hit InklingPrefixCache + LPM.
        {
            let mut warm = GenerationRequest::from_prompt(prompts[0]);
            warm.max_tokens = Some(4);
            warm.sampling.temperature = Some(0.0);
            let (_warm_text, warm_out) = collect_stream(cached_engine.submit(warm).unwrap());
            assert_eq!(warm_out.generated_tokens, 4);
            assert_eq!(take_emitted_ids(&prompt_toks[0], 4), oracle[0].1[..4]);
        }
        for conc in [2usize, 4, 8] {
            let mut streams = Vec::with_capacity(conc);
            for &p in &prompts[..conc] {
                let mut req = GenerationRequest::from_prompt(p);
                req.max_tokens = Some(12);
                req.sampling.temperature = Some(0.0);
                streams.push(cached_engine.submit(req).unwrap());
            }
            for (i, stream) in streams.into_iter().enumerate() {
                let (text, out) = collect_stream(stream);
                if prompts[i].starts_with("shared_system_header_0123456789:") {
                    assert!(
                        out.cached_tokens >= 24,
                        "expected prefix cache hit on lane {i}, got cached_tokens={}",
                        out.cached_tokens
                    );
                }
                assert_eq!(
                    take_emitted_ids(&prompt_toks[i], 12),
                    oracle[i].1,
                    "{conc}x cached baseline token_ids mismatch on lane {i}"
                );
                assert_eq!(text, oracle[i].0);
            }
        }
        cached_engine.shutdown();
        let _ = std::fs::remove_dir_all(&base_dir);
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn inkling2_multi_lane_dflash2_2x_4x_8x_matches_1x_greedy_and_handovers_cleanly() {
        let _gpu_guard = INKLING_GPU_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        use qwen3_5::tokenizer::Tokenizer;

        let (model_dir, draft_dir) = write_synthetic_inkling_and_dflash("cb-dflash2");
        let base_dir = model_dir.parent().unwrap().to_path_buf();
        let tok_json = std::fs::read_to_string(model_dir.join("tokenizer.json")).unwrap();
        let tok = Tokenizer::from_json(&tok_json).unwrap();

        let prompts = [
            "shared_dflash_prefix_0123456789:lane0",
            "shared_dflash_prefix_0123456789:lane1_extra",
            "distinct_dflash_input_alpha_42",
            "shared_dflash_prefix_0123456789:lane3_ok",
            "compact_in",
            "distinct_dflash_input_bravo_99_xyz",
            "shared_dflash_prefix_0123456789:lane6_tail",
            "omega_lane_seven_prompt_text",
        ];
        let prompt_toks: Vec<Vec<u32>> = prompts.iter().map(|p| tok.encode(p).unwrap()).collect();

        // 1. Serial 1x baseline greedy oracle (`max_tokens = 12`) for all 8 prompts.
        let serial_engine = Engine::open(
            &model_dir,
            EngineConfig {
                context: 192,
                queue_capacity: 16,
                max_concurrency: 1,
                ignore_model_generation_config: true,
                overrides: SamplingOverrides {
                    temperature: Some(0.0),
                    ..Default::default()
                },
                prefix_cache: None,
                speculative: None,
                disable_ane_accelerate: true,
                kv_format: KvFormat::Fp32,
                kv_pool_bytes: None,
                activation_format: ActivationFormat::Fp32,
                gpu_keepalive: false,
                max_images: crate::config::DEFAULT_MAX_IMAGES,
                extra_gguf_shards: Vec::new(),
                mmproj_path: None,
                disable_vision: false,
            },
        )
        .expect("opens 1x baseline oracle");

        let mut oracle: Vec<(String, Vec<u32>)> = Vec::with_capacity(prompts.len());
        for (idx, &p) in prompts.iter().enumerate() {
            let mut req = GenerationRequest::from_prompt(p);
            req.max_tokens = Some(12);
            req.sampling.temperature = Some(0.0);
            let (text, out) = collect_stream(serial_engine.submit(req).unwrap());
            assert_eq!(out.generated_tokens, 12);
            let ids = take_emitted_ids(&prompt_toks[idx], 12);
            oracle.push((text, ids));
        }
        serial_engine.shutdown();

        let prefix_cfg = PrefixCacheConfig {
            page_size: 8,
            gdn_chunk: 1,
            hot_bytes: 64 * 1024 * 1024,
            ttl_ms: 60_000,
            admission_total_bytes: 128 * 1024 * 1024,
            admission_session_bytes: 128 * 1024 * 1024,
            salt: "dflash2-cb".to_string(),
            cold_dir: None,
            cold_disk_quota: None,
        };

        for use_prefix_cache in [false, true] {
            let mut spec_cfg = SpeculativeConfig::new(&draft_dir);
            spec_cfg.enablement = spec::Enablement::Forced;
            spec_cfg.min_proposals = 1;

            let spec_engine = Engine::open(
                &model_dir,
                EngineConfig {
                    context: 192,
                    queue_capacity: 16,
                    max_concurrency: 8,
                    ignore_model_generation_config: true,
                    overrides: SamplingOverrides {
                        temperature: Some(0.0),
                        ..Default::default()
                    },
                    prefix_cache: use_prefix_cache.then(|| prefix_cfg.clone()),
                    speculative: Some(spec_cfg),
                    disable_ane_accelerate: true,
                    kv_format: KvFormat::Fp32,
                    kv_pool_bytes: None,
                    activation_format: ActivationFormat::Fp32,
                    gpu_keepalive: false,
                    max_images: crate::config::DEFAULT_MAX_IMAGES,
                    extra_gguf_shards: Vec::new(),
                    mmproj_path: None,
                    disable_vision: false,
                },
            )
            .expect("opens 8x +DFlash2 engine");

            // Verify serial 1x +DFlash2 matches 1x baseline 100% across all 8 prompts, then 2x/4x/8x!
            if !use_prefix_cache {
                for (i, &p) in prompts.iter().enumerate() {
                    let mut req = GenerationRequest::from_prompt(p);
                    req.max_tokens = Some(12);
                    req.sampling.temperature = Some(0.0);
                    let (t, out) = collect_stream(spec_engine.submit(req).unwrap());
                    assert_eq!(out.generated_tokens, 12);
                    let ids_1x_spec = take_emitted_ids(&prompt_toks[i], 12);
                    assert_eq!(
                        ids_1x_spec, oracle[i].1,
                        "1x +DFlash2 token_ids mismatch on prompt {i}"
                    );
                    assert_eq!(t, oracle[i].0);
                }
            }

            // 2x, 4x, 8x concurrent +DFlash2 bursts match 1x greedy 100% bit-for-bit.
            for conc in [2usize, 4, 8] {
                let mut streams = Vec::with_capacity(conc);
                for &p in &prompts[..conc] {
                    let mut req = GenerationRequest::from_prompt(p);
                    req.max_tokens = Some(12);
                    req.sampling.temperature = Some(0.0);
                    streams.push(spec_engine.submit(req).unwrap());
                }
                for (i, stream) in streams.into_iter().enumerate() {
                    let (text, out) = collect_stream(stream);
                    assert_eq!(out.generated_tokens, 12);
                    assert_eq!(
                        take_emitted_ids(&prompt_toks[i], 12),
                        oracle[i].1,
                        "cache={use_prefix_cache} {conc}x +DFlash2 token_ids mismatch on lane {i}"
                    );
                    assert_eq!(
                        text, oracle[i].0,
                        "cache={use_prefix_cache} {conc}x +DFlash2 text mismatch on lane {i}"
                    );
                }
            }

            // Mixed token budgets `[1, 3, 5, 9, 12, 2, 7, 12]` + staggered late arrivals:
            // explicitly exercises `out_room == 1` 1-row anchor lane handling AND
            // `8x -> multi-lane -> batched decode -> 1x` handovers!
            let budgets = [1usize, 3, 5, 9, 12, 2, 7, 12];
            let mut streams = Vec::with_capacity(8);
            for i in 0..4 {
                let mut req = GenerationRequest::from_prompt(prompts[i]);
                req.max_tokens = Some(budgets[i] as u32);
                req.sampling.temperature = Some(0.0);
                streams.push(spec_engine.submit(req).unwrap());
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
            for i in 4..8 {
                let mut req = GenerationRequest::from_prompt(prompts[i]);
                req.max_tokens = Some(budgets[i] as u32);
                req.sampling.temperature = Some(0.0);
                streams.push(spec_engine.submit(req).unwrap());
            }
            for (i, stream) in streams.into_iter().enumerate() {
                let (_text, out) = collect_stream(stream);
                assert_eq!(out.finish_reason, FinishReason::MaxTokens);
                assert_eq!(out.generated_tokens, budgets[i]);
                assert_eq!(
                    take_emitted_ids(&prompt_toks[i], budgets[i]),
                    oracle[i].1[..budgets[i]],
                    "cache={use_prefix_cache} mixed-budget +DFlash2 mismatch on lane {i} (budget={})",
                    budgets[i]
                );
            }

            spec_engine.shutdown();
        }

        let _ = std::fs::remove_dir_all(&base_dir);
    }

    /// Build a valid uncompressed RGB PNG in pure Rust for deterministic VLM tests.
    fn make_test_png(width: u32, height: u32, fill: [u8; 3]) -> Vec<u8> {
        fn crc32(data: &[u8]) -> u32 {
            let mut crc = 0xffff_ffffu32;
            for &byte in data {
                crc ^= u32::from(byte);
                for _ in 0..8 {
                    let mask = (crc & 1).wrapping_neg();
                    crc = (crc >> 1) ^ (0xedb8_8320 & mask);
                }
            }
            !crc
        }
        fn adler32(data: &[u8]) -> u32 {
            let mut s1 = 1u32;
            let mut s2 = 0u32;
            for &b in data {
                s1 = (s1 + u32::from(b)) % 65_521;
                s2 = (s2 + s1) % 65_521;
            }
            (s2 << 16) | s1
        }
        fn chunk(out: &mut Vec<u8>, tag: &[u8; 4], data: &[u8]) {
            out.extend_from_slice(&(data.len() as u32).to_be_bytes());
            let start = out.len();
            out.extend_from_slice(tag);
            out.extend_from_slice(data);
            let crc = crc32(&out[start..]);
            out.extend_from_slice(&crc.to_be_bytes());
        }

        let mut raw = Vec::with_capacity((height as usize) * (1 + width as usize * 3));
        for y in 0..height {
            raw.push(0); // filter type None
            for x in 0..width {
                raw.push(fill[0].wrapping_add((x as u8).wrapping_mul(7)));
                raw.push(fill[1].wrapping_add((y as u8).wrapping_mul(11)));
                raw.push(fill[2].wrapping_add(((x + y) as u8).wrapping_mul(5)));
            }
        }
        // Stored (uncompressed) zlib stream (valid for raw.len() <= 65535).
        assert!(raw.len() <= 65_535);
        let mut zlib = Vec::with_capacity(raw.len() + 11);
        zlib.push(0x78);
        zlib.push(0x01);
        zlib.push(0x01); // BFINAL=1, BTYPE=00 (stored)
        let len = raw.len() as u16;
        zlib.extend_from_slice(&len.to_le_bytes());
        zlib.extend_from_slice(&(!len).to_le_bytes());
        zlib.extend_from_slice(&raw);
        zlib.extend_from_slice(&adler32(&raw).to_be_bytes());

        let mut ihdr = Vec::with_capacity(13);
        ihdr.extend_from_slice(&width.to_be_bytes());
        ihdr.extend_from_slice(&height.to_be_bytes());
        ihdr.extend_from_slice(&[8, 2, 0, 0, 0]); // 8-bit RGB

        let mut png = vec![0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a];
        chunk(&mut png, b"IHDR", &ihdr);
        chunk(&mut png, b"IDAT", &zlib);
        chunk(&mut png, b"IEND", &[]);
        png
    }

    fn write_synthetic_inkling_vlm_and_dflash(tag: &str) -> (PathBuf, PathBuf) {
        let (model_dir, draft_dir) = write_synthetic_inkling_and_dflash(tag);
        let text_hidden = 64usize;
        let vis_hidden = 128usize; // 2 heads * head_dim 64 (exercises Metal 4 d64 fast path)
        let vis_mlp = 256usize;
        let vis_patch = 4usize;
        let vis_patch_dim = 3 * vis_patch * vis_patch;
        let vis_grid = 4usize;
        let vis_merged_hidden = vis_hidden * 4;
        let vis_proj_hidden = 256usize;
        let vis_layers = 2usize;

        let mut cfg: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(model_dir.join("config.json")).unwrap())
                .unwrap();
        cfg["text_config"]["unpadded_vocab_size"] = json!(270);
        cfg["vision_config"] = json!({
            "model_type": "inkling2_vision",
            "text_hidden_size": text_hidden,
            "temporal_patch_size": 2,
            "native_patch_size": vis_patch,
            "adapter_merge_size": 2,
            "projection_hidden_dim": vis_proj_hidden,
            "projector_bias": false,
            "hidden_size": vis_hidden,
            "num_hidden_layers": vis_layers,
            "num_attention_heads": 2,
            "mlp_ratio": 2.0,
            "posemb_grid_size": vis_grid,
            "layer_norm_eps": 1e-5
        });
        std::fs::write(model_dir.join("config.json"), cfg.to_string()).unwrap();

        let mut tok_doc: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(model_dir.join("tokenizer.json")).unwrap(),
        )
        .unwrap();
        if let Some(arr) = tok_doc["added_tokens"].as_array_mut() {
            for (id, content) in [(268, "<|content_image|>"), (269, "<|unused_200054|>")] {
                arr.push(json!({
                    "id": id,
                    "content": content,
                    "single_word": false,
                    "lstrip": false,
                    "rstrip": false,
                    "normalized": false,
                    "special": true
                }));
            }
        }
        std::fs::write(model_dir.join("tokenizer.json"), tok_doc.to_string()).unwrap();

        // Append vision_tower.* tensors as shard 2 alongside model-00001.safetensors.
        std::fs::rename(
            model_dir.join("model.safetensors"),
            model_dir.join("model-00001-of-00002.safetensors"),
        )
        .unwrap();

        let mut vw = SafetensorsWriter::new();
        vw.add_bf16_det(
            "vision_tower.embeddings.patch_embedding.weight",
            &[vis_hidden, vis_patch_dim],
            500,
            0.08,
        );
        vw.add_bf16_det(
            "vision_tower.embeddings.position_embedding",
            &[vis_grid * vis_grid, vis_hidden],
            501,
            0.08,
        );
        vw.add_bf16_det(
            "vision_tower.embeddings.class_embedding",
            &[vis_hidden],
            502,
            0.08,
        );
        vw.add_bf16_det(
            "vision_tower.embeddings.cls_position_embedding",
            &[vis_hidden],
            503,
            0.08,
        );
        vw.add_norm("vision_tower.pre_layernorm.weight", vis_hidden);
        vw.add_f32_const("vision_tower.pre_layernorm.bias", &[vis_hidden], 0.0);

        for i in 0..vis_layers {
            let p = format!("vision_tower.layers.{i}.");
            vw.add_norm(&format!("{p}layernorm_before.weight"), vis_hidden);
            vw.add_f32_const(&format!("{p}layernorm_before.bias"), &[vis_hidden], 0.0);
            for (k, proj) in ["q_proj", "k_proj", "v_proj", "out_proj"]
                .iter()
                .enumerate()
            {
                vw.add_bf16_det(
                    &format!("{p}self_attn.{proj}.weight"),
                    &[vis_hidden, vis_hidden],
                    600 + (i * 10 + k) as u64,
                    0.06,
                );
                vw.add_f32_const(&format!("{p}self_attn.{proj}.bias"), &[vis_hidden], 0.0);
            }
            vw.add_f32_const(&format!("{p}lambda_1"), &[vis_hidden], 0.25);
            vw.add_norm(&format!("{p}layernorm_after.weight"), vis_hidden);
            vw.add_f32_const(&format!("{p}layernorm_after.bias"), &[vis_hidden], 0.0);
            vw.add_bf16_det(
                &format!("{p}mlp.fc1.weight"),
                &[vis_mlp, vis_hidden],
                650 + i as u64,
                0.06,
            );
            vw.add_f32_const(&format!("{p}mlp.fc1.bias"), &[vis_mlp], 0.0);
            vw.add_bf16_det(
                &format!("{p}mlp.fc2.weight"),
                &[vis_hidden, vis_mlp],
                660 + i as u64,
                0.06,
            );
            vw.add_f32_const(&format!("{p}mlp.fc2.bias"), &[vis_hidden], 0.0);
            vw.add_f32_const(&format!("{p}lambda_2"), &[vis_hidden], 0.25);
        }
        vw.add_bf16_det(
            "vision_tower.proj_in.weight",
            &[vis_proj_hidden, vis_merged_hidden],
            700,
            0.05,
        );
        vw.add_bf16_det(
            "vision_tower.proj_out.weight",
            &[text_hidden, vis_proj_hidden],
            701,
            0.05,
        );
        vw.save(&model_dir.join("model-00002-of-00002.safetensors"));

        let mut weight_map = serde_json::Map::new();
        for shard in [
            "model-00001-of-00002.safetensors",
            "model-00002-of-00002.safetensors",
        ] {
            let bytes = std::fs::read(model_dir.join(shard)).unwrap();
            let hlen = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
            let hdr: BTreeMap<String, serde_json::Value> =
                serde_json::from_slice(&bytes[8..8 + hlen]).unwrap();
            for key in hdr.keys() {
                weight_map.insert(key.clone(), json!(shard));
            }
        }
        std::fs::write(
            model_dir.join("model.safetensors.index.json"),
            json!({"metadata": {}, "weight_map": weight_map}).to_string(),
        )
        .unwrap();

        (model_dir, draft_dir)
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn inkling2_vlm_end_to_end_turn2_reuse_non_aliasing_and_dflash2_greedy_parity() {
        let _gpu_guard = INKLING_GPU_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let (model_dir, draft_dir) = write_synthetic_inkling_vlm_and_dflash("vlm-e2e");
        let base_dir = model_dir.parent().unwrap().to_path_buf();

        let png_red = make_test_png(16, 16, [220, 20, 20]);
        let png_blue = make_test_png(16, 16, [20, 40, 230]);

        let make_img_turn = |png: Vec<u8>, text: &str| {
            crate::request::Message::with_content(
                crate::request::Role::User,
                crate::request::Content::from_parts(vec![
                    crate::request::ContentPart::Visual(crate::request::VisualPart {
                        kind: crate::request::VisualKind::Image,
                        frames: vec![crate::request::RawFrame {
                            seconds: 0.0,
                            source: crate::request::VisualSource::Inline(png),
                        }],
                    }),
                    crate::request::ContentPart::Text(text.into()),
                ]),
            )
        };

        let make_req = |messages: Vec<crate::request::Message>| {
            let mut req = GenerationRequest::from_user("");
            req.messages = messages;
            req.max_tokens = Some(10);
            req.sampling.temperature = Some(0.0);
            req.enable_thinking = Some(false);
            req
        };

        let prefix_cfg = PrefixCacheConfig {
            page_size: 4,
            gdn_chunk: 1,
            hot_bytes: 64 * 1024 * 1024,
            ttl_ms: 60_000,
            admission_total_bytes: 128 * 1024 * 1024,
            admission_session_bytes: 128 * 1024 * 1024,
            salt: "vlm-test".to_string(),
            cold_dir: None,
            cold_disk_quota: None,
        };

        let make_cfg = |with_spec: bool| {
            let speculative = with_spec.then(|| {
                let mut sc = SpeculativeConfig::new(&draft_dir);
                sc.enablement = spec::Enablement::Forced;
                sc.min_proposals = 1;
                sc
            });
            EngineConfig {
                context: 256,
                queue_capacity: 16,
                max_concurrency: 4,
                overrides: SamplingOverrides {
                    temperature: Some(0.0),
                    banned_tokens: Some(vec![269]),
                    ..Default::default()
                },
                ignore_model_generation_config: true,
                prefix_cache: Some(prefix_cfg.clone()),
                speculative,
                disable_ane_accelerate: true,
                kv_format: KvFormat::Fp32,
                kv_pool_bytes: None,
                activation_format: ActivationFormat::Fp32,
                gpu_keepalive: false,
                max_images: crate::config::DEFAULT_MAX_IMAGES,
                extra_gguf_shards: Vec::new(),
                mmproj_path: None,
                disable_vision: false,
            }
        };

        let take_vlm_ids = |expected_len: usize| -> Vec<u32> {
            let mut guard = super::TEST_EMITTED_TOKENS.lock().unwrap();
            let pos = guard
                .iter()
                .position(|(p, g)| p.contains(&269) && g.len() == expected_len)
                .expect("missing recorded VLM emitted tokens");
            guard.remove(pos).1
        };

        // 1. Baseline (no DFlash2): Cold Turn 1, Turn 2 reuse of same image, and distinct same-size image.
        let base_engine = Engine::open(&model_dir, make_cfg(false)).expect("open VLM base engine");
        let (t1_text, t1_out) = collect_stream(
            base_engine
                .submit(make_req(vec![make_img_turn(png_red.clone(), "Describe")]))
                .unwrap(),
        );
        assert_eq!(t1_out.finish_reason, FinishReason::MaxTokens);
        assert_eq!(t1_out.generated_tokens, 10);
        assert_eq!(t1_out.cached_tokens, 0);
        assert!(t1_out.cache_creation_tokens > 0);
        let t1_ids = take_vlm_ids(10);

        // Turn 2 reusing the exact same image hits prefix cache past the image span!
        let (t2_text, t2_out) = collect_stream(
            base_engine
                .submit(make_req(vec![
                    make_img_turn(png_red.clone(), "Describe"),
                    crate::request::Message::new(crate::request::Role::Assistant, &t1_text),
                    crate::request::Message::new(crate::request::Role::User, "Color?"),
                ]))
                .unwrap(),
        );
        assert_eq!(t2_out.generated_tokens, 10);
        assert!(
            t2_out.cached_tokens >= t1_out.cache_creation_tokens,
            "Turn-2 reuse must hit image-keyed prefix cache (cached={} vs t1 created={})",
            t2_out.cached_tokens,
            t1_out.cache_creation_tokens
        );
        let t2_ids = take_vlm_ids(10);

        // Distinct image of identical dimensions MUST NOT falsely hit png_red's visual prefix cache.
        let (_blue_text, blue_out) = collect_stream(
            base_engine
                .submit(make_req(vec![make_img_turn(png_blue, "Describe")]))
                .unwrap(),
        );
        assert!(
            blue_out.cached_tokens < t1_out.cache_creation_tokens,
            "distinct image must not falsely hit png_red's full visual prefix (cached={} vs red={})",
            blue_out.cached_tokens,
            t1_out.cache_creation_tokens
        );
        let _ = take_vlm_ids(10);
        base_engine.shutdown();

        // 2. DFlash2 enabled: 100% greedy token-for-token parity on both Cold Turn 1 and Cached Turn 2!
        let spec_engine =
            Engine::open(&model_dir, make_cfg(true)).expect("open VLM DFlash2 engine");
        let (t1_s_text, t1_s_out) = collect_stream(
            spec_engine
                .submit(make_req(vec![make_img_turn(png_red.clone(), "Describe")]))
                .unwrap(),
        );
        assert_eq!(t1_s_out.generated_tokens, 10);
        let t1_s_ids = take_vlm_ids(10);
        assert_eq!(
            t1_s_ids, t1_ids,
            "Cold VLM +DFlash2 greedy token IDs diverged"
        );
        assert_eq!(t1_s_text, t1_text);

        let (t2_s_text, t2_s_out) = collect_stream(
            spec_engine
                .submit(make_req(vec![
                    make_img_turn(png_red, "Describe"),
                    crate::request::Message::new(crate::request::Role::Assistant, &t1_s_text),
                    crate::request::Message::new(crate::request::Role::User, "Color?"),
                ]))
                .unwrap(),
        );
        assert_eq!(t2_s_out.generated_tokens, 10);
        assert!(t2_s_out.cached_tokens > 0);
        let t2_s_ids = take_vlm_ids(10);
        assert_eq!(
            t2_s_ids, t2_ids,
            "Turn-2 VLM +DFlash2 greedy token IDs diverged"
        );
        assert_eq!(t2_s_text, t2_text);
        spec_engine.shutdown();

        let _ = std::fs::remove_dir_all(&base_dir);
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn inkling2_text_only_checkpoint_refuses_visual_inputs() {
        let _gpu_guard = INKLING_GPU_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let (model_dir, _draft_dir) = write_synthetic_inkling_and_dflash("text-only-refusal");
        let base_dir = model_dir.parent().unwrap().to_path_buf();
        let engine = Engine::open(
            &model_dir,
            EngineConfig {
                context: 128,
                queue_capacity: 4,
                max_concurrency: 1,
                ignore_model_generation_config: true,
                overrides: SamplingOverrides::default(),
                prefix_cache: None,
                speculative: None,
                disable_ane_accelerate: true,
                kv_format: KvFormat::Fp32,
                kv_pool_bytes: None,
                activation_format: ActivationFormat::Fp32,
                gpu_keepalive: false,
                max_images: crate::config::DEFAULT_MAX_IMAGES,
                extra_gguf_shards: Vec::new(),
                mmproj_path: None,
                disable_vision: false,
            },
        )
        .expect("open text-only Inkling2 engine");

        let mut req = GenerationRequest::from_user("");
        req.messages = vec![crate::request::Message::with_content(
            crate::request::Role::User,
            crate::request::Content::from_parts(vec![
                crate::request::ContentPart::Visual(crate::request::VisualPart {
                    kind: crate::request::VisualKind::Image,
                    frames: vec![crate::request::RawFrame {
                        seconds: 0.0,
                        source: crate::request::VisualSource::Inline(make_test_png(
                            8,
                            8,
                            [100, 100, 100],
                        )),
                    }],
                }),
                crate::request::ContentPart::Text("Describe".into()),
            ]),
        )];
        let stream = engine.submit(req).expect("submits visual request");
        let mut saw_refusal = false;
        while let Some(ev) = stream.next_event() {
            if let StreamEvent::Failed(err) = ev {
                assert!(
                    err.to_string().contains("no vision configuration"),
                    "unexpected error: {err}"
                );
                saw_refusal = true;
            }
        }
        assert!(
            saw_refusal,
            "text-only Inkling2 model must fail visual request"
        );
        engine.shutdown();
        let _ = std::fs::remove_dir_all(&base_dir);
    }

    #[test]
    fn plan_inkling_checkpoint_depths_adds_stride_checkpoints_for_long_single_turn() {
        let tokens = vec![7u32; 3900];
        let depths = super::plan_inkling_checkpoint_depths(&tokens, Some(99), 0, 32, 8, 512);
        assert_eq!(depths, vec![512, 1024, 1536, 2048, 2560, 3072, 3584, 3872]);

        // Partial restore from 3072 only plans remaining checkpoints strictly above 3072.
        let partial = super::plan_inkling_checkpoint_depths(&tokens, Some(99), 3072, 32, 8, 512);
        assert_eq!(partial, vec![3584, 3872]);

        // System-prompt boundary is preserved alongside recent stride checkpoints when capped.
        let mut with_sys = vec![7u32; 4600];
        with_sys[127] = 99;
        let capped = super::plan_inkling_checkpoint_depths(&with_sys, Some(99), 0, 32, 4, 512);
        assert_eq!(capped, vec![128, 3072, 3584, 4096, 4576]);

        // Micro-split `<|end_message|>` boundaries close to `final_depth` are suppressed.
        let mut vlm_t1 = vec![7u32; 733];
        vlm_t1[683] = 99;
        assert_eq!(
            super::plan_inkling_checkpoint_depths(&vlm_t1, Some(99), 0, 32, 8, 512),
            vec![704]
        );
        let mut vlm_t2 = vec![7u32; 786];
        vlm_t2[683] = 99;
        vlm_t2[732] = 99;
        vlm_t2[755] = 99;
        assert_eq!(
            super::plan_inkling_checkpoint_depths(&vlm_t2, Some(99), 733, 32, 8, 512),
            vec![768]
        );
    }

    #[test]
    fn inkling_spec_proposal_cap_keeps_2x_within_m8_fast_path() {
        // Non-TensorOps (Apple8): 2x both drafting -> 2 * (3 + 1) = 8 rows -> stays on `_r8` fast path.
        assert_eq!(
            super::inkling_spec_max_proposals_for_lanes(2, 2, 7, false),
            3
        );
        // 2x with one anchor-only lane (`out_room == 1`): 1 + (6 + 1) = 8 rows.
        assert_eq!(
            super::inkling_spec_max_proposals_for_lanes(2, 1, 7, false),
            6
        );
        // Caller cap smaller than 3 is respected.
        assert_eq!(
            super::inkling_spec_max_proposals_for_lanes(2, 2, 2, false),
            2
        );
        // TensorOps (Apple10+) 2x and 3x/4x/8x use full proposal cap (`m16`/bucketed GEMM path).
        assert_eq!(
            super::inkling_spec_max_proposals_for_lanes(2, 2, 7, true),
            7
        );
        assert_eq!(
            super::inkling_spec_max_proposals_for_lanes(3, 3, 7, false),
            7
        );
        assert_eq!(
            super::inkling_spec_max_proposals_for_lanes(4, 4, 7, false),
            7
        );
        assert_eq!(
            super::inkling_spec_max_proposals_for_lanes(8, 8, 7, false),
            7
        );
    }

    #[test]
    fn inkling_prefix_cache_clamps_hot_bytes_budget() {
        let cfg = PrefixCacheConfig {
            page_size: 32,
            gdn_chunk: 1,
            hot_bytes: 32 * 1024 * 1024 * 1024,
            ttl_ms: 60_000,
            admission_total_bytes: 32 * 1024 * 1024 * 1024,
            admission_session_bytes: 32 * 1024 * 1024 * 1024,
            salt: "rss-cap".to_string(),
            cold_dir: None,
            cold_disk_quota: None,
        };
        let cache = super::InklingPrefixCache::new(&cfg);
        assert_eq!(cache.hot_bytes, super::MAX_INKLING_PREFIX_CACHE_BYTES);
        assert_eq!(cache.stats().live_bytes, 0);

        let small_cfg = PrefixCacheConfig {
            hot_bytes: 64 * 1024 * 1024,
            ..cfg
        };
        let small = super::InklingPrefixCache::new(&small_cfg);
        assert_eq!(small.hot_bytes, 64 * 1024 * 1024);
    }

    #[test]
    fn inkling_cold_page_payload_roundtrip() {
        use super::InklingColdPagePayload;

        let global: Vec<u8> = (0..128u8)
            .map(|i| i.wrapping_mul(3).wrapping_add(7))
            .collect();
        let local: Vec<u8> = (0..64u8)
            .map(|i| i.wrapping_mul(5).wrapping_add(11))
            .collect();

        let both = InklingColdPagePayload {
            global: Some(&global),
            local: Some(&local),
        };
        let encoded_both = both.to_bytes().expect("encodes dual-pool payload");
        let decoded_both =
            InklingColdPagePayload::from_bytes(&encoded_both).expect("decodes dual-pool payload");
        assert_eq!(decoded_both, both);

        let global_only = InklingColdPagePayload {
            global: Some(&global),
            local: None,
        };
        let encoded_global = global_only.to_bytes().expect("encodes global-only payload");
        let decoded_global = InklingColdPagePayload::from_bytes(&encoded_global)
            .expect("decodes global-only payload");
        assert_eq!(decoded_global, global_only);

        let empty_present = InklingColdPagePayload {
            global: Some(&[]),
            local: Some(&[]),
        };
        let encoded_empty = empty_present.to_bytes().expect("encodes empty slices");
        let decoded_empty =
            InklingColdPagePayload::from_bytes(&encoded_empty).expect("decodes empty slices");
        assert_eq!(decoded_empty, empty_present);
    }

    #[test]
    fn inkling_cold_page_payload_rejects_corrupt_inputs() {
        use super::{InklingColdPageError, InklingColdPagePayload};

        assert_eq!(
            InklingColdPagePayload::from_bytes(&[0u8; 10]),
            Err(InklingColdPageError::TruncatedHeader { len: 10 })
        );

        let valid = InklingColdPagePayload {
            global: Some(&[1, 2, 3, 4]),
            local: Some(&[5, 6]),
        }
        .to_bytes()
        .expect("encodes valid payload");

        let mut bad_magic = valid.clone();
        bad_magic[0] ^= 0xFF;
        assert_eq!(
            InklingColdPagePayload::from_bytes(&bad_magic),
            Err(InklingColdPageError::InvalidMagic)
        );

        let mut bad_version = valid.clone();
        bad_version[4..8].copy_from_slice(&99u32.to_le_bytes());
        assert_eq!(
            InklingColdPagePayload::from_bytes(&bad_version),
            Err(InklingColdPageError::UnsupportedVersion { found: 99 })
        );

        let mut bad_flags = valid.clone();
        bad_flags[8] |= 0x80;
        assert_eq!(
            InklingColdPagePayload::from_bytes(&bad_flags),
            Err(InklingColdPageError::InvalidFlags {
                flags: bad_flags[8]
            })
        );

        let mut bad_reserved = valid.clone();
        bad_reserved[10] = 1;
        assert_eq!(
            InklingColdPagePayload::from_bytes(&bad_reserved),
            Err(InklingColdPageError::NonZeroReserved)
        );

        let mut absent_with_len = valid.clone();
        absent_with_len[8] = super::COLD_PAGE_FLAG_HAS_GLOBAL; // clear local flag, local_len still 2
        assert_eq!(
            InklingColdPagePayload::from_bytes(&absent_with_len),
            Err(InklingColdPageError::UnexpectedLengthForAbsent {
                kind: "local",
                len: 2,
            })
        );

        let truncated = &valid[..valid.len() - 1];
        assert!(matches!(
            InklingColdPagePayload::from_bytes(truncated),
            Err(InklingColdPageError::LengthMismatch { .. })
        ));

        let mut trailing = valid.clone();
        trailing.push(0xAA);
        assert!(matches!(
            InklingColdPagePayload::from_bytes(&trailing),
            Err(InklingColdPageError::LengthMismatch { .. })
        ));
    }

    #[test]
    fn inkling_cold_tier_namespace_scoping_isolates_facts_and_prompts() {
        let base =
            std::env::temp_dir().join(format!("genie-inkling-cold-scope-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();

        let make_cfg = |page_size: usize, salt: &str| PrefixCacheConfig {
            page_size,
            gdn_chunk: 1,
            hot_bytes: 32 * 1024 * 1024,
            ttl_ms: 60_000,
            admission_total_bytes: 64 * 1024 * 1024,
            admission_session_bytes: 64 * 1024 * 1024,
            salt: salt.to_string(),
            cold_dir: Some(base.clone()),
            cold_disk_quota: Some(16 * 1024 * 1024),
        };
        let open_root = |page_size: usize,
                         salt: &str,
                         sw: usize,
                         kv: KvFormat,
                         model: &str,
                         weights: &str|
         -> PathBuf {
            let cfg = make_cfg(page_size, salt);
            let mut cache = super::InklingPrefixCache::new(&cfg).with_model_facts(
                sw,
                kv,
                model.to_string(),
                weights.to_string(),
            );
            cache.open_cold(&cfg, false).expect("opens cold tier");
            let root = cache.cold_root().expect("cold root present").to_path_buf();
            assert!(root.starts_with(&base));
            assert_ne!(root, base);
            cache.shutdown_cold();
            root
        };

        let r_base = open_root(32, "s1", 1024, KvFormat::Bf16, "inkling2/4/2", "w1");
        let r_same = open_root(32, "s1", 1024, KvFormat::Bf16, "inkling2/4/2", "w1");
        assert_eq!(r_base, r_same, "identical facts must reopen same cold root");

        let r_model = open_root(32, "s1", 1024, KvFormat::Bf16, "inkling2/8/2", "w1");
        let r_weights = open_root(32, "s1", 1024, KvFormat::Bf16, "inkling2/4/2", "w2");
        let r_kv = open_root(32, "s1", 1024, KvFormat::Int8, "inkling2/4/2", "w1");
        let r_sw = open_root(32, "s1", 2048, KvFormat::Bf16, "inkling2/4/2", "w1");
        let r_page = open_root(64, "s1", 1024, KvFormat::Bf16, "inkling2/4/2", "w1");
        let r_salt = open_root(32, "s2", 1024, KvFormat::Bf16, "inkling2/4/2", "w1");

        let unique: std::collections::HashSet<PathBuf> =
            [r_base, r_model, r_weights, r_kv, r_sw, r_page, r_salt]
                .into_iter()
                .collect();
        assert_eq!(
            unique.len(),
            7,
            "model, weights, kv_format, sliding_window, page_size, and salt must isolate cold roots"
        );

        let cfg = make_cfg(32, "s1");
        let cache = super::InklingPrefixCache::new(&cfg).with_model_facts(
            1024,
            KvFormat::Bf16,
            "inkling2/4/2".to_string(),
            "w1".to_string(),
        );
        let prompt_a1: Vec<u32> = (0..cache::cold::MIN_RESTORE_TOKENS as u32).collect();
        let mut prompt_a2 = prompt_a1.clone();
        prompt_a2.extend_from_slice(&[999, 1000]);
        let prompt_b: Vec<u32> = (100..(100 + cache::cold::MIN_RESTORE_TOKENS as u32)).collect();
        assert_eq!(
            cache.cold_namespace(false, &prompt_a1),
            cache.cold_namespace(false, &prompt_a2),
            "shared 2048-token prefix must land in the same cold bucket"
        );
        assert_ne!(
            cache.cold_namespace(false, &prompt_a1),
            cache.cold_namespace(false, &prompt_b),
            "distinct 2048-token prefixes must land in disjoint cold buckets"
        );
        assert_ne!(
            cache.cold_namespace(false, &prompt_a1),
            cache.cold_namespace(true, &prompt_a1),
            "drafter and non-drafter namespaces must be disjoint"
        );

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn inkling_cold_tier_off_and_optional_fallback() {
        let base =
            std::env::temp_dir().join(format!("genie-inkling-cold-off-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);

        // Cold disabled (`cold_dir: None`) must not create any directory.
        let off_cfg = PrefixCacheConfig {
            page_size: 32,
            gdn_chunk: 1,
            hot_bytes: 32 * 1024 * 1024,
            ttl_ms: 60_000,
            admission_total_bytes: 64 * 1024 * 1024,
            admission_session_bytes: 64 * 1024 * 1024,
            salt: "cold-off".to_string(),
            cold_dir: None,
            cold_disk_quota: None,
        };
        let mut off_cache = super::InklingPrefixCache::new(&off_cfg);
        off_cache
            .open_cold(&off_cfg, false)
            .expect("cold-off succeeds");
        assert!(off_cache.cold_root().is_none());
        assert!(!base.exists());

        // Quota without cold_dir and zero quota must be rejected.
        let mut bad_quota = off_cfg.clone();
        bad_quota.cold_disk_quota = Some(1024);
        assert!(off_cache.open_cold(&bad_quota, true).is_err());

        let mut zero_quota = off_cfg.clone();
        zero_quota.cold_dir = Some(base.join("dir"));
        zero_quota.cold_disk_quota = Some(0);
        assert!(off_cache.open_cold(&zero_quota, true).is_err());

        // Unopenable cold_dir (parent is a regular file): optional falls back, explicit errors.
        std::fs::create_dir_all(&base).unwrap();
        let blocker_file = base.join("not-a-dir");
        std::fs::write(&blocker_file, b"file").unwrap();
        let invalid_dir = blocker_file.join("cold");
        let invalid_cfg = PrefixCacheConfig {
            cold_dir: Some(invalid_dir),
            cold_disk_quota: Some(1024 * 1024),
            ..off_cfg
        };
        let mut explicit_cache = super::InklingPrefixCache::new(&invalid_cfg);
        assert!(
            explicit_cache.open_cold(&invalid_cfg, false).is_err(),
            "explicit cold_dir failure must return error"
        );

        let mut optional_cache = super::InklingPrefixCache::new(&invalid_cfg);
        optional_cache
            .open_cold(&invalid_cfg, true)
            .expect("optional default cold_dir failure must fall back cleanly to RAM-only");
        assert!(optional_cache.cold_root().is_none());

        let _ = std::fs::remove_dir_all(&base);
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn inkling_cold_tier_expert_hotset_gating_and_prewarm_parity() {
        use crate::config::{EngineOpenOptions, ExpertResidencyPolicy};
        use crate::engine::{Job, Resident};
        use crate::memory_guard::{MemoryPressureLevel, MemoryPressureSource};
        use crate::stream::{Cancel, EventQueue};
        use inkling2::model::{
            ExpertHotsetProfile, LayerHotset, EXPERT_HOTSET_FILENAME, EXPERT_HOTSET_VERSION,
        };
        use std::sync::Arc;

        struct NormalPressure;
        impl MemoryPressureSource for NormalPressure {
            fn level(&self) -> MemoryPressureLevel {
                MemoryPressureLevel::Normal
            }
        }

        let _gpu_guard = INKLING_GPU_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());

        let (model_dir, _draft_dir) = write_synthetic_inkling_and_dflash("hotset-gate");
        let base_dir = model_dir.parent().unwrap().to_path_buf();
        let cold_dir = base_dir.join("cold");

        let greedy_req = || {
            let mut req = GenerationRequest::from_user("hello hotset world");
            req.max_tokens = Some(6);
            req.sampling = SamplingOverrides {
                temperature: Some(0.0),
                ..SamplingOverrides::default()
            };
            req
        };

        let run_greedy_text = |resident: &mut super::InklingResident| -> String {
            let cancel = Cancel::new();
            let events = Arc::new(EventQueue::new(32, cancel.clone()));
            let stream = crate::Stream::new(Arc::clone(&events), cancel.clone());
            let job = Job {
                request: greedy_req(),
                events,
                cancel,
            };
            resident.run(job);
            let (out, _outcome) = collect_stream(stream);
            out
        };

        let prefix_with_cold = PrefixCacheConfig {
            page_size: 8,
            gdn_chunk: 1,
            hot_bytes: 32 * 1024 * 1024,
            ttl_ms: 60_000,
            admission_total_bytes: 64 * 1024 * 1024,
            admission_session_bytes: 64 * 1024 * 1024,
            salt: "hotset-gate".to_string(),
            cold_dir: Some(cold_dir.clone()),
            cold_disk_quota: Some(16 * 1024 * 1024),
        };
        let prefix_no_cold = PrefixCacheConfig {
            cold_dir: None,
            cold_disk_quota: None,
            ..prefix_with_cold.clone()
        };

        let make_cfg = |prefix_cache: PrefixCacheConfig| EngineConfig {
            context: 64,
            queue_capacity: 8,
            max_concurrency: 1,
            ignore_model_generation_config: true,
            overrides: SamplingOverrides {
                temperature: Some(0.0),
                ..Default::default()
            },
            prefix_cache: Some(prefix_cache),
            speculative: None,
            disable_ane_accelerate: true,
            kv_format: KvFormat::Fp32,
            kv_pool_bytes: None,
            activation_format: ActivationFormat::Fp32,
            gpu_keepalive: false,
            max_images: crate::config::DEFAULT_MAX_IMAGES,
            extra_gguf_shards: Vec::new(),
            mmproj_path: None,
            disable_vision: false,
        };

        // 1. ForceResident + cold_dir=Some(...) must keep expert_hotset=None and NEVER create expert-hotset.json.
        let full_cfg = make_cfg(prefix_with_cold);
        let (full_text, scoped_cold_root, weights_digest) = {
            let mut resident = super::load_inkling_resident_with_options(
                &model_dir,
                &full_cfg,
                Arc::new(NormalPressure),
                EngineOpenOptions::default()
                    .with_expert_residency(ExpertResidencyPolicy::ForceResident),
            )
            .unwrap();
            assert!(!resident.model.is_expert_streamed());
            assert!(resident.model.is_fully_promoted_resident());
            assert!(resident.can_use_full_lookahead());
            assert!(
                resident.expert_hotset.is_none(),
                "ForceResident must disable expert hotset persistence"
            );
            let root = resident
                .prefix_cache
                .as_ref()
                .and_then(|c| c.cold_root().map(Path::to_path_buf))
                .expect("cold root present");
            let digest = resident
                .prefix_cache
                .as_ref()
                .map(|c| c.weights_key.clone())
                .unwrap();
            let text = run_greedy_text(&mut resident);
            (text, root, digest)
        };
        assert!(
            !scoped_cold_root.join(EXPERT_HOTSET_FILENAME).exists(),
            "ForceResident must never create expert-hotset.json"
        );

        // Compute synthetic streamed byte cap (2 slots/layer < 4 experts/layer -> Streamed).
        let weights = inkling2::Inkling2Weights::open(&model_dir).unwrap();
        let total_expert_bytes = weights.total_routed_expert_bytes().unwrap();
        let streamed_cap = total_expert_bytes / 2;

        // 2. Streamed + cold_dir=None must keep expert_hotset=None, disable lookahead while unpromoted,
        //    and NEVER create expert-hotset.json.
        let no_cold_cfg = make_cfg(prefix_no_cold);
        {
            let mut resident = super::load_inkling_resident_with_options(
                &model_dir,
                &no_cold_cfg,
                Arc::new(NormalPressure),
                EngineOpenOptions::default()
                    .with_expert_residency(ExpertResidencyPolicy::CappedBytes(streamed_cap)),
            )
            .unwrap();
            assert!(resident.model.is_expert_streamed());
            assert!(!resident.model.is_fully_promoted_resident());
            assert!(!resident.can_use_full_lookahead());
            assert!(
                resident.expert_hotset.is_none(),
                "cold_dir=None must disable expert hotset persistence"
            );
            let text = run_greedy_text(&mut resident);
            assert_eq!(
                text, full_text,
                "Streamed without cold_dir must match FullResident"
            );
        }
        assert!(
            !scoped_cold_root.join(EXPERT_HOTSET_FILENAME).exists(),
            "cold_dir=None must never create expert-hotset.json"
        );

        // 3. Auto + auto_expert_pool_cap_bytes + cold_dir=Some(...) loads validated v2
        //    expert-hotset.json BEFORE open (concave sorted_mass), prewarms Probation slots,
        //    and produces 100.0% bit-exact greedy parity vs FullResident.
        let hotset_path = scoped_cold_root.join(EXPERT_HOTSET_FILENAME);
        let seeded_profile = ExpertHotsetProfile {
            version: EXPERT_HOTSET_VERSION,
            weights_digest: weights_digest.clone(),
            num_layers: 4,
            num_experts: 4,
            layers: (0..4)
                .map(|layer| LayerHotset {
                    layer,
                    hot_experts: vec![0, 1],
                    sorted_mass: if layer == 0 {
                        vec![0.95, 0.95, 0.05, 0.05]
                    } else {
                        vec![0.5, 0.5, 0.5, 0.5]
                    },
                })
                .collect(),
        };
        seeded_profile.save_atomic(&hotset_path).unwrap();

        {
            let mut resident = super::load_inkling_resident_with_options(
                &model_dir,
                &full_cfg,
                Arc::new(NormalPressure),
                EngineOpenOptions::default()
                    .with_expert_residency(ExpertResidencyPolicy::Auto)
                    .with_auto_expert_pool_cap_bytes(Some(streamed_cap)),
            )
            .unwrap();
            assert!(resident.model.is_expert_streamed());
            assert!(!resident.model.is_fully_promoted_resident());
            assert!(!resident.can_use_full_lookahead());
            assert_eq!(
                resident.expert_hotset.as_ref().map(|s| s.path()),
                Some(hotset_path.as_path())
            );
            let prewarmed_text = run_greedy_text(&mut resident);
            assert_eq!(
                prewarmed_text, full_text,
                "Streamed resident prewarmed from expert-hotset.json must match FullResident bit-exactly"
            );
        }

        // 4. Unconstrained Auto (Identity-Slot) prewarmed with all 4 experts promotes in-place
        //    and dynamically re-enables full 1-step GPU lookahead with 100.0% parity!
        let full_seed = ExpertHotsetProfile {
            version: EXPERT_HOTSET_VERSION,
            weights_digest,
            num_layers: 4,
            num_experts: 4,
            layers: (0..4)
                .map(|layer| LayerHotset {
                    layer,
                    hot_experts: vec![0, 1, 2, 3],
                    sorted_mass: vec![0.5, 0.5, 0.5, 0.5],
                })
                .collect(),
        };
        full_seed.save_atomic(&hotset_path).unwrap();
        {
            let mut resident = super::load_inkling_resident_with_options(
                &model_dir,
                &full_cfg,
                Arc::new(NormalPressure),
                EngineOpenOptions::default().with_expert_residency(ExpertResidencyPolicy::Auto),
            )
            .unwrap();
            assert!(resident.model.is_expert_streamed());
            assert!(
                resident.model.is_fully_promoted_resident(),
                "full Identity-Slot prewarm must promote all layers to FullResident"
            );
            assert!(
                resident.can_use_full_lookahead(),
                "promoted Identity-Slot resident must dynamically re-enable 1-step GPU lookahead"
            );
            let promoted_text = run_greedy_text(&mut resident);
            assert_eq!(
                promoted_text, full_text,
                "promoted Identity-Slot lookahead output must match ForceResident bit-exactly"
            );
        }

        let _ = std::fs::remove_dir_all(&base_dir);
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn inkling2_roofline_spec_max_lanes_gates_4x_and_radix_eviction_reclaims_kv_pages() {
        use crate::engine::{Job, Resident};
        use crate::memory_guard::{MemoryPressureLevel, MemoryPressureSource};
        use crate::stream::{Cancel, EventQueue};
        use qwen3_5::tokenizer::Tokenizer;
        use std::sync::Arc;

        struct NormalPressure;
        impl MemoryPressureSource for NormalPressure {
            fn level(&self) -> MemoryPressureLevel {
                MemoryPressureLevel::Normal
            }
        }

        let _gpu_guard = INKLING_GPU_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());

        let (model_dir, draft_dir) = write_synthetic_inkling_and_dflash("roofline-radix");
        let base_dir = model_dir.parent().unwrap().to_path_buf();
        let tok_json = std::fs::read_to_string(model_dir.join("tokenizer.json")).unwrap();
        let tok = Tokenizer::from_json(&tok_json).unwrap();

        let prompts = [
            "shared_roofline_prefix_0123456789:alpha",
            "shared_roofline_prefix_0123456789:bravo",
            "shared_roofline_prefix_0123456789:charlie",
            "shared_roofline_prefix_0123456789:delta",
        ];
        let prompt_toks: Vec<Vec<u32>> = prompts.iter().map(|p| tok.encode(p).unwrap()).collect();

        // 1. Capture 1x greedy oracle (`max_tokens = 8`) across all 4 prompts.
        let mut spec_cfg = SpeculativeConfig::new(&draft_dir);
        spec_cfg.enablement = spec::Enablement::Forced;
        spec_cfg.min_proposals = 1;

        let prefix_cfg = PrefixCacheConfig {
            page_size: 8,
            gdn_chunk: 1,
            hot_bytes: 32 * 1024 * 1024,
            ttl_ms: 60_000,
            admission_total_bytes: 64 * 1024 * 1024,
            admission_session_bytes: 64 * 1024 * 1024,
            salt: "roofline-radix".to_string(),
            cold_dir: None,
            cold_disk_quota: None,
        };

        let mut resident = super::load_inkling_resident(
            &model_dir,
            &EngineConfig {
                context: 192,
                queue_capacity: 16,
                max_concurrency: 8,
                ignore_model_generation_config: true,
                overrides: SamplingOverrides {
                    temperature: Some(0.0),
                    ..Default::default()
                },
                prefix_cache: Some(prefix_cfg),
                speculative: Some(spec_cfg),
                disable_ane_accelerate: true,
                kv_format: KvFormat::Fp32,
                kv_pool_bytes: None,
                activation_format: ActivationFormat::Fp32,
                gpu_keepalive: false,
                max_images: crate::config::DEFAULT_MAX_IMAGES,
                extra_gguf_shards: Vec::new(),
                mmproj_path: None,
                disable_vision: false,
            },
            Arc::new(NormalPressure),
        )
        .unwrap_or_else(|e| panic!("loads InklingResident: {e}"));

        let run_burst =
            |res: &mut super::InklingResident, slice: &[&str]| -> Vec<(crate::Outcome, Vec<u32>)> {
                let mut jobs = Vec::with_capacity(slice.len());
                let mut streams = Vec::with_capacity(slice.len());
                let mut p_toks = Vec::with_capacity(slice.len());
                for &p in slice {
                    p_toks.push(tok.encode(p).unwrap());
                    let mut req = GenerationRequest::from_prompt(p);
                    req.max_tokens = Some(8);
                    req.sampling.temperature = Some(0.0);
                    let cancel = Cancel::new();
                    let events = Arc::new(EventQueue::new(32, cancel.clone()));
                    let stream = crate::Stream::new(Arc::clone(&events), cancel.clone());
                    jobs.push(Job {
                        request: req,
                        events,
                        cancel,
                    });
                    streams.push(stream);
                }
                res.run_group(jobs);
                streams
                    .into_iter()
                    .zip(p_toks.iter())
                    .map(|(s, pt)| {
                        let (_txt, out) = collect_stream(s);
                        let ids = take_emitted_ids(pt, 8);
                        (out, ids)
                    })
                    .collect()
            };

        // Serial 1x oracle (also warms the zero-copy Radix prefix cache!).
        // Backdate `epoch` past `ttl_ms` (`60_000 ms`) first so `now_ms() > ttl_ms`,
        // proving newly inserted checkpoints stamp `last_access = now_ms` and are never
        // prematurely TTL-evicted by post-insert `gc`.
        resident.prefix_cache.as_mut().unwrap().epoch -= std::time::Duration::from_secs(120);
        let mut oracle_ids = Vec::with_capacity(4);
        for &p in &prompts {
            let mut single = run_burst(&mut resident, &[p]);
            let (out, ids) = single.pop().unwrap();
            assert_eq!(out.generated_tokens, 8);
            oracle_ids.push(ids);
        }

        // Verify Radix `PrefixCache` holds zero-copy physical Global + Local SWA pages.
        let cache_stats = resident.prefix_cache.as_ref().unwrap().stats();
        assert!(cache_stats.live_bytes > 0 && cache_stats.live_pages > 0);
        assert!(resident.model.global_kv_pool().used_pages() > 0);
        assert!(resident.model.local_kv_pool().used_pages() > 0);

        // 2. Simulate low-compute/BW hardware Roofline (`spec_max_lanes = 2`, e.g. Apple8):
        // - `2x` (`<= 2`) MUST execute `try_step_speculative_batch` (`speculative_batch_steps > 0`).
        // - `4x` (`> 2`) MUST bypass speculative verify (`speculative_batch_steps == 0`) and run
        //   continuous batched 1-token decode with 100.0% greedy parity!
        resident.spec_max_lanes = 2;
        resident.speculative_batch_steps = 0;
        let out_2x = run_burst(&mut resident, &prompts[..2]);
        assert!(
            resident.speculative_batch_steps > 0,
            "2x must run multi-lane speculative verify when spec_max_lanes=2"
        );
        for i in 0..2 {
            assert!(out_2x[i].0.cached_tokens >= 24);
            assert_eq!(out_2x[i].1, oracle_ids[i]);
        }

        resident.speculative_batch_steps = 0;
        let out_4x_gated = run_burst(&mut resident, &prompts);
        assert_eq!(
            resident.speculative_batch_steps, 0,
            "4x must bypass speculative verify and fall back to batched decode when spec_max_lanes=2"
        );
        for i in 0..4 {
            assert!(out_4x_gated[i].0.cached_tokens >= 24);
            assert_eq!(
                out_4x_gated[i].1, oracle_ids[i],
                "4x gated batched-decode fallback mismatch on lane {i}"
            );
        }

        // 3. Simulate high-compute/BW hardware Roofline (`spec_max_lanes = 8`, e.g. Apple10):
        // `4x` (`<= 8`) MUST run multi-lane speculative verify (`speculative_batch_steps > 0`)!
        resident.spec_max_lanes = 8;
        resident.speculative_batch_steps = 0;
        let out_4x_spec = run_burst(&mut resident, &prompts);
        assert!(
            resident.speculative_batch_steps > 0,
            "4x must run multi-lane speculative verify when spec_max_lanes=8"
        );
        for i in 0..4 {
            assert_eq!(out_4x_spec[i].1, oracle_ids[i]);
        }
        let _ = prompt_toks;

        // 4. Evicting 100% of Radix `PrefixCache` when idle must drop all `Arc<PhysicalPage>`
        // backings and return every Global & Local SWA page to the free lists (`used_pages == 0`).
        resident.prefix_cache.as_mut().unwrap().evict_fraction(1.0);
        let evicted_stats = resident.prefix_cache.as_ref().unwrap().stats();
        assert_eq!(evicted_stats.live_bytes, 0);
        assert_eq!(evicted_stats.live_pages, 0);
        assert_eq!(
            resident.model.global_kv_pool().used_pages(),
            0,
            "all Global KV pages must return to pool on Radix eviction"
        );
        assert_eq!(
            resident.model.local_kv_pool().used_pages(),
            0,
            "all Local SWA KV pages must return to pool on Radix eviction"
        );

        let _ = std::fs::remove_dir_all(&base_dir);
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn inkling2_int8_kv_and_int8_activations_match_dflash2_greedy_with_prefix_cache() {
        let _gpu_guard = INKLING_GPU_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let (model_dir, draft_dir) = write_synthetic_inkling_and_dflash("int8-kv-act");
        let base_dir = model_dir.parent().unwrap().to_path_buf();

        let prefix_cfg = PrefixCacheConfig {
            page_size: 4,
            gdn_chunk: 1,
            hot_bytes: 32 * 1024 * 1024,
            ttl_ms: 60_000,
            admission_total_bytes: 64 * 1024 * 1024,
            admission_session_bytes: 64 * 1024 * 1024,
            salt: "int8-kv-act".to_string(),
            cold_dir: None,
            cold_disk_quota: None,
        };

        let base_engine = Engine::open(
            &model_dir,
            EngineConfig {
                context: 128,
                queue_capacity: 4,
                max_concurrency: 2,
                ignore_model_generation_config: true,
                overrides: SamplingOverrides {
                    temperature: Some(0.0),
                    ..Default::default()
                },
                prefix_cache: Some(prefix_cfg.clone()),
                speculative: None,
                disable_ane_accelerate: true,
                kv_format: KvFormat::Int8,
                kv_pool_bytes: None,
                activation_format: ActivationFormat::Int8,
                gpu_keepalive: false,
                max_images: crate::config::DEFAULT_MAX_IMAGES,
                extra_gguf_shards: Vec::new(),
                mmproj_path: None,
                disable_vision: false,
            },
        )
        .expect("Engine opens Inkling2 with KvFormat::Int8 + ActivationFormat::Int8");

        let mut req1 = GenerationRequest::from_prompt("abcdefghij");
        req1.max_tokens = Some(10);
        req1.sampling.temperature = Some(0.0);
        let (base_text, base_out) = collect_stream(base_engine.submit(req1).unwrap());
        assert_eq!(base_out.generated_tokens, 10);
        assert_eq!(base_out.cache_creation_tokens, 8);
        base_engine.shutdown();

        let mut spec_cfg = SpeculativeConfig::new(&draft_dir);
        spec_cfg.enablement = spec::Enablement::Forced;
        spec_cfg.min_proposals = 1;

        let spec_engine = Engine::open(
            &model_dir,
            EngineConfig {
                context: 128,
                queue_capacity: 4,
                max_concurrency: 2,
                ignore_model_generation_config: true,
                overrides: SamplingOverrides {
                    temperature: Some(0.0),
                    ..Default::default()
                },
                prefix_cache: Some(prefix_cfg),
                speculative: Some(spec_cfg),
                disable_ane_accelerate: true,
                kv_format: KvFormat::Int8,
                kv_pool_bytes: None,
                activation_format: ActivationFormat::Int8,
                gpu_keepalive: false,
                max_images: crate::config::DEFAULT_MAX_IMAGES,
                extra_gguf_shards: Vec::new(),
                mmproj_path: None,
                disable_vision: false,
            },
        )
        .expect("Engine opens Inkling2+DFlash2 with KvFormat::Int8 + ActivationFormat::Int8");

        let mut sreq1 = GenerationRequest::from_prompt("abcdefghij");
        sreq1.max_tokens = Some(10);
        sreq1.sampling.temperature = Some(0.0);
        let (spec_text_1, spec_out_1) = collect_stream(spec_engine.submit(sreq1).unwrap());
        assert_eq!(spec_out_1.generated_tokens, 10);
        assert_eq!(spec_text_1, base_text);

        let mut sreq2 = GenerationRequest::from_prompt("abcdefghij");
        sreq2.max_tokens = Some(10);
        sreq2.sampling.temperature = Some(0.0);
        let (spec_text_2, spec_out_2) = collect_stream(spec_engine.submit(sreq2).unwrap());
        assert_eq!(spec_out_2.cached_tokens, 8);
        assert_eq!(spec_text_2, base_text);

        spec_engine.shutdown();
        let _ = std::fs::remove_dir_all(&base_dir);
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn inkling2_async_decode_full_matches_sync_plain_batched_speculative_and_stop_strings() {
        use std::sync::Arc;

        use crate::engine::{Job, Resident};
        use crate::memory_guard::MacOsMemoryPressure;
        use crate::qwen3_5_resident::AsyncDecodeMode;
        use crate::stream::{Cancel, EventQueue, Outcome, Stream};

        let _gpu_guard = INKLING_GPU_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let (model_dir, draft_dir) = write_synthetic_inkling_and_dflash("async-full-parity");
        let base_dir = model_dir.parent().unwrap().to_path_buf();

        let make_job = |req: GenerationRequest| -> (Job, Stream) {
            let cancel = Cancel::new();
            let events = Arc::new(EventQueue::new(64, cancel.clone()));
            let stream = Stream::new(Arc::clone(&events), cancel.clone());
            (
                Job {
                    request: req,
                    events,
                    cancel,
                },
                stream,
            )
        };
        let drain_stream = |stream: Stream| -> (String, Outcome) {
            let mut text = String::new();
            while let Some(ev) = stream.next_event() {
                match ev {
                    StreamEvent::Chunk { text: piece } => text.push_str(&piece),
                    StreamEvent::Done(out) => return (text, out),
                    StreamEvent::Failed(err) => panic!("generation failed: {err}"),
                }
            }
            panic!("stream ended without Done");
        };
        let make_req = |prompt: &str, max_tokens: u32, stop: Option<Vec<String>>| {
            let mut r = GenerationRequest::from_prompt(prompt);
            r.max_tokens = Some(max_tokens);
            r.sampling.temperature = Some(0.0);
            r.stop = stop;
            r
        };
        let assert_eq_res = |lhs: &(String, Outcome), rhs: &(String, Outcome), ctx: &str| {
            assert_eq!(lhs.0, rhs.0, "{ctx}: text mismatch");
            assert_eq!(
                lhs.1.finish_reason, rhs.1.finish_reason,
                "{ctx}: finish_reason mismatch"
            );
            assert_eq!(
                lhs.1.prompt_tokens, rhs.1.prompt_tokens,
                "{ctx}: prompt_tokens mismatch"
            );
            assert_eq!(
                lhs.1.generated_tokens, rhs.1.generated_tokens,
                "{ctx}: generated_tokens mismatch"
            );
            assert_eq!(
                lhs.1.stop_string, rhs.1.stop_string,
                "{ctx}: stop_string mismatch"
            );
        };

        let plain_cfg = EngineConfig {
            context: 128,
            queue_capacity: 8,
            max_concurrency: 4,
            ignore_model_generation_config: true,
            overrides: SamplingOverrides {
                temperature: Some(0.0),
                ..Default::default()
            },
            prefix_cache: None,
            speculative: None,
            disable_ane_accelerate: true,
            kv_format: KvFormat::Bf16,
            kv_pool_bytes: None,
            activation_format: ActivationFormat::Bf16,
            gpu_keepalive: false,
            max_images: crate::config::DEFAULT_MAX_IMAGES,
            extra_gguf_shards: Vec::new(),
            mmproj_path: None,
            disable_vision: false,
        };
        let mut plain_res = super::load_inkling_resident(
            &model_dir,
            &plain_cfg,
            Arc::new(MacOsMemoryPressure::default()),
        )
        .expect("open plain InklingResident");

        // 1. Single-lane greedy & exact forward count (zero extra tail forwards):
        plain_res.async_decode = AsyncDecodeMode::Sync;
        super::TEST_EMITTED_TOKENS.lock().unwrap().clear();
        let before_gs = plain_res.decode_forwards();
        let (j_gs, s_gs) = make_job(make_req("abcdefghij", 12, None));
        plain_res.run(j_gs);
        let fwd_gs = plain_res.decode_forwards() - before_gs;
        let res_gs = drain_stream(s_gs);
        assert_eq!(res_gs.1.generated_tokens, 12);
        let emitted_sync_ids = super::TEST_EMITTED_TOKENS
            .lock()
            .unwrap()
            .last()
            .expect("captured emitted tokens")
            .1
            .clone();

        plain_res.async_decode = AsyncDecodeMode::Full;
        let before_gf = plain_res.decode_forwards();
        let (j_gf, s_gf) = make_job(make_req("abcdefghij", 12, None));
        plain_res.run(j_gf);
        let fwd_gf = plain_res.decode_forwards() - before_gf;
        let res_gf = drain_stream(s_gf);
        assert_eq_res(&res_gf, &res_gs, "Inkling 1x greedy Full");
        assert_eq!(
            fwd_gf, fwd_gs,
            "Full lookahead must execute zero extra tail forwards"
        );

        // 2. `max_tokens == 1` executes zero extra decode forwards in Full mode:
        plain_res.async_decode = AsyncDecodeMode::Sync;
        let before_s1 = plain_res.decode_forwards();
        let (j_s1, s_s1) = make_job(make_req("abcdefghij", 1, None));
        plain_res.run(j_s1);
        let fwd_s1 = plain_res.decode_forwards() - before_s1;
        let (s1_text, s1_out) = drain_stream(s_s1);
        assert_eq!(s1_out.generated_tokens, 1);

        plain_res.async_decode = AsyncDecodeMode::Full;
        let before_f1 = plain_res.decode_forwards();
        let (j_f1, s_f1) = make_job(make_req("abcdefghij", 1, None));
        plain_res.run(j_f1);
        let fwd_f1 = plain_res.decode_forwards() - before_f1;
        let (f1_text, f1_out) = drain_stream(s_f1);
        assert_eq!(f1_text, s1_text);
        assert_eq!(f1_out.generated_tokens, 1);
        assert_eq!(
            fwd_f1, fwd_s1,
            "max_tokens=1 must launch zero extra decode forwards vs Sync"
        );

        // 3. Mid-stream stop-string in 2x batched decode (`Sync` vs `Full`):
        let chars: Vec<char> = res_gs.0.chars().collect();
        let stop_str: String = chars[chars.len() / 2..chars.len() / 2 + 2].iter().collect();

        plain_res.async_decode = AsyncDecodeMode::Sync;
        let (jb0s, sb0s) = make_job(make_req("abcdefghij", 12, Some(vec![stop_str.clone()])));
        let (jb1s, sb1s) = make_job(make_req("klmnopqrst", 12, None));
        plain_res.run_group(vec![jb0s, jb1s]);
        let b0_sync = drain_stream(sb0s);
        let b1_sync = drain_stream(sb1s);
        assert_eq!(b0_sync.1.finish_reason, FinishReason::StopString);

        plain_res.async_decode = AsyncDecodeMode::Full;
        let (jb0f, sb0f) = make_job(make_req("abcdefghij", 12, Some(vec![stop_str.clone()])));
        let (jb1f, sb1f) = make_job(make_req("klmnopqrst", 12, None));
        plain_res.run_group(vec![jb0f, jb1f]);
        assert_eq_res(&drain_stream(sb0f), &b0_sync, "Inkling 2x lane0 Full");
        assert_eq_res(&drain_stream(sb1f), &b1_sync, "Inkling 2x lane1 Full");

        // 4. Seeded stochastic (`temp = 0.7`, `top_k = 16`, `top_p = 0.9`, `seed = 42`)
        // AND dynamic repetition penalty fallback (`repetition_penalty = 1.2`):
        let make_stoch_req = |prompt: &str, max_tokens: u32, rep_pen: Option<f32>| {
            let mut r = GenerationRequest::from_prompt(prompt);
            r.max_tokens = Some(max_tokens);
            r.seed = Some(42);
            r.sampling.temperature = Some(0.7);
            r.sampling.top_k = Some(16);
            r.sampling.top_p = Some(0.9);
            r.sampling.repetition_penalty = rep_pen;
            r
        };
        let mut stoch_runs = Vec::new();
        let mut pen_runs = Vec::new();
        for mode in [AsyncDecodeMode::Sync, AsyncDecodeMode::Full] {
            plain_res.async_decode = mode;
            let (js, ss) = make_job(make_stoch_req("abcdefghij", 11, None));
            plain_res.run(js);
            stoch_runs.push(drain_stream(ss));

            let (jp, sp) = make_job(make_stoch_req("abcdefghij", 11, Some(1.2)));
            plain_res.run(jp);
            pen_runs.push(drain_stream(sp));
        }
        assert_eq_res(&stoch_runs[1], &stoch_runs[0], "Inkling stochastic Full");
        assert_eq_res(&pen_runs[1], &pen_runs[0], "Inkling rep_penalty Full");

        // 5. Early EOS while `pending_next` is in flight + immediate reuse of the recycled
        // session on a 2nd request (verifying zero Global KV / Local SWA / ShortConv corruption!),
        // plus 4x batched staggered early-EOS + stop-string:
        let early_eos_tok = emitted_sync_ids
            .iter()
            .copied()
            .skip(4)
            .find(|id| !plain_res.eos.contains(id))
            .expect("mid-stream emitted token id for early EOS");

        plain_res.async_decode = AsyncDecodeMode::Sync;
        let (j_klm_ref, s_klm_ref) = make_job(make_req("klmnopqrst", 12, None));
        plain_res.run(j_klm_ref);
        let klm_ref_sync = drain_stream(s_klm_ref);

        plain_res.free_sessions.truncate(1);
        plain_res.eos.insert(early_eos_tok);
        let mut eos_runs = Vec::new();
        for mode in [AsyncDecodeMode::Sync, AsyncDecodeMode::Full] {
            plain_res.async_decode = mode;
            plain_res.free_sessions.truncate(1);
            let (je, se) = make_job(make_req("abcdefghij", 12, None));
            plain_res.run(je);
            let out = drain_stream(se);
            assert_eq!(out.1.finish_reason, FinishReason::Eos);
            assert!(out.1.generated_tokens < 12);
            eos_runs.push(out);
        }
        assert_eq_res(&eos_runs[1], &eos_runs[0], "Inkling early EOS Full");

        // 4x concurrent batch (`Sync` vs `Full`) with staggered early EOS (lane 0),
        // stop-string (lane 1), seeded stochastic (lane 2), and full greedy (lane 3):
        let run_4x = |res: &mut super::InklingResident, mode: AsyncDecodeMode| {
            res.async_decode = mode;
            let r0 = make_req("abcdefghij", 12, None); // hits `early_eos_tok`
            let mut r1 = make_req("abcdefghij", 12, Some(vec![stop_str.clone()]));
            r1.ignore_eos = true;
            let mut r2 = make_stoch_req("klmnopqrst", 9, None);
            r2.ignore_eos = true;
            let mut r3 = make_req("klmnopqrst", 12, None);
            r3.ignore_eos = true;
            let (j0, s0) = make_job(r0);
            let (j1, s1) = make_job(r1);
            let (j2, s2) = make_job(r2);
            let (j3, s3) = make_job(r3);
            let before = res.decode_forwards();
            res.run_group(vec![j0, j1, j2, j3]);
            let fwds = res.decode_forwards() - before;
            (
                [
                    drain_stream(s0),
                    drain_stream(s1),
                    drain_stream(s2),
                    drain_stream(s3),
                ],
                fwds,
            )
        };
        let (b4_sync, fwd4_sync) = run_4x(&mut plain_res, AsyncDecodeMode::Sync);
        let (b4_full, fwd4_full) = run_4x(&mut plain_res, AsyncDecodeMode::Full);
        assert_eq!(b4_sync[0].1.finish_reason, FinishReason::Eos);
        assert_eq!(b4_sync[1].1.finish_reason, FinishReason::StopString);
        for li in 0..4 {
            assert_eq_res(
                &b4_full[li],
                &b4_sync[li],
                &format!("Inkling 4x l{li} Full"),
            );
        }
        assert_eq!(
            fwd4_full, fwd4_sync,
            "surviving lanes in 4x staggered batch must keep pending_next without wasting forwards"
        );

        // Immediate reuse of recycled single session right after early-EOS Full lookahead rollback:
        plain_res.free_sessions.truncate(1);
        plain_res.async_decode = AsyncDecodeMode::Full;
        let (j_eos_f, s_eos_f) = make_job(make_req("abcdefghij", 12, None));
        plain_res.run(j_eos_f);
        assert_eq!(drain_stream(s_eos_f).1.finish_reason, FinishReason::Eos);
        plain_res.eos.remove(&early_eos_tok);
        assert_eq!(plain_res.free_sessions.len(), 1);

        let (j_reuse, s_reuse) = make_job(make_req("klmnopqrst", 12, None));
        plain_res.run(j_reuse);
        let reuse_out = drain_stream(s_reuse);
        assert_eq_res(
            &reuse_out,
            &klm_ref_sync,
            "Inkling session reuse immediately after early-EOS Full rollback",
        );

        // 6. Client mid-stream cancellation while `pending_next` is in flight + immediate reuse:
        plain_res.free_sessions.truncate(1);
        plain_res.async_decode = AsyncDecodeMode::Full;
        let (j_cancel, s_cancel) = make_job(make_req("abcdefghij", 24, None));
        let cancel_handle = j_cancel.cancel.clone();
        let reader = std::thread::spawn(move || {
            let mut chunks = 0usize;
            while let Some(ev) = s_cancel.next_event() {
                match ev {
                    StreamEvent::Chunk { .. } => {
                        chunks += 1;
                        if chunks == 2 {
                            cancel_handle.cancel();
                        }
                    }
                    StreamEvent::Done(out) => return out,
                    StreamEvent::Failed(err) => panic!("cancelled stream failed: {err}"),
                }
            }
            panic!("cancelled stream ended without Done");
        });
        plain_res.run(j_cancel);
        let cancel_out = reader.join().expect("join cancel reader");
        assert_eq!(cancel_out.finish_reason, FinishReason::Cancelled);
        assert!(cancel_out.generated_tokens < 24);

        let (j_after_cancel, s_after_cancel) = make_job(make_req("klmnopqrst", 12, None));
        plain_res.run(j_after_cancel);
        assert_eq_res(
            &drain_stream(s_after_cancel),
            &klm_ref_sync,
            "Inkling session reuse immediately after mid-stream Full cancellation",
        );

        // 7. Single-lane & 2x multi-lane DFlash2 speculative decode + stop-string (`Sync` vs `Full`):
        let mut spec_cfg = SpeculativeConfig::new(&draft_dir);
        spec_cfg.enablement = spec::Enablement::Forced;
        spec_cfg.min_proposals = 1;
        let spec_engine_cfg = EngineConfig {
            speculative: Some(spec_cfg),
            ..plain_cfg
        };
        let mut spec_res = super::load_inkling_resident(
            &model_dir,
            &spec_engine_cfg,
            Arc::new(MacOsMemoryPressure::default()),
        )
        .expect("open speculative InklingResident");

        spec_res.async_decode = AsyncDecodeMode::Sync;
        let (js1, ss1) = make_job(make_req("abcdefghij", 12, Some(vec![stop_str.clone()])));
        spec_res.run(js1);
        let sp1_sync = drain_stream(ss1);

        spec_res.async_decode = AsyncDecodeMode::Full;
        let (jf1, sf1) = make_job(make_req("abcdefghij", 12, Some(vec![stop_str.clone()])));
        spec_res.run(jf1);
        let sp1_full = drain_stream(sf1);
        assert_eq_res(&sp1_full, &sp1_sync, "Inkling 1x DFlash2 Full");
        assert_eq_res(&sp1_full, &b0_sync, "Inkling 1x DFlash2 vs plain");

        spec_res.async_decode = AsyncDecodeMode::Sync;
        let (jsm0, ssm0) = make_job(make_req("abcdefghij", 12, Some(vec![stop_str.clone()])));
        let (jsm1, ssm1) = make_job(make_req("klmnopqrst", 12, None));
        spec_res.run_group(vec![jsm0, jsm1]);
        let sm0_sync = drain_stream(ssm0);
        let sm1_sync = drain_stream(ssm1);

        spec_res.async_decode = AsyncDecodeMode::Full;
        let (jfm0, sfm0) = make_job(make_req("abcdefghij", 12, Some(vec![stop_str])));
        let (jfm1, sfm1) = make_job(make_req("klmnopqrst", 12, None));
        spec_res.run_group(vec![jfm0, jfm1]);
        assert_eq_res(
            &drain_stream(sfm0),
            &sm0_sync,
            "Inkling 2x DFlash2 Full fallback lane0",
        );
        assert_eq_res(
            &drain_stream(sfm1),
            &sm1_sync,
            "Inkling 2x DFlash2 Full fallback lane1",
        );

        let _ = std::fs::remove_dir_all(&base_dir);
    }

    #[test]
    fn inkling_lookup_gate_lowers_to_three_tokens_isolates_concurrent_runs_and_adapts() {
        use super::{InklingSpeculator, LookupAcceptance, LookupIndex, LookupObservation};

        let mut acceptance = LookupAcceptance::new();

        // 1. Concurrent c = 2 isolated `LookupIndex` instances with 3, 4, 5, and 6+ token matches.
        let mut run0 = LookupIndex::from_tokens(&[
            1, 2, 3, 501, 502, 503, 504, 505, 506, 507, 508, 509, 510, 1, 2, 3,
        ]);
        let mut run1 = LookupIndex::from_tokens(&[
            11, 12, 13, 14, 15, 16, 601, 602, 603, 604, 605, 606, 607, 608, 609, 610, 11, 12, 13,
            14, 15, 16,
        ]);

        // Lowered single-lane Inkling gate admits `match_tokens = 3`, stays conservative on wide
        // extension (`is_long_lookup == false`) until verified, while `match_tokens = 6+` unlocks
        // wide `W = 16` immediately.
        let (m3, wide3) =
            InklingSpeculator::select_lookup_match_for_tree(&run0, 3, 15, 7, false, &acceptance);
        let m3 = m3.expect("match_tokens=3 must pass lowered Inkling lookup gate");
        assert_eq!(m3.match_tokens, 3);
        assert_eq!(m3.proposals[..3], [501, 502, 503]);
        assert!(
            !wide3,
            "unverified 3-token match stays conservative for wide W=16"
        );

        let (m6, wide6) =
            InklingSpeculator::select_lookup_match_for_tree(&run1, 16, 15, 7, false, &acceptance);
        let m6 = m6.expect("match_tokens=6 passes gate");
        assert_eq!(m6.match_tokens, 6);
        assert_eq!(m6.proposals[..3], [601, 602, 603]);
        assert!(wide6, "6-token match with >7 proposals unlocks wide W=16");

        // Incremental updates on run0 (`match_tokens` grows 3 -> 4 -> 5) leave run1 untouched.
        run0.push_token(501);
        let (m4, wide4) =
            InklingSpeculator::select_lookup_match_for_tree(&run0, 501, 15, 7, false, &acceptance);
        assert_eq!(m4.as_ref().map(|m| m.match_tokens), Some(4));
        assert!(wide4, "4-token match with >7 proposals unlocks wide W=16");

        run0.push_token(502);
        let (m5, wide5) =
            InklingSpeculator::select_lookup_match_for_tree(&run0, 502, 15, 7, false, &acceptance);
        assert_eq!(m5.as_ref().map(|m| m.match_tokens), Some(5));
        assert!(wide5, "5-token match with >7 proposals unlocks wide W=16");

        // Run1 is completely unaffected by run0's incremental updates.
        let (m6_again, _) =
            InklingSpeculator::select_lookup_match_for_tree(&run1, 16, 15, 7, false, &acceptance);
        assert_eq!(
            m6_again.expect("run1 still matches").proposals[..3],
            [601, 602, 603]
        );
        run1.push_token(9999);
        assert!(InklingSpeculator::select_lookup_match_for_tree(
            &run1,
            9999,
            15,
            7,
            false,
            &acceptance
        )
        .0
        .is_none());

        // 2. Feedback loop: verified full accepts unlock wide extension on `match_tokens = 3`;
        //    repeated zero-accept rejections in prose close the gate on `match_tokens = 3`.
        let run_short = LookupIndex::from_tokens(&[
            1, 2, 3, 501, 502, 503, 504, 505, 506, 507, 508, 509, 510, 1, 2, 3,
        ]);
        for _ in 0..4 {
            acceptance.observe(LookupObservation {
                is_stochastic: false,
                match_tokens: 3,
                depth: 0,
                agreement: dflash2::selector::LookupAgreement::Top,
                accepted: true,
            });
        }
        let (_, wide3_after_accept) = InklingSpeculator::select_lookup_match_for_tree(
            &run_short,
            3,
            15,
            7,
            false,
            &acceptance,
        );
        assert!(
            wide3_after_accept,
            "verified 3-token code accepts unlock wide W=16 extension"
        );

        let mut prose_acceptance = LookupAcceptance::new();
        for _ in 0..16 {
            prose_acceptance.observe(LookupObservation {
                is_stochastic: false,
                match_tokens: 3,
                depth: 0,
                agreement: dflash2::selector::LookupAgreement::Absent,
                accepted: false,
            });
        }
        let (m3_suppressed, wide3_suppressed) = InklingSpeculator::select_lookup_match_for_tree(
            &run_short,
            3,
            15,
            7,
            false,
            &prose_acceptance,
        );
        assert!(
            m3_suppressed.is_none() && !wide3_suppressed,
            "prose rejections must suppress 3-token lookup gate"
        );
    }

    #[test]
    fn inkling_lookup_index_skips_build_on_max_tokens_one_or_zero_window() {
        use super::build_run_lookup_index;

        let prompt: Vec<u32> = (0..10_000u32).collect();

        // `max_tokens == Some(1)` skips SAM allocation completely (zero warmup overhead).
        let idx_one = build_run_lookup_index(&prompt, Some(1), spec::DEFAULT_LOOKUP_WINDOW_TOKENS);
        assert!(idx_one.is_disabled());
        assert_eq!(idx_one.estimated_heap_bytes(), 0);
        assert_eq!(idx_one.longest_suffix_match(15), None);

        // `max_tokens == Some(0)` also skips SAM allocation.
        let idx_zero_tok =
            build_run_lookup_index(&prompt, Some(0), spec::DEFAULT_LOOKUP_WINDOW_TOKENS);
        assert!(idx_zero_tok.is_disabled());
        assert_eq!(idx_zero_tok.estimated_heap_bytes(), 0);

        // `lookup_window == 0` (`--no-speculative-lookup` / `--speculative-lookup-window 0`)
        // skips SAM allocation even for long generations.
        let idx_disabled = build_run_lookup_index(&prompt, Some(256), 0);
        assert!(idx_disabled.is_disabled());
        assert_eq!(idx_disabled.estimated_heap_bytes(), 0);

        // Normal generation (`max_tokens == None` or `>= 2`) indexes up to `lookup_window`.
        let idx_active = build_run_lookup_index(&prompt, Some(64), 4_096);
        assert!(!idx_active.is_disabled());
        assert_eq!(idx_active.len(), 4_096);
    }

    #[test]
    fn inkling_calibration_tracker_stale_depth_relaxation_and_lookup_isolation() {
        use super::{
            InklingCalibrationTracker, INKLING_PRIOR_CALIBRATION, INKLING_STALE_DEPTH_CYCLES,
        };
        use dflash2::selector::{
            best_first_scored_tree_with_lookup, AcceptanceCalibration, CalibrationLabel,
            LookupChain,
        };

        // 1. Stale-depth relaxation: depress deep position `pos = 4` via hard-prose rejections,
        //    then starve `pos = 4` (only observing `pos = 0`). Relaxation must gently lift
        //    `pos = 4` back toward `prior.intercepts[4]` without overshooting the prior, and
        //    reset immediately when fresh `pos = 4` observations resume.
        let mut tracker = InklingCalibrationTracker::new(INKLING_PRIOR_CALIBRATION, 16, 0.30);
        let prior_p4 = INKLING_PRIOR_CALIBRATION.intercepts[4];
        for _ in 0..16 {
            tracker.observe_cycle(&[
                CalibrationLabel {
                    position: 0,
                    logit_q: 1.0,
                    accepted: true,
                    cap: 1.0,
                },
                CalibrationLabel {
                    position: 4,
                    logit_q: 1.5,
                    accepted: false,
                    cap: 1.0,
                },
                CalibrationLabel {
                    position: 4,
                    logit_q: 1.5,
                    accepted: false,
                    cap: 1.0,
                },
            ]);
        }
        let depressed_p4 = tracker.calibration().intercepts[4];
        assert!(
            depressed_p4 < prior_p4 - 0.02,
            "hard-prose rejections must depress pos=4 intercept ({depressed_p4} vs prior {prior_p4})"
        );

        // Starve `pos = 4` for 4 stale intervals while `pos = 0` stays active (including refits).
        let shallow_only = [CalibrationLabel {
            position: 0,
            logit_q: 1.0,
            accepted: true,
            cap: 1.0,
        }];
        for _ in 0..(INKLING_STALE_DEPTH_CYCLES * 4) {
            tracker.observe_cycle(&shallow_only);
        }
        let relaxed_p4 = tracker.calibration().intercepts[4];
        assert!(
            relaxed_p4 > depressed_p4,
            "stale-depth relaxation must recover starved pos=4 ({relaxed_p4} vs depressed {depressed_p4})"
        );
        assert!(
            relaxed_p4 <= prior_p4 + 1e-6,
            "stale-depth relaxation must never overshoot prior ({relaxed_p4} > {prior_p4})"
        );

        // Fresh observation on `pos = 4` clears the stale bonus immediately.
        tracker.observe_cycle(&[CalibrationLabel {
            position: 4,
            logit_q: 1.0,
            accepted: false,
            cap: 1.0,
        }]);
        assert_eq!(tracker.stale_relax_bonus[4], 0.0);

        // 2. Lookup calibration isolation: repeated verbatim lookup hits on a low-confidence
        //    drafter lattice must NOT inflate `InklingCalibrationTracker` estimates.
        let mut isolated = InklingCalibrationTracker::new(INKLING_PRIOR_CALIBRATION, 8, 0.20);
        let cand: Vec<u32> = vec![10, 11, 20, 21];
        let scores = vec![0.0f32; 2 * 2 * 2];
        let scored = best_first_scored_tree_with_lookup(
            50,
            &cand,
            &scores,
            2,
            2,
            4,
            AcceptanceCalibration::default(),
            Some(LookupChain::new(24, &[10, 20, 901, 902])),
        );
        let (tree, map) = scored.to_tree_with_labels(4);
        let mut target_next = vec![0u32; tree.width()];
        target_next[0] = 10;
        for (dst, &tok) in target_next.iter_mut().zip(&tree.tokens).skip(1) {
            *dst = match tok {
                10 => 20,
                20 => 901,
                901 => 902,
                _ => 9999,
            };
        }
        let (accepted_rows, _) = tree.walk_greedy(&target_next);
        let labels = scored.collect_labels(&tree, &map, &accepted_rows, &target_next);
        for _ in 0..16 {
            isolated.observe_cycle(&labels);
        }
        assert!(
            isolated.calibration().intercepts[0] <= INKLING_PRIOR_CALIBRATION.intercepts[0] + 1e-5,
            "verbatim lookup hits must not inflate neural pos=0 intercept: {}",
            isolated.calibration().intercepts[0]
        );
    }

    #[test]
    fn task_prefill_chunk_budget_clamps_contended_chunks_to_moe_floor_and_target() {
        use super::{
            should_observe_prefill_ewma, task_prefill_chunk_budget, PREFILL_COLD_BLOCK_ROWS,
            SPARSE_MOE_CONTENDED_DECODE_GAP_MS, SPARSE_MOE_MIN_CONTENDED_ROWS,
        };
        let mut tracker =
            crate::scheduler_policy::PrefillLatencyTracker::new(SPARSE_MOE_CONTENDED_DECODE_GAP_MS)
                .with_min_contended_rows(SPARSE_MOE_MIN_CONTENDED_ROWS);

        // 1. Before any EWMA sample, contended chunks start at `256` rows,
        //    while uncontended cold prefill uses `PREFILL_COLD_BLOCK_ROWS = 2112`.
        assert_eq!(
            task_prefill_chunk_budget(&tracker, false, false, 4_096),
            (256, false)
        );
        assert_eq!(
            task_prefill_chunk_budget(&tracker, false, false, 68_000),
            (256, false)
        );
        assert_eq!(
            task_prefill_chunk_budget(&tracker, true, false, 4_096),
            (PREFILL_COLD_BLOCK_ROWS, true)
        );

        // 2. Small long-KV delta chunks (`< 256` rows) do not poison the long-KV EWMA
        //    with fixed 128-expert streaming overhead.
        assert!(!should_observe_prefill_ewma(64, 70_000));
        assert!(should_observe_prefill_ewma(256, 70_000));
        assert!(should_observe_prefill_ewma(512, 70_000));
        assert!(should_observe_prefill_ewma(64, 4_096));

        // 3. Measured long-KV `~0.375 ms/row` sizes contended chunks to `640` rows (`240 / 0.375`),
        //    ultra-fast short-KV (`0.05 ms/row`) caps at `2048`, slow (`2.0 ms/row`) floors at
        //    `SPARSE_MOE_MIN_CONTENDED_ROWS = 256`, and `Critical` memory pressure clamps to `512`.
        tracker.observe_at_kv(512, 68_000, 192.0);
        assert_eq!(
            task_prefill_chunk_budget(&tracker, false, false, 68_000),
            (640, false)
        );
        assert_eq!(
            task_prefill_chunk_budget(&tracker, false, true, 68_000),
            (512, false)
        );
        tracker.observe_at_kv(512, 4_096, 25.6);
        assert_eq!(
            task_prefill_chunk_budget(&tracker, false, false, 4_096),
            (2_048, false)
        );
        let mut slow_tracker =
            crate::scheduler_policy::PrefillLatencyTracker::new(SPARSE_MOE_CONTENDED_DECODE_GAP_MS)
                .with_min_contended_rows(SPARSE_MOE_MIN_CONTENDED_ROWS);
        slow_tracker.observe_at_kv(512, 68_000, 1_024.0);
        assert_eq!(
            task_prefill_chunk_budget(&slow_tracker, false, false, 68_000),
            (256, false)
        );
    }

    #[test]
    fn stochastic_selector_widens_to_w16_on_branch_lift_and_narrows_on_kv_cost() {
        use super::InklingSpeculator;
        use metal::kv_pool::KvFormat;

        // 1. Short-context linear cost tracks `1.184x` at `w = 16`, while
        //    deep-KV (`>= 8K`) prices 2-byte (`Bf16`) KV above 1-byte (`Int8`) KV.
        let c8 = InklingSpeculator::single_lane_linear_round_cost(8, false);
        let c16 = InklingSpeculator::single_lane_linear_round_cost(16, false);
        let ratio = c16 / c8;
        assert!(
            (ratio - (28.9 / 24.4)).abs() < 0.02,
            "short-context w=16 / w=8 cost ratio ({ratio:.4}) must match 1.1844"
        );
        let c16_deep_i8 = InklingSpeculator::single_lane_linear_round_cost_for_kv_and_format(
            16,
            32_768,
            KvFormat::Int8,
        );
        let c16_deep_bf16 = InklingSpeculator::single_lane_linear_round_cost_for_kv_and_format(
            16,
            32_768,
            KvFormat::Bf16,
        );
        assert!(
            c16_deep_i8 > c16 && c16_deep_bf16 > c16_deep_i8,
            "deep-KV round cost must exceed short-context and price Bf16 KV above Int8 KV ({c16:.3} < {c16_deep_i8:.3} < {c16_deep_bf16:.3})"
        );

        let est_15: Vec<f32> = vec![
            0.78, 0.64, 0.52, 0.44, 0.36, 0.30, 0.25, 0.22, 0.19, 0.17, 0.15, 0.14, 0.12, 0.11,
            0.10,
        ];
        // 2. With 4-child branching lift (`+28%` expected tokens past `k = 7`),
        //    1-byte `Int8` KV widens cleanly to `W = 16` (`15` drafted nodes) even
        //    without wide suffix lookup, while 2-byte `Bf16` KV at deep context or
        //    weak marginal tails narrow cleanly back to `W <= 8` (`<= 7` nodes).
        for kv_tokens in [1_024usize, 65_536] {
            let wide_i8 = InklingSpeculator::select_single_lane_stochastic_nodes_for_drafter(
                &est_15,
                15,
                1,
                kv_tokens,
                7,
                0,
                KvFormat::Int8,
            );
            assert_eq!(
                wide_i8, 15,
                "Int8 KV 4-child branching tree must widen to 15 nodes (W=16) at kv={kv_tokens}"
            );
        }
        let deep_bf16 = InklingSpeculator::select_single_lane_stochastic_nodes_for_drafter(
            &est_15,
            15,
            1,
            65_536,
            7,
            0,
            KvFormat::Bf16,
        );
        assert!(
            deep_bf16 <= 7,
            "deep-KV Bf16 must narrow back to <= 7 nodes when branching lift does not beat KV cost, got {deep_bf16}"
        );
        let weak_tail_15: Vec<f32> = vec![
            0.78, 0.64, 0.52, 0.44, 0.36, 0.30, 0.25, 0.08, 0.08, 0.07, 0.07, 0.07, 0.06, 0.06,
            0.06,
        ];
        let weak_keep = InklingSpeculator::select_single_lane_stochastic_nodes_for_drafter(
            &weak_tail_15,
            15,
            1,
            65_536,
            7,
            0,
            KvFormat::Int8,
        );
        assert!(
            weak_keep <= 7,
            "weak off-spine tail must stay compact (<= 7 nodes), got {weak_keep}"
        );

        // Online measured KV-pass slope drives widening vs narrowing directly:
        // low per-pass KV slope (`0.025 ms / 1k KV`) widens `est_15` (`+28%` lift)
        // to `15` nodes (`W = 16`), whereas a steep per-pass slope (`0.30 ms / 1k KV`)
        // narrows back to `<= 7`.
        let low_slope_keep = InklingSpeculator::select_single_lane_stochastic_nodes_for_budget(
            &est_15,
            15,
            1,
            96_000,
            7,
            0,
            KvFormat::Int8,
            Some((25.0, 0.025, 8)),
        );
        assert_eq!(
            low_slope_keep, 15,
            "low online KV-pass slope must unlock 15 nodes (W=16), got {low_slope_keep}"
        );
        let high_slope_keep = InklingSpeculator::select_single_lane_stochastic_nodes_for_budget(
            &est_15,
            15,
            1,
            96_000,
            7,
            0,
            KvFormat::Int8,
            Some((25.0, 0.30, 8)),
        );
        assert!(
            high_slope_keep <= 9,
            "high online KV-pass slope must narrow into single BQ=32 tile (<= 9 nodes / W<=10), got {high_slope_keep}"
        );

        // 3. Long high-acceptance suffix lookup chains (`lookup_avail_nodes = 24`) unlock `W = 17..=32`.
        let lookup_24 = vec![0.92f32; 24];
        for kv_fmt in [KvFormat::Int8, KvFormat::Bf16] {
            let wide_keep = InklingSpeculator::select_single_lane_stochastic_nodes_for_drafter(
                &lookup_24, 31, 1, 65_536, 7, 24, kv_fmt,
            );
            assert!(
                wide_keep >= 16,
                "wide suffix lookup must unlock W>=17 even at deep KV ({kv_fmt:?}), got k={wide_keep}"
            );
        }

        // High-entropy tail (`est < 0.06` past depth 5) still stops early without wasting rows.
        let noisy_est: Vec<f32> = vec![0.65, 0.42, 0.28, 0.18, 0.11, 0.05, 0.04, 0.03];
        let noisy_keep =
            InklingSpeculator::select_single_lane_stochastic_nodes(&noisy_est, 15, 1, 1_024);
        assert!(
            noisy_keep <= 5,
            "noisy stochastic tail must stay compact (<= 5 proposals), got {noisy_keep}"
        );

        // 4. Two-lane (`concurrency = 2`) stochastic allocator widens both lanes
        //    to `W = 16` (`15` proposals/lane) on `Int8` KV when 4-child branching
        //    lift (`+44%`) beats the `2x16 / 2x8` cost (including online KV-pass
        //    latency), and narrows cleanly when KV-pass cost exceeds the lift.
        let est_branch_15: Vec<f32> = vec![
            0.76, 0.62, 0.50, 0.42, 0.36, 0.31, 0.28, 0.27, 0.26, 0.25, 0.24, 0.23, 0.22, 0.21,
            0.20,
        ];
        let int8_pair = InklingSpeculator::select_two_lane_stochastic_proposals_for_budget(
            &[est_branch_15.clone(), est_branch_15.clone()],
            &[15, 15],
            1,
            64,
            [96_000, 96_000],
            KvFormat::Int8,
            Some((30.0, 0.03, 16)),
        );
        assert_eq!(
            int8_pair,
            vec![15, 15],
            "concurrency=2 Int8 stochastic lanes with 4-child branching lift must widen to [15, 15]"
        );
        let heavy_kv_pair = InklingSpeculator::select_two_lane_stochastic_proposals_for_budget(
            &[est_branch_15, est_15.clone()],
            &[15, 15],
            1,
            64,
            [96_000, 96_000],
            KvFormat::Int8,
            Some((30.0, 0.30, 16)),
        );
        assert!(
            heavy_kv_pair[0] <= 7 && heavy_kv_pair[1] <= 7,
            "concurrency=2 lanes under steep KV-pass cost must narrow to <= 7/lane, got {heavy_kv_pair:?}"
        );

        let non_lookup_pair = InklingSpeculator::select_two_lane_stochastic_proposals_for_kv(
            &[est_15.clone(), est_15.clone()],
            &[7, 7],
            1,
            32,
            65_536,
            KvFormat::Bf16,
        );
        assert_eq!(non_lookup_pair, vec![7, 7]);
        assert!(2 + non_lookup_pair[0] + non_lookup_pair[1] <= 16);

        let lookup_31 = vec![0.92f32; 31];
        let mixed_lookup_pair = InklingSpeculator::select_two_lane_stochastic_proposals_for_kv(
            &[lookup_31, est_15],
            &[31, 7],
            1,
            256,
            65_536,
            KvFormat::Bf16,
        );
        assert!(
            mixed_lookup_pair[0] >= 20 && mixed_lookup_pair[0] <= 31,
            "wide-lookup lane at concurrency=2 must expand into 20..=31 proposals, got {mixed_lookup_pair:?}"
        );
        assert!(
            mixed_lookup_pair[1] <= 7,
            "non-lookup sibling lane must remain <= 7 proposals, got {mixed_lookup_pair:?}"
        );
    }

    #[test]
    fn choose_1sync_single_and_multi_lane_prices_lookup_gain_and_asymmetric_c2_yield() {
        use super::{InklingSpeculator, LookupChainHint};
        use dflash2::selector::{LookupAcceptance, LookupObservation};
        use dflash2::LookupAgreement;
        use metal::kv_pool::KvFormat;

        let mut acc = LookupAcceptance::new();
        // Record rejected 3-token coincidences in prose alongside accepted 16-token repeats.
        for _ in 0..12 {
            acc.observe(LookupObservation {
                is_stochastic: false,
                match_tokens: 3,
                depth: 0,
                agreement: LookupAgreement::Unknown,
                accepted: false,
            });
            for d in 0..12 {
                acc.observe(LookupObservation {
                    is_stochastic: false,
                    match_tokens: 16,
                    depth: d,
                    agreement: LookupAgreement::Unknown,
                    accepted: true,
                });
            }
        }

        // 1. Short 3-token coincidence (`match_tokens = 3`) prices naturally within the single
        //    `BQ = 32` tile (`W <= 10`, `max_nodes = 3..=9`) on cold prior and drops to the
        //    `W = 8` (`7` nodes) floor after prose rejections — never jumping to `W = 16`.
        let cold = LookupAcceptance::new();
        let (cold_short_nodes, cold_short_floor) =
            InklingSpeculator::choose_1sync_single_lane_for_budget(
                None,
                &cold,
                true,
                0.55,
                Some((22.0, 0.04, 8)),
                None,
                15,
                None,
                16_384,
                KvFormat::Int8,
                Some(LookupChainHint {
                    match_tokens: 3,
                    avail_len: 15,
                    is_stochastic: false,
                }),
                Some(0.45),
            );
        assert!(
            (3..=9).contains(&cold_short_nodes),
            "cold 3-token lookup coincidence must stay within single BQ=32 tile (3..=9 nodes), got {cold_short_nodes}"
        );
        assert!(cold_short_floor > 0.0);

        let (rej_short_nodes, _) = InklingSpeculator::choose_1sync_single_lane_for_budget(
            None,
            &acc,
            true,
            0.55,
            Some((22.0, 0.04, 8)),
            None,
            15,
            None,
            16_384,
            KvFormat::Int8,
            Some(LookupChainHint {
                match_tokens: 3,
                avail_len: 15,
                is_stochastic: false,
            }),
            Some(0.50),
        );
        assert_eq!(
            rej_short_nodes, 7,
            "learned rejected 3-token lookup must stay at the W=8 r8/b8 tile floor (7 nodes), got {rej_short_nodes}"
        );

        // 2. Genuine high-acceptance lookup chain (`match_tokens = 16`) widens to W = 16 (`15` nodes)
        //    at normal KV, and yields to 2-sync W = 17..32 ONLY when W > 16 strictly beats W = 16.
        let long_hint = LookupChainHint {
            match_tokens: 16,
            avail_len: 28,
            is_stochastic: false,
        };
        let (long_nodes, _) = InklingSpeculator::choose_1sync_single_lane_for_budget(
            None,
            &acc,
            true,
            0.55,
            Some((22.0, 0.04, 8)),
            None,
            15,
            None,
            8_192,
            KvFormat::Int8,
            Some(long_hint),
            Some(0.45),
        );
        assert_eq!(long_nodes, 15);
        assert!(
            InklingSpeculator::should_yield_1sync_to_wide_2sync_for_budget(
                &acc,
                long_hint,
                31,
                8_192,
                KvFormat::Int8,
                Some((22.0, 0.04, 8)),
                None,
                0.45,
                true,
            ),
            "verified 16-token repeat at 8K Int8 KV must unlock 2-sync W=17..32"
        );
        assert!(
            !InklingSpeculator::should_yield_1sync_to_wide_2sync_for_budget(
                &cold,
                LookupChainHint {
                    match_tokens: 3,
                    avail_len: 28,
                    is_stochastic: false,
                },
                31,
                8_192,
                KvFormat::Int8,
                Some((22.0, 0.04, 8)),
                None,
                0.45,
                true,
            ),
            "3-token coincidence must never yield 1-sync to 2-sync W>16"
        );

        // 3. Dynamic c = 2 cross-lane allocation: both lanes preserve the `W = 8` (`r8`/`b8`)
        //    hardware tile floor, while a verbatim lookup lane widens to `W = 16` without
        //    bloating its peer beyond `W = 8`.
        let (c2_asym, c2_floors) = InklingSpeculator::choose_1sync_multi_lane_for_budget(
            None,
            &acc,
            true,
            0.60,
            Some((28.0, 0.02, 16)),
            None,
            7,
            2,
            &[15, 15],
            &[None, None],
            &[4_096, 4_096],
            KvFormat::Int8,
            &[None, None],
            Some(&[0.92, 0.62]),
        );
        let w_asym = [1 + c2_asym[0], 1 + c2_asym[1]];
        assert!(
            w_asym[0] >= w_asym[1] && w_asym[1] == 8,
            "c=2 low-yield peer must stay at the W=8 r8/b8 tile floor, got widths {w_asym:?} (nodes {c2_asym:?})"
        );
        assert!(c2_floors[0] >= c2_floors[1] && c2_floors[1] > 0.0);

        let (c2_lookup_asym, _) = InklingSpeculator::choose_1sync_multi_lane_for_budget(
            None,
            &acc,
            true,
            0.60,
            Some((28.0, 0.03, 16)),
            None,
            7,
            2,
            &[15, 15],
            &[None, None],
            &[16_384, 16_384],
            KvFormat::Int8,
            &[Some(long_hint), None],
            Some(&[0.85, 0.50]),
        );
        assert!(
            c2_lookup_asym[0] == 15 && c2_lookup_asym[1] == 7,
            "c=2 lookup lane must widen to 15 nodes (W=16) while peer stays at 7 nodes (W=8), got {c2_lookup_asym:?}"
        );

        // Explicit max_proposals disables dynamic pruning (`floor == 0.0`).
        let (exp_nodes, exp_floors) = InklingSpeculator::choose_1sync_multi_lane_for_budget(
            Some(6),
            &acc,
            true,
            0.60,
            None,
            None,
            7,
            2,
            &[15, 15],
            &[None, None],
            &[4_096, 4_096],
            KvFormat::Int8,
            &[None, None],
            None,
        );
        assert_eq!(exp_nodes, vec![6, 6]);
        assert_eq!(exp_floors, vec![0.0, 0.0]);
    }

    #[test]
    fn measured_step_costs_interpolates_and_prices_wide_lookup_at_deep_kv() {
        use super::{InklingSpeculator, LookupChainHint, MeasuredStepCosts};
        use dflash2::selector::{LookupAcceptance, LookupObservation};
        use dflash2::LookupAgreement;
        use metal::kv_pool::KvFormat;

        let mc = MeasuredStepCosts {
            w4_ms: 22.0,
            w8_ms: 25.6,
            w10_ms: 28.5,
            w16_ms: 31.5,
            pair_w8_ms: 30.0,
            pair_w10_ms: 32.5,
            pair_w16_ms: 38.0,
            drafter_1_ms: 2.2,
            drafter_2_ms: 2.6,
            gqa_ratio: 3,
            kv_ms_per_1k_bq32: 0.035,
            kv_ms_per_1k_bq64: 0.045,
        };
        assert!((mc.base_ms(4) - 22.0).abs() < 1e-6);
        assert!((mc.base_ms(8) - 25.6).abs() < 1e-6);
        assert!((mc.base_ms(9) - 27.05).abs() < 1e-6);
        assert!((mc.base_ms(10) - 28.5).abs() < 1e-6);
        assert!((mc.base_ms(13) - 30.0).abs() < 1e-6);
        assert!((mc.base_ms(16) - 31.5).abs() < 1e-6);
        assert!((mc.base_ms(22) - 34.5).abs() < 1e-6);
        assert!((mc.pair_base_ms(16) - 30.0).abs() < 1e-6);
        assert!((mc.pair_base_ms(20) - 32.5).abs() < 1e-6);
        assert!((mc.pair_base_ms(32) - 38.0).abs() < 1e-6);

        let mut acc = LookupAcceptance::new();
        for _ in 0..12 {
            for d in 0..16 {
                acc.observe(LookupObservation {
                    is_stochastic: false,
                    match_tokens: 16,
                    depth: d,
                    agreement: LookupAgreement::Unknown,
                    accepted: true,
                });
            }
        }

        // Steep W=8->10 step jump (+2.9 ms) keeps normal p=0.75 at the W=8 (`7` nodes) tile floor.
        let (normal_nodes, _) = InklingSpeculator::choose_1sync_single_lane_for_budget(
            None,
            &acc,
            true,
            0.75,
            Some((25.6, 0.035, 8)),
            Some(mc),
            15,
            None,
            100_000,
            KvFormat::Int8,
            None,
            Some(0.75),
        );
        assert_eq!(
            normal_nodes, 7,
            "steep W=8->10 jump under measured costs must stay at W=8 (7 nodes), got {normal_nodes}"
        );

        // Shallow W=8->10 step (+1.6 ms, matching Apple10 M5 Max) unlocks W=10 (`9` nodes)
        // inside BQ=32 while rejecting unrewarded W=11..16 BQ=64 blowup without suffix lookup.
        let mc_m5 = MeasuredStepCosts {
            w4_ms: 19.5,
            w8_ms: 22.1,
            w10_ms: 23.7,
            w16_ms: 26.5,
            pair_w8_ms: 27.3,
            pair_w10_ms: 29.6,
            pair_w16_ms: 34.8,
            drafter_1_ms: 2.2,
            drafter_2_ms: 2.6,
            gqa_ratio: 3,
            kv_ms_per_1k_bq32: 0.035,
            kv_ms_per_1k_bq64: 0.045,
        };
        // Low acceptance (`p = 0.62`) keeps the `W = 8` (`7` nodes) tile floor, while
        // normal-to-high acceptance (`p = 0.76`) with shallow `W = 8->10` cost unlocks `W = 10`
        // (`9` nodes) inside `BQ = 32` without blowing up to `W = 16`.
        let (m5_c1_low_nodes, _) = InklingSpeculator::choose_1sync_single_lane_for_budget(
            None,
            &acc,
            true,
            0.62,
            None,
            Some(mc_m5),
            15,
            None,
            80_000,
            KvFormat::Int8,
            None,
            Some(0.62),
        );
        assert_eq!(
            m5_c1_low_nodes, 7,
            "low p=0.62 must stay at W=8 (7 nodes) tile floor, got {m5_c1_low_nodes}"
        );
        let (m5_c1_nodes, _) = InklingSpeculator::choose_1sync_single_lane_for_budget(
            None,
            &acc,
            true,
            0.76,
            None,
            Some(mc_m5),
            15,
            None,
            80_000,
            KvFormat::Int8,
            None,
            Some(0.76),
        );
        assert_eq!(
            m5_c1_nodes, 9,
            "moderate p=0.76 with shallow W=8->10 cost must unlock W=10 (9 nodes) inside BQ=32, got {m5_c1_nodes}"
        );
        let (m5_c2_nodes, _) = InklingSpeculator::choose_1sync_multi_lane_for_budget(
            None,
            &acc,
            true,
            0.76,
            None,
            Some(mc_m5),
            15,
            2,
            &[15, 15],
            &[None, None],
            &[80_000, 80_000],
            KvFormat::Int8,
            &[None, None],
            Some(&[0.76, 0.76]),
        );
        assert_eq!(
            m5_c2_nodes,
            vec![9, 9],
            "c=2 high-confidence non-lookup at 80K KV must pick (W=10, W=10) inside BQ=32 instead of blowing up to W=16, got {m5_c2_nodes:?}"
        );

        // Verified 16-token suffix lookup at 100K KV widens cleanly to W=16 (`15` nodes)
        // even after pricing the measured BQ=64 KV scan slope.
        let long_hint = LookupChainHint {
            match_tokens: 16,
            avail_len: 28,
            is_stochastic: false,
        };
        let (lookup_nodes, _) = InklingSpeculator::choose_1sync_single_lane_for_budget(
            None,
            &acc,
            true,
            0.60,
            Some((25.6, 0.035, 8)),
            Some(mc),
            15,
            None,
            100_000,
            KvFormat::Int8,
            Some(long_hint),
            Some(0.60),
        );
        assert_eq!(
            lookup_nodes, 15,
            "verified 16-token lookup at 100K KV must widen to W=16 (15 nodes), got {lookup_nodes}"
        );
    }

    #[test]
    fn sampled_calibration_feedback_loop_adapts_stochastic_tree_estimates() {
        use dflash2::selector::{
            best_first_scored_tree_with_lookup, AcceptanceCalibration, CalibrationTracker,
        };
        use dflash2::DraftSampleConfig;

        let slots = 4usize;
        let top_k = 4usize;
        let mut cand = Vec::with_capacity(slots * top_k);
        for s in 0..slots {
            for k in 0..top_k {
                cand.push((100 + s * 10 + k) as u32);
            }
        }
        let mut scores = vec![0.0f32; slots * top_k * top_k];
        for s in 0..slots {
            for p in 0..top_k {
                let base = (s * top_k + p) * top_k;
                scores[base] = 2.0;
                scores[base + 1] = 1.6;
                scores[base + 2] = 1.2;
                scores[base + 3] = 0.8;
            }
        }

        let greedy_cal = super::INKLING_PRIOR_CALIBRATION;
        let mut tracker = CalibrationTracker::new();
        let initial_sampled = tracker.sampled_calibration();
        assert_eq!(initial_sampled, AcceptanceCalibration::sampled_default());

        let cfg = DraftSampleConfig {
            temperature: 0.6,
            top_k: 0,
            top_p: 0.95,
            min_p: 0.0,
            seed: 42,
            step_base: 0,
        };

        let scored_before = best_first_scored_tree_with_lookup(
            1, &cand, &scores, slots, top_k, 15, greedy_cal, None,
        )
        .with_sampled_calibration(initial_sampled);
        assert_eq!(scored_before.sampled_calibration(), initial_sampled);
        let est_before = scored_before.stochastic_node_estimates(cfg, 15);
        assert!(
            est_before.len() >= 8,
            "4-child stochastic tree must expand past 7 nodes when capped at 15, got {}",
            est_before.len()
        );
        let sampled_tree = scored_before.to_stochastic_tree(12, cfg);

        // Simulate 16 verification cycles where every drafted child of the root
        // is rejected (target selects an off-tree token), driving the sampled
        // calibration downward without mutating greedy calibration.
        let mut target_next = vec![999_999u32; sampled_tree.width()];
        let accepted_rows = vec![0usize];
        let reject_labels = sampled_tree.collect_labels(&accepted_rows, &target_next);
        assert!(
            !reject_labels.is_empty(),
            "sampled tree must emit calibration labels for root children"
        );
        for _ in 0..16 {
            tracker.observe_sampled_cycle(&reject_labels);
        }
        let lowered_sampled = tracker.sampled_calibration();
        assert!(
            lowered_sampled.intercepts[0] < initial_sampled.intercepts[0],
            "repeated rejections must lower sampled pos=0 intercept ({} vs {})",
            lowered_sampled.intercepts[0],
            initial_sampled.intercepts[0]
        );
        assert_eq!(
            tracker.calibration(),
            AcceptanceCalibration::default(),
            "sampled observations must never mutate greedy calibration"
        );

        let scored_after = best_first_scored_tree_with_lookup(
            1, &cand, &scores, slots, top_k, 15, greedy_cal, None,
        )
        .with_sampled_calibration(lowered_sampled);
        let est_after = scored_after.stochastic_node_estimates(cfg, 15);
        assert!(
            est_after[0] < est_before[0],
            "lowered sampled calibration must reduce stochastic node estimates ({} < {})",
            est_after[0],
            est_before[0]
        );

        // Conversely, consistent acceptances on the first child lift sampled calibration.
        let mut high_tracker = CalibrationTracker::new();
        let first_child_row = sampled_tree.nodes[0].children[0].child_row;
        target_next[0] = sampled_tree.tree.tokens[first_child_row];
        let accept_labels = sampled_tree.collect_labels(&accepted_rows, &target_next);
        for _ in 0..16 {
            high_tracker.observe_sampled_cycle(&accept_labels);
        }
        assert!(
            high_tracker.sampled_calibration().intercepts[0] > lowered_sampled.intercepts[0],
            "accepted children must calibrate higher than rejected children"
        );
    }

    #[test]
    fn srpt_prefill_overtaking_is_bounded_by_max_overtakes() {
        use super::{select_srpt_prefill_slot, SrptPrefillCandidate, MAX_PREFILL_OVERTAKES};

        assert_eq!(MAX_PREFILL_OVERTAKES, 3);

        // Long prefill arrives first (order=1) and runs for several chunks before a
        // short prompt arrives (order=2): short must overtake long immediately.
        let mut long_overtaken = 0u32;
        for overtake_round in 0..MAX_PREFILL_OVERTAKES {
            let short_order = 2 + u64::from(overtake_round);
            let candidates = [
                SrptPrefillCandidate {
                    slot_index: 0,
                    remaining_prefill_tokens: 90_000,
                    submission_order: 1,
                    overtaken: long_overtaken,
                    is_visual_leader: false,
                },
                SrptPrefillCandidate {
                    slot_index: 1,
                    remaining_prefill_tokens: 480,
                    submission_order: short_order,
                    overtaken: 0,
                    is_visual_leader: false,
                },
            ];
            let picked = select_srpt_prefill_slot(&candidates, MAX_PREFILL_OVERTAKES);
            assert_eq!(
                picked,
                Some(1),
                "short prompt must overtake long prompt on overtake {overtake_round}"
            );
            long_overtaken += 1;
        }

        // Once long has been overtaken `MAX_PREFILL_OVERTAKES` (3) times in a row,
        // it becomes overdue and beats the next short arrival so it never starves.
        let overdue_candidates = [
            SrptPrefillCandidate {
                slot_index: 0,
                remaining_prefill_tokens: 90_000,
                submission_order: 1,
                overtaken: long_overtaken,
                is_visual_leader: false,
            },
            SrptPrefillCandidate {
                slot_index: 1,
                remaining_prefill_tokens: 128,
                submission_order: 5,
                overtaken: 0,
                is_visual_leader: false,
            },
        ];
        assert_eq!(
            select_srpt_prefill_slot(&overdue_candidates, MAX_PREFILL_OVERTAKES),
            Some(0),
            "overdue long prefill must preempt short arrival at max_overtakes"
        );

        // Two overdue tasks break ties by oldest `submission_order`.
        let dual_overdue = [
            SrptPrefillCandidate {
                slot_index: 0,
                remaining_prefill_tokens: 4_096,
                submission_order: 10,
                overtaken: MAX_PREFILL_OVERTAKES,
                is_visual_leader: false,
            },
            SrptPrefillCandidate {
                slot_index: 1,
                remaining_prefill_tokens: 60_000,
                submission_order: 3,
                overtaken: MAX_PREFILL_OVERTAKES,
                is_visual_leader: false,
            },
        ];
        assert_eq!(
            select_srpt_prefill_slot(&dual_overdue, MAX_PREFILL_OVERTAKES),
            Some(1),
            "oldest overdue prefill must lead"
        );

        // Visual checkpoint leaders blocking same-image peers still lead first.
        let visual_candidates = [
            SrptPrefillCandidate {
                slot_index: 0,
                remaining_prefill_tokens: 128,
                submission_order: 1,
                overtaken: MAX_PREFILL_OVERTAKES,
                is_visual_leader: false,
            },
            SrptPrefillCandidate {
                slot_index: 1,
                remaining_prefill_tokens: 2_048,
                submission_order: 2,
                overtaken: 0,
                is_visual_leader: true,
            },
        ];
        assert_eq!(
            select_srpt_prefill_slot(&visual_candidates, MAX_PREFILL_OVERTAKES),
            Some(1),
            "visual checkpoint leader must run ahead of peers"
        );
    }

    #[test]
    fn rendered_prompt_token_cache_and_penalty_free_sampler_params_match_invariants() {
        use super::{
            to_sampler_params, RenderedPromptTokenCache, SamplingParams, Tokenizer,
            SUFFIX_REPETITION_ALL,
        };
        // 1. Penalty-free `to_sampler_params` sets `suffix_repetition_length = 0` so 100K-token
        //    prompts skip O(N) CPU history ingestion & 800 KB per-step sync clones, while
        //    active penalties preserve `WHOLE_REQUEST` / explicit windows.
        let mut base = SamplingParams {
            temperature: 0.6,
            top_k: 0,
            top_p: 0.95,
            min_p: 0.0,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            suffix_repetition_length: SUFFIX_REPETITION_ALL,
        };
        let sp_clean = to_sampler_params(base);
        if !cfg!(feature = "acceptance") {
            assert_eq!(sp_clean.suffix_repetition_length, 0);
        }
        base.presence_penalty = 0.2;
        let sp_pen = to_sampler_params(base);
        assert_eq!(sp_pen.suffix_repetition_length, sampling::WHOLE_REQUEST);

        // 2. Incremental `<|end_message|>` tokenization matches full `Tokenizer::encode` bit-for-bit
        //    across multi-turn continuations, tool JSON payloads, and concurrent branches.
        let tok_json = serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [
                {"id": 200005, "content": "<|message_system|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 200006, "content": "<|message_user|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 200007, "content": "<|message_model|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 200008, "content": "<|end_message|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 200009, "content": "<|content_text|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 200010, "content": "<|content_thinking|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
            ],
            "normalizer": null,
            "pre_tokenizer": {"type": "Split", "pattern": {"Regex": "\\S+|\\s+"}},
            "post_processor": null,
            "decoder": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true},
            "model": {
                "type": "BPE",
                "dropout": null,
                "unk_token": null,
                "continuing_subword_prefix": null,
                "end_of_word_suffix": null,
                "fuse_unk": false,
                "byte_fallback": false,
                "vocab": {
                    "G": 0, "e": 1, "n": 2, "i": 3, "Ġ": 4, "a": 5, "b": 6, "c": 7,
                    "1": 8, "2": 9, "+": 10, "=": 11, "?": 12, "Ċ": 13, ":": 14,
                    "Ge": 15, "ni": 16, "Geni": 17, "Genie": 18, "Ġa": 19, "bc": 20
                },
                "merges": [
                    ["G", "e"], ["n", "i"], ["Ge", "ni"], ["Geni", "e"], ["Ġ", "a"], ["b", "c"]
                ]
            }
        });
        let tokenizer =
            Tokenizer::from_json(&tok_json.to_string()).expect("synthetic BPE tokenizer");
        let end_id = tokenizer.id_of(inkling2::chat::TOK_END_MESSAGE);
        assert_eq!(end_id, Some(200008));

        let mut cache = RenderedPromptTokenCache::new(4);
        let turn1 = "<|message_system|><|content_text|>Genie\n1+2=?<|end_message|><|message_user|><|content_text|> abc<|end_message|>";
        let turn2_a = format!(
            "{turn1}<|message_model|><|content_thinking|>Genie\n<|end_message|><|message_user|><|content_text|>1+2=2?<|end_message|>"
        );
        let turn2_b = format!(
            "{turn1}<|message_model|><|content_text|> abc\nGenie<|end_message|><|message_user|><|content_text|>Genie?<|end_message|>"
        );
        let turn3_a = format!(
            "{turn2_a}<|message_model|><|content_text|>Genie abc<|end_message|><|message_user|><|content_text|>?=?<|end_message|>"
        );

        for prompt in [
            turn1,
            turn2_a.as_str(),
            turn2_a.as_str(),
            turn2_b.as_str(),
            turn3_a.as_str(),
        ] {
            let got = cache.encode_rendered(&tokenizer, end_id, prompt).unwrap();
            let want = tokenizer.encode(prompt).unwrap();
            assert_eq!(got, want, "incremental cache diverged for {prompt:?}");
        }
    }

    #[derive(Debug)]
    struct SyntheticInklingPage {
        len_bytes: usize,
    }

    impl super::PageBacking for SyntheticInklingPage {
        fn len(&self) -> usize {
            self.len_bytes
        }

        fn as_bytes(&self) -> &[u8] {
            &[]
        }

        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    #[test]
    fn inkling_prefix_cache_warn_evicts_checkpoints_first_caps_at_1gib_and_keeps_resume_point() {
        use super::{
            Arc, CacheGatedDelta, CacheSnapshot, InklingPrefixCache, InklingPrefixEntryKind, Page,
            PageRef, PrefixCacheConfig,
        };
        use crate::memory_guard::WARN_MAX_SHED_BYTES;

        let cfg = PrefixCacheConfig {
            page_size: 16,
            gdn_chunk: 16,
            hot_bytes: 8 * 1024 * 1024 * 1024,
            ttl_ms: 600_000,
            salt: "test".to_string(),
            cold_dir: None,
            cold_disk_quota: None,
            admission_total_bytes: 16 * 1024 * 1024 * 1024,
            admission_session_bytes: 8 * 1024 * 1024 * 1024,
        };
        let mut cache = InklingPrefixCache::new(&cfg);
        let ns = cache.namespace(false);
        let mib = 1024 * 1024usize;

        let insert_synthetic = |cache: &mut InklingPrefixCache,
                                id_base: u64,
                                tokens: &[u32],
                                page_bytes: usize,
                                snap_bytes: usize,
                                now_ms: u64,
                                kind: InklingPrefixEntryKind| {
            let pages: Vec<PageRef> = (0..(tokens.len() / 16))
                .map(|p| {
                    Page::from_backing(
                        id_base + p as u64,
                        Arc::new(SyntheticInklingPage {
                            len_bytes: page_bytes,
                        }),
                    )
                })
                .collect();
            let snap = CacheSnapshot::complete(
                tokens.len(),
                CacheGatedDelta {
                    convolution: vec![1u8; snap_bytes / 2],
                    recurrent: vec![2u8; snap_bytes - snap_bytes / 2],
                },
            );
            cache
                .inner
                .insert(&ns, tokens, &pages, Some(snap))
                .expect("insert synthetic inkling entry");
            drop(cache.inner.match_prefix(&ns, tokens, now_ms));
            cache.record_tracked_entry(false, tokens, now_ms, kind);
        };

        // 1. Seed 10 large ordinary branches (`600 MiB` each = `6 GiB` total) plus one
        //    disposable checkpoint leaf (`200 MiB`): first `Warn` tick must shed the
        //    disposable checkpoint first and never exceed `WARN_MAX_SHED_BYTES` (`1 GiB`).
        for i in 0..10u32 {
            let toks: Vec<u32> = ((i + 1) * 100..(i + 1) * 100 + 16).collect();
            insert_synthetic(
                &mut cache,
                u64::from(i) * 10 + 1,
                &toks,
                600 * mib,
                4096,
                u64::from(i + 1),
                InklingPrefixEntryKind::Ordinary,
            );
        }
        let ckpt_toks: Vec<u32> = (9_000..9_016).collect();
        insert_synthetic(
            &mut cache,
            900,
            &ckpt_toks,
            200 * mib,
            4096,
            50,
            InklingPrefixEntryKind::Checkpoint,
        );
        let newest_ordinary: Vec<u32> = (1_000..1_016).collect();
        assert_eq!(
            cache.resume_point_tokens(),
            Some(newest_ordinary.as_slice())
        );

        let rep1 = cache.evict_warn_bytes(WARN_MAX_SHED_BYTES);
        assert!(
            rep1.evicted_bytes <= WARN_MAX_SHED_BYTES,
            "InklingPrefixCache Warn shed {} bytes (> 1 GiB)",
            rep1.evicted_bytes
        );
        assert_eq!(cache.inner.match_depth_hint(&ns, &ckpt_toks), 0);
        assert_eq!(cache.inner.match_depth_hint(&ns, &newest_ordinary), 16);

        // Drain all older branches via repeated `Warn` ticks; `newest_ordinary`
        // (`keepResumePoint`) must survive every `Warn` trim and only clear on `1.0`.
        for _ in 0..12 {
            let r = cache.evict_warn_bytes(WARN_MAX_SHED_BYTES);
            assert!(r.evicted_bytes <= WARN_MAX_SHED_BYTES);
        }
        assert_eq!(cache.inner.match_depth_hint(&ns, &newest_ordinary), 16);
        assert_eq!(
            cache.resume_point_tokens(),
            Some(newest_ordinary.as_slice())
        );

        cache.evict_fraction(1.0);
        assert_eq!(cache.stats().live_bytes, 0);
    }

    #[test]
    fn inkling_prefix_cache_retains_two_distinct_branches_and_reclaims_superseded_ancestors() {
        use super::{
            Arc, CacheGatedDelta, CacheSnapshot, InklingPageBacking, InklingPrefixCache,
            InklingPrefixEntryKind, Page, PageRef, PrefixCacheConfig,
        };
        use crate::memory_guard::WARN_MAX_SHED_BYTES;
        use metal::kv_pool::{KvFormat, KvPagePool, KvPoolLayout};

        let cfg = PrefixCacheConfig {
            page_size: 16,
            gdn_chunk: 16,
            hot_bytes: 8 * 1024 * 1024 * 1024,
            ttl_ms: 600_000,
            salt: "multi-branch-test".to_string(),
            cold_dir: None,
            cold_disk_quota: None,
            admission_total_bytes: 16 * 1024 * 1024 * 1024,
            admission_session_bytes: 8 * 1024 * 1024 * 1024,
        };
        // Protect `concurrency = 2` distinct conversation branches with a 32-token
        // (2-page) sliding window.
        let mut cache = InklingPrefixCache::new(&cfg)
            .with_model_facts(
                32,
                KvFormat::Int8,
                "inkling2/test".to_string(),
                "weights".to_string(),
            )
            .with_max_protected_branches(2);
        let ns = cache.namespace(false);
        let mib = 1024 * 1024usize;

        let insert_synthetic = |cache: &mut InklingPrefixCache,
                                id_base: u64,
                                tokens: &[u32],
                                page_bytes: usize,
                                snap_bytes: usize,
                                now_ms: u64,
                                kind: InklingPrefixEntryKind| {
            let pages: Vec<PageRef> = (0..(tokens.len() / 16))
                .map(|p| {
                    Page::from_backing(
                        id_base + p as u64,
                        Arc::new(SyntheticInklingPage {
                            len_bytes: page_bytes,
                        }),
                    )
                })
                .collect();
            let snap = CacheSnapshot::complete(
                tokens.len(),
                CacheGatedDelta {
                    convolution: vec![1u8; snap_bytes / 2],
                    recurrent: vec![2u8; snap_bytes - snap_bytes / 2],
                },
            );
            cache
                .inner
                .insert(&ns, tokens, &pages, Some(snap))
                .expect("insert synthetic branch entry");
            drop(cache.inner.match_prefix(&ns, tokens, now_ms));
            cache.record_tracked_entry(false, tokens, now_ms, kind);
        };

        // Branch A (older conversation resume point) + Branch B (active multi-turn
        // conversation with intermediate checkpoints + superseded turns) + Branch C
        // (stale third branch) + standalone disposable checkpoint.
        let branch_a: Vec<u32> = (10_000..10_064).collect();
        let branch_c: Vec<u32> = (30_000..30_064).collect();
        let branch_b_full: Vec<u32> = (20_000..20_096).collect();
        let disposable_ckpt: Vec<u32> = (40_000..40_016).collect();

        insert_synthetic(
            &mut cache,
            100,
            &branch_c,
            150 * mib,
            4096,
            1,
            InklingPrefixEntryKind::Ordinary,
        );
        insert_synthetic(
            &mut cache,
            200,
            &branch_a,
            150 * mib,
            4096,
            10,
            InklingPrefixEntryKind::Ordinary,
        );
        // Simulate Branch B advancing through intermediate checkpoint and multiple turns.
        insert_synthetic(
            &mut cache,
            300,
            &branch_b_full[..32],
            150 * mib,
            16 * mib,
            20,
            InklingPrefixEntryKind::Checkpoint,
        );
        insert_synthetic(
            &mut cache,
            300,
            &branch_b_full[..64],
            150 * mib,
            16 * mib,
            30,
            InklingPrefixEntryKind::Ordinary,
        );
        insert_synthetic(
            &mut cache,
            300,
            &branch_b_full[..96],
            150 * mib,
            4096,
            40,
            InklingPrefixEntryKind::Ordinary,
        );
        insert_synthetic(
            &mut cache,
            400,
            &disposable_ckpt,
            200 * mib,
            4096,
            50,
            InklingPrefixEntryKind::Checkpoint,
        );

        let protected = cache.protected_resume_point_tokens();
        assert_eq!(protected.len(), 2);
        assert!(protected.contains(&branch_a.as_slice()));
        assert!(protected.contains(&branch_b_full.as_slice()));

        // Repeated Warn trims must shed the standalone disposable checkpoint, Branch B's
        // intermediate checkpoints / superseded turns, and stale Branch C — while keeping
        // BOTH Branch A and Branch B's resume points hot in RAM.
        for _ in 0..8 {
            let r = cache.evict_warn_bytes(WARN_MAX_SHED_BYTES);
            assert!(r.evicted_bytes <= WARN_MAX_SHED_BYTES);
        }
        assert_eq!(cache.inner.match_depth_hint(&ns, &disposable_ckpt), 0);
        assert_eq!(cache.inner.match_depth_hint(&ns, &branch_c), 0);
        assert_eq!(
            cache.inner.match_depth_hint(&ns, &branch_a),
            branch_a.len(),
            "Branch A resume point must stay hot across Warn eviction"
        );
        assert_eq!(
            cache.inner.match_depth_hint(&ns, &branch_b_full),
            branch_b_full.len(),
            "Branch B resume point must stay hot across Warn eviction"
        );

        // Now verify real `KvPagePool` local-page reclamation: when Branch B accumulates
        // superseded multi-turn local SWA pages that exhaust `local_pool`,
        // `reclaim_for_pool_headroom` strips Branch B's expired ancestor local pages
        // WITHOUT evicting Branch A!
        let Ok(device) = metal::nn::Device::open(&[]) else {
            return;
        };
        let global_layout = KvPoolLayout::new(KvFormat::Int8, 1, 16, 2, 16).unwrap();
        let local_layout = KvPoolLayout::new(KvFormat::Int8, 1, 16, 2, 16).unwrap();
        let global_pool = Arc::new(KvPagePool::new(&device, global_layout, 32).unwrap());
        let local_pool = Arc::new(KvPagePool::new(&device, local_layout, 12).unwrap());

        let mut pool_cache = InklingPrefixCache::new(&cfg)
            .with_model_facts(
                32,
                KvFormat::Int8,
                "inkling2/pool-test".to_string(),
                "weights".to_string(),
            )
            .with_max_protected_branches(2);
        let pns = pool_cache.namespace(false);
        let make_snap = |depth: usize| {
            CacheSnapshot::complete(
                depth,
                CacheGatedDelta {
                    convolution: vec![1u8; 64],
                    recurrent: vec![0u8; 16],
                },
            )
        };

        // Branch A (4 pages = 64 tokens, 2 local pages at tail [2..4)).
        let a_toks: Vec<u32> = (1_000..1_064).collect();
        let a_pages: Vec<PageRef> = (0..4)
            .map(|p| {
                let gp = Arc::new(global_pool.allocate().unwrap());
                let lp = (p >= 2).then(|| Arc::new(local_pool.allocate().unwrap()));
                let pid = pool_cache.next_page_id;
                pool_cache.next_page_id += 1;
                Page::from_backing(pid, Arc::new(InklingPageBacking::new(Some(gp), lp)))
            })
            .collect();
        pool_cache
            .inner
            .insert(&pns, &a_toks, &a_pages, Some(make_snap(64)))
            .unwrap();
        drop(pool_cache.inner.match_prefix(&pns, &a_toks, 1));
        pool_cache.record_tracked_entry(false, &a_toks, 1, InklingPrefixEntryKind::Ordinary);
        drop(a_pages);

        // Branch B advances across 4 turns (32 -> 64 -> 96 -> 128 tokens), attaching 2
        // local pages per turn (8 local pages total + 2 from Branch A = 10/12 used!).
        let b_full: Vec<u32> = (2_000..2_128).collect();
        let mut b_pages: Vec<PageRef> = Vec::new();
        for turn in 1..=4usize {
            let depth = turn * 32;
            for _ in 0..2 {
                let gp = Arc::new(global_pool.allocate().unwrap());
                let lp = Some(Arc::new(local_pool.allocate().unwrap()));
                let pid = pool_cache.next_page_id;
                pool_cache.next_page_id += 1;
                b_pages.push(Page::from_backing(
                    pid,
                    Arc::new(InklingPageBacking::new(Some(gp), lp)),
                ));
            }
            pool_cache
                .inner
                .insert(&pns, &b_full[..depth], &b_pages, Some(make_snap(depth)))
                .unwrap();
            drop(
                pool_cache
                    .inner
                    .match_prefix(&pns, &b_full[..depth], turn as u64 + 10),
            );
            pool_cache.record_tracked_entry(
                false,
                &b_full[..depth],
                turn as u64 + 10,
                InklingPrefixEntryKind::Ordinary,
            );
        }
        drop(b_pages);

        assert_eq!(
            local_pool.free_pages(),
            2,
            "10 of 12 local pages should be occupied before ancestor reclamation"
        );

        // Request 6 free local pages: Stage 2 must reclaim Branch B's 6 expired ancestor
        // local pages (freeing 2 -> 8 free pages) while keeping BOTH Branch A (64 tokens)
        // and Branch B (128 tokens) 100% hot with intact tail local pages!
        pool_cache.reclaim_for_pool_headroom(&global_pool, &local_pool, 2, 6);
        assert!(
            local_pool.free_pages() >= 6,
            "reclaiming superseded ancestors must free expired local pages (free={})",
            local_pool.free_pages()
        );
        assert_eq!(
            pool_cache.inner.match_depth_hint(&pns, &a_toks),
            64,
            "Branch A must remain 100% hot in RAM"
        );
        assert_eq!(
            pool_cache.inner.match_depth_hint(&pns, &b_full),
            128,
            "Branch B must remain 100% hot in RAM"
        );
        // Verify Branch A and Branch B both still have intact local pages on their
        // active sliding windows (`[len - 32 .. len)`).
        let a_match = pool_cache.inner.match_prefix(&pns, &a_toks, 100);
        assert_eq!(a_match.matched_tokens(), 64);
        assert!(a_match.pages()[2..4].iter().all(|p| {
            p.backing()
                .and_then(|b| b.as_any().downcast_ref::<InklingPageBacking>())
                .is_some_and(|ib| ib.local_page().is_some())
        }));
        drop(a_match);
        let b_match = pool_cache.inner.match_prefix(&pns, &b_full, 100);
        assert_eq!(b_match.matched_tokens(), 128);
        assert!(b_match.pages()[6..8].iter().all(|p| {
            p.backing()
                .and_then(|b| b.as_any().downcast_ref::<InklingPageBacking>())
                .is_some_and(|ib| ib.local_page().is_some())
        }));
        assert!(
            b_match.pages()[0..6].iter().all(|p| {
                p.backing()
                    .and_then(|b| b.as_any().downcast_ref::<InklingPageBacking>())
                    .is_some_and(|ib| ib.local_page().is_none())
            }),
            "Branch B's expired ancestor pages must have released their local_page references"
        );
        drop(b_match);
    }

    #[test]
    fn inkling_prefix_cache_protects_distinct_session_across_divergent_sibling_tails() {
        use std::sync::Arc;

        use cache::page::Page;
        use metal::kv_pool::{KvFormat, KvPagePool, KvPoolLayout};

        use super::{
            CacheGatedDelta, CacheSnapshot, InklingPageBacking, InklingPrefixCache,
            InklingPrefixEntryKind,
        };
        use crate::PrefixCacheConfig;

        let Ok(device) = metal::nn::Device::open(&[]) else {
            return;
        };
        let cfg = PrefixCacheConfig {
            page_size: 16,
            gdn_chunk: 16,
            hot_bytes: 8 * 1024 * 1024 * 1024,
            ttl_ms: 600_000,
            salt: "sibling-tail-test".to_string(),
            cold_dir: None,
            cold_disk_quota: None,
            admission_total_bytes: 16 * 1024 * 1024 * 1024,
            admission_session_bytes: 8 * 1024 * 1024 * 1024,
        };
        let mut cache = InklingPrefixCache::new(&cfg)
            .with_model_facts(
                32,
                KvFormat::Bf16,
                "inkling2/sibling-tail".to_string(),
                "weights".to_string(),
            )
            .with_max_protected_branches(2);
        let ns = cache.namespace(false);

        let global_layout = KvPoolLayout::new(KvFormat::Bf16, 1, 16, 2, 16).unwrap();
        let local_layout = KvPoolLayout::new(KvFormat::Bf16, 1, 16, 2, 16).unwrap();
        let global_pool = KvPagePool::new(&device, global_layout, 64).unwrap();
        let local_pool = KvPagePool::new(&device, local_layout, 16).unwrap();
        let make_snap = |depth: usize| {
            CacheSnapshot::complete(
                depth,
                CacheGatedDelta {
                    convolution: vec![1u8; 64],
                    recurrent: vec![0u8; 16],
                },
            )
        };

        // Session A (distinct older conversation, 64 tokens = 4 global + 2 local pages).
        let sess_a: Vec<u32> = (100_000..100_064).collect();
        let a_pages: Vec<cache::page::PageRef> = (0..4usize)
            .map(|p| {
                let gp = Some(Arc::new(global_pool.allocate().unwrap()));
                let lp = (p >= 2).then(|| Arc::new(local_pool.allocate().unwrap()));
                let pid = cache.next_page_id;
                cache.next_page_id += 1;
                Page::from_backing(pid, Arc::new(InklingPageBacking::new(gp, lp)))
            })
            .collect();
        cache
            .inner
            .insert(&ns, &sess_a, &a_pages, Some(make_snap(64)))
            .unwrap();
        drop(cache.inner.match_prefix(&ns, &sess_a, 1));
        cache.record_tracked_entry(false, &sess_a, 1, InklingPrefixEntryKind::Ordinary);
        drop(a_pages);

        // Session B advances across 4 multi-turn replay steps where each completed turn
        // appends a divergent assistant output page (making each earlier turn a sibling leaf
        // sharing >= 75% of its prefix with the newer Session B turns).
        let b_trunk: Vec<u32> = (200_000..200_160).collect();
        let mut shared_b_pages: Vec<cache::page::PageRef> = Vec::new();
        for turn in 0..4usize {
            let prompt_depth = 64 + turn * 32; // 64, 96, 128, 160
            let prompt_pages = prompt_depth / 16;
            while shared_b_pages.len() < prompt_pages {
                let gp = Some(Arc::new(global_pool.allocate().unwrap()));
                let lp = Some(Arc::new(local_pool.allocate().unwrap()));
                let pid = cache.next_page_id;
                cache.next_page_id += 1;
                shared_b_pages.push(Page::from_backing(
                    pid,
                    Arc::new(InklingPageBacking::new(gp, lp)),
                ));
            }
            let mut turn_toks = b_trunk[..prompt_depth].to_vec();
            let gen_base = 500_000u32 + (turn as u32) * 100;
            turn_toks.extend(gen_base..(gen_base + 16));
            let mut turn_pages = shared_b_pages.clone();
            let gp = Some(Arc::new(global_pool.allocate().unwrap()));
            let lp = Some(Arc::new(local_pool.allocate().unwrap()));
            let pid = cache.next_page_id;
            cache.next_page_id += 1;
            turn_pages.push(Page::from_backing(
                pid,
                Arc::new(InklingPageBacking::new(gp, lp)),
            ));
            let t_depth = turn_toks.len();
            cache
                .inner
                .insert(&ns, &turn_toks, &turn_pages, Some(make_snap(t_depth)))
                .unwrap();
            drop(cache.inner.match_prefix(&ns, &turn_toks, 10 + turn as u64));
            cache.record_tracked_entry(
                false,
                &turn_toks,
                10 + turn as u64,
                InklingPrefixEntryKind::Ordinary,
            );
        }
        drop(shared_b_pages);

        // `select_resume_point_indices` must protect Session A AND Session B's newest leaf
        // (never filling both protected slots with two divergent sibling tails of Session B).
        let protected = cache.protected_resume_point_tokens();
        assert_eq!(protected.len(), 2);
        assert!(
            protected.contains(&sess_a.as_slice()),
            "distinct Session A must stay protected despite Session B's 4 divergent sibling tails"
        );

        // Exhaust local pool and reclaim 8 free local pages: Stage 4 must evict Session B's
        // stale sibling tails and re-strip newly unpinned shared-trunk local pages WITHOUT
        // evicting Session A!
        cache.reclaim_for_pool_headroom(&global_pool, &local_pool, 2, 8);
        assert!(
            local_pool.free_pages() >= 8,
            "reclaiming stale sibling tails + trunk local pages must free >= 8 local pages (got {})",
            local_pool.free_pages()
        );
        assert_eq!(
            cache.inner.match_depth_hint(&ns, &sess_a),
            64,
            "distinct Session A must remain 100% hot in RAM after Session B sibling reclamation"
        );
    }

    #[test]
    fn inkling_prefix_cache_reclaim_stops_at_pool_target_and_persists_stripped_ordinary_to_cold() {
        use std::sync::Arc;
        use std::time::Duration;

        use cache::page::{Page, PageRef};
        use metal::kv_pool::{KvPagePool, KvPoolLayout};

        use super::{
            cold_unix_ms, CacheGatedDelta, CacheSnapshot, InklingPageBacking, InklingPrefixCache,
            InklingPrefixEntryKind,
        };

        let Ok(device) = metal::nn::Device::open(&[]) else {
            return;
        };
        let page_size = 32usize;
        let base_depth = cache::cold::MIN_RESTORE_TOKENS; // 2048 tokens = 64 pages
        let turn2_depth = base_depth + 256; // 2304 tokens = 72 pages
        let turn3_depth = base_depth + 512; // 2560 tokens = 80 pages
        let pool_layout = KvPoolLayout::new(KvFormat::Int8, 1, page_size, 1, 16).unwrap();
        let global_pool = Arc::new(KvPagePool::new(&device, pool_layout, 256).unwrap());
        let local_pool = Arc::new(KvPagePool::new(&device, pool_layout, 128).unwrap());

        let cold_dir =
            std::env::temp_dir().join(format!("genie-inkling-strip-cold-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&cold_dir);

        let cfg = PrefixCacheConfig {
            page_size,
            gdn_chunk: 1,
            hot_bytes: 64 * 1024 * 1024,
            ttl_ms: 600_000,
            admission_total_bytes: 128 * 1024 * 1024,
            admission_session_bytes: 128 * 1024 * 1024,
            salt: "strip-cold".to_string(),
            cold_dir: Some(cold_dir.clone()),
            cold_disk_quota: Some(128 * 1024 * 1024),
        };
        let mut cache = InklingPrefixCache::new(&cfg)
            .with_model_facts(
                256,
                KvFormat::Int8,
                "inkling2/strip-cold".to_string(),
                "w1".to_string(),
            )
            .with_max_protected_branches(2);
        cache.open_cold(&cfg, false).expect("open cold tier");
        let ns = cache.namespace(false);
        let make_snap = |depth: usize| {
            CacheSnapshot::complete(
                depth,
                CacheGatedDelta {
                    convolution: vec![1u8; 64],
                    recurrent: vec![0u8; 16],
                },
            )
        };

        // Branch A (older): advances base_depth -> turn2_depth -> turn3_depth.
        // Only `base_depth` was initially written to ColdTier; `turn2_depth` is within
        // the incremental stride and lives hot-only until stripped.
        let a_full: Vec<u32> = (10_000..10_000 + turn3_depth as u32).collect();
        let mut a_pages: Vec<PageRef> = Vec::new();
        for (turn_idx, depth) in [base_depth, turn2_depth, turn3_depth]
            .into_iter()
            .enumerate()
        {
            let target_pages = depth / page_size;
            while a_pages.len() < target_pages {
                let p = a_pages.len();
                let gp = Arc::new(global_pool.allocate().unwrap());
                let lp = (p >= (base_depth - 256) / page_size)
                    .then(|| Arc::new(local_pool.allocate().unwrap()));
                let pid = cache.next_page_id;
                cache.next_page_id += 1;
                a_pages.push(Page::from_backing(
                    pid,
                    Arc::new(InklingPageBacking::new(Some(gp), lp)),
                ));
            }
            let snap = make_snap(depth);
            cache
                .inner
                .insert(&ns, &a_full[..depth], &a_pages, Some(snap.clone()))
                .unwrap();
            drop(
                cache
                    .inner
                    .match_prefix(&ns, &a_full[..depth], turn_idx as u64 + 1),
            );
            cache.record_tracked_entry(
                false,
                &a_full[..depth],
                turn_idx as u64 + 1,
                InklingPrefixEntryKind::Ordinary,
            );
            if depth == base_depth {
                let cold_ns = cache.cold_namespace(false, &a_full[..depth]);
                cache.persist_checkpoint_to_cold(
                    &cold_ns,
                    &a_full[..depth],
                    &a_pages,
                    &snap,
                    true,
                    cold_unix_ms(),
                );
            }
        }
        drop(a_pages);

        // Branch B (newer): also has a superseded Ordinary ancestor (base_depth -> turn2_depth).
        let b_full: Vec<u32> = (50_000..50_000 + turn2_depth as u32).collect();
        let mut b_pages: Vec<PageRef> = Vec::new();
        for (turn_idx, depth) in [base_depth, turn2_depth].into_iter().enumerate() {
            let target_pages = depth / page_size;
            while b_pages.len() < target_pages {
                let p = b_pages.len();
                let gp = Arc::new(global_pool.allocate().unwrap());
                let lp = (p >= (base_depth - 256) / page_size)
                    .then(|| Arc::new(local_pool.allocate().unwrap()));
                let pid = cache.next_page_id;
                cache.next_page_id += 1;
                b_pages.push(Page::from_backing(
                    pid,
                    Arc::new(InklingPageBacking::new(Some(gp), lp)),
                ));
            }
            let snap = make_snap(depth);
            cache
                .inner
                .insert(&ns, &b_full[..depth], &b_pages, Some(snap))
                .unwrap();
            drop(
                cache
                    .inner
                    .match_prefix(&ns, &b_full[..depth], turn_idx as u64 + 20),
            );
            cache.record_tracked_entry(
                false,
                &b_full[..depth],
                turn_idx as u64 + 20,
                InklingPrefixEntryKind::Ordinary,
            );
        }
        drop(b_pages);

        // Wait for initial base_depth cold write to flush.
        for _ in 0..200 {
            cache.poll_cold(cold_unix_ms() + 60_000);
            if cache
                .cold
                .as_ref()
                .is_some_and(|c| c.in_flight_writes.is_empty())
            {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }

        // Request just 8 more free local pages than currently available:
        // Stage 2 strips Branch A's superseded ancestors (freeing 16 local pages),
        // skips re-persisting `turn2_depth` because `base_depth` is already on SSD
        // within `COLD_INCREMENTAL_REFRESH_STRIDE_TOKENS`, AND stops before
        // touching Branch B's superseded ancestor `base_depth`.
        let cold_ns_a = cache.cold_namespace(false, &a_full[..turn2_depth]);
        assert!(
            cache
                .cold
                .as_ref()
                .unwrap()
                .tier
                .contains_record(&cold_ns_a, base_depth),
            "initial base_depth record must be present on SSD before reclamation"
        );
        let persisted_before = cache.cold.as_ref().unwrap().tier.counters().persisted;
        let needed_local = local_pool.free_pages() + 8;
        cache.reclaim_for_pool_headroom(&global_pool, &local_pool, 0, needed_local);
        assert!(
            local_pool.free_pages() >= needed_local,
            "pool reclamation must reach needed_local"
        );
        // Branch B's ancestor at `base_depth` must remain intact because pool_target
        // was satisfied after stripping Branch A alone.
        let b_sub = cache.inner.match_prefix(&ns, &b_full[..base_depth], 100);
        assert_eq!(
            b_sub.snapshot().map(|s| s.depth()),
            Some(base_depth),
            "reclaim_for_pool_headroom must stop stripping once pool_target is met"
        );
        drop(b_sub);

        assert!(
            cache.cold.as_ref().unwrap().in_flight_writes.is_empty(),
            "stripping a superseded Ordinary ancestor already covered within refresh stride must not queue a redundant cold write"
        );
        cache.poll_cold(cold_unix_ms() + 60_000);
        assert_eq!(
            cache.cold.as_ref().unwrap().tier.counters().persisted,
            persisted_before,
            "redundant cold write within refresh stride must be skipped"
        );
        assert!(
            cache
                .cold
                .as_ref()
                .unwrap()
                .tier
                .contains_record(&cold_ns_a, base_depth),
            "existing cold record at base_depth must remain intact"
        );
        assert!(
            !cache
                .cold
                .as_ref()
                .unwrap()
                .tier
                .contains_record(&cold_ns_a, turn2_depth),
            "turn2_depth within refresh stride must be coalesced"
        );

        drop(cache);
        let _ = std::fs::remove_dir_all(&cold_dir);
    }

    #[test]
    fn inkling_prefix_cache_strip_branch_ancestors_coalesces_to_deepest_ordinary_ancestor() {
        use std::sync::Arc;
        use std::time::Duration;

        use cache::page::{Page, PageRef};
        use metal::kv_pool::{KvPagePool, KvPoolLayout};

        use super::{
            cold_unix_ms, CacheGatedDelta, CacheSnapshot, InklingPageBacking, InklingPrefixCache,
            InklingPrefixEntryKind,
        };

        let Ok(device) = metal::nn::Device::open(&[]) else {
            return;
        };
        let page_size = 32usize;
        let d1 = cache::cold::MIN_RESTORE_TOKENS; // 2048
        let d2 = d1 + 256; // 2304
        let d3 = d1 + 512; // 2560 (deepest stripped Ordinary ancestor)
        let d4 = d1 + 768; // 2816 (live leaf)
        let d5 = d1 + 1024; // 3072 (subsequent turn within stride of d3)
        let pool_layout = KvPoolLayout::new(KvFormat::Int8, 1, page_size, 1, 16).unwrap();
        let global_pool = Arc::new(KvPagePool::new(&device, pool_layout, 256).unwrap());
        let local_pool = Arc::new(KvPagePool::new(&device, pool_layout, 256).unwrap());

        let cold_dir = std::env::temp_dir().join(format!(
            "genie-inkling-strip-coalesce-deepest-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&cold_dir);

        let cfg = PrefixCacheConfig {
            page_size,
            gdn_chunk: 1,
            hot_bytes: 64 * 1024 * 1024,
            ttl_ms: 600_000,
            admission_total_bytes: 128 * 1024 * 1024,
            admission_session_bytes: 128 * 1024 * 1024,
            salt: "strip-coalesce-deepest".to_string(),
            cold_dir: Some(cold_dir.clone()),
            cold_disk_quota: Some(128 * 1024 * 1024),
        };
        let mut cache = InklingPrefixCache::new(&cfg)
            .with_model_facts(
                256,
                KvFormat::Int8,
                "inkling2/strip-coalesce".to_string(),
                "w1".to_string(),
            )
            .with_max_protected_branches(2);
        cache.open_cold(&cfg, false).expect("open cold tier");
        let ns = cache.namespace(false);
        let make_snap = |depth: usize| {
            CacheSnapshot::complete(
                depth,
                CacheGatedDelta {
                    convolution: vec![1u8; 64],
                    recurrent: vec![0u8; 16],
                },
            )
        };

        // Branch has NO cold record yet and accumulates 3 superseded Ordinary ancestors
        // (d1, d2, d3) underneath leaf d4.
        let full: Vec<u32> = (30_000..30_000 + d5 as u32).collect();
        let mut pages: Vec<PageRef> = Vec::new();
        for (turn_idx, depth) in [d1, d2, d3, d4].into_iter().enumerate() {
            let target_pages = depth / page_size;
            while pages.len() < target_pages {
                let p = pages.len();
                let gp = Arc::new(global_pool.allocate().unwrap());
                let lp =
                    (p >= (d1 - 256) / page_size).then(|| Arc::new(local_pool.allocate().unwrap()));
                let pid = cache.next_page_id;
                cache.next_page_id += 1;
                pages.push(Page::from_backing(
                    pid,
                    Arc::new(InklingPageBacking::new(Some(gp), lp)),
                ));
            }
            cache
                .inner
                .insert(&ns, &full[..depth], &pages, Some(make_snap(depth)))
                .unwrap();
            drop(
                cache
                    .inner
                    .match_prefix(&ns, &full[..depth], turn_idx as u64 + 1),
            );
            cache.record_tracked_entry(
                false,
                &full[..depth],
                turn_idx as u64 + 1,
                InklingPrefixEntryKind::Ordinary,
            );
        }

        // Stripping superseded Ordinary ancestors must persist ONLY the deepest one (`d3`).
        let _ = cache.strip_branch_ancestors(u64::MAX, u64::MAX, true, None);
        let cold_ns = cache.cold_namespace(false, &full[..d3]);
        for _ in 0..400 {
            cache.poll_cold(cold_unix_ms() + 60_000);
            if cache
                .cold
                .as_ref()
                .is_some_and(|c| c.in_flight_writes.is_empty() && c.tier.counters().persisted >= 1)
            {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        let cold = cache.cold.as_ref().unwrap();
        assert_eq!(
            cold.tier.counters().persisted,
            1,
            "strip_branch_ancestors must persist at most the single deepest Ordinary ancestor"
        );
        assert!(cold.tier.contains_record(&cold_ns, d3));
        assert!(!cold.tier.contains_record(&cold_ns, d1));
        assert!(!cold.tier.contains_record(&cold_ns, d2));

        // Advance to d5 so d4 becomes a superseded Ordinary ancestor within
        // `COLD_INCREMENTAL_REFRESH_STRIDE_TOKENS` of `d3`: stripping must skip cold persistence.
        let target_pages = d5 / page_size;
        while pages.len() < target_pages {
            let gp = Arc::new(global_pool.allocate().unwrap());
            let lp = Some(Arc::new(local_pool.allocate().unwrap()));
            let pid = cache.next_page_id;
            cache.next_page_id += 1;
            pages.push(Page::from_backing(
                pid,
                Arc::new(InklingPageBacking::new(Some(gp), lp)),
            ));
        }
        cache
            .inner
            .insert(&ns, &full[..d5], &pages, Some(make_snap(d5)))
            .unwrap();
        drop(cache.inner.match_prefix(&ns, &full[..d5], 10));
        cache.record_tracked_entry(false, &full[..d5], 10, InklingPrefixEntryKind::Ordinary);
        drop(pages);

        let _ = cache.strip_branch_ancestors(u64::MAX, u64::MAX, true, None);
        cache.poll_cold(cold_unix_ms() + 60_000);
        let cold = cache.cold.as_ref().unwrap();
        assert!(cold.in_flight_writes.is_empty());
        assert_eq!(
            cold.tier.counters().persisted,
            1,
            "ancestor within refresh stride of existing cold record must not trigger another write"
        );
        assert!(!cold.tier.contains_record(&cold_ns, d4));

        drop(cache);
        let _ = std::fs::remove_dir_all(&cold_dir);
    }

    #[test]
    fn inkling_prefix_cache_reclaim_for_hot_budget_strips_ancestors_and_persists_overflow_to_cold()
    {
        use std::sync::Arc;
        use std::time::Duration;

        use cache::page::{Page, PageRef};
        use metal::kv_pool::{KvPagePool, KvPoolLayout};

        use super::{
            cold_unix_ms, CacheGatedDelta, CacheSnapshot, InklingPageBacking, InklingPrefixCache,
            InklingPrefixEntryKind,
        };

        let Ok(device) = metal::nn::Device::open(&[]) else {
            return;
        };
        let page_size = 32usize;
        let base_depth = cache::cold::MIN_RESTORE_TOKENS; // 2048 tokens = 64 pages
        let s1_turn2 = base_depth + 256; // 2304 tokens = 72 pages
        let s1_turn3 = base_depth + 512; // 2560 tokens = 80 pages
        let global_layout = KvPoolLayout::new(KvFormat::Int8, 1, page_size, 1, 16).unwrap();
        let local_layout = KvPoolLayout::new(KvFormat::Int8, 4, page_size, 1, 16).unwrap();
        let global_pool = Arc::new(KvPagePool::new(&device, global_layout, 512).unwrap());
        let local_pool = Arc::new(KvPagePool::new(&device, local_layout, 512).unwrap());
        let g_slot = global_layout.slot_bytes() as u64;
        let l_slot = local_layout.slot_bytes() as u64;

        let cold_dir = std::env::temp_dir().join(format!(
            "genie-inkling-hot-budget-overflow-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&cold_dir);

        // Size `hot_bytes` to fit clean Session-2 (64g + 8l) + clean Session-1 (80g + 8l)
        // plus modest headroom, but NOT Session-1 with 16 extra expired ancestor local pages.
        let clean_both = (64 + 80) * g_slot + (8 + 8) * l_slot + 4096;
        let cfg = PrefixCacheConfig {
            page_size,
            gdn_chunk: 1,
            hot_bytes: clean_both + 4 * l_slot,
            ttl_ms: 600_000,
            admission_total_bytes: 64 * 1024 * 1024,
            admission_session_bytes: 64 * 1024 * 1024,
            salt: "hot-budget-overflow".to_string(),
            cold_dir: Some(cold_dir.clone()),
            cold_disk_quota: Some(128 * 1024 * 1024),
        };
        let mut cache = InklingPrefixCache::new(&cfg)
            .with_model_facts(
                256,
                KvFormat::Int8,
                "inkling2/hot-budget".to_string(),
                "w1".to_string(),
            )
            .with_max_protected_branches(2);
        cache.open_cold(&cfg, false).expect("open cold tier");
        let ns = cache.namespace(false);
        let make_snap = |depth: usize| {
            CacheSnapshot::complete(
                depth,
                CacheGatedDelta {
                    convolution: vec![1u8; 64],
                    recurrent: vec![0u8; 16],
                },
            )
        };

        // Session-2 (older leaf, 64 global + 8 local pages).
        let s2_toks: Vec<u32> = (10_000..10_000 + base_depth as u32).collect();
        let s2_pages: Vec<PageRef> = (0..64usize)
            .map(|p| {
                let gp = Arc::new(global_pool.allocate().unwrap());
                let lp = (p >= 56).then(|| Arc::new(local_pool.allocate().unwrap()));
                let pid = cache.next_page_id;
                cache.next_page_id += 1;
                Page::from_backing(pid, Arc::new(InklingPageBacking::new(Some(gp), lp)))
            })
            .collect();
        cache
            .inner
            .insert(&ns, &s2_toks, &s2_pages, Some(make_snap(base_depth)))
            .unwrap();
        drop(cache.inner.match_prefix(&ns, &s2_toks, 1));
        cache.record_tracked_entry(false, &s2_toks, 1, InklingPrefixEntryKind::Ordinary);
        drop(s2_pages);

        // Session-1 advances across 3 turns, retaining expired local pages on pages [56..72).
        let s1_toks: Vec<u32> = (50_000..50_000 + s1_turn3 as u32).collect();
        let mut s1_pages: Vec<PageRef> = Vec::new();
        for (turn_idx, depth) in [base_depth, s1_turn2, s1_turn3].into_iter().enumerate() {
            let target_pages = depth / page_size;
            while s1_pages.len() < target_pages {
                let p = s1_pages.len();
                let gp = Arc::new(global_pool.allocate().unwrap());
                let lp = (p >= 56).then(|| Arc::new(local_pool.allocate().unwrap()));
                let pid = cache.next_page_id;
                cache.next_page_id += 1;
                s1_pages.push(Page::from_backing(
                    pid,
                    Arc::new(InklingPageBacking::new(Some(gp), lp)),
                ));
            }
            cache
                .inner
                .insert(&ns, &s1_toks[..depth], &s1_pages, Some(make_snap(depth)))
                .unwrap();
            drop(
                cache
                    .inner
                    .match_prefix(&ns, &s1_toks[..depth], turn_idx as u64 + 10),
            );
            cache.record_tracked_entry(
                false,
                &s1_toks[..depth],
                turn_idx as u64 + 10,
                InklingPrefixEntryKind::Ordinary,
            );
        }
        drop(s1_pages);

        assert!(
            cache.inner.stats().live_bytes > cache.hot_bytes as u64,
            "expired ancestor local pages should push live_bytes past hot_bytes"
        );

        // Part A: `reclaim_for_hot_budget_with_headroom` strips Session-1's superseded
        // ancestors FIRST, bringing live_bytes under budget while keeping Session-2 hot!
        cache.reclaim_for_hot_budget_with_headroom(2 * l_slot);
        assert!(
            cache.inner.stats().live_bytes <= (cache.hot_bytes as u64).saturating_sub(2 * l_slot),
            "reclaim_for_hot_budget_with_headroom must meet target headroom by stripping ancestors"
        );
        assert_eq!(
            cache.inner.match_depth_hint(&ns, &s2_toks),
            base_depth,
            "Session-2 must stay 100% hot in RAM when stripping Session-1 ancestors satisfies budget"
        );
        assert_eq!(
            cache.inner.match_depth_hint(&ns, &s1_toks),
            s1_turn3,
            "Session-1 leaf must stay 100% hot in RAM"
        );

        // Part B: Request headroom so large that BOTH clean protected leaves cannot fit.
        // Stage 5 overflow must persist Session-2 to ColdTier BEFORE evicting it from RAM.
        let s1_only_bytes = 80 * g_slot + 8 * l_slot + 2048;
        let overflow_headroom = (cache.hot_bytes as u64).saturating_sub(s1_only_bytes);
        cache.reclaim_for_hot_budget_with_headroom(overflow_headroom);
        assert!(
            cache.inner.stats().live_bytes <= s1_only_bytes,
            "Stage 5 overflow must reclaim down to target budget"
        );
        assert_eq!(
            cache.inner.match_depth_hint(&ns, &s2_toks),
            0,
            "oldest protected leaf (Session-2) must be the overflow victim"
        );
        assert_eq!(
            cache.inner.match_depth_hint(&ns, &s1_toks),
            s1_turn3,
            "newer protected leaf (Session-1) must remain hot"
        );

        let cold_ns_s2 = cache.cold_namespace(false, &s2_toks);
        let mut s2_persisted = false;
        for _ in 0..400 {
            cache.poll_cold(cold_unix_ms() + 60_000);
            if cache
                .cold
                .as_ref()
                .is_some_and(|c| c.tier.contains_record(&cold_ns_s2, base_depth))
            {
                s2_persisted = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(
            s2_persisted,
            "hot-budget overflow must persist the evicted protected leaf (Session-2) to ColdTier"
        );

        drop(cache);
        let _ = std::fs::remove_dir_all(&cold_dir);
    }

    /// Build a synthetic `head_dim = 128`, `GQA = 2`, `sconv_kernel_size = 4` `Inkling2Loop`
    /// and `DFlash2` (`block_size = 8`, `selector_top_k = 8`) fixture exercising the full
    /// tree-verify and 1-sync single-CB GPU pipeline.
    fn write_synthetic_inkling_hd128_and_dflash(tag: &str) -> (PathBuf, PathBuf) {
        let base = std::env::temp_dir().join(format!(
            "genie-engine-inkling2-hd128-{tag}-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&base);
        let model_dir = base.join("model");
        let draft_dir = base.join("drafter");
        std::fs::create_dir_all(&model_dir).unwrap();
        std::fs::create_dir_all(&draft_dir).unwrap();

        let d = 128usize;
        let h_q = 2usize;
        let h_kv = 1usize;
        let hd = 128usize;
        let q_dim = h_q * hd;
        let kv_dim = h_kv * hd;
        let d_rel = 16usize;
        let r_dim = h_q * d_rel;
        let vocab_pad = 320usize;
        let vocab_eff = 268usize;
        let num_layers = 4usize;

        let cfg = json!({
            "architectures": ["Inkling2LoopForConditionalGeneration"],
            "model_type": "inkling2_loop",
            "eos_token_id": 262,
            "text_config": {
                "model_type": "inkling2_loop_text",
                "model_max_length": 256,
                "hidden_size": d,
                "num_hidden_layers": num_layers,
                "vocab_size": vocab_pad,
                "unpadded_vocab_size": vocab_eff,
                "num_attention_heads": h_q,
                "num_key_value_heads": h_kv,
                "head_dim": hd,
                "d_rel": d_rel,
                "rel_extent": 16,
                "log_scaling_n_floor": 2,
                "log_scaling_alpha": 0.12,
                "rms_norm_eps": 1e-6,
                "qk_l2_clip_threshold": 22.627416997969522,
                "rel_l2_clip_threshold": 8.0,
                "local_layer_ids": [0, 2],
                "sconv_kernel_size": 4,
                "final_logit_softcapping": 30.0,
                "sliding_window_size": 16,
                "n_layers_per_attn_res_block": 2,
                "attn_res_normalize_values": true,
                "n_routed_experts": 4,
                "num_experts_per_tok": 2,
                "intermediate_size": 64,
                "mlp_gate_softcap": 4.0,
                "mlp_up_softcap": 25.0,
                "route_scale": 8.0,
                "use_gate_bias": true,
                "loop_config": {
                    "core_start": 1,
                    "core_end": 3,
                    "num_passes": 2,
                    "gate_rank": 16,
                    "is_varloop": false
                }
            }
        });
        std::fs::write(model_dir.join("config.json"), cfg.to_string()).unwrap();
        write_minimal_tokenizer(&model_dir);

        let mut sw = SafetensorsWriter::new();
        sw.add_bf16_det(
            "model.language_model.embed_tokens.weight",
            &[vocab_pad, d],
            10,
            0.3,
        );
        sw.add_norm("model.language_model.embed_norm.weight", d);
        sw.add_norm("model.language_model.norm.weight", d);
        sw.add_bf16_det("lm_head.weight", &[vocab_pad, d], 20, 0.3);
        sw.add_f32_const("model.language_model.final_input.query", &[d], 0.1);
        sw.add_f32_const("model.language_model.message_input.query", &[2, 4, d], 0.1);

        for l in 0..num_layers {
            let p = format!("model.language_model.layers.{l}");
            let is_local = l == 0 || l == 2;
            if is_local {
                sw.add_norm(&format!("{p}.input_layernorm.weight"), d);
                if l > 0 {
                    sw.add_f32_const(&format!("{p}.attention_input.query"), &[d], 0.1);
                }
                sw.add_bf16_det(
                    &format!("{p}.self_attn.k_sconv.conv1d.weight"),
                    &[kv_dim, 4, 1],
                    30 + l as u64,
                    0.2,
                );
                sw.add_bf16_det(
                    &format!("{p}.self_attn.v_sconv.conv1d.weight"),
                    &[kv_dim, 4, 1],
                    40 + l as u64,
                    0.2,
                );
            } else {
                sw.add_norm(&format!("{p}.q_input_layernorm.weight"), d);
                sw.add_norm(&format!("{p}.k_input_layernorm.weight"), d);
                sw.add_norm(&format!("{p}.v_input_layernorm.weight"), d);
                sw.add_f32_const(&format!("{p}.attention_input.query"), &[3, d], 0.1);
                sw.add_bf16_det(
                    &format!("{p}.self_attn.k_sconv.static_weight"),
                    &[4, kv_dim],
                    50 + l as u64,
                    0.2,
                );
                sw.add_bf16_det(
                    &format!("{p}.self_attn.v_sconv.static_weight"),
                    &[4, kv_dim],
                    60 + l as u64,
                    0.2,
                );
                sw.add_bf16_det(
                    &format!("{p}.self_attn.k_sconv.weight_proj.weight"),
                    &[4 * h_kv, d],
                    70 + l as u64,
                    0.2,
                );
                sw.add_bf16_det(
                    &format!("{p}.self_attn.v_sconv.weight_proj.weight"),
                    &[4 * h_kv, d],
                    80 + l as u64,
                    0.2,
                );
            }
            sw.add_f32_const(&format!("{p}.mlp_input.query"), &[d], 0.1);
            sw.add_bf16_det(
                &format!("{p}.self_attn.q_proj.weight"),
                &[q_dim, d],
                100 + l as u64,
                0.2,
            );
            sw.add_bf16_det(
                &format!("{p}.self_attn.k_proj.weight"),
                &[kv_dim, d],
                110 + l as u64,
                0.2,
            );
            sw.add_bf16_det(
                &format!("{p}.self_attn.v_proj.weight"),
                &[kv_dim, d],
                120 + l as u64,
                0.2,
            );
            sw.add_bf16_det(
                &format!("{p}.self_attn.r_proj.weight"),
                &[r_dim, d],
                130 + l as u64,
                0.2,
            );
            sw.add_bf16_det(
                &format!("{p}.self_attn.sink_proj.weight"),
                &[h_q, d],
                140 + l as u64,
                0.2,
            );
            sw.add_bf16_det(
                &format!("{p}.self_attn.gate_proj.weight"),
                &[q_dim, d],
                150 + l as u64,
                0.2,
            );
            sw.add_bf16_det(
                &format!("{p}.self_attn.o_proj.weight"),
                &[d, q_dim],
                160 + l as u64,
                0.2,
            );
            sw.add_f32_const(&format!("{p}.self_attn.q_l2_clip.scale"), &[q_dim], 1.0);
            sw.add_f32_const(&format!("{p}.self_attn.rel_l2_clip.scale"), &[r_dim], 1.0);
            sw.add_bf16_det(
                &format!("{p}.self_attn.rel_logits_proj.proj"),
                &[d_rel, 16],
                170 + l as u64,
                0.2,
            );
            sw.add_bf16_det(
                &format!("{p}.post_attention_convolution.conv1d.weight"),
                &[d, 4, 1],
                180 + l as u64,
                0.2,
            );
            sw.add_bf16_det(
                &format!("{p}.post_mlp_convolution.conv1d.weight"),
                &[d, 4, 1],
                190 + l as u64,
                0.2,
            );
            sw.add_norm(&format!("{p}.post_attention_layernorm.weight"), d);
            sw.add_bf16_det(
                &format!("{p}.mlp.gate.weight"),
                &[4, d],
                200 + l as u64,
                0.2,
            );
            sw.add_f32_const(&format!("{p}.mlp.gate.e_score_correction_bias"), &[4], 0.0);
            sw.add_bf16_det(
                &format!("{p}.mlp.experts.gate_up_proj.weight"),
                &[4, 128, d],
                210 + l as u64,
                0.2,
            );
            sw.add_bf16_det(
                &format!("{p}.mlp.experts.down_proj.weight"),
                &[4, d, 64],
                220 + l as u64,
                0.2,
            );
            if (1..3).contains(&l) {
                for role in [
                    "q_message_gate",
                    "k_message_gate",
                    "v_message_gate",
                    "mlp_message_gate",
                ] {
                    sw.add_bf16_det(
                        &format!("{p}.{role}.down_proj.weight"),
                        &[16, 2 * d],
                        230 + l as u64,
                        0.2,
                    );
                    sw.add_bf16_det(
                        &format!("{p}.{role}.forget_gate_proj.weight"),
                        &[d, 16],
                        240 + l as u64,
                        0.2,
                    );
                    sw.add_bf16_det(
                        &format!("{p}.{role}.message_gate_proj.weight"),
                        &[d, 16],
                        250 + l as u64,
                        0.2,
                    );
                }
            }
        }
        sw.save(&model_dir.join("model.safetensors"));

        let dflash_cfg = json!({
            "architectures": ["DFlash2DraftModel"],
            "dtype": "bfloat16",
            "hidden_size": d,
            "intermediate_size": 128,
            "is_causal": false,
            "max_position_embeddings": 256,
            "num_attention_heads": 32,
            "num_hidden_layers": 1,
            "num_key_value_heads": 8,
            "num_target_layers": 6,
            "sliding_window": 64,
            "tie_word_embeddings": false,
            "vocab_size": vocab_pad,
            "rope_parameters": {
                "rope_theta": 10000.0,
                "rope_type": "default"
            },
            "dflash_config": {
                "block_size": 8,
                "conv_group_size": 16,
                "conv_kernel_size": 2,
                "mask_token_id": 267,
                "selector_rank": 32,
                "selector_top_k": 8,
                "target_layer_ids": [0, 3, 6],
                "final_logit_softcapping": 30.0,
                "selector_softcap_mode": "after_correction"
            }
        });
        std::fs::write(draft_dir.join("config.json"), dflash_cfg.to_string()).unwrap();

        let mut dw = SafetensorsWriter::new();
        let groups = d / 16; // 8
        let dyn_w = 2 * 2 * groups; // 32
        dw.add_bf16_det("fc.weight", &[d, 3 * d], 301, 0.2);
        dw.add_norm("hidden_norm.weight", d);
        dw.add_norm("norm.weight", d);
        dw.add_bf16_det(
            "candidate_selector.hidden_projection.weight",
            &[32, d],
            302,
            0.2,
        );
        dw.add_bf16_det(
            "candidate_selector.predecessor_codebook",
            &[vocab_pad, 32],
            303,
            0.2,
        );
        dw.add_bf16_det(
            "candidate_selector.successor_codebook",
            &[vocab_pad, 32],
            304,
            0.2,
        );
        dw.add_norm("layers.0.input_layernorm.weight", d);
        dw.add_bf16_det("layers.0.self_attn.q_proj.weight", &[4096, d], 310, 0.15);
        dw.add_bf16_det("layers.0.self_attn.k_proj.weight", &[1024, d], 311, 0.15);
        dw.add_bf16_det("layers.0.self_attn.v_proj.weight", &[1024, d], 312, 0.15);
        dw.add_norm("layers.0.self_attn.q_norm.weight", 128);
        dw.add_norm("layers.0.self_attn.k_norm.weight", 128);
        dw.add_bf16_det("layers.0.self_attn.o_proj.weight", &[d, 4096], 313, 0.15);
        dw.add_bf16_det("layers.0.attention_conv.base_kernel", &[2, 2, d], 314, 0.1);
        dw.add_bf16_det(
            "layers.0.attention_conv.kernel_projection.weight",
            &[dyn_w, d],
            315,
            0.1,
        );
        dw.add_norm("layers.0.post_attention_layernorm.weight", d);
        dw.add_bf16_det("layers.0.mlp_conv.base_kernel", &[2, 2, d], 316, 0.1);
        dw.add_bf16_det(
            "layers.0.mlp_conv.kernel_projection.weight",
            &[dyn_w, d],
            317,
            0.1,
        );
        dw.add_bf16_det("layers.0.mlp.gate_proj.weight", &[128, d], 318, 0.15);
        dw.add_bf16_det("layers.0.mlp.up_proj.weight", &[128, d], 319, 0.15);
        dw.add_bf16_det("layers.0.mlp.down_proj.weight", &[d, 128], 320, 0.15);
        dw.save(&draft_dir.join("model.safetensors"));

        (model_dir, draft_dir)
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn inkling2_1sync_gpu_tree_matches_2sync_bit_for_bit_greedy_stochastic_and_c2() {
        use std::sync::Arc;

        use crate::engine::{Job, Resident};
        use crate::memory_guard::MacOsMemoryPressure;
        use crate::stream::{Cancel, EventQueue, Stream};

        let _gpu_guard = INKLING_GPU_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let (model_dir, draft_dir) = write_synthetic_inkling_hd128_and_dflash("1sync-parity");
        let base_dir = model_dir.parent().unwrap().to_path_buf();

        let make_cfg = || {
            let mut spec_cfg = SpeculativeConfig::new(&draft_dir);
            spec_cfg.enablement = spec::Enablement::Forced;
            spec_cfg.min_proposals = 1;
            spec_cfg.max_proposals = Some(7);
            spec_cfg.fail_open = false;
            EngineConfig {
                context: 128,
                queue_capacity: 8,
                max_concurrency: 2,
                ignore_model_generation_config: true,
                overrides: SamplingOverrides::default(),
                prefix_cache: None,
                speculative: Some(spec_cfg),
                disable_ane_accelerate: true,
                kv_format: KvFormat::Int8,
                kv_pool_bytes: None,
                activation_format: ActivationFormat::Bf16,
                gpu_keepalive: false,
                max_images: crate::config::DEFAULT_MAX_IMAGES,
                extra_gguf_shards: Vec::new(),
                mmproj_path: None,
                disable_vision: false,
            }
        };

        let Ok(mut res_1sync) = super::load_inkling_resident(
            &model_dir,
            &make_cfg(),
            Arc::new(MacOsMemoryPressure::default()),
        ) else {
            let _ = std::fs::remove_dir_all(&base_dir);
            return;
        };
        if !res_1sync.model.device().supports_moe_tensor_gemm()
            || !res_1sync.model.device().supports_draft_select_tree()
            || !res_1sync
                .model
                .device()
                .supports_pack_relpos_gpu_tree_inputs()
        {
            let _ = std::fs::remove_dir_all(&base_dir);
            return;
        }
        let mut res_2sync = super::load_inkling_resident(
            &model_dir,
            &make_cfg(),
            Arc::new(MacOsMemoryPressure::default()),
        )
        .expect("open 2-sync InklingResident");
        res_2sync.disable_1sync_for_test = true;

        let make_job = |req: GenerationRequest| -> (Job, Stream) {
            let cancel = Cancel::new();
            let events = Arc::new(EventQueue::new(64, cancel.clone()));
            let stream = Stream::new(Arc::clone(&events), cancel.clone());
            (
                Job {
                    request: req,
                    events,
                    cancel,
                },
                stream,
            )
        };
        let make_greedy = |prompt: &str, max_tokens: u32| {
            let mut r = GenerationRequest::from_prompt(prompt);
            r.max_tokens = Some(max_tokens);
            r.sampling.temperature = Some(0.0);
            r
        };
        let make_stoch = |prompt: &str, max_tokens: u32, seed: u64| {
            let mut r = GenerationRequest::from_prompt(prompt);
            r.max_tokens = Some(max_tokens);
            r.sampling.temperature = Some(0.6);
            r.sampling.top_p = Some(0.95);
            r.sampling.top_k = Some(20);
            r.seed = Some(seed);
            r
        };

        // 1. Single-lane (c=1) multi-round greedy (T=0): bit-for-bit token ID & text parity.
        {
            super::TEST_EMITTED_TOKENS.lock().unwrap().clear();
            let before_1s = res_1sync.spec_1sync_steps;
            let (j1, s1) = make_job(make_greedy("abcdefghij", 20));
            res_1sync.run(j1);
            let out1 = collect_stream(s1);
            let ids1 = super::TEST_EMITTED_TOKENS
                .lock()
                .unwrap()
                .last()
                .expect("captured 1-sync greedy tokens")
                .1
                .clone();
            assert!(
                res_1sync.spec_1sync_steps > before_1s,
                "c=1 greedy must execute 1-sync GPU tree steps"
            );

            let (j2, s2) = make_job(make_greedy("abcdefghij", 20));
            res_2sync.run(j2);
            let out2 = collect_stream(s2);
            let ids2 = super::TEST_EMITTED_TOKENS
                .lock()
                .unwrap()
                .last()
                .expect("captured 2-sync greedy tokens")
                .1
                .clone();
            assert_eq!(res_2sync.spec_1sync_steps, 0);
            assert_eq!(
                ids1, ids2,
                "c=1 greedy token IDs mismatch (1-sync vs 2-sync)"
            );
            assert_eq!(
                out1.0, out2.0,
                "c=1 greedy text mismatch (1-sync vs 2-sync)"
            );
            assert_eq!(out1.1.generated_tokens, out2.1.generated_tokens);
        }

        // 2. Single-lane (c=1) multi-round stochastic (T=0.6, top_p=0.95, top_k=20, seed=42):
        // bit-for-bit token ID & text parity across multiple rounds.
        {
            super::TEST_EMITTED_TOKENS.lock().unwrap().clear();
            let before_1s = res_1sync.spec_1sync_steps;
            let (j1, s1) = make_job(make_stoch("klmnopqrst", 20, 42));
            res_1sync.run(j1);
            let out1 = collect_stream(s1);
            let ids1 = super::TEST_EMITTED_TOKENS
                .lock()
                .unwrap()
                .last()
                .expect("captured 1-sync stochastic tokens")
                .1
                .clone();
            assert!(
                res_1sync.spec_1sync_steps > before_1s,
                "c=1 stochastic must execute 1-sync GPU tree steps"
            );

            let (j2, s2) = make_job(make_stoch("klmnopqrst", 20, 42));
            res_2sync.run(j2);
            let out2 = collect_stream(s2);
            let ids2 = super::TEST_EMITTED_TOKENS
                .lock()
                .unwrap()
                .last()
                .expect("captured 2-sync stochastic tokens")
                .1
                .clone();
            assert_eq!(res_2sync.spec_1sync_steps, 0);
            assert_eq!(
                ids1, ids2,
                "c=1 stochastic token IDs mismatch (1-sync vs 2-sync)"
            );
            assert_eq!(
                out1.0, out2.0,
                "c=1 stochastic text mismatch (1-sync vs 2-sync)"
            );
            assert_eq!(out1.1.generated_tokens, out2.1.generated_tokens);
        }

        // 3. Concurrent (c=2) multi-round greedy (T=0): bit-for-bit parity on both lanes.
        {
            let before_1s = res_1sync.spec_1sync_steps;
            let (j1a, s1a) = make_job(make_greedy("abcdef", 16));
            let (j1b, s1b) = make_job(make_greedy("zyxwvu", 16));
            res_1sync.run_group(vec![j1a, j1b]);
            let o1a = collect_stream(s1a);
            let o1b = collect_stream(s1b);
            assert!(
                res_1sync.spec_1sync_steps > before_1s,
                "c=2 greedy must execute 1-sync batched GPU tree steps"
            );

            let (j2a, s2a) = make_job(make_greedy("abcdef", 16));
            let (j2b, s2b) = make_job(make_greedy("zyxwvu", 16));
            res_2sync.run_group(vec![j2a, j2b]);
            let o2a = collect_stream(s2a);
            let o2b = collect_stream(s2b);
            assert_eq!(res_2sync.spec_1sync_steps, 0);
            assert_eq!(o1a.0, o2a.0, "c=2 greedy lane 0 mismatch");
            assert_eq!(o1b.0, o2b.0, "c=2 greedy lane 1 mismatch");
        }

        // 4. Concurrent (c=2) multi-round stochastic (T=0.6, top_p=0.95, top_k=20, seed=42/99):
        // bit-for-bit parity on both lanes.
        {
            let before_1s = res_1sync.spec_1sync_steps;
            let (j1a, s1a) = make_job(make_stoch("mnopqr", 16, 42));
            let (j1b, s1b) = make_job(make_stoch("stuvwx", 16, 99));
            res_1sync.run_group(vec![j1a, j1b]);
            let o1a = collect_stream(s1a);
            let o1b = collect_stream(s1b);
            assert!(
                res_1sync.spec_1sync_steps > before_1s,
                "c=2 stochastic must execute 1-sync batched GPU tree steps"
            );

            let (j2a, s2a) = make_job(make_stoch("mnopqr", 16, 42));
            let (j2b, s2b) = make_job(make_stoch("stuvwx", 16, 99));
            res_2sync.run_group(vec![j2a, j2b]);
            let o2a = collect_stream(s2a);
            let o2b = collect_stream(s2b);
            assert_eq!(res_2sync.spec_1sync_steps, 0);
            assert_eq!(o1a.0, o2a.0, "c=2 stochastic lane 0 mismatch");
            assert_eq!(o1b.0, o2b.0, "c=2 stochastic lane 1 mismatch");
        }

        // 5. Verify automatic 1-sync width selection policy (low accept prob -> sub-8 compact
        // `W=3..=5`, high accept prob -> widens `W >= 10`, right-censored recovery climbs out
        // of small `W`, wide lookup -> `W=16`, capped by `remaining_tokens`).
        {
            use super::LookupChainHint;
            let spec = res_1sync.speculator.as_mut().expect("speculator attached");
            spec.explicit_max_proposals = None;
            // Isolate deterministic policy assertions from tiny `context=128` GPU timing noise
            // accumulated during sections 1..4 above.
            spec.verify_budget = spec::VerifyBudget::new(*spec.verify_budget.config());
            let c1_low = spec.choose_1sync_single_lane_max_nodes(
                15,
                None,
                65_536,
                KvFormat::Int8,
                None,
                Some(0.55),
            );
            assert_eq!(
                c1_low, 7,
                "c=1 low-p sparse MoE without wide lookup must sit at the W=8 hardware tile floor (got max_nodes={c1_low})"
            );
            assert!(
                spec.choose_1sync_single_lane_max_nodes(
                    15,
                    None,
                    4_096,
                    KvFormat::Int8,
                    None,
                    Some(0.88),
                ) >= 9,
                "c=1 high-p short-KV drafter must widen beyond W=8"
            );
            assert_eq!(
                spec.choose_1sync_single_lane_max_nodes(
                    15,
                    None,
                    4_096,
                    KvFormat::Int8,
                    Some(LookupChainHint {
                        match_tokens: 16,
                        avail_len: 15,
                        is_stochastic: false,
                    }),
                    Some(0.45),
                ),
                15,
                "c=1 high-acceptance suffix lookup must widen to W=16 (max_nodes=15)"
            );
            assert_eq!(
                spec.choose_1sync_single_lane_max_nodes(
                    15,
                    Some(5),
                    4_096,
                    KvFormat::Int8,
                    None,
                    Some(0.88),
                ),
                4,
                "c=1 INT8 KV must cap max_nodes by remaining_tokens - 1"
            );
            // Right-censored recovery: repeated full-chain accepts at small `W=4` (`max_depth=3`)
            // must climb `accept_prob` without censoring lock-in and re-expand `W >= 8`.
            spec.ema_accept_succ = 2.0;
            spec.ema_accept_trials = 3.6;
            let p_before = spec.accept_prob();
            for _ in 0..3 {
                spec.observe_1sync_accept(3, 3);
            }
            assert!(
                spec.accept_prob() > p_before + 0.25,
                "right-censored 3/3 accepts must lift p from {p_before:.3}, got {:.3}",
                spec.accept_prob()
            );
            assert!(
                spec.choose_1sync_single_lane_max_nodes(
                    15,
                    None,
                    4_096,
                    KvFormat::Int8,
                    None,
                    None
                ) >= 7,
                "recovered p={:.3} must re-expand beyond W=4",
                spec.accept_prob()
            );

            spec.ema_accept_succ = 2.0;
            spec.ema_accept_trials = 3.6;
            let c2_long_bf16 = spec.choose_1sync_multi_lane_max_nodes(
                2,
                &[15, 15],
                &[None, None],
                &[32_768, 32_768],
                KvFormat::Bf16,
                &[None, None],
                Some(&[0.55, 0.55]),
            );
            assert_eq!(
                c2_long_bf16,
                vec![7, 7],
                "c=2 deep BF16 KV with low accept prob must sit at the W=8 hardware floor, got {c2_long_bf16:?}"
            );
            let c2_asym = spec.choose_1sync_multi_lane_max_nodes(
                2,
                &[15, 15],
                &[None, None],
                &[4_096, 4_096],
                KvFormat::Int8,
                &[None, None],
                Some(&[0.88, 0.55]),
            );
            assert!(
                c2_asym[0] > c2_asym[1] && c2_asym[1] == 7,
                "c=2 asymmetric accept probs must allocate wider budget to lane 0 while lane 1 stays at W=8 floor: got {c2_asym:?}"
            );
            let c2_wide_lookup = spec.choose_1sync_multi_lane_max_nodes(
                2,
                &[15, 15],
                &[None, None],
                &[32_768, 32_768],
                KvFormat::Bf16,
                &[
                    Some(LookupChainHint {
                        match_tokens: 16,
                        avail_len: 15,
                        is_stochastic: false,
                    }),
                    None,
                ],
                Some(&[0.55, 0.55]),
            );
            assert!(
                c2_wide_lookup[0] == 15 && c2_wide_lookup[1] <= 7,
                "c=2 high-acceptance lookup lane must expand to W=16 while low-p peer stays compact (<= W=8): got {c2_wide_lookup:?}"
            );
            let c2_high_p = spec.choose_1sync_multi_lane_max_nodes(
                2,
                &[15, 15],
                &[None, None],
                &[4_096, 4_096],
                KvFormat::Int8,
                &[None, None],
                Some(&[0.88, 0.88]),
            );
            assert!(
                c2_high_p[0] >= 9 && c2_high_p[1] >= 9,
                "c=2 short-KV high-p lanes must widen beyond W=8 via shared MoE amortization: got {c2_high_p:?}"
            );
        }

        let _ = std::fs::remove_dir_all(&base_dir);
    }
}
