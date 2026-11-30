//! Resident execution thread implementation for `Inkling2Loop` (`Inkling-2-Mini`).
//!
//! Owns the uploaded [`Inkling2Model`], optional [`dflash2::Drafter`], GPU
//! [`Sampler`], bounded LRU prefix snapshot cache, and macOS memory-pressure guard
//! on the engine's dedicated execution thread.

use std::any::Any;
use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::{BTreeSet, VecDeque};
use std::hash::{Hash, Hasher};
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use cache::{
    CacheConfig, GatedDelta as CacheGatedDelta, Namespace, Page, PageBacking, PageRef,
    PrefixCache as RadixPrefixCache, Snapshot as CacheSnapshot,
};
use dflash2::model::{BatchContextCommit, BatchDraftLane, DrafterBatchScratch, PendingCommitSpec};
use dflash2::selector::{AcceptanceCalibration, DraftTree, LookupChain, ScoredDraftTree};
use dflash2::{
    Drafter, DrafterContext, DrafterContextSnapshot, DrafterScratch, TargetVocabulary,
    STANDALONE_DRAFTER_KERNELS,
};
use inkling2::{
    expand_image_placeholder_tokens, prepare_rgb_image, raw_image_digest, render_chat_prompt,
    ChatContentPart, ChatRenderOptions, ChatRole, ChatToolCall, ChatToolSpec, ChatTurn,
    ChatTurnContent, Inkling2BatchLane, Inkling2Config, Inkling2GpuSession, Inkling2KvConfig,
    Inkling2Model, Inkling2OpenOptions, Inkling2ShortConvCheckpoint, Inkling2TreeLane,
    Inkling2VisualOverride, InklingSpecialTokenIds, InklingStreamAdapter, PreparedInklingImage,
    DEFAULT_MAX_MERGED_TOKENS, MODEL_TYPE, SCONV_TREE_SPEC_CAPACITY, TEXT_MODEL_TYPE,
};
use metal::dflash::WalkGate;
use metal::kv_pool::PhysicalPage;
use metal::nn::{Buffer, GpuError};
use qwen3_5::generation::GenerationDefaults;
use qwen3_5::tokenizer::Tokenizer;
use qwen3_5::{CaptureGeometry as QwenCaptureGeometry, CapturePlan as QwenCapturePlan};
use sampling::verify_match::{verify_match, RowDraw, StopIds};
use sampling::Sampler;
use spec::{
    degrade, verify_tree_greedy_with_stops, Degraded, DeviceReport, Enablement, GateBytes,
    LaneVerifyInput, LookupWindow, MemoryGate, VerifyBudget, VerifyBudgetConfig, VerifyCostRegime,
};

use crate::config::{EngineConfig, EngineOpenOptions, SpeculativeConfig};
use crate::engine::{ContinuousIntake, Job, PrefixAffinity, Resident};
use crate::error::{invalid, EngineError, GenerationError};
use crate::info::EngineInfo;
use crate::memory_guard::{MemoryGuard, MemoryPressureLevel, MemoryPressureSource};
use crate::prefix_cache::PrefixCacheConfig;
use crate::request::{
    ContentPart, GenerationRequest, Message, Role, ToolChoice, VisualKind, VisualSource,
};
use crate::sampling::{
    SamplingOverrides, SamplingParams, SamplingResolution, SUFFIX_REPETITION_ALL,
};
use crate::stream::{FinishReason, Outcome};
use crate::thinking::{ThinkingBoundary, ThinkingBudgetState};

const CONFIG_FILE: &str = "config.json";
const TOKENIZER_FILE: &str = "tokenizer.json";
/// Interleaved prefill chunk size when active decode lanes are running concurrently,
/// bounding streaming inter-token latency (ITL).
const PREFILL_BLOCK_ROWS: usize = 512;
/// Cold MoE prefill chunk size when no decode lanes are active and unified memory
/// pressure is normal (`2112` tokens keeps `1055`-token `prefill_512` in 1 pass and
/// `4191`-token `prefill_2048` in 2 passes instead of 4, halving MoE weight streaming
/// passes and saturating `m128` TensorOps tiles with ~132 tokens/expert).
const PREFILL_COLD_BLOCK_ROWS: usize = 2112;
const MAX_INTERMEDIATE_CHECKPOINTS: usize = 32;
const FALLBACK_CHECKPOINT_STRIDE: usize = 256;
const MIN_INTERMEDIATE_CHECKPOINT_GAP: usize = 256;
const MIN_END_MESSAGE_CHECKPOINT_GAP: usize = 128;
/// Cap total hot zero-copy KV page + `ShortConv` checkpoint bytes retained by
/// [`InklingPrefixCache`]'s Radix Tree so multi-turn Peak RSS stays bounded
/// strictly within the pre-allocated `KvPagePool` hot-cache budget while holding
/// full `4K–6K` multi-checkpoint trunks without tip self-eviction.
const MAX_INKLING_PREFIX_CACHE_BYTES: usize = 1_536 * 1024 * 1024;
const PREPARED_IMAGE_CACHE_BUDGET_BYTES: usize = 128 * 1024 * 1024;
const VISUAL_FEATURE_CACHE_BUDGET_BYTES: usize = 256 * 1024 * 1024;
/// Maximum total verify rows that stay on the register-tiled `_m8` Indirect MoE GEMV
/// fast path across both Apple8 (M2 Ultra) and Apple10+ (M5 Max).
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

fn spec_tree_enabled() -> bool {
    std::env::var(INKLING_SPEC_TREE_ENV).ok().is_none_or(|v| {
        !matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "off"
        )
    })
}

/// Default `1x` Sparse-MoE proposal ceiling when not overridden on the CLI.
const DEFAULT_INKLING_SINGLE_LANE_MAX_PROPOSALS: usize = 7;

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
        for (idx, &tok) in prompt_tokens[..reusable].iter().enumerate() {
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
        .chain(STANDALONE_DRAFTER_KERNELS.iter().copied());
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

/// Rolling online MAP logistic calibration tracker regularized toward `prior`
/// (avoiding over-optimistic uncalibrated priors across multi-lane vs single-lane verify).
struct InklingCalibrationTracker {
    labels: Vec<dflash2::selector::CalibrationLabel>,
    cursor: usize,
    cycles: u64,
    refit_cycles: u64,
    max_drift: f32,
    prior: AcceptanceCalibration,
    current: AcceptanceCalibration,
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
        }
    }

    fn calibration(&self) -> AcceptanceCalibration {
        self.current
    }

    fn observe_cycle(&mut self, cycle_labels: &[dflash2::selector::CalibrationLabel]) {
        for &label in cycle_labels {
            if !is_valid_cal_label(&label) {
                continue;
            }
            if self.labels.len() < INKLING_CALIBRATION_MAX_LABELS {
                self.labels.push(label);
            } else {
                self.labels[self.cursor] = label;
                self.cursor = (self.cursor + 1) % INKLING_CALIBRATION_MAX_LABELS;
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

struct InklingSpeculator {
    drafter: Drafter,
    qwen_capture: QwenCapturePlan,
    scratch: DrafterScratch,
    batch_scratch: Option<DrafterBatchScratch>,
    min_proposals: usize,
    max_proposals: usize,
    single_lane_max_proposals: usize,
    confidence_threshold: Option<f32>,
    cumulative_confidence_gate: bool,
    lookup: LookupWindow,
    mask_token_id: u32,
    tree_verify_supported: bool,
    calibration_tracker: InklingCalibrationTracker,
    single_lane_tracker: InklingCalibrationTracker,
    verify_budget: VerifyBudget,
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
                eprintln!(
                    "genie: speculative drafter skipped ({}): {err}",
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
        let scratch = drafter
            .new_scratch(model.device())
            .map_err(|e| EngineError::Device(e.to_string()))?;

        let max_prop_cap = dcfg.max_proposals().max(1);
        let max_proposals = spec_cfg
            .max_proposals
            .map_or(max_prop_cap, |m| m.min(max_prop_cap));
        let single_lane_max_proposals = match spec_cfg.max_proposals {
            Some(_) => max_proposals,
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
        let min_proposals = spec_cfg.min_proposals.clamp(1, max_proposals);
        let lookup = LookupWindow::new(spec_cfg.lookup.window, max_proposals);
        let tree_verify_supported = model.supports_tree_verify();
        let has_moe_tensor = model.device().supports_moe_tensor_gemm();
        let w4a8_active = model.activation_format().uses_w4a8_prefill()
            && model.device().supports_w4a8_tensor_matmul()
            && model.config().text.hidden_size < 512;
        let max_tree_nodes = if spec_tree_enabled()
            && tree_verify_supported
            && has_moe_tensor
            && spec_cfg.max_proposals.is_none()
            && std::env::var_os(INKLING_SPEC_MAX_PROPOSALS_ENV).is_none()
            && dcfg.block_size >= 8
        {
            metal::nn::loop_ops::MAX_SHORTCONV_BATCHED_ROWS - 1
        } else {
            single_lane_max_proposals.max(max_proposals)
        };
        let regime = if has_moe_tensor {
            VerifyCostRegime::looped_moe_128_top8_tensor(w4a8_active)
        } else {
            VerifyCostRegime::looped_moe_128_top8(w4a8_active)
        };
        let verify_budget = VerifyBudget::new(VerifyBudgetConfig {
            max_lanes: max_concurrency.clamp(1, spec::MAX_VERIFY_LANES),
            max_lane_proposals: max_tree_nodes,
            max_total_rows: capture_rows.min(spec::MAX_VERIFY_LANES * 16),
            draft_overhead_ratio: if has_moe_tensor { 0.14 } else { 0.15 },
            min_node_probability: if has_moe_tensor { 0.04 } else { 0.10 },
            regime,
        });

        Ok(Self {
            drafter,
            qwen_capture,
            scratch,
            batch_scratch: None,
            min_proposals,
            max_proposals,
            single_lane_max_proposals,
            confidence_threshold,
            cumulative_confidence_gate,
            lookup,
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

    fn draft_single_lane(
        &mut self,
        model: &Inkling2Model,
        lane: &mut InklingSpecLane,
        anchor: u32,
        rotary_pos: u64,
        history: &[u32],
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
                if let Some(m) = spec::find_longest_suffix_match(
                    &history[..history.len() - 1],
                    &[],
                    anchor,
                    ext_cap,
                ) {
                    if m.match_tokens >= 8
                        && m.proposals.len() > tokens.len()
                        && m.proposals.starts_with(&tokens)
                    {
                        tokens.extend_from_slice(&m.proposals[tokens.len()..]);
                        return Ok(self.fallback_or_truncate(tokens, history, ext_cap));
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
        history: &[u32],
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

        if history.len() > spec::MIN_SUFFIX_MATCH_TOKENS {
            if let Some(m) =
                spec::find_longest_suffix_match(&history[..history.len() - 1], &[], anchor, cap)
            {
                if m.match_tokens >= 4 && !m.proposals.is_empty() {
                    let common = tokens
                        .iter()
                        .zip(m.proposals.iter())
                        .take_while(|(a, b)| a == b)
                        .count();
                    for (pos, est) in estimates.iter_mut().enumerate().take(common) {
                        let lk_surv = 0.94f32.powi((pos + 1) as i32);
                        *est = (*est).max(lk_surv);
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
        let (mut tokens, estimates, mut step_logits) = self
            .build_calibrated_chain_candidates(raw_tokens, &confs, anchor, history, cand_cap, cal);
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
            .map(|&(_, _, anchor, _, _, _, _)| {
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
                .map(|((_, lane, _, rpos, _, _, _), toks)| {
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

        for (req_idx, (raw, &(act_idx, _, anchor, _, history, max_allowed, _))) in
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
                self.build_calibrated_chain_candidates(raw, &confs, anchor, history, cap, cal);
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
        max_allowed: usize,
        remaining_tokens: Option<usize>,
        num_active_lanes: usize,
    ) -> Result<Option<(Option<ScoredDraftTree>, DraftTree, Vec<usize>)>, GenerationError> {
        let lookup_max = self
            .verify_budget
            .max_candidate_proposals_per_lane(num_active_lanes)
            .min(max_allowed);
        let base_cand_cap = self.single_lane_max_proposals.min(lookup_max);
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

        let suffix_match = (history.len() > spec::MIN_SUFFIX_MATCH_TOKENS)
            .then(|| {
                spec::find_longest_suffix_match(
                    &history[..history.len() - 1],
                    &[],
                    anchor,
                    lookup_max,
                )
            })
            .flatten();
        // Extract up to `lookup_max` (`15` on TensorOps targets, `7` on non-TensorOps) calibrated
        // best-first candidates so off-spine branches never crowd out deep greedy-spine slots, and
        // price `w = 2..=8` (`_m8`) vs `w = 9..=16` (`c2_r16` + 2nd `b8` Split-KV pass) against
        // measured M5 Max sunk-drafter round latencies.
        let is_long_lookup = matches!(
            &suffix_match,
            Some(m) if m.match_tokens >= 6 && m.proposals.len() > base_cand_cap
        );
        let cand_cap = match &suffix_match {
            Some(m) if is_long_lookup => m.proposals.len().min(lookup_max),
            _ => base_cand_cap,
        };
        let raw_cand_cap = if !is_long_lookup && num_active_lanes == 1 && self.tree_verify_supported
        {
            cand_cap.max(lookup_max).max(15)
        } else {
            cand_cap
        };
        let lookup_ref = suffix_match
            .as_ref()
            .filter(|m| num_active_lanes > 1 || m.match_tokens >= 6)
            .map(|m| LookupChain {
                match_tokens: m.match_tokens,
                proposals: &m.proposals[..m.proposals.len().min(raw_cand_cap)],
            });
        let calibration = if num_active_lanes == 1 {
            self.single_lane_calibration()
        } else {
            self.active_calibration()
        };
        let scored = self
            .drafter
            .read_scored_draft_tree(&self.scratch, anchor, raw_cand_cap, calibration, lookup_ref)
            .map_err(|e| GenerationError::Device(e.to_string()))?;

        let rem_max = remaining_tokens
            .map_or(lookup_max, |rem| rem.saturating_sub(1))
            .min(lookup_max);
        if !is_long_lookup && num_active_lanes == 1 && self.confidence_threshold.is_none() {
            let linear_cap = base_cand_cap.min(rem_max);
            let branch_cap = if self.tree_verify_supported {
                12usize.min(rem_max).max(linear_cap)
            } else {
                linear_cap
            };
            if let Some((tree, new_to_raw)) = Self::select_single_lane_verify_tree(
                &scored,
                linear_cap,
                branch_cap,
                self.min_proposals,
                false,
            ) {
                return Ok(Some((Some(scored), tree, new_to_raw)));
            }
        } else {
            let estimates = scored.node_estimates();
            let capped_estimates = &estimates[..estimates.len().min(cand_cap)];
            let plan = self.verify_budget.allocate(&[LaneVerifyInput {
                estimates: capped_estimates,
                max_proposals: cand_cap,
                remaining_tokens,
            }]);
            let plan_keep = plan.proposals_per_lane.first().copied().unwrap_or(0);
            if plan_keep >= self.min_proposals {
                let (tree, new_to_raw) = scored.to_tree_with_labels(plan_keep);
                return Ok(Some((Some(scored), tree, new_to_raw)));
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
                    Ok(Some((None, tree, Vec::new())))
                }
            }
            Degraded::SingleRow => Ok(None),
        }
    }

    fn single_lane_linear_round_cost(w: usize, long_ctx: bool) -> f32 {
        let rows = w.max(1);
        if rows == 1 {
            1.0
        } else if rows <= 8 {
            // Measured M5 Max sunk-drafter round cost with visit-2 command flush (`16.8 ms` at
            // `w=1` -> `19.8 ms` at `w=2` -> `28.8 ms` at `w=8`, `+0.088`/row inside `_m8`).
            1.18 + 0.088 * ((rows - 2) as f32)
        } else if long_ctx {
            // At `seq_len >= 512` (e.g. `733`-token VLM prompts), fixed Split-KV + DFlash2 context
            // overhead dilutes the `_m8 -> BM=16` relative step step-up (`~1.08x` vs `w=8`).
            1.85 + 0.025 * ((rows - 9) as f32)
        } else {
            // Single `BM = 16` TensorOps tile (`moe_gemm_w13_situ_q4_idx_tensor_m16` +
            // `q6_sg_tensor_m32` + 2-pass `b8` Split-KV, `~34.5 ms` at `w=9` -> `~38.5 ms` at `w=16`).
            2.04 + 0.036 * ((rows - 9) as f32)
        }
    }

    fn single_lane_tree_round_cost(w: usize, long_ctx: bool) -> f32 {
        Self::single_lane_linear_round_cost(w, long_ctx) + if w <= 8 { 0.010 } else { 0.025 }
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

    #[allow(clippy::type_complexity)]
    fn draft_scored_trees_batch(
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
            usize,
            Option<usize>,
        )],
        all_remaining: &[Option<usize>],
    ) -> Result<Vec<Option<(Option<ScoredDraftTree>, DraftTree, Vec<usize>)>>, GenerationError>
    {
        let block_size = self.drafter.config().block_size;
        if requests.is_empty() || block_size <= 1 {
            return Ok(vec![None; total_active_lanes]);
        }

        let _ = self.ensure_batch_scratch(model.device(), requests.len())?;
        let cand_cap_global = self
            .verify_budget
            .max_candidate_proposals_per_lane(total_active_lanes);
        let lookup_cap_global = if total_active_lanes <= 2 { 13 } else { 11 }
            .min(self.verify_budget.config().max_lane_proposals)
            .max(cand_cap_global);
        let base_lane_cap = self.max_proposals.min(cand_cap_global);
        let mask_id = self.mask_token_id;
        let mut lane_tokens = Vec::with_capacity(requests.len());
        let mut max_nodes_per_lane = Vec::with_capacity(requests.len());
        let mut suffix_matches = Vec::with_capacity(requests.len());

        for &(_, _, anchor, _, history, max_allowed, _) in requests.iter() {
            let mut v = vec![mask_id; block_size];
            v[0] = anchor;
            lane_tokens.push(v);
            let lookup_lim = lookup_cap_global.min(max_allowed).max(1);
            let sm = (history.len() > spec::MIN_SUFFIX_MATCH_TOKENS)
                .then(|| {
                    spec::find_longest_suffix_match(
                        &history[..history.len() - 1],
                        &[],
                        anchor,
                        lookup_lim,
                    )
                })
                .flatten();
            let base_lcap = base_lane_cap.min(max_allowed).max(1);
            let lcap = match &sm {
                Some(m) if m.match_tokens >= 6 && m.proposals.len() > base_lcap => {
                    m.proposals.len().min(lookup_lim)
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
                opt.as_ref().map(|m| LookupChain {
                    match_tokens: m.match_tokens,
                    proposals: &m.proposals[..m.proposals.len().min(lcap)],
                })
            })
            .collect();
        let calibration = self.active_calibration();
        let vocab = TargetVocabulary::borrow_inkling2(model.vocabulary_ref());

        let scored_trees = {
            let bs = self.batch_scratch.as_mut().expect("allocated above");
            let mut batch_lanes: Vec<BatchDraftLane<'_>> = requests
                .iter_mut()
                .zip(lane_tokens.iter())
                .map(|((_, lane, _, rpos, _, _, _), toks)| {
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
                .commit_and_draft_scored_trees_batch_with_lookup(
                    bs,
                    Some(&self.qwen_capture),
                    extra_commits,
                    &mut batch_lanes,
                    &vocab,
                    &max_nodes_per_lane,
                    calibration,
                    &lookup_refs,
                )
                .map_err(|e| GenerationError::Device(e.to_string()))?
        };

        let mut scored_by_active: Vec<Option<(ScoredDraftTree, usize)>> =
            vec![None; total_active_lanes];
        for ((scored, &lcap), &(act_idx, _, _, _, _, _, _)) in scored_trees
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
        let budget_inputs: Vec<LaneVerifyInput<'_>> = (0..total_active_lanes)
            .map(|i| match &scored_by_active[i] {
                Some((sc, cap)) => LaneVerifyInput {
                    estimates: sc.node_estimates(),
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
        let plan = self
            .verify_budget
            .allocate_with_distinct_lanes(&budget_inputs, distinct_lanes.max(1));

        let mut history_by_active: Vec<Option<(u32, &[u32], usize)>> =
            vec![None; total_active_lanes];
        for &(act_idx, _, anchor, _, history, max_allowed, _) in requests.iter() {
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
            let keep = plan.proposals_per_lane.get(i).copied().unwrap_or(0);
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
        let allow_batch_branches = sum_branch_e > sum_spine_e * branch_overhead;

        let mut result = Vec::with_capacity(total_active_lanes);
        for i in 0..total_active_lanes {
            let chosen_tree = if allow_batch_branches {
                branch_choices[i].take()
            } else {
                spine_choices[i].take().or_else(|| branch_choices[i].take())
            };
            match (scored_by_active[i].take(), chosen_tree) {
                (Some((scored, _)), Some((tree, new_to_raw, _))) => {
                    result.push(Some((Some(scored), tree, new_to_raw)));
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
                                    result.push(Some((None, tree, Vec::new())));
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

struct InklingRadixRestored {
    depth: usize,
    global_pages: Vec<Arc<PhysicalPage>>,
    local_base_page: usize,
    local_pages: Vec<Arc<PhysicalPage>>,
    shortconv: Inkling2ShortConvCheckpoint,
    drafter: Option<DrafterContextSnapshot>,
}

/// Zero-copy Radix prefix cache backed by [`cache::PrefixCache`] + dual-tier
/// [`KvPagePool`] physical pages (`Global` `[0..depth)` + `Local` SWA `[depth - W .. depth)`)
/// and compact exact-FP32 [`Inkling2ShortConvCheckpoint`] sidecars.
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
        }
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

    fn now_ms(&self) -> u64 {
        u64::try_from(self.epoch.elapsed().as_millis()).unwrap_or(u64::MAX)
    }

    fn namespace(&self, with_drafter: bool) -> Namespace {
        let kv_tag = if with_drafter {
            format!("global-local-{}+dflash2", self.kv_format.as_str())
        } else {
            format!("global-local-{}", self.kv_format.as_str())
        };
        Namespace::new(&self.model_key, &self.weights_key, &kv_tag).with_salt(&self.salt)
    }

    fn evict_fraction(&mut self, fraction: f64) {
        if fraction <= 0.0 {
            return;
        }
        let clamped = (fraction as f32).clamp(0.0, 1.0);
        let _ = self.inner.evict_fraction(clamped);
    }

    fn stats(&self) -> cache::Stats {
        self.inner.stats()
    }

    fn probe_longest_match(
        &mut self,
        prompt_tokens: &[u32],
        visual_spans: &[VisualPrefixSpan],
        require_drafter: bool,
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
        let _ = self.inner.gc(now_ms);
        let ns = self.namespace(require_drafter);
        let key_tokens = build_cache_key_tokens(prompt_tokens, visual_spans);
        let matched = self
            .inner
            .match_prefix(&ns, &key_tokens[..query_len], now_ms);
        let snap = matched.snapshot()?;
        let depth = snap.depth();
        if depth == 0 || !depth.is_multiple_of(self.page_size) {
            return None;
        }
        let shortconv = Inkling2ShortConvCheckpoint::from_bytes(&snap.state().convolution).ok()?;
        let drafter = decode_drafter_snapshot_opt(&snap.state().recurrent).ok()?;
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
        if self
            .inner
            .insert(&ns, &key_tokens[..depth], &pages, Some(snapshot))
            .is_ok()
        {
            // `Tree::insert` initializes new segments with `last_access = 0`; touch the
            // newly inserted path at `now_ms` before running `gc` so checkpoints inserted
            // after `now_ms > ttl_ms` are not treated as stale or cold leaves.
            drop(self.inner.match_prefix(&ns, &key_tokens[..depth], now_ms));
        }
        drop(pages);
        let _ = self.inner.gc(now_ms);
    }
}

/// UTF-8 and stop-string holdback filter matching [`crate::resident`]'s streaming contract.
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
    enqueued_at: std::time::Instant,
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
    generated: Vec<u32>,
    anchor: u32,
    queued: VecDeque<u32>,
    thinking_budget: Option<ThinkingBudgetState>,
    ignore_eos: bool,
}

impl ActiveRun {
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
    prepared_image_cache: RefCell<InklingPreparedImageCache>,
    visual_feature_cache: InklingVisualFeatureCache,
    memory_guard: MemoryGuard,
    eos: BTreeSet<u32>,
    thinking_boundary: Option<ThinkingBoundary>,
    startup_overrides: SamplingOverrides,
    model_sampling: SamplingOverrides,
    info: EngineInfo,
    prefill_latency: crate::scheduler_policy::PrefillLatencyTracker,
    #[cfg(test)]
    decode_forward_count: usize,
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
                eprintln!(
                    "genie: speculative drafter skipped ({}): {err}",
                    scfg.drafter.display()
                );
                skip_speculator = true;
            }
            Err(err) => return Err(EngineError::Model(err.to_string())),
        }
    }
    let extra_kernels = inkling_device_kernels();
    let (mut model, weight_identity) = Inkling2Model::open_with_options(
        directory,
        Inkling2OpenOptions::new()
            .with_kv_config(kv_cfg)
            .with_extra_kernels(&extra_kernels)
            .with_compute_identity(config.prefix_cache.is_some())
            .with_residency_policy(options.expert_residency)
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
        let probed_default = match model.device().probe_spec_roofline() {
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
                let fallback = if model.device().supports_tensor_matmul() {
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
        crate::speculative::spec_max_lanes_with_default(probed_default)
    } else {
        crate::speculative::DEFAULT_SPEC_MAX_LANES
    };

    let model_key = format!(
        "inkling2/{}/{}",
        inkling_cfg.text.num_hidden_layers, inkling_cfg.text.loop_config.num_passes
    );
    let weights_key = weight_identity.unwrap_or_else(|| "default".to_string());
    let prefix_cache = config.prefix_cache.as_ref().map(|cfg| {
        InklingPrefixCache::new(cfg).with_model_facts(
            inkling_cfg.text.sliding_window_size,
            config.kv_format,
            model_key,
            weights_key,
        )
    });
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
            cold_tier: None,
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
        prepared_image_cache: RefCell::new(InklingPreparedImageCache::new(
            PREPARED_IMAGE_CACHE_BUDGET_BYTES,
        )),
        visual_feature_cache: InklingVisualFeatureCache::new(VISUAL_FEATURE_CACHE_BUDGET_BYTES),
        memory_guard: MemoryGuard::new(pressure),
        eos,
        thinking_boundary,
        startup_overrides: config.overrides.clone(),
        model_sampling,
        info,
        prefill_latency: crate::scheduler_policy::PrefillLatencyTracker::default(),
        #[cfg(test)]
        decode_forward_count: 0,
        #[cfg(all(test, feature = "device-tests"))]
        speculative_batch_steps: 0,
    })
}

fn to_sampler_params(p: SamplingParams) -> sampling::Params {
    sampling::Params {
        temperature: p.temperature,
        top_k: p.top_k,
        top_p: p.top_p,
        min_p: p.min_p,
        repetition_penalty: p.repetition_penalty,
        presence_penalty: p.presence_penalty,
        frequency_penalty: p.frequency_penalty,
        suffix_repetition_length: if p.suffix_repetition_length == SUFFIX_REPETITION_ALL {
            sampling::WHOLE_REQUEST
        } else {
            p.suffix_repetition_length
        },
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
        let decoded: Vec<DecodedImageItem> = if misses.len() <= 1 {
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
        let raw_tokens = self
            .tokenizer
            .encode(&rendered)
            .map_err(|e| GenerationError::Tokenizer(e.to_string()))?;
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
    ) {
        let Some(pending) = run.pending_checkpoints.take() else {
            return;
        };
        let prompt_tokens = &run.all_tokens[..run.prompt_len];
        if pending.with_drafter {
            if let (Some(spec), Some(lane), Some(cache)) = (
                speculator.as_ref(),
                run.spec_lane.as_mut(),
                prefix_cache.as_mut(),
            ) {
                let saved_committed = lane.context.committed.max(pending.full_committed);
                let geom = spec.drafter.geometry();
                for (d, sconv) in &pending.entries {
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
                        );
                    }
                }
                lane.context.committed = saved_committed;
            }
        } else if let Some(cache) = prefix_cache.as_mut() {
            for (d, sconv) in &pending.entries {
                cache.insert_checkpoint(
                    prompt_tokens,
                    &pending.visual_keys,
                    *d,
                    &run.session,
                    sconv,
                    None,
                    false,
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
            generated: Vec::new(),
            anchor,
            queued: VecDeque::new(),
            thinking_budget,
            ignore_eos,
        }
    }

    fn ensure_kv_pool_headroom(&mut self, needed_tokens: usize) {
        let page = self.model.page_size().max(1);
        let needed_pages = needed_tokens.div_ceil(page).saturating_add(4);
        for frac in [0.25, 0.50, 0.75, 1.0] {
            let g_free = self.model.global_kv_pool().free_pages();
            let l_free = self.model.local_kv_pool().free_pages();
            if g_free >= needed_pages && l_free >= needed_pages {
                break;
            }
            let Some(cache) = &mut self.prefix_cache else {
                break;
            };
            cache.evict_fraction(frac);
        }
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
        let banned_set: BTreeSet<u32> = resolved.banned_tokens.into_iter().collect();
        let seed = job.request.seed.unwrap_or(0);
        if let Err(err) = sampler.reset(to_sampler_params(resolved.params), &banned_set, seed) {
            self.recycle_session(session);
            self.recycle_sampler(sampler);
            self.recycle_spec_lane(spec_lane);
            job.fail(map_gpu_error(err));
            forget(intake);
            return AdmitOutcome::Settled;
        }
        for &tok in &prompt_tokens {
            sampler.push_history(tok);
        }

        let visual_keys: Vec<VisualPrefixSpan> = prepared_visuals.iter().map(|s| s.key).collect();
        let has_spec = self.speculator.is_some();
        let mut cached_tokens = 0usize;
        let restored = self
            .prefix_cache
            .as_mut()
            .and_then(|cache| cache.probe_longest_match(&prompt_tokens, &visual_keys, has_spec));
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
            enqueued_at: std::time::Instant::now(),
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
                cache.probe_longest_match(&task.prompt_tokens, &visual_keys, has_spec)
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
                Self::flush_run_pending_checkpoints(prefix_cache, speculator, run);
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

        let needs_spec_commit = self.speculator.is_some()
            && task.spec_lane.is_some()
            && (!ckpt_depths.is_empty() || task.job.request.max_tokens.is_none_or(|m| m > 1));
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

            let eff_chunk_len = chunk_len.saturating_add(committed_extra);
            self.prefill_latency
                .observe(eff_chunk_len, fwd_t0.elapsed().as_secs_f64() * 1000.0);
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
                        for (&d, sconv) in ckpt_depths.iter().zip(sconv_ckpts.iter()) {
                            lane.context.committed = d as u64;
                            let dsnap = lane.context.snapshot(&geom).ok();
                            if let Some(ds) = dsnap.as_ref() {
                                if let Some(cache) = &mut self.prefix_cache {
                                    cache.insert_checkpoint(
                                        &task.prompt_tokens,
                                        &visual_keys,
                                        d,
                                        &task.session,
                                        sconv,
                                        Some(ds),
                                        true,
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
                for (&d, sconv) in ckpt_depths.iter().zip(sconv_ckpts.iter()) {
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
                            cache.insert_checkpoint(
                                &task.prompt_tokens,
                                &visual_keys,
                                d,
                                &task.session,
                                sconv,
                                dsnap.as_ref(),
                                has_spec,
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
                    && (!*is_fused || task.job.request.max_tokens.is_none_or(|m| m > 1))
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
        self.prefill_latency
            .observe(total_rows, fwd_t0.elapsed().as_secs_f64() * 1000.0);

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
            let lane_needs_spec =
                !is_fused_final || task.job.request.max_tokens.is_none_or(|m| m > 1);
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
        run.job.finish(outcome);
        if let Some(i) = intake.as_deref_mut() {
            i.forget_job(&events);
        }
        // Populate `prefix_cache` immediately after signaling stream completion so client
        // `eof_ms` never blocks on copying `DrafterContext` snapshots, while the very next
        // request admitted on this resident thread still sees every checkpoint hot in cache.
        if finish_reason != FinishReason::Cancelled {
            let _ = Self::flush_run_pending_prefill_spec(&self.model, &self.speculator, &mut run);
            Self::flush_run_pending_checkpoints(&mut self.prefix_cache, &self.speculator, &mut run);
        }
        self.recycle_active_run(run);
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
                            if run.should_flush_checkpoints_early(&self.speculator) {
                                Self::flush_run_pending_checkpoints(
                                    &mut self.prefix_cache,
                                    &self.speculator,
                                    run,
                                );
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

    fn step_single_speculative(&mut self, run: &mut ActiveRun) -> Result<(), GenerationError> {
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
            Self::flush_run_pending_checkpoints(&mut self.prefix_cache, &self.speculator, run);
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
            && run.sampler.is_greedy()
            && run.sampler.can_batch_rows();

        if use_tree && was_synced && max_spec_proposals >= 1 {
            let ptc_opt = run.pending_tree_compaction.take();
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
                    max_spec_proposals,
                    remaining_opt,
                    1,
                )?
            } else {
                if let Some(ptc) = ptc_opt {
                    self.model
                        .compact_accepted_tree(&mut run.session, &ptc.snapshot, &ptc.accepted_rows)
                        .map_err(map_model_error)?;
                }
                None
            };
            if let Some((scored_opt, tree, new_to_raw)) = drafted {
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
                    let sampler = &mut run.sampler;
                    self.model
                        .forward_trees_with(&mut tree_lane, |enc, logits| {
                            sampler.encode_draw_rows(enc, logits, 0, w, step_base)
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
                if let Some(spec) = &mut self.speculator {
                    spec.verify_budget.observe_step(1, w, verify_us);
                    if let Some(scored) = &scored_opt {
                        let labels = scored.collect_labels(
                            &tree,
                            &new_to_raw,
                            &ver.accepted_rows,
                            &target_next,
                        );
                        spec.observe_single_lane_calibration_cycle(&labels);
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

            // `draft_single_scored_tree` already flushed any pending compaction + commit and chose 1-row decode:
            let anchor = run.anchor;
            let t_verify = Instant::now();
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
            let verify_us = t_verify.elapsed().as_secs_f64() * 1.0e6;
            if let Some(spec) = &mut self.speculator {
                spec.verify_budget.observe_step(1, 1, verify_us);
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

        let use_calibrated_chain = run.sampler.is_greedy()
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
            let verify_us = t_verify.elapsed().as_secs_f64() * 1.0e6;
            if let Some(spec) = &mut self.speculator {
                spec.verify_budget.observe_step(1, 1, verify_us);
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
            spec.verify_budget.observe_step(1, w, verify_us);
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
        if draftable_count <= 1 {
            // Single-draftable-lane case: flush all pending commits in one encoder first.
            Self::flush_active_pending_commits(
                &mut self.prefix_cache,
                &mut self.speculator,
                &self.model,
                active,
            )?;
        } else {
            // Multi-lane batched case (`draftable_count >= 2`): flush only prefill-scale
            // commits and any non-contiguous tree compactions up front, keeping per-step
            // `lane.pending_commit` slices deferred so `commit_and_draft_*_batch` fuses
            // all lanes' `capture_projection` + `kv_fused` + DFlash2 draft in ONE CB!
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

        let use_tree = spec_tree_enabled()
            && self.model.device().supports_moe_tensor_gemm()
            && self
                .speculator
                .as_ref()
                .is_some_and(|s| s.tree_verify_supported)
            && num_lanes <= metal::nn::loop_ops::MAX_BATCHED_STATE_LANES
            && active
                .iter()
                .all(|r| r.sampler.is_greedy() && r.sampler.can_batch_rows());

        if use_tree {
            let all_remaining: Vec<Option<usize>> = active
                .iter()
                .map(|r| r.max_tokens.map(|m| m.saturating_sub(r.generated.len())))
                .collect();
            let drafted_trees = if draftable_count == 1 {
                let idx = proposal_rooms.iter().position(|&r| r >= 1).unwrap();
                let run = &mut active[idx];
                let rpos = run.session.seq_len() as u64;
                let spec = self.speculator.as_mut().expect("checked above");
                let lane = run.spec_lane.as_mut().expect("checked above");
                let single = spec.draft_single_scored_tree(
                    &self.model,
                    &mut run.session,
                    None,
                    lane,
                    run.anchor,
                    rpos,
                    &run.all_tokens,
                    proposal_rooms[idx],
                    all_remaining[idx],
                    num_lanes,
                )?;
                let mut v = vec![None; num_lanes];
                v[idx] = single;
                v
            } else {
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
                        reqs.push((idx, lane, anchor, rpos, history, room, all_remaining[idx]));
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
                    num_lanes,
                    &mut extra_commits,
                    &mut reqs,
                    &all_remaining,
                )?
            };

            if drafted_trees.iter().all(Option::is_none) {
                return Ok(false);
            }

            let mut trees_per_lane = Vec::with_capacity(num_lanes);
            let mut scored_per_lane = Vec::with_capacity(num_lanes);
            let mut maps_per_lane = Vec::with_capacity(num_lanes);
            let mut lane_offsets = Vec::with_capacity(num_lanes);
            let mut snap_positions = Vec::with_capacity(num_lanes);
            let mut snapshots = Vec::with_capacity(num_lanes);
            let mut step_bases = Vec::with_capacity(num_lanes);
            let mut total_rows = 0usize;

            for (run, item) in active.iter().zip(drafted_trees) {
                let (sc_opt, tree, map) = match item {
                    Some((sc, tr, mp)) => (sc, tr, mp),
                    None => (
                        None,
                        InklingSpeculator::chain_to_linear_tree(run.anchor, &[]),
                        Vec::new(),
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
                            samplers[i].encode_draw_rows(
                                enc,
                                logits,
                                lane_offsets[i],
                                trees_per_lane[i].width(),
                                step_bases[i],
                            )?;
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
                            samplers[i].encode_draw_rows(
                                enc,
                                logits,
                                lane_offsets[i],
                                trees_per_lane[i].width(),
                                step_bases[i],
                            )?;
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

            let mut accepted_rows_all: Vec<Option<Vec<usize>>> = vec![None; num_lanes];
            let mut emitted_all: Vec<Option<Vec<u32>>> = vec![None; num_lanes];
            let mut all_labels = Vec::new();
            let mut failed_lanes: Vec<(usize, GenerationError)> = Vec::new();

            for i in 0..num_lanes {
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
                }
                accepted_rows_all[i] = Some(ver.accepted_rows);
                emitted_all[i] = Some(ver.emitted_tokens);
            }

            if !all_labels.is_empty() {
                if let Some(spec) = &mut self.speculator {
                    spec.observe_calibration_cycle(&all_labels);
                }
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

        // 2. Calibrated linear-chain speculative drafting (`VerifyBudget` + `CalibrationTracker`):
        let use_calibrated_chain = active.iter().all(|r| r.sampler.is_greedy())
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
                    let lane = run.spec_lane.as_mut().expect("checked above");
                    if room >= 1 {
                        reqs.push((
                            idx,
                            lane,
                            anchor,
                            rpos,
                            history,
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
                let step = run.generated.len() as u64;
                let rem_room = run
                    .max_tokens
                    .map_or(usize::MAX, |m| m.saturating_sub(run.generated.len()));
                if run.generated.len() == 1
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
                match self.admit_job(job, in_flight, &mut intake) {
                    AdmitOutcome::Settled => {}
                    AdmitOutcome::Prefilling(task) => prefilling.push_back(*task),
                    AdmitOutcome::Active(run) => active.push(*run),
                }
            }

            if active.is_empty() && prefilling.is_empty() && pending.is_empty() {
                break;
            }

            // 3. Prefill scheduling:
            // - When `active` is empty (no live decode streams yet) and unified memory
            //   pressure is normal, advance up to `PREFILL_COLD_BLOCK_ROWS` (`1088`) rows
            //   per pass with balanced tail splitting.
            // - When `active` is non-empty, cap interleaved prefill passes via the EWMA
            //   latency tracker (bounded by `PREFILL_BLOCK_ROWS`) so streaming ITL stays
            //   within target.
            let uncontended =
                active.is_empty() && self.memory_guard.level() != MemoryPressureLevel::Critical;
            let prefill_block_cap = if uncontended {
                PREFILL_COLD_BLOCK_ROWS
            } else {
                self.prefill_latency
                    .interleaved_chunk_limit(PREFILL_BLOCK_ROWS)
            };
            let mut max_prefill_passes = if active.is_empty() {
                prefilling.len()
            } else {
                usize::from(!prefilling.is_empty())
            };
            let mut prefill_passes = 0usize;
            while prefill_passes < max_prefill_passes {
                let next_idx = if prefilling.len() <= 1 {
                    0
                } else {
                    let candidates: Vec<crate::scheduler_policy::PrefillCandidate> = prefilling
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
                            crate::scheduler_policy::PrefillCandidate {
                                slot_index: i,
                                remaining_rows: t.prefill_end.saturating_sub(t.cursor),
                                enqueued_at: t.enqueued_at,
                                is_visual_leader,
                            }
                        })
                        .collect();
                    crate::scheduler_policy::select_next_prefill_slot(
                        &candidates,
                        std::time::Instant::now(),
                        crate::scheduler_policy::DEFAULT_SRPT_AGING_WINDOW,
                    )
                    .unwrap_or(0)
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
                let (chunk_end, is_fused_final, has_visual) =
                    Self::next_prefill_plan(&task, prefill_block_cap, uncontended);
                if has_visual {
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
                            ((task.prefill_end / page) * page).min(base_cursor + prefill_block_cap);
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
                    let pack_cap = if !first_has_ckpt
                        && packed_rows <= 160
                        && self.memory_guard.level() != MemoryPressureLevel::Critical
                    {
                        PREFILL_COLD_BLOCK_ROWS
                    } else {
                        prefill_block_cap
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
                            let (n_end, n_fused, n_vis) =
                                Self::next_prefill_plan(&next_task, prefill_block_cap, false);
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
                            if !n_vis && !next_has_ckpt && packed_rows + n_rows <= pack_cap {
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
                    self.step_prefill_text_group(group, &mut active, &mut prefilling, &mut intake);
                }
            }

            // Settle any newly promoted lane that has `max_tokens == Some(0)`, cancelled,
            // or already emitted Token 0 via fused final prefill.
            self.drain_and_settle_active(&mut active, &mut intake);
            if active.is_empty() {
                continue;
            }

            self.ensure_kv_pool_headroom(active.len().saturating_mul(8));

            // 4. Advance active decode / speculative verification lanes together.
            let step_outcome: Result<(), GenerationError> =
                if active.len() == 1 && prefilling.is_empty() && self.speculator.is_some() {
                    let res = self.step_single_speculative(&mut active[0]);
                    if let Err(err) = res {
                        let run = active.remove(0);
                        self.fail_active_run(run, err, &mut intake);
                    }
                    Ok(())
                } else if active.len() >= 2
                    && prefilling.is_empty()
                    && decode_batch_enabled()
                    && self.speculator.is_some()
                {
                    match self.try_step_speculative_batch(&mut active, &mut intake) {
                        Ok(true) => Ok(()),
                        Ok(false) => self.step_decode_lanes(&mut active, &mut intake),
                        Err(err) => Err(err),
                    }
                } else {
                    self.step_decode_lanes(&mut active, &mut intake)
                };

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
        }
    }

    fn enforce_memory_pressure(&mut self) {
        match self.memory_guard.enforce(None) {
            None => {}
            Some(crate::memory_guard::ShedAction::TrimWarn(_)) => {
                if let Some(cache) = &mut self.prefix_cache {
                    if cache.stats().live_bytes > (cache.hot_bytes / 2) as u64 {
                        cache.evict_fraction(0.25);
                    }
                }
                self.free_sessions.truncate(4);
                self.free_samplers.truncate(4);
                self.free_spec_lanes.truncate(4);
            }
            Some(crate::memory_guard::ShedAction::ClearCritical(_)) => {
                if let Some(cache) = &mut self.prefix_cache {
                    cache.evict_fraction(1.0);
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

impl Resident for InklingResident {
    fn info(&self) -> EngineInfo {
        self.info.clone()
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
            hot_bytes: 16 * 1024 * 1024 * 1024,
            ttl_ms: 60_000,
            admission_total_bytes: 16 * 1024 * 1024 * 1024,
            admission_session_bytes: 16 * 1024 * 1024 * 1024,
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
    fn inkling2_splash_config_int8_kv_and_int8_activations_match_dflash2_greedy_with_prefix_cache()
    {
        let _gpu_guard = INKLING_GPU_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let (model_dir, draft_dir) = write_synthetic_inkling_and_dflash("splash-int8");
        let base_dir = model_dir.parent().unwrap().to_path_buf();

        let prefix_cfg = PrefixCacheConfig {
            page_size: 4,
            gdn_chunk: 1,
            hot_bytes: 32 * 1024 * 1024,
            ttl_ms: 60_000,
            admission_total_bytes: 64 * 1024 * 1024,
            admission_session_bytes: 64 * 1024 * 1024,
            salt: "splash-int8".to_string(),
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
}
