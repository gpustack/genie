//! Speculative decoding on the execution thread.
//!
//! # What lives here
//!
//! The drafter, its scratch and its committed context, all resident beside the
//! target and sharing its device and its queue. There is one device, one kernel
//! library and one residency set for both models, which is what lets the drafter
//! borrow the target's vocabulary rather than loading a second copy of it.
//!
//! # The round
//!
//! One round is:
//!
//! 1. the target's gated-delta state is captured, because a block is a bet and
//!    the target advances that state over rows a rejection may cut away;
//! 2. the drafter proposes, on the device, and hands back only compact ids;
//! 3. the target runs the whole block in one forward;
//! 4. each row is drawn from the target's own fully processed distribution,
//!    with the accepted prefix already in the penalty history;
//! 5. the draws are matched against the proposals, which decides what to emit;
//! 6. if the block was cut short, the captured state is restored and the
//!    surviving rows are replayed with the ordinary forward.
//!
//! # What never crosses the device boundary
//!
//! A vocabulary logit row and a hidden row stay on the device. What comes back
//! is a token id per row and the counts the loop branches on. That is the whole
//! reason to draft rather than predict on the host.

use std::fmt;
use std::path::Path;

#[cfg(feature = "acceptance")]
use dflash2::SelectorReadback;
use dflash2::{Drafter, DrafterContext, DrafterError, DrafterScratch, TargetVocabulary};
use metal::dflash::WalkGate;
use qwen3_5::model::Model;
use qwen3_5::prefix::StateError;
#[cfg(feature = "acceptance")]
use qwen3_5::prefix::{GatedDelta, StateLayout};

use crate::config::SpeculativeConfig;
use crate::error::GenerationError;

/// Why a speculator could not be built or could not run.
#[derive(Debug)]
pub enum SpeculativeError {
    /// The drafter checkpoint could not be opened.
    Drafter(DrafterError),
    /// The target's state could not be captured or restored.
    State(StateError),
    /// A device call failed.
    Device(String),
    /// A drafter forward produced a shape the loop cannot use.
    Shape(String),
    /// The drafter's weights do not fit the configured budget.
    MemoryDoesNotFit {
        /// What the ledger says the drafter's weights occupy.
        resident: usize,
        /// The budget.
        budget: usize,
    },
    /// The memory gate refused the drafter.
    ///
    /// The gate is a precondition on loading, not on enabling: a drafter that
    /// does not fit the device is never loaded, so the feature stays off and
    /// the numbers that produced the refusal are reported.
    GateRefused {
        /// The numbers behind the refusal.
        report: GateReport,
    },
}

/// The numbers behind the memory gate's decision.
///
/// Reported whatever the decision was. A refusal that cannot say what it
/// refused on is not evidence, and an admission that cannot say what it cost
/// is not a measurement.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GateReport {
    /// The bytes the device had to hold, headroom included.
    pub required: u64,
    /// The bytes the device had.
    pub available: u64,
    /// The headroom the gate kept.
    pub headroom_bytes: u64,
    /// Whether the environment forced the gate open.
    pub forced: bool,
}

impl GateReport {
    /// The bytes the device was asked to hold, without the headroom.
    pub fn resident(&self) -> u64 {
        self.required.saturating_sub(self.headroom_bytes)
    }
}

impl fmt::Display for GateReport {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{} bytes needed, {} bytes available, {} bytes of headroom",
            self.required, self.available, self.headroom_bytes
        )
    }
}

impl From<&spec::GateDecision> for GateReport {
    fn from(decision: &spec::GateDecision) -> Self {
        Self {
            required: decision.required,
            available: decision.available,
            headroom_bytes: decision.headroom_bytes,
            forced: decision.forced,
        }
    }
}

/// The rotary coordinate a rotary field takes.
///
/// A distinct type so the token counter and the coordinate cannot be
/// mixed at a call boundary. The drafter's ring is addressed by the
/// counter and its rotary field by the coordinate; a call that confuses
/// the two is a type error rather than a wrong answer on the device.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RotaryPosition(u64);

impl RotaryPosition {
    /// The coordinate for `counter` under `offset`.
    ///
    /// `None` when the sum leaves the range a rotary field takes. A
    /// counter that does not fit `i64` is refused rather than wrapped,
    /// and a negative result is refused rather than clamped.
    pub fn for_counter(counter: usize, offset: i64) -> Option<Self> {
        rotary_coordinate(counter, offset).map(Self)
    }

    /// The coordinate as the number the device takes.
    pub fn as_u64(self) -> u64 {
        self.0
    }
}

/// The rotary coordinate for `counter` under `offset`.
///
/// The arithmetic is checked on both sides:
///
/// - a counter that does not fit `i64` is `None`, because
///   `(usize::MAX as i64) == -1` on 64-bit platforms and a wrapped
///   counter would be a negative coordinate,
/// - `counter + offset` overflowing `i64` is `None`,
/// - a negative coordinate is `None`,
/// - a coordinate that does not fit `u64` is `None`.
///
/// CPU-only: it touches no model and no device.
pub(crate) fn rotary_coordinate(counter: usize, offset: i64) -> Option<u64> {
    let counter = i64::try_from(counter).ok()?;
    let coordinate = counter.checked_add(offset)?;
    u64::try_from(coordinate).ok()
}

/// The drafter's block forward, as the engine's boundary reaches it.
///
/// The rotary argument is the **rotary coordinate**, not the token
/// counter. The trait exists so the boundary can be pinned on a host
/// with no device: a test implements it with a recorder and reads the
/// value that would have reached the drafter's rotary field.
pub trait DraftForward {
    /// The drafter's own block forward over `tokens`.
    ///
    /// `rotary` is the rotary coordinate. The ring's own counter is
    /// not this argument and is not derived from it.
    fn forward(&mut self, tokens: &[u32], rotary: RotaryPosition) -> Result<(), SpeculativeError>;
}

impl fmt::Display for SpeculativeError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Drafter(error) => write!(formatter, "the drafter could not run: {error}"),
            Self::State(error) => {
                write!(formatter, "the gated-delta state could not move: {error}")
            }
            Self::Device(error) => write!(formatter, "the device refused the block: {error}"),
            Self::Shape(error) => {
                write!(formatter, "the block loop got an unusable shape: {error}")
            }
            Self::MemoryDoesNotFit { resident, budget } => write!(
                formatter,
                "the drafter needs {resident} bytes and the budget is {budget}"
            ),
            Self::GateRefused { report } => write!(
                formatter,
                "the drafter does not fit the device with headroom: {report}"
            ),
        }
    }
}

impl std::error::Error for SpeculativeError {}

/// The drafter and the context it keeps, resident beside the target.
/// What the drafter's allocations add up to, by owner.
///
/// Acceptance-only. Every figure is the sum of allocations that were actually
/// made, read from the same layout each allocator used.
#[cfg(feature = "acceptance")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LedgerBreakdown {
    /// The drafter's own weights.
    pub weights: usize,
    /// The drafter's per-round scratch.
    pub scratch: usize,
    /// The drafter's context rings.
    pub rings: usize,
    /// The target's gated-delta snapshot, restored on every rollback.
    pub snapshot: usize,
    /// The buffer the target's captured rows are laid into.
    pub capture: usize,
}

#[cfg(feature = "acceptance")]
impl LedgerBreakdown {
    /// The three allocations that belong to the drafter.
    pub fn own(&self) -> usize {
        self.weights + self.scratch + self.rings
    }

    /// All five.
    pub fn resident(&self) -> usize {
        self.own() + self.snapshot + self.capture
    }
}

/// Environment override controlling equal-width best-first tree verification
/// (`GENIE_SPEC_TREE=0` forces linear-chain drafting and verification; default ON = `1`).
pub const SPEC_TREE_ENV: &str = "GENIE_SPEC_TREE";

/// Parse `GENIE_SPEC_TREE` into a boolean (`true` by default unless `0`/`false`/`off`/`no`).
pub fn parse_spec_tree_env(raw: Option<&str>) -> bool {
    match raw.map(str::trim) {
        None | Some("") => true,
        Some(val) => !matches!(
            val.to_ascii_lowercase().as_str(),
            "0" | "false" | "off" | "no"
        ),
    }
}

/// Whether equal-width best-first tree verification is enabled by environment.
pub fn spec_tree_enabled() -> bool {
    parse_spec_tree_env(std::env::var(SPEC_TREE_ENV).ok().as_deref())
}

const MIN_MARGINAL_NODE_PROB: f32 = 0.025;
const MIN_ROOT_FLOOR_PROB: f32 = 0.20;
/// Maximum per-lane drafted nodes when `num_lanes >= 3` (`W <= 8`), keeping
/// `3x..4x` inside `M <= 32` (`tensor_m32`) and `8x` inside `M <= 64` (`w4a8_m64`).
const MULTI_LANE_WIDE_MAX_NODES: usize = 7;

/// Hardware-grounded relative round-latency model derived from
/// [`metal::nn::RooflineProfile`] (`t8_us`, `t16_us`, `t32_us`) and active
/// quantization mode (`w4a8_active`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TreeRooflineCost {
    /// Whether Apple10+ Metal 4 tensor matmul (`m32` / `w4a8`) is supported.
    pub supports_tensor_matmul: bool,
    /// Whether W4A8 MXU activation quantization is active (`rows >= 9`).
    pub w4a8_active: bool,
    /// Probed `t16_us / t8_us` Q4G64 GEMM latency ratio, if measured.
    pub gemm_r16_over_r8: Option<f64>,
    /// Probed `t32_us / t8_us` Q4G64 GEMM latency ratio, if measured.
    pub gemm_r32_over_r8: Option<f64>,
    /// Active KV context length in tokens (used to price `BQ = 64` GQA Split-KV
    /// `q_block` crossings at `>= 8K` KV).
    pub kv_tokens: usize,
    /// Query-to-KV head ratio (`num_q_heads / num_kv_heads`), or `0` when unknown.
    pub gqa_ratio: usize,
    /// Whether stochastic GPU rejection sampling (`temperature > 0`) runs per row.
    pub is_stochastic: bool,
    /// Whether `rows = 8` already dispatches the `M = 16` quantized tensor tile,
    /// making `rows = 9..=16` GEMM cost nearly flat.
    pub mxu_uniform_m16: bool,
    /// Online measured marginal KV-pass cost in milliseconds per attention pass
    /// per `1,000` KV tokens (`0.0` falls back to the analytical `q_block` model).
    pub per_pass_ms_per_1k_kv: f64,
    /// Online measured short-context baseline step latency in milliseconds
    /// paired with `per_pass_ms_per_1k_kv` (`0.0` disables millisecond-ratio pricing).
    pub base_step_ms: f64,
    /// Split-KV pass geometry matching the active Metal attention dispatch.
    pub kv_pass_geometry: spec::verify_budget::KvPassGeometry,
}

impl TreeRooflineCost {
    /// Construct a Roofline cost model without a cached probe profile.
    pub const fn new(supports_tensor_matmul: bool, w4a8_active: bool) -> Self {
        Self {
            supports_tensor_matmul,
            w4a8_active,
            gemm_r16_over_r8: None,
            gemm_r32_over_r8: None,
            kv_tokens: 0,
            gqa_ratio: 0,
            is_stochastic: false,
            mxu_uniform_m16: false,
            per_pass_ms_per_1k_kv: 0.0,
            base_step_ms: 0.0,
            kv_pass_geometry: spec::verify_budget::KvPassGeometry::RowBlock8,
        }
    }

    /// Construct a Roofline cost model grounded in an optional [`metal::nn::RooflineProfile`].
    pub fn from_profile(
        supports_tensor_matmul: bool,
        w4a8_active: bool,
        profile: Option<&metal::nn::RooflineProfile>,
    ) -> Self {
        let valid = profile.filter(|p| {
            p.t8_us > 0.0
                && p.t16_us > 0.0
                && p.t32_us > 0.0
                && p.t8_us.is_finite()
                && p.t16_us.is_finite()
                && p.t32_us.is_finite()
                && p.t16_us >= p.t8_us
                && p.t32_us >= p.t16_us
        });
        Self {
            supports_tensor_matmul,
            w4a8_active,
            gemm_r16_over_r8: valid.map(|p| (p.t16_us / p.t8_us).clamp(1.0, 3.0)),
            gemm_r32_over_r8: valid.map(|p| (p.t32_us / p.t8_us).clamp(1.0, 4.0)),
            kv_tokens: 0,
            gqa_ratio: 0,
            is_stochastic: false,
            mxu_uniform_m16: false,
            per_pass_ms_per_1k_kv: 0.0,
            base_step_ms: 0.0,
            kv_pass_geometry: spec::verify_budget::KvPassGeometry::RowBlock8,
        }
    }

    /// Attach active KV length, GQA ratio, sampling regime, and quantized tiling mode
    /// so long-context verify pricing accounts for Split-KV pass crossings and
    /// per-row stochastic sampling overhead.
    pub const fn with_kv_geometry(
        mut self,
        kv_tokens: usize,
        gqa_ratio: usize,
        is_stochastic: bool,
        mxu_uniform_m16: bool,
    ) -> Self {
        self.kv_tokens = kv_tokens;
        self.gqa_ratio = gqa_ratio;
        self.is_stochastic = is_stochastic;
        self.mxu_uniform_m16 = mxu_uniform_m16;
        self
    }

    /// Attach online measured KV-pass slope (`per_pass_ms_per_1k_kv`) and
    /// short-context baseline step latency (`base_step_ms`) so `8 -> 9` row/lane
    /// KV-pass crossings are priced by measured hardware `ms/pass`.
    pub const fn with_measured_kv_pass(
        mut self,
        per_pass_ms_per_1k_kv: f64,
        base_step_ms: f64,
    ) -> Self {
        self.per_pass_ms_per_1k_kv = per_pass_ms_per_1k_kv;
        self.base_step_ms = base_step_ms;
        self
    }

    /// Attach the Split-KV query-block geometry matching Metal attention dispatch.
    pub const fn with_kv_pass_geometry(
        mut self,
        kv_pass_geometry: spec::verify_budget::KvPassGeometry,
    ) -> Self {
        self.kv_pass_geometry = kv_pass_geometry;
        self
    }

    /// Relative round cost for single-lane `W in 9..=16` (`k in 8..=15`) vs `W = 8`,
    /// paired with the hysteresis multiplier required to step past `W = 8`.
    fn single_lane_wide_cost(self, k: usize) -> (f64, f64) {
        const FIXED_ROUND_SHARE: f64 = 0.22;
        const GEMM_ROUND_SHARE: f64 = 0.78;
        let extra = k.saturating_sub(7) as f64;
        // Per-row stochastic GPU rejection sampling adds a fixed overhead per
        // extra verify row; its relative share shrinks smoothly as KV grows.
        let stochastic_penalty = if self.is_stochastic {
            let per_row = 0.0018 + 0.0007 / (1.0 + (self.kv_tokens as f64 / 65_536.0));
            per_row * extra
        } else {
            0.0
        };
        let (base_cost, hysteresis) = if self.supports_tensor_matmul && self.w4a8_active {
            if self.mxu_uniform_m16 {
                // `rows = 8` already dispatches the `M = 16` quantized tensor tile,
                // so `rows = 9..=16` stays inside the same GEMM tile.
                (1.01 + 0.0040 * extra, 1.02)
            } else {
                // Dual-resident quantized activation mode switches from skinny GEMM
                // at `rows = 8` to the `M = 16` quantized tile at `rows = 9..=16`.
                // Honor the measured `t16 / t8` ratio within quantized tile bounds.
                let r16 = self.gemm_r16_over_r8.map_or(1.14, |r| r.clamp(1.02, 1.22));
                (
                    FIXED_ROUND_SHARE + GEMM_ROUND_SHARE * r16 + 0.0040 * extra,
                    1.02,
                )
            }
        } else if self.supports_tensor_matmul {
            // Honor measured `t16 / t8` down to the non-quantized tensor tile floor
            // (`1.25`) so fast tensor hardware can widen high-yield stochastic trees
            // instead of over-penalizing at `1.45`.
            let r16 = self.gemm_r16_over_r8.map_or(1.75, |r| r.clamp(1.25, 3.0));
            (
                FIXED_ROUND_SHARE + GEMM_ROUND_SHARE * r16 + 0.0040 * extra,
                1.04,
            )
        } else {
            let r16 = self.gemm_r16_over_r8.map_or(1.50, |r| r.clamp(1.02, 3.0));
            (
                FIXED_ROUND_SHARE + GEMM_ROUND_SHARE * r16 + 0.0045 * extra,
                1.05,
            )
        };

        // Prefer real online measured `per_pass_ms_per_1k_kv` when calibrated:
        // prices `passes = ceil(rows / 8)` directly under
        // `expected_accepted / (step_cost_ms + per_pass_ms * kv_passes)`.
        if self.per_pass_ms_per_1k_kv > 0.0
            && self.base_step_ms > 0.0
            && self.kv_tokens > 0
            && self.per_pass_ms_per_1k_kv.is_finite()
            && self.base_step_ms.is_finite()
        {
            let kv_1k = self.kv_tokens as f64 / 1_000.0;
            let base_passes = self.kv_pass_geometry.effective_passes(8);
            let wide_passes = self.kv_pass_geometry.effective_passes(1 + k);
            let base_total_ms =
                self.base_step_ms + self.per_pass_ms_per_1k_kv * kv_1k * base_passes;
            let wide_total_ms = self.base_step_ms * (base_cost + stochastic_penalty)
                + self.per_pass_ms_per_1k_kv * kv_1k * wide_passes;
            return ((wide_total_ms / base_total_ms).max(1.0), hysteresis);
        }

        // Cold-start analytical fallback before online KV-pass observations arrive.
        let q_block_penalty = if self.kv_tokens >= 8_192 && self.gqa_ratio > 0 {
            let base_q_blocks = (8usize.saturating_mul(self.gqa_ratio)).div_ceil(64).max(1);
            let wide_q_blocks = ((1 + k).saturating_mul(self.gqa_ratio)).div_ceil(64).max(1);
            if wide_q_blocks > base_q_blocks {
                let extra_blocks = (wide_q_blocks - base_q_blocks) as f64;
                let block_weight = if self.w4a8_active { 0.065 } else { 0.085 };
                extra_blocks * block_weight * (self.kv_tokens as f64 / 65_536.0).clamp(0.25, 1.50)
            } else {
                0.0
            }
        } else {
            0.0
        };
        (base_cost + q_block_penalty + stochastic_penalty, hysteresis)
    }

    /// Relative round cost for dual-lane (`num_lanes == 2`) verify rows `rows in 2..=32`.
    fn dual_lane_cost(self, rows: usize) -> f64 {
        if rows <= 16 {
            1.00 + 0.0020 * (rows.saturating_sub(2) as f64)
        } else if self.supports_tensor_matmul && self.w4a8_active {
            1.07 + 0.0025 * ((rows - 16) as f64)
        } else if self.supports_tensor_matmul {
            let r32_over_r16 = match (self.gemm_r16_over_r8, self.gemm_r32_over_r8) {
                (Some(r16), Some(r32)) if r16 > 0.0 => (r32 / r16).clamp(1.0, 1.6),
                _ => 1.08,
            };
            let base = 0.22 + 0.78 * r32_over_r16 + 0.03;
            base + 0.0025 * ((rows - 16) as f64)
        } else {
            1.35 + 0.0035 * ((rows - 16) as f64)
        }
    }

    /// Relative round cost for dual-lane verify steps incorporating per-lane KV
    /// attention pass crossings (`8 -> 9` rows/lane) via either online measured
    /// `per_pass_ms_per_1k_kv` or the analytical Split-KV `q_block` fallback.
    fn dual_lane_cost_for_lane_rows(
        self,
        rows: usize,
        lane0_rows: usize,
        lane1_rows: usize,
    ) -> f64 {
        let gemm_cost = self.dual_lane_cost(rows);
        if self.per_pass_ms_per_1k_kv > 0.0
            && self.base_step_ms > 0.0
            && self.kv_tokens > 0
            && self.per_pass_ms_per_1k_kv.is_finite()
            && self.base_step_ms.is_finite()
        {
            let kv_1k = self.kv_tokens as f64 / 1_000.0;
            let base_passes = 2.0 * self.kv_pass_geometry.effective_passes(1);
            let cur_passes = self.kv_pass_geometry.effective_passes(lane0_rows)
                + self.kv_pass_geometry.effective_passes(lane1_rows);
            let base_total_ms =
                self.base_step_ms + self.per_pass_ms_per_1k_kv * kv_1k * base_passes;
            let step_total_ms =
                self.base_step_ms * gemm_cost + self.per_pass_ms_per_1k_kv * kv_1k * cur_passes;
            return (step_total_ms / base_total_ms).max(1.0);
        }
        let kv_penalty = if self.kv_tokens >= 8_192 && self.gqa_ratio > 0 {
            let base_q_blocks =
                2usize.saturating_mul((8usize.saturating_mul(self.gqa_ratio)).div_ceil(64).max(1));
            let cur_q_blocks = (lane0_rows.saturating_mul(self.gqa_ratio))
                .div_ceil(64)
                .max(1)
                + (lane1_rows.saturating_mul(self.gqa_ratio))
                    .div_ceil(64)
                    .max(1);
            if cur_q_blocks > base_q_blocks {
                let extra_blocks = (cur_q_blocks - base_q_blocks) as f64;
                let block_weight = if self.w4a8_active { 0.055 } else { 0.085 };
                extra_blocks * block_weight * (self.kv_tokens as f64 / 65_536.0).clamp(0.25, 1.50)
            } else {
                0.0
            }
        } else {
            0.0
        };
        gemm_cost + kv_penalty
    }
}

fn step_relative_cost(num_lanes: usize, rows: usize, w4a8_active: bool) -> f64 {
    if rows <= 32 {
        1.00 + 0.0010 * (rows.saturating_sub(num_lanes) as f64)
    } else if w4a8_active {
        1.35 + 0.0010 * (rows.saturating_sub(32) as f64)
    } else {
        1.72 + 0.0010 * (rows.saturating_sub(32) as f64)
    }
}

/// Resolve the maximum candidate drafted tree nodes (excluding root anchor) per
/// lane before dynamic Roofline pruning, honoring an optional explicit
/// `SpeculativeConfig::max_proposals` override (`--speculative-max-proposals`).
pub fn spec_tree_max_nodes_for_lanes(
    num_lanes: usize,
    supports_tensor_matmul: bool,
    w4a8_active: bool,
    explicit_max_proposals: Option<usize>,
) -> usize {
    let hard_cap = metal::nn::GDN_TREE_MAX_WIDTH.saturating_sub(1);
    if let Some(explicit) = explicit_max_proposals {
        return explicit.min(hard_cap);
    }
    if supports_tensor_matmul && num_lanes <= 2 {
        // `1x` (`M <= 16`) and `2x` (`M <= 32`, inside a single `m32` tile)
        // expose up to 15 candidate nodes per lane (`W <= 16`) to the Roofline
        // throughput optimizer.
        hard_cap
    } else if !supports_tensor_matmul || num_lanes <= 4 {
        MULTI_LANE_WIDE_MAX_NODES
    } else if num_lanes <= 8 {
        if w4a8_active {
            MULTI_LANE_WIDE_MAX_NODES
        } else {
            3usize
        }
    } else {
        1usize
    }
}

/// Resolve the candidate drafted tree node ceiling for single-lane verification.
pub fn spec_tree_max_nodes(
    supports_tensor_matmul: bool,
    explicit_max_proposals: Option<usize>,
) -> usize {
    spec_tree_max_nodes_for_lanes(
        1,
        supports_tensor_matmul,
        qwen3_5::model::active_w4a8_prefill(),
        explicit_max_proposals,
    )
}

/// Select the drafted tree node count (`0..=15`) for a single-lane decode step
/// by maximizing expected accepted tokens per unit round latency `E[1 + sum est] / cost(W)`
/// under `cost_model`.
pub fn select_single_lane_tree_nodes_with_cost(
    estimates: &[f32],
    max_nodes: usize,
    cost_model: TreeRooflineCost,
) -> usize {
    let hard_cap = max_nodes
        .min(estimates.len())
        .min(metal::nn::GDN_TREE_MAX_WIDTH.saturating_sub(1));
    if hard_cap == 0 {
        return 0;
    }
    let mut avail = 0usize;
    for &est in estimates.iter().take(hard_cap) {
        if !est.is_finite() || est < MIN_MARGINAL_NODE_PROB {
            break;
        }
        avail += 1;
    }
    if avail == 0 {
        return usize::from(estimates[0].is_finite() && estimates[0] > 0.0);
    }

    let fast_cap = avail.min(MULTI_LANE_WIDE_MAX_NODES);
    let mut cum_exp = 1.0f64;
    let mut best_fast_k = 1usize;
    let mut best_fast_rate = f64::NEG_INFINITY;
    for (idx, &est) in estimates.iter().take(fast_cap).enumerate() {
        let k = idx + 1;
        cum_exp += est.clamp(0.0, 1.0) as f64;
        let cost = 1.00 + 0.0020 * (k as f64);
        let rate = cum_exp / cost;
        if rate >= best_fast_rate {
            best_fast_rate = rate;
            best_fast_k = k;
        }
    }
    if avail <= MULTI_LANE_WIDE_MAX_NODES {
        return best_fast_k;
    }

    let (_, hysteresis) = cost_model.single_lane_wide_cost(8);
    let mut best_k = best_fast_k;
    let mut best_wide_rate = best_fast_rate * hysteresis;
    for (idx, &est) in estimates
        .iter()
        .enumerate()
        .take(avail)
        .skip(MULTI_LANE_WIDE_MAX_NODES)
    {
        let k = idx + 1;
        cum_exp += est.clamp(0.0, 1.0) as f64;
        let (cost, _) = cost_model.single_lane_wide_cost(k);
        let rate = cum_exp / cost;
        if rate > best_wide_rate {
            best_wide_rate = rate;
            best_k = k;
        }
    }
    best_k
}

/// Select the drafted tree node count (`0..=15`) for a single-lane decode step
/// under default non-W4A8 Roofline ratios.
#[cfg(test)]
pub fn select_single_lane_tree_nodes(
    estimates: &[f32],
    max_nodes: usize,
    supports_tensor_matmul: bool,
) -> usize {
    select_single_lane_tree_nodes_with_cost(
        estimates,
        max_nodes,
        TreeRooflineCost::new(supports_tensor_matmul, false),
    )
}

/// Allocate per-lane drafted tree node counts across `lane_estimates` (`L >= 2`),
/// aligning total verify rows `M = L + sum(nodes)` to the highest-efficiency
/// hardware matmul tile class (`m16 / m32 <= 32` including `2 x 16 = 32`,
/// `w4a8_m64 <= 64`) under `cost_model`.
pub fn allocate_multi_lane_tree_budgets_with_cost(
    lane_estimates: &[&[f32]],
    lane_remaining_tokens: &[usize],
    max_capture_rows: usize,
    cost_model: TreeRooflineCost,
) -> Vec<usize> {
    let num_lanes = lane_estimates.len();
    if num_lanes == 0 {
        return Vec::new();
    }
    let supports_tensor_matmul = cost_model.supports_tensor_matmul;
    let w4a8_active = cost_model.w4a8_active;
    let hard_cap = metal::nn::GDN_TREE_MAX_WIDTH.saturating_sub(1);

    // At `L == 2` on Apple10 (`supports_tensor_matmul`), `2 x 16 = 32` rows fit
    // inside one `m32` tile (`q4_matmul_tensor_m32` or `w4a8_m32_sk2`). Optimize
    // `E[tokens] / dual_lane_cost(rows)` across `M <= min(32, max_capture_rows)`.
    if supports_tensor_matmul && num_lanes == 2 {
        let max_total_rows = 32usize.min(max_capture_rows.max(2));
        let mut eff_rem = [1.0f32; 2];
        for (k, rem) in eff_rem.iter_mut().enumerate() {
            *rem = lane_remaining_tokens
                .get(k)
                .copied()
                .unwrap_or(usize::MAX)
                .clamp(1, 256) as f32;
        }
        let max_rem = eff_rem[0].max(eff_rem[1]).max(1.0);
        let lag_weights = [
            0.70 + 0.30 * (eff_rem[0] / max_rem),
            0.70 + 0.30 * (eff_rem[1] / max_rem),
        ];

        let mut held = [0usize; 2];
        let mut pick_order = Vec::with_capacity(max_total_rows.saturating_sub(2));
        let mut cum_expected = Vec::with_capacity(max_total_rows.saturating_sub(2) + 1);
        let mut lane_rows_at_pick = Vec::with_capacity(max_total_rows.saturating_sub(2) + 1);
        cum_expected.push(2.0f64);
        lane_rows_at_pick.push([1usize, 1usize]);

        while 2 + pick_order.len() < max_total_rows {
            let mut best_lane: Option<usize> = None;
            let mut best_prio = f32::NEG_INFINITY;
            for k in 0..2 {
                let avail = lane_estimates[k].len().min(hard_cap);
                if held[k] >= avail {
                    continue;
                }
                let est = lane_estimates[k][held[k]];
                if !est.is_finite() || est < MIN_MARGINAL_NODE_PROB {
                    continue;
                }
                let prio = est * lag_weights[k];
                let take = match best_lane {
                    None => true,
                    Some(cur) => prio > best_prio || (prio == best_prio && held[k] < held[cur]),
                };
                if take {
                    best_lane = Some(k);
                    best_prio = prio;
                }
            }
            let Some(winner) = best_lane else {
                break;
            };
            let est = lane_estimates[winner][held[winner]].clamp(0.0, 1.0) as f64;
            let prev = *cum_expected.last().unwrap_or(&2.0);
            held[winner] += 1;
            pick_order.push(winner);
            cum_expected.push(prev + est);
            lane_rows_at_pick.push([1 + held[0], 1 + held[1]]);
        }

        let mut best_picks = 0usize;
        let mut best_fast_rate = 2.0 / cost_model.dual_lane_cost_for_lane_rows(2, 1, 1);
        for (picks, &expected) in cum_expected
            .iter()
            .enumerate()
            .take(pick_order.len() + 1)
            .skip(1)
        {
            let rows = 2 + picks;
            if rows > 16 {
                break;
            }
            let [l0, l1] = lane_rows_at_pick[picks];
            let rate = expected / cost_model.dual_lane_cost_for_lane_rows(rows, l0, l1);
            if rate >= best_fast_rate {
                best_fast_rate = rate;
                best_picks = picks;
            }
        }
        let mut best_wide_rate = best_fast_rate * 1.02;
        for (picks, &expected) in cum_expected
            .iter()
            .enumerate()
            .take(pick_order.len() + 1)
            .skip(1)
        {
            let rows = 2 + picks;
            if rows <= 16 {
                continue;
            }
            let [l0, l1] = lane_rows_at_pick[picks];
            let rate = expected / cost_model.dual_lane_cost_for_lane_rows(rows, l0, l1);
            if rate > best_wide_rate {
                best_wide_rate = rate;
                best_picks = picks;
            }
        }

        let mut allocated = vec![0usize; 2];
        for &k in &pick_order[..best_picks] {
            allocated[k] += 1;
        }
        return allocated;
    }

    let lane_node_cap = MULTI_LANE_WIDE_MAX_NODES.min(hard_cap);
    // At `L in 3..=4` (`M <= 32`) or on non-tensor hardware, all `L * 8` candidate rows
    // already fit inside a single bandwidth-bound weight read (`q4_matmul_tensor_m32`).
    if !supports_tensor_matmul || num_lanes <= 4 {
        let cap_rows = max_capture_rows.max(num_lanes);
        let mut out: Vec<usize> = lane_estimates
            .iter()
            .map(|est| {
                est.iter()
                    .take(lane_node_cap)
                    .take_while(|&&e| e.is_finite() && e >= MIN_MARGINAL_NODE_PROB)
                    .count()
            })
            .collect();
        while num_lanes + out.iter().sum::<usize>() > cap_rows {
            let Some((victim, _)) =
                out.iter()
                    .enumerate()
                    .filter(|(_, &c)| c > 0)
                    .min_by(|&(a, &ca), &(b, &cb)| {
                        lane_estimates[a][ca - 1]
                            .total_cmp(&lane_estimates[b][cb - 1])
                            .then_with(|| cb.cmp(&ca))
                    })
            else {
                break;
            };
            out[victim] -= 1;
        }
        return out;
    }

    let max_total_rows = 64usize.min(max_capture_rows.max(num_lanes)).max(num_lanes);

    let mut eff_rem = Vec::with_capacity(num_lanes);
    let mut max_rem = 1.0f32;
    for k in 0..num_lanes {
        let rem = lane_remaining_tokens
            .get(k)
            .copied()
            .unwrap_or(usize::MAX)
            .clamp(1, 256) as f32;
        if rem > max_rem {
            max_rem = rem;
        }
        eff_rem.push(rem);
    }
    let lag_weights: Vec<f32> = eff_rem
        .iter()
        .map(|&r| 0.70 + 0.30 * (r / max_rem))
        .collect();

    let mut held = vec![0usize; num_lanes];
    let mut pick_order = Vec::with_capacity(max_total_rows.saturating_sub(num_lanes));
    let mut cum_expected = Vec::with_capacity(max_total_rows - num_lanes + 1);
    cum_expected.push(num_lanes as f64);

    // Phase A: when capped to `M <= 32` (`!w4a8_active`), guarantee 1 root proposal on
    // every lane with `p_0 >= MIN_ROOT_FLOOR_PROB` so no request stalls at 1 token/round.
    if !w4a8_active && max_total_rows >= 2 * num_lanes {
        let mut root_lanes: Vec<usize> = (0..num_lanes)
            .filter(|&k| {
                !lane_estimates[k].is_empty() && lane_estimates[k][0] >= MIN_ROOT_FLOOR_PROB
            })
            .collect();
        root_lanes.sort_by(|&a, &b| {
            let sa = lane_estimates[a][0] * lag_weights[a];
            let sb = lane_estimates[b][0] * lag_weights[b];
            sb.total_cmp(&sa).then_with(|| a.cmp(&b))
        });
        for k in root_lanes {
            if num_lanes + pick_order.len() >= max_total_rows {
                break;
            }
            let est = lane_estimates[k][0].clamp(0.0, 1.0) as f64;
            let prev = *cum_expected.last().unwrap_or(&(num_lanes as f64));
            held[k] = 1;
            pick_order.push(k);
            cum_expected.push(prev + est);
        }
    }

    // Phase B: best-first greedy cross-lane expansion up to `max_total_rows`.
    while num_lanes + pick_order.len() < max_total_rows {
        let mut best_lane: Option<usize> = None;
        let mut best_priority = f32::NEG_INFINITY;
        for k in 0..num_lanes {
            let avail = lane_estimates[k].len().min(lane_node_cap);
            if held[k] >= avail {
                continue;
            }
            let est = lane_estimates[k][held[k]];
            if !est.is_finite() || est < MIN_MARGINAL_NODE_PROB {
                continue;
            }
            let prio = est * lag_weights[k];
            let take = match best_lane {
                None => true,
                Some(cur) => prio > best_priority || (prio == best_priority && held[k] < held[cur]),
            };
            if take {
                best_lane = Some(k);
                best_priority = prio;
            }
        }
        let Some(winner) = best_lane else {
            break;
        };
        let est = lane_estimates[winner][held[winner]].clamp(0.0, 1.0) as f64;
        let prev = *cum_expected.last().unwrap_or(&(num_lanes as f64));
        held[winner] += 1;
        pick_order.push(winner);
        cum_expected.push(prev + est);
    }

    let max_filled = num_lanes + pick_order.len();
    let mut candidate_ceilings = vec![max_filled];
    if 32 > num_lanes && 32 < max_filled {
        candidate_ceilings.push(32);
    }
    candidate_ceilings.sort_unstable();
    candidate_ceilings.dedup();

    let mut best_rows = candidate_ceilings[0];
    let mut best_rate = f64::NEG_INFINITY;
    for &rows in &candidate_ceilings {
        let exp_toks = cum_expected[rows - num_lanes];
        let rate = exp_toks / step_relative_cost(num_lanes, rows, w4a8_active);
        if rate > best_rate {
            best_rate = rate;
            best_rows = rows;
        }
    }

    let mut allocated = vec![0usize; num_lanes];
    for &k in &pick_order[..best_rows.saturating_sub(num_lanes)] {
        allocated[k] += 1;
    }
    allocated
}

/// Allocate per-lane drafted tree node counts across `lane_estimates` (`L >= 2`).
#[cfg(test)]
pub fn allocate_multi_lane_tree_budgets(
    lane_estimates: &[&[f32]],
    lane_remaining_tokens: &[usize],
    max_capture_rows: usize,
    supports_tensor_matmul: bool,
    w4a8_active: bool,
) -> Vec<usize> {
    allocate_multi_lane_tree_budgets_with_cost(
        lane_estimates,
        lane_remaining_tokens,
        max_capture_rows,
        TreeRooflineCost::new(supports_tensor_matmul, w4a8_active),
    )
}

/// Environment variable overriding the maximum concurrent lanes verified per
/// speculative batch cycle (`GENIE_SPEC_MAX_LANES=0` or `1` disables multi-lane
/// speculative batching; defaults to `8` so `2x`, `4x`, and `8x` verify in one
/// shared pass).
pub const SPEC_MAX_LANES_ENV: &str = "GENIE_SPEC_MAX_LANES";

/// Default maximum lanes scheduled per speculative batch round when no
/// hardware Roofline probe is available.
pub const DEFAULT_SPEC_MAX_LANES: usize = 8;

/// Hard upper bound on lanes per speculative batch round (`16 * 8 = 128 <= BLOCK_ROWS_LIMIT`).
pub const MAX_SPEC_BATCH_LANES: usize = 16;

/// Parse an explicit `GENIE_SPEC_MAX_LANES` override (`None` when unset/empty/invalid).
pub fn parse_spec_max_lanes_override(raw: Option<&str>) -> Option<usize> {
    raw.map(str::trim)
        .filter(|s| !s.is_empty())
        .and_then(|val| val.parse::<usize>().ok())
        .map(|v| v.min(MAX_SPEC_BATCH_LANES))
}

/// Parse `GENIE_SPEC_MAX_LANES` into a lane cap (`0` or `1` disables multi-lane
/// speculative batching; values above `MAX_SPEC_BATCH_LANES` clamp cleanly).
pub fn parse_spec_max_lanes_env(raw: Option<&str>) -> usize {
    parse_spec_max_lanes_override(raw).unwrap_or(DEFAULT_SPEC_MAX_LANES)
}

/// Resolve the active multi-lane speculative batch cap from environment,
/// falling back to `probed_default` (from [`metal::nn::Device::probe_spec_roofline`]).
pub fn spec_max_lanes_with_default(probed_default: usize) -> usize {
    parse_spec_max_lanes_override(std::env::var(SPEC_MAX_LANES_ENV).ok().as_deref())
        .unwrap_or(probed_default)
        .min(MAX_SPEC_BATCH_LANES)
}

/// Resolve the active multi-lane speculative batch cap from environment.
pub fn spec_max_lanes() -> usize {
    parse_spec_max_lanes_env(std::env::var(SPEC_MAX_LANES_ENV).ok().as_deref())
}

/// Surviving target capture slice staged for one multi-lane [`SpeculatorLane`].
#[derive(Debug, Clone, Copy)]
pub struct PendingLaneCommit {
    pub slot_row_offset: usize,
    pub rows: usize,
    pub rotary_base: u64,
}

/// Per-request drafter state for multi-lane speculative decoding.
///
/// Shares the single resident [`Drafter`] weights and batched scratch on
/// [`Speculator`] while isolating each active request's KV rings, staged
/// target-capture commit, and drafted tree/chain proposals.
pub struct SpeculatorLane {
    context: DrafterContext,
    pending_commit: Option<PendingLaneCommit>,
    pending: Vec<u32>,
    pending_tree: Option<dflash2::selector::DraftTree>,
    pending_scored_tree: Option<dflash2::ScoredDraftTree>,
    pending_sampled_chain: Option<dflash2::SampledDraftChain>,
    ema_accept_succ: f64,
    ema_accept_trials: f64,
    accept_observations: u64,
    pub synced_pos: usize,
}

impl fmt::Debug for SpeculatorLane {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "SpeculatorLane {{ committed: {}, synced_pos: {}, has_commit: {} }}",
            self.context.committed,
            self.synced_pos,
            self.pending_commit.is_some()
        )
    }
}

impl SpeculatorLane {
    pub fn reset(&mut self) {
        self.pending.clear();
        self.pending_tree = None;
        self.pending_scored_tree = None;
        self.pending_sampled_chain = None;
        self.pending_commit = None;
        self.context.committed = 0;
        self.context.has_target_anchor = false;
        self.context.clear_staged();
        self.ema_accept_succ = 0.0;
        self.ema_accept_trials = 0.0;
        self.accept_observations = 0;
        self.synced_pos = 0;
    }

    /// Record one completed speculative verification round using right-censored
    /// step trials (`censored = max_depth > 0 && accepted_drafts >= max_depth`)
    /// so full-tree accepts at compact `W` climb smoothly without censoring lock-in.
    pub fn observe_tree_accept(&mut self, accepted_drafts: usize, max_depth: usize) {
        let depth = max_depth.max(accepted_drafts);
        let censored = depth > 0 && accepted_drafts >= depth;
        let trials = accepted_drafts + usize::from(!censored);
        if trials == 0 {
            return;
        }
        self.ema_accept_succ = 0.85 * self.ema_accept_succ + (accepted_drafts as f64);
        self.ema_accept_trials = 0.85 * self.ema_accept_trials + (trials as f64);
        self.accept_observations = self.accept_observations.saturating_add(1);
    }

    /// Posterior expected accepted tokens on a 7-step draft spine, blending this
    /// lane's right-censored step observations with `prior_ema_accepted`.
    pub fn effective_ema_accepted(&self, prior_ema_accepted: f64) -> f64 {
        let prior_p = infer_step_prob_from_ema(prior_ema_accepted);
        if self.accept_observations == 0 || self.ema_accept_trials <= 0.0 {
            return expected_chain_tokens_for_prob(7, prior_p);
        }
        const PRIOR_TRIALS: f64 = 3.0;
        let post_p = ((PRIOR_TRIALS * prior_p + self.ema_accept_succ)
            / (PRIOR_TRIALS + self.ema_accept_trials))
            .clamp(0.05, 0.96);
        expected_chain_tokens_for_prob(7, post_p)
    }

    pub fn context_rows(&self, geometry: &dflash2::DrafterGeometry) -> usize {
        self.context.context_rows(geometry)
    }

    pub fn snapshot_context(
        &self,
        geometry: &dflash2::DrafterGeometry,
    ) -> Result<dflash2::DrafterContextSnapshot, SpeculativeError> {
        self.context
            .snapshot(geometry)
            .map_err(SpeculativeError::Drafter)
    }

    pub fn restore_context(
        &mut self,
        snapshot: &dflash2::DrafterContextSnapshot,
        geometry: &dflash2::DrafterGeometry,
    ) -> Result<(), SpeculativeError> {
        self.pending_commit = None;
        self.context
            .restore(snapshot, geometry)
            .map_err(SpeculativeError::Drafter)
    }

    pub fn stage_commit(
        &mut self,
        slot_row_offset: usize,
        rows: usize,
        rotary_base: u64,
        block_size: usize,
        enabled: bool,
    ) {
        if !enabled || rows == 0 {
            return;
        }
        self.pending_commit = Some(PendingLaneCommit {
            slot_row_offset,
            rows: rows.min(block_size),
            rotary_base,
        });
    }

    pub fn has_pending_commit(&self) -> bool {
        self.pending_commit.is_some()
    }

    pub fn pending_commit_offset(&self) -> Option<usize> {
        self.pending_commit.map(|p| p.slot_row_offset)
    }

    pub fn clear_pending_commit(&mut self) {
        self.pending_commit = None;
    }

    pub fn take_tree(&mut self) -> Option<dflash2::selector::DraftTree> {
        self.pending_tree.take()
    }

    pub fn take_scored_tree(&mut self) -> Option<dflash2::ScoredDraftTree> {
        self.pending_scored_tree.take()
    }

    pub fn take_sampled_chain(&mut self) -> Option<dflash2::SampledDraftChain> {
        self.pending_sampled_chain.take()
    }

    pub fn take_chain(&mut self) -> Vec<u32> {
        std::mem::take(&mut self.pending)
    }
}

/// Surviving target capture rows staged at the end of round `t` so round `t+1`
/// can encode `gather_capture` + `commit_context_with_rope` onto the same Metal
/// command buffer as `drafter.forward` + `drafter.select` (saving one full GPU
/// pipeline drain per speculative round).
#[derive(Debug, Clone, Copy)]
struct PendingContextCommit {
    rows: usize,
    rotary_base: u64,
}

pub struct Speculator {
    drafter: Drafter,
    /// The bytes the target's snapshot occupies, kept so a report can name the
    /// target-side figure rather than only the drafter's.
    #[cfg(feature = "acceptance")]
    snapshot_bytes: usize,
    #[cfg(feature = "acceptance")]
    capture_rows: usize,
    scratch: DrafterScratch,
    context: DrafterContext,
    /// How many proposals a walk must yield before its block is kept at all.
    min_proposals: usize,
    /// Upper bound on linear-chain proposals kept per round (`<= block_size - 1`).
    max_proposals: usize,
    /// Explicit `--speculative-max-proposals` override (`None` = dynamic Roofline selection).
    explicit_max_proposals: Option<usize>,
    /// Probed device Q4G64 scaling profile for Roofline tree-width budgeting.
    roofline_profile: Option<metal::nn::RooflineProfile>,
    /// The gate a walk runs under, or `None` for an ungated walk.
    gate: WalkGate,
    /// Whether the drafter's own rows are committed to its context after a block.
    commit: bool,
    /// Deferred context commit to be fused into the next `draft()` command buffer.
    pending_commit: Option<PendingContextCommit>,
    /// The proposals the last walk produced, which are this round's block rows.
    ///
    /// The drafter runs **one round ahead** of the target: a walk over round N's
    /// rows produces the proposals round N+1 verifies, and round N+1's block
    /// forward runs over exactly those rows. That ordering is the reference's and
    /// it is why the block's input rows are known before the walk rather than
    /// being what the walk produces.
    ///
    /// Empty until the first walk finishes, which is why a first round has no
    /// block to verify and falls back.
    pending: Vec<u32>,
    /// Equal-width best-first draft tree staged by `draft_tree_block` for this round.
    pending_tree: Option<dflash2::selector::DraftTree>,
    /// Optional calibrated candidate tree + index map paired with `pending_tree`.
    pending_scored_meta: Option<(dflash2::ScoredDraftTree, Vec<usize>)>,
    /// Lazily allocated multi-lane batched drafter scratch (`None` until concurrency >= 2).
    batch_scratch: Option<dflash2::model::DrafterBatchScratch>,
    /// Reusable pre-allocated GPU tree-selection workspace (`draft_select_tree_gpu`),
    /// allocated lazily on the first 1-sync round and reused across all rounds.
    gpu_tree_workspace: Option<metal::nn::DraftSelectTreeWorkspace>,
    /// Online EMA of emitted tokens per GPU-tree round (`[0]` = greedy, `[1]` = stochastic).
    gpu_tree_ema_accepted: [[f64; 2]; 2],
    /// Whether the target checkpoint uses plain row-major Q4G64 `lm_head` buffers
    /// without online FWHT incoherence rotation.
    allow_direct_q4_slice: bool,
    /// Online MAP calibration tracker (separate greedy and sampled lanes) for
    /// best-first tree scoring.
    calibration: dflash2::CalibrationTracker,
    /// Online exponentially-weighted KV-pass latency tracker (`ms / (pass * 1K KV)`).
    kv_pass_tracker: spec::KvPassCostTracker,
    /// What the drafter's own three allocations were refused at, kept so the
    /// refusal figure can still be read once they exist.
    ///
    /// It equals [`Self::own_bytes`], and `open` asserts that where both are in
    /// scope. Held rather than recomputed because the contract is that one
    /// figure serves both purposes, not that a second one is derived from the
    /// first.
    planned: usize,
    /// The numbers behind the memory gate's decision, kept so a report can name
    /// them once the drafter is resident.
    gate_report: GateReport,
}

impl fmt::Debug for Speculator {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "Speculator {{ layers: {}, min_proposals: {}, max_proposals: {}, gate: {}, pending: {} }}",
            self.drafter.geometry().layers,
            self.min_proposals,
            self.max_proposals,
            if self.gate.threshold.is_finite() {
                "on"
            } else {
                "off"
            },
            self.pending.len()
        )
    }
}

impl Speculator {
    /// Whether this speculator wraps a bundled `uzu` (`DFlashSpeculatorConfig`)
    /// single-stream quantized drafter.
    pub fn is_uzu_speculator(&self) -> bool {
        self.drafter.is_uzu_speculator()
    }

    /// Open a drafter and allocate its scratch and context.
    ///
    /// This reads a payload, so it is separate from opening the drafter's plan:
    /// a caller that never enables speculation never reaches it, which is the
    /// point of the feature being off by default.
    ///
    /// `target` is what the target model already occupies on the device. The
    /// gate needs it because the drafter's cost is not the drafter's alone:
    /// the drafter is admitted only when it fits alongside the target with
    /// headroom to spare.
    pub fn open(
        directory: &Path,
        config: &SpeculativeConfig,
        device: &metal::nn::Device,
        target: qwen3_5::ResidentBytes,
        snapshot_bytes: usize,
        hidden_size: usize,
    ) -> Result<Self, SpeculativeError> {
        let mut drafter = Drafter::open(directory).map_err(SpeculativeError::Drafter)?;
        // The budget is refused **before any allocation**, so a drafter that does
        // not fit is reported rather than uploaded and then discovered.
        //
        // The figure it is compared against is everything this path will occupy,
        // not the part of it that happens to be named "drafter":
        //
        // - the checkpoint's weights, the block scratch and the rings, all from
        //   [`Drafter::planned_resident_bytes`], which reads the same layouts
        //   the allocation below then reads;
        // - the two allocations the path adds on the target's side — the
        //   gated-delta snapshot the rollback needs and the capture buffers.
        //   Both are memory this path causes, neither is named "drafter", and
        //   neither exists until the target is configured for them, so the
        //   caller computes them and passes them in.
        //
        // Weights alone would have priced the other four at nothing.
        let geometry = drafter.geometry();
        let own = drafter
            .planned_resident_bytes()
            .map_err(SpeculativeError::Drafter)?;
        let capture_rows = if spec_tree_enabled() {
            geometry
                .block_size
                .max(1 + spec_tree_max_nodes(device.supports_tensor_matmul(), config.max_proposals))
        } else {
            geometry.block_size
        };
        let capture_bytes =
            capture_buffer_bytes(geometry.capture_layers, capture_rows, hidden_size);
        let resident = own + snapshot_bytes + capture_bytes;
        if let Some(budget) = config.memory_budget_bytes {
            if resident > budget {
                return Err(SpeculativeError::MemoryDoesNotFit { resident, budget });
            }
        }
        // The memory gate, and it comes before the upload below: the gate is a
        // precondition on loading, not only on enabling, so a drafter that does
        // not fit is never resident even for a moment.
        //
        // The device's own recommended working set is the ceiling: it is the
        // largest set of allocations the device wants resident at once, and a
        // caller that exceeds it is asking the device to spill. The R9 verdict
        // measured the damage before any allocation failed, which is why the
        // headroom is a stated margin rather than a fit check.
        let decision = spec::MemoryGate::new().evaluate(
            &gate_bytes(resident, target),
            &spec::DeviceReport {
                max_working_set_bytes: device.recommended_max_working_set_bytes(),
            },
            spec::gate::forced_by_environment(),
        );
        let report = GateReport::from(&decision);
        if !decision.admitted {
            return Err(SpeculativeError::GateRefused { report });
        }
        drafter.upload(device).map_err(SpeculativeError::Drafter)?;
        let scratch = drafter
            .new_scratch(device)
            .map_err(SpeculativeError::Drafter)?;
        let context = drafter
            .new_context(device)
            .map_err(SpeculativeError::Drafter)?;
        let gate = match config.confidence_threshold {
            Some(threshold) => WalkGate::stopping_at(threshold),
            None => WalkGate::OFF,
        };
        let max_block = geometry.block_size.saturating_sub(1);
        let tree_hard_cap = metal::nn::GDN_TREE_MAX_WIDTH.saturating_sub(1);
        if let Some(requested) = config.max_proposals {
            let effective_cap = max_block.max(tree_hard_cap);
            if requested > effective_cap {
                metal::log_warn!(
                    metal::log::LogDomain::Speculative,
                    "--speculative-max-proposals {} exceeds effective cap {} (tree cap {}, linear block cap {}); clamping",
                    requested,
                    effective_cap,
                    tree_hard_cap,
                    max_block
                );
            }
        }
        let max_proposals = config
            .max_proposals
            .map_or(max_block, |limit| limit.min(max_block));
        let speculator = Self {
            #[cfg(feature = "acceptance")]
            snapshot_bytes,
            #[cfg(feature = "acceptance")]
            capture_rows,
            drafter,
            scratch,
            context,
            min_proposals: config.min_proposals,
            max_proposals,
            explicit_max_proposals: config.max_proposals,
            roofline_profile: None,
            gate,
            commit: true,
            pending_commit: None,
            pending: Vec::new(),
            pending_tree: None,
            pending_scored_meta: None,
            batch_scratch: None,
            gpu_tree_workspace: None,
            gpu_tree_ema_accepted: [[4.0, 3.5], [4.0, 3.5]],
            allow_direct_q4_slice: false,
            calibration: dflash2::CalibrationTracker::new(),
            kv_pass_tracker: spec::KvPassCostTracker::new(),
            planned: own,
            gate_report: report,
        };
        // The refusal and the allocations are two reads of one layout, and this
        // is where both exist. It is the only place the two figures can be
        // compared, so it is where they are compared.
        debug_assert_eq!(
            speculator.own_bytes(),
            own,
            "the pre-allocation figure and the allocated bytes disagree"
        );
        debug_assert_eq!(
            speculator.refused_bytes(snapshot_bytes, capture_bytes),
            resident,
            "the refusal figure and the reported figure disagree"
        );
        Ok(speculator)
    }

    /// The drafter's own block size, which is also the target's verify rows.
    pub fn block_size(&self) -> usize {
        self.drafter.geometry().block_size
    }

    /// Maximum linear-chain proposals verified per round (clamped to `block_size - 1`).
    pub fn max_proposals(&self) -> usize {
        self.max_proposals
    }

    /// Explicit `--speculative-max-proposals` override (`None` = dynamic Roofline selection).
    pub fn explicit_max_proposals(&self) -> Option<usize> {
        self.explicit_max_proposals
    }

    /// Record the hardware Roofline micro-probe profile for verify-width budgeting.
    pub fn set_roofline_profile(&mut self, profile: metal::nn::RooflineProfile) {
        self.roofline_profile = Some(profile);
    }

    /// Build the active [`TreeRooflineCost`] model from hardware capabilities,
    /// any cached [`metal::nn::RooflineProfile`], and online measured KV-pass slope.
    pub fn tree_cost_model(&self, supports_tensor_matmul: bool) -> TreeRooflineCost {
        TreeRooflineCost::from_profile(
            supports_tensor_matmul,
            qwen3_5::model::active_w4a8_prefill(),
            self.roofline_profile.as_ref(),
        )
        .with_measured_kv_pass(
            self.kv_pass_tracker.per_pass_ms_per_1k_kv(),
            self.kv_pass_tracker.base_step_ms(),
        )
        .with_kv_pass_geometry(self.kv_pass_tracker.geometry())
    }

    /// Configure the Split-KV query-block geometry used by [`Self::kv_pass_tracker`]
    /// to match the target model's actual Metal Split-KV dispatch tiles.
    pub fn set_kv_pass_geometry(&mut self, geometry: spec::verify_budget::KvPassGeometry) {
        self.kv_pass_tracker.set_geometry(geometry);
    }

    /// Record real verification wall-clock timing against per-lane verified row
    /// counts and KV lengths to refine the online `per_pass_ms_per_1k_kv` slope.
    #[allow(dead_code)]
    pub fn observe_verify_context(
        &mut self,
        lane_rows: &[usize],
        lane_kv_tokens: &[usize],
        base_table_ms: f64,
        wall_ms: f64,
    ) {
        self.kv_pass_tracker
            .observe(lane_rows, lane_kv_tokens, base_table_ms, wall_ms);
    }

    /// Current online measured marginal milliseconds per KV attention pass per `1,000` KV tokens.
    #[allow(dead_code)]
    pub const fn per_pass_ms_per_1k_kv(&self) -> f64 {
        self.kv_pass_tracker.per_pass_ms_per_1k_kv()
    }

    /// Borrow the online [`spec::KvPassCostTracker`].
    #[allow(dead_code)]
    pub const fn kv_pass_tracker(&self) -> &spec::KvPassCostTracker {
        &self.kv_pass_tracker
    }

    /// Mutably borrow the online [`spec::KvPassCostTracker`].
    #[allow(dead_code)]
    pub fn kv_pass_tracker_mut(&mut self) -> &mut spec::KvPassCostTracker {
        &mut self.kv_pass_tracker
    }

    /// The token a draft proposal is filled with.
    ///
    /// The block's last row carries no proposal of its own, so it is filled with
    /// the checkpoint's mask token. Reading it here rather than defaulting it in
    /// the caller is what keeps a wrong token from being filled in silently.
    pub fn mask_token(&self) -> u32 {
        self.drafter.geometry().mask_token_id
    }

    /// The drafter's resident weight bytes, from the ledger.
    ///
    /// This is the sum of per-tensor payload bytes rather than an estimate from
    /// a parameter count, because a parameter count says nothing about how many
    /// bytes a checkpoint occupies once quantized the way it is stored.
    ///
    /// Whether the drafter's own rows are committed after a block.
    ///
    /// A committed row is one the block emitted. Rows the block proposed past
    /// the cut are never committed, so the drafter's own context describes the
    /// same token sequence the target's does.
    pub fn commits_context(&self) -> bool {
        self.commit
    }

    /// The drafter's derived geometry.
    pub fn geometry(&self) -> dflash2::DrafterGeometry {
        self.drafter.geometry()
    }

    /// The numbers behind the memory gate's decision.
    ///
    /// Read after the drafter is resident, so a report can say what the gate
    /// was working with. A forced decision says it was forced: a run that
    /// loaded a drafter the machine could not carry has to say so.
    pub fn gate_report(&self) -> GateReport {
        self.gate_report
    }

    /// How many ring slots hold a committed row.
    pub fn context_rows(&self) -> usize {
        self.context.context_rows(&self.drafter.geometry())
    }

    /// Snapshot the drafter's live KV rings for prefix-cache reuse.
    pub fn snapshot_context(&self) -> Result<dflash2::DrafterContextSnapshot, SpeculativeError> {
        let geometry = self.drafter.geometry();
        self.context
            .snapshot(&geometry)
            .map_err(SpeculativeError::Drafter)
    }

    /// Restore a previously captured drafter KV snapshot on a prefix-cache hit.
    pub fn restore_context(
        &mut self,
        snapshot: &dflash2::DrafterContextSnapshot,
    ) -> Result<(), SpeculativeError> {
        self.pending_commit = None;
        let geometry = self.drafter.geometry();
        self.context
            .restore(snapshot, &geometry)
            .map_err(SpeculativeError::Drafter)
    }

    /// The bytes the drafter's speculative path actually occupies.
    ///
    /// Five things, because the budget is about memory the path needs and not
    /// about one of them:
    ///
    /// - the checkpoint's weight bytes from the ledger;
    /// - the block scratch;
    /// - the rings, which are allocated buffers rather than checkpoint tensors;
    /// - the target's gated-delta snapshot the rollback restores from, which
    ///   belongs to the target but exists only because this path takes it;
    /// - the target's capture buffers, which exist only because this path asks
    ///   for them.
    ///
    /// A budget that counted weights alone would price all four of the others at
    /// nothing, and the two on the target's side are the ones a reader is least
    /// likely to think of: they sit in the target's memory, not the drafter's, and
    /// nothing about them is named "drafter".
    ///
    /// This is the sum of the allocations that were made.
    pub fn resident_bytes(&self, snapshot_bytes: usize, capture_bytes: usize) -> usize {
        self.own_bytes() + snapshot_bytes + capture_bytes
    }

    /// The figure `open` refused the drafter against, still reachable.
    ///
    /// The same two target-side figures added to what [`Self::planned_resident_bytes`]
    /// — [`Drafter::planned_resident_bytes`] — said before a byte was allocated.
    /// It is offered so the invariant can be checked rather than taken on trust:
    /// with the same arguments this is equal to [`Self::resident_bytes`], and
    /// `open` asserts exactly that where both are in scope.
    pub fn refused_bytes(&self, snapshot_bytes: usize, capture_bytes: usize) -> usize {
        self.planned + snapshot_bytes + capture_bytes
    }

    /// The bytes the drafter's own three allocations occupy.
    ///
    /// Weights, block scratch and rings. It is reported apart from
    /// [`Self::resident_bytes`] because the two target-side allocations belong to
    /// the target and are the caller's to pass in, not this object's to assume.
    pub fn own_bytes(&self) -> usize {
        let geometry = self.drafter.geometry();
        self.drafter.resident_weight_bytes()
            + self.scratch.resident_bytes()
            + self.context.resident_bytes(&geometry)
    }

    /// The ledger's own numbers, split by where the bytes live.
    ///
    /// Reported as a breakdown rather than a total because the total hides the
    /// two figures a reader is least likely to think of: the snapshot and the
    /// capture buffer sit in the **target's** memory, not the drafter's, and
    /// nothing about either is named "drafter".
    ///
    /// Acceptance-only: with the feature off this does not exist and the fields
    /// it reads stay private.
    #[cfg(feature = "acceptance")]
    pub fn ledger_breakdown(&self) -> LedgerBreakdown {
        let geometry = self.drafter.geometry();
        LedgerBreakdown {
            weights: self.drafter.resident_weight_bytes(),
            scratch: self.scratch.resident_bytes(),
            rings: self.context.resident_bytes(&geometry),
            snapshot: self.snapshot_bytes,
            capture: capture_buffer_bytes(
                geometry.capture_layers,
                self.capture_rows,
                geometry.hidden,
            ),
        }
    }

    /// Lay the target's captured rows into the drafter's capture buffer.
    ///
    /// This is the only way `scratch.capture` is filled, and it is a device copy:
    /// each captured layer is bound as its own slot and copied into the columns
    /// the capture projection expects it in. Nothing crosses the boundary.
    pub fn gather_capture(
        &self,
        encoder: &metal::nn::Encoder<'_>,
        plan: &qwen3_5::CapturePlan,
        rows: usize,
    ) -> Result<(), SpeculativeError> {
        self.drafter
            .gather_capture(encoder, &self.scratch, plan, rows)
            .map_err(SpeculativeError::Drafter)
    }

    /// Commit `rows` surviving rows into the rings.
    ///
    /// Only the rows the block emitted are committed, and each layer commits its
    /// own projected keys and values rather than one layer's rows written into
    /// every ring.
    ///
    /// `ring_position` is the **token counter**, not the rotary
    /// coordinate: the rings' slots are addressed by absolute token
    /// position, so the ring keeps the counter even when the rotary
    /// field carries the coordinate.
    pub fn commit_rows(
        &mut self,
        encoder: &metal::nn::Encoder<'_>,
        shape: metal::dflash::DraftAttentionShape,
        ring_position: u64,
        rows: usize,
    ) -> Result<(), SpeculativeError> {
        if !self.commit || rows == 0 {
            return Ok(());
        }
        self.drafter
            .commit_context(
                encoder,
                &self.scratch,
                &mut self.context,
                shape,
                ring_position,
                rows,
            )
            .map_err(SpeculativeError::Drafter)
    }

    /// Gather and commit `rows` captured target hidden rows starting at
    /// `slot_row_offset` inside `plan` into the drafter's sliding-window rings,
    /// rotating keys at `[rotary_base .. rotary_base + rows)`.
    ///
    /// Supports both decode-sized verify blocks (`rows <= block_size`, zero
    /// allocations) and uncapped prefill slices (`rows <= 512`, chunked in a
    /// single Metal command buffer). Ring slots are indexed contiguously from
    /// `self.context.committed` modulo `sliding_window` so `dflash_draft_attention`
    /// (`0..min(committed, window)`) always reads every committed row.
    pub fn commit_captured_slice(
        &mut self,
        device: &metal::nn::Device,
        plan: &qwen3_5::CapturePlan,
        slot_row_offset: usize,
        rows: usize,
        rotary_base: u64,
    ) -> Result<(), SpeculativeError> {
        if !self.commit || rows == 0 {
            return Ok(());
        }
        let geometry = self.drafter.geometry();
        let block_size = geometry.block_size;
        if slot_row_offset == 0
            && rows <= block_size
            && !self.drafter.has_staged_capture(&self.context)
        {
            self.drafter
                .prepare_rope_tables(&mut self.scratch, rotary_base, rows)
                .map_err(SpeculativeError::Drafter)?;
            let ring_slot_base = self.context.committed;
            let shape = metal::dflash::DraftAttentionShape::new(
                rows,
                geometry.attention.query_heads,
                geometry.attention.kv_heads,
                geometry.attention.head_dim,
                geometry.sliding_window,
                self.context_rows(),
            )
            .map_err(|error| SpeculativeError::Device(error.to_string()))?;
            let encoder = device.encode().map_err(device_error)?;
            let outcome = self
                .gather_capture(&encoder, plan, rows)
                .and_then(|()| self.commit_rows(&encoder, shape, ring_slot_base, rows));
            let closed = encoder.finish().map_err(device_error);
            outcome?;
            closed?;
            return Ok(());
        }

        if rows > block_size {
            return self
                .drafter
                .commit_captured_batched(
                    device,
                    &mut self.context,
                    plan,
                    slot_row_offset,
                    rows,
                    rotary_base,
                )
                .map_err(SpeculativeError::Drafter);
        }

        let pairs = geometry.attention.head_dim / 2;
        let (cos_all, sin_all) = self.drafter.rope_tables(rotary_base, rows);
        let cos_bytes: Vec<u8> = cos_all.iter().flat_map(|v| v.to_le_bytes()).collect();
        let sin_bytes: Vec<u8> = sin_all.iter().flat_map(|v| v.to_le_bytes()).collect();
        let cos_buf = device.buffer_from_bytes(&cos_bytes).map_err(device_error)?;
        let sin_buf = device.buffer_from_bytes(&sin_bytes).map_err(device_error)?;

        let encoder = device.encode().map_err(device_error)?;
        let outcome = (|| -> Result<(), SpeculativeError> {
            let mut done = 0usize;
            while done < rows {
                let chunk = (rows - done).min(block_size);
                let cos_view = cos_buf.f32_rows(done, chunk, pairs).map_err(device_error)?;
                let sin_view = sin_buf.f32_rows(done, chunk, pairs).map_err(device_error)?;
                let ring_slot_base = self.context.committed;
                let shape = metal::dflash::DraftAttentionShape::new(
                    chunk,
                    geometry.attention.query_heads,
                    geometry.attention.kv_heads,
                    geometry.attention.head_dim,
                    geometry.sliding_window,
                    self.context_rows(),
                )
                .map_err(|error| SpeculativeError::Device(error.to_string()))?;
                self.drafter
                    .gather_capture_at(&encoder, &self.scratch, plan, slot_row_offset + done, chunk)
                    .map_err(SpeculativeError::Drafter)?;
                self.drafter
                    .commit_context_with_rope(
                        &encoder,
                        &self.scratch,
                        &mut self.context,
                        shape,
                        &cos_view,
                        &sin_view,
                        ring_slot_base,
                        chunk,
                    )
                    .map_err(SpeculativeError::Drafter)?;
                done += chunk;
            }
            Ok(())
        })();
        let closed = encoder.finish().map_err(device_error);
        outcome?;
        closed
    }

    /// Forget the session's block state, at a request boundary.
    ///
    /// Three things, because a request that starts with another's block state
    /// drafts a block out of the previous response:
    ///
    /// - the carried proposals, which are tokens that followed the last
    ///   anchor of the last request and are not tokens of this one;
    /// - the rings' live prefix, which is what tells the attention how much of
    ///   the ring is real. It goes to zero rather than being scrubbed, because a
    ///   zero prefix reads no slot and this request's own rows overwrite the
    ///   slots before any later read reaches them;
    /// - nothing else. The rings' bytes stay allocated and their positions are
    ///   absolute, so a ring slot's address does not depend on which request
    ///   wrote it.
    ///
    /// Called at the start of every request rather than on the end-of-generation
    /// paths, so a request that is abandoned, cancelled or cut short by a bound
    /// cannot skip the reset by not reaching the end.
    /// Stage `rows` surviving captured rows (`<= block_size`) to be committed
    /// at the start of the next [`Self::draft`] command buffer instead of
    /// paying a dedicated GPU synchronization at the end of the round.
    pub fn stage_commit(&mut self, rows: usize, rotary_base: u64) {
        if !self.commit || rows == 0 {
            return;
        }
        let max_rows = self
            .drafter
            .geometry()
            .block_size
            .max(metal::nn::GDN_TREE_MAX_WIDTH);
        let committed = rows.min(max_rows);
        self.pending_commit = Some(PendingContextCommit {
            rows: committed,
            rotary_base,
        });
    }

    fn prepare_or_flush_pending_commit(
        &mut self,
        model: &Model,
        device: &metal::nn::Device,
    ) -> Result<Option<PendingContextCommit>, SpeculativeError> {
        let Some(pending) = self.pending_commit.take() else {
            return Ok(None);
        };
        if pending.rows > self.block_size() {
            let plan = model.captured().ok_or_else(|| {
                SpeculativeError::Device(
                    "deferred draft commit requires a target capture plan".to_string(),
                )
            })?;
            self.commit_captured_slice(device, plan, 0, pending.rows, pending.rotary_base)?;
            return Ok(None);
        }
        self.drafter
            .prepare_commit_rope_tables(&mut self.scratch, pending.rotary_base, pending.rows)
            .map_err(SpeculativeError::Drafter)?;
        Ok(Some(pending))
    }

    /// Flush any deferred context commit onto the GPU immediately (required
    /// before any non-speculative step or snapshot that reads or overwrites the
    /// target's capture buffer or drafter KV rings).
    pub fn flush_pending_commit(
        &mut self,
        device: &metal::nn::Device,
        plan: &qwen3_5::CapturePlan,
    ) -> Result<(), SpeculativeError> {
        let Some(pending) = self.pending_commit.take() else {
            return Ok(());
        };
        self.commit_captured_slice(device, plan, 0, pending.rows, pending.rotary_base)
    }

    pub fn reset(&mut self) {
        self.pending.clear();
        self.pending_tree = None;
        self.pending_scored_meta = None;
        self.pending_commit = None;
        self.context.committed = 0;
        self.context.has_target_anchor = false;
        self.context.clear_staged();
    }

    /// Enable or disable active draft-vocabulary subset projection for the next
    /// single-stream draft call.
    pub fn set_allow_vocab_subset(&self, allow: bool) {
        self.drafter.set_allow_vocab_subset(allow);
    }

    /// Mark whether the target's Q4 `lm_head` carries plain row-major Q4G64
    /// buffers (without FWHT incoherence rotation) eligible for direct subset slicing.
    pub fn with_direct_q4_slice(mut self, allow: bool) -> Self {
        self.allow_direct_q4_slice = allow;
        self
    }

    /// Record greedy verification outcomes from a completed speculative cycle.
    pub fn observe_calibration_cycle(&mut self, labels: &[dflash2::CalibrationLabel]) {
        self.calibration.observe_cycle(labels);
    }

    /// Record stochastic (`T > 0`) verification outcomes into the dedicated
    /// sampled calibration lane without perturbing greedy calibration.
    #[allow(dead_code)]
    pub fn observe_sampled_calibration_cycle(&mut self, labels: &[dflash2::CalibrationLabel]) {
        self.calibration.observe_sampled_cycle(labels);
    }

    /// Record verification outcomes into either the greedy (`false`) or sampled
    /// (`true`) calibration lane.
    #[allow(dead_code)]
    pub fn observe_calibration_cycle_for(
        &mut self,
        is_sampled: bool,
        labels: &[dflash2::CalibrationLabel],
    ) {
        self.calibration.observe_cycle_for(is_sampled, labels);
    }

    /// Current acceptance calibration for greedy (`false`) or sampled (`true`) lanes.
    #[allow(dead_code)]
    pub fn calibration_for(&self, is_sampled: bool) -> dflash2::AcceptanceCalibration {
        self.calibration.calibration_for(is_sampled)
    }

    /// Whether an explicit chain confidence gate (`confidence_threshold`) is active.
    pub fn has_confidence_gate(&self) -> bool {
        self.gate.threshold.is_finite()
    }

    /// Take the staged best-first [`dflash2::selector::DraftTree`] produced by
    /// [`Self::draft_scored_tree_block`], if any.
    pub fn take_tree(&mut self) -> Option<dflash2::selector::DraftTree> {
        self.pending_tree.take()
    }

    /// Take the calibrated [`dflash2::ScoredDraftTree`] and canonical-index map
    /// paired with the last [`Self::draft_scored_tree_block`] call, if any.
    pub fn take_scored_meta(&mut self) -> Option<(dflash2::ScoredDraftTree, Vec<usize>)> {
        self.pending_scored_meta.take()
    }

    /// The proposals this round's block carries, if any.
    ///
    /// A clone rather than a borrow: the caller builds the target's rows from it
    /// and hands them back to [`Self::draft`], and holding a borrow across that
    /// mutable call would tie the two together.
    pub fn carried(&self) -> Vec<u32> {
        self.pending.clone()
    }

    /// The target layer ids this drafter captures, in the order it reads them.
    ///
    /// The caller configures the target's capture with these and no others: a
    /// capture the drafter did not ask for would be a buffer it never reads, and
    /// one that was missing a layer would be a row the projection gets half
    /// filled.
    pub fn capture_layers(&self) -> Vec<usize> {
        self.drafter.geometry().target_layer_ids
    }

    /// How many rows one block runs, which is also the capture's row count.
    pub fn block_rows(&self) -> usize {
        self.drafter.geometry().block_size
    }

    /// Whether a walk has produced proposals a block can be built from yet.
    ///
    /// The first round has no: the drafter runs one round ahead, so there is
    /// nothing to verify until it has walked once. The caller falls back to an
    /// ordinary decode for that round.
    pub fn has_block(&self) -> bool {
        !self.pending.is_empty()
    }

    /// Run the drafter forward and candidate selector walk for `tokens` at
    /// `rotary`, storing the surviving proposals in `self.pending` (or clearing
    /// `self.pending` when fewer than `self.min_proposals` proposals survive).
    pub fn draft_block(
        &mut self,
        model: &Model,
        tokens: &[u32],
        rotary: RotaryPosition,
    ) -> Result<(), SpeculativeError> {
        self.pending_tree = None;
        self.pending_scored_meta = None;
        let mut next = self.draft_tokens(model, tokens, rotary)?;
        next.truncate(self.max_proposals);
        if next.len() < self.min_proposals {
            self.pending.clear();
            return Ok(());
        }
        self.pending = next;
        Ok(())
    }

    fn draft_tokens(
        &mut self,
        model: &Model,
        tokens: &[u32],
        rotary: RotaryPosition,
    ) -> Result<Vec<u32>, SpeculativeError> {
        let block = self.block_size();
        if tokens.len() != block {
            return Err(SpeculativeError::Shape(format!(
                "a block is {block} rows and {} were supplied",
                tokens.len()
            )));
        }
        self.scratch
            .write_validated_tokens(tokens, self.drafter.geometry().vocab_size)
            .map_err(SpeculativeError::Drafter)?;

        let borrowed = TargetVocabulary::borrow(model.borrow_vocabulary())
            .with_direct_q4_slice(self.allow_direct_q4_slice);
        let pending_commit = self.prepare_or_flush_pending_commit(model, borrowed.device())?;
        let encoder = borrowed.device().encode().map_err(device_error)?;
        let outcome = (|| -> Result<(), SpeculativeError> {
            if let Some(pending) = pending_commit {
                let plan = model.captured().ok_or_else(|| {
                    SpeculativeError::Device(
                        "deferred draft commit requires a target capture plan".to_string(),
                    )
                })?;
                let geometry = self.drafter.geometry();
                let ring_slot_base = self.context.committed;
                let commit_shape = metal::dflash::DraftAttentionShape::new(
                    pending.rows,
                    geometry.attention.query_heads,
                    geometry.attention.kv_heads,
                    geometry.attention.head_dim,
                    geometry.sliding_window,
                    self.context_rows(),
                )
                .map_err(|error| SpeculativeError::Device(error.to_string()))?;
                self.drafter
                    .gather_capture(&encoder, &self.scratch, plan, pending.rows)
                    .map_err(SpeculativeError::Drafter)?;
                self.drafter
                    .commit_context_with_rope(
                        &encoder,
                        &self.scratch,
                        &mut self.context,
                        commit_shape,
                        &self.scratch.commit_rope_cosine,
                        &self.scratch.commit_rope_sine,
                        ring_slot_base,
                        pending.rows,
                    )
                    .map_err(SpeculativeError::Drafter)?;
            }
            self.drafter
                .forward(
                    &encoder,
                    &mut self.scratch,
                    &self.context,
                    &borrowed,
                    rotary.as_u64(),
                    block,
                )
                .and_then(|()| self.drafter.select(&encoder, &self.scratch, self.gate))
                .map_err(SpeculativeError::Drafter)
        })();
        let closed = encoder.finish().map_err(device_error);
        outcome?;
        closed?;

        self.drafter
            .read_selected_tokens(&self.scratch)
            .map_err(SpeculativeError::Drafter)
    }

    fn tree_node_cap(&self, max_nodes: usize) -> usize {
        let hard_upper = metal::nn::GDN_TREE_MAX_WIDTH.saturating_sub(1);
        let upper = match self.explicit_max_proposals {
            Some(explicit) => explicit.min(hard_upper),
            None => hard_upper,
        };
        max_nodes.min(upper)
    }

    /// Run fused deferred-commit + drafter forward + `select_tree_scores`, build
    /// a calibrated [`dflash2::ScoredDraftTree`] joined with optional suffix-lookup
    /// proposals (`lookup`), and prune to the Roofline-optimal single-lane verify
    /// budget (`W <= 16`).
    pub fn draft_scored_tree_block(
        &mut self,
        model: &Model,
        tokens: &[u32],
        rotary: RotaryPosition,
        max_nodes: usize,
        explicit_override: bool,
        lookup: Option<dflash2::LookupChain<'_>>,
    ) -> Result<(), SpeculativeError> {
        self.pending.clear();
        self.pending_tree = None;
        self.pending_scored_meta = None;
        let cap = self.tree_node_cap(max_nodes);
        if cap == 0 {
            return Ok(());
        }

        let block = self.block_size();
        if tokens.len() != block {
            return Err(SpeculativeError::Shape(format!(
                "a block is {block} rows and {} were supplied",
                tokens.len()
            )));
        }
        self.scratch
            .write_validated_tokens(tokens, self.drafter.geometry().vocab_size)
            .map_err(SpeculativeError::Drafter)?;

        let borrowed = TargetVocabulary::borrow(model.borrow_vocabulary())
            .with_direct_q4_slice(self.allow_direct_q4_slice);
        if self.drafter.is_uzu_speculator() {
            let model_room = model.context().saturating_sub(model.position());
            let max_budget_cap = if explicit_override {
                (cap + 1).min(model_room)
            } else {
                metal::nn::GDN_TREE_MAX_WIDTH.min(model_room)
            };
            if max_budget_cap < 2 {
                return Ok(());
            }
            let pending_commit = self.prepare_or_flush_pending_commit(model, borrowed.device())?;
            let tree = self
                .drafter
                .commit_and_draft_uzu_tree(
                    &mut self.scratch,
                    &mut self.context,
                    model.captured(),
                    pending_commit.map(|p| (p.rows, p.rotary_base)),
                    &borrowed,
                    tokens[0],
                    rotary.as_u64(),
                    cap,
                    max_budget_cap,
                )
                .map_err(SpeculativeError::Drafter)?;
            if tree.drafted() >= self.min_proposals {
                self.pending_tree = Some(tree);
            }
            return Ok(());
        }
        let supports_tensor = borrowed.device().supports_tensor_matmul();
        let pending_commit = self.prepare_or_flush_pending_commit(model, borrowed.device())?;
        let encoder = borrowed.device().encode().map_err(device_error)?;
        let outcome = (|| -> Result<(), SpeculativeError> {
            if let Some(pending) = pending_commit {
                let plan = model.captured().ok_or_else(|| {
                    SpeculativeError::Device(
                        "deferred draft commit requires a target capture plan".to_string(),
                    )
                })?;
                let geometry = self.drafter.geometry();
                let ring_slot_base = self.context.committed;
                let commit_shape = metal::dflash::DraftAttentionShape::new(
                    pending.rows,
                    geometry.attention.query_heads,
                    geometry.attention.kv_heads,
                    geometry.attention.head_dim,
                    geometry.sliding_window,
                    self.context_rows(),
                )
                .map_err(|error| SpeculativeError::Device(error.to_string()))?;
                self.drafter
                    .gather_capture(&encoder, &self.scratch, plan, pending.rows)
                    .map_err(SpeculativeError::Drafter)?;
                self.drafter
                    .commit_context_with_rope(
                        &encoder,
                        &self.scratch,
                        &mut self.context,
                        commit_shape,
                        &self.scratch.commit_rope_cosine,
                        &self.scratch.commit_rope_sine,
                        ring_slot_base,
                        pending.rows,
                    )
                    .map_err(SpeculativeError::Drafter)?;
            }
            self.drafter
                .forward(
                    &encoder,
                    &mut self.scratch,
                    &self.context,
                    &borrowed,
                    rotary.as_u64(),
                    block,
                )
                .and_then(|()| self.drafter.select_tree_scores(&encoder, &self.scratch))
                .map_err(SpeculativeError::Drafter)
        })();
        let closed = encoder.finish().map_err(device_error);
        outcome?;
        closed?;

        let scored = self
            .drafter
            .read_scored_draft_tree(
                &self.scratch,
                tokens[0],
                cap,
                self.calibration.calibration(),
                lookup,
            )
            .map_err(SpeculativeError::Drafter)?
            .with_sampled_calibration(self.calibration.sampled_calibration());
        let gqa = model
            .config()
            .num_attention_heads
            .checked_div(model.config().num_key_value_heads)
            .unwrap_or(0);
        let keep_nodes = if explicit_override {
            cap.min(scored.max_drafted())
        } else {
            select_single_lane_tree_nodes_with_cost(
                scored.node_estimates(),
                cap,
                self.tree_cost_model(supports_tensor).with_kv_geometry(
                    rotary.0 as usize,
                    gqa,
                    false,
                    model.uses_mxu_only_layers(),
                ),
            )
        };
        if keep_nodes < self.min_proposals {
            return Ok(());
        }
        let (tree, new_to_raw) = scored.to_tree_with_labels(keep_nodes);
        if tree.drafted() < self.min_proposals {
            return Ok(());
        }
        self.pending_tree = Some(tree);
        self.pending_scored_meta = Some((scored, new_to_raw));
        Ok(())
    }

    /// Run fused deferred-commit + drafter forward + `select_tree_scores`, build
    /// a [`dflash2::ScoredDraftTree`] joined with optional `lookup`, select the
    /// Roofline-optimal verify node budget (`<= 15`), and sample a lossless
    /// multi-child [`dflash2::SampledDraftTree`] (`temperature > 0`).
    #[allow(clippy::too_many_arguments)]
    pub fn draft_sampled_tree_block(
        &mut self,
        model: &Model,
        tokens: &[u32],
        rotary: RotaryPosition,
        max_nodes: usize,
        explicit_override: bool,
        lookup: Option<dflash2::LookupChain<'_>>,
        cfg: dflash2::DraftSampleConfig,
    ) -> Result<Option<dflash2::SampledDraftTree>, SpeculativeError> {
        self.pending.clear();
        self.pending_tree = None;
        self.pending_scored_meta = None;
        let cap = self.tree_node_cap(max_nodes);
        if cap == 0 || self.drafter.is_uzu_speculator() {
            return Ok(None);
        }

        let block = self.block_size();
        if tokens.len() != block {
            return Err(SpeculativeError::Shape(format!(
                "a block is {block} rows and {} were supplied",
                tokens.len()
            )));
        }
        self.scratch
            .write_validated_tokens(tokens, self.drafter.geometry().vocab_size)
            .map_err(SpeculativeError::Drafter)?;

        let borrowed = TargetVocabulary::borrow(model.borrow_vocabulary())
            .with_direct_q4_slice(self.allow_direct_q4_slice);
        let supports_tensor = borrowed.device().supports_tensor_matmul();
        let pending_commit = self.prepare_or_flush_pending_commit(model, borrowed.device())?;
        let encoder = borrowed.device().encode().map_err(device_error)?;
        let outcome = (|| -> Result<(), SpeculativeError> {
            if let Some(pending) = pending_commit {
                let plan = model.captured().ok_or_else(|| {
                    SpeculativeError::Device(
                        "deferred draft commit requires a target capture plan".to_string(),
                    )
                })?;
                let geometry = self.drafter.geometry();
                let ring_slot_base = self.context.committed;
                let commit_shape = metal::dflash::DraftAttentionShape::new(
                    pending.rows,
                    geometry.attention.query_heads,
                    geometry.attention.kv_heads,
                    geometry.attention.head_dim,
                    geometry.sliding_window,
                    self.context_rows(),
                )
                .map_err(|error| SpeculativeError::Device(error.to_string()))?;
                self.drafter
                    .gather_capture(&encoder, &self.scratch, plan, pending.rows)
                    .map_err(SpeculativeError::Drafter)?;
                self.drafter
                    .commit_context_with_rope(
                        &encoder,
                        &self.scratch,
                        &mut self.context,
                        commit_shape,
                        &self.scratch.commit_rope_cosine,
                        &self.scratch.commit_rope_sine,
                        ring_slot_base,
                        pending.rows,
                    )
                    .map_err(SpeculativeError::Drafter)?;
            }
            self.drafter
                .forward(
                    &encoder,
                    &mut self.scratch,
                    &self.context,
                    &borrowed,
                    rotary.as_u64(),
                    block,
                )
                .and_then(|()| self.drafter.select_tree_scores(&encoder, &self.scratch))
                .map_err(SpeculativeError::Drafter)
        })();
        let closed = encoder.finish().map_err(device_error);
        outcome?;
        closed?;

        let scored = self
            .drafter
            .read_scored_draft_tree(
                &self.scratch,
                tokens[0],
                cap,
                self.calibration.calibration(),
                lookup,
            )
            .map_err(SpeculativeError::Drafter)?
            .with_sampled_calibration(self.calibration.sampled_calibration());
        let estimates = scored.stochastic_node_estimates(cfg, cap);
        let gqa = model
            .config()
            .num_attention_heads
            .checked_div(model.config().num_key_value_heads)
            .unwrap_or(0);
        let keep_nodes = if explicit_override {
            cap.min(estimates.len())
        } else {
            select_single_lane_tree_nodes_with_cost(
                &estimates,
                cap,
                self.tree_cost_model(supports_tensor).with_kv_geometry(
                    rotary.0 as usize,
                    gqa,
                    true,
                    model.uses_mxu_only_layers(),
                ),
            )
        };
        if keep_nodes < self.min_proposals {
            return Ok(None);
        }
        let sampled = scored.to_stochastic_tree(keep_nodes, cfg);
        if sampled.drafted() < self.min_proposals {
            return Ok(None);
        }
        Ok(Some(sampled))
    }

    /// Run fused deferred-commit + drafter forward + `select_tree_scores`, then
    /// sample a stochastic [`dflash2::SampledDraftChain`] for lossless Leviathan
    /// speculative rejection sampling (`temperature > 0`).
    pub fn draft_sampled_chain_block(
        &mut self,
        model: &Model,
        tokens: &[u32],
        rotary: RotaryPosition,
        max_steps: usize,
        cfg: dflash2::DraftSampleConfig,
    ) -> Result<Option<dflash2::SampledDraftChain>, SpeculativeError> {
        self.pending.clear();
        self.pending_tree = None;
        self.pending_scored_meta = None;
        let cap = max_steps.min(self.max_proposals);
        if cap == 0 || self.drafter.is_uzu_speculator() {
            return Ok(None);
        }
        let block = self.block_size();
        if tokens.len() != block {
            return Err(SpeculativeError::Shape(format!(
                "a block is {block} rows and {} were supplied",
                tokens.len()
            )));
        }
        self.scratch
            .write_validated_tokens(tokens, self.drafter.geometry().vocab_size)
            .map_err(SpeculativeError::Drafter)?;

        let borrowed = TargetVocabulary::borrow(model.borrow_vocabulary())
            .with_direct_q4_slice(self.allow_direct_q4_slice);
        let pending_commit = self.prepare_or_flush_pending_commit(model, borrowed.device())?;
        let encoder = borrowed.device().encode().map_err(device_error)?;
        let outcome = (|| -> Result<(), SpeculativeError> {
            if let Some(pending) = pending_commit {
                let plan = model.captured().ok_or_else(|| {
                    SpeculativeError::Device(
                        "deferred draft commit requires a target capture plan".to_string(),
                    )
                })?;
                let geometry = self.drafter.geometry();
                let ring_slot_base = self.context.committed;
                let commit_shape = metal::dflash::DraftAttentionShape::new(
                    pending.rows,
                    geometry.attention.query_heads,
                    geometry.attention.kv_heads,
                    geometry.attention.head_dim,
                    geometry.sliding_window,
                    self.context_rows(),
                )
                .map_err(|error| SpeculativeError::Device(error.to_string()))?;
                self.drafter
                    .gather_capture(&encoder, &self.scratch, plan, pending.rows)
                    .map_err(SpeculativeError::Drafter)?;
                self.drafter
                    .commit_context_with_rope(
                        &encoder,
                        &self.scratch,
                        &mut self.context,
                        commit_shape,
                        &self.scratch.commit_rope_cosine,
                        &self.scratch.commit_rope_sine,
                        ring_slot_base,
                        pending.rows,
                    )
                    .map_err(SpeculativeError::Drafter)?;
            }
            self.drafter
                .forward(
                    &encoder,
                    &mut self.scratch,
                    &self.context,
                    &borrowed,
                    rotary.as_u64(),
                    block,
                )
                .and_then(|()| self.drafter.select_tree_scores(&encoder, &self.scratch))
                .map_err(SpeculativeError::Drafter)
        })();
        let closed = encoder.finish().map_err(device_error);
        outcome?;
        closed?;

        let chain = self
            .drafter
            .read_sampled_draft_chain(&self.scratch, tokens[0], cap, cfg)
            .map_err(SpeculativeError::Drafter)?;
        if chain.drafted() < self.min_proposals {
            return Ok(None);
        }
        Ok(Some(chain))
    }

    /// The block forward and the selector walk over one explicit set of rows.
    ///
    /// `tokens` is the drafter's own input and is always a whole block: the
    /// caller pads it with the mask token when its proposals are short. What the
    /// walk produces becomes the **next** round's carried proposals, because the
    /// drafter runs one round ahead; nothing here is verified this round.
    ///
    /// Both halves share one encoder, so the walk reads logits this forward wrote,
    /// and the encoder is finished before the readback, so the compact ids it
    /// returns are the ones this walk wrote.
    ///
    /// `rotary` is the **rotary coordinate**, not the token counter: the
    /// drafter's rotary field takes the coordinate while its ring keeps
    /// the counter. The type says which is which.
    #[cfg(feature = "acceptance")]
    #[allow(dead_code)]
    pub fn draft(
        &mut self,
        model: &Model,
        tokens: &[u32],
        rotary: RotaryPosition,
    ) -> Result<SelectorReadback, SpeculativeError> {
        let block = self.block_size();
        if tokens.len() != block {
            return Err(SpeculativeError::Shape(format!(
                "a block is {block} rows and {} were supplied",
                tokens.len()
            )));
        }
        // These are the only bytes the host writes into this block: one token id
        // per row. Nothing else crosses the boundary.
        self.scratch
            .write_validated_tokens(tokens, self.drafter.geometry().vocab_size)
            .map_err(SpeculativeError::Drafter)?;

        // The vocabulary borrow is taken from the model for this block only, so
        // it cannot outlive the target and the drafter never holds a handle to
        // buffers it does not own.
        let borrowed = TargetVocabulary::borrow(model.borrow_vocabulary())
            .with_direct_q4_slice(self.allow_direct_q4_slice);
        let pending_commit = self.prepare_or_flush_pending_commit(model, borrowed.device())?;
        let encoder = borrowed.device().encode().map_err(device_error)?;
        // `encoder.finish()` must run whether the forward / select pair
        // succeeded or failed. An unfinished encoder dropped from a `?` would
        // leave the command buffer open and trap on the next commit, so the
        // close is captured into a `Result` before any short-circuit is taken.
        let outcome = (|| -> Result<(), SpeculativeError> {
            if let Some(pending) = pending_commit {
                let plan = model.captured().ok_or_else(|| {
                    SpeculativeError::Device(
                        "deferred draft commit requires a target capture plan".to_string(),
                    )
                })?;
                let geometry = self.drafter.geometry();
                let ring_slot_base = self.context.committed;
                let commit_shape = metal::dflash::DraftAttentionShape::new(
                    pending.rows,
                    geometry.attention.query_heads,
                    geometry.attention.kv_heads,
                    geometry.attention.head_dim,
                    geometry.sliding_window,
                    self.context_rows(),
                )
                .map_err(|error| SpeculativeError::Device(error.to_string()))?;
                self.drafter
                    .gather_capture(&encoder, &self.scratch, plan, pending.rows)
                    .map_err(SpeculativeError::Drafter)?;
                self.drafter
                    .commit_context_with_rope(
                        &encoder,
                        &self.scratch,
                        &mut self.context,
                        commit_shape,
                        &self.scratch.commit_rope_cosine,
                        &self.scratch.commit_rope_sine,
                        ring_slot_base,
                        pending.rows,
                    )
                    .map_err(SpeculativeError::Drafter)?;
            }
            self.drafter
                .forward(
                    &encoder,
                    &mut self.scratch,
                    &self.context,
                    &borrowed,
                    rotary.as_u64(),
                    block,
                )
                .and_then(|()| self.drafter.select(&encoder, &self.scratch, self.gate))
                .map_err(SpeculativeError::Drafter)
        })();
        let closed = encoder.finish().map_err(device_error);
        outcome?;
        closed?;

        self.drafter
            .read_selection(&self.scratch)
            .map_err(SpeculativeError::Drafter)
    }

    /// Allocate a fresh per-request [`SpeculatorLane`] sharing this drafter's weights.
    pub fn new_lane(&self, device: &metal::nn::Device) -> Result<SpeculatorLane, SpeculativeError> {
        let context = self
            .drafter
            .new_context(device)
            .map_err(SpeculativeError::Drafter)?;
        Ok(SpeculatorLane {
            context,
            pending_commit: None,
            pending: Vec::new(),
            pending_tree: None,
            pending_scored_tree: None,
            pending_sampled_chain: None,
            ema_accept_succ: 0.0,
            ema_accept_trials: 0.0,
            accept_observations: 0,
            synced_pos: 0,
        })
    }

    /// Swap `lane`'s KV rings and `slot_row_offset == 0` pending commit into
    /// `self` for single-lane speculative execution.
    pub fn swap_in_lane(&mut self, lane: &mut SpeculatorLane) {
        std::mem::swap(&mut self.context, &mut lane.context);
        self.pending.clear();
        self.pending_tree = None;
        self.pending_scored_meta = None;
        lane.pending_scored_tree = None;
        self.pending_commit = lane.pending_commit.take().map(|p| {
            debug_assert_eq!(
                p.slot_row_offset, 0,
                "non-zero slot_row_offset must be flushed before swap_in_lane"
            );
            PendingContextCommit {
                rows: p.rows,
                rotary_base: p.rotary_base,
            }
        });
    }

    /// Swap `self`'s KV rings and any newly staged single-lane pending commit
    /// back into `lane` after a single-lane speculative round.
    pub fn swap_out_lane(&mut self, lane: &mut SpeculatorLane, synced_pos: usize) {
        std::mem::swap(&mut self.context, &mut lane.context);
        lane.pending_commit = self.pending_commit.take().map(|p| PendingLaneCommit {
            slot_row_offset: 0,
            rows: p.rows,
            rotary_base: p.rotary_base,
        });
        self.pending_scored_meta = None;
        lane.pending.clear();
        lane.pending_tree = None;
        lane.pending_scored_tree = None;
        lane.synced_pos = synced_pos;
    }

    /// Commit captured prefill hidden rows (`[slot_row_offset .. slot_row_offset + rows)`)
    /// into a specific [`SpeculatorLane`]'s KV rings without disturbing any other lane.
    pub fn commit_lane_captured_slice(
        &self,
        device: &metal::nn::Device,
        lane: &mut SpeculatorLane,
        plan: &qwen3_5::CapturePlan,
        slot_row_offset: usize,
        rows: usize,
        rotary_base: u64,
    ) -> Result<(), SpeculativeError> {
        if !self.commit || rows == 0 {
            return Ok(());
        }
        self.drafter
            .commit_captured_batched(
                device,
                &mut lane.context,
                plan,
                slot_row_offset,
                rows,
                rotary_base,
            )
            .map_err(SpeculativeError::Drafter)
    }

    /// Flush any deferred `PendingLaneCommit`s across `lanes` in a single GPU
    /// command buffer before `model.captured()` is resized or overwritten.
    pub fn flush_lanes_commits<'a>(
        &mut self,
        device: &metal::nn::Device,
        plan: &qwen3_5::CapturePlan,
        lanes: impl IntoIterator<Item = &'a mut SpeculatorLane>,
    ) -> Result<(), SpeculativeError> {
        let mut commits: Vec<dflash2::model::BatchContextCommit<'_>> = Vec::new();
        for lane in lanes {
            if let Some(pending) = lane.pending_commit.take() {
                if self.commit && pending.rows > 0 {
                    commits.push(dflash2::model::BatchContextCommit {
                        context: &mut lane.context,
                        commit: dflash2::model::PendingCommitSpec {
                            slot_row_offset: pending.slot_row_offset,
                            rows: pending.rows,
                            rotary_base: pending.rotary_base,
                        },
                    });
                }
            }
        }
        if commits.is_empty() {
            return Ok(());
        }
        if commits.len() == 1 {
            let c = &mut commits[0];
            return self
                .drafter
                .commit_captured_batched(
                    device,
                    c.context,
                    plan,
                    c.commit.slot_row_offset,
                    c.commit.rows,
                    c.commit.rotary_base,
                )
                .map_err(SpeculativeError::Drafter);
        }
        let needed_lanes = commits.len().max(2);
        if self.batch_scratch.is_none() {
            self.batch_scratch = Some(
                self.drafter
                    .new_batch_scratch(device, needed_lanes)
                    .map_err(SpeculativeError::Drafter)?,
            );
        }
        let batch = self
            .batch_scratch
            .as_mut()
            .expect("batch_scratch ensured above");
        self.drafter
            .flush_commits_batch(device, batch, plan, &mut commits)
            .map_err(SpeculativeError::Drafter)
    }

    /// Run deferred context commits plus one batched DFlash2 forward and
    /// selector pass across `draft_lanes`, storing per-lane stochastic
    /// [`dflash2::SampledDraftChain`]s for lossless Leviathan rejection sampling.
    pub fn draft_lanes_batch_sampled(
        &mut self,
        model: &Model,
        extra_commit_lanes: &mut [&mut SpeculatorLane],
        draft_lanes: &mut [(&mut SpeculatorLane, &[u32], RotaryPosition, usize, bool)],
        sample_cfgs: &[dflash2::DraftSampleConfig],
    ) -> Result<(), SpeculativeError> {
        let num_lanes = draft_lanes.len();
        if num_lanes == 0 {
            return Ok(());
        }
        if sample_cfgs.len() != num_lanes {
            return Err(SpeculativeError::Shape(format!(
                "draft_lanes_batch_sampled got {} configs for {num_lanes} lanes",
                sample_cfgs.len()
            )));
        }
        let block = self.block_size();
        for (_, tokens, _, _, _) in draft_lanes.iter() {
            if tokens.len() != block {
                return Err(SpeculativeError::Shape(format!(
                    "a block is {block} rows and {} were supplied",
                    tokens.len()
                )));
            }
        }

        let borrowed = TargetVocabulary::borrow(model.borrow_vocabulary())
            .with_direct_q4_slice(self.allow_direct_q4_slice);
        let device = borrowed.device();
        if self.batch_scratch.is_none() {
            let init_lanes = num_lanes.max(DEFAULT_SPEC_MAX_LANES).max(2);
            self.batch_scratch = Some(
                self.drafter
                    .new_batch_scratch(device, init_lanes)
                    .map_err(SpeculativeError::Drafter)?,
            );
        }

        let plan = model.captured();
        let batch = self
            .batch_scratch
            .as_mut()
            .expect("batch_scratch ensured above");

        let mut extra_commits: Vec<dflash2::model::BatchContextCommit<'_>> = Vec::new();
        for lane in extra_commit_lanes.iter_mut() {
            if let Some(pending) = lane.pending_commit.take() {
                if self.commit && pending.rows > 0 {
                    extra_commits.push(dflash2::model::BatchContextCommit {
                        context: &mut lane.context,
                        commit: dflash2::model::PendingCommitSpec {
                            slot_row_offset: pending.slot_row_offset,
                            rows: pending.rows,
                            rotary_base: pending.rotary_base,
                        },
                    });
                }
            }
        }

        let max_steps: Vec<usize> = draft_lanes
            .iter()
            .map(|(_, _, _, cap, _)| (*cap).min(self.max_proposals))
            .collect();
        let chains = {
            let mut batch_lanes: Vec<dflash2::model::BatchDraftLane<'_>> = draft_lanes
                .iter_mut()
                .map(|(lane, tokens, rotary, _, allow_subset)| {
                    let pending_commit = lane.pending_commit.take().and_then(|p| {
                        (self.commit && p.rows > 0).then_some(dflash2::model::PendingCommitSpec {
                            slot_row_offset: p.slot_row_offset,
                            rows: p.rows,
                            rotary_base: p.rotary_base,
                        })
                    });
                    dflash2::model::BatchDraftLane {
                        context: &mut lane.context,
                        pending_commit,
                        tokens,
                        rotary_position: rotary.as_u64(),
                        allow_vocab_subset: *allow_subset,
                    }
                })
                .collect();
            self.drafter
                .commit_and_draft_sampled_chains_batch(
                    batch,
                    plan,
                    &mut extra_commits,
                    &mut batch_lanes,
                    &borrowed,
                    &max_steps,
                    sample_cfgs,
                )
                .map_err(SpeculativeError::Drafter)?
        };
        for ((lane, _, _, _, _), chain) in draft_lanes.iter_mut().zip(chains) {
            lane.pending.clear();
            lane.pending_tree = None;
            lane.pending_scored_tree = None;
            if chain.drafted() >= self.min_proposals {
                lane.pending_sampled_chain = Some(chain);
            } else {
                lane.pending_sampled_chain = None;
            }
        }
        Ok(())
    }

    /// Run deferred context commits plus one batched DFlash2 forward and selector
    /// pass across `draft_lanes`, joining per-lane suffix-lookup chains in adaptive
    /// tree mode.
    pub fn draft_lanes_batch_with_lookup(
        &mut self,
        model: &Model,
        extra_commit_lanes: &mut [&mut SpeculatorLane],
        draft_lanes: &mut [(&mut SpeculatorLane, &[u32], RotaryPosition, usize, bool)],
        lookup_per_lane: &[Option<dflash2::LookupChain<'_>>],
        use_tree: bool,
        adaptive_tree: bool,
    ) -> Result<(), SpeculativeError> {
        let num_lanes = draft_lanes.len();
        if num_lanes == 0 {
            return Ok(());
        }
        if lookup_per_lane.len() != num_lanes {
            return Err(SpeculativeError::Shape(format!(
                "draft_lanes_batch_with_lookup got {} lookup entries for {num_lanes} lanes",
                lookup_per_lane.len()
            )));
        }
        let block = self.block_size();
        for (_, tokens, _, _, _) in draft_lanes.iter() {
            if tokens.len() != block {
                return Err(SpeculativeError::Shape(format!(
                    "a block is {block} rows and {} were supplied",
                    tokens.len()
                )));
            }
        }

        let borrowed = TargetVocabulary::borrow(model.borrow_vocabulary())
            .with_direct_q4_slice(self.allow_direct_q4_slice);
        let device = borrowed.device();
        if self.batch_scratch.is_none() {
            let init_lanes = num_lanes.max(DEFAULT_SPEC_MAX_LANES).max(2);
            self.batch_scratch = Some(
                self.drafter
                    .new_batch_scratch(device, init_lanes)
                    .map_err(SpeculativeError::Drafter)?,
            );
        }

        let max_nodes: Vec<usize> = draft_lanes
            .iter()
            .map(|(_, _, _, cap, _)| self.tree_node_cap(*cap))
            .collect();
        let plan = model.captured();
        let batch = self
            .batch_scratch
            .as_mut()
            .expect("batch_scratch ensured above");

        let mut extra_commits: Vec<dflash2::model::BatchContextCommit<'_>> = Vec::new();
        for lane in extra_commit_lanes.iter_mut() {
            if let Some(pending) = lane.pending_commit.take() {
                if self.commit && pending.rows > 0 {
                    extra_commits.push(dflash2::model::BatchContextCommit {
                        context: &mut lane.context,
                        commit: dflash2::model::PendingCommitSpec {
                            slot_row_offset: pending.slot_row_offset,
                            rows: pending.rows,
                            rotary_base: pending.rotary_base,
                        },
                    });
                }
            }
        }

        if use_tree && adaptive_tree {
            let calibration = self.calibration.calibration();
            let scored_trees = {
                let mut batch_lanes: Vec<dflash2::model::BatchDraftLane<'_>> = draft_lanes
                    .iter_mut()
                    .map(|(lane, tokens, rotary, _, allow_subset)| {
                        let pending_commit = lane.pending_commit.take().and_then(|p| {
                            (self.commit && p.rows > 0).then_some(
                                dflash2::model::PendingCommitSpec {
                                    slot_row_offset: p.slot_row_offset,
                                    rows: p.rows,
                                    rotary_base: p.rotary_base,
                                },
                            )
                        });
                        dflash2::model::BatchDraftLane {
                            context: &mut lane.context,
                            pending_commit,
                            tokens,
                            rotary_position: rotary.as_u64(),
                            allow_vocab_subset: *allow_subset,
                        }
                    })
                    .collect();
                self.drafter
                    .commit_and_draft_scored_trees_batch_with_lookup(
                        batch,
                        plan,
                        &mut extra_commits,
                        &mut batch_lanes,
                        &borrowed,
                        &max_nodes,
                        calibration,
                        lookup_per_lane,
                    )
                    .map_err(SpeculativeError::Drafter)?
            };
            let sampled_cal = self.calibration.sampled_calibration();
            for ((lane, _, _, _, _), scored) in draft_lanes.iter_mut().zip(scored_trees) {
                lane.pending.clear();
                lane.pending_tree = None;
                lane.pending_sampled_chain = None;
                if scored.max_drafted() >= self.min_proposals {
                    lane.pending_scored_tree = Some(scored.with_sampled_calibration(sampled_cal));
                } else {
                    lane.pending_scored_tree = None;
                }
            }
        } else if use_tree {
            let trees = {
                let mut batch_lanes: Vec<dflash2::model::BatchDraftLane<'_>> = draft_lanes
                    .iter_mut()
                    .map(|(lane, tokens, rotary, _, allow_subset)| {
                        let pending_commit = lane.pending_commit.take().and_then(|p| {
                            (self.commit && p.rows > 0).then_some(
                                dflash2::model::PendingCommitSpec {
                                    slot_row_offset: p.slot_row_offset,
                                    rows: p.rows,
                                    rotary_base: p.rotary_base,
                                },
                            )
                        });
                        dflash2::model::BatchDraftLane {
                            context: &mut lane.context,
                            pending_commit,
                            tokens,
                            rotary_position: rotary.as_u64(),
                            allow_vocab_subset: *allow_subset,
                        }
                    })
                    .collect();
                self.drafter
                    .commit_and_draft_trees_batch(
                        batch,
                        plan,
                        &mut extra_commits,
                        &mut batch_lanes,
                        &borrowed,
                        &max_nodes,
                    )
                    .map_err(SpeculativeError::Drafter)?
            };
            for ((lane, _, _, _, _), tree) in draft_lanes.iter_mut().zip(trees) {
                lane.pending.clear();
                lane.pending_scored_tree = None;
                if tree.drafted() >= self.min_proposals {
                    lane.pending_tree = Some(tree);
                } else {
                    lane.pending_tree = None;
                }
            }
        } else {
            let chains = {
                let mut batch_lanes: Vec<dflash2::model::BatchDraftLane<'_>> = draft_lanes
                    .iter_mut()
                    .map(|(lane, tokens, rotary, _, allow_subset)| {
                        let pending_commit = lane.pending_commit.take().and_then(|p| {
                            (self.commit && p.rows > 0).then_some(
                                dflash2::model::PendingCommitSpec {
                                    slot_row_offset: p.slot_row_offset,
                                    rows: p.rows,
                                    rotary_base: p.rotary_base,
                                },
                            )
                        });
                        dflash2::model::BatchDraftLane {
                            context: &mut lane.context,
                            pending_commit,
                            tokens,
                            rotary_position: rotary.as_u64(),
                            allow_vocab_subset: *allow_subset,
                        }
                    })
                    .collect();
                self.drafter
                    .commit_and_draft_chains_batch(
                        batch,
                        plan,
                        &mut extra_commits,
                        &mut batch_lanes,
                        &borrowed,
                        self.gate,
                    )
                    .map_err(SpeculativeError::Drafter)?
            };
            for ((lane, _, _, _, _), mut next) in draft_lanes.iter_mut().zip(chains) {
                lane.pending_tree = None;
                lane.pending_scored_tree = None;
                next.truncate(self.max_proposals);
                if next.len() >= self.min_proposals {
                    lane.pending = next;
                } else {
                    lane.pending.clear();
                }
            }
        }
        Ok(())
    }

    /// Whether this speculator can run the zero-CPU-readback 1-sync/round
    /// `draft_select_tree_gpu` path for `num_lanes` concurrent lanes on `device`.
    pub fn supports_gpu_tree_select(&self, device: &metal::nn::Device, num_lanes: usize) -> bool {
        if num_lanes == 0
            || self.is_uzu_speculator()
            || self.has_confidence_gate()
            || !device.supports_draft_select_tree()
        {
            return false;
        }
        let sel = self.drafter.selector_geometry();
        if sel.positions == 0
            || sel.positions > metal::nn::DRAFT_SELECT_MAX_POSITIONS
            || sel.candidates == 0
            || sel.candidates > metal::nn::DRAFT_SELECT_MAX_TOP_K
        {
            return false;
        }
        // Multi-lane `DrafterBatchScratch` aligns each lane's `select_ids`/`select_unary`/
        // `select_pairs` to 16 bytes; require contiguous lane stride (`(positions * top_k) % 4 == 0`)
        // so `draft_select_tree_gpu` indexes lane `l` directly without stride padding.
        if num_lanes >= 2 && !(sel.positions * sel.candidates).is_multiple_of(4) {
            return false;
        }
        true
    }

    /// Online EMA of emitted tokens per GPU-tree speculative round (`num_lanes`, `is_stochastic`).
    pub fn gpu_tree_ema_accepted(&self, num_lanes: usize, is_stochastic: bool) -> f64 {
        self.gpu_tree_ema_accepted[usize::from(num_lanes > 1)][usize::from(is_stochastic)]
    }

    /// Update the online EMA of emitted tokens per GPU-tree speculative round.
    pub fn observe_gpu_tree_accepted(
        &mut self,
        num_lanes: usize,
        is_stochastic: bool,
        emitted_len: usize,
    ) {
        let lane_idx = usize::from(num_lanes > 1);
        let mode_idx = usize::from(is_stochastic);
        let obs = emitted_len.max(1) as f64;
        self.gpu_tree_ema_accepted[lane_idx][mode_idx] =
            0.8 * self.gpu_tree_ema_accepted[lane_idx][mode_idx] + 0.2 * obs;
    }

    /// Host-stage per-lane `DraftSelectTreeLaneDesc`s, RoPE tables, and draft
    /// token blocks into reusable pre-allocated GPU buffers without opening or
    /// synchronizing a Metal command buffer.
    ///
    /// Pair with [`Self::encode_commit_and_draft_gpu_tree_batch`] inside the
    /// target model's `before_verify` callback and [`Self::read_gpu_tree_batch_outputs`]
    /// after the single command buffer completes.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_commit_and_draft_gpu_tree_batch(
        &mut self,
        model: &Model,
        extra_commit_lanes: &mut [&mut SpeculatorLane],
        draft_lanes: &mut [&mut SpeculatorLane],
        lane_inputs: &[GpuTreeDraftLane<'_>],
    ) -> Result<PreparedGpuTreeBatch, SpeculativeError> {
        let num_lanes = draft_lanes.len();
        if num_lanes == 0 || num_lanes != lane_inputs.len() {
            return Err(SpeculativeError::Shape(format!(
                "prepare_commit_and_draft_gpu_tree_batch got {num_lanes} lanes and {} inputs",
                lane_inputs.len()
            )));
        }
        let block = self.block_size();
        for (i, inp) in lane_inputs.iter().enumerate() {
            if inp.tokens.len() != block {
                return Err(SpeculativeError::Shape(format!(
                    "GPU-tree lane {i} expected {block} draft input tokens, got {}",
                    inp.tokens.len()
                )));
            }
            if inp.max_nodes == 0 || inp.max_nodes > metal::nn::DRAFT_SELECT_MAX_NODES {
                return Err(SpeculativeError::Shape(format!(
                    "GPU-tree lane {i} max_nodes {} must be in 1..={}",
                    inp.max_nodes,
                    metal::nn::DRAFT_SELECT_MAX_NODES
                )));
            }
        }

        let borrowed = TargetVocabulary::borrow(model.borrow_vocabulary())
            .with_direct_q4_slice(self.allow_direct_q4_slice);
        let device = borrowed.device();
        if !self.supports_gpu_tree_select(device, num_lanes) {
            return Err(SpeculativeError::Shape(
                "prepare_commit_and_draft_gpu_tree_batch unsupported on this device or drafter"
                    .to_string(),
            ));
        }

        let needed_ws = num_lanes.max(DEFAULT_SPEC_MAX_LANES).max(2);
        if self
            .gpu_tree_workspace
            .as_ref()
            .is_none_or(|ws| ws.max_lanes < num_lanes)
        {
            self.gpu_tree_workspace = Some(
                metal::nn::DraftSelectTreeWorkspace::new(device, needed_ws)
                    .map_err(device_error)?,
            );
        }

        let sel = self.drafter.selector_geometry();
        let softcap = self.drafter.config().final_logit_softcapping;
        let softcap_mode = match self.drafter.config().selector_softcap_mode {
            dflash2::SelectorSoftcapMode::BeforeCorrection => {
                metal::nn::DraftSelectSoftcapMode::BeforeCorrection
            }
            dflash2::SelectorSoftcapMode::AfterCorrection => {
                metal::nn::DraftSelectSoftcapMode::AfterCorrection
            }
        };

        let single_pending = if num_lanes == 1 && extra_commit_lanes.is_empty() {
            draft_lanes[0]
                .pending_commit
                .filter(|p| self.commit && p.rows > 0)
        } else {
            None
        };
        let use_single_scratch = num_lanes == 1
            && extra_commit_lanes.is_empty()
            && single_pending.is_none_or(|p| p.slot_row_offset == 0 && p.rows <= block);

        let active_slots = if use_single_scratch {
            sel.positions
        } else {
            lane_inputs
                .iter()
                .map(|inp| inp.max_nodes)
                .max()
                .unwrap_or(1)
                .clamp(1, sel.positions)
        };

        let mut descs = Vec::with_capacity(num_lanes);
        let mut fixed_widths = Vec::with_capacity(num_lanes);
        let mut is_stochastic_vec = Vec::with_capacity(num_lanes);
        let mut any_stochastic = false;

        for inp in lane_inputs {
            let is_stochastic = inp.sample_cfg.is_some();
            any_stochastic |= is_stochastic;
            is_stochastic_vec.push(is_stochastic);
            fixed_widths.push(1 + inp.max_nodes);
            let cal = self.calibration.calibration_for(is_stochastic);
            let mut desc = if let Some(cfg) = inp.sample_cfg {
                metal::nn::DraftSelectTreeLaneDesc::stochastic(
                    inp.tokens[0],
                    inp.max_nodes,
                    active_slots,
                    sel.candidates,
                    cfg.temperature,
                    cfg.top_k,
                    cfg.top_p,
                    cfg.min_p,
                    cfg.seed,
                    cfg.step_base,
                    cal.slope,
                    cal.intercepts,
                )
            } else {
                metal::nn::DraftSelectTreeLaneDesc::greedy(
                    inp.tokens[0],
                    inp.max_nodes,
                    active_slots,
                    sel.candidates,
                    cal.slope,
                    cal.intercepts,
                )
            }
            .with_softcap(softcap, softcap_mode)
            .with_marginal_cost_pruning(inp.marginal_cost_floor, inp.min_nodes);
            if let Some(lookup) = inp.lookup {
                let rates = lookup_rate_table(lookup, is_stochastic);
                desc = desc.with_lookup(lookup.match_tokens, lookup.proposals, rates);
            }
            if !inp.eos_mask.is_empty() {
                desc = desc.with_eos_mask(inp.eos_mask);
            }
            descs.push(desc);
        }

        let ws = self
            .gpu_tree_workspace
            .as_mut()
            .expect("gpu_tree_workspace ensured above");
        ws.write_lane_descs(&descs).map_err(device_error)?;

        let mode = if use_single_scratch {
            let inp = &lane_inputs[0];
            self.scratch
                .write_validated_tokens(inp.tokens, self.drafter.geometry().vocab_size)
                .map_err(SpeculativeError::Drafter)?;
            self.drafter
                .prepare_rope_tables(&mut self.scratch, inp.rotary.as_u64(), block)
                .map_err(SpeculativeError::Drafter)?;
            let pending_rows = if let Some(p) = single_pending {
                self.drafter
                    .prepare_commit_rope_tables(&mut self.scratch, p.rotary_base, p.rows)
                    .map_err(SpeculativeError::Drafter)?;
                p.rows
            } else {
                0
            };
            PreparedGpuTreeMode::Single {
                rotary_position: inp.rotary.as_u64(),
                pending_commit_rows: pending_rows,
                allow_vocab_subset: inp.allow_vocab_subset,
            }
        } else {
            if self.batch_scratch.is_none() {
                let init_lanes = num_lanes.max(DEFAULT_SPEC_MAX_LANES).max(2);
                self.batch_scratch = Some(
                    self.drafter
                        .new_batch_scratch(device, init_lanes)
                        .map_err(SpeculativeError::Drafter)?,
                );
            }
            let batch = self
                .batch_scratch
                .as_mut()
                .expect("batch_scratch ensured above");
            let mut extra_commits: Vec<dflash2::model::BatchContextCommit<'_>> = Vec::new();
            for lane in extra_commit_lanes.iter_mut() {
                if let Some(p) = lane.pending_commit {
                    if self.commit && p.rows > 0 {
                        extra_commits.push(dflash2::model::BatchContextCommit {
                            context: &mut lane.context,
                            commit: dflash2::model::PendingCommitSpec {
                                slot_row_offset: p.slot_row_offset,
                                rows: p.rows,
                                rotary_base: p.rotary_base,
                            },
                        });
                    }
                }
            }
            let mut batch_lanes: Vec<dflash2::model::BatchDraftLane<'_>> = draft_lanes
                .iter_mut()
                .zip(lane_inputs.iter())
                .map(|(lane, inp)| {
                    let pending_commit = lane.pending_commit.and_then(|p| {
                        (self.commit && p.rows > 0).then_some(dflash2::model::PendingCommitSpec {
                            slot_row_offset: p.slot_row_offset,
                            rows: p.rows,
                            rotary_base: p.rotary_base,
                        })
                    });
                    dflash2::model::BatchDraftLane {
                        context: &mut lane.context,
                        pending_commit,
                        tokens: inp.tokens,
                        rotary_position: inp.rotary.as_u64(),
                        allow_vocab_subset: inp.allow_vocab_subset,
                    }
                })
                .collect();
            let prep = self
                .drafter
                .prepare_batch_tree_scores(
                    batch,
                    &mut extra_commits,
                    &mut batch_lanes,
                    &borrowed,
                    active_slots,
                )
                .map_err(SpeculativeError::Drafter)?;
            PreparedGpuTreeMode::Batch { prepared: prep }
        };

        let shape = metal::nn::DraftSelectTreeShape::new(
            num_lanes,
            sel.positions,
            sel.candidates,
            any_stochastic,
        )
        .map_err(device_error)?;

        let ws_ref = self
            .gpu_tree_workspace
            .as_ref()
            .expect("gpu_tree_workspace ensured above");
        Ok(PreparedGpuTreeBatch {
            mode,
            shape,
            fixed_widths,
            is_stochastic: is_stochastic_vec,
            verify_tokens: ws_ref.verify_tokens.clone(),
            verify_parent: ws_ref.verify_parent.clone(),
            verify_depths: ws_ref.verify_depths.clone(),
            verify_anc_masks: ws_ref.verify_anc_masks.clone(),
            verify_width: ws_ref.verify_width.clone(),
            spec_meta: ws_ref.spec_meta.clone(),
        })
    }

    /// Encode deferred drafter context commits, drafter forward + `select_tree_scores`,
    /// and `encode_draft_select_tree` directly onto the target's `&Encoder` with
    /// zero host synchronization or per-round buffer allocation.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_commit_and_draft_gpu_tree_batch(
        &mut self,
        model: &Model,
        encoder: &metal::nn::Encoder<'_>,
        prepared: &PreparedGpuTreeBatch,
        extra_commit_lanes: &mut [&mut SpeculatorLane],
        draft_lanes: &mut [&mut SpeculatorLane],
        draft_tokens: &[&[u32]],
        draft_rotaries: &[RotaryPosition],
        draft_subsets: &[bool],
    ) -> Result<(), metal::nn::GpuError> {
        let borrowed = TargetVocabulary::borrow(model.borrow_vocabulary())
            .with_direct_q4_slice(self.allow_direct_q4_slice);
        let plan = model.captured();
        let block = self.block_size();

        match &prepared.mode {
            PreparedGpuTreeMode::Single {
                rotary_position,
                pending_commit_rows,
                allow_vocab_subset,
            } => {
                // Consume the pending commit on lane 0 now that we are encoding it.
                let _ = draft_lanes[0].pending_commit.take();
                self.drafter.set_allow_vocab_subset(*allow_vocab_subset);
                let res = self.drafter.encode_commit_and_draft_tree_scores(
                    encoder,
                    &mut self.scratch,
                    &mut draft_lanes[0].context,
                    plan,
                    *pending_commit_rows,
                    &borrowed,
                    *rotary_position,
                    block,
                );
                self.drafter.set_allow_vocab_subset(false);
                res.map_err(|e| metal::nn::GpuError::Encode(e.to_string()))?;

                let ws = self
                    .gpu_tree_workspace
                    .as_ref()
                    .expect("gpu_tree_workspace prepared");
                metal::nn::encode_draft_select_tree(
                    encoder,
                    prepared.shape,
                    ws.buffers(
                        &self.scratch.select_ids,
                        &self.scratch.select_unary,
                        &self.scratch.select_pairs,
                    ),
                )
            }
            PreparedGpuTreeMode::Batch {
                prepared: batch_prep,
            } => {
                let batch = self.batch_scratch.as_mut().expect("batch_scratch prepared");
                let mut extra_commits: Vec<dflash2::model::BatchContextCommit<'_>> = Vec::new();
                for lane in extra_commit_lanes.iter_mut() {
                    if let Some(p) = lane.pending_commit.take() {
                        if self.commit && p.rows > 0 {
                            extra_commits.push(dflash2::model::BatchContextCommit {
                                context: &mut lane.context,
                                commit: dflash2::model::PendingCommitSpec {
                                    slot_row_offset: p.slot_row_offset,
                                    rows: p.rows,
                                    rotary_base: p.rotary_base,
                                },
                            });
                        }
                    }
                }
                let mut batch_lanes: Vec<dflash2::model::BatchDraftLane<'_>> = draft_lanes
                    .iter_mut()
                    .enumerate()
                    .map(|(i, lane)| {
                        let pending_commit = lane.pending_commit.take().and_then(|p| {
                            (self.commit && p.rows > 0).then_some(
                                dflash2::model::PendingCommitSpec {
                                    slot_row_offset: p.slot_row_offset,
                                    rows: p.rows,
                                    rotary_base: p.rotary_base,
                                },
                            )
                        });
                        dflash2::model::BatchDraftLane {
                            context: &mut lane.context,
                            pending_commit,
                            tokens: draft_tokens[i],
                            rotary_position: draft_rotaries[i].as_u64(),
                            allow_vocab_subset: draft_subsets[i],
                        }
                    })
                    .collect();
                self.drafter
                    .encode_batch_tree_scores(
                        encoder,
                        batch,
                        batch_prep,
                        plan,
                        &mut extra_commits,
                        &mut batch_lanes,
                        &borrowed,
                        "encode_commit_and_draft_gpu_tree_batch",
                    )
                    .map_err(|e| metal::nn::GpuError::Encode(e.to_string()))?;

                let ws = self
                    .gpu_tree_workspace
                    .as_ref()
                    .expect("gpu_tree_workspace prepared");
                metal::nn::encode_draft_select_tree(
                    encoder,
                    prepared.shape,
                    ws.buffers(&batch.select_ids, &batch.select_unary, &batch.select_pairs),
                )
            }
        }
    }

    /// Read back ONLY the compact per-lane GPU tree outputs (`verify_width`,
    /// `verify_tokens`, `verify_parent`, `verify_depths` — `< 260` bytes/lane)
    /// after the single command buffer completes and reconstruct each lane's
    /// [`dflash2::selector::DraftTree`].
    pub fn read_gpu_tree_batch_outputs(
        &self,
        prepared: &PreparedGpuTreeBatch,
    ) -> Result<Vec<dflash2::selector::DraftTree>, SpeculativeError> {
        let num_lanes = prepared.fixed_widths.len();
        let max_w = metal::nn::DRAFT_SELECT_MAX_WIDTH;
        let width_bytes = prepared
            .verify_width
            .read_range(0, num_lanes * 4)
            .map_err(device_error)?;
        let tok_bytes = prepared
            .verify_tokens
            .read_range(0, num_lanes * max_w * 4)
            .map_err(device_error)?;
        let par_bytes = prepared
            .verify_parent
            .read_range(0, num_lanes * max_w * 4)
            .map_err(device_error)?;
        let dep_bytes = prepared
            .verify_depths
            .read_range(0, num_lanes * max_w * 4)
            .map_err(device_error)?;

        let read_u32 = |bytes: &[u8], idx: usize| -> u32 {
            let o = idx * 4;
            u32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]])
        };
        let read_i32 = |bytes: &[u8], idx: usize| -> i32 {
            let o = idx * 4;
            i32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]])
        };

        let mut out = Vec::with_capacity(num_lanes);
        for (l, &raw_fixed_w) in prepared.fixed_widths.iter().enumerate().take(num_lanes) {
            let fixed_w = raw_fixed_w.min(max_w);
            let actual_w = (read_u32(&width_bytes, l) as usize).clamp(1, fixed_w);
            let base = l * max_w;
            let mut tokens = Vec::with_capacity(actual_w);
            let mut parent = Vec::with_capacity(actual_w);
            let mut depths = Vec::with_capacity(actual_w);
            let mut children = vec![Vec::new(); actual_w];
            for r in 0..actual_w {
                tokens.push(read_u32(&tok_bytes, base + r));
                let p = if r == 0 {
                    -1
                } else {
                    read_i32(&par_bytes, base + r)
                };
                parent.push(p);
                depths.push(if r == 0 {
                    0
                } else {
                    read_u32(&dep_bytes, base + r)
                });
                if r > 0 && p >= 0 && (p as usize) < r {
                    children[p as usize].push(r);
                }
            }
            out.push(dflash2::selector::DraftTree {
                tokens,
                parent,
                depths,
                children,
            });
        }
        Ok(out)
    }

    /// Collect lightweight online calibration labels for stochastic lanes
    /// directly from UMA-resident `SpecTreeRejectMeta` and lookup observations
    /// for lanes that carried a suffix-lookup chain (zero extra GPU syncs).
    pub fn collect_gpu_tree_feedback(
        &self,
        prepared: &PreparedGpuTreeBatch,
        lane_idx: usize,
        tree: &dflash2::selector::DraftTree,
        accepted_rows: &[usize],
        emitted: &[u32],
        suffix_match: Option<&spec::SuffixMatch>,
    ) -> (
        Vec<dflash2::CalibrationLabel>,
        Vec<dflash2::selector::LookupObservation>,
    ) {
        let mut cal_labels = Vec::new();
        let is_stochastic = prepared.is_stochastic[lane_idx];

        if is_stochastic {
            let meta_off = metal::nn::SpecTreeRejectMeta::lane_byte_offset(lane_idx);
            let meta_raw = prepared.spec_meta.as_bytes();
            if meta_off + metal::nn::SPEC_TREE_REJECT_META_BYTES <= meta_raw.len() {
                if let Ok(meta) = metal::nn::SpecTreeRejectMeta::from_bytes(
                    &meta_raw[meta_off..meta_off + metal::nn::SPEC_TREE_REJECT_META_BYTES],
                ) {
                    let w = tree.width();
                    for (&parent_row, &selected) in accepted_rows.iter().zip(emitted.iter()) {
                        if parent_row >= w || parent_row >= metal::nn::DRAFT_SELECT_MAX_WIDTH {
                            continue;
                        }
                        let [num_cands, num_children, edge_offset, _depth] =
                            meta.row_meta[parent_row];
                        if num_children == 0 || num_cands <= 1 {
                            continue;
                        }
                        let e0 = edge_offset as usize;
                        if e0 >= metal::nn::DRAFT_SELECT_MAX_WIDTH {
                            continue;
                        }
                        let base_probs = &meta.cand_probs[e0];
                        let mut rem_cap = 1.0f32;
                        for j in 0..(num_children as usize) {
                            let e = e0 + j;
                            if e >= metal::nn::DRAFT_SELECT_MAX_WIDTH {
                                break;
                            }
                            let child_row = meta.edge_meta[e][0] as usize;
                            let cand_slot = meta.edge_meta[e][1] as usize;
                            if child_row >= w || cand_slot >= metal::nn::DRAFT_SELECT_MAX_SPEC_CANDS
                            {
                                continue;
                            }
                            let pos = (tree.depths[child_row] as usize).saturating_sub(1);
                            if pos >= dflash2::CALIBRATION_POSITIONS {
                                continue;
                            }
                            let q = base_probs[cand_slot];
                            if q > 0.0 && q <= 1.0 && rem_cap > 0.0 {
                                let qc = q.clamp(1.0e-6, 1.0 - 1.0e-6);
                                let logit_q = (qc / (1.0 - qc)).ln();
                                let accepted = tree.tokens[child_row] == selected;
                                cal_labels.push(dflash2::CalibrationLabel {
                                    position: pos,
                                    logit_q,
                                    accepted,
                                    cap: rem_cap.clamp(0.0, 1.0),
                                });
                                rem_cap = (rem_cap - q).max(0.0);
                            }
                        }
                    }
                }
            }
        }

        let mut lookup_obs = Vec::new();
        if let Some(m) = suffix_match {
            let sel = self.drafter.selector_geometry();
            let ids_buf = match &prepared.mode {
                PreparedGpuTreeMode::Single { .. } => &self.scratch.select_ids,
                PreparedGpuTreeMode::Batch { .. } => {
                    &self
                        .batch_scratch
                        .as_ref()
                        .expect("batch_scratch prepared")
                        .select_ids
                }
            };
            let ids_raw = ids_buf.as_bytes();
            let lane_elem_base = lane_idx * sel.positions * sel.candidates;
            for (depth, &prop_tok) in m.proposals.iter().enumerate() {
                if depth >= emitted.len() {
                    break;
                }
                let agreement = if depth < sel.positions && sel.candidates > 0 {
                    let row_elem_base = lane_elem_base + depth * sel.candidates;
                    let byte_end = (row_elem_base + sel.candidates) * 4;
                    if byte_end <= ids_raw.len() {
                        let read_id = |k: usize| -> u32 {
                            let o = (row_elem_base + k) * 4;
                            u32::from_le_bytes([
                                ids_raw[o],
                                ids_raw[o + 1],
                                ids_raw[o + 2],
                                ids_raw[o + 3],
                            ])
                        };
                        if read_id(0) == prop_tok {
                            dflash2::LookupAgreement::Top
                        } else if (1..sel.candidates).any(|k| read_id(k) == prop_tok) {
                            dflash2::LookupAgreement::Candidate
                        } else {
                            dflash2::LookupAgreement::Absent
                        }
                    } else {
                        dflash2::LookupAgreement::Unknown
                    }
                } else {
                    dflash2::LookupAgreement::Unknown
                };
                let accepted = emitted[depth] == prop_tok;
                lookup_obs.push(dflash2::selector::LookupObservation {
                    is_stochastic,
                    match_tokens: m.match_tokens,
                    depth,
                    agreement,
                    accepted,
                });
                if !accepted {
                    break;
                }
            }
        }

        (cal_labels, lookup_obs)
    }
}

/// Per-lane input specification for [`Speculator::prepare_commit_and_draft_gpu_tree_batch`].
pub struct GpuTreeDraftLane<'a> {
    pub tokens: &'a [u32],
    pub rotary: RotaryPosition,
    pub max_nodes: usize,
    pub allow_vocab_subset: bool,
    pub sample_cfg: Option<dflash2::DraftSampleConfig>,
    pub lookup: Option<dflash2::LookupChain<'a>>,
    pub eos_mask: &'a [u32],
    pub marginal_cost_floor: f32,
    pub min_nodes: usize,
}

enum PreparedGpuTreeMode {
    Single {
        rotary_position: u64,
        pending_commit_rows: usize,
        allow_vocab_subset: bool,
    },
    Batch {
        prepared: dflash2::model::PreparedBatchTreeScores,
    },
}

/// Prepared GPU-tree drafting state bridging `prepare_*`, `encode_*` (inside
/// the target's single Metal command buffer), and `read_*` (after wait).
pub struct PreparedGpuTreeBatch {
    mode: PreparedGpuTreeMode,
    shape: metal::nn::DraftSelectTreeShape,
    fixed_widths: Vec<usize>,
    is_stochastic: Vec<bool>,
    verify_tokens: metal::nn::Buffer,
    verify_parent: metal::nn::Buffer,
    verify_depths: metal::nn::Buffer,
    verify_anc_masks: metal::nn::Buffer,
    verify_width: metal::nn::Buffer,
    spec_meta: metal::nn::Buffer,
}

impl PreparedGpuTreeBatch {
    /// Borrow the 5 GPU tree buffers consumed by
    /// [`qwen3_5::Model::forward_batch_speculative_from_gpu_tree_with`].
    pub fn gpu_tree_buffers(&self) -> qwen3_5::model::GpuTreeBuffers<'_> {
        qwen3_5::model::GpuTreeBuffers {
            verify_tokens: &self.verify_tokens,
            verify_parent: &self.verify_parent,
            verify_depths: &self.verify_depths,
            verify_anc_masks: &self.verify_anc_masks,
            verify_width: &self.verify_width,
        }
    }

    /// Borrow the packed per-lane `SpecTreeRejectMeta` GPU buffer consumed by
    /// [`sampling::Sampler::encode_spec_tree_reject_rows_from_gpu_meta`].
    pub fn spec_meta(&self) -> &metal::nn::Buffer {
        &self.spec_meta
    }

    /// Fixed pre-draft verify width `W_lane = 1 + max_nodes_lane` per lane.
    pub fn fixed_widths(&self) -> &[usize] {
        &self.fixed_widths
    }
}

/// Snapshot the `[depth_bucket: 6][agreement: 4]` conditional acceptance rate
/// table for `lookup`, matching `dflash2`'s internal CPU rate table bit-for-bit.
pub(crate) fn lookup_rate_table(
    lookup: dflash2::LookupChain<'_>,
    is_stochastic: bool,
) -> [[f32; metal::nn::DRAFT_SELECT_LOOKUP_AGREEMENTS]; metal::nn::DRAFT_SELECT_LOOKUP_DEPTH_BUCKETS]
{
    match lookup.acceptance {
        Some(acc) => acc.rate_table(is_stochastic, lookup.match_tokens),
        None => dflash2::selector::LookupAcceptance::new()
            .rate_table(is_stochastic, lookup.match_tokens),
    }
}

/// Per-lane yield and context inputs for measurement-driven GPU-tree width pricing.
#[derive(Debug, Clone, Copy)]
pub struct GpuTreeLanePricing {
    /// Maximum drafted nodes permitted by context/output room (`0..=15`).
    pub tree_room: usize,
    /// Active KV cache length in tokens for this lane.
    pub kv_tokens: usize,
    /// Online expected accepted tokens per round for this lane (`>= 1.0`).
    pub ema_accepted: f64,
    /// Whether this lane runs stochastic rejection sampling (`temperature > 0`).
    pub is_stochastic: bool,
    /// Optional `(match_tokens, avail_len)` suffix-lookup continuation match.
    pub lookup: Option<(usize, usize)>,
}

/// Measurement-driven pre-draft verify width plan and analytical GPU pruning floors.
#[derive(Debug, Clone, PartialEq)]
pub struct GpuTreeWidthPlan {
    /// Total verify rows `W_k = 1 + max_nodes_k` per lane (`1..=16`).
    pub widths: Vec<usize>,
    /// Per-lane `marginal_cost_floor` passed to `draft_select_tree_gpu`.
    pub marginal_cost_floors: Vec<f32>,
}

#[inline]
fn expected_chain_tokens_for_prob(draft_depth: usize, step_prob: f64) -> f64 {
    let p = step_prob.clamp(0.0, 0.999);
    if (1.0 - p) <= 1.0e-6 {
        1.0 + draft_depth as f64
    } else {
        (1.0 - p.powi((draft_depth + 1) as i32)) / (1.0 - p)
    }
}

#[inline]
fn infer_step_prob_from_ema(ema_accepted: f64) -> f64 {
    let clean = if ema_accepted.is_finite() {
        ema_accepted
    } else {
        3.5
    };
    let target = clean.clamp(1.02, 7.92);
    let mut lo = 0.02f64;
    let mut hi = 0.985f64;
    for _ in 0..12 {
        let mid = 0.5 * (lo + hi);
        if expected_chain_tokens_for_prob(7, mid) < target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

#[inline]
fn expected_draft_tree_tokens(drafted_nodes: usize, step_prob: f64) -> f64 {
    let spine_depth = drafted_nodes.min(7);
    let spine = expected_chain_tokens_for_prob(spine_depth, step_prob);
    if drafted_nodes <= 7 {
        return spine.min(1.0 + drafted_nodes as f64);
    }
    let extra = drafted_nodes - 7;
    let branch_sum = 0.48 * step_prob.powi(4) * (1.0 - 0.85f64.powi(extra as i32)) / (1.0 - 0.85);
    (spine + branch_sum).min(1.0 + drafted_nodes as f64)
}

#[inline]
fn gpu_tree_step_cost_ms(
    widths: &[usize],
    lanes: &[GpuTreeLanePricing],
    kv_format: metal::kv_pool::KvFormat,
    kv_geometry: spec::verify_budget::KvPassGeometry,
    per_pass_ms_per_1k_kv: f64,
    base_step_ms: f64,
) -> f64 {
    let n = widths.len();
    let base_ms = if base_step_ms.is_finite() && base_step_ms > 0.0 {
        base_step_ms
    } else {
        24.0
    };
    let pass_slope_per_1k = if per_pass_ms_per_1k_kv.is_finite() && per_pass_ms_per_1k_kv > 0.0 {
        per_pass_ms_per_1k_kv
    } else {
        0.048 * kv_format.effective_elem_bytes()
    };
    let total_rows: usize = widths.iter().sum();
    let compute_factor = if n == 1 {
        let w = widths[0];
        let stoch_row = if lanes[0].is_stochastic {
            0.0020 * (w.saturating_sub(2) as f64)
        } else {
            0.0
        };
        1.0 + 0.0035 * (w.saturating_sub(2) as f64) + stoch_row + if w > 8 { 0.015 } else { 0.0 }
    } else if n == 2 {
        let (w0, w1) = (widths[0], widths[1]);
        let tile_step = if total_rows > 16 {
            0.14 + 0.0025 * ((total_rows - 16) as f64)
        } else {
            0.0
        };
        let gdn_wide = (if w0 > 8 { 0.008 } else { 0.0 }) + (if w1 > 8 { 0.008 } else { 0.0 });
        let stoch_row = (if lanes[0].is_stochastic {
            0.0015 * (w0.saturating_sub(2) as f64)
        } else {
            0.0
        }) + (if lanes[1].is_stochastic {
            0.0015 * (w1.saturating_sub(2) as f64)
        } else {
            0.0
        });
        1.0 + 0.0025 * (total_rows.saturating_sub(4) as f64) + tile_step + gdn_wide + stoch_row
    } else {
        let tile_step = if total_rows > 32 {
            0.32 + 0.0020 * ((total_rows - 32) as f64)
        } else if total_rows > 16 {
            0.08 + 0.0015 * ((total_rows - 16) as f64)
        } else {
            0.0
        };
        1.0 + 0.0018 * (total_rows.saturating_sub(2 * n) as f64) + tile_step
    };

    let mut kv_ms = 0.0f64;
    for (&w, lane) in widths.iter().zip(lanes.iter()) {
        if lane.kv_tokens > 0 {
            let kv_passes = kv_geometry.effective_passes(w);
            kv_ms += pass_slope_per_1k * (lane.kv_tokens as f64 / 1_000.0) * kv_passes;
        }
    }
    (base_ms * compute_factor + kv_ms).max(1.0e-6)
}

/// Price per-lane pre-draft verify widths `W_k = 1 + max_nodes_k` and GPU node
/// pruning floors continuously by maximizing `sum_k E[gain_k(W_k)] / cost_ms(W, kv)`
/// over measured `base_step_ms`, `per_pass_ms_per_1k_kv`, per-lane `ema_accepted`,
/// and online `LookupAcceptance::expected_chain_gain`.
#[allow(dead_code)]
pub fn plan_gpu_tree_widths(
    lanes: &[GpuTreeLanePricing],
    lookup_acceptance: &dflash2::selector::LookupAcceptance,
    kv_format: metal::kv_pool::KvFormat,
    per_pass_ms_per_1k_kv: f64,
    base_step_ms: f64,
    capture_limit: usize,
    explicit_max_proposals: Option<usize>,
) -> GpuTreeWidthPlan {
    let default_geometry = spec::verify_budget::KvPassGeometry::TensorSplit {
        gqa: 6,
        head_dim: 256,
        is_bq32_quant: matches!(
            kv_format,
            metal::kv_pool::KvFormat::Int8 | metal::kv_pool::KvFormat::HqK4V3
        ),
    };
    plan_gpu_tree_widths_with_geometry(
        lanes,
        lookup_acceptance,
        kv_format,
        default_geometry,
        per_pass_ms_per_1k_kv,
        base_step_ms,
        capture_limit,
        explicit_max_proposals,
    )
}

/// Price per-lane pre-draft verify widths `W_k` using an explicit
/// [`spec::verify_budget::KvPassGeometry`] matching the target model's Split-KV
/// query-block dispatch (`Bq32` / `Bq48` / `Bq64`).
#[allow(clippy::too_many_arguments)]
pub fn plan_gpu_tree_widths_with_geometry(
    lanes: &[GpuTreeLanePricing],
    lookup_acceptance: &dflash2::selector::LookupAcceptance,
    kv_format: metal::kv_pool::KvFormat,
    kv_geometry: spec::verify_budget::KvPassGeometry,
    per_pass_ms_per_1k_kv: f64,
    base_step_ms: f64,
    capture_limit: usize,
    explicit_max_proposals: Option<usize>,
) -> GpuTreeWidthPlan {
    let n = lanes.len();
    if n == 0 {
        return GpuTreeWidthPlan {
            widths: Vec::new(),
            marginal_cost_floors: Vec::new(),
        };
    }

    if let Some(exp) = explicit_max_proposals {
        let cap_nodes = exp.clamp(1, metal::nn::DRAFT_SELECT_MAX_NODES);
        let mut widths: Vec<usize> = lanes
            .iter()
            .map(|l| 1 + cap_nodes.min(l.tree_room))
            .collect();
        trim_widths_to_capture_limit(&mut widths, capture_limit);
        return GpuTreeWidthPlan {
            widths,
            marginal_cost_floors: vec![0.0; n],
        };
    }

    let mut gain_tables: Vec<[f64; metal::nn::DRAFT_SELECT_MAX_WIDTH + 1]> = Vec::with_capacity(n);
    let mut min_widths = Vec::with_capacity(n);
    let mut max_widths = Vec::with_capacity(n);

    let per_lane_hard_cap = if n <= 2 {
        metal::nn::DRAFT_SELECT_MAX_NODES
    } else {
        MULTI_LANE_WIDE_MAX_NODES
    };

    for lane in lanes {
        let room = lane.tree_room.min(per_lane_hard_cap);
        let min_w = if room == 0 { 1 } else { 2 };
        let max_w = 1 + room;
        min_widths.push(min_w);
        max_widths.push(max_w);
        let step_p = infer_step_prob_from_ema(lane.ema_accepted);
        let mut table = [1.0f64; metal::nn::DRAFT_SELECT_MAX_WIDTH + 1];
        for (w, slot) in table.iter_mut().enumerate().take(max_w + 1).skip(1) {
            *slot = match lane.lookup {
                Some((match_tokens, avail_len)) => lookup_acceptance.expected_tree_total_tokens(
                    lane.is_stochastic,
                    match_tokens,
                    avail_len,
                    w,
                    |d| expected_draft_tree_tokens(d, step_p),
                ),
                None => expected_draft_tree_tokens(w - 1, step_p),
            };
        }
        gain_tables.push(table);
    }

    let mut widths = min_widths.clone();
    if n == 1 {
        let max_w = max_widths[0].min(capture_limit.max(1));
        let min_w = min_widths[0].min(max_w);
        let mut best_w = min_w;
        let mut best_tps = f64::NEG_INFINITY;
        for (w, &gain) in gain_tables[0]
            .iter()
            .enumerate()
            .take(max_w + 1)
            .skip(min_w)
        {
            let tps = gain
                / gpu_tree_step_cost_ms(
                    &[w],
                    lanes,
                    kv_format,
                    kv_geometry,
                    per_pass_ms_per_1k_kv,
                    base_step_ms,
                );
            if tps > best_tps {
                best_tps = tps;
                best_w = w;
            }
        }
        widths[0] = best_w;
    } else if n == 2 {
        let mut best_pair = [min_widths[0], min_widths[1]];
        let mut best_tps = f64::NEG_INFINITY;
        for w0 in min_widths[0]..=max_widths[0] {
            for w1 in min_widths[1]..=max_widths[1] {
                if w0 + w1 > capture_limit && (w0 > min_widths[0] || w1 > min_widths[1]) {
                    continue;
                }
                let total_gain = gain_tables[0][w0] + gain_tables[1][w1];
                let tps = total_gain
                    / gpu_tree_step_cost_ms(
                        &[w0, w1],
                        lanes,
                        kv_format,
                        kv_geometry,
                        per_pass_ms_per_1k_kv,
                        base_step_ms,
                    );
                if tps > best_tps {
                    best_tps = tps;
                    best_pair = [w0, w1];
                }
            }
        }
        widths[0] = best_pair[0];
        widths[1] = best_pair[1];
        trim_widths_to_capture_limit(&mut widths, capture_limit);
    } else {
        trim_widths_to_capture_limit(&mut widths, capture_limit);
        let mut cur_gain: f64 = widths
            .iter()
            .enumerate()
            .map(|(k, &w)| gain_tables[k][w])
            .sum();
        let mut cur_tps = cur_gain
            / gpu_tree_step_cost_ms(
                &widths,
                lanes,
                kv_format,
                kv_geometry,
                per_pass_ms_per_1k_kv,
                base_step_ms,
            );
        loop {
            let cur_sum: usize = widths.iter().sum();
            if cur_sum >= capture_limit {
                break;
            }
            let rem_budget = capture_limit - cur_sum;
            let mut best_move: Option<(usize, usize, f64, f64)> = None;
            for k in 0..n {
                let max_cand = max_widths[k].min(widths[k] + rem_budget);
                for cand_w in (widths[k] + 1)..=max_cand {
                    let next_gain = cur_gain - gain_tables[k][widths[k]] + gain_tables[k][cand_w];
                    let old_w = widths[k];
                    widths[k] = cand_w;
                    let next_cost = gpu_tree_step_cost_ms(
                        &widths,
                        lanes,
                        kv_format,
                        kv_geometry,
                        per_pass_ms_per_1k_kv,
                        base_step_ms,
                    );
                    widths[k] = old_w;
                    let next_tps = next_gain / next_cost;
                    if next_tps > cur_tps && best_move.is_none_or(|(_, _, _, bt)| next_tps > bt) {
                        best_move = Some((k, cand_w, next_gain, next_tps));
                    }
                }
            }
            if let Some((win_k, win_w, win_gain, win_tps)) = best_move {
                widths[win_k] = win_w;
                cur_gain = win_gain;
                cur_tps = win_tps;
            } else {
                break;
            }
        }
    }

    let base_ms = if base_step_ms.is_finite() && base_step_ms > 0.0 {
        base_step_ms
    } else {
        24.0
    };
    let step_cost_ms = gpu_tree_step_cost_ms(
        &widths,
        lanes,
        kv_format,
        kv_geometry,
        per_pass_ms_per_1k_kv,
        base_step_ms,
    );
    let mut marginal_cost_floors = Vec::with_capacity(n);
    for (k, (&w, lane)) in widths.iter().zip(lanes.iter()).enumerate() {
        let per_row_frac = if lane.is_stochastic { 0.0055 } else { 0.0035 };
        let delta_cost_ms = base_ms * per_row_frac;
        let exp_tokens = gain_tables[k][w];
        marginal_cost_floors.push(
            metal::nn::DraftSelectTreeLaneDesc::compute_marginal_cost_floor(
                delta_cost_ms,
                step_cost_ms,
                exp_tokens,
            ),
        );
    }

    GpuTreeWidthPlan {
        widths,
        marginal_cost_floors,
    }
}

fn trim_widths_to_capture_limit(widths: &mut [usize], capture_limit: usize) {
    let mut sum: usize = widths.iter().sum();
    while sum > capture_limit {
        let Some((idx, _)) = widths
            .iter()
            .enumerate()
            .filter(|(_, &w)| w > 2)
            .max_by_key(|&(_, &w)| w)
        else {
            break;
        };
        widths[idx] -= 1;
        sum -= 1;
    }
}

/// Convenience wrapper returning only the per-lane pre-draft verify widths `W_k`
/// from [`plan_gpu_tree_widths`].
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub fn select_gpu_tree_fixed_widths(
    lanes: &[GpuTreeLanePricing],
    lookup_acceptance: &dflash2::selector::LookupAcceptance,
    kv_format: metal::kv_pool::KvFormat,
    per_pass_ms_per_1k_kv: f64,
    base_step_ms: f64,
    capture_limit: usize,
    explicit_max_proposals: Option<usize>,
) -> Vec<usize> {
    plan_gpu_tree_widths(
        lanes,
        lookup_acceptance,
        kv_format,
        per_pass_ms_per_1k_kv,
        base_step_ms,
        capture_limit,
        explicit_max_proposals,
    )
    .widths
}

/// The bytes the memory gate adds up for one load.
///
/// The three terms are the gate's whole rule: the drafter's own resident set,
/// the target's own bytes, and the target's key-value cache. They are named
/// here so the figure the gate refuses against is one thing rather than an
/// expression at the call site.
///
/// The drafter's term is everything this path occupies: its own three
/// allocations and the two the path adds on the target's side. The target's
/// capture is **not** in the target's term, because the capture belongs to the
/// speculative path and is counted here; counting it on both sides would price
/// it twice.
fn gate_bytes(resident: usize, target: qwen3_5::ResidentBytes) -> spec::GateBytes {
    spec::GateBytes {
        drafter: resident as u64,
        target: target.own,
        kv_cache: target.kv_cache,
    }
}

/// The bytes the target's capture buffers occupy.
///
/// One slot per captured layer plus the zero buffer a captured row is copied
/// through, each `rows * hidden` floats.
///
/// The resident's own target-side cost has to agree with this, so it is the one
/// copy: the caller asks for these bytes rather than restating the formula.
pub(crate) fn capture_buffer_bytes(layers: usize, rows: usize, hidden: usize) -> usize {
    (layers + 1)
        .saturating_mul(rows)
        .saturating_mul(hidden)
        .saturating_mul(4)
}

fn device_error(error: metal::nn::GpuError) -> SpeculativeError {
    SpeculativeError::Device(error.to_string())
}

impl From<SpeculativeError> for GenerationError {
    fn from(error: SpeculativeError) -> Self {
        match error {
            SpeculativeError::Device(reason) => GenerationError::Device(reason),
            other => GenerationError::Unsupported(other.to_string()),
        }
    }
}

/// Capture the target's gated-delta state before a block's forward.
///
/// This is moment one of the rollback contract: the blobs are what a restore is
/// compared against, before anything has been replayed.
#[cfg(feature = "acceptance")]
pub fn capture(model: &Model, layout: &StateLayout) -> Result<GatedDelta, SpeculativeError> {
    qwen3_5::prefix::capture_gated_delta(model, layout).map_err(SpeculativeError::State)
}

/// Restore the captured state, which is the other half of moment one.
#[cfg(feature = "acceptance")]
pub fn restore(
    model: &mut Model,
    layout: &StateLayout,
    snapshot: &GatedDelta,
) -> Result<(), SpeculativeError> {
    qwen3_5::prefix::restore_gated_delta(model, layout, snapshot).map_err(SpeculativeError::State)
}

/// Convert a stochastically drafted [`dflash2::SampledDraftChain`] into sparse
/// GPU rejection-sampling steps for [`sampling::Sampler::encode_spec_reject_rows`].
pub(crate) fn to_spec_draft_steps(
    chain: &dflash2::SampledDraftChain,
) -> Vec<sampling::SpecDraftStep> {
    chain
        .steps
        .iter()
        .map(|s| sampling::SpecDraftStep {
            draft_token: s.token,
            draft_prob: s.draft_prob,
            cand_ids: s.cand_ids.clone(),
            cand_probs: s.cand_probs.clone(),
        })
        .collect()
}

/// Resolve per-step GPU rejection-sampling outcomes plus the bonus row into
/// `(emitted_tokens, surviving_rows)` where `surviving_rows == emitted_tokens.len()`.
pub(crate) fn resolve_spec_reject_chain(
    outcomes: &[sampling::SpecRowOutcome],
    bonus: Result<u32, metal::nn::GpuError>,
    eos_stops: &std::collections::BTreeSet<u32>,
) -> Result<(Vec<u32>, usize), crate::GenerationError> {
    let mut emitted = Vec::with_capacity(outcomes.len() + 1);
    let mut all_accepted = true;
    for &row_outcome in outcomes {
        match row_outcome {
            sampling::SpecRowOutcome::Accepted(tok) => {
                emitted.push(tok);
                if eos_stops.contains(&tok) {
                    all_accepted = false;
                    break;
                }
            }
            sampling::SpecRowOutcome::Rejected(tok) => {
                emitted.push(tok);
                all_accepted = false;
                break;
            }
            sampling::SpecRowOutcome::NoCandidates => {
                return Err(crate::GenerationError::NoCandidates);
            }
        }
    }
    if all_accepted {
        let tok = bonus.map_err(|err| match err {
            metal::nn::GpuError::NoCandidates => crate::GenerationError::NoCandidates,
            other => crate::GenerationError::Device(other.to_string()),
        })?;
        emitted.push(tok);
    }
    let surviving = emitted.len();
    Ok((emitted, surviving))
}

/// Convert a [`dflash2::SampledDraftTree`] into GPU multi-child rejection nodes
/// for [`sampling::Sampler::encode_spec_tree_reject_rows`].
pub(crate) fn to_spec_tree_nodes(
    sampled: &dflash2::SampledDraftTree,
) -> Vec<sampling::SpecTreeNode> {
    sampled
        .nodes
        .iter()
        .map(|node| sampling::SpecTreeNode {
            cand_ids: node.cand_ids.clone(),
            children: node
                .children
                .iter()
                .map(|child| sampling::SpecTreeChild {
                    child_row: child.child_row,
                    cand_slot: child.cand_slot,
                    cand_probs: child.cand_probs.clone(),
                })
                .collect(),
        })
        .collect()
}

/// Accepted input rows and emitted output tokens from walking per-node GPU
/// speculative tree rejection outcomes (`accepted_rows.len() == emitted.len()`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ResolvedSpecTreeWalk {
    pub accepted_rows: Vec<usize>,
    pub emitted: Vec<u32>,
}

/// Walk per-node GPU [`sampling::SpecTreeNodeOutcome`]s from root `0` down
/// `tree`, enforcing `eos_stops` with the exact same `accepted_rows.len() == emitted.len()`
/// invariant as [`spec::tree::verify_tree_greedy_with_stops`].
pub(crate) fn resolve_spec_tree_walk(
    tree: &dflash2::selector::DraftTree,
    outcomes: &[sampling::SpecTreeNodeOutcome],
    eos_stops: &std::collections::BTreeSet<u32>,
) -> Result<ResolvedSpecTreeWalk, crate::GenerationError> {
    let w = tree.width();
    if w == 0 || outcomes.len() < w {
        return Err(crate::GenerationError::Device(format!(
            "speculative tree walk received {} outcomes for width {w}",
            outcomes.len()
        )));
    }
    let mut cur = 0usize;
    let mut accepted_rows = Vec::with_capacity(w);
    accepted_rows.push(0);
    let mut emitted = Vec::with_capacity(w);

    for _ in 0..w {
        match outcomes[cur] {
            sampling::SpecTreeNodeOutcome::NoCandidates => {
                return Err(crate::GenerationError::NoCandidates);
            }
            sampling::SpecTreeNodeOutcome::RejectedBonus(bonus_tok) => {
                // Exact target verification: `sample_topk32_tree_reject` guarantees `bonus_tok`
                // follows `P_target(. | prefix_cur)`. If a child row of `cur` (e.g. a parallel
                // lookup-chain row not present in `edge_meta`) carries `bonus_tok`, continuing
                // into that pre-verified child row preserves the exact target distribution.
                if let Some(&child_row) = tree.children[cur].iter().find(|&&c| {
                    c > cur && c < w && tree.parent[c] == cur as i32 && tree.tokens[c] == bonus_tok
                }) {
                    emitted.push(bonus_tok);
                    if eos_stops.contains(&bonus_tok) {
                        return Ok(ResolvedSpecTreeWalk {
                            accepted_rows,
                            emitted,
                        });
                    }
                    accepted_rows.push(child_row);
                    cur = child_row;
                } else {
                    emitted.push(bonus_tok);
                    return Ok(ResolvedSpecTreeWalk {
                        accepted_rows,
                        emitted,
                    });
                }
            }
            sampling::SpecTreeNodeOutcome::AcceptedChild(child_row) => {
                if child_row <= cur || child_row >= w || tree.parent[child_row] != cur as i32 {
                    return Err(crate::GenerationError::Device(format!(
                        "speculative tree accepted invalid child row {child_row} under parent {cur}"
                    )));
                }
                let tok = tree.tokens[child_row];
                emitted.push(tok);
                if eos_stops.contains(&tok) {
                    return Ok(ResolvedSpecTreeWalk {
                        accepted_rows,
                        emitted,
                    });
                }
                accepted_rows.push(child_row);
                cur = child_row;
            }
        }
    }

    Err(crate::GenerationError::Device(
        "speculative tree walk exceeded tree width without terminating".to_string(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The gate is given three figures and they land in three terms.
    ///
    /// A gate that dropped the key-value cache, or that added the target's
    /// capture twice, would still add up to a number. This is the check that
    /// the number is the right number.
    #[test]
    fn the_gate_is_given_the_drafter_the_target_and_the_cache() {
        let target = qwen3_5::ResidentBytes {
            own: 10,
            kv_cache: 3,
        };
        let bytes = gate_bytes(7, target);
        assert_eq!(bytes.drafter, 7, "the drafter's own term");
        assert_eq!(bytes.target, 10, "the target's own term");
        assert_eq!(bytes.kv_cache, 3, "the key-value cache's term");
    }

    /// A refusal says what it refused on: the bytes needed, the bytes
    /// available and the headroom.
    ///
    /// The numbers are the point of the log line. A refusal that named only
    /// the verdict would leave a reader with nothing to act on.
    #[test]
    fn a_refusal_names_the_bytes_needed_and_the_bytes_available() {
        let report = GateReport {
            required: 100,
            available: 50,
            headroom_bytes: 2,
            forced: false,
        };
        let rendered = report.to_string();
        assert!(
            rendered.contains("100 bytes needed"),
            "the refusal does not name the bytes needed: {rendered}"
        );
        assert!(
            rendered.contains("50 bytes available"),
            "the refusal does not name the bytes available: {rendered}"
        );
        assert!(
            rendered.contains("2 bytes of headroom"),
            "the refusal does not name the headroom: {rendered}"
        );
    }

    /// The error the refusal travels as carries the same numbers.
    #[test]
    fn a_gate_refusal_carries_its_report() {
        let error = SpeculativeError::GateRefused {
            report: GateReport {
                required: 100,
                available: 50,
                headroom_bytes: 2,
                forced: false,
            },
        };
        let rendered = error.to_string();
        assert!(
            rendered.contains("does not fit the device"),
            "the refusal does not say what happened: {rendered}"
        );
        assert!(
            rendered.contains("100 bytes needed"),
            "the refusal does not carry its numbers: {rendered}"
        );
    }

    /// The headroom is part of what the device is asked to hold, and it is
    /// reported apart from the resident set.
    #[test]
    fn the_report_separates_the_headroom_from_the_resident_set() {
        let report = GateReport {
            required: 100,
            available: 50,
            headroom_bytes: 2,
            forced: false,
        };
        assert_eq!(
            report.resident(),
            98,
            "the resident set without the headroom"
        );
    }

    #[test]
    fn parse_spec_tree_env_defaults_on_and_honors_zero_override() {
        assert!(parse_spec_tree_env(None));
        assert!(parse_spec_tree_env(Some("")));
        assert!(parse_spec_tree_env(Some("1")));
        assert!(parse_spec_tree_env(Some("true")));
        assert!(parse_spec_tree_env(Some("ON")));
        assert!(!parse_spec_tree_env(Some("0")));
        assert!(!parse_spec_tree_env(Some(" 0 ")));
        assert!(!parse_spec_tree_env(Some("false")));
        assert!(!parse_spec_tree_env(Some("OFF")));
        assert!(!parse_spec_tree_env(Some("no")));
    }

    #[test]
    fn parse_spec_max_lanes_env_defaults_clamps_and_rejects_garbage() {
        assert_eq!(parse_spec_max_lanes_env(None), DEFAULT_SPEC_MAX_LANES);
        assert_eq!(parse_spec_max_lanes_env(Some("")), DEFAULT_SPEC_MAX_LANES);
        assert_eq!(parse_spec_max_lanes_env(Some("0")), 0);
        assert_eq!(parse_spec_max_lanes_env(Some("1")), 1);
        assert_eq!(parse_spec_max_lanes_env(Some("4")), 4);
        assert_eq!(parse_spec_max_lanes_env(Some(" 8 ")), 8);
        assert_eq!(parse_spec_max_lanes_env(Some("999")), MAX_SPEC_BATCH_LANES);
        assert_eq!(
            parse_spec_max_lanes_env(Some("invalid")),
            DEFAULT_SPEC_MAX_LANES
        );
    }

    #[test]
    fn spec_tree_max_nodes_unlocks_16_rows_for_1_and_2_lanes_and_honors_max_proposals() {
        let cap15 = metal::nn::GDN_TREE_MAX_WIDTH - 1;
        assert_eq!(spec_tree_max_nodes_for_lanes(1, true, false, None), cap15);
        assert_eq!(spec_tree_max_nodes_for_lanes(2, true, false, None), cap15);
        assert_eq!(spec_tree_max_nodes_for_lanes(3, true, false, None), 7);
        assert_eq!(spec_tree_max_nodes_for_lanes(4, true, false, None), 7);
        assert_eq!(spec_tree_max_nodes_for_lanes(8, true, false, None), 3);
        assert_eq!(spec_tree_max_nodes_for_lanes(8, true, true, None), 7);
        assert_eq!(spec_tree_max_nodes_for_lanes(1, false, false, None), 7);
        assert_eq!(spec_tree_max_nodes_for_lanes(2, false, false, None), 7);
        assert_eq!(spec_tree_max_nodes_for_lanes(4, true, false, Some(5)), 5);
        assert_eq!(
            spec_tree_max_nodes_for_lanes(2, true, false, Some(99)),
            cap15
        );
        assert_eq!(spec_tree_max_nodes_for_lanes(1, true, true, Some(0)), 0);
    }

    #[test]
    fn allocate_multi_lane_tree_budgets_unlocks_16_row_dual_lanes_and_keeps_conc8_bounded() {
        let strong15: [f32; 15] = [
            0.90, 0.84, 0.78, 0.72, 0.65, 0.58, 0.50, 0.42, 0.36, 0.31, 0.27, 0.23, 0.19, 0.16,
            0.13,
        ];
        // At 2 lanes on Apple10 (`supports_tensor_matmul`), `2 x 16 = 32` rows fit
        // inside a single `m32` tile (`t32 / t16 ~ 1.06x`), unlocking up to 15 nodes/lane.
        let dual_high: [&[f32]; 2] = [&strong15, &strong15];
        let dual_alloc = allocate_multi_lane_tree_budgets(&dual_high, &[128, 128], 32, true, true);
        assert_eq!(dual_alloc, vec![15, 15], "dual_alloc={dual_alloc:?}");

        // Weak tail past node 7 on 2 lanes stays lean inside `<= 16` total rows.
        let weak_tail15: [f32; 15] = [
            0.92, 0.85, 0.78, 0.70, 0.62, 0.54, 0.46, 0.03, 0.03, 0.03, 0.03, 0.02, 0.01, 0.01,
            0.01,
        ];
        let dual_weak: [&[f32]; 2] = [&weak_tail15, &weak_tail15];
        let dual_weak_alloc =
            allocate_multi_lane_tree_budgets(&dual_weak, &[128, 128], 32, true, false);
        assert_eq!(
            dual_weak_alloc,
            vec![7, 7],
            "dual_weak_alloc={dual_weak_alloc:?}"
        );

        let confident: [f32; 10] = [0.92, 0.85, 0.78, 0.70, 0.62, 0.54, 0.46, 0.25, 0.18, 0.12];
        let uncertain: [f32; 7] = [0.28, 0.10, 0.06, 0.04, 0.03, 0.02, 0.01];
        let mixed: [&[f32]; 8] = [
            &confident, &confident, &confident, &uncertain, &uncertain, &uncertain, &uncertain,
            &uncertain,
        ];
        let rem = [128usize; 8];

        let bf16_alloc = allocate_multi_lane_tree_budgets(&mixed, &rem, 64, true, false);
        let bf16_rows: usize = 8 + bf16_alloc.iter().sum::<usize>();
        assert_eq!(bf16_rows, 32, "bf16_alloc={bf16_alloc:?}");
        assert!(bf16_alloc[0] >= 6, "confident lane starved: {bf16_alloc:?}");
        assert_eq!(bf16_alloc[3], 1, "uncertain lane should keep 1 root slot");

        let all_conf: [&[f32]; 8] = [&confident; 8];
        let int8_high = allocate_multi_lane_tree_budgets(&all_conf, &rem, 64, true, true);
        let int8_high_rows: usize = 8 + int8_high.iter().sum::<usize>();
        assert_eq!(int8_high_rows, 64, "int8_high={int8_high:?}");

        let tail5: [&[f32]; 5] = [&confident, &uncertain, &uncertain, &uncertain, &uncertain];
        let int8_tail = allocate_multi_lane_tree_budgets(&tail5, &[64; 5], 64, true, true);
        let int8_tail_rows: usize = 5 + int8_tail.iter().sum::<usize>();
        assert!(
            int8_tail_rows <= 32,
            "expected M<=32 on tail drain, got {int8_tail_rows}"
        );
    }

    #[test]
    fn select_single_lane_tree_nodes_scales_to_16_rows_with_w4a8_or_lookup_and_prunes_dead_tails() {
        let normal7 = [0.94, 0.86, 0.78, 0.68, 0.57, 0.44, 0.32];
        assert_eq!(select_single_lane_tree_nodes(&normal7, 7, true), 7);

        let dead_tail = [0.85, 0.60, 0.015, 0.010, 0.005, 0.002, 0.001];
        assert_eq!(select_single_lane_tree_nodes(&dead_tail, 7, true), 2);

        // Under FP16/BF16 (`w4a8_active = false`), `M = 9..=16` crosses from `skinny_s8`
        // to `tensor_m32` (`~1.59x` cost), keeping moderate extensions at `k = 7` (`W = 8`)
        // even if a stale/inverted probe reports `t16 < t8`; under W4A8 MXU (`w4a8_active = true`),
        // a genuinely high-yield branching tree profitably steps up to `k = 15` (`W = 16`).
        let branching15 = [
            0.90, 0.80, 0.70, 0.60, 0.50, 0.40, 0.30, 0.24, 0.19, 0.15, 0.12, 0.09, 0.07, 0.05,
            0.04,
        ];
        assert_eq!(select_single_lane_tree_nodes(&branching15, 15, true), 7);
        let inverted_probe = metal::nn::RooflineProfile {
            tag: "roofline-v3".to_string(),
            fingerprint: "test".to_string(),
            t8_us: 189.3,
            t16_us: 150.2,
            t32_us: 103.2,
            recommended_spec_max_lanes: 8,
            from_cache: true,
        };
        assert_eq!(
            select_single_lane_tree_nodes_with_cost(
                &branching15,
                15,
                TreeRooflineCost::from_profile(true, false, Some(&inverted_probe)),
            ),
            7
        );
        let strong_branch15 = [
            0.92, 0.85, 0.78, 0.70, 0.62, 0.54, 0.46, 0.40, 0.35, 0.30, 0.26, 0.22, 0.18, 0.15,
            0.12,
        ];
        assert_eq!(select_single_lane_tree_nodes(&strong_branch15, 15, true), 7);
        assert_eq!(
            select_single_lane_tree_nodes_with_cost(
                &strong_branch15,
                15,
                TreeRooflineCost::new(true, true),
            ),
            15
        );

        let strong_lookup = [
            0.987, 0.977, 0.969, 0.961, 0.953, 0.945, 0.937, 0.920, 0.879, 0.840, 0.802, 0.766,
            0.731, 0.698, 0.667,
        ];
        assert_eq!(select_single_lane_tree_nodes(&strong_lookup, 15, true), 15);

        // Long-context (`72K` KV, `GQA = 6`, `BQ = 64`): crossing `W = 10 -> 11`
        // (`k = 9 -> 10`) adds a second Split-KV `q_block` and rescans full KV.
        // With `mxu_uniform_m16 = true` (`MxuOnlyQ4`), moderate tails stay inside
        // `1` `q_block` (`k = 9`, `W = 10`) instead of stepping into `2` `q_blocks`,
        // while high-confidence lookup runs still widen to `k = 15`.
        let moderate_long_kv = [
            0.90, 0.80, 0.70, 0.60, 0.50, 0.42, 0.35, 0.30, 0.25, 0.16, 0.12, 0.09, 0.07, 0.05,
            0.04,
        ];
        let long_kv_mxu = TreeRooflineCost::new(true, true).with_kv_geometry(72_000, 6, true, true);
        let picked_moderate =
            select_single_lane_tree_nodes_with_cost(&moderate_long_kv, 15, long_kv_mxu);
        assert_eq!(picked_moderate, 9);
        assert_eq!(
            select_single_lane_tree_nodes_with_cost(&strong_lookup, 15, long_kv_mxu),
            15
        );
        // Short-context (`< 8K`) applies zero `q_block` penalty.
        let short_kv = TreeRooflineCost::new(true, true).with_kv_geometry(4_096, 6, false, false);
        assert_eq!(
            short_kv.single_lane_wide_cost(15),
            TreeRooflineCost::new(true, true).single_lane_wide_cost(15)
        );
    }

    #[test]
    fn resolve_spec_tree_walk_handles_side_branch_eos_truncation_and_invalid_edge() {
        let tree = dflash2::selector::DraftTree {
            tokens: vec![10, 11, 12, 21, 22],
            parent: vec![-1, 0, 1, 0, 3],
            depths: vec![0, 1, 2, 1, 2],
            children: vec![vec![1, 3], vec![2], vec![], vec![4], vec![]],
        };
        let eos: std::collections::BTreeSet<u32> = [22u32].into_iter().collect();

        // Side branch accepted (`0 -> 3 -> 4`), where `22` at row 4 is EOS:
        // emits `[21, 22]` and keeps `accepted_rows == [0, 3]` (`len == 2 == emitted.len()`).
        let outcomes = [
            sampling::SpecTreeNodeOutcome::AcceptedChild(3),
            sampling::SpecTreeNodeOutcome::RejectedBonus(99),
            sampling::SpecTreeNodeOutcome::RejectedBonus(99),
            sampling::SpecTreeNodeOutcome::AcceptedChild(4),
            sampling::SpecTreeNodeOutcome::RejectedBonus(99),
        ];
        let walk = resolve_spec_tree_walk(&tree, &outcomes, &eos).unwrap();
        assert_eq!(walk.accepted_rows, vec![0, 3]);
        assert_eq!(walk.emitted, vec![21, 22]);

        // Parallel lookup-chain match via `RejectedBonus`: parent draws `11` (row 1),
        // row 1 draws `12` (row 2), and leaf row 2 emits bonus `77` -> `[11, 12, 77]`.
        let lookup_outcomes = [
            sampling::SpecTreeNodeOutcome::RejectedBonus(11),
            sampling::SpecTreeNodeOutcome::RejectedBonus(12),
            sampling::SpecTreeNodeOutcome::RejectedBonus(77),
            sampling::SpecTreeNodeOutcome::RejectedBonus(99),
            sampling::SpecTreeNodeOutcome::RejectedBonus(99),
        ];
        let walk_lookup = resolve_spec_tree_walk(&tree, &lookup_outcomes, &eos).unwrap();
        assert_eq!(walk_lookup.accepted_rows, vec![0, 1, 2]);
        assert_eq!(walk_lookup.emitted, vec![11, 12, 77]);

        // Negative control: invalid non-child edge must return an error.
        let bad_outcomes = [
            sampling::SpecTreeNodeOutcome::AcceptedChild(4), // parent[4] == 3 != 0
            sampling::SpecTreeNodeOutcome::RejectedBonus(99),
            sampling::SpecTreeNodeOutcome::RejectedBonus(99),
            sampling::SpecTreeNodeOutcome::RejectedBonus(99),
            sampling::SpecTreeNodeOutcome::RejectedBonus(99),
        ];
        assert!(resolve_spec_tree_walk(&tree, &bad_outcomes, &eos).is_err());
    }

    #[test]
    fn tree_roofline_cost_honors_measured_r16_for_quantized_activations_and_long_context() {
        let fast_tensor_probe = metal::nn::RooflineProfile {
            tag: "roofline-v3".to_string(),
            fingerprint: "test-fast".to_string(),
            t8_us: 106.3,
            t16_us: 118.2,
            t32_us: 132.2,
            recommended_spec_max_lanes: 8,
            from_cache: true,
        };
        let probed_w4a8 = TreeRooflineCost::from_profile(true, true, Some(&fast_tensor_probe));
        let expected_r16 = 118.2 / 106.3;
        let got_r16 = probed_w4a8
            .gemm_r16_over_r8
            .expect("monotonic probe must populate gemm_r16_over_r8");
        assert!(
            (got_r16 - expected_r16).abs() < 1.0e-6,
            "from_profile must preserve measured t16/t8={expected_r16}, got {got_r16}"
        );
        let unmeasured_w4a8 = TreeRooflineCost::new(true, true);
        assert!(
            probed_w4a8.single_lane_wide_cost(15).0 < unmeasured_w4a8.single_lane_wide_cost(15).0,
            "measured low r16 must price W=16 cheaper than unmeasured fallback"
        );

        // Long-context quantized activations (`GQA = 6`, `temperature > 0`):
        // a healthy stochastic tree that improves net `E[tokens] / cost` expands
        // cleanly to `k = 15 (W = 16)`, while a low-yield non-lookup sibling tail
        // stays compact at `k = 7 (W = 8)`.
        let healthy_stoch_wide = [
            0.92, 0.84, 0.76, 0.68, 0.60, 0.52, 0.45, 0.36, 0.30, 0.25, 0.20, 0.16, 0.13, 0.10,
            0.08,
        ];
        let low_yield_siblings = [
            0.94, 0.85, 0.75, 0.62, 0.51, 0.39, 0.30, 0.08, 0.07, 0.06, 0.05, 0.05, 0.04, 0.04,
            0.03,
        ];
        for kv_tokens in [8_192usize, 65_536, 131_072] {
            let cost = probed_w4a8.with_kv_geometry(kv_tokens, 6, true, false);
            assert_eq!(
                select_single_lane_tree_nodes_with_cost(&healthy_stoch_wide, 15, cost),
                15,
                "healthy wide stochastic tree should expand to k=15 at kv={kv_tokens}"
            );
            assert_eq!(
                select_single_lane_tree_nodes_with_cost(&low_yield_siblings, 15, cost),
                7,
                "low-yield non-lookup siblings must stay compact at k=7 at kv={kv_tokens}"
            );
        }

        // Upper clamp guard: a slow non-quantized probe (`r16 = 1.80`) must not
        // over-penalize quantized `M = 16` activation tiles beyond the tile bound.
        let slow_probe = metal::nn::RooflineProfile {
            t8_us: 100.0,
            t16_us: 180.0,
            t32_us: 240.0,
            ..fast_tensor_probe.clone()
        };
        let clamped_w4a8 = TreeRooflineCost::from_profile(true, true, Some(&slow_probe));
        assert!(
            clamped_w4a8.single_lane_wide_cost(15).0 < 1.22,
            "quantized tile cost must stay bounded under high non-quantized probe r16: {:?}",
            clamped_w4a8.single_lane_wide_cost(15)
        );

        // Zero regression on short-context greedy non-quantized decode:
        // even with `fast_tensor_probe`, `!w4a8_active` keeps moderate `branching15` at `k = 7`.
        let branching15 = [
            0.90, 0.80, 0.70, 0.60, 0.50, 0.40, 0.30, 0.24, 0.19, 0.15, 0.12, 0.09, 0.07, 0.05,
            0.04,
        ];
        let greedy_bf16 = TreeRooflineCost::from_profile(true, false, Some(&fast_tensor_probe))
            .with_kv_geometry(4_096, 6, false, false);
        assert_eq!(
            select_single_lane_tree_nodes_with_cost(&branching15, 15, greedy_bf16),
            7
        );

        // Online measured KV-pass slope (`per_pass_ms_per_1k_kv`):
        // At 128K KV with measured 0.12 ms/1k per pass (15.36 ms/pass) on a 24 ms base step,
        // crossing 8 -> 9 rows/lane adds a full second KV pass (+39% step latency), keeping
        // moderate dual-lane and single-lane tails inside 1 pass/lane while high-yield
        // verbatim lookup chains still widen to 16 rows/lane.
        let measured_long_kv =
            TreeRooflineCost::from_profile(true, false, Some(&fast_tensor_probe))
                .with_kv_geometry(131_072, 6, true, false)
                .with_measured_kv_pass(0.12, 24.0);
        let moderate_dual = [
            0.88f32, 0.78, 0.68, 0.58, 0.48, 0.38, 0.28, 0.14, 0.12, 0.10, 0.08, 0.07, 0.06, 0.05,
            0.04,
        ];
        let strong_lookup = [
            0.987f32, 0.977, 0.969, 0.961, 0.953, 0.945, 0.937, 0.920, 0.879, 0.840, 0.802, 0.766,
            0.731, 0.698, 0.667,
        ];
        assert_eq!(
            select_single_lane_tree_nodes_with_cost(&moderate_dual, 15, measured_long_kv),
            7,
            "moderate single-lane tail must stay inside 1 KV pass at 128K under measured per_pass_ms"
        );
        assert_eq!(
            select_single_lane_tree_nodes_with_cost(&strong_lookup, 15, measured_long_kv),
            15,
            "high-yield lookup chain must still widen to 16 rows under measured per_pass_ms"
        );
        let dual_mod = allocate_multi_lane_tree_budgets_with_cost(
            &[&moderate_dual, &moderate_dual],
            &[256, 256],
            32,
            measured_long_kv,
        );
        assert!(
            dual_mod.iter().all(|&k| k <= 7),
            "moderate dual-lane tails at 128K must stay inside 1 KV pass/lane (<=7 drafted), got {dual_mod:?}"
        );
        let dual_lookup = allocate_multi_lane_tree_budgets_with_cost(
            &[&strong_lookup, &strong_lookup],
            &[256, 256],
            32,
            measured_long_kv,
        );
        assert_eq!(
            dual_lookup,
            vec![15, 15],
            "dual-lane verbatim lookup chains must widen to 2x16 under measured per_pass_ms"
        );
    }

    #[test]
    fn select_gpu_tree_fixed_widths_prices_c1_and_c2_continuously_by_measured_cost_and_lookup() {
        let mut lookup_acc = dflash2::selector::LookupAcceptance::new();
        for _ in 0..12 {
            for is_stoch in [false, true] {
                lookup_acc.observe(dflash2::selector::LookupObservation {
                    is_stochastic: is_stoch,
                    match_tokens: 3,
                    depth: 0,
                    agreement: dflash2::LookupAgreement::Unknown,
                    accepted: false,
                });
            }
        }

        // c=1: high-yield Int8 at 65K KV widens to W=16; moderate-yield at 100K Int8 stays in
        // 2 Bq32 KV passes (W=10); low-yield shrinks into 1 Bq32 KV pass (W=4..5).
        assert_eq!(
            select_gpu_tree_fixed_widths(
                &[GpuTreeLanePricing {
                    tree_room: 15,
                    kv_tokens: 65_536,
                    ema_accepted: 4.5,
                    is_stochastic: false,
                    lookup: None,
                }],
                &lookup_acc,
                metal::kv_pool::KvFormat::Int8,
                0.0,
                24.0,
                32,
                None,
            ),
            vec![16]
        );
        assert_eq!(
            select_gpu_tree_fixed_widths(
                &[GpuTreeLanePricing {
                    tree_room: 15,
                    kv_tokens: 100_000,
                    ema_accepted: 3.1,
                    is_stochastic: true,
                    lookup: None,
                }],
                &lookup_acc,
                metal::kv_pool::KvFormat::Int8,
                0.0,
                24.0,
                32,
                None,
            ),
            vec![10]
        );
        let c1_low_short = select_gpu_tree_fixed_widths(
            &[GpuTreeLanePricing {
                tree_room: 15,
                kv_tokens: 4_096,
                ema_accepted: 1.25,
                is_stochastic: true,
                lookup: None,
            }],
            &lookup_acc,
            metal::kv_pool::KvFormat::Int8,
            0.0,
            24.0,
            32,
            None,
        );
        assert!(
            (3..=6).contains(&c1_low_short[0]),
            "very low-yield c=1 must shrink to 3..=6 rows instead of burning 10..16 rows, got {c1_low_short:?}"
        );

        // Short KV (8K Bf16) widens moderate yield to W=16; deep 65K Bf16 narrows to <= 10;
        // genuine long lookup repeat widens 65K Bf16 to W=16 while rejected 3-token coincidence does not.
        assert_eq!(
            select_gpu_tree_fixed_widths(
                &[GpuTreeLanePricing {
                    tree_room: 15,
                    kv_tokens: 8_192,
                    ema_accepted: 3.3,
                    is_stochastic: false,
                    lookup: None,
                }],
                &lookup_acc,
                metal::kv_pool::KvFormat::Bf16,
                0.12,
                24.0,
                32,
                None,
            ),
            vec![16]
        );
        assert!(
            select_gpu_tree_fixed_widths(
                &[GpuTreeLanePricing {
                    tree_room: 15,
                    kv_tokens: 65_536,
                    ema_accepted: 3.2,
                    is_stochastic: false,
                    lookup: None,
                }],
                &lookup_acc,
                metal::kv_pool::KvFormat::Bf16,
                0.12,
                24.0,
                32,
                None,
            )[0] <= 10
        );
        let c1_short_coincidence = select_gpu_tree_fixed_widths(
            &[GpuTreeLanePricing {
                tree_room: 15,
                kv_tokens: 4_096,
                ema_accepted: 1.35,
                is_stochastic: true,
                lookup: Some((3, 15)),
            }],
            &lookup_acc,
            metal::kv_pool::KvFormat::Int8,
            0.0,
            24.0,
            32,
            None,
        );
        assert!(
            (4..=8).contains(&c1_short_coincidence[0]),
            "rejected 3-token coincidence must stay in W=4..8, got {c1_short_coincidence:?}"
        );
        assert_eq!(
            select_gpu_tree_fixed_widths(
                &[GpuTreeLanePricing {
                    tree_room: 15,
                    kv_tokens: 65_536,
                    ema_accepted: 2.2,
                    is_stochastic: false,
                    lookup: Some((20, 15)),
                }],
                &lookup_acc,
                metal::kv_pool::KvFormat::Bf16,
                0.12,
                24.0,
                32,
                None,
            ),
            vec![16]
        );

        // c=2 dynamic cross-lane allocation: high-yield lane takes 12..=16 rows while
        // low-yield peer stays compact at 4..=6 rows (never frozen at symmetric [8, 8]).
        let asym_plan = plan_gpu_tree_widths(
            &[
                GpuTreeLanePricing {
                    tree_room: 15,
                    kv_tokens: 4_096,
                    ema_accepted: 5.5,
                    is_stochastic: true,
                    lookup: None,
                },
                GpuTreeLanePricing {
                    tree_room: 15,
                    kv_tokens: 4_096,
                    ema_accepted: 2.2,
                    is_stochastic: true,
                    lookup: None,
                },
            ],
            &lookup_acc,
            metal::kv_pool::KvFormat::Int8,
            0.055,
            24.0,
            32,
            None,
        );
        assert!(
            (12..=15).contains(&asym_plan.widths[0]) && (4..=6).contains(&asym_plan.widths[1]),
            "c=2 asymmetric yield must allocate 12..=15 rows to high-yield lane and 4..=6 rows to low-yield lane, got {:?}",
            asym_plan.widths
        );
        assert!(
            asym_plan.marginal_cost_floors[0] > asym_plan.marginal_cost_floors[1]
                && asym_plan.marginal_cost_floors[1] > 0.0
        );

        let asym_lookup = select_gpu_tree_fixed_widths(
            &[
                GpuTreeLanePricing {
                    tree_room: 15,
                    kv_tokens: 96_000,
                    ema_accepted: 2.8,
                    is_stochastic: true,
                    lookup: Some((24, 15)),
                },
                GpuTreeLanePricing {
                    tree_room: 15,
                    kv_tokens: 72_000,
                    ema_accepted: 2.3,
                    is_stochastic: true,
                    lookup: None,
                },
            ],
            &lookup_acc,
            metal::kv_pool::KvFormat::Int8,
            0.055,
            36.0,
            32,
            None,
        );
        assert!(
            asym_lookup[0] >= 12 && (4..=6).contains(&asym_lookup[1]),
            "c=2 single-lane long lookup + low-yield peer must allocate asymmetrically, got {asym_lookup:?}"
        );

        // Explicit max_proposals override and capture_limit trimming disable automatic cost pruning.
        let explicit_plan = plan_gpu_tree_widths(
            &[
                GpuTreeLanePricing {
                    tree_room: 15,
                    kv_tokens: 4_096,
                    ema_accepted: 4.0,
                    is_stochastic: false,
                    lookup: None,
                },
                GpuTreeLanePricing {
                    tree_room: 15,
                    kv_tokens: 4_096,
                    ema_accepted: 4.0,
                    is_stochastic: false,
                    lookup: None,
                },
            ],
            &lookup_acc,
            metal::kv_pool::KvFormat::Int8,
            0.0,
            24.0,
            20,
            Some(12),
        );
        assert_eq!(explicit_plan.widths, vec![10, 10]);
        assert_eq!(explicit_plan.marginal_cost_floors, vec![0.0, 0.0]);
    }

    #[test]
    fn plan_gpu_tree_widths_preserves_w16_at_3k_and_steps_down_to_w8_to_w10_at_75k_to_98k() {
        let lookup_acc = dflash2::selector::LookupAcceptance::new();
        let bf16_hd256 = spec::verify_budget::KvPassGeometry::TensorSplit {
            gqa: 6,
            head_dim: 256,
            is_bq32_quant: false,
        };
        let base_ms = 39.5f64;
        let per_pass_ms = 0.145f64;

        for ema in [3.5f64, 3.8, 4.1] {
            // Short context (3.1K KV): W = 16 stays preferred.
            let short_plan = plan_gpu_tree_widths_with_geometry(
                &[GpuTreeLanePricing {
                    tree_room: 15,
                    kv_tokens: 3_100,
                    ema_accepted: ema,
                    is_stochastic: true,
                    lookup: None,
                }],
                &lookup_acc,
                metal::kv_pool::KvFormat::Bf16,
                bf16_hd256,
                per_pass_ms,
                base_ms,
                32,
                None,
            );
            assert_eq!(
                short_plan.widths,
                vec![16],
                "at 3.1K KV (ema={ema}), W=16 must remain preferred, got {:?}",
                short_plan.widths
            );

            // Long context (75.7K and 98.8K KV): steps down into Bq32 W = 8..=10
            // instead of staying stuck at Bq48 W = 16.
            for kv in [75_700usize, 98_800] {
                let long_plan = plan_gpu_tree_widths_with_geometry(
                    &[GpuTreeLanePricing {
                        tree_room: 15,
                        kv_tokens: kv,
                        ema_accepted: ema,
                        is_stochastic: true,
                        lookup: None,
                    }],
                    &lookup_acc,
                    metal::kv_pool::KvFormat::Bf16,
                    bf16_hd256,
                    per_pass_ms,
                    base_ms,
                    32,
                    None,
                );
                assert!(
                    (8..=10).contains(&long_plan.widths[0]),
                    "at kv={kv} (ema={ema}), expected step-down to W=8..=10, got {:?}",
                    long_plan.widths
                );
            }
        }
    }
}
