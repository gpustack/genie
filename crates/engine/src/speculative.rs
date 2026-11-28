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

/// Environment variable overriding the maximum drafted tree nodes (excluding
/// the root anchor; `1..=GDN_TREE_MAX_WIDTH - 1`). Defaults to `7` (`W = 8`).
pub const SPEC_TREE_NODES_ENV: &str = "GENIE_SPEC_TREE_NODES";

/// Resolve the drafted node budget (excluding root anchor) for single-lane
/// best-first tree verification.
pub fn spec_tree_max_nodes(supports_tensor_matmul: bool) -> usize {
    spec_tree_max_nodes_for_lanes(1, supports_tensor_matmul)
}

pub(crate) fn parse_spec_tree_max_nodes_for_mode(
    raw: Option<&str>,
    num_lanes: usize,
    supports_tensor_matmul: bool,
    w4a8_active: bool,
) -> usize {
    let cap = metal::nn::GDN_TREE_MAX_WIDTH.saturating_sub(1);
    let default = if !supports_tensor_matmul || num_lanes <= 4 {
        7usize
    } else if num_lanes <= 8 {
        if w4a8_active {
            7usize
        } else {
            3usize
        }
    } else {
        1usize
    };
    raw.and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&v| v > 0)
        .map_or(default, |v| v.min(cap))
}

#[cfg(test)]
pub(crate) fn parse_spec_tree_max_nodes(
    raw: Option<&str>,
    num_lanes: usize,
    supports_tensor_matmul: bool,
) -> usize {
    parse_spec_tree_max_nodes_for_mode(raw, num_lanes, supports_tensor_matmul, false)
}

/// Parse an explicit `GENIE_SPEC_TREE_NODES` override (`None` when unset or invalid).
pub fn parse_spec_tree_nodes_override(raw: Option<&str>) -> Option<usize> {
    let cap = metal::nn::GDN_TREE_MAX_WIDTH.saturating_sub(1);
    raw.and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&v| v > 0)
        .map(|v| v.min(cap))
}

/// Return the explicit `GENIE_SPEC_TREE_NODES` override, or `None` when adaptive
/// tree budgeting is active.
pub fn spec_tree_nodes_override() -> Option<usize> {
    parse_spec_tree_nodes_override(std::env::var(SPEC_TREE_NODES_ENV).ok().as_deref())
}

const MIN_MARGINAL_NODE_PROB: f32 = 0.025;
const MIN_ROOT_FLOOR_PROB: f32 = 0.20;
/// Maximum per-lane drafted nodes in adaptive multi-lane mode (`W <= 8`),
/// staying inside `gdn_step_tree_deferred` (`8 KiB` TG SRAM) rather than
/// `gdn_step_tree_deferred_w16` (`16 KiB` TG SRAM across 48 recurrent layers).
const ADAPTIVE_MAX_LANE_NODES: usize = 7;

fn step_relative_cost(num_lanes: usize, rows: usize, w4a8_active: bool) -> f64 {
    if rows <= 32 {
        1.00 + 0.0010 * (rows.saturating_sub(num_lanes) as f64)
    } else if w4a8_active {
        1.35 + 0.0010 * (rows.saturating_sub(32) as f64)
    } else {
        1.72 + 0.0010 * (rows.saturating_sub(32) as f64)
    }
}

/// Select the drafted tree node count (`0..=15`) for a single-lane decode step
/// by maximizing expected accepted tokens per unit round latency `E[1 + sum est] / cost(W)`.
///
/// On Apple10+ (`supports_tensor_matmul == true`), `W <= 8` (`k <= 7`) runs on
/// fused `q4_matmul_skinny_f16_*_s8` + `gdn_step_tree_deferred` (`1.00x` base
/// cost), whereas `W in 9..=16` crosses into `q4_matmul_tensor_m32` +
/// `gdn_step_tree_deferred_w16` (`~1.62x` round cost). Stepping past `k = 7`
/// therefore requires a `5%` expected-throughput margin (`rate_wide > rate_fast * 1.05`),
/// which holds on long high-confidence suffix-lookup continuations while keeping
/// normal DFlash2 rounds strictly inside `W <= 8`.
pub fn select_single_lane_tree_nodes(
    estimates: &[f32],
    max_nodes: usize,
    supports_tensor_matmul: bool,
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

    let fast_cap = avail.min(ADAPTIVE_MAX_LANE_NODES);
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
    if avail <= ADAPTIVE_MAX_LANE_NODES {
        return best_fast_k;
    }

    let mut best_k = best_fast_k;
    let mut best_wide_rate = best_fast_rate * 1.05;
    for (idx, &est) in estimates
        .iter()
        .enumerate()
        .take(avail)
        .skip(ADAPTIVE_MAX_LANE_NODES)
    {
        let k = idx + 1;
        cum_exp += est.clamp(0.0, 1.0) as f64;
        let wide_base = if supports_tensor_matmul { 1.62 } else { 1.35 };
        let cost = wide_base + 0.0040 * ((k - 8) as f64);
        let rate = cum_exp / cost;
        if rate > best_wide_rate {
            best_wide_rate = rate;
            best_k = k;
        }
    }
    best_k
}

/// Allocate per-lane drafted tree node counts across `lane_estimates` (`L >= 2`),
/// aligning total verify rows `M = L + sum(nodes)` to the highest-efficiency
/// hardware matmul tile class (`tensor_m32 <= 32`, `tensor_w4a8_m64 / tensor_m64 <= 64`).
pub fn allocate_multi_lane_tree_budgets(
    lane_estimates: &[&[f32]],
    lane_remaining_tokens: &[usize],
    max_capture_rows: usize,
    supports_tensor_matmul: bool,
    w4a8_active: bool,
) -> Vec<usize> {
    let num_lanes = lane_estimates.len();
    if num_lanes == 0 {
        return Vec::new();
    }
    let lane_node_cap =
        ADAPTIVE_MAX_LANE_NODES.min(metal::nn::GDN_TREE_MAX_WIDTH.saturating_sub(1));
    // At `L <= 4` (`M <= 32`) or on non-tensor hardware, all `L * 8` candidate rows
    // already fit inside a single bandwidth-bound weight read (`q4_matmul_tensor_m32`).
    if !supports_tensor_matmul || num_lanes <= 4 {
        let cap_rows = max_capture_rows.max(num_lanes);
        let mut out: Vec<usize> = lane_estimates
            .iter()
            .map(|est| est.len().min(lane_node_cap))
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

/// Resolve the per-lane drafted node budget (excluding root anchor) across
/// `num_lanes` concurrent speculative lanes.
///
/// Honors explicit `GENIE_SPEC_TREE_NODES` overrides. Otherwise, on Metal 4
/// tensor hardware (`supports_tensor_matmul`):
/// - `1x` (`M = 8` `skinny_f16`), `2x` (`M = 16` zero-SRAM FP16 `m32`), and
///   `4x` (`M = 32` zero-SRAM FP16 `m32`) all pack full `W = 8` (`7` drafted
///   nodes) in one bandwidth-bound weight pass.
/// - `8x` packs `W = 8` (`M = 64`, `q4_matmul_tensor_w4a8_m64`, right at
///   `M_ridge(W4A8) ~ 58`) when W4A8 (`--activation-format int8|auto`) is
///   active, and `W = 4` (`M = 32`, zero-SRAM FP16 `m32`, near
///   `M_ridge(FP16) ~ 29`) under default `bf16`.
pub fn spec_tree_max_nodes_for_lanes(num_lanes: usize, supports_tensor_matmul: bool) -> usize {
    parse_spec_tree_max_nodes_for_mode(
        std::env::var(SPEC_TREE_NODES_ENV).ok().as_deref(),
        num_lanes,
        supports_tensor_matmul,
        qwen3_5::model::active_w4a8_prefill(),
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
        self.pending_commit = None;
        self.context.committed = 0;
        self.context.has_target_anchor = false;
        self.context.clear_staged();
        self.synced_pos = 0;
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
    scratch: DrafterScratch,
    context: DrafterContext,
    /// How many proposals a walk must yield before its block is kept at all.
    min_proposals: usize,
    /// Upper bound on proposals kept per round (`<= block_size - 1`).
    max_proposals: usize,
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
    /// Whether the target checkpoint uses plain row-major Q4G64 `lm_head` buffers
    /// without online FWHT incoherence rotation.
    allow_direct_q4_slice: bool,
    /// Online MAP calibration tracker for multi-lane best-first tree scoring.
    calibration: dflash2::CalibrationTracker,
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
        let capture_bytes =
            capture_buffer_bytes(geometry.capture_layers, geometry.block_size, hidden_size);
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
        let max_proposals = config
            .max_proposals
            .map_or(max_block, |limit| limit.min(max_block));
        let speculator = Self {
            #[cfg(feature = "acceptance")]
            snapshot_bytes,
            drafter,
            scratch,
            context,
            min_proposals: config.min_proposals,
            max_proposals,
            gate,
            commit: true,
            pending_commit: None,
            pending: Vec::new(),
            pending_tree: None,
            pending_scored_meta: None,
            batch_scratch: None,
            allow_direct_q4_slice: false,
            calibration: dflash2::CalibrationTracker::new(),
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

    /// Maximum proposals verified per round (clamped to `block_size - 1`).
    pub fn max_proposals(&self) -> usize {
        self.max_proposals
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
                geometry.block_size,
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

    /// Record verification outcomes from a completed multi-lane speculative cycle.
    pub fn observe_calibration_cycle(&mut self, labels: &[dflash2::CalibrationLabel]) {
        self.calibration.observe_cycle(labels);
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
        let block_max = self.block_size().saturating_sub(1);
        let upper = if self.max_proposals < block_max {
            self.max_proposals
        } else {
            metal::nn::GDN_TREE_MAX_WIDTH.saturating_sub(1)
        };
        max_nodes.min(upper)
    }

    /// Run fused deferred-commit + drafter forward + `select_tree_scores`, build
    /// a calibrated [`dflash2::ScoredDraftTree`] joined with optional suffix-lookup
    /// proposals (`lookup`), and prune to the Roofline-optimal single-lane verify
    /// budget (`W <= 8` on normal steps, `W <= 16` on strong lookup chains).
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
            .map_err(SpeculativeError::Drafter)?;
        let keep_nodes = if explicit_override {
            cap.min(scored.max_drafted())
        } else {
            select_single_lane_tree_nodes(scored.node_estimates(), cap, supports_tensor)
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
            let max_nodes: Vec<usize> = draft_lanes
                .iter()
                .map(|(_, _, _, cap, _)| {
                    let block_max = block.saturating_sub(1);
                    let upper = if self.max_proposals < block_max {
                        self.max_proposals
                    } else {
                        metal::nn::GDN_TREE_MAX_WIDTH.saturating_sub(1)
                    };
                    (*cap).min(upper)
                })
                .collect();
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
            for ((lane, _, _, _, _), scored) in draft_lanes.iter_mut().zip(scored_trees) {
                lane.pending.clear();
                lane.pending_tree = None;
                if scored.max_drafted() >= self.min_proposals {
                    lane.pending_scored_tree = Some(scored);
                } else {
                    lane.pending_scored_tree = None;
                }
            }
        } else if use_tree {
            let max_nodes: Vec<usize> = draft_lanes
                .iter()
                .map(|(_, _, _, cap, _)| {
                    let block_max = block.saturating_sub(1);
                    let upper = if self.max_proposals < block_max {
                        self.max_proposals
                    } else {
                        metal::nn::GDN_TREE_MAX_WIDTH.saturating_sub(1)
                    };
                    (*cap).min(upper)
                })
                .collect();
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
    fn spec_tree_max_nodes_adapts_to_lane_count_on_tensor_hw_and_honors_override() {
        assert_eq!(parse_spec_tree_max_nodes(None, 1, true), 7);
        assert_eq!(parse_spec_tree_max_nodes(None, 2, true), 7);
        assert_eq!(parse_spec_tree_max_nodes(None, 3, true), 7);
        assert_eq!(parse_spec_tree_max_nodes(None, 4, true), 7);
        assert_eq!(parse_spec_tree_max_nodes(None, 8, true), 3);
        assert_eq!(parse_spec_tree_max_nodes_for_mode(None, 8, true, true), 7);
        assert_eq!(parse_spec_tree_max_nodes(None, 4, false), 7);
        assert_eq!(parse_spec_tree_max_nodes_for_mode(None, 8, false, true), 7);
        assert_eq!(parse_spec_tree_max_nodes(Some("5"), 4, true), 5);
        assert_eq!(
            parse_spec_tree_max_nodes(Some("99"), 2, true),
            metal::nn::GDN_TREE_MAX_WIDTH - 1
        );
        assert_eq!(parse_spec_tree_max_nodes(Some("0"), 2, true), 7);
    }

    #[test]
    fn allocate_multi_lane_tree_budgets_keeps_bf16_conc8_in_m32_and_scales_w4a8_adaptively() {
        let confident: [f32; 10] = [0.92, 0.85, 0.78, 0.70, 0.62, 0.54, 0.46, 0.25, 0.18, 0.12];
        let uncertain: [f32; 7] = [0.28, 0.10, 0.06, 0.04, 0.03, 0.02, 0.01];
        let mixed: [&[f32]; 8] = [
            &confident, &confident, &confident, &uncertain, &uncertain, &uncertain, &uncertain,
            &uncertain,
        ];
        let rem = [128usize; 8];

        // Under bf16 (`w4a8_active = false`), mixed conc=8 stays inside zero-SRAM `M = 32`
        // (`8 + sum(alloc) <= 32`), giving confident lanes full 7-node chains while
        // low-confidence lanes yield slots to higher-probability peers.
        let bf16_alloc = allocate_multi_lane_tree_budgets(&mixed, &rem, 64, true, false);
        let bf16_rows: usize = 8 + bf16_alloc.iter().sum::<usize>();
        assert_eq!(bf16_rows, 32, "bf16_alloc={bf16_alloc:?}");
        assert!(bf16_alloc[0] >= 6, "confident lane starved: {bf16_alloc:?}");
        assert_eq!(bf16_alloc[3], 1, "uncertain lane should keep 1 root slot");

        // Under W4A8 (`w4a8_active = true`) when all 8 lanes are highly confident,
        // `E[64] / cost(64)` beats `E[32] / cost(32)` and steps up to `M = 64`.
        let all_conf: [&[f32]; 8] = [&confident; 8];
        let int8_high = allocate_multi_lane_tree_budgets(&all_conf, &rem, 64, true, true);
        let int8_high_rows: usize = 8 + int8_high.iter().sum::<usize>();
        assert_eq!(int8_high_rows, 64, "int8_high={int8_high:?}");

        // During 5-lane tail drain with moderate confidence, W4A8 snaps down to `M = 32`
        // instead of paying the full 64-row W4A8 tile cost for 40 rows.
        let tail5: [&[f32]; 5] = [&confident, &uncertain, &uncertain, &uncertain, &uncertain];
        let int8_tail = allocate_multi_lane_tree_budgets(&tail5, &[64; 5], 64, true, true);
        let int8_tail_rows: usize = 5 + int8_tail.iter().sum::<usize>();
        assert!(
            int8_tail_rows <= 32,
            "expected M<=32 on tail drain, got {int8_tail_rows}"
        );
    }

    #[test]
    fn select_single_lane_tree_nodes_preserves_s8_fast_path_and_expands_on_long_lookup() {
        // Normal confident DFlash2 round (7 slots): keeps all 7 nodes (`W = 8`).
        let normal7 = [0.94, 0.86, 0.78, 0.68, 0.57, 0.44, 0.32];
        assert_eq!(select_single_lane_tree_nodes(&normal7, 7, true), 7);

        // Dead tail nodes (`< 0.025`) are pruned.
        let dead_tail = [0.85, 0.60, 0.015, 0.010, 0.005, 0.002, 0.001];
        assert_eq!(select_single_lane_tree_nodes(&dead_tail, 7, true), 2);

        // Weak lookup continuation past depth 7 (`E(15) / 1.648` fails to beat `E(7) * 1.05`):
        // stays strictly at `k = 7` (`W = 8`) to avoid the `tensor_m32` cliff.
        let weak_lookup = [
            0.90, 0.80, 0.70, 0.60, 0.50, 0.40, 0.30, 0.24, 0.19, 0.15, 0.12, 0.09, 0.07, 0.05,
            0.04,
        ];
        assert_eq!(select_single_lane_tree_nodes(&weak_lookup, 15, true), 7);

        // Verbatim prompt/code quote (`match_tokens >= 16`): `E(15) ~ 14.3` easily beats
        // the `1.62x` `tensor_m32` cost + `5%` hysteresis and steps up to `k = 15` (`W = 16`).
        let strong_lookup = [
            0.987, 0.977, 0.969, 0.961, 0.953, 0.945, 0.937, 0.920, 0.879, 0.840, 0.802, 0.766,
            0.731, 0.698, 0.667,
        ];
        assert_eq!(select_single_lane_tree_nodes(&strong_lookup, 15, true), 15);
    }
}
